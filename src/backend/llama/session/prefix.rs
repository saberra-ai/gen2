use super::{BackendSession, KvReuse, Session, SessionCtxCell};
use crate::kv::PromptCache;
use sha2::Digest;
use std::time::Duration;

#[derive(Debug)]
pub(super) struct Capture {
    cache: PromptCache,
    key: [u8; 32],
    pub(super) boundary: usize,
    pub(super) elapsed: Duration,
}

impl Capture {
    pub(super) fn save(self, cell: &SessionCtxCell) {
        cell.with_dependent(|_, ctx| {
            if ctx.kv_cache_seq_pos_max(0) != self.boundary as i32 - 1 {
                return;
            }
            let size = ctx.get_state_size();
            self.cache.capture(self.key, size, self.elapsed, |buf| {
                // SAFETY: the same locked context supplied the buffer size.
                unsafe { ctx.copy_state_data(buf.as_mut_ptr()) }
            });
        });
    }
}

impl Session {
    pub(crate) fn prepare_shared_prompt(&self, mut cache: PromptCache) {
        if self.as_kv_snapshot().is_none()
            || self.initial_messages_dropped != 0
            || self.enabled_tool_names.is_some()
            || self.settings.system.dflash2.is_some()
            || self.kv_reuse() != KvReuse::Cold
        {
            return;
        }
        let mut state = self.state.lock();
        let Some(state) = state.as_mut() else { return };
        let Some(prompt) = state.prefill.as_mut() else {
            return;
        };
        if state.cur_pos != 0 || prompt.cursor != 0 || state.microphone.is_some() {
            return;
        }
        // Always decode the final input token to regenerate the logits.
        const MIN: usize = 32;
        if prompt.tokens.len() <= MIN {
            return;
        }
        let messages = self.messages.read();
        if messages.iter().any(|m| {
            !matches!(m.role.as_str(), "user" | "system" | "assistant")
                || matches!(m.body, crate::types::message::MessageBody::Tool { .. })
        }) {
            return;
        }
        let systems = messages
            .iter()
            .filter(|m| m.role == "system")
            .collect::<Vec<_>>();
        let Ok(identity) = serde_json::to_vec(&(&self.settings.system, systems)) else {
            return;
        };
        // Quantized CPU kernels can round differently for different batch
        // shapes. Reproduce cold batch boundaries on every restored suffix.
        prompt.aligned_batches = true;
        prompt.limit = 1usize << prompt.capacity.min(MIN).ilog2();
        cache.identity.update(self.execution);
        cache.identity.update(sha2::Sha256::digest(identity));
        let boundary = 1usize << (prompt.tokens.len() - 1).ilog2();
        let mut count = boundary;
        let mut capture_key = None;
        while count >= MIN {
            let mut hash = cache.identity.clone();
            for token in &prompt.tokens[..count] {
                hash.update(token.0.to_le_bytes());
            }
            let key = hash.finalize().into();
            capture_key.get_or_insert(key);
            if cache.restore(key, |bytes| {
                state.ctx_cell.with_dependent_mut(|_, ctx| {
                    // SAFETY: only in-process full-state copies from an identical
                    // execution configuration and token prefix can reach this call.
                    let read = unsafe { ctx.set_state_data(bytes) };
                    if read == bytes.len() && ctx.kv_cache_seq_pos_max(0) == count as i32 - 1 {
                        true
                    } else {
                        ctx.clear_kv_cache();
                        false
                    }
                })
            }) {
                state.cur_pos = count as i32;
                prompt.cursor = count;
                *self.reuse.lock() = KvReuse::SharedPrompt(count);
                return;
            }
            count /= 2;
        }
        prompt.capture = Some(Box::new(Capture {
            cache,
            key: capture_key.unwrap(),
            boundary,
            elapsed: Duration::ZERO,
        }));
    }
}
