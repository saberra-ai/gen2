use super::{BackendSession, KvReuse, Session, SessionCtxCell};
use crate::kv::{PromptCache, PromptRequest, PromptStatus};
use crate::planning::PromptInput;
use sha2::Digest;
use std::sync::Arc;
use std::time::Duration;

pub(super) struct Capture {
    cache: PromptCache,
    request: Option<Arc<PromptRequest>>,
    key: [u8; 32],
    pub(super) boundary: usize,
    pub(super) elapsed: Duration,
}

impl std::fmt::Debug for Capture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Capture")
            .field("boundary", &self.boundary)
            .field("elapsed", &self.elapsed)
            .finish_non_exhaustive()
    }
}

impl Capture {
    pub(super) fn preparing(&self) -> bool {
        self.request.is_some()
    }

    pub(super) fn save(self, cell: &SessionCtxCell) {
        cell.with_dependent(|_, ctx| {
            if ctx.kv_cache_seq_pos_max(0) != self.boundary as i32 - 1 {
                if let Some(request) = self.request {
                    request.finish(PromptStatus::Failed);
                }
                return;
            }
            let size = ctx.get_state_size();
            let write = |buf: &mut [u8]| ctx.copy_state_into(buf);
            if let Some(request) = self.request {
                self.cache
                    .prepare(&request, self.key, self.boundary, size, self.elapsed, write);
            } else {
                self.cache.capture(self.key, size, self.elapsed, write);
            }
        });
    }
}

// Each ordinary cold capture has a power-of-two key. A prepared history
// can end at any full batch. Probe both in descending order, once per key.
fn boundaries(mut power: usize, mut prepared: Option<usize>) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let count = power.max(prepared.unwrap_or(0));
        if count == 0 {
            return None;
        }
        if count == power {
            power /= 2;
        }
        if Some(count) == prepared {
            prepared = None;
        }
        Some(count)
    })
}

impl Session {
    fn stable_boundary(
        &self,
        messages: Vec<super::Message>,
        tokens_full: &[super::LlamaToken],
        user_prefix: bool,
    ) -> Result<usize, PromptStatus> {
        let mut available = tokens_full.len().saturating_sub(1);
        let render = |input| {
            let history = self
                .chat_template
                .apply_with_options(input, None, Some(self.enable_thinking), false)
                .map_err(|_| PromptStatus::Ineligible)?;
            super::tokenize_chat_prompt(&self.bundle.model, &history)
                .map_err(|_| PromptStatus::Ineligible)
        };
        let history = render(messages.clone())?;
        let common = |tokens: &[super::LlamaToken]| {
            tokens_full
                .iter()
                .zip(tokens)
                .take_while(|(a, b)| a == b)
                .count()
        };
        available = available.min(common(&history));
        if user_prefix {
            let mut extended = messages;
            let Some(last) = extended.last_mut().filter(|m| m.role == "user") else {
                return Err(PromptStatus::Ineligible);
            };
            let super::MessageBody::Content {
                content: super::MessageContent::SingleText(text),
            } = &mut last.body
            else {
                return Err(PromptStatus::Ineligible);
            };
            text.push('x');
            let more = render(extended)?;
            if more == history {
                return Err(PromptStatus::Ineligible);
            }
            available = available.min(common(&more));
        }
        Ok(available)
    }

    pub(super) fn stage_resident_prefix(
        &self,
        messages: Vec<super::Message>,
        clock: &Arc<crate::planning::ControllerClock>,
    ) -> Result<(), PromptStatus> {
        use PromptStatus::Ineligible;
        let request = clock
            .prompt
            .get()
            .filter(|r| r.resident_policy.is_some())
            .ok_or(Ineligible)?;
        let prompt = self.text_prompt.as_ref().ok_or(Ineligible)?;
        if self.as_kv_snapshot().is_none()
            || self.initial_messages_dropped != 0
            || self.enabled_tool_names.is_some()
            || self.settings.system.dflash2.is_some()
            || prompt.tools.is_some()
            || self.bundle.mtmd_ctx.is_some()
        {
            return Err(Ineligible);
        }
        let mut history = self.messages.read().clone();
        history.extend(messages);
        let messages = history;
        let rendered = self
            .chat_template
            .apply(messages.clone(), None, Some(self.enable_thinking))
            .map_err(|_| Ineligible)?;
        let mut tokens =
            super::tokenize_chat_prompt(&self.bundle.model, &rendered).map_err(|_| Ineligible)?;
        if tokens.len() >= self.ctx_size as usize {
            return Err(Ineligible);
        }
        let boundary = match request.input.get() {
            Some(PromptInput::Opening | PromptInput::Prefix(_)) => {
                self.stable_boundary(messages, &tokens, true)?
            }
            Some(PromptInput::Message(_)) => tokens.len(),
            _ => return Err(Ineligible),
        };
        let mut guard = self.state.lock();
        let state = guard.as_mut().ok_or(Ineligible)?;
        if state.microphone.is_some() || state.prefill.is_some() || state.cur_pos <= 0 {
            return Err(Ineligible);
        }
        let previous = prompt.prefilled.lock();
        let committed = previous.len() + state.generated.len();
        if state.staged.is_none() && committed != state.cur_pos as usize {
            return Err(Ineligible);
        }
        let common =
            super::TextPrompt::matching_prefix(&previous, &state.generated, committed, &tokens);
        drop(previous);
        let staged = state.staged.as_ref();
        let owner = staged.and_then(|s| s.owner.upgrade());
        let parent = owner.as_ref().and_then(|clock| clock.prompt.get());
        let retained = if request.extending() {
            let base = staged.ok_or(PromptStatus::Revoked)?.retained;
            if base > common || base == 0 {
                return Err(Ineligible);
            }
            request.extension_boundary(
                parent.ok_or(PromptStatus::Revoked)?,
                base,
                tokens[base..].iter().map(|t| t.0),
            )?
        } else {
            if parent.is_some_and(|hint| hint.owns_suffix()) {
                return Err(Ineligible);
            }
            staged.map_or(common, |s| s.retained.min(common))
        };
        if retained == 0 || retained >= boundary || retained > state.cur_pos as usize {
            return Err(Ineligible);
        }
        request.plan_resident(
            self.execution,
            boundary,
            retained,
            state.cur_pos as usize - retained,
        )?;
        let restored = state.retain_kv(retained);
        if request.extending() && restored > 0 {
            state.staged.as_mut().ok_or(Ineligible)?.extension = Some(Arc::downgrade(clock));
        } else {
            state.staged = Some(super::StagedPrefix {
                retained: restored,
                owner: Arc::downgrade(clock),
                extension: None,
            });
        }
        if restored == 0 {
            return Err(Ineligible);
        }
        tokens.truncate(boundary);
        let suffix = tokens.split_off(restored);
        request.stage(restored, suffix.iter().map(|t| t.0).collect());
        state.queue_text(
            self.id,
            &self.hooks,
            suffix,
            self.settings
                .system
                .batch_size
                .unwrap_or(super::DEFAULT_BATCH_SIZE),
        );
        Ok(())
    }

    pub(crate) fn prepare_shared_prompt(
        &self,
        cache: PromptCache,
        request: Option<Arc<PromptRequest>>,
    ) {
        if let Err(status) = self.configure_prefix(cache, request.as_ref())
            && let Some(request) = request
        {
            request.finish(status);
        }
    }

    fn configure_prefix(
        &self,
        mut cache: PromptCache,
        request: Option<&Arc<PromptRequest>>,
    ) -> Result<(), PromptStatus> {
        if self.as_kv_snapshot().is_none()
            || self.initial_messages_dropped != 0
            || self.enabled_tool_names.is_some()
            || self.settings.system.dflash2.is_some()
            || self.kv_reuse() != KvReuse::Cold
        {
            return Err(PromptStatus::Ineligible);
        }
        let mut state = self.state.lock();
        let Some(state) = state.as_mut() else {
            return Err(PromptStatus::Ineligible);
        };
        let Some(prompt) = state.prefill.as_mut() else {
            return Err(PromptStatus::Ineligible);
        };
        if state.cur_pos != 0 || prompt.cursor != 0 || state.microphone.is_some() {
            return Err(PromptStatus::Ineligible);
        }
        // Always decode the final input token to regenerate the logits.
        const MIN: usize = 32;
        if prompt.tokens.len() <= MIN {
            return Err(PromptStatus::Ineligible);
        }
        let messages = self.messages.read();
        if messages.iter().any(|m| {
            !matches!(m.role.as_str(), "user" | "system" | "assistant")
                || matches!(m.body, crate::types::message::MessageBody::Tool { .. })
        }) {
            return Err(PromptStatus::Ineligible);
        }
        let systems = messages
            .iter()
            .filter(|m| m.role == "system")
            .collect::<Vec<_>>();
        let Ok(identity) = serde_json::to_vec(&(&self.settings.system, systems)) else {
            return Err(PromptStatus::Ineligible);
        };
        // Quantized CPU kernels can round differently for different batch
        // shapes. Reproduce cold batch boundaries on every restored suffix.
        prompt.aligned_batches = true;
        prompt.limit = 1usize << prompt.capacity.min(MIN).ilog2();
        cache.identity.update(self.execution);
        cache.identity.update(sha2::Sha256::digest(identity));
        let mut available = prompt.tokens.len() - 1;
        if let Some(request) = request {
            available = self.stable_boundary(
                messages.clone(),
                &prompt.tokens,
                matches!(request.input.get(), Some(PromptInput::Prefix(_))),
            )?;
            if available < MIN {
                return Err(PromptStatus::Ineligible);
            }
        }
        let boundary = if request.is_some() {
            available - available % prompt.limit
        } else {
            1usize << available.ilog2()
        };
        let key_at = |count| {
            let mut hash = cache.identity.clone();
            for token in &prompt.tokens[..count] {
                hash.update(token.0.to_le_bytes());
            }
            hash.finalize().into()
        };
        let capture_key = key_at(boundary);
        if request.is_some() && cache.resident(capture_key) {
            return Err(PromptStatus::Resident);
        }
        let prepared = cache
            .prepared_tokens
            .filter(|&n| n <= available && n.is_multiple_of(prompt.limit));
        let mut restore = |count, bytes: &[u8]| {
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
        };
        if let Some(request) = request {
            if request.extending() {
                let count = prepared
                    .filter(|&n| n < boundary)
                    .ok_or(PromptStatus::Ineligible)?;
                cache.restore_parent(request, key_at(count), count, boundary, |bytes| {
                    restore(count, bytes)
                })?;
                state.cur_pos = count as i32;
                prompt.cursor = count;
            } else {
                cache.plan_capture(request, boundary)?;
            }
        } else {
            for count in boundaries(boundary, prepared).take_while(|&n| n >= MIN) {
                let key = if count == boundary {
                    capture_key
                } else {
                    key_at(count)
                };
                if cache.restore(key, |bytes| restore(count, bytes)) {
                    state.cur_pos = count as i32;
                    prompt.cursor = count;
                    *self.reuse.lock() = KvReuse::SharedPrompt(count);
                    return Ok(());
                }
            }
        }
        prompt.capture = Some(Box::new(Capture {
            cache,
            request: request.cloned(),
            key: capture_key,
            boundary,
            elapsed: Duration::ZERO,
        }));
        Ok(())
    }
}

#[test]
fn prepared_boundary_interleaves_with_ordinary_checkpoints() {
    let keys = |n| {
        boundaries(256, n)
            .take_while(|&c| c >= 32)
            .collect::<Vec<_>>()
    };
    assert_eq!(keys(Some(384)), [384, 256, 128, 64, 32]);
    assert_eq!(keys(Some(192)), [256, 192, 128, 64, 32]);
    assert_eq!(keys(Some(128)), keys(None));
}

#[cfg(test)]
fn small_context() -> crate::backend::llama::Engine {
    use crate::backend::llama::Engine;
    use crate::engine::{LoadRequest, Settings};
    let engine = Engine::new();
    let mut settings = Settings::default();
    settings.system.ctx_size = Some(512);
    engine.upload_settings(settings).unwrap();
    engine
        .load_model(LoadRequest {
            model_path: std::env::var_os("PIO_TEST_MODEL").unwrap().into(),
            ..Default::default()
        })
        .unwrap();
    engine
}

#[test]
#[ignore = "requires a local text GGUF in PIO_TEST_MODEL"]
fn a_staged_input_is_never_a_conversation_snapshot() {
    let engine = small_context();
    for input in [
        PromptInput::Opening,
        PromptInput::Prefix(1),
        PromptInput::Message(1),
    ] {
        check_snapshot_fence(&engine, input);
    }
}

#[cfg(test)]
fn check_snapshot_fence(engine: &crate::backend::llama::Engine, input: PromptInput<usize>) {
    use crate::Message;
    use crate::engine::ExecError;
    use crate::kv::{Cache, KvLoadSpec, KvSaveSpec};
    use crate::session_rt::SessionSpec;

    let session = engine
        .start_session(SessionSpec {
            messages: vec![Message::user("Name one fruit.")],
            ..Default::default()
        })
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("committed.kv");
    session
        .save_cache(KvSaveSpec::ToPath(path.clone()))
        .unwrap();
    let original = std::fs::read(&path).unwrap();
    let clock = Arc::new(crate::planning::ControllerClock::default());
    let request = Cache::default().new_prompt_request(Some(Default::default()));
    request.input.set(input).unwrap();
    clock.prompt.set(request.clone()).unwrap();
    let mut messages = vec![
        Message::assistant_structured("apple", None),
        Message::user(if input == PromptInput::Opening {
            ""
        } else {
            "What other fruits are in season?"
        }),
    ];
    session
        .stage_resident_prefix(messages.clone(), &clock)
        .unwrap();
    session.finish_prefill(&Default::default()).unwrap();
    request.publish_resident();
    assert_eq!(request.report().unwrap().status, PromptStatus::Prepared);
    for revoke in [false, true] {
        if revoke {
            request.revoke();
        }
        assert!(session.snapshot_size().is_none());
        assert!(matches!(
            session.save_cache(KvSaveSpec::ToPath(path.clone())),
            Err(ExecError::FeatureUnsupported(_))
        ));
        assert_eq!(std::fs::read(&path).unwrap(), original);
        assert!(matches!(
            session.load_cache(KvLoadSpec::Strict(path.clone())),
            Err(ExecError::FeatureUnsupported(_))
        ));
        assert!(session.pull(Default::default()).is_err());
    }
    messages[1] = Message::user("What color is it?");
    session.append_messages(messages).unwrap();
    assert!(session.snapshot_size().is_some());
    session.save_cache(KvSaveSpec::InMemory).unwrap();
}

#[test]
#[ignore = "requires a local text GGUF in PIO_TEST_MODEL"]
fn resident_continuation_reserves_the_new_output_limit() {
    let engine = small_context();
    for input in [
        PromptInput::Opening,
        PromptInput::Prefix(1),
        PromptInput::Message(1),
    ] {
        check_output_reserve(&engine, input);
    }
}

#[cfg(test)]
fn check_output_reserve(engine: &crate::backend::llama::Engine, input: PromptInput<usize>) {
    use crate::Message;
    use crate::session_rt::SessionSpec;
    let session = engine
        .start_session(SessionSpec {
            messages: vec![
                Message::user(" apple".repeat(214)),
                Message::assistant_structured("Fruit.", None),
                Message::user("Name a color."),
            ],
            ..Default::default()
        })
        .unwrap();
    let clock = Arc::new(crate::planning::ControllerClock::default());
    let request = crate::kv::Cache::default().new_prompt_request(Some(Default::default()));
    request.input.set(input).unwrap();
    clock.prompt.set(request.clone()).unwrap();
    let reply = Message::assistant_structured("Red.", None);
    session
        .stage_resident_prefix(
            vec![
                reply.clone(),
                Message::user(if input == PromptInput::Opening {
                    ""
                } else {
                    "What other colors are there?"
                }),
            ],
            &clock,
        )
        .unwrap();
    session.finish_prefill(&Default::default()).unwrap();
    request.publish_resident();
    assert_eq!(request.report().unwrap().status, PromptStatus::Prepared);
    let dropped = session
        .append_turn(vec![reply], &Default::default(), false, Some(256))
        .unwrap();
    assert!(dropped > 0);
    assert_eq!(
        session.kv_reuse(),
        KvReuse::Miss(crate::kv::KvMiss::Truncated)
    );
}
