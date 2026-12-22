//! `SessionTokenizer` adapter for llama-cpp.
//!
//! Sessions share the model's compiled template. Rendering and token counting
//! still use each session's messages, tools and thinking policy.

use std::sync::Arc;

use super::bundle::ModelBundle;
use super::session::tokenize_chat_prompt;
use crate::backend::common::chat_template::ChatTemplate;
use crate::backend::traits::SessionTokenizer;
use crate::engine::ExecError;
use crate::types::message::Message;

pub(crate) struct LlamaSessionTokenizer {
    pub(crate) bundle: Arc<ModelBundle>,
    pub(crate) chat_template: ChatTemplate,
    pub(super) tools: Option<super::session::PromptTools>,
    pub(super) enable_thinking: bool,
}

impl SessionTokenizer for LlamaSessionTokenizer {
    fn count_tokens(&self, messages: &[Message]) -> Result<usize, ExecError> {
        let prompt = self
            .chat_template
            .apply(
                messages.to_vec(),
                self.tools.clone(),
                Some(self.enable_thinking),
            )
            .map_err(ExecError::Other)?;
        Ok(self.bundle.prompt_tokens(&prompt)?.len())
    }
}

use llama_cpp_2::token::LlamaToken;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::collections::VecDeque;

type TokenRow = ([u8; 32], Arc<Vec<LlamaToken>>);

/// Bounded by both allocation and row count. Off by default because token IDs
/// are reversible. The lifetime and vocabulary are the owning model's.
pub(super) struct TokenCache {
    limit: usize,
    rows: Mutex<VecDeque<TokenRow>>,
}

impl Default for TokenCache {
    fn default() -> Self {
        let limit = std::env::var("GEN2_TOKEN_CACHE_BYTES")
            .ok()
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(0)
            .min(1024 * 1024);
        Self {
            limit,
            rows: Mutex::default(),
        }
    }
}

impl TokenCache {
    fn get(
        &self,
        prompt: &str,
        tokenize: impl FnOnce() -> Result<Vec<LlamaToken>, ExecError>,
    ) -> Result<Arc<Vec<LlamaToken>>, ExecError> {
        if self.limit == 0 {
            return tokenize().map(Arc::new);
        }
        let key = Sha256::digest(prompt.as_bytes()).into();
        {
            let mut rows = self.rows.lock();
            if let Some(index) = rows.iter().position(|(k, _)| *k == key) {
                let row = rows.remove(index).unwrap();
                let tokens = row.1.clone();
                rows.push_front(row);
                return Ok(tokens);
            }
        }
        let tokens = Arc::new(tokenize()?);
        let size = |tokens: &Vec<LlamaToken>| tokens.capacity() * std::mem::size_of::<LlamaToken>();
        if size(&tokens) <= self.limit {
            let mut rows = self.rows.lock();
            rows.retain(|(k, _)| *k != key);
            let mut total = rows.iter().map(|(_, t)| size(t)).sum::<usize>() + size(&tokens);
            while rows.len() >= 32 || total > self.limit {
                total -= size(&rows.pop_back().unwrap().1);
            }
            rows.push_front((key, tokens.clone()));
        }
        Ok(tokens)
    }
}

impl ModelBundle {
    pub(super) fn prompt_tokens(&self, prompt: &str) -> Result<Arc<Vec<LlamaToken>>, ExecError> {
        self.tokens
            .get(prompt, || tokenize_chat_prompt(&self.model, prompt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn token_cache_shares_hits_evicts_before_overflow_and_never_mutates_leases() {
        let cache = TokenCache {
            limit: 4,
            rows: Mutex::default(),
        };
        let first = cache.get("first", || Ok(vec![LlamaToken(1)])).unwrap();
        let hit = cache.get("first", || panic!("retokenized hit")).unwrap();
        assert!(Arc::ptr_eq(&first, &hit));
        cache.get("second", || Ok(vec![LlamaToken(2)])).unwrap();
        let again = cache.get("first", || Ok(vec![LlamaToken(1)])).unwrap();
        assert!(!Arc::ptr_eq(&first, &again));
        assert_eq!(first[0], LlamaToken(1));
        cache.get("large", || Ok(vec![LlamaToken(3); 128])).unwrap();
        assert_eq!(cache.rows.lock().len(), 1);
    }
}
