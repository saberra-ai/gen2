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
        Ok(tokenize_chat_prompt(&self.bundle.model, &prompt)?.len())
    }
}
