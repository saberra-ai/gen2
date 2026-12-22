use crate::bundle::ModelMeta;
use crate::engine::{Capabilities, GpuOffload};
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::mtmd::MtmdContext;

pub struct ModelBundle {
    pub(super) tokens: super::tokenizer_adapter::TokenCache,
    pub(super) chat_template:
        once_cell::sync::OnceCell<crate::backend::common::chat_template::ChatTemplate>,
    pub(super) text_end: std::sync::OnceLock<Option<llama_cpp_2::token::LlamaToken>>,
    pub(crate) grammar: crate::backend::common::grammar::GrammarOwner,
    #[cfg(feature = "llama-dflash2")]
    pub(crate) draft: Option<super::dflash2::DraftModel>,
    pub model: LlamaModel,
    pub capabilities: Capabilities,
    pub meta: ModelMeta,
    /// Shared F16 geometry cost read from this owned native model after load.
    /// This covers attention arithmetic, not native workspace measurement.
    pub(crate) context_kv_bytes_per_token: u64,
    pub mtmd_ctx: Option<MtmdContext>,
    pub mtmd_marker: Option<String>,
    /// Where the weights went, as the load placed them.
    pub offload: GpuOffload,
    #[cfg(feature = "resource-audit")]
    pub(crate) _owner: crate::advanced::ownership::Owner,
}

impl std::fmt::Debug for ModelBundle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut ds = f.debug_struct("ModelBundle");
        ds.field("capabilities", &self.capabilities)
            .field("meta", &self.meta)
            .field("offload", &self.offload);
        {
            ds.field("has_mtmd", &self.mtmd_ctx.is_some());
        }
        ds.finish()
    }
}

#[cfg(feature = "llama-prompt-lookup")]
impl ModelBundle {
    pub(super) fn supports_prompt_lookup(&self) -> bool {
        use crate::backend::common::speculative::LOOKUP_VOCAB_LIMIT;
        let Some(arch @ ("llama" | "qwen3")) = self.meta.architecture.as_deref() else {
            return false;
        };
        self.mtmd_ctx.is_none()
            && (1..=LOOKUP_VOCAB_LIMIT as i32).contains(&self.model.n_vocab())
            && !self.model.is_recurrent()
            && !self.model.is_hybrid()
            && match self
                .model
                .meta_val_str(&format!("{arch}.attention.sliding_window"))
            {
                Ok(value) => value == "0",
                Err(llama_cpp_2::MetaValError::NegativeReturn(_)) => true,
                Err(_) => false,
            }
    }
}
