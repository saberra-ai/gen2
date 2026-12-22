use crate::engine::{DFlash2Config, ExecError};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::{LlamaModel, params::LlamaModelParams};

/// Compare each completed block to ordinary work for its anchor and
/// accepted prefix. One slow block can be startup or scheduling noise.
pub(super) struct DraftFeedback {
    per_token: std::time::Duration,
    pub(super) limit: usize,
    last_lost: bool,
}

impl DraftFeedback {
    pub(super) fn new(per_token: std::time::Duration, limit: usize) -> Self {
        Self {
            per_token,
            limit,
            last_lost: false,
        }
    }

    pub(super) fn observe(&mut self, accepted: usize, elapsed_us: u64) {
        let ordinary = self.per_token.saturating_mul(accepted as u32 + 1);
        let lost = std::time::Duration::from_micros(elapsed_us) >= ordinary;
        if lost && self.last_lost {
            self.limit /= 2;
            self.last_lost = false;
            tracing::debug!(target: "gen2::llama::draft", accepted, elapsed_us,
                proposal_limit = self.limit, "reduced DFlash2 verification width");
        } else {
            self.last_lost = lost;
        }
    }
}

#[test]
fn a_win_resets_the_streak_and_sustained_losses_stop_proposals() {
    let mut feedback = DraftFeedback::new(std::time::Duration::from_micros(10), 5);
    feedback.observe(0, 40);
    feedback.observe(4, 40);
    feedback.observe(0, 10);
    assert_eq!(feedback.limit, 5);
    for expected in [2, 2, 1, 1, 0] {
        feedback.observe(0, 11);
        assert_eq!(feedback.limit, expected);
    }
    feedback.observe(0, 1);
    assert_eq!(feedback.limit, 0);
}

pub(crate) struct DraftModel {
    pub model: LlamaModel,
    pub config: DFlash2Config,
    pub block_size: usize,
}

impl DraftModel {
    pub fn load(
        backend: &LlamaBackend,
        target: &LlamaModel,
        config: &DFlash2Config,
        params: &LlamaModelParams,
    ) -> Result<Self, ExecError> {
        let model = LlamaModel::load_from_file(backend, &config.model_path, params)
            .map_err(|e| ExecError::Other(e.into()))?;
        let selector = model
            .meta_val_str("dflash.selector_top_k")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let block = model
            .meta_val_str("dflash.block_size")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        if selector == 0 || block <= config.max_tokens {
            return Err(ExecError::InvalidModelFile(
                "not a DFlash2 draft, or proposal size exceeds its trained block".into(),
            ));
        }
        if !model.is_dflash2_compatible_with(target) {
            return Err(ExecError::InvalidModelFile(
                "DFlash2 target and draft vocabulary, dimensions or extraction layers do not match"
                    .into(),
            ));
        }
        Ok(Self {
            model,
            config: config.clone(),
            block_size: block,
        })
    }
}
