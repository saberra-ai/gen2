use crate::api::runtime::planning::Artifact;
use crate::engine::{DraftConfig, ExecError, SystemSettings};
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams, LlamaContextType};
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::{LlamaModel, params::LlamaModelParams};
use llama_cpp_2::speculative::{MtpSpeculative, MtpSpeculativeParams};
use parking_lot::Mutex;
use std::sync::Arc;

/// Compare each completed block to ordinary work for its anchor and
/// accepted prefix. One slow block can be startup or scheduling noise.
pub(super) struct DraftFeedback {
    per_token: std::time::Duration,
    pub(super) limit: usize,
    ceiling: usize,
    streak: i8,
    cooldown: u8,
}

impl DraftFeedback {
    pub(super) fn new(per_token: std::time::Duration, limit: usize) -> Self {
        Self {
            per_token,
            limit,
            ceiling: limit,
            streak: 0,
            cooldown: 0,
        }
    }

    pub(super) fn next_limit(&mut self) -> usize {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return 0;
        }
        self.limit = self.limit.max(1);
        self.limit
    }

    pub(super) fn observe(&mut self, accepted: usize, elapsed_us: u64) {
        let ordinary = self.per_token.saturating_mul(accepted as u32 + 1);
        if std::time::Duration::from_micros(elapsed_us) >= ordinary {
            self.streak = self.streak.min(0) - 1;
        } else if accepted == self.limit {
            self.streak = self.streak.max(0) + 1;
        } else {
            self.streak = 0;
        }
        match self.streak {
            -2 => {
                self.limit /= 2;
                if self.limit == 0 {
                    // Keep ordinary decoding cheap, then probe the smallest width.
                    self.cooldown = 8;
                }
            }
            2 => self.limit = (2 * self.limit).min(self.ceiling),
            _ => return,
        }
        self.streak = 0;
        tracing::debug!(target: "gen2::llama::draft", accepted, elapsed_us,
            proposal_limit = self.limit, "updated draft verification width");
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
    for _ in 0..8 {
        assert_eq!(feedback.next_limit(), 0);
    }
    for width in [1, 2, 4, 5] {
        assert_eq!(feedback.next_limit(), width);
        feedback.observe(width, 1);
        feedback.observe(width, 1);
    }
    assert_eq!(feedback.next_limit(), 5);
}

struct External {
    file: Artifact,
    gpu_layers: Option<u32>,
    weights: Mutex<Option<Arc<LlamaModel>>>,
}

enum Source {
    DFlash2(External),
    Standard(External),
    Mtp,
}

pub(crate) struct DraftModel {
    source: Source,
    pub max_tokens: usize,
    pub block_size: usize,
}

impl DraftModel {
    pub fn load(
        backend: &LlamaBackend,
        target: &LlamaModel,
        settings: &SystemSettings,
        params: &LlamaModelParams,
        gpu_layers: Option<u32>,
    ) -> Result<Option<Self>, ExecError> {
        let Some(max_tokens) = settings.draft_width() else {
            return Ok(None);
        };
        let Some(path) = settings.draft_path() else {
            if !target.has_qwen35_mtp() {
                return Err(ExecError::InvalidModelFile(
                    "MTP needs a Qwen3.5 GGUF with a loaded NextN head".into(),
                ));
            }
            return Ok(Some(Self {
                source: Source::Mtp,
                max_tokens,
                block_size: max_tokens + 1,
            }));
        };
        let file = Artifact::read(path)
            .ok_or_else(|| ExecError::InvalidModelFile("missing draft model".into()))?;
        let external = |model| External {
            file,
            gpu_layers,
            weights: Mutex::new(Some(Arc::new(model))),
        };
        let model = LlamaModel::load_from_file(backend, path, params)
            .map_err(|e| ExecError::Other(e.into()))?;
        if matches!(settings.draft, Some(DraftConfig::Standard { .. })) {
            if model.is_hybrid() || model.is_recurrent() || !model.is_draft_compatible_with(target)
            {
                return Err(ExecError::InvalidModelFile(
                    "standard drafting needs a non-recurrent decoder with a matching vocabulary"
                        .into(),
                ));
            }
            return Ok(Some(Self {
                source: Source::Standard(external(model)),
                max_tokens,
                block_size: max_tokens + 1,
            }));
        }
        let metadata = |key| {
            model
                .meta_val_str(key)
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0)
        };
        let block_size = metadata("dflash.block_size");
        if metadata("dflash.selector_top_k") == 0 || block_size <= max_tokens {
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
        Ok(Some(Self {
            source: Source::DFlash2(external(model)),
            max_tokens,
            block_size,
        }))
    }

    fn external(&self) -> Option<&External> {
        match &self.source {
            Source::Standard(external) | Source::DFlash2(external) => Some(external),
            Source::Mtp => None,
        }
    }

    pub(super) fn release_idle(&self) -> bool {
        let Some(external) = self.external() else {
            return false;
        };
        let mut weights = external.weights.lock();
        if weights
            .as_ref()
            .is_some_and(|model| Arc::strong_count(model) == 1)
        {
            weights.take();
            return true;
        }
        false
    }

    pub(super) fn acquire(
        &self,
        backend: &LlamaBackend,
    ) -> Result<Option<Arc<LlamaModel>>, ExecError> {
        let Some(external) = self.external() else {
            return Ok(None);
        };
        let mut weights = external.weights.lock();
        if weights.is_none() {
            if !external.file.current() {
                return Err(ExecError::InvalidModelFile(
                    "draft model changed since admission".into(),
                ));
            }
            let params = super::loader::weight_params(external.gpu_layers)?;
            let model = LlamaModel::load_from_file(backend, &external.file.path, &params)
                .map_err(|e| ExecError::Other(e.into()))?;
            *weights = Some(Arc::new(model));
        }
        Ok(weights.clone())
    }

    pub(super) fn contexts<'a>(
        &'a self,
        backend: &LlamaBackend,
        model: &'a LlamaModel,
        external: Option<&'a LlamaModel>,
        params: LlamaContextParams,
    ) -> Result<MtpSpeculative<'a>, ExecError> {
        let width = self.max_tokens as u32;
        let rows = width + 1;
        let target = model
            .new_context(
                backend,
                params
                    .clone()
                    .with_n_rs_seq(width)
                    .with_output_limits(rows, rows),
            )
            .map_err(|e| ExecError::Other(e.into()))?;
        let params = params
            .with_n_rs_seq(0)
            .with_type_k(KvCacheType::F16)
            .with_type_v(KvCacheType::F16)
            .with_output_limits(rows, rows);
        let (draft_model, params) = match &self.source {
            Source::DFlash2(_) | Source::Standard(_) => {
                (external.ok_or(ExecError::ModelNotLoaded)?, params)
            }
            Source::Mtp => (model, params.with_context_type(LlamaContextType::Mtp)),
        };
        let draft = draft_model
            .new_context_with_ctx_other(backend, params, &target)
            .map_err(|e| ExecError::Other(e.into()))?;
        match self.source {
            Source::Mtp => MtpSpeculative::new(
                target,
                draft,
                MtpSpeculativeParams {
                    n_max: width as i32,
                    ..Default::default()
                },
            ),
            Source::Standard(_) => MtpSpeculative::new_standard(target, draft, self.max_tokens),
            Source::DFlash2(_) => MtpSpeculative::new_dflash2(target, draft, self.max_tokens),
        }
        .map_err(|e| ExecError::Other(e.into()))
    }
}
