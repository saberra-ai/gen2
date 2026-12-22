//! A common, path-free read model. A descriptor is never load authority.
use super::{Artifact, Candidate, Error, Model, Result};
use crate::api::fit::ModelInfo;
use serde::Serialize;

#[derive(Debug, Default, Clone, Serialize)]
#[non_exhaustive]
pub struct ModelDescriptor {
    pub architecture: Option<String>,
    pub quantization: Option<String>,
    pub parameters: Option<u64>,
    pub file_bytes: Option<u64>,
    pub training_context: Option<u32>,
    /// A declaration from the approved catalog. Verification is separate.
    pub expected_sha256: Option<String>,
    pub verification_pending: bool,
    pub requested_gpu_layers: Option<u32>,
    pub allocated_context: Option<u32>,
    pub offloaded_layers: Option<u32>,
    pub resident: bool,
}

impl From<&ModelInfo> for ModelDescriptor {
    fn from(header: &ModelInfo) -> Self {
        Self {
            architecture: header.architecture.clone(),
            quantization: header.quantization.clone(),
            parameters: header.parameters,
            file_bytes: Some(header.file_bytes),
            training_context: header.train_context,
            ..Self::default()
        }
    }
}

impl Candidate {
    /// Inspect the catalog entry and its header without loading native weights.
    /// An indexed entry can still require verification at load time.
    pub fn descriptor(&self) -> Result<ModelDescriptor> {
        let file = self
            .approved
            .as_ref()
            .ok_or_else(|| Error::Load("missing catalog file".into()))?;
        if self.header.get().is_none() {
            let header = ModelInfo::read(&self.path)?;
            if Artifact::read(&self.path).as_ref() != Some(file) {
                return Err(Error::Load("catalog entry changed".into()));
            }
            let _ = self.header.set(header);
        }
        if Artifact::read(&self.path).as_ref() != Some(file) {
            return Err(Error::Load("catalog entry changed".into()));
        }
        let mut view = ModelDescriptor::from(self.header.get().expect("header initialized"));
        view.expected_sha256 = self.digest.map(hex::encode);
        view.verification_pending = self.indexed.as_ref().is_some_and(|v| v.pending());
        view.requested_gpu_layers = self.gpu_layers;
        Ok(view)
    }
}

impl Model {
    /// Combine the original header, if present, with observed native placement.
    /// Unknowns stay absent. A released model has no active placement.
    pub fn descriptor(&self) -> ModelDescriptor {
        let loaded = self.loaded();
        let mut view = loaded
            .header
            .as_ref()
            .map(ModelDescriptor::from)
            .unwrap_or_default();
        view.resident = loaded.is_resident();
        if view.resident {
            let info = self.info();
            view.architecture = info.architecture.or(view.architecture);
            view.allocated_context = info.context_window;
            view.offloaded_layers = info.offload.map(|v| v.layers);
        }
        view
    }
}
