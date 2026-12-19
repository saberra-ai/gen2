use super::{Error, Power, Request, Result};
use crate::planning::{Calibration, CalibrationKey};
use sha2::{Digest, Sha256};

/// Non-sensitive profile labels supplied by the host. Change these when
/// conditions outside the load plan change.
#[derive(Clone, Copy)]
pub struct CalibrationScope<'a> {
    /// Device class, OS, driver and application/runtime build identifier.
    pub device: &'a str,
    /// Prompt family, template, cache regime, sampling overrides and validator.
    pub workload: &'a str,
}

fn fingerprint(data: impl serde::Serialize) -> Result<[u8; 32]> {
    let bytes = serde_json::to_vec(&data)
        .map_err(|_| Error::InvalidRequest("cannot encode calibration profile".into()))?;
    Ok(Sha256::digest(bytes).into())
}

impl Request {
    /// Fingerprint a verified variant in the same snapshot used by EXPLAIN.
    /// Use the expected visible length, independent of the generation limit.
    pub fn calibration_key(&self, scope: CalibrationScope<'_>, id: &str) -> Result<CalibrationKey> {
        let req = &self.requirements;
        if scope.device.trim().is_empty() || scope.workload.trim().is_empty() || req.task.is_none()
        {
            return Err(Error::InvalidRequest(
                "calibration needs device, workload and task".into(),
            ));
        }
        let output_tokens = req
            .expected_output_tokens
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                Error::InvalidRequest("calibration needs an expected output length".into())
            })?;
        let native = option_env!("GEN2_LLAMA_REVISION")
            .ok_or_else(|| Error::InvalidRequest("unknown native revision".into()))?;
        let preview = &self.observe()?.explanation;
        let power_saving = req.power == Power::Saving;
        if preview
            .host
            .power_saving
            .is_some_and(|saving| saving != power_saving)
        {
            return Err(Error::InvalidRequest(
                "calibration power mode disagrees with the host".into(),
            ));
        }
        let unavailable = || Error::InvalidRequest("calibration needs a verified GGUF plan".into());
        let a = preview
            .candidates
            .iter()
            .find(|a| a.id == id)
            .ok_or_else(unavailable)?;
        let memory = &a
            .admission
            .as_ref()
            .ok_or_else(unavailable)?
            .snapshot
            .memory;
        let candidate = self
            .candidates
            .iter()
            .find(|c| c.id == id)
            .ok_or_else(unavailable)?;
        let target = candidate.digest.ok_or_else(unavailable)?;
        let draft = match a.draft_width {
            Some(width) => Some((
                candidate
                    .draft
                    .as_ref()
                    .and_then(|d| d.digest)
                    .ok_or_else(unavailable)?,
                width,
            )),
            None => None,
        };
        let mut settings = self.variant_settings(a);
        settings.system.ctx_size = Some(memory.context_tokens);
        settings.system.dflash2 = None;
        Ok(CalibrationKey {
            environment: fingerprint((
                "gen2.llama.environment.v1",
                scope.device,
                std::env::consts::OS,
                std::env::consts::ARCH,
                env!("CARGO_PKG_VERSION"),
                native,
                cfg!(debug_assertions),
                cfg!(feature = "metal"),
                cfg!(feature = "cuda"),
                cfg!(feature = "vulkan"),
                cfg!(feature = "llama-dflash2"),
            ))?,
            workload: fingerprint((
                "gen2.workload.v1",
                scope.workload,
                req.task,
                req.required_capability_bits,
                req.reservation,
                settings.sampling,
                settings.stopping,
                settings.prompt.include_meta,
            ))?,
            variant: fingerprint((
                "gen2.gguf.variant.v1",
                target,
                draft,
                settings.system,
                memory.concurrent_sessions,
            ))?,
            context_tokens: memory.context_tokens,
            output_tokens,
            warm: a.resident,
            power_saving,
        })
    }

    /// Compare two verified variants using the current load settings and host scope.
    pub fn calibrate_verified_pair(
        self,
        table: &Calibration,
        scope: CalibrationScope<'_>,
        control: &str,
        challenger: &str,
    ) -> Result<Self> {
        let left = self.calibration_key(scope, control)?;
        let right = self.calibration_key(scope, challenger)?;
        Ok(self.calibrate_pair(table, (control, left), (challenger, right)))
    }
}
