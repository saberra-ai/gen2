//! Choose between equivalent, already admitted local models.
use super::{Error, Model, ModelId, Result, Runtime};
use crate::model::{RequestCapabilities, RequestSupport};
use crate::planning::{Costs, Power};
use std::{collections::HashSet, time::Duration};

/// One local alternative at inspection time. An evicted model needs fresh admission.
#[derive(Debug, Clone)]
pub struct ResidentEstimate {
    pub id: ModelId,
    pub support: RequestSupport,
    pub completion: Duration,
    pub energy_microjoules: Option<u64>,
}

/// A snapshot of the runtime's choice. No weights are pinned by the preview.
/// Execution still performs normal residency and request checks.
#[derive(Debug)]
pub struct ResidentPlan<'a> {
    pub selected: Option<&'a Model>,
    pub alternatives: Vec<ResidentEstimate>,
    pub power: Power,
    pub ranked_by_energy: bool,
}

impl Runtime {
    /// Rank interchangeable local models with measurements for the same workload.
    /// Costs must include the entire turn's energy for the expected length.
    /// With low power enabled, prefer known lower energy. When no eligible
    /// measurement includes energy, rank by latency. Ties use the model ID.
    ///
    /// This may wait for a native request capability check. Use a worker.
    /// No model is loaded, restored or probed by generating synthetic text.
    pub fn select_resident<'a>(
        &self,
        models: &[(&'a Model, Costs)],
        required: RequestCapabilities,
        expected_tokens: u32,
        power: Power,
    ) -> Result<ResidentPlan<'a>> {
        if models.is_empty() || expected_tokens == 0 {
            return Err(Error::InvalidRequest(
                "provide local models and a positive output length".into(),
            ));
        }
        let mut ids = HashSet::new();
        let mut alternatives = Vec::with_capacity(models.len());
        for &(model, costs) in models {
            if !model.belongs_to(&self.inner)
                || !model.loaded().source.is_local()
                || !ids.insert(model.id())
            {
                return Err(Error::InvalidRequest(
                    "expected distinct local models from this runtime".into(),
                ));
            }
            let completion = costs
                .completion(expected_tokens, Duration::ZERO)
                .ok_or_else(|| Error::InvalidRequest("completion estimate overflow".into()))?;
            let support = if model.loaded().is_resident() {
                model.check_request(required)?
            } else {
                RequestSupport::RequiresLoad
            };
            alternatives.push(ResidentEstimate {
                id: model.id(),
                support,
                completion,
                energy_microjoules: costs.energy_microjoules,
            });
        }
        let host = self.host_state();
        let power = if host.power_saving == Some(true) {
            Power::Saving
        } else {
            power
        };
        let eligible = alternatives
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.support == RequestSupport::Supported);
        let ranked_by_energy = power == Power::Saving
            && eligible
                .clone()
                .any(|(_, entry)| entry.energy_microjoules.is_some());
        let selected = eligible
            .min_by_key(|(_, entry)| {
                let energy = if ranked_by_energy {
                    entry.energy_microjoules
                } else {
                    None
                };
                (energy.is_none(), energy, entry.completion, entry.id)
            })
            .map(|(i, _)| models[i].0);
        Ok(ResidentPlan {
            selected,
            alternatives,
            power,
            ranked_by_energy,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{planning::HostSignals, test_support::Script};

    fn costs(first: u64, per: u64, energy_microjoules: Option<u64>) -> Costs {
        Costs {
            first_visible: Duration::from_millis(first),
            per_token: Duration::from_millis(per),
            energy_microjoules,
        }
    }

    #[test]
    fn short_long_and_battery_choose_different_resident_models() {
        let rt = Runtime::new().unwrap();
        let a = rt.scripted_in(Script::new(), 0);
        let b = rt.scripted_in(Script::new(), 0);
        let models = [
            (&a, costs(100, 50, Some(40))),
            (&b, costs(300, 10, Some(65))),
        ];
        let pick = |n| {
            rt.select_resident(&models, RequestCapabilities::empty(), n, Power::Balanced)
                .unwrap()
        };
        assert_eq!(pick(1).selected.unwrap().id(), a.id());
        assert_eq!(pick(30).selected.unwrap().id(), b.id());
        let mut signals = HostSignals::at(std::time::Instant::now());
        signals.power_saving = Some(true);
        rt.update_host_signals(signals);
        assert!(pick(30).ranked_by_energy);
        assert_eq!(pick(30).selected.unwrap().id(), a.id());
    }

    #[test]
    fn capabilities_and_residency_limit_choices_without_restoring() {
        let rt = Runtime::new().unwrap();
        let caps = RequestCapabilities::IMAGES;
        let a = rt.scripted_in(Script::new().request_caps(caps), 0);
        let b = rt.scripted_in(Script::new(), 0);
        let models = [(&a, costs(10, 5, None)), (&b, costs(1, 1, Some(1)))];
        let pick = || rt.select_resident(&models, caps, 1, Power::Saving).unwrap();
        assert_eq!(pick().selected.unwrap().id(), a.id());
        assert!(!pick().ranked_by_energy);
        rt.evict(&a).unwrap();
        assert!(pick().selected.is_none());
        assert!(!rt.residency().is_resident(a.id()));
        assert!(
            rt.select_resident(&[models[0], models[0]], caps, 1, Power::Saving)
                .is_err()
        );
        assert!(
            Runtime::new()
                .unwrap()
                .select_resident(&models, caps, 1, Power::Saving)
                .is_err()
        );
    }
}
