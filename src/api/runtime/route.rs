//! One workload, a bounded set of host-approved local alternatives and their
//! observed transition costs. A snapshot contains no paths or user inputs.
use super::{Error, Model, ModelSourceKind, Result, Runtime};
use crate::{
    FailureKind, Response,
    model::{RequestCapabilities, RequestSupport},
    planning::{Costs, Power, ProcessEnergy},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

/// A measured or initial estimate for a specific model and workload.
/// first_visible and per_token exclude loading. Energy covers the complete turn.
#[derive(Clone, Debug)]
pub struct LocalVariant {
    pub id: String,
    pub backend: String,
    pub required_mb: u64,
    pub supported: RequestCapabilities,
    pub startup: Duration,
    pub warm: Costs,
}

struct Entry {
    path: PathBuf,
    variant: LocalVariant,
    model: Option<Model>,
    // Cold shader/setup stalls cannot train a resident forecast.
    samples: [Option<Costs>; 4],
    energy_tokens: [u32; 4],
    artifact: Option<super::planning::Artifact>,
    cold: Option<Duration>,
}

/// Inputs frozen at decision time. Replaying this record performs no I/O.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteSnapshot {
    pub version: u32,
    pub available_mb: u64,
    pub expected_tokens: u32,
    pub saving: bool,
    pub candidates: Vec<RouteEstimate>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteEstimate {
    pub id: String,
    pub backend: String,
    pub supported: bool,
    pub resident: bool,
    pub additional_mb: u64,
    pub transition: Duration,
    pub first_visible: Duration,
    pub per_token: Duration,
    pub energy_microjoules: Option<u64>,
}

impl RouteEstimate {
    pub fn completion(&self, tokens: u32) -> Option<Duration> {
        self.transition
            .checked_add(self.first_visible)?
            .checked_add(self.per_token.checked_mul(tokens.checked_sub(1)?)?)
    }
}

impl RouteSnapshot {
    /// Run the same ranking after changing memory, power or expected length.
    /// This can never turn a deserialized snapshot into a load authorization.
    pub fn ranked(&self) -> Vec<&RouteEstimate> {
        if self.version != 1 || self.expected_tokens == 0 {
            return vec![];
        }
        let mut eligible: Vec<_> = self
            .candidates
            .iter()
            .filter(|v| v.supported && v.additional_mb <= self.available_mb)
            .filter_map(|v| Some((v, v.completion(self.expected_tokens)?)))
            .collect();
        let comparable =
            self.saving && eligible.iter().all(|(v, _)| v.energy_microjoules.is_some());
        eligible.sort_by_key(|(v, time)| {
            let energy = if comparable {
                v.energy_microjoules
            } else {
                None
            };
            (
                energy.is_none(),
                energy,
                *time,
                !v.resident,
                v.additional_mb,
                &v.id,
            )
        });
        eligible.into_iter().map(|(v, _)| v).collect()
    }
}

/// A completed generation with the decision and the actual local choice.
#[derive(Debug)]
pub struct RoutedReply {
    pub response: Response,
    pub snapshot: RouteSnapshot,
    pub selected: String,
    pub failed_loads: Vec<(String, FailureKind)>,
    pub setup: Duration,
    pub elapsed: Duration,
    pub energy_microjoules: Option<u64>,
}

impl RoutedReply {
    pub fn microjoules_per_token(&self) -> Option<f64> {
        let count = std::num::NonZeroU32::new(self.response.usage().completion_tokens)?;
        Some(self.energy_microjoules? as f64 / f64::from(count.get()))
    }
}

/// One router per workload and device. All entries must be approved substitutes.
/// Register immutable host-controlled files or bundle directories. Paths never
/// enter Hub resolution. Observations live only for this router's lifetime.
pub struct LocalRouter {
    runtime: Runtime,
    entries: BTreeMap<String, Entry>,
    last: Option<String>,
    transitions: BTreeMap<(String, String), Duration>,
}

impl Runtime {
    pub fn local_router(&self) -> LocalRouter {
        LocalRouter {
            runtime: self.clone(),
            entries: BTreeMap::new(),
            last: None,
            transitions: BTreeMap::new(),
        }
    }
}

fn average(previous: Option<Duration>, current: Duration) -> Duration {
    previous.map_or(current, |p| p / 2 + current / 2)
}

impl LocalRouter {
    /// Register an approved built-in or plugin model. Reject a mismatch between
    /// the claimed backend and the one this runtime would actually use.
    pub fn register(&mut self, path: impl AsRef<Path>, mut variant: LocalVariant) -> Result<()> {
        let path = path
            .as_ref()
            .canonicalize()
            .map_err(|_| Error::Load("missing approved local path".into()))?;
        let plugins = &self.runtime.inner.config.plugins;
        let engine = crate::backend::Engine::detect_backend_for_path_with(&path, plugins);
        if matches!(engine, "unknown" | "external-api")
            || engine != variant.backend
            || (!crate::backend::Engine::backend_is_compiled(engine)
                && !plugins.iter().any(|p| p.name == engine))
            || !(path.is_dir() || path.is_file())
            || variant.id.trim().is_empty()
            || variant.id.len() > 128
            || self.entries.contains_key(&variant.id)
            || self.entries.len() >= 64
            || variant.required_mb == 0
        {
            return Err(Error::InvalidRequest(
                "expected a distinct available local variant with a memory estimate".into(),
            ));
        }
        let minimum = if self.runtime.uses_gguf_planner(&path) {
            self.runtime.inspect_local_admission(&path)?.plan.total_mb
        } else {
            crate::residency_policy::estimate_resident_mb_for_path_offloaded(
                &path,
                self.runtime.inner.settings.system.gpu_layers,
            )
        };
        variant.required_mb = variant.required_mb.max(minimum);
        let artifact = if path.is_file() {
            Some(
                super::planning::Artifact::read(&path)
                    .ok_or_else(|| Error::Load("cannot identify local variant".into()))?,
            )
        } else {
            None
        };
        self.entries.insert(
            variant.id.clone(),
            Entry {
                path,
                variant,
                model: None,
                samples: [None; 4],
                energy_tokens: [0; 4],
                artifact,
                cold: None,
            },
        );
        Ok(())
    }

    /// Release idle weights while keeping the variant and its measurements.
    pub fn evict(&self, id: &str) -> Result<()> {
        let entry = self
            .entries
            .get(id)
            .ok_or_else(|| Error::InvalidRequest("unknown local variant".into()))?;
        if let Some(model) = &entry.model {
            self.runtime.evict(model)?;
        }
        Ok(())
    }

    /// Inspect current admission headroom and alternatives without loading.
    pub fn explain(
        &self,
        required: RequestCapabilities,
        expected_tokens: u32,
        power: Power,
    ) -> Result<RouteSnapshot> {
        if expected_tokens == 0 {
            return Err(Error::InvalidRequest(
                "expected a positive response length".into(),
            ));
        }
        let required = required
            .requirements()
            .map_err(|_| Error::InvalidRequest("invalid request capability combination".into()))?;
        let host = self.runtime.host_state();
        let saving = power == Power::Saving || host.power_saving == Some(true);
        let available_mb = self
            .runtime
            .admission_ledger()?
            .available_mb(&self.runtime.inner.governor());
        let mut candidates = Vec::new();
        for e in self.entries.values() {
            let v = &e.variant;
            let resident = e.model.as_ref().filter(|m| m.loaded().is_resident());
            let supported = host.allows_local_start()
                && v.supported.contains(required)
                && match resident {
                    Some(m) => m.check_request(required)? == RequestSupport::Supported,
                    None => true,
                };
            let index = usize::from(saving) + 2 * usize::from(resident.is_some());
            let mut costs = e.samples[index].unwrap_or(v.warm);
            if e.samples[index].is_some() && e.energy_tokens[index] != expected_tokens {
                costs.energy_microjoules = None;
            }
            let transition = if resident.is_some() {
                Duration::ZERO
            } else {
                self.last
                    .as_ref()
                    .and_then(|id| self.transitions.get(&(id.clone(), v.id.clone())).copied())
                    .or(e.cold)
                    .unwrap_or(v.startup)
            };
            candidates.push(RouteEstimate {
                id: v.id.clone(),
                backend: v.backend.clone(),
                supported,
                resident: resident.is_some(),
                additional_mb: if resident.is_some() { 0 } else { v.required_mb },
                transition,
                first_visible: costs.first_visible,
                per_token: costs.per_token,
                energy_microjoules: costs.energy_microjoules,
            });
        }
        Ok(RouteSnapshot {
            version: 1,
            available_mb,
            expected_tokens,
            saving,
            candidates,
        })
    }

    /// Load under ordinary runtime admission. Only failed loads can fall back.
    /// Never replay a generation that might already have produced output.
    pub fn generate(
        &mut self,
        prompt: &str,
        expected_tokens: u32,
        max_tokens: u32,
        power: Power,
    ) -> Result<RoutedReply> {
        if expected_tokens > max_tokens {
            return Err(Error::InvalidRequest(
                "expected length exceeds output limit".into(),
            ));
        }
        let snapshot = self.explain(RequestCapabilities::empty(), expected_tokens, power)?;
        let mut failed_loads = vec![];
        let mut last_error = None;
        let started = Instant::now();
        for choice in snapshot.ranked() {
            let entry = self.entries.get_mut(&choice.id).expect("live catalog");
            let resident = entry
                .model
                .as_ref()
                .filter(|model| model.loaded().is_resident());
            if entry.artifact.as_ref().is_some_and(|file| !file.current())
                || crate::backend::Engine::detect_backend_for_path_with(
                    &entry.path,
                    &self.runtime.inner.config.plugins,
                ) != entry.variant.backend
            {
                return Err(Error::InvalidRequest(
                    "approved local variant changed".into(),
                ));
            }
            let setup = if resident.is_none() {
                let start = Instant::now();
                let loaded = match &entry.model {
                    Some(model) => self.runtime.restore(model),
                    None => self
                        .runtime
                        .load_local(&entry.path, None, ModelSourceKind::LocalFile)
                        .map(|model| entry.model = Some(model)),
                };
                match loaded {
                    Ok(()) => {}
                    Err(error)
                        if matches!(
                            error.failure_kind(),
                            FailureKind::LoadFailed
                                | FailureKind::BackendCapacity
                                | FailureKind::ResourceLimit
                                | FailureKind::Unsupported
                        ) =>
                    {
                        failed_loads.push((choice.id.clone(), error.failure_kind()));
                        last_error = Some(error);
                        continue;
                    }
                    Err(error) => return Err(error),
                }
                let elapsed = start.elapsed();
                if let Some(previous) = &self.last {
                    let key = (previous.clone(), choice.id.clone());
                    self.transitions.insert(
                        key.clone(),
                        average(self.transitions.get(&key).copied(), elapsed),
                    );
                }
                entry.cold = Some(average(entry.cold, elapsed));
                elapsed
            } else {
                Duration::ZERO
            };
            self.last = Some(choice.id.clone());
            let energy = ProcessEnergy::sample();
            let start = Instant::now();
            let model = entry.model.as_ref().expect("loaded alternative");
            let mut stream = model
                .generate(prompt)
                .max_tokens(max_tokens as usize)
                .stream()?;
            let mut first = None;
            for event in &mut stream {
                if matches!(event?, crate::Event::TextDelta(ref s) if !s.is_empty()) {
                    first.get_or_insert_with(|| start.elapsed());
                }
            }
            let response = stream.finish()?;
            let elapsed = start.elapsed();
            let energy_microjoules = energy.and_then(ProcessEnergy::elapsed_microjoules);
            let n = response.usage().completion_tokens;
            if let Some(first_visible) = first
                && n > 1
                && response
                    .stats()
                    .reasoning_time()
                    .is_none_or(|t| t.is_zero())
            {
                let index = usize::from(snapshot.saving) + 2 * usize::from(choice.resident);
                entry.energy_tokens[index] = n;
                let slot = &mut entry.samples[index];
                let per_token = (elapsed - first_visible) / (n - 1);
                *slot = Some(Costs {
                    first_visible: average(slot.map(|c| c.first_visible), first_visible),
                    per_token: average(slot.map(|c| c.per_token), per_token),
                    energy_microjoules,
                });
            }
            let selected = choice.id.clone();
            return Ok(RoutedReply {
                response,
                snapshot,
                selected,
                failed_loads,
                setup,
                elapsed: started.elapsed(),
                energy_microjoules,
            });
        }
        Err(last_error.unwrap_or_else(|| Error::ResourceLimit {
            requested_mb: snapshot
                .candidates
                .iter()
                .map(|v| v.additional_mb)
                .min()
                .unwrap_or(0),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{advanced::BackendPlugin, engine::ExecError, test_support::Script};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn failed_load_is_released_before_fallback_and_switches_are_measured() {
        let attempts = AtomicUsize::new(0);
        let mut settings = crate::engine::Settings::default();
        settings.system.gpu_layers = Some(0);
        let runtime = Runtime::builder()
            .settings(settings)
            .backend(BackendPlugin {
                name: "fake",
                claims: |_| true,
                make: Box::new(move || {
                    let script = if attempts.fetch_add(1, Ordering::Relaxed) == 0 {
                        Script::new().failing_load(|| ExecError::OutOfMemory("injected".into()))
                    } else {
                        Script::new().say(["OK", "!"])
                    };
                    Box::new(script.backend())
                }),
            })
            .resident_memory_budget_mb(4096)
            .build()
            .unwrap();
        let mut routes = runtime.local_router();
        let dir = tempfile::tempdir().unwrap();
        for (id, seconds) in [("primary", 0), ("secondary", 30)] {
            let file = dir.path().join(id);
            std::fs::write(&file, b"fixture").unwrap();
            routes
                .register(
                    file,
                    LocalVariant {
                        id: id.to_owned(),
                        backend: "fake".to_owned(),
                        required_mb: 256,
                        supported: RequestCapabilities::empty(),
                        startup: Duration::from_secs(seconds),
                        warm: Costs {
                            first_visible: Duration::from_millis(1),
                            per_token: Duration::from_millis(2),
                            energy_microjoules: None,
                        },
                    },
                )
                .unwrap();
        }
        let first = routes.generate("test", 2, 4, Power::Balanced).unwrap();
        assert_eq!(first.selected, "secondary");
        assert_eq!(first.failed_loads.len(), 1);
        let metrics = serde_json::to_value(runtime.metrics().unwrap()).unwrap();
        assert_eq!(metrics["admission"]["loading_mb"], 0);
        assert_eq!(metrics["admission"]["resident_models_mb"], 256);
        routes.evict("secondary").unwrap();
        let second = routes.generate("test", 2, 4, Power::Balanced).unwrap();
        assert_eq!(second.selected, "primary");
        assert_eq!(
            routes.transitions[&("secondary".into(), "primary".into())],
            second.setup
        );
        routes.evict("primary").unwrap();
        assert!(runtime.residency().resident().is_empty());
        let third = routes.generate("test", 2, 4, Power::Balanced).unwrap();
        assert!(third.failed_loads.is_empty());
        assert_eq!(runtime.models().len(), 2);
        for id in ["primary", "secondary"] {
            std::fs::write(dir.path().join(id), b"replacement bytes").unwrap();
        }
        assert!(matches!(
            routes.generate("test", 2, 4, Power::Balanced),
            Err(Error::InvalidRequest(_))
        ));
    }
}
