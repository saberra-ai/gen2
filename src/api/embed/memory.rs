use super::{RerankResult, Runtime, WorkingMemoryReservation};
use crate::residency_policy::ModelMemoryPlan;
use crate::utilities::{EMBEDDING_SEQUENCES, QWEN_EMBEDDING_SUFFIX, UTILITY_TOKENS};
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

/// Estimated peak managed memory for one batch on an otherwise idle utility.
/// The caller owns returned vectors once the method returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct UtilityMemoryPlan {
    /// Weights already charged for this loaded handle and its clones.
    pub resident_mb: u64,
    /// Context and native work space shared by calls to one serial worker.
    pub scratch_mb: u64,
    /// Additional input, token and output storage charged per request.
    pub request_mb: u64,
    /// Resident plus scratch and request estimates in MiB.
    pub peak_mb: u64,
}

pub(crate) struct UtilityMemory {
    runtime: Runtime,
    resident_mb: u64,
    scratch_mb: u64,
    output_width: Option<usize>,
    active: Mutex<Weak<WorkingMemoryReservation>>,
}

impl UtilityMemory {
    pub(super) fn embedding(
        runtime: &Runtime,
        path: &Path,
        resident_mb: u64,
        width: usize,
    ) -> Self {
        Self::new(runtime, path, resident_mb, Some(width))
    }

    pub(super) fn ranking(runtime: &Runtime, path: &Path, resident_mb: u64) -> Self {
        Self::new(runtime, path, resident_mb, None)
    }

    fn new(runtime: &Runtime, path: &Path, resident_mb: u64, output_width: Option<usize>) -> Self {
        let sequences = if output_width.is_some() {
            EMBEDDING_SEQUENCES
        } else {
            1
        };
        const CONTEXT_ALIGNMENT: usize = 256;
        let padded = UTILITY_TOKENS + (sequences - 1) * CONTEXT_ALIGNMENT;
        Self {
            runtime: runtime.clone(),
            resident_mb,
            scratch_mb: ModelMemoryPlan::utility_scratch_mb(path, padded as u32),
            output_width,
            active: Mutex::default(),
        }
    }

    pub(super) fn plan(&self, inputs: &[String], query: usize) -> UtilityMemoryPlan {
        self.estimate(inputs, inputs.len(), query)
    }

    fn estimate(&self, inputs: &[String], capacity: usize, query: usize) -> UtilityMemoryPlan {
        let resident_mb = self.resident_mb;
        let (scratch_mb, request_mb) = if inputs.is_empty() {
            (0, 0)
        } else {
            let n = inputs.len() as u64;
            let text = inputs.iter().fold(query as u64, |sum, s| {
                sum.saturating_add(s.capacity() as u64)
            });
            let payload = text.saturating_add((capacity * size_of::<String>()) as u64);
            let working = match self.output_width {
                Some(width) => {
                    let prepared =
                        text.saturating_add(n.saturating_mul(QWEN_EMBEDDING_SUFFIX.len() as u64));
                    let headers = size_of::<&str>()
                        + size_of::<std::borrow::Cow<'_, str>>()
                        + size_of::<Vec<i32>>()
                        + size_of::<Vec<f32>>()
                        + 2 * size_of::<i32>();
                    let rows = n.saturating_add(n.min(EMBEDDING_SEQUENCES as u64));
                    let vectors = rows
                        .saturating_mul(width as u64)
                        .saturating_mul(size_of::<f32>() as u64);
                    prepared
                        .saturating_mul(2 + size_of::<i32>() as u64)
                        .saturating_add(n.saturating_mul(headers as u64))
                        .saturating_add(vectors)
                }
                None => {
                    let score_bytes = size_of::<f32>() + 2 * size_of::<RerankResult>();
                    let longest = inputs.iter().map(String::len).max().unwrap_or(0);
                    let pair = (query as u64)
                        .saturating_add(longest as u64)
                        .saturating_add(16);
                    pair.saturating_mul(1 + 2 * size_of::<i32>() as u64)
                        .saturating_add(n.saturating_mul(score_bytes as u64))
                }
            };
            (
                self.scratch_mb,
                payload.saturating_add(working).div_ceil(1024 * 1024),
            )
        };
        UtilityMemoryPlan {
            resident_mb,
            scratch_mb,
            request_mb,
            peak_mb: resident_mb
                .saturating_add(scratch_mb)
                .saturating_add(request_mb),
        }
    }

    pub(crate) fn reserve(
        &self,
        inputs: &Vec<String>,
        query: usize,
    ) -> crate::Result<(WorkingMemoryReservation, Arc<WorkingMemoryReservation>)> {
        let plan = self.estimate(inputs, inputs.capacity(), query);
        let mut current = self
            .active
            .lock()
            .map_err(|_| crate::Error::Load("utility admission lock poisoned".into()))?;
        if let Some(scratch) = current.upgrade() {
            return Ok((
                self.runtime.reserve_working_memory(plan.request_mb)?,
                scratch,
            ));
        }
        let mut request = self
            .runtime
            .reserve_working_memory(plan.scratch_mb.saturating_add(plan.request_mb))?;
        let scratch = Arc::new(request.split_off(plan.scratch_mb));
        *current = Arc::downgrade(&scratch);
        Ok((request, scratch))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Embedder, Engine, Utility};
    use super::*;
    use crate::planning::{HostSignals, Pressure};
    use crate::utilities::{EmbeddingRuntime, UtilityWorker};
    use std::sync::mpsc::{Sender, channel};
    use std::time::{Duration, Instant};

    struct Gate(Sender<Sender<()>>);

    impl EmbeddingRuntime for Gate {
        fn name(&self) -> String {
            "blocked".into()
        }

        fn output_width(&self) -> usize {
            1
        }

        fn embed(&self, _: &[String]) -> Result<Vec<Vec<f32>>, String> {
            let (release, wait) = channel();
            self.0.send(release).unwrap();
            wait.recv_timeout(Duration::from_secs(10)).unwrap();
            Ok(vec![vec![1.0]])
        }
    }

    fn budget(rt: &Runtime, width: Option<usize>) -> UtilityMemory {
        UtilityMemory {
            runtime: rt.clone(),
            resident_mb: 64,
            scratch_mb: 512,
            output_width: width,
            active: Mutex::default(),
        }
    }

    #[test]
    fn one_worker_shares_scratch_but_each_request_pays_for_its_data() {
        let rt = Runtime::builder()
            .resident_memory_budget_mb(578)
            .build()
            .unwrap();
        let (started, calls) = channel();
        let worker =
            UtilityWorker::spawn_with(Box::new(move |_| Ok(Box::new(Gate(started.clone())))));
        let engine = Engine::scripted_with(
            crate::test_support::Script::new(),
            Default::default(),
            Some(worker),
        );
        engine.load_embedder("/models/gated.gguf", None).unwrap();
        let handle = Embedder {
            utility: Arc::new(Utility {
                memory: budget(&rt, Some(engine.embedding_width())),
                engine,
                _reservation: rt.reserve_working_memory(64).unwrap(),
            }),
        };
        let ledger = || rt.admission_ledger().unwrap().total_mb.unwrap();
        let start = || {
            let model = handle.clone();
            std::thread::spawn(move || model.embed_one("test"))
        };
        let timeout = Duration::from_secs(5);
        let first = start();
        let release = calls.recv_timeout(timeout).unwrap();
        assert_eq!(ledger(), 577);
        let second = start();
        let until = Instant::now() + timeout;
        while ledger() != 578 {
            assert!(!second.is_finished() && Instant::now() < until);
            std::thread::yield_now();
        }
        assert!(matches!(
            handle.embed_one("overflow"),
            Err(crate::Error::ResourceLimit { requested_mb: 1 })
        ));
        assert_eq!(ledger(), 578);
        release.send(()).unwrap();
        let last = calls.recv_timeout(timeout).unwrap();
        assert_eq!(first.join().unwrap().unwrap(), [1.0]);
        assert_eq!(ledger(), 577);
        let mut signal = HostSignals::at(Instant::now());
        signal.pressure = Some(Pressure::Severe);
        assert!(rt.update_host_signals(signal));
        assert!(matches!(
            handle.embed_one("pressure"),
            Err(crate::Error::ResourceLimit { .. })
        ));
        assert_eq!(ledger(), 577);
        last.send(()).unwrap();
        let result = second.join().unwrap().unwrap();
        assert_eq!(ledger(), 64);
        drop(handle);
        assert_eq!(ledger(), 0);
        assert_eq!(result, [1.0]);
    }

    #[test]
    fn large_vector_batches_and_ranking_queries_change_admission() {
        let rt = Runtime::builder()
            .resident_memory_budget_mb(514)
            .build()
            .unwrap();
        let embed = budget(&rt, Some(1024));
        let rank = budget(&rt, None);
        let docs = vec![String::new(); 512];
        assert!(embed.plan(&docs, 0).request_mb > 2);
        assert_eq!(rank.plan(&docs, 0).request_mb, 1);
        assert!(rank.plan(&docs, 1 << 20).request_mb > 2);
        assert!(matches!(
            embed.reserve(&docs, 0),
            Err(crate::Error::ResourceLimit { .. })
        ));
        assert!(matches!(
            rank.reserve(&docs, 1 << 20),
            Err(crate::Error::ResourceLimit { .. })
        ));
        assert_eq!(rt.working_memory_reserved_mb(), 0);
        let hold = rank.reserve(&docs, 0).unwrap();
        assert_eq!(rt.working_memory_reserved_mb(), 513);
        drop(hold);
        assert_eq!(rt.working_memory_reserved_mb(), 0);
    }
}
