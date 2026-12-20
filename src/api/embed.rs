//! Embeddings and reranking on the runtime (api_spec.md §21).
//!
//! An [`Embedder`] and a [`Reranker`] share the runtime's settings and
//! backend routing with generative models but never pretend to be one: no
//! `Turn`, no session, no options. Each is its own engine below, loaded by
//! [`Runtime::load_embedder`] / [`Runtime::load_reranker`].

use std::path::Path;
use std::sync::Arc;

use super::engine::Engine;
use super::error::Result;
use super::runtime::{Runtime, WorkingMemoryReservation};
use crate::utilities::RerankResult;

mod memory;
pub use memory::UtilityMemoryPlan;
pub(crate) use memory::{UtilityBatch, UtilityMemory};

struct Utility {
    engine: Engine,
    memory: UtilityMemory,
    _reservation: WorkingMemoryReservation,
}

/// An embedding model: strings in, one vector per string out.
///
/// Cheap to clone; every clone is the same loaded model, and the handle keeps
/// its runtime alive.
#[derive(Clone)]
pub struct Embedder {
    utility: Arc<Utility>,
}

impl Embedder {
    /// Estimate the peak managed charge for this batch, including the loaded model.
    pub fn memory_plan(&self, inputs: &[String]) -> UtilityMemoryPlan {
        self.utility.memory.plan(inputs, 0)
    }

    /// Embed several strings at once — the fast path for a corpus. One
    /// vector per input, in order.
    pub fn embed<I, S>(&self, inputs: I) -> Result<Vec<Vec<f32>>>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.utility
            .engine
            .embed_inputs(inputs, Some(&self.utility.memory))
    }

    /// Embed one string — a query, typically.
    pub fn embed_one(&self, input: impl Into<String>) -> Result<Vec<f32>> {
        self.utility
            .engine
            .embed_single(input, Some(&self.utility.memory))
    }
}

impl std::fmt::Debug for Embedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Embedder").finish_non_exhaustive()
    }
}

/// A cross-encoder that scores documents against a query.
#[derive(Clone)]
pub struct Reranker {
    utility: Arc<Utility>,
}

impl Reranker {
    /// Estimate the peak managed charge, including the loaded ranking model.
    pub fn memory_plan(&self, query: &str, documents: &[String]) -> UtilityMemoryPlan {
        self.utility.memory.plan(documents, query.len())
    }

    /// Score `documents` against `query`, best first. Each result carries
    /// the document's original index; the text is not copied back.
    pub fn rerank<I, S>(&self, query: impl Into<String>, documents: I) -> Result<Vec<RerankResult>>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.utility
            .engine
            .rerank_inputs(query, documents, Some(&self.utility.memory))
    }
}

impl std::fmt::Debug for Reranker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reranker").finish_non_exhaustive()
    }
}

impl Runtime {
    /// Load an embedding model. The family (`qwen3`, …) is detected from the
    /// filename.
    ///
    /// ```no_run
    /// # let runtime = gen2::Runtime::new()?;
    /// let embedder = runtime.load_embedder("/models/embeddinggemma.gguf")?;
    /// let vectors = embedder.embed(["first document", "second document"])?;
    /// assert_eq!(vectors.len(), 2);
    /// # Ok::<(), gen2::Error>(())
    /// ```
    pub fn load_embedder(&self, path: impl AsRef<Path>) -> Result<Embedder> {
        let charge = crate::residency_policy::estimate_resident_mb_for_path(path.as_ref());
        let reservation = self.reserve_working_memory(charge)?;
        let engine = self.engine_builder().embedder(&path).build()?;
        let memory =
            UtilityMemory::embedding(self, path.as_ref(), charge, engine.embedding_width());
        Ok(Embedder {
            utility: Arc::new(Utility {
                engine,
                memory,
                _reservation: reservation,
            }),
        })
    }

    /// Load a reranking model.
    ///
    /// ```no_run
    /// # let runtime = gen2::Runtime::new()?;
    /// let reranker = runtime.load_reranker("/models/bge-reranker.gguf")?;
    /// let ranked = reranker.rerank("how do I cancel?", [
    ///     "Our office hours are 9-5.",
    ///     "To cancel, open Settings and choose Close account.",
    /// ])?;
    /// assert_eq!(ranked[0].index, 1);
    /// # Ok::<(), gen2::Error>(())
    /// ```
    pub fn load_reranker(&self, path: impl AsRef<Path>) -> Result<Reranker> {
        let charge = crate::residency_policy::estimate_resident_mb_for_path(path.as_ref());
        let reservation = self.reserve_working_memory(charge)?;
        let engine = self.engine_builder().reranker(&path).build()?;
        Ok(Reranker {
            utility: Arc::new(Utility {
                engine,
                memory: UtilityMemory::ranking(self, path.as_ref(), charge),
                _reservation: reservation,
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedder_and_reranker_are_clone_send_and_sync() {
        fn assert_all<T: Clone + Send + Sync + 'static>() {}
        assert_all::<Embedder>();
        assert_all::<Reranker>();
    }
}
