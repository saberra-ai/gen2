mod codec;
#[cfg(feature = "snapshot-compression")]
mod compression;
#[cfg(feature = "snapshot-compression")]
pub use compression::{KvCompression, KvCompressionDecision, KvCompressionReport};
pub mod store;
mod types;

#[cfg(feature = "backend-llamacpp")]
pub(crate) use codec::{capture_blob, parse_blob, read_from_path, write_to_path};
pub use types::{KvHeader, KvLoadReport};
pub use types::{KvLoadSpec, KvMeta, KvSaveSpec, KvSnapshot};

/// Only the controller may authorize sizing to a single invocation.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature = "backend-llamacpp"), allow(dead_code))]
pub(crate) enum ContextBudget {
    Fixed(Option<usize>),
    Demand(usize),
}

mod cache;
pub(crate) use cache::Cache;
pub use cache::{
    Prewarm, PrewarmPlan, PrewarmReport, PrewarmStats, PrewarmStatus, SnapshotRelease,
};
#[cfg(feature = "backend-llamacpp")]
pub(crate) use cache::{PromptCache, PromptRequest};
#[cfg(feature = "backend-llamacpp")]
pub use cache::{PromptReport, PromptStats, PromptStatus};
pub use types::{KvCachePolicy, KvCacheStats, KvMiss, KvReuse};

#[cfg(feature = "backend-llamacpp")]
pub(crate) enum Restore<'a> {
    Exact(&'a [u8], [u8; 32]),
    Prompt(PromptCache),
}
