mod codec;
#[cfg(feature = "snapshot-compression")]
mod compression;
#[cfg(feature = "snapshot-compression")]
pub use compression::{KvCompression, KvCompressionDecision, KvCompressionReport};
pub mod store;
mod types;

// Consumed by the llama backend (gen2/backend/llama/session.rs); that consumer
// is compiled out of the default feature surface, so this re-export reads as
// unused there while being required under backend-llamacpp.
#[allow(unused_imports)]
pub(crate) use codec::{build_blob, parse_blob, read_from_path, write_to_path};
pub use types::{KvHeader, KvLoadReport};
pub use types::{KvLoadSpec, KvMeta, KvSaveSpec, KvSnapshot};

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
