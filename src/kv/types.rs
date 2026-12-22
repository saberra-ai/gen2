use bytes::Bytes;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct KvSnapshot {
    pub tokens_covered: usize,
    pub bytes: Bytes,
    pub meta: KvMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct KvMeta {
    pub model_uuid: String,
    pub n_ctx: u32,
    pub n_layer: u32,
    pub tokenizer_digest: [u8; 32],
    pub template_fingerprint: [u8; 32],
    pub created_at_us: i64,
    /// Number of tokens the saved KV actually covers (the session's
    /// decode position at save time). `0` on pre-keepwarm blobs — those
    /// can't take the prefill-skipping restore path.
    #[serde(default)]
    pub kv_token_count: u64,
    /// The llama.cpp backend binds the scoped transcript to the exact input
    /// token IDs. A restore discards any unverified generated suffix.
    #[serde(default)]
    pub transcript_sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub enum KvSaveSpec {
    ToPath(std::path::PathBuf),
    InMemory,
}

#[derive(Debug, Clone)]
pub enum KvLoadSpec {
    Strict(std::path::PathBuf),
    Lenient(std::path::PathBuf),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct KvHeader {
    pub version: u16,
    pub meta: KvMeta,
    pub payload_sha256: [u8; 32],
}

#[derive(Debug, Clone)]
pub struct KvLoadReport {
    pub loaded: bool,
    pub reason: Option<String>,
    pub tokens_covered: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CacheMode {
    Enabled,
    Suspended,
    Disabled,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Snapshots {
    Continuations,
    Prompts,
    Both,
}

/// Optional snapshot storage. Live inference contexts have a separate limit.
///
/// The memory budget covers idle snapshots and temporary copies together.
/// A snapshot needs room for both its native bytes and its framed copy.
#[derive(Clone)]
pub struct KvCachePolicy {
    pub(crate) namespace: String,
    pub(crate) memory: u64,
    pub(crate) disk: Option<(std::path::PathBuf, u64)>,
    #[cfg(all(unix, feature = "backend-llamacpp"))]
    pub(super) mapped_disk: bool,
    pub(crate) retention: std::time::Duration,
    pub(super) mode: CacheMode,
    pub(super) snapshots: Snapshots,
    #[cfg(feature = "snapshot-compression")]
    pub(crate) compression: Option<super::KvCompression>,
}

impl KvCachePolicy {
    pub(crate) const DEFAULT_RETENTION: std::time::Duration = std::time::Duration::from_secs(3600);

    /// Override environment settings and prevent automatic snapshot I/O.
    pub fn disabled() -> Self {
        Self {
            mode: CacheMode::Disabled,
            ..Self::memory("", 0)
        }
    }

    /// Keep snapshots in memory for one hour unless retention is overridden.
    pub fn memory(namespace: impl Into<String>, max_bytes: u64) -> Self {
        Self {
            namespace: namespace.into(),
            memory: max_bytes,
            disk: None,
            #[cfg(all(unix, feature = "backend-llamacpp"))]
            mapped_disk: false,
            retention: Self::DEFAULT_RETENTION,
            mode: CacheMode::Enabled,
            snapshots: Snapshots::Continuations,
            #[cfg(feature = "snapshot-compression")]
            compression: None,
        }
    }

    /// Share verified input prefixes in memory and skip full continuation
    /// checkpoints after each reply. Live sessions still append normally.
    /// Disk storage requires continuation checkpoints.
    pub fn prompts_only(namespace: impl Into<String>, max_bytes: u64) -> Self {
        Self {
            snapshots: Snapshots::Prompts,
            ..Self::memory(namespace, max_bytes)
        }
    }

    /// Allow independent local sessions in this namespace to reuse verified
    /// input token prefixes. Prompt checkpoints stay in memory, including
    /// when exact continuation snapshots are also written to disk.
    pub fn with_shared_prompts(mut self) -> Self {
        if self.snapshots == Snapshots::Continuations {
            self.snapshots = Snapshots::Both;
        }
        self
    }

    /// Persist under a private, app-owned directory. Snapshot bytes can
    /// reveal conversation content. The host provides access control and
    /// encryption. One namespace should have one active runtime owner.
    pub fn with_disk(mut self, directory: impl Into<std::path::PathBuf>, max_bytes: u64) -> Self {
        self.disk = Some((directory.into(), max_bytes));
        #[cfg(all(unix, feature = "backend-llamacpp"))]
        {
            self.mapped_disk = false;
        }
        self
    }

    /// Map persistent snapshots read-only for on-demand restores. The full
    /// mapped length counts against the memory limit. Background preparation
    /// keeps its interruptible, chunked reads.
    ///
    /// # Safety
    ///
    /// The directory must be private. For the lifetime of all runtimes
    /// using this policy and its clones, no process may modify or truncate a
    /// published file in place. Gen2 replaces snapshots by atomic rename.
    /// Use [Self::with_disk] unless the host can enforce this invariant.
    #[cfg(all(unix, feature = "backend-llamacpp"))]
    pub unsafe fn with_mapped_disk(
        self,
        directory: impl Into<std::path::PathBuf>,
        max_bytes: u64,
    ) -> Self {
        let mut policy = self.with_disk(directory, max_bytes);
        policy.mapped_disk = true;
        policy
    }

    /// Attempt lossless compression of cold disk copies when measured
    /// round-trip savings justify it and scratch fits the cache budget.
    #[cfg(feature = "snapshot-compression")]
    pub fn with_compression(mut self, costs: super::KvCompression) -> Self {
        self.compression = Some(costs);
        self
    }

    /// Expire idle snapshots on access, including after an offline restart.
    pub fn with_retention(mut self, retention: std::time::Duration) -> Self {
        self.retention = retention;
        self
    }
}

/// Work actually avoided by a completed prompt preparation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub enum KvReuse {
    #[default]
    Cold,
    WarmAppend(usize),
    /// The complete rendered input and its next-token scores were prepared
    /// on this session. The count includes the assistant template suffix.
    PreparedMessage(usize),
    ExactRestore(usize),
    SharedPrompt(usize),
    Miss(KvMiss),
}

/// Why an available fast path was declined.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub enum KvMiss {
    PredictedCost,
    Unsupported,
    Incompatible,
    Truncated,
    Corrupt,
    Budget,
    Expired,
    Storage,
}

/// Per-runtime counters. Token counts describe skipped prefill work,
/// independently of the amount of KV currently resident.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct KvCacheStats {
    pub prewarm: super::PrewarmStats,
    #[cfg(feature = "backend-llamacpp")]
    pub prompt: super::PromptStats,
    pub enabled: bool,
    pub suspended: bool,
    pub memory_bytes: u64,
    pub cold_starts: u64,
    pub warm_appends: u64,
    pub exact_restores: u64,
    pub shared_prompts: u64,
    pub tokens_skipped: u64,
    pub saves: u64,
    pub skipped_saves: u64,
    pub bytes_saved: u64,
    pub compressed_bytes_saved: u64,
    /// Latest compression decision on a disk save, even if the write later failed.
    #[cfg(feature = "snapshot-compression")]
    pub last_compression: Option<super::KvCompressionReport>,
    pub copy_time: std::time::Duration,
    pub evictions: u64,
    pub misses: u64,
    pub last_miss: Option<KvMiss>,
}
