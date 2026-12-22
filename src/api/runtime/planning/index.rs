use super::{Artifact, Candidate, Error, Result};
use crate::{api::fit::ModelInfo, types::ModelMetadata};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

const VERSION: u32 = 1;
const MAX_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    records: Vec<Record>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    digest: [u8; 32],
    bytes: u64,
    references_tool_calls: bool,
    metadata: ModelMetadata,
}

/// GGUF headers from an approved installation. The host keeps the index digest
/// with its installation manifest and supplies approved file identities on open.
/// Only use this with trusted, immutable local files. For eager verification
/// use [Candidate::verified_local].
pub struct CatalogIndex {
    headers: BTreeMap<[u8; 32], Arc<OnceLock<ModelInfo>>>,
}

fn location(directory: &Path, digest: [u8; 32]) -> PathBuf {
    directory.join(format!("{}.gen2-index", hex::encode(digest)))
}

fn invalid() -> Error {
    Error::InvalidRequest("invalid or stale GGUF catalog index".into())
}

fn storage(error: std::io::Error) -> Error {
    Error::Load(format!("catalog index: {}", error.kind()))
}

impl CatalogIndex {
    /// Verify each approved file once, then publish a content-addressed index
    /// atomically. Keep the returned digest outside the index directory. A new
    /// installation leaves the previous digest usable until the host retires it.
    pub fn install<P: AsRef<Path>>(
        directory: impl AsRef<Path>,
        models: impl IntoIterator<Item = (P, [u8; 32])>,
    ) -> Result<[u8; 32]> {
        let mut records = Vec::new();
        for (path, digest) in models {
            if records.len() == 256 {
                return Err(invalid());
            }
            let file = Artifact::read(path.as_ref()).ok_or_else(invalid)?;
            file.verify(digest)?;
            let info = ModelInfo::read(&file.path)?;
            if !file.current() {
                return Err(invalid());
            }
            records.push(Record {
                digest,
                bytes: info.file_bytes,
                references_tool_calls: info.references_tool_calls,
                metadata: info.metadata,
            });
        }
        if records.is_empty() {
            return Err(invalid());
        }
        records.sort_unstable_by_key(|r| r.digest);
        records.dedup_by_key(|r| r.digest);
        let bytes = serde_json::to_vec(&Manifest {
            version: VERSION,
            records,
        })
        .map_err(|_| invalid())?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err(invalid());
        }
        let directory = directory.as_ref();
        let digest = Sha256::digest(&bytes).into();
        fs::create_dir_all(directory).map_err(storage)?;
        let mut temp = tempfile::NamedTempFile::new_in(directory).map_err(storage)?;
        temp.write_all(&bytes).map_err(storage)?;
        temp.as_file().sync_all().map_err(storage)?;
        temp.persist(location(directory, digest))
            .map_err(|e| storage(e.error))?;
        Ok(digest)
    }

    /// Check the complete index against the host's trusted digest. No model
    /// file is opened while reading this snapshot.
    pub fn open(directory: impl AsRef<Path>, digest: [u8; 32]) -> Result<Self> {
        let mut bytes = Vec::new();
        File::open(location(directory.as_ref(), digest))
            .map_err(storage)?
            .take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(storage)?;
        if bytes.len() as u64 > MAX_BYTES || <[u8; 32]>::from(Sha256::digest(&bytes)) != digest {
            return Err(invalid());
        }
        let manifest: Manifest = serde_json::from_slice(&bytes).map_err(|_| invalid())?;
        if manifest.version != VERSION || !(1..=256).contains(&manifest.records.len()) {
            return Err(invalid());
        }
        let mut headers = BTreeMap::new();
        for record in manifest.records {
            if record.bytes == 0 || record.metadata.architecture.is_none() {
                return Err(invalid());
            }
            let info = ModelInfo::from_metadata(
                record.bytes,
                record.metadata,
                record.references_tool_calls,
            );
            if headers
                .insert(record.digest, Arc::new(OnceLock::from(info)))
                .is_some()
            {
                return Err(invalid());
            }
        }
        Ok(Self { headers })
    }

    /// Rank using the saved header. Verify the selected model's bytes before
    /// eviction or native loading. Cloned variants share that check on Unix.
    /// The index contains no paths, task scores or placement policy.
    pub fn candidate(
        &self,
        id: impl Into<String>,
        path: impl AsRef<Path>,
        digest: [u8; 32],
    ) -> Result<Candidate> {
        let mut candidate = Candidate::local(id, path);
        let header = self.headers.get(&digest).ok_or_else(invalid)?;
        if candidate.approved.as_ref().map(|a| a.size) != header.get().map(|h| h.file_bytes) {
            return Err(invalid());
        }
        candidate.header = header.clone();
        candidate.digest = Some(digest);
        candidate.indexed = Some(Verification {
            digest,
            verified: Arc::default(),
        });
        Ok(candidate)
    }
}

#[derive(Clone)]
pub(super) struct Verification {
    digest: [u8; 32],
    verified: Arc<Mutex<bool>>,
}

impl Verification {
    pub(super) fn pending(&self) -> bool {
        !cfg!(unix) || !self.verified.try_lock().is_ok_and(|verified| *verified)
    }

    pub(super) fn check(&self, file: &Artifact) -> Result<()> {
        if !cfg!(unix) {
            return file.verify(self.digest);
        }
        let mut verified = self.verified.lock().map_err(|_| invalid())?;
        if !*verified {
            file.verify(self.digest)?;
            *verified = true;
        }
        Ok(())
    }
}
