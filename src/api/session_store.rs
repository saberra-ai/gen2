//! Optional, local persistence for caller-owned conversations.

use std::collections::{HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::session::{Session, SessionId, SessionRevision};

/// Storage policy for a namespace. Use the same limits for all its writers.
/// A full store refuses new histories. It never evicts a committed history.
#[derive(Debug, Clone, Copy)]
pub struct SessionStoreLimits {
    /// Maximum committed conversations in the namespace.
    pub max_sessions: usize,
    /// Maximum file size for one complete snapshot, including metadata.
    pub max_snapshot_bytes: usize,
    /// Maximum idle, replayed histories held by this store. Zero disables caching.
    pub max_hot_sessions: usize,
}

impl Default for SessionStoreLimits {
    fn default() -> Self {
        Self {
            max_sessions: 1024,
            max_snapshot_bytes: 8 * 1024 * 1024,
            max_hot_sessions: 4,
        }
    }
}

/// Why opening or committing a named conversation failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SessionStoreError {
    /// An overlapping checkout would share a model's mutable context.
    #[error("this session is already checked out in this process")]
    Busy,
    /// Reload before retrying. A stale inference result must be discarded.
    #[error("the session changed or its namespace was cleared")]
    Conflict,
    /// No room for another key.
    #[error("the session count limit was reached")]
    Full,
    /// The history cannot fit within the configured file size.
    #[error("the snapshot exceeds its size limit")]
    TooLarge,
    /// A file failed integrity, format or identity checks.
    #[error("invalid session store data")]
    Invalid,
    /// The filesystem could not complete the operation.
    #[error("session store I/O failed: {0}")]
    Io(#[from] io::Error),
}

impl SessionStoreError {
    /// Classify a checkout or save failure without discarding the underlying error.
    pub fn failure_kind(&self) -> crate::FailureKind {
        use crate::FailureKind;
        match self {
            Self::Busy => FailureKind::Busy,
            Self::Conflict => FailureKind::Conflict,
            Self::Full | Self::TooLarge => FailureKind::ResourceLimit,
            Self::Invalid | Self::Io(_) => FailureKind::StorageFailed,
        }
    }
}

type Result<T> = std::result::Result<T, SessionStoreError>;

#[derive(Serialize, Deserialize)]
struct Snapshot<T> {
    epoch: Uuid,
    key: String,
    revision: SessionRevision,
    session: T,
}

type Checksum = [u8; 32];

/// Named session histories under one host-defined namespace.
///
/// Use a private, trusted local directory. Files contain plaintext history
/// and opaque host keys. The store needs file locking and atomic rename.
/// Each save publishes a complete snapshot. No weights, KV data, execution
/// bindings or model slots are kept here. Reads and writes are blocking.
/// A shared store serializes commits per namespace, never across inference.
///
/// ```
/// use gen2::session::SessionStore;
/// # let root = tempfile::tempdir()?;
/// let store = SessionStore::open(root.path(), "profile", Default::default())?;
/// let mut chat = store.session("thread")?;
/// chat.session_mut().push_user("Remember this.");
/// chat.save()?;
/// drop(chat);
/// assert_eq!(store.session("thread")?.session().messages().len(), 1);
/// # Ok::<(), gen2::session::SessionStoreError>(())
/// ```
pub struct SessionStore {
    dir: PathBuf,
    namespace: String,
    limits: SessionStoreLimits,
    hot: Mutex<VecDeque<HotSession>>,
    transitions: Mutex<Transitions>,
}

// Bound memory independently of both the number and size of session files.
// Only successful checkouts teach the predictor. Prefetches never do.
#[derive(Default)]
struct Transitions {
    epoch: Option<Uuid>,
    current: Option<String>,
    recent: VecDeque<(String, String)>,
}

impl Transitions {
    fn observe(&mut self, epoch: Uuid, key: &str) {
        if self.epoch != Some(epoch) {
            *self = Self {
                epoch: Some(epoch),
                ..Self::default()
            };
        }
        if key.len() > 256 {
            self.current = None;
            return;
        }
        if self.current.as_deref() == Some(key) {
            return;
        }
        if let Some(previous) = self.current.replace(key.to_owned()) {
            self.recent.push_front((previous, key.to_owned()));
            self.recent.truncate(128);
        }
    }

    fn predict(&self, epoch: Uuid) -> Option<String> {
        if self.epoch != Some(epoch) {
            return None;
        }
        let current = self.current.as_ref()?;
        let mut next = self.recent.iter().filter(|(from, _)| from == current);
        let (_, candidate) = next.next()?;
        let (_, previous) = next.next()?;
        (candidate == previous).then(|| candidate.clone())
    }
}

struct HotSession {
    checksum: Checksum,
    priority: i32,
    snapshot: Snapshot<Session>,
}

// The controller keys its state by SessionId. Independent store handles and
// even copies of a directory must never issue that same id concurrently.
static ACTIVE: LazyLock<Mutex<HashSet<SessionId>>> = LazyLock::new(Mutex::default);

/// An exclusive in-process checkout. Dropping it discards unsaved changes.
pub struct NamedSession<'a> {
    store: &'a SessionStore,
    key: String,
    epoch: Uuid,
    id: SessionId,
    base: Option<Checksum>,
    priority: i32,
    session: Session,
}

impl Drop for NamedSession<'_> {
    fn drop(&mut self) {
        ACTIVE.lock().remove(&self.id);
    }
}

impl SessionStore {
    /// Open or create a namespace. Names and keys are opaque UTF-8 strings,
    /// never path components. Each namespace has its own writer lock.
    pub fn open(
        root: impl AsRef<Path>,
        namespace: &str,
        limits: SessionStoreLimits,
    ) -> Result<Self> {
        let dir = root.as_ref().join(format!(
            "gen2-{}",
            hex::encode(Sha256::digest(namespace.as_bytes()))
        ));
        fs::create_dir_all(&dir)?;
        let store = Self {
            dir,
            namespace: namespace.to_owned(),
            limits,
            hot: Mutex::default(),
            transitions: Mutex::default(),
        };
        let _lock = store.lock()?;
        if store.dir.join("scope").try_exists()? {
            store.epoch()?;
        } else {
            store.new_epoch()?;
        }
        // No writer can still be using a staging file under this lock.
        for entry in fs::read_dir(&store.dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "pending") {
                fs::remove_file(path)?;
            }
        }
        Ok(store)
    }

    fn lock(&self) -> Result<File> {
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.dir.join("lock"))?;
        file.lock()?;
        Ok(file)
    }

    // A fixed-width epoch followed by the exact host namespace. A digest
    // collision must never grant access to someone else's files.
    fn epoch(&self) -> Result<Uuid> {
        let bytes = read_bounded(&self.dir.join("scope"), 16 + self.namespace.len())?;
        let (epoch, name) = bytes
            .split_at_checked(16)
            .ok_or(SessionStoreError::Invalid)?;
        if name != self.namespace.as_bytes() {
            return Err(SessionStoreError::Invalid);
        }
        Uuid::from_slice(epoch).map_err(|_| SessionStoreError::Invalid)
    }

    fn new_epoch(&self) -> Result<()> {
        let mut bytes = Uuid::new_v4().as_bytes().to_vec();
        bytes.extend_from_slice(self.namespace.as_bytes());
        publish(&self.dir, &self.dir.join("scope"), &bytes)
    }

    fn path(&self, key: &str, epoch: Uuid) -> PathBuf {
        let digest = Sha256::new()
            .chain_update(epoch.as_bytes())
            .chain_update(key.as_bytes())
            .finalize();
        self.dir.join(format!("{}.session", hex::encode(digest)))
    }

    /// Restore a conversation, or begin an empty one. A new key has no
    /// durable effect until its first successful [save](NamedSession::save).
    pub fn session(&self, key: &str) -> Result<NamedSession<'_>> {
        self.session_with_priority(key, 0)
    }

    /// Higher priority histories stay in this store's RAM cache longer.
    /// Ties favor recent checkouts and saves. No priority affects durability.
    pub fn session_with_priority(&self, key: &str, priority: i32) -> Result<NamedSession<'_>> {
        let _lock = self.lock()?;
        let epoch = self.epoch()?;
        let (base, session) = match self.read(key, epoch)? {
            Some((sum, session)) => (Some(sum), session),
            None => (None, Session::new()),
        };
        let id = session.id().clone();
        if !ACTIVE.lock().insert(id.clone()) {
            return Err(SessionStoreError::Busy);
        }
        if let Some(sum) = base
            && self.limits.max_hot_sessions > 0
        {
            self.cache(
                sum,
                priority,
                Snapshot {
                    key: key.into(),
                    epoch,
                    revision: session.revision(),
                    session: session.cached_copy(),
                },
            );
        }
        if self.limits.max_hot_sessions > 0 {
            self.transitions.lock().observe(epoch, key);
        }
        Ok(NamedSession {
            store: self,
            priority,
            key: key.to_owned(),
            epoch,
            id,
            base,
            session,
        })
    }

    fn read(&self, key: &str, epoch: Uuid) -> Result<Option<(Checksum, Session)>> {
        let bytes = match read_bounded(&self.path(key, epoch), self.limits.max_snapshot_bytes) {
            Err(SessionStoreError::Io(e)) if e.kind() == io::ErrorKind::NotFound => {
                return Ok(None);
            }
            other => other?,
        };
        let (stored, body) = bytes
            .split_at_checked(32)
            .ok_or(SessionStoreError::Invalid)?;
        let sum: Checksum = Sha256::digest(body).into();
        if sum != stored {
            return Err(SessionStoreError::Invalid);
        }
        if let Some(hit) = self.hot.lock().iter().find(|hit| {
            hit.checksum == sum && hit.snapshot.key == key && hit.snapshot.epoch == epoch
        }) {
            return Ok(Some((sum, hit.snapshot.session.cached_copy())));
        }
        let snapshot: Snapshot<Session> =
            serde_json::from_slice(body).map_err(|_| SessionStoreError::Invalid)?;
        if snapshot.epoch != epoch
            || snapshot.key != key
            || snapshot.revision != snapshot.session.revision()
        {
            return Err(SessionStoreError::Invalid);
        }
        Ok(Some((sum, snapshot.session)))
    }

    /// Prepare the most likely next saved conversation on a worker. Requires
    /// two matching recent transitions from the latest successful checkout.
    /// The returned key identifies the history admitted to the hot tier.
    /// Learning is local to this open store and never persisted.
    pub fn prewarm_next(&self, priority: i32) -> Result<Option<String>> {
        let _lock = self.lock()?;
        let epoch = self.epoch()?;
        let Some(key) = self.transitions.lock().predict(epoch) else {
            return Ok(None);
        };
        Ok(self.prewarm_in_epoch(&key, priority, epoch)?.then_some(key))
    }

    /// Replay an existing history ahead of checkout. Returns false for a
    /// missing key, a disabled cache or a lower priority than all retained
    /// histories. Does not check out a session or allocate a model context.
    pub fn prewarm(&self, key: &str, priority: i32) -> Result<bool> {
        if self.limits.max_hot_sessions == 0 {
            return Ok(false);
        }
        let _lock = self.lock()?;
        let epoch = self.epoch()?;
        self.prewarm_in_epoch(key, priority, epoch)
    }

    fn prewarm_in_epoch(&self, key: &str, priority: i32, epoch: Uuid) -> Result<bool> {
        let Some((sum, session)) = self.read(key, epoch)? else {
            return Ok(false);
        };
        Ok(self.cache(
            sum,
            priority,
            Snapshot {
                key: key.into(),
                epoch,
                revision: session.revision(),
                session,
            },
        ))
    }

    fn cache(&self, checksum: Checksum, priority: i32, snapshot: Snapshot<Session>) -> bool {
        let limit = self.limits.max_hot_sessions;
        if limit == 0 {
            return false;
        }
        let mut hot = self.hot.lock();
        hot.retain(|old| old.snapshot.epoch == snapshot.epoch && old.snapshot.key != snapshot.key);
        let index = hot.partition_point(|entry| entry.priority > priority);
        if index >= limit {
            return false;
        }
        hot.insert(
            index,
            HotSession {
                checksum,
                priority,
                snapshot,
            },
        );
        hot.truncate(limit);
        true
    }

    /// Drop the lowest priority cached histories, keeping at most `keep`.
    /// Active checkouts and durable snapshots stay intact.
    pub fn trim_hot(&self, keep: usize) {
        self.hot.lock().truncate(keep);
    }

    /// Number of replayed snapshots cached in memory.
    pub fn hot_len(&self) -> usize {
        self.hot.lock().len()
    }

    /// Remove all snapshots in this namespace and invalidate outstanding
    /// writes, including those for keys that have never been saved.
    /// A cleanup error can leave old files on disk. Once the new epoch
    /// is published those files are unreachable. Retry to finish removal.
    pub fn clear(&self) -> Result<()> {
        let _lock = self.lock()?;
        self.epoch()?;
        self.new_epoch()?;
        self.hot.lock().clear();
        *self.transitions.lock() = Transitions::default();
        for entry in fs::read_dir(&self.dir)? {
            let path = entry?.path();
            if path
                .extension()
                .is_some_and(|ext| ext == "session" || ext == "pending")
            {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    }
}

impl NamedSession<'_> {
    /// The caller-owned history.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Pass this session to an existing model. Keep the session in this
    /// checkout until inference ends. Replacing it bypasses id exclusivity.
    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    /// Commit changes only if the snapshot read at checkout is still current.
    /// A failed save leaves the caller's edits available for inspection.
    pub fn save(&mut self) -> Result<()> {
        let store = self.store;
        if self.session.id() != &self.id {
            return Err(SessionStoreError::Conflict);
        }
        let snapshot = Snapshot {
            epoch: self.epoch,
            key: self.key.clone(),
            revision: self.session.revision(),
            session: &self.session,
        };
        let mut output = BoundedBuffer {
            bytes: vec![0; 32],
            limit: store.limits.max_snapshot_bytes,
        };
        serde_json::to_writer(&mut output, &snapshot).map_err(|e| {
            if e.is_io() {
                SessionStoreError::TooLarge
            } else {
                SessionStoreError::Invalid
            }
        })?;
        let mut bytes = output.bytes;
        let sum: Checksum = Sha256::digest(&bytes[32..]).into();
        bytes[..32].copy_from_slice(&sum);
        // Replay before publication to catch non-roundtrippable data. Only
        // this cold copy can enter the cache, never a live engine binding.
        let replay: Snapshot<Session> =
            serde_json::from_slice(&bytes[32..]).map_err(|_| SessionStoreError::Invalid)?;
        if replay.session.revision() != snapshot.revision || replay.session.id() != &self.id {
            return Err(SessionStoreError::Invalid);
        }
        let _lock = store.lock()?;
        if store.epoch()? != self.epoch {
            return Err(SessionStoreError::Conflict);
        }
        match (self.base, store.read(&self.key, self.epoch)?) {
            (Some(base), Some((current, old)))
                if base == current && replay.session.events().starts_with(old.events()) => {}
            (None, None) => {
                let mut count = 0;
                for entry in fs::read_dir(&store.dir)? {
                    if entry?
                        .path()
                        .extension()
                        .is_some_and(|ext| ext == "session")
                    {
                        count += 1;
                    }
                }
                if count >= store.limits.max_sessions {
                    return Err(SessionStoreError::Full);
                }
            }
            _ => return Err(SessionStoreError::Conflict),
        }

        publish(&store.dir, &store.path(&self.key, self.epoch), &bytes)?;
        self.base = Some(sum);
        store.cache(sum, self.priority, replay);
        Ok(())
    }
}

// Enforce the cap during serialization, before buffering oversized media.
struct BoundedBuffer {
    bytes: Vec<u8>,
    limit: usize,
}

impl Write for BoundedBuffer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > self.limit.saturating_sub(self.bytes.len()) {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn read_bounded(path: &Path, max: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take((max as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > max {
        return Err(SessionStoreError::TooLarge);
    }
    Ok(bytes)
}

fn publish(dir: &Path, path: &Path, bytes: &[u8]) -> Result<()> {
    let mut temp = tempfile::Builder::new()
        .suffix(".pending")
        .tempfile_in(dir)?;
    temp.write_all(bytes)?;
    temp.as_file().sync_all()?;
    #[cfg(test)]
    crash_test::interrupt(path, "staged");
    temp.persist(path).map_err(|e| e.error)?;
    #[cfg(test)]
    crash_test::interrupt(path, "renamed");
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod crash_test {
    use super::*;

    fn open(root: &Path) -> SessionStore {
        SessionStore::open(root, "fault", SessionStoreLimits::default()).unwrap()
    }

    pub(super) fn interrupt(path: &Path, point: &str) {
        if path.extension().is_some_and(|ext| ext == "session")
            && std::env::var("GEN2_TEST_EXIT_AT").as_deref() == Ok(point)
            && std::env::var_os("GEN2_TEST_CRASH_ROOT").is_some_and(|root| path.starts_with(root))
        {
            std::process::exit(77);
        }
    }

    #[test]
    fn writer() {
        let Some(root) = std::env::var_os("GEN2_TEST_CRASH_ROOT") else {
            return;
        };
        let store = open(Path::new(&root));
        let mut chat = store.session("ticket").unwrap();
        chat.session_mut().push_user("second");
        chat.save().unwrap();
        panic!("publication hook was not exercised");
    }

    #[test]
    fn interruption_recovers_complete_snapshot_and_releases_lock() {
        for (boundary, expected) in [("staged", 1), ("renamed", 2)] {
            let dir = tempfile::tempdir().unwrap();
            {
                let store = open(dir.path());
                let mut chat = store.session("ticket").unwrap();
                chat.session_mut().push_user("first");
                chat.save().unwrap();
            }
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "api::session_store::crash_test::writer"])
                .env("GEN2_TEST_CRASH_ROOT", dir.path())
                .env("GEN2_TEST_EXIT_AT", boundary)
                .status()
                .unwrap();
            assert_eq!(status.code(), Some(77));
            let store = open(dir.path());
            let mut chat = store.session("ticket").unwrap();
            assert_eq!(chat.session().messages().len(), expected);
            assert_eq!(chat.session().messages()[0].text(), "first");
            assert!(
                fs::read_dir(&store.dir).unwrap().all(|p| p
                    .unwrap()
                    .path()
                    .extension()
                    .is_none_or(|s| s != "pending"))
            );
            chat.session_mut().push_user("after restart");
            chat.save().unwrap();
        }
    }
}
