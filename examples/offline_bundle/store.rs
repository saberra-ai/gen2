//! A trusted host pins the manifest digest separately from the transported
//! files. Each store is a private directory managed by one host.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};
use tempfile::{NamedTempFile, TempDir};

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pin {
    bytes: u64,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Projector,
    Draft,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Companion {
    kind: Kind,
    pin: Pin,
    license: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    weights: Pin,
    license: String,
    companion: Option<Companion>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Embedded {
    pub tokenizer: String,
    pub vocab: u32,
    pub template_sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    source: Source,
    embedded: Embedded,
    runtime: Pin,
    os: String,
    arch: String,
    gen2: String,
    runtime_licenses: String,
}

pub struct Installed {
    pub weights: PathBuf,
    pub companion: Option<(Kind, PathBuf)>,
    pub runtime: Pin,
}

const MANIFEST: &str = "manifest.json";
const MAX_MANIFEST_BYTES: u64 = 64 * 1024;

fn digest(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

fn check_digest(id: &str) -> Result<()> {
    ensure!(
        id.len() == 64
            && id
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "expected a lowercase SHA-256 digest"
    );
    Ok(())
}

fn regular(path: &Path) -> Result<u64> {
    let metadata = path
        .symlink_metadata()
        .with_context(|| format!("missing {}", path.display()))?;
    ensure!(
        metadata.is_file() && metadata.len() != 0,
        "expected a nonempty regular file at {}",
        path.display()
    );
    Ok(metadata.len())
}

pub fn pin(path: &Path) -> Result<Pin> {
    regular(path)?;
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 128 * 1024];
    let mut bytes = 0;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
        bytes += n as u64;
    }
    Ok(Pin {
        bytes,
        sha256: hex::encode(hash.finalize()),
    })
}

fn verify(path: &Path, expected: &Pin) -> Result<()> {
    ensure!(
        regular(path)? == expected.bytes,
        "wrong size for {}",
        path.display()
    );
    ensure!(
        &pin(path)? == expected,
        "checksum mismatch for {}",
        path.display()
    );
    Ok(())
}

fn copy(source: &Path, dest: &Path, expected: &Pin) -> Result<()> {
    ensure!(
        regular(source)? == expected.bytes,
        "wrong size for {}",
        source.display()
    );
    fs::copy(source, dest)?;
    #[cfg(windows)]
    File::options().write(true).open(dest)?.sync_all()?;
    #[cfg(not(windows))]
    File::open(dest)?.sync_all()?;
    verify(dest, expected)
}

fn sync_dir(path: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(path)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

fn publish(dir: TempDir, dest: &Path) -> Result<()> {
    sync_dir(dir.path())?;
    fs::rename(dir.path(), dest)?;
    sync_dir(dest.parent().unwrap())
}

impl Source {
    fn validate(&self) -> Result<()> {
        ensure!(
            !self.license.trim().is_empty(),
            "missing model license metadata"
        );
        if let Some(extra) = &self.companion {
            ensure!(
                !extra.license.trim().is_empty(),
                "missing companion license metadata"
            );
        }
        Ok(())
    }
}

impl Manifest {
    fn files(&self) -> impl Iterator<Item = (&'static str, &Pin)> {
        [
            ("weights.gguf", &self.source.weights),
            ("runtime", &self.runtime),
        ]
        .into_iter()
        .chain(
            self.source
                .companion
                .iter()
                .map(|c| ("companion.gguf", &c.pin)),
        )
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.version == 1, "unsupported bundle version");
        ensure!(
            self.os == std::env::consts::OS && self.arch == std::env::consts::ARCH,
            "runtime target mismatch"
        );
        ensure!(
            !self.gen2.is_empty() && !self.runtime_licenses.trim().is_empty(),
            "missing runtime metadata"
        );
        self.source.validate()?;
        ensure!(
            !self.embedded.tokenizer.trim().is_empty() && self.embedded.vocab > 0,
            "missing embedded tokenizer"
        );
        check_digest(&self.embedded.template_sha256)?;
        for (_, file) in self.files() {
            ensure!(file.bytes > 0, "empty artifact");
            check_digest(&file.sha256)?;
        }
        Ok(())
    }
}

/// The trusted preparation host supplies a local binary with its native runtime linked in.
pub fn prepare(
    approval: &str,
    weights: &Path,
    companion: Option<&Path>,
    executable: &Path,
    output: &Path,
    inspect: impl FnOnce(&Path) -> Result<Embedded>,
) -> Result<String> {
    let source: Source = serde_json::from_str(approval)?;
    source.validate()?;
    ensure!(
        source.companion.is_some() == companion.is_some(),
        "expected companion and supplied file disagree"
    );
    ensure!(!output.try_exists()?, "bundle destination already exists");
    let parent = output.parent().context("invalid destination")?;
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let temp = TempDir::new_in(parent)?;
    let model = temp.path().join("weights.gguf");
    copy(weights, &model, &source.weights)?;
    if let (Some(path), Some(extra)) = (companion, &source.companion) {
        copy(path, &temp.path().join("companion.gguf"), &extra.pin)?;
    }
    let runtime = pin(executable)?;
    copy(executable, &temp.path().join("runtime"), &runtime)?;
    let manifest = Manifest {
        version: 1,
        source,
        embedded: inspect(&model)?,
        runtime,
        os: std::env::consts::OS.into(),
        arch: std::env::consts::ARCH.into(),
        gen2: env!("CARGO_PKG_VERSION").into(),
        runtime_licenses: "Gen2 MIT, llama.cpp MIT".into(),
    };
    manifest.validate()?;
    let data = serde_json::to_vec_pretty(&manifest)?;
    ensure!(
        data.len() as u64 <= MAX_MANIFEST_BYTES,
        "manifest too large"
    );
    let mut file = File::create(temp.path().join(MANIFEST))?;
    file.write_all(&data)?;
    file.sync_all()?;
    publish(
        temp,
        &parent.join(output.file_name().context("missing bundle name")?),
    )?;
    Ok(digest(&data))
}

fn read_manifest(dir: &Path, id: &str) -> Result<(Manifest, Vec<u8>)> {
    check_digest(id)?;
    ensure!(
        dir.symlink_metadata()?.is_dir(),
        "expected a local bundle directory"
    );
    let path = dir.join(MANIFEST);
    ensure!(regular(&path)? <= MAX_MANIFEST_BYTES, "manifest too large");
    let data = fs::read(path)?;
    ensure!(
        digest(&data) == id,
        "manifest does not match the trusted pin"
    );
    let manifest: Manifest = serde_json::from_slice(&data)?;
    manifest.validate()?;
    Ok((manifest, data))
}

/// Copy into the destination filesystem. A failed or interrupted stage cannot
/// change the active version. An existing version must still verify on reuse.
pub fn stage(root: &Path, bundle: &Path, id: &str, budget: u64) -> Result<()> {
    let (manifest, data) = read_manifest(bundle, id)?;
    let release = root.join(id);
    if release.try_exists()? {
        verified(root, id)?;
        return Ok(());
    }
    let needed = manifest
        .files()
        .try_fold(data.len() as u64, |size, (_, file)| {
            size.checked_add(file.bytes)
        })
        .context("bundle size overflow")?;
    if needed > budget {
        return Err(io::Error::new(
            io::ErrorKind::StorageFull,
            "bundle exceeds available disk budget",
        )
        .into());
    }
    fs::create_dir_all(root)?;
    let temp = TempDir::with_prefix_in(".incoming-", root)?;
    for (name, expected) in manifest.files() {
        copy(&bundle.join(name), &temp.path().join(name), expected)?;
    }
    let mut file = File::create(temp.path().join(MANIFEST))?;
    file.write_all(&data)?;
    file.sync_all()?;
    publish(temp, &release)
}

fn verified(root: &Path, id: &str) -> Result<Installed> {
    check_digest(id)?;
    let dir = root.join(id).canonicalize()?;
    ensure!(
        dir == root.canonicalize()?.join(id),
        "linked release directory"
    );
    let (manifest, _) = read_manifest(&dir, id)?;
    for (name, expected) in manifest.files() {
        verify(&dir.join(name), expected)?;
    }
    Ok(Installed {
        weights: dir.join("weights.gguf"),
        companion: manifest
            .source
            .companion
            .map(|c| (c.kind, dir.join("companion.gguf"))),
        runtime: manifest.runtime,
    })
}

/// Roll back by activating an earlier host-approved pin.
pub fn activate(root: &Path, id: &str) -> Result<()> {
    verified(root, id)?;
    let mut pointer = NamedTempFile::new_in(root)?;
    pointer.write_all(id.as_bytes())?;
    pointer.as_file().sync_all()?;
    pointer.persist(root.join("current"))?;
    sync_dir(root)
}

pub fn open(root: &Path, id: &str) -> Result<Installed> {
    check_digest(id)?;
    let current = root.join("current");
    ensure!(
        regular(&current)? == 64 && fs::read_to_string(current)? == id,
        "active bundle does not match the trusted pin"
    );
    verified(root, id)
}
