use std::{env, fs, path::Path, process::Command};

fn llama_revision() -> Option<String> {
    println!("cargo:rerun-if-env-changed=GEN2_LLAMA_PREBUILT");
    if let Some(dir) = env::var_os("GEN2_LLAMA_PREBUILT") {
        let path = Path::new(&dir).join("manifest.json");
        println!("cargo:rerun-if-changed={}", path.display());
        let metadata: serde_json::Value = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
        return Some(metadata["native"].as_str()?.to_owned());
    }
    let source = Path::new("vendor/llama-cpp-sys-2/llama.cpp");
    if !source.join(".git").exists() {
        return None;
    }
    let git = |args: &[&str]| {
        let result = Command::new("git")
            .current_dir(source)
            .args(args)
            .output()
            .ok()?;
        result
            .status
            .success()
            .then(|| String::from_utf8_lossy(&result.stdout).trim().to_owned())
    };
    let repo = git(&["rev-parse", "--absolute-git-dir"])?;
    println!("cargo:rerun-if-changed={repo}/HEAD");
    if let Some(reference) = git(&["symbolic-ref", "-q", "HEAD"]) {
        println!("cargo:rerun-if-changed={repo}/{reference}");
    }
    git(&["rev-parse", "HEAD"])
}

fn main() {
    if cfg!(feature = "backend-llamacpp")
        && let Some(revision) = llama_revision()
        && revision.len() == 40
        && revision.bytes().all(|b| b.is_ascii_hexdigit())
    {
        println!("cargo:rustc-env=GEN2_LLAMA_REVISION={revision}");
    }
    #[cfg(feature = "asr-resample-soxr")]
    {
        println!("cargo:rerun-if-changed=assets/bark/soxr");
        // Match Python-SoXR 1.1.0's bundled libsoxr configuration, including
        // the SIMD/PFFFT HQ engine. Scalar FFT4G changes greedy word decisions
        // on a measured Windows fixture despite very small sample errors.
        let destination = cmake::Config::new("assets/bark/soxr")
            .profile("Release")
            .define("BUILD_TESTS", "OFF")
            .define("BUILD_EXAMPLES", "OFF")
            .define("WITH_OPENMP", "OFF")
            .define("WITH_LSR_BINDINGS", "OFF")
            .define("BUILD_SHARED_LIBS", "OFF")
            .define("CMAKE_POSITION_INDEPENDENT_CODE", "ON")
            .build();
        println!(
            "cargo:rustc-link-search=native={}/lib",
            destination.display()
        );
        println!("cargo:rustc-link-lib=static=soxr");
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
            println!("cargo:rustc-link-lib=m");
        }
    }
}
