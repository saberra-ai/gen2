fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if let Ok(os) = std::env::var("CARGO_CFG_TARGET_OS")
        && matches!(os.as_str(), "macos" | "ios")
    {
        println!("cargo:rerun-if-changed=src/api/runtime/host/device.m");
        println!("cargo:rerun-if-changed=src/memory/apple.m");
        println!("cargo:rustc-link-lib=framework=Metal");
        cc::Build::new()
            .file("src/memory/apple.m")
            .file("src/api/runtime/host/device.m")
            .compile("gen2_device");
        println!("cargo:rustc-link-lib=framework=Foundation");
        if os == "macos" {
            println!("cargo:rustc-link-lib=framework=IOKit");
        }
    }
    if cfg!(feature = "backend-llamacpp")
        && let Ok(revision) = std::env::var("DEP_LLAMA_GEN2_REVISION")
        && revision.len() == 40
        && revision.bytes().all(|b| b.is_ascii_hexdigit())
    {
        println!("cargo:rustc-env=GEN2_LLAMA_REVISION={revision}");
    }
    if std::env::var("DEP_LLAMA_GEN2_FIXED_REPACK").as_deref() == Ok("1") {
        println!("cargo:rustc-env=GEN2_FIXED_REPACK=1");
    }
    if std::env::var("DEP_LLAMA_GEN2_ARM_BATCH_PARITY").as_deref() == Ok("1") {
        println!("cargo:rustc-env=GEN2_ARM_BATCH_PARITY=1");
    }
    if std::env::var("DEP_LLAMA_GEN2_MAPPED_VOCAB").as_deref() == Ok("1") {
        println!("cargo:rustc-env=GEN2_MAPPED_VOCAB=1");
    }
    if std::env::var("DEP_LLAMA_GEN2_METAL_CHECKPOINTS").as_deref() == Ok("1") {
        println!("cargo:rustc-env=GEN2_METAL_CHECKPOINTS=1");
    }
    if std::env::var("DEP_LLAMA_GEN2_SHORT_PREFILL").as_deref() == Ok("1") {
        println!("cargo:rustc-env=GEN2_SHORT_PREFILL_KERNEL=1");
    }
    if std::env::var("DEP_LLAMA_GEN2_LAZY_METAL").as_deref() == Ok("1") {
        println!("cargo:rustc-env=GEN2_LAZY_METAL=1");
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
