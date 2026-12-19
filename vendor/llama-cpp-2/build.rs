//! Forward the native backend directory to the Rust wrapper.
fn main() {
    if let Ok(dir) = std::env::var("DEP_LLAMA_BACKENDS_DIR") {
        println!("cargo:rustc-env=GGML_BACKENDS_DIR={dir}");
    }
}
