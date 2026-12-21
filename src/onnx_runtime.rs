//! One process-global native library policy shared by speech and Laya.

use ort::environment::Environment;
use std::{
    path::{Path, PathBuf},
    sync::Mutex,
};

pub(crate) fn initialize(path: Option<&Path>) -> Result<Environment, String> {
    // ORT allows one environment per process. Keep it alive across sessions
    // and serialize the first initialization across the two backends.
    static ENV: Mutex<Option<(Option<PathBuf>, Environment)>> = Mutex::new(None);
    #[cfg(feature = "onnx-dynamic")]
    let library = Some(
        path.ok_or("set native_library to the packaged ONNX Runtime 1.24 library")?
            .canonicalize()
            .map_err(|e| e.to_string())?,
    );
    #[cfg(not(feature = "onnx-dynamic"))]
    let library = {
        let _ = path;
        None
    };
    let mut loaded = ENV
        .lock()
        .map_err(|_| "ONNX initialization lock poisoned")?;
    if let Some((previous, env)) = loaded.as_ref() {
        if previous != &library {
            return Err("another ONNX library is already initialized in this process".into());
        }
        return Ok(env.clone());
    }
    #[cfg(feature = "onnx-dynamic")]
    let builder = {
        let path = library
            .as_deref()
            .expect("dynamic library path checked above");
        // Preflight the stable C API before initializing the binding. Keep
        // this handle alive until the binding owns its library handle.
        let _native = preflight(path)?;
        ort::init_from(path).map_err(|e| e.to_string())?
    };
    #[cfg(not(feature = "onnx-dynamic"))]
    let builder = ort::init();
    let env = builder.build().map_err(|e| e.to_string())?;
    *loaded = Some((library, env.clone()));
    Ok(env)
}

#[cfg(feature = "onnx-dynamic")]
fn preflight(path: &std::path::Path) -> Result<libloading::Library, String> {
    // SAFETY: the host-selected library is trusted native code. Only ORT's
    // stable two-function API base is read; its pointer and requested ABI are
    // checked before the versioned bindings are allowed to initialize.
    let native = unsafe { libloading::Library::new(path) }.map_err(|e| e.to_string())?;
    let base = unsafe {
        native.get::<unsafe extern "system" fn() -> *const ort::sys::OrtApiBase>(b"OrtGetApiBase\0")
    }
    .map_err(|e| format!("not an ONNX Runtime library: {e}"))?;
    let base = unsafe { base().as_ref() }.ok_or("ONNX Runtime returned a null API base")?;
    let version = unsafe { (base.GetVersionString)() };
    if version.is_null() {
        return Err("ONNX Runtime returned a null version".into());
    }
    let version = unsafe { std::ffi::CStr::from_ptr(version) }.to_string_lossy();
    let minor = version
        .split('.')
        .nth(1)
        .and_then(|v| v.parse::<u32>().ok());
    if minor.is_none_or(|v| v < ort::MINOR_VERSION)
        || unsafe { (base.GetApi)(ort::MINOR_VERSION) }.is_null()
    {
        return Err(format!(
            "ONNX Runtime API {} (1.{}.x or newer) is required; got {version}",
            ort::MINOR_VERSION,
            ort::MINOR_VERSION
        ));
    }
    Ok(native)
}
