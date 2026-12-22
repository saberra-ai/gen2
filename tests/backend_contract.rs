//! Frozen v1 consumer. Use only the downstream plugin imports and public API.
use gen2::{Runtime, advanced::plugin::*};
use std::{
    cell::Cell,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

#[derive(Debug)]
struct Consumer {
    version: u32,
    loads: Arc<AtomicUsize>,
    ready: Cell<bool>,
}

impl Backend for Consumer {
    fn backend_name(&self) -> &'static str {
        "consumer"
    }
    fn backend_contract_version(&self) -> u32 {
        self.version
    }
    fn load_model(&self, _: LoadRequest) -> Result<(), ExecError> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        self.ready.set(true);
        Ok(())
    }
    fn reload_model(&self) -> Result<(), ExecError> {
        self.ready.set(true);
        Ok(())
    }
    fn unload_model(&self) {
        self.ready.set(false);
    }
    fn is_model_loaded(&self) -> bool {
        self.ready.get()
    }
    fn upload_settings(&self, settings: Settings) -> Result<(), ExecError> {
        settings.validate()
    }
    fn settings(&self) -> Arc<Settings> {
        Arc::default()
    }
    fn settings_version(&self) -> u64 {
        1
    }
    fn hooks(&self) -> Arc<HookBus> {
        Arc::new(HookBus::new())
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities::TEXT
    }
    fn stats(&self) -> ExecutionStats {
        ExecutionStats::default()
    }
    fn first_token_tier(&self) -> LatencyTier {
        LatencyTier::Fast
    }
    fn start_session(&self, spec: SessionSpec) -> Result<Arc<dyn BackendSession>, ExecError> {
        assert!(!spec.messages.is_empty());
        Ok(Arc::new(Conversation))
    }
    fn end_session(&self, _: SessionId) -> Result<(), ExecError> {
        Ok(())
    }
}

impl LocalBackend for Consumer {
    fn n_ctx(&self) -> usize {
        512
    }
}

#[derive(Debug)]
struct Conversation;

impl BackendSession for Conversation {
    fn id(&self) -> SessionId {
        1
    }
    fn pause(&self) {}
    fn resume(&self) {}
    fn stop(&self) {}
    fn append_messages(&self, messages: Vec<Message>) -> Result<usize, ExecError> {
        Ok(messages.len())
    }
    fn pull(&self, spec: GenSpec) -> Result<Box<dyn TokenPullerDyn>, ExecError> {
        assert_eq!(spec.max_tokens, Some(8));
        Ok(Box::new(Events(
            [
                TokenEvent::Token(Token {
                    id: 1,
                    text: "v1 works".into(),
                    logprob: None,
                }),
                TokenEvent::Eos,
            ]
            .into_iter(),
        )))
    }
}
struct Events(std::array::IntoIter<TokenEvent, 2>);
impl TokenPullerDyn for Events {
    fn next_event(&mut self) -> Option<Result<TokenEvent, ExecError>> {
        self.0.next().map(Ok)
    }
}

fn plugin(name: &'static str, version: u32, loads: Arc<AtomicUsize>) -> BackendPlugin {
    BackendPlugin {
        name,
        claims: |p| p.extension().is_some_and(|e| e == "contract"),
        make: Box::new(move || {
            Box::new(Consumer {
                version,
                loads: loads.clone(),
                ready: Cell::new(false),
            })
        }),
    }
}

#[test]
fn downstream_v1_generates_through_the_public_api() {
    assert_eq!(BACKEND_CONTRACT_VERSION, 1);
    let loads = Arc::new(AtomicUsize::new(0));
    let rt = Runtime::builder()
        .backend(plugin("consumer", 1, loads.clone()))
        .build()
        .unwrap();
    let model = rt.load("no-filesystem.contract").unwrap();
    assert_eq!(
        model.generate("hello").max_tokens(8).run().unwrap().text(),
        "v1 works"
    );
    assert_eq!(loads.load(Ordering::SeqCst), 1);
}

#[test]
fn incompatible_factories_never_load_weights() {
    for (name, version, expected) in [
        ("consumer", 2, "contract v2"),
        ("wrong", 1, "constructed backend"),
    ] {
        let loads = Arc::new(AtomicUsize::new(0));
        let rt = Runtime::builder()
            .backend(plugin(name, version, loads.clone()))
            .build()
            .unwrap();
        let err = rt.load("reject.contract").unwrap_err();
        assert!(err.to_string().contains(expected), "{err}");
        assert_eq!(loads.load(Ordering::SeqCst), 0);
        assert_eq!(rt.admission_ledger().unwrap().loading_mb, 0);
    }
}

#[test]
fn registrations_require_distinct_nonreserved_names() {
    for name in [
        "consumer", "", " onnx", "llamacpp", "onnx", "none", "unknown",
    ] {
        let rt = Runtime::builder()
            .backend(plugin("consumer", 1, Arc::default()))
            .backend(plugin(name, 1, Arc::default()))
            .build();
        assert!(rt.is_err(), "accepted name {name:?}");
    }
}
