//! See include/gen2.h for the ABI and host lifetime contract.
mod catalog;
mod cloud;
use catalog::{Catalog, Plan};
use gen2::{
    Event, FailureKind, Model, Runtime, Session,
    event::Canceller,
    model::ThinkingMode,
    output::FinishReason,
    planning::{
        Candidate, DegradationPolicy, ExecutionReceipt, HostSignals, Pressure, Request, Task,
        Thermal,
    },
};
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    ffi::{CStr, c_char},
    panic::catch_unwind,
    sync::{
        Arc, Condvar, LazyLock, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

#[repr(C)]
pub struct Reply {
    code: i32,
    value: u64,
}
const OK: i32 = 0;
const PENDING: i32 = 1;
const EVENT: i32 = 2;
const DONE: i32 = 3;
const SHORT: i32 = 4;
const IDLE: i32 = 5;
const BUSY: i32 = 6;
const INVALID: i32 = -1;
const STALE: i32 = -2;
const ERROR: i32 = -3;
const PANIC: i32 = -4;
const RESOURCE: i32 = -5;

const SCHEMA_VERSION: u32 = 1;
const WAIT: u64 = 1;
const NEW_SESSION: u64 = 1 << 1;
const GREEDY: u64 = 1 << 2;
const PREPARE_MESSAGE: u64 = 1 << 3;
const PREPARE_OPENING: u64 = 1 << 4;
const INVOCATION: u64 = 1 << 5;
const ERROR_DETAILS: u64 = 1 << 6;
const PROMPT_LOOKUP: u64 = 1 << 7;
const MEDIA: u64 = 1 << 8;

#[derive(Debug, serde::Serialize)]
struct Failure {
    version: u32,
    status: i32,
    failure_kind: &'static str,
    failure_code: Option<String>,
    reasons: Vec<gen2::planning::Reason>,
    #[serde(skip)]
    message: String,
}
type Result<T> = std::result::Result<T, Failure>;

impl Failure {
    fn new(status: i32, kind: FailureKind, message: impl ToString) -> Self {
        Self {
            version: SCHEMA_VERSION,
            status,
            failure_kind: kind.as_str(),
            failure_code: None,
            reasons: Vec::new(),
            message: message.to_string().replace('\0', "\\0"),
        }
    }
}
impl From<gen2::Error> for Failure {
    fn from(error: gen2::Error) -> Self {
        let mut failure = Self::new(ERROR, error.failure_kind(), &error);
        failure.failure_code = error.code().map(str::to_owned);
        if let gen2::Error::Admission(refusal) = error {
            failure.reasons = refusal.reasons().to_vec();
        }
        failure
    }
}
impl From<serde_json::Error> for Failure {
    fn from(error: serde_json::Error) -> Self {
        Self::new(ERROR, FailureKind::Other, error)
    }
}
fn invalid(message: impl ToString) -> Failure {
    Failure::new(INVALID, FailureKind::InvalidRequest, message)
}
fn resource(message: impl ToString) -> Failure {
    Failure::new(RESOURCE, FailureKind::ResourceLimit, message)
}
fn panic_error() -> Failure {
    Failure::new(
        PANIC,
        FailureKind::Other,
        "worker panicked; close the handle",
    )
}
fn status(code: i32) -> Reply {
    Reply { code, value: 0 }
}

thread_local! { static LAST: RefCell<Option<Failure>> = const { RefCell::new(None) }; }
fn boundary(f: impl FnOnce() -> Result<Reply> + std::panic::UnwindSafe) -> Reply {
    let error = match catch_unwind(f) {
        Ok(Ok(reply)) => return reply,
        Ok(Err(error)) => error,
        Err(_) => Failure::new(PANIC, FailureKind::Other, "native boundary panicked"),
    };
    let code = error.status;
    let _ = LAST.try_with(|s| s.replace(Some(error)));
    status(code)
}

unsafe fn text(p: *const c_char) -> Result<String> {
    if p.is_null() {
        return Err(invalid("null string"));
    }
    // SAFETY: The host guarantees a readable terminated string for the call.
    let input = unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| invalid("invalid UTF-8"))?;
    if input.is_empty() {
        return Err(invalid("empty string"));
    }
    Ok(input.to_owned())
}

struct Buffer {
    out: *mut c_char,
    cap: usize,
}
impl Buffer {
    unsafe fn new(out: *mut c_char, cap: usize) -> Result<Self> {
        if out.is_null() && cap != 0 {
            return Err(invalid("null output"));
        }
        Ok(Self { out, cap })
    }
    fn write(&self, code: i32, s: &str) -> Reply {
        let len = s.len() + 1;
        if self.cap < len {
            return Reply {
                code: SHORT,
                value: len as u64,
            };
        }
        // SAFETY: Buffer construction requires exclusive writable storage.
        unsafe {
            self.out
                .cast::<u8>()
                .copy_from_nonoverlapping(s.as_ptr(), s.len());
            self.out.add(s.len()).write(0);
        }
        Reply {
            code,
            value: len as u64,
        }
    }
}

struct Conversation {
    plan: Option<Arc<Plan>>,
    latest: Option<ExecutionReceipt>,
    pending_analysis: Option<String>,
    load_report: Option<Arc<str>>,
    model: Option<Model>,
    session: Arc<Mutex<Session>>,
    #[cfg(feature = "llama")]
    preparation: Option<Box<gen2::planning::QueuedMessage>>,
    active: Option<Worker>,
}
enum Decoding {
    Cloud(Box<cloud::Request>),
    Fallback {
        endpoint: Box<cloud::Endpoint>,
        prompt: String,
        pricing: Option<gen2::cloud::Pricing>,
    },
    Speech,
    Transcribe,
    Sample,
    Greedy,
    #[cfg(feature = "llama-prompt-lookup")]
    Lookup(std::time::Duration),
}

#[derive(Default)]
struct EventQueue {
    state: Mutex<QueueState>,
    readable: Condvar,
    writable: Condvar,
}

#[derive(Default)]
struct QueueState {
    events: VecDeque<(i32, String)>,
    finished: bool,
    closed: bool,
}

impl EventQueue {
    fn wait(&self, timeout: Duration) -> Result<Reply> {
        let state = self.state.lock().map_err(|_| panic_error())?;
        self.wait_locked(state, timeout)
    }

    fn wait_locked(
        &self,
        state: std::sync::MutexGuard<'_, QueueState>,
        timeout: Duration,
    ) -> Result<Reply> {
        let (state, timeout) = self
            .readable
            .wait_timeout_while(state, timeout, |s| {
                s.events.is_empty() && !s.finished && !s.closed
            })
            .map_err(|_| panic_error())?;
        if state.closed {
            return Err(stale());
        }
        Ok(status(if timeout.timed_out() { PENDING } else { OK }))
    }

    fn close(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
        self.readable.notify_all();
        self.writable.notify_one();
    }
}

#[derive(serde::Serialize)]
struct TextEvent<'a> {
    text: &'a str,
}
const FIRST_AUDIO_SAMPLES: usize = 256;

#[derive(serde::Serialize)]
struct AudioEvent<'a> {
    speech: &'a [f32],
    sample_rate: u32,
}

struct Producer(Arc<EventQueue>);
impl Producer {
    fn send(&self, event: (i32, String)) -> bool {
        let queue = &self.0;
        let state = queue.state.lock().unwrap();
        let mut state = queue
            .writable
            .wait_while(state, |s| s.events.len() >= 16 && !s.closed)
            .unwrap();
        if state.closed {
            return false;
        }
        state.events.push_back(event);
        if state.events.len() == 1 {
            queue.readable.notify_all();
        }
        true
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        self.0
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finished = true;
        self.0.readable.notify_all();
    }
}

struct Worker {
    invocation: u64,
    #[cfg(feature = "llama")]
    preparation: Option<Box<gen2::planning::QueuedMessage>>,
    cancel: Canceller,
    events: Arc<EventQueue>,
    thread: JoinHandle<Result<()>>,
}
impl Worker {
    fn start(
        model: Model,
        conversation: &mut Conversation,
        prompt: gen2::Input,
        tokens: u32,
        decoding: Decoding,
    ) -> Result<(Self, Option<ExecutionReceipt>)> {
        static NEXT_INVOCATION: AtomicU64 = AtomicU64::new(1);
        let invocation = next_id(&NEXT_INVOCATION)?;
        let session = conversation.session.clone();
        let (ready, setup) = mpsc::channel();
        let events = Arc::new(EventQueue::default());
        let tx = Producer(events.clone());
        let thread = thread::Builder::new()
            .spawn(move || {
                if let Decoding::Fallback {
                    endpoint,
                    prompt,
                    pricing,
                } = decoding
                {
                    let (selected, stream) = model.local_first_stream(
                        &prompt,
                        tokens as usize,
                        gen2::cloud::Privacy::AllowPromptOnCapacity,
                        || endpoint.connect(),
                    )?;
                    if ready.send((stream.canceller(), None)).is_err() {
                        return Ok(());
                    }
                    return Self::produce(stream, tx, true, pricing, Some(selected));
                }
                let mut session = session.lock().map_err(|_| panic_error())?;
                let turn = model
                    .turn(&mut session)
                    .reasoning(ThinkingMode::Off)
                    .max_tokens(tokens as usize);
                let cloud = matches!(decoding, Decoding::Cloud(_));
                let turn = if cloud { turn } else { turn.input(prompt) };
                let mut pricing = None;
                let mut turn = match decoding {
                    Decoding::Fallback { .. } => unreachable!(),
                    Decoding::Cloud(req) => {
                        pricing = req.pricing;
                        req.apply(turn)?
                    }
                    Decoding::Speech => turn
                        .greedy()
                        .system_override("Perform TTS in American English using a female voice.")
                        .output_mode(gen2::output::OutputMode::Speech),
                    Decoding::Transcribe => {
                        turn.greedy().system_override("Perform ASR in English.")
                    }
                    Decoding::Sample => turn,
                    Decoding::Greedy => turn.greedy(),
                    #[cfg(feature = "llama-prompt-lookup")]
                    Decoding::Lookup(limit) => turn.greedy().prompt_lookup_with_block_limit(limit),
                };
                if ready
                    .send((turn.canceller(), turn.execution_receipt()))
                    .is_err()
                {
                    return Ok(());
                }
                Self::produce(
                    turn.stream()?.without_collected_speech(),
                    tx,
                    cloud,
                    pricing,
                    None,
                )
            })
            .map_err(resource)?;
        let Ok((cancel, receipt)) = setup.recv() else {
            thread.join().map_err(|_| panic_error())??;
            return Err(panic_error());
        };
        Ok((
            Self {
                #[cfg(feature = "llama")]
                preparation: conversation.preparation.take(),
                invocation,
                cancel,
                events,
                thread,
            },
            receipt,
        ))
    }
    fn produce(
        mut stream: gen2::EventStream<'_>,
        tx: Producer,
        cloud: bool,
        pricing: Option<gen2::cloud::Pricing>,
        route: Option<gen2::cloud::Route>,
    ) -> Result<()> {
        let mut first_audio = true;
        for e in stream.by_ref() {
            match e? {
                Event::TextDelta(text) => {
                    if !tx.send((EVENT, serde_json::to_string(&TextEvent { text: &text })?)) {
                        return Ok(());
                    }
                }
                Event::ToolCallStart { id, name } if cloud => {
                    let record = serde_json::json!({"tool_start":{"id":id.as_ref(),"name":name}});
                    if !tx.send((EVENT, record.to_string())) {
                        return Ok(());
                    }
                }
                Event::ToolCallArgumentsDelta { id, delta } if cloud => {
                    let record = serde_json::json!({"tool_delta":{"id":id.as_ref(),"delta":delta}});
                    if !tx.send((EVENT, record.to_string())) {
                        return Ok(());
                    }
                }
                Event::ToolCallEnd { call } if cloud => {
                    let record = serde_json::json!({"tool_call":{
                        "id":call.id.as_ref(),"name":call.name,"arguments":call.arguments
                    }});
                    if !tx.send((EVENT, record.to_string())) {
                        return Ok(());
                    }
                }
                Event::SpeechDelta(chunk) => {
                    // Deliver the first ~10 ms promptly, then amortize event overhead.
                    let mut rest = chunk.samples.as_slice();
                    while !rest.is_empty() {
                        let limit = if first_audio {
                            FIRST_AUDIO_SAMPLES
                        } else {
                            4096
                        };
                        let (speech, tail) = rest.split_at(rest.len().min(limit));
                        rest = tail;
                        first_audio = false;
                        let part = AudioEvent {
                            speech,
                            sample_rate: chunk.sample_rate,
                        };
                        if !tx.send((EVENT, serde_json::to_string(&part)?)) {
                            return Ok(());
                        }
                    }
                }
                _ => {}
            }
        }
        let response = stream.finish()?;
        if !matches!(
            response.finish_reason(),
            FinishReason::Stop
                | FinishReason::Length
                | FinishReason::ToolCall
                | FinishReason::Cancelled
                | FinishReason::ContentFilter
        ) {
            return Err(Failure::new(
                ERROR,
                FailureKind::GenerationFailed,
                "unsuccessful terminal status",
            ));
        }
        let mut done = serde_json::json!({"finish":response.finish_reason().to_string()});
        if let Some(route) = route {
            match route {
                gen2::cloud::Route::Local => done["route"] = "local".into(),
                gen2::cloud::Route::Cloud(cause) => {
                    done["route"] = "cloud".into();
                    done["fallback_reason"] = cause.as_str().into();
                }
            }
        }
        if cloud && response.stats().provider_usage() {
            done["usage"] = serde_json::json!({"input_tokens":response.usage.prompt_tokens,"output_tokens":response.usage.completion_tokens});
            if let Some(cost) = pricing.and_then(|p| response.estimated_cost_usd(p)) {
                done["estimated_cost_usd"] = serde_json::json!(cost);
            }
        }
        tx.send((DONE, done.to_string()));
        Ok(())
    }
    fn join(self) -> Result<()> {
        self.thread.join().map_err(|_| panic_error())?
    }
}
impl Conversation {
    fn poll(&mut self, buf: Buffer) -> Result<Reply> {
        let Some(active) = self.active.as_mut() else {
            return Ok(status(IDLE));
        };
        let mut state = active.events.state.lock().map_err(|_| panic_error())?;
        let Some((code, event)) = state.events.front() else {
            if !state.finished || !active.thread.is_finished() {
                return Ok(status(PENDING));
            }
            drop(state);
            self.active.take().unwrap().join()?;
            return Err(Failure::new(
                ERROR,
                FailureKind::GenerationFailed,
                "worker exited without terminal event",
            ));
        };
        if *code == DONE && !active.thread.is_finished() {
            return Ok(status(PENDING));
        }
        let reply = buf.write(*code, event);
        if reply.code == EVENT {
            state.events.pop_front();
            active.events.writable.notify_one();
        }
        drop(state);
        if reply.code == DONE {
            self.active.take().unwrap().join()?;
        }
        Ok(reply)
    }
}

type Slot = Arc<Mutex<Option<Conversation>>>;
static HANDLES: LazyLock<Mutex<HashMap<u64, Slot>>> = LazyLock::new(Default::default);
fn next_id(counter: &AtomicU64) -> Result<u64> {
    counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .map_err(|_| resource("identifiers exhausted"))
}
fn stale() -> Failure {
    Failure::new(STALE, FailureKind::InvalidRequest, "unknown handle")
}
fn access<T>(id: u64, f: impl FnOnce(&mut Conversation) -> Result<T>) -> Result<T> {
    let slot = HANDLES
        .lock()
        .unwrap()
        .get(&id)
        .cloned()
        .ok_or_else(stale)?;
    let mut guard = slot.lock().map_err(|_| panic_error())?;
    f(guard.as_mut().ok_or_else(stale)?)
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_abi_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_features() -> u64 {
    let mut flags = WAIT | NEW_SESSION | GREEDY | INVOCATION | ERROR_DETAILS;
    if cfg!(feature = "external-api") {
        flags |= 1 << 9;
    }
    if cfg!(feature = "llama") {
        flags |= PREPARE_MESSAGE | PREPARE_OPENING | MEDIA;
    }
    if cfg!(feature = "llama-prompt-lookup") {
        flags |= PROMPT_LOOKUP;
    }
    flags
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_schema_version() -> u32 {
    SCHEMA_VERSION
}

/// # Safety
/// path must be null or a readable NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_open(path: *const c_char, budget_mb: u64, context: u32) -> Reply {
    boundary(|| open(Catalog::single(unsafe { text(path) }?), budget_mb, context))
}

/// # Safety
/// json must be null or a readable NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_open_catalog(
    json: *const c_char,
    budget_mb: u64,
    context: u32,
) -> Reply {
    boundary(|| open(Catalog::parse(&unsafe { text(json) }?)?, budget_mb, context))
}

/// # Safety
/// Both paths must be readable NUL-terminated local file names.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_open_projector(
    model: *const c_char,
    projector: *const c_char,
    budget_mb: u64,
    context: u32,
) -> Reply {
    boundary(|| {
        if !cfg!(feature = "llama") || budget_mb == 0 || context == 0 {
            return Err(invalid(
                "expected llama backend, positive budget and context",
            ));
        }
        let runtime = Runtime::builder()
            .execution_history(1)
            .include_meta(false)
            .resident_memory_budget_mb(budget_mb)
            .build()?;
        let request = runtime
            .plan_with_projector(unsafe { text(model) }?, unsafe { text(projector) }?)?
            .context(context);
        register(
            Some(Arc::new(Plan {
                runtime,
                request,
                policy: DegradationPolicy::new([]),
                output_limit: None,
            })),
            None,
            None,
        )
    })
}

fn open(catalog: Catalog, budget_mb: u64, context: u32) -> Result<Reply> {
    register(
        Some(Arc::new(catalog.plan(budget_mb, context)?)),
        None,
        None,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_new_session(id: u64) -> Reply {
    boundary(|| {
        access(id, |c| {
            let Some(model) = &c.model else {
                return Ok(status(IDLE));
            };
            register(c.plan.clone(), Some(model.clone()), c.load_report.clone())
        })
    })
}

fn register(
    plan: Option<Arc<Plan>>,
    model: Option<Model>,
    load_report: Option<Arc<str>>,
) -> Result<Reply> {
    let slot = Arc::new(Mutex::new(Some(Conversation {
        plan,
        latest: None,
        pending_analysis: None,
        load_report,
        model,
        session: Arc::new(Mutex::new(Session::new())),
        #[cfg(feature = "llama")]
        preparation: None,
        active: None,
    })));
    static NEXT_HANDLE: AtomicU64 = AtomicU64::new(1);
    let id = next_id(&NEXT_HANDLE)?;
    let mut handles = HANDLES.lock().unwrap();
    handles.try_reserve(1).map_err(resource)?;
    handles.insert(id, slot);
    Ok(Reply {
        code: OK,
        value: id,
    })
}

/// # Safety
/// out must be writable for cap bytes or null for a size query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_explain(id: u64, out: *mut c_char, cap: usize) -> Reply {
    boundary(|| {
        access(id, |c| {
            let buf = unsafe { Buffer::new(out, cap) }?;
            let Some(plan) = &c.plan else {
                return Ok(buf.write(OK, r#"{"version":1,"remote":true}"#));
            };
            let plan = plan.request.explain_detailed()?;
            Ok(buf.write(OK, &serde_json::to_string(&plan)?))
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_load(id: u64) -> Reply {
    boundary(|| {
        access(id, |c| {
            if c.model.is_none() {
                let plan = c.plan.as_ref().ok_or_else(|| invalid("missing plan"))?;
                let report = plan.request.load_with_policy(&plan.policy);
                c.load_report = Some(serde_json::to_string(&report)?.into());
                c.model = Some(report.result?);
            }
            Ok(status(OK))
        })
    })
}

/// # Safety
/// out must be writable for cap bytes or null for a size query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_load_report(id: u64, out: *mut c_char, cap: usize) -> Reply {
    boundary(|| {
        access(id, |c| {
            let buf = unsafe { Buffer::new(out, cap) }?;
            Ok(match &c.load_report {
                Some(json) => buf.write(OK, json),
                None => status(IDLE),
            })
        })
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HostSample {
    memory: u32,
    thermal: u32,
    power_saving: u32,
    foreground: u32,
    paused: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_signals(id: u64, sample: HostSample) -> Reply {
    boundary(|| {
        access(id, |c| {
            let invalid = || invalid("invalid host signal");
            if sample.power_saving > 1 || sample.foreground > 1 || sample.paused > 1 {
                return Err(invalid());
            }
            let mut signals = HostSignals::at(std::time::Instant::now());
            signals.pressure = match sample.memory {
                0 => None,
                1 => Some(Pressure::Normal),
                2 => Some(Pressure::Constrained),
                3 => Some(Pressure::Severe),
                4 => Some(Pressure::Emergency),
                _ => return Err(invalid()),
            };
            signals.thermal = match sample.thermal {
                0 => None,
                1 => Some(Thermal::Nominal),
                2 => Some(Thermal::Fair),
                3 => Some(Thermal::Serious),
                4 => Some(Thermal::Critical),
                _ => return Err(invalid()),
            };
            signals.power_saving = Some(sample.power_saving != 0);
            signals.foreground = Some(sample.foreground != 0);
            signals.paused = sample.paused != 0;
            Ok(status(
                if c.plan
                    .as_ref()
                    .ok_or_else(|| crate::invalid("local signals require a local model"))?
                    .runtime
                    .update_host_signals(signals)
                {
                    OK
                } else {
                    BUSY
                },
            ))
        })
    })
}

/// # Safety
/// out must be writable for cap bytes or null for a size query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_report(id: u64, out: *mut c_char, cap: usize) -> Reply {
    boundary(|| {
        access(id, |c| {
            let buf = unsafe { Buffer::new(out, cap) }?;
            if c.active.is_some() {
                return Ok(status(PENDING));
            }
            let Some(report) = c.latest.as_ref().and_then(ExecutionReceipt::report) else {
                return Ok(status(IDLE));
            };
            Ok(buf.write(OK, &serde_json::to_string(report)?))
        })
    })
}

/// # Safety
/// out must be writable for cap bytes or null for a size query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_explain_analyze(id: u64, out: *mut c_char, cap: usize) -> Reply {
    boundary(|| {
        access(id, |c| {
            let buf = unsafe { Buffer::new(out, cap) }?;
            if c.active.is_some() {
                return Ok(status(PENDING));
            }
            let json = match c.pending_analysis.take() {
                Some(json) => json,
                None => {
                    let Some(analysis) = c
                        .latest
                        .as_ref()
                        .and_then(ExecutionReceipt::explain_analyze)
                    else {
                        return Ok(status(IDLE));
                    };
                    serde_json::to_string(&analysis)?
                }
            };
            let reply = buf.write(OK, &json);
            if reply.code == SHORT {
                c.pending_analysis = Some(json);
            }
            Ok(reply)
        })
    })
}

/// # Safety
/// prompt must be null or a readable NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_prepare_message(id: u64, prompt: *const c_char) -> Reply {
    boundary(|| prepare(id, || unsafe { text(prompt) }.map(Some)))
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_prepare_opening(id: u64) -> Reply {
    boundary(|| prepare(id, || Ok(None)))
}

fn prepare(id: u64, input: impl FnOnce() -> Result<Option<String>>) -> Result<Reply> {
    access(id, |c| {
        if c.active.is_some() {
            return Ok(status(BUSY));
        }
        #[cfg(feature = "llama")]
        {
            let Some(model) = &c.model else {
                return Ok(status(IDLE));
            };
            if c.preparation.is_some() {
                return Ok(status(BUSY));
            }
            let prompt = input()?;
            let session = c.session.lock().map_err(|_| panic_error())?;
            let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
            c.preparation = Some(Box::new(match prompt {
                Some(text) => hint.queue_user_message(&session, &text),
                None => hint.queue_user_opening(&session),
            }));
            Ok(status(OK))
        }
        #[cfg(not(feature = "llama"))]
        {
            let _ = input;
            Ok(status(IDLE))
        }
    })
}

/// # Safety
/// out must be writable for cap bytes or null for a size query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_preparation(id: u64, out: *mut c_char, cap: usize) -> Reply {
    boundary(|| {
        access(id, |c| {
            let buf = unsafe { Buffer::new(out, cap) }?;
            #[cfg(feature = "llama")]
            if let Some(work) = &mut c.preparation {
                return Ok(match work.try_finish() {
                    None => status(PENDING),
                    Some(report) => buf.write(OK, &serde_json::to_string(&report)?),
                });
            }
            #[cfg(not(feature = "llama"))]
            let _ = (c, buf);
            Ok(status(IDLE))
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_withdraw(id: u64) -> Reply {
    boundary(|| {
        access(id, |c| {
            #[cfg(feature = "llama")]
            if c.preparation.take().is_some() {
                return Ok(status(OK));
            }
            #[cfg(not(feature = "llama"))]
            let _ = c;
            Ok(status(IDLE))
        })
    })
}

/// # Safety
/// prompt must be null or a readable NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_start(id: u64, prompt: *const c_char, tokens: u32) -> Reply {
    start(id, tokens, Decoding::Sample, || {
        Ok(unsafe { text(prompt) }?.into())
    })
}

/// # Safety
/// prompt must be null or a readable NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_start_greedy(
    id: u64,
    prompt: *const c_char,
    tokens: u32,
    lookup_block_us: u32,
) -> Reply {
    let decoding = match lookup_block_us {
        0 => Decoding::Greedy,
        #[cfg(feature = "llama-prompt-lookup")]
        us => Decoding::Lookup(std::time::Duration::from_micros(us.into())),
        #[cfg(not(feature = "llama-prompt-lookup"))]
        _ => return boundary(|| Err(invalid("prompt lookup unavailable in this build"))),
    };
    start(id, tokens, decoding, || Ok(unsafe { text(prompt) }?.into()))
}

/// # Safety
/// Non-null strings must be NUL terminated. A non-null pcm must point to
/// samples readable, aligned f32 values. Data is copied before returning.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_start_media(
    id: u64,
    prompt: *const c_char,
    image: *const c_char,
    pcm: *const f32,
    samples: usize,
    mode: u32,
    tokens: u32,
) -> Reply {
    let decoding = match mode {
        0 => Decoding::Greedy,
        1 => Decoding::Transcribe,
        2 => Decoding::Speech,
        _ => return boundary(|| Err(invalid("unknown media mode"))),
    };
    start(id, tokens, decoding, || {
        if !cfg!(feature = "llama")
            || pcm.is_null() != (samples == 0)
            || (mode == 1 && (!prompt.is_null() || !image.is_null() || samples == 0))
            || (mode == 2 && (!image.is_null() || samples != 0))
            || (mode != 1 && prompt.is_null())
        {
            return Err(invalid("media fields do not match requested mode"));
        }
        let mut input = gen2::Input::new();
        if !image.is_null() {
            let path = std::path::PathBuf::from(unsafe { text(image) }?);
            if !path.is_absolute() || !path.is_file() {
                return Err(invalid("expected absolute path to a local image"));
            }
            input = input.image(path);
        }
        if samples != 0 {
            if !(320..=192 * 16000).contains(&samples) || !pcm.is_aligned() {
                return Err(invalid("expected 20 ms to 192 s of aligned 16 kHz audio"));
            }
            let audio = unsafe { std::slice::from_raw_parts(pcm, samples) };
            if audio.iter().any(|x| !(-1.0..=1.0).contains(x)) {
                return Err(invalid("invalid PCM sample"));
            }
            input = input.audio_pcm(audio.to_vec());
        }
        if !prompt.is_null() {
            input = input.text(unsafe { text(prompt) }?);
        }
        Ok(input)
    })
}

fn start(
    id: u64,
    tokens: u32,
    decoding: Decoding,
    input: impl FnOnce() -> Result<gen2::Input> + std::panic::UnwindSafe,
) -> Reply {
    boundary(|| start_inner(id, tokens, decoding, input))
}

fn start_inner(
    id: u64,
    tokens: u32,
    decoding: Decoding,
    input: impl FnOnce() -> Result<gen2::Input>,
) -> Result<Reply> {
    access(id, |c| {
        if matches!(
            (&decoding, c.plan.is_some()),
            (Decoding::Cloud(_), true) | (Decoding::Fallback { .. }, false)
        ) {
            return Err(invalid(
                "expected a local handle for fallback or a remote handle for cloud requests",
            ));
        }
        if c.active.is_some() {
            return Ok(status(BUSY));
        }
        let Some(model) = &c.model else {
            return Ok(status(IDLE));
        };
        if tokens == 0
            || c.plan
                .as_ref()
                .and_then(|p| p.output_limit)
                .is_some_and(|limit| tokens > limit)
        {
            return Err(invalid("token limit outside the declared output range"));
        }
        let (worker, receipt) = Worker::start(model.clone(), c, input()?, tokens, decoding)?;
        #[cfg(feature = "llama")]
        let value = u64::from(worker.preparation.is_some());
        #[cfg(not(feature = "llama"))]
        let value = 0;
        c.latest = receipt;
        c.pending_analysis = None;
        c.active = Some(worker);
        Ok(Reply { code: OK, value })
    })
}

/// # Safety
/// out must be writable for cap bytes or null for a size query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_poll(id: u64, out: *mut c_char, cap: usize) -> Reply {
    boundary(|| access(id, |c| c.poll(unsafe { Buffer::new(out, cap) }?)))
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_wait(id: u64, timeout_ms: u32) -> Reply {
    boundary(|| {
        let events = access(id, |c| Ok(c.active.as_ref().map(|w| w.events.clone())))?;
        match events {
            Some(events) => events.wait(Duration::from_millis(timeout_ms.into())),
            None => Ok(status(IDLE)),
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_invocation(id: u64) -> Reply {
    boundary(|| {
        access(id, |c| {
            Ok(match &c.active {
                Some(worker) => Reply {
                    code: OK,
                    value: worker.invocation,
                },
                None => status(IDLE),
            })
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_cancel_invocation(id: u64, invocation: u64) -> Reply {
    cancel(id, Some(invocation))
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_cancel(id: u64) -> Reply {
    cancel(id, None)
}

fn cancel(id: u64, invocation: Option<u64>) -> Reply {
    boundary(|| {
        access(id, |c| {
            let Some(worker) = &c.active else {
                return Ok(status(IDLE));
            };
            if invocation.is_some_and(|i| i != worker.invocation) {
                return Ok(status(IDLE));
            }
            worker.cancel.cancel();
            Ok(status(OK))
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_close(id: u64) -> Reply {
    boundary(|| {
        let slot = HANDLES.lock().unwrap().remove(&id).ok_or_else(stale)?;
        let mut c = slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or_else(stale)?;
        if let Some(worker) = c.active.take() {
            worker.cancel.cancel();
            worker.events.close();
            worker.join()?;
        }
        Ok(status(OK))
    })
}

/// # Safety
/// out must be writable for cap bytes or null for a size query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_error(out: *mut c_char, cap: usize) -> Reply {
    boundary(|| {
        let buf = unsafe { Buffer::new(out, cap) }?;
        Ok(LAST.with(|s| buf.write(OK, s.borrow().as_ref().map_or("", |e| &e.message))))
    })
}

/// # Safety
/// out must be writable for cap bytes or null for a size query.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_error_details(out: *mut c_char, cap: usize) -> Reply {
    boundary(|| {
        let buf = unsafe { Buffer::new(out, cap) }?;
        LAST.with(|s| match s.borrow().as_ref() {
            None => Ok(status(IDLE)),
            Some(error) => Ok(buf.write(OK, &serde_json::to_string(error)?)),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observe(events: &Arc<EventQueue>) -> mpsc::Receiver<i32> {
        let (ready, parked) = mpsc::channel();
        let (sent, result) = mpsc::channel();
        let events = events.clone();
        thread::spawn(move || {
            let state = events.state.lock().unwrap();
            ready.send(()).unwrap();
            let reply = events.wait_locked(state, Duration::from_secs(30));
            let _ = sent.send(match reply {
                Ok(reply) => reply.code,
                Err(error) => error.status,
            });
        });
        parked.recv().unwrap();
        result
    }

    #[test]
    #[ignore = "timing probe for first speech event"]
    fn compare_first_audio_encoding() {
        use std::time::Instant;
        let samples: Vec<f32> = (0..4096).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut times = [vec![], vec![]];
        for round in 0..1010 {
            for index in [round % 2, 1 - round % 2] {
                let size = [4096, FIRST_AUDIO_SAMPLES][index];
                let start = Instant::now();
                let event = serde_json::to_string(&AudioEvent {
                    speech: &samples[..size],
                    sample_rate: 24000,
                })
                .unwrap();
                let elapsed = start.elapsed();
                std::hint::black_box(event);
                if round >= 10 {
                    times[index].push(elapsed);
                }
            }
        }
        for (size, mut sample) in [4096, FIRST_AUDIO_SAMPLES].into_iter().zip(times) {
            sample.sort();
            eprintln!(
                "{size} samples median {:?}, p95 {:?}",
                sample[499], sample[949]
            );
        }
    }

    #[test]
    fn empty_wait_expires_and_worker_exit_wakes_observers() {
        let events = Arc::new(EventQueue::default());
        let tx = Producer(events.clone());
        assert_eq!(events.wait(Duration::ZERO).unwrap().code, PENDING);
        assert_eq!(events.wait(Duration::from_millis(1)).unwrap().code, PENDING);
        let waits = [observe(&events), observe(&events)];
        drop(tx);
        for wait in waits {
            assert_eq!(wait.recv_timeout(Duration::from_secs(2)).unwrap(), OK);
        }
    }

    #[test]
    fn waits_preserve_the_event_and_close_releases_a_full_producer() {
        let events = Arc::new(EventQueue::default());
        let tx = Producer(events.clone());
        let waits = [observe(&events), observe(&events)];
        assert!(tx.send((EVENT, "first".into())));
        for wait in waits {
            assert_eq!(wait.recv_timeout(Duration::from_secs(2)).unwrap(), OK);
        }
        assert_eq!(events.wait(Duration::ZERO).unwrap().code, OK);
        for i in 1..16 {
            assert!(tx.send((EVENT, i.to_string())));
        }
        let (sent, receiver) = mpsc::channel();
        let producer = thread::spawn(move || {
            let _ = sent.send(tx.send((DONE, String::new())));
        });
        assert!(matches!(
            receiver.recv_timeout(Duration::from_millis(10)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        events.close();
        assert!(!receiver.recv_timeout(Duration::from_secs(2)).unwrap());
        producer.join().unwrap();
    }

    #[test]
    fn close_wakes_a_parked_observer() {
        let events = Arc::new(EventQueue::default());
        let wait = observe(&events);
        events.close();
        assert_eq!(wait.recv_timeout(Duration::from_secs(2)).unwrap(), STALE);
    }
}
