//! See include/gen2.h for the ABI and host lifetime contract.
mod catalog;
use catalog::{Catalog, Plan};
use gen2::{
    Event, Model, Runtime, Session,
    event::Canceller,
    model::ThinkingMode,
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

type Failure = (i32, String);
type Result<T> = std::result::Result<T, Failure>;
fn failure(e: impl ToString) -> Failure {
    (ERROR, e.to_string())
}
fn panic_error() -> Failure {
    (PANIC, "worker panicked; close the handle".into())
}
fn status(code: i32) -> Reply {
    Reply { code, value: 0 }
}

thread_local! { static LAST: RefCell<String> = const { RefCell::new(String::new()) }; }
fn boundary(f: impl FnOnce() -> Result<Reply> + std::panic::UnwindSafe) -> Reply {
    catch_unwind(|| match f() {
        Ok(reply) => reply,
        Err((code, message)) => {
            LAST.replace(message.replace('\0', "\\0"));
            status(code)
        }
    })
    .unwrap_or_else(|_| {
        LAST.try_with(|s| s.replace("native boundary panicked".into()))
            .ok();
        status(PANIC)
    })
}

unsafe fn text(p: *const c_char) -> Result<String> {
    if p.is_null() {
        return Err((INVALID, "null string".into()));
    }
    // SAFETY: The host guarantees a readable terminated string for the call.
    let input = unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| (INVALID, "invalid UTF-8".into()))?;
    if input.is_empty() {
        return Err((INVALID, "empty string".into()));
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
            return Err((INVALID, "null output".into()));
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
    plan: Arc<Plan>,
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
        prompt: String,
        tokens: u32,
        decoding: Decoding,
    ) -> Result<(Self, Option<ExecutionReceipt>)> {
        let session = conversation.session.clone();
        let (ready, setup) = mpsc::channel();
        let events = Arc::new(EventQueue::default());
        let tx = Producer(events.clone());
        let thread = thread::Builder::new()
            .spawn(move || {
                let mut session = session.lock().map_err(|_| panic_error())?;
                let turn = model
                    .turn(&mut session)
                    .user(prompt)
                    .reasoning(ThinkingMode::Off)
                    .max_tokens(tokens as usize);
                let mut turn = match decoding {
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
                let mut stream = turn.stream().map_err(failure)?;
                for e in stream.by_ref() {
                    if let Event::TextDelta(text) = e.map_err(failure)?
                        && !tx.send((EVENT, serde_json::json!({"text":text}).to_string()))
                    {
                        return Ok(());
                    }
                }
                let response = stream.finish().map_err(failure)?;
                let done = serde_json::json!({"finish":response.finish_reason().to_string()});
                tx.send((DONE, done.to_string()));
                Ok(())
            })
            .map_err(|e| (RESOURCE, e.to_string()))?;
        let Ok((cancel, receipt)) = setup.recv() else {
            let _ = thread.join();
            return Err(panic_error());
        };
        Ok((
            Self {
                #[cfg(feature = "llama")]
                preparation: conversation.preparation.take(),
                cancel,
                events,
                thread,
            },
            receipt,
        ))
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
            return Err(failure("worker exited without terminal event"));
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
static NEXT: AtomicU64 = AtomicU64::new(1);
fn stale() -> Failure {
    (STALE, "unknown handle".into())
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

fn open(catalog: Catalog, budget_mb: u64, context: u32) -> Result<Reply> {
    register(Arc::new(catalog.plan(budget_mb, context)?), None, None)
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

fn register(plan: Arc<Plan>, model: Option<Model>, load_report: Option<Arc<str>>) -> Result<Reply> {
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
    let id = NEXT
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .map_err(|_| (RESOURCE, "handles exhausted".into()))?;
    let mut handles = HANDLES.lock().unwrap();
    handles
        .try_reserve(1)
        .map_err(|e| (RESOURCE, e.to_string()))?;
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
            let plan = c.plan.request.explain_detailed().map_err(failure)?;
            Ok(buf.write(OK, &serde_json::to_string(&plan).map_err(failure)?))
        })
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn gen2_v1_load(id: u64) -> Reply {
    boundary(|| {
        access(id, |c| {
            if c.model.is_none() {
                let report = c.plan.request.load_with_policy(&c.plan.policy);
                c.load_report = Some(serde_json::to_string(&report).map_err(failure)?.into());
                c.model = Some(report.result.map_err(failure)?);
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
            let invalid = || (INVALID, "invalid host signal".to_owned());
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
            Ok(status(if c.plan.runtime.update_host_signals(signals) {
                OK
            } else {
                BUSY
            }))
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
            Ok(buf.write(OK, &serde_json::to_string(report).map_err(failure)?))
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
                    serde_json::to_string(&analysis).map_err(failure)?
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
                    Some(report) => {
                        buf.write(OK, &serde_json::to_string(&report).map_err(failure)?)
                    }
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
    unsafe { start(id, prompt, tokens, Decoding::Sample) }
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
        _ => return boundary(|| Err((INVALID, "prompt lookup unavailable in this build".into()))),
    };
    unsafe { start(id, prompt, tokens, decoding) }
}

unsafe fn start(id: u64, prompt: *const c_char, tokens: u32, decoding: Decoding) -> Reply {
    boundary(|| {
        access(id, |c| {
            if c.active.is_some() {
                return Ok(status(BUSY));
            }
            let Some(model) = &c.model else {
                return Ok(status(IDLE));
            };
            if tokens == 0 || c.plan.output_limit.is_some_and(|limit| tokens > limit) {
                return Err((
                    INVALID,
                    "token limit outside the declared output range".into(),
                ));
            }
            let (worker, receipt) =
                Worker::start(model.clone(), c, unsafe { text(prompt) }?, tokens, decoding)?;
            #[cfg(feature = "llama")]
            let value = u64::from(worker.preparation.is_some());
            #[cfg(not(feature = "llama"))]
            let value = 0;
            c.latest = receipt;
            c.pending_analysis = None;
            c.active = Some(worker);
            Ok(Reply { code: OK, value })
        })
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
pub extern "C" fn gen2_v1_cancel(id: u64) -> Reply {
    boundary(|| {
        access(id, |c| {
            let Some(worker) = &c.active else {
                return Ok(status(IDLE));
            };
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
        Ok(LAST.with(|s| buf.write(OK, &s.borrow())))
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
                Err((code, _)) => code,
            });
        });
        parked.recv().unwrap();
        result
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
