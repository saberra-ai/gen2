use anyhow::{Context, Result, ensure};
use gen2::{
    Event, EventStream, Message, Model, Runtime, Session, ToolChoice, ToolDefinition,
    advanced::generation::Settings,
    model::ThinkingMode,
    planning::{LoadSnapshot, RequestId, TurnPlan},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{env, fs, io::Write, time::Instant};

#[derive(Deserialize)]
struct Workload {
    system: String,
    chat: String,
    tool: Value,
    rounds: usize,
    max_tokens: usize,
    foreground: String,
    deadline_us: u64,
    peer: String,
    peer_repeat: usize,
}

fn micros(start: Instant) -> u64 {
    start.elapsed().as_micros() as u64
}

struct Attempt<'a> {
    case: &'static str,
    id: RequestId,
    plan: TurnPlan,
    start: Instant,
    stream: Option<EventStream<'a>>,
    cancel: Option<u64>,
}

impl Attempt<'_> {
    fn cancel(&mut self) {
        if let Some(stream) = &self.stream {
            let handle = stream.canceller();
            self.cancel = Some(micros(self.start));
            handle.cancel();
        }
    }
}

#[cfg(unix)]
fn launch_to_main_us() -> Option<u64> {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: now points to a writable timespec.
    if unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) } != 0 {
        return None;
    }
    let launch = env::var("GEN2_LAUNCH_US").ok()?.parse().ok()?;
    (now.tv_sec as u64 * 1_000_000 + now.tv_nsec as u64 / 1000).checked_sub(launch)
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn peak_rss_bytes() -> Option<u64> {
    let mut usage = std::mem::MaybeUninit::uninit();
    // SAFETY: getrusage initializes the struct on success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let units = if cfg!(target_os = "macos") { 1 } else { 1024 };
    Some(unsafe { usage.assume_init() }.ru_maxrss as u64 * units)
}

struct Pilot {
    epoch: Instant,
    model: Model,
    fixture: Workload,
    output: std::sync::Mutex<fs::File>,
}

impl Pilot {
    fn submit<'a>(
        &'a self,
        case: &'static str,
        session: &'a mut Session,
        input: &str,
    ) -> Attempt<'a> {
        let limit = match case {
            "first" | "restored" | "decode_cancel" => 128,
            _ => self.fixture.max_tokens,
        };
        let mut turn = self
            .model
            .turn(session)
            .user(input)
            .greedy()
            .seed(7)
            .reasoning(ThinkingMode::Off)
            .max_tokens(limit);
        if case == "refusal" {
            turn = turn.tool_choice(ToolChoice::Required);
        }
        let id = turn.request_id().expect("history enabled");
        let plan = turn.explain();
        let start = Instant::now();
        let stream = turn.stream().ok();
        Attempt {
            case,
            id,
            plan,
            start,
            stream,
            cancel: None,
        }
    }

    fn collect(
        &self,
        mut attempt: Attempt<'_>,
        pair: Option<(usize, Option<&str>)>,
    ) -> Result<String> {
        let mut visible = None;
        let mut reasoning = None;
        let mut tool = None;
        let mut gaps = Vec::new();
        let mut previous = None;
        let mut terminal = None;
        let mut finished = 0;
        let mut response = None;
        let case = attempt.case;
        if case == "peer_drop" {
            drop(attempt.stream.take());
        } else if let Some(mut stream) = attempt.stream.take() {
            let canceller = stream.canceller();
            for event in &mut stream {
                let at = micros(attempt.start);
                if let Some(last) = previous.replace(at) {
                    gaps.push(at - last);
                }
                match event {
                    Ok(Event::TextDelta(text)) if !text.is_empty() => {
                        visible.get_or_insert(at);
                        if case == "decode_cancel" && attempt.cancel.is_none() {
                            attempt.cancel = Some(micros(attempt.start));
                            canceller.cancel();
                        }
                    }
                    Ok(Event::ReasoningDelta(text)) if !text.is_empty() => {
                        reasoning.get_or_insert(at);
                    }
                    Ok(Event::ToolCallStart { .. }) => {
                        tool.get_or_insert(at);
                    }
                    Ok(Event::Finished(_)) => {
                        terminal = Some(at);
                        finished += 1;
                    }
                    Err(_) => break,
                    _ => {}
                }
            }
            response = stream.finish().ok();
        }
        let elapsed = micros(attempt.start);
        let runtime = self.model.runtime();
        let report = runtime
            .execution_report(attempt.id)
            .context("missing terminal report")?;
        ensure!(report.plan == attempt.plan, "plan drift");
        let text = response.as_ref().map(|r| r.text()).unwrap_or_default();
        let stats = response
            .as_ref()
            .filter(|r| r.stats().reported())
            .map(|r| r.stats().execution());
        let mut controller = runtime.controller_timing(attempt.id);
        if attempt.cancel.is_some() {
            let wait = std::time::Instant::now();
            while controller.is_some_and(|c| c.started_us.is_some() && c.slot_released_us.is_none())
            {
                ensure!(
                    wait.elapsed().as_secs() < 10,
                    "controller did not release cancelled work"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
                controller = runtime.controller_timing(attempt.id);
            }
        }
        let mut row = json!({
            "version": 1, "case": case, "round": pair.map(|p| p.0),
            "visible_bytes": text.len(),
            "tool_revision": pair.map(|(i,_)| u8::from(i >= self.fixture.rounds / 2)),
            "has_tool_result": pair.map(|(i,_)| i >= 4),
            "equal_text": pair.and_then(|p| p.1).map(|other| other == text),
            "dispatch_us": attempt.start.duration_since(self.epoch).as_micros(),
            "visible_us": visible, "reasoning_us": reasoning, "tool_us": tool,
            "event_gaps_us": gaps, "elapsed_us": elapsed, "finished": finished,
            "cancel_us": attempt.cancel, "terminal_us": terminal,
            "cancel_to_terminal_us": terminal.zip(attempt.cancel).map(|(end,start)| end-start),
            "deadline_miss": matches!(case, "idle" | "foreground")
                .then(|| visible.is_none_or(|v| v > self.fixture.deadline_us)),
            "report": report.as_ref(), "execution": stats, "controller": controller,
            "rss_mib": runtime.memory_snapshot().estimated_process_mb,
        });
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            row["peak_rss_bytes"] = json!(peak_rss_bytes());
        }
        writeln!(&mut *self.output.lock().unwrap(), "{row}")?;
        Ok(text)
    }

    fn run(&self, repeat: usize, reverse: bool) -> Result<()> {
        let f = &self.fixture;
        let cold = format!("{} {}", " blue".repeat(repeat), f.foreground);
        self.collect(self.submit("first", &mut Session::new(), &cold), None)?;
        self.model.runtime().evict(&self.model)?;
        self.collect(self.submit("restored", &mut Session::new(), &cold), None)?;
        self.collect(
            self.submit("refusal", &mut Session::new(), "Use a tool."),
            None,
        )?;
        let mut chat = Session::new().with_system(&f.system);
        chat.add_tool(ToolDefinition::new("lookup"));
        for i in 0..f.rounds {
            if i == 4 {
                chat.push_user("Look up the colour.");
                chat.push(Message::assistant_tool_calls(vec![serde_json::from_value(
                    f.tool.clone(),
                )?]));
                chat.push_tool_result("fixture", "blue");
            }
            if i == f.rounds / 2 {
                chat.remove_tool("lookup");
                chat.add_tool(ToolDefinition::new("search"));
            }
            let input = format!("{} {i}.", f.chat);
            let mut rebuilt = Session::from_messages(chat.messages().iter().cloned())
                .with_system(&f.system)
                .with_tools(chat.tools().clone());
            ensure!(
                chat.messages() == rebuilt.messages()
                    && chat.system() == rebuilt.system()
                    && chat.tools() == rebuilt.tools(),
                "different history before pair {i}"
            );
            let mut pair = [("retained", &mut chat), ("rebuilt", &mut rebuilt)];
            if (i % 2 == 1) ^ reverse {
                pair.reverse();
            }
            let mut reply = None;
            for (case, session) in pair {
                reply = Some(self.collect(
                    self.submit(case, session, &input),
                    Some((i, reply.as_deref())),
                )?);
            }
        }
        if !reverse {
            self.collect(
                self.submit("idle", &mut Session::new(), &f.foreground),
                None,
            )?;
        }
        let prompt = f.peer.repeat(f.peer_repeat);
        let (mut a, mut b, mut local) = (Session::new(), Session::new(), Session::new());
        let mut peer = self.submit("peer_cancel", &mut a, &prompt);
        let dropped = self.submit("peer_drop", &mut b, &prompt);
        let foreground = self.submit("foreground", &mut local, &f.foreground);
        peer.cancel();
        std::thread::scope(|scope| -> Result<()> {
            let collector = scope.spawn(|| self.collect(peer, None));
            self.collect(dropped, None)?;
            self.collect(foreground, None)?;
            collector.join().expect("peer collector")?;
            Ok(())
        })?;
        if reverse {
            self.collect(
                self.submit("idle", &mut Session::new(), &f.foreground),
                None,
            )?;
        }
        self.collect(
            self.submit(
                "decode_cancel",
                &mut Session::new(),
                "Count from one to one thousand.",
            ),
            None,
        )?;
        self.collect(
            self.submit("followup", &mut Session::new(), &f.foreground),
            None,
        )?;
        ensure!(
            self.model.runtime().execution_reports().len() == f.rounds * 2 + 9,
            "report count"
        );
        Ok(())
    }
}

fn replay(path: &str) -> Result<()> {
    let data = fs::read_to_string(path)?;
    let mut count = 0;
    for line in data.lines().skip(1) {
        let row: Value = serde_json::from_str(line)?;
        let load = &row["report"]["plan"]["load"];
        let snapshot: LoadSnapshot = serde_json::from_value(load["snapshot"].clone())?;
        ensure!(
            serde_json::to_value(snapshot.evaluate())? == load["decision"],
            "decision drift"
        );
        count += 1;
    }
    ensure!(count > 0, "empty replay");
    eprintln!("{count} admission decisions replayed");
    Ok(())
}

fn main() -> Result<()> {
    #[cfg(unix)]
    let launch = launch_to_main_us();
    let epoch = Instant::now();
    if let Ok(path) = env::var("GEN2_REPLAY") {
        return replay(&path);
    }
    let Ok(path) = env::var("GEN2_EMBEDDED_MODEL") else {
        eprintln!("Embedded live run skipped. Use benches/embedded_run.py with a pinned GGUF.");
        return Ok(());
    };
    let mut header: Value = serde_json::from_str(&env::var("GEN2_EMBEDDED_HEADER")?)?;
    let mut output = fs::File::create_new(env::var("GEN2_EMBEDDED_OUTPUT")?)?;
    let fixture: Workload = serde_json::from_str(include_str!("fixtures/embedded/workload.json"))?;
    let mut settings = Settings::default();
    settings.system.ctx_size = Some(4096);
    settings.system.batch_size = Some(512);
    settings.system.threads = Some(4);
    settings.system.threads_batch = Some(4);
    header["requested"] = json!(settings.system);
    let runtime = Runtime::builder()
        .settings(settings)
        .execution_history(128)
        .max_active_sessions(3)
        .build()?;
    let load_start = Instant::now();
    let model = runtime.load(path)?;
    header["load_us"] = json!(micros(load_start));
    #[cfg(unix)]
    {
        header["launch_to_main_us"] = json!(launch);
    }
    let info = model.info();
    header["context"] = json!(info.context_window);
    header["offload"] = json!(info.offload);
    writeln!(output, "{header}")?;
    Pilot {
        epoch,
        model,
        fixture,
        output: output.into(),
    }
    .run(
        header["repeat"].as_u64().context("repeat")? as usize,
        header["reverse"].as_bool().context("reverse")?,
    )
}
