use gen2::{
    Model, Priority, Runtime, Session,
    model::ThinkingMode,
    planning::{Candidate, PrefillPolicy},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::File,
    io::Write,
    thread,
    time::{Duration, Instant},
};

const PERIOD: Duration = Duration::from_nanos(16_666_667);
const HOLD: Duration = Duration::from_millis(8);

fn wait_until(at: Instant) {
    while let Some(remaining) = at.checked_duration_since(Instant::now()) {
        thread::sleep(remaining.min(Duration::from_micros(400)));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Control,
    Immediate,
    Reactive,
    Advance,
}

fn offset_us(at: Instant, tick: Instant) -> i64 {
    at.duration_since(tick).as_micros() as i64 - tick.duration_since(at).as_micros() as i64
}

fn run(model: &Model, arm: Arm) -> gen2::Result<(String, Value)> {
    let rt = model.runtime();
    let mut chat = Session::new();
    let request = model
        .turn(&mut chat)
        .user(format!(
            "{}\nWhat is the code word? One word only.",
            "The code word is river. ".repeat(160)
        ))
        .priority(Priority::Background)
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(8);
    let id = request.request_id().unwrap();
    let watch = request.canceller();
    let started = Instant::now();
    let stream = request.stream()?;
    let timing = || watch.controller_timing().unwrap();
    while timing().cooperative_steps == 0 {
        assert!(started.elapsed() < Duration::from_secs(10));
        thread::sleep(Duration::from_micros(200));
    }
    let comparison = matches!(arm, Arm::Reactive | Arm::Advance);
    let defer = arm != Arm::Control;
    let mut tick = Instant::now();
    let mut windows = Vec::new();
    let publish = |tick: Instant| {
        let begin = Instant::now();
        let end = tick + HOLD;
        let accepted = begin < end
            && match arm {
                Arm::Control => false,
                Arm::Immediate | Arm::Reactive => rt.defer_background_until(end),
                Arm::Advance => rt.defer_background_between(tick, end),
            };
        (
            offset_us(begin, tick),
            offset_us(Instant::now(), tick),
            accepted,
        )
    };
    let mut pending = None;
    if comparison {
        tick += PERIOD;
        if arm == Arm::Advance {
            pending = Some(publish(tick));
        }
        wait_until(tick);
    }
    while timing().slot_released_us.is_none() {
        assert!(started.elapsed() < Duration::from_secs(30));
        let (begin, published, accepted) = pending.take().unwrap_or_else(|| publish(tick));
        let before = timing().cooperative_steps;
        let observed = tick.elapsed().as_micros();
        if arm == Arm::Advance {
            pending = Some(publish(tick + PERIOD));
        }
        wait_until(tick + HOLD - Duration::from_micros(500));
        let after = timing().cooperative_steps;
        let sampled = tick.elapsed().as_micros();
        let mut window = vec![
            json!(begin),
            json!(published),
            json!(sampled),
            json!(accepted),
            json!(before),
            json!(after),
        ];
        if comparison {
            window.push(json!(observed));
        }
        windows.push(window);
        tick += PERIOD;
        wait_until(tick);
    }
    let reply = stream.finish()?;
    if pending.is_some() {
        wait_until(tick + HOLD);
    }
    assert!(!reply.text().trim().is_empty());
    let report = reply.execution_report().unwrap();
    let stats = rt.prefill_stats(id).unwrap();
    let waits = rt.yield_stats(id).unwrap();
    let decode = rt.explain_analyze(id).unwrap().decode.unwrap();
    assert!(stats.adaptive_steps > 0);
    if defer {
        assert!(waits.host_us + stats.deferral_overlap_us + decode.deferral_overlap_us > 0);
    } else {
        assert_eq!(
            waits.host_us + stats.deferral_overlap_us + decode.deferral_overlap_us,
            0
        );
    }
    let mut run = json!({
        "reply_sha256":hex::encode(Sha256::digest(reply.text().as_bytes())),
        "defer":defer, "outcome":report.outcome,"tokens":report.completion_tokens,
        "prompt":report.prompt_tokens, "release_us":timing().slot_released_us,
        "prefill":stats, "decode":decode, "waits":waits, "windows":windows
    });
    if comparison {
        run["advance"] = json!(arm == Arm::Advance);
        if let Some(last) = pending {
            run["terminal_reservation"] = json!(last);
        }
    }
    Ok((reply.text(), run))
}

#[test]
#[ignore = "requires a pinned GGUF and a fresh GEN2_PERIODIC_OUTPUT path"]
fn periodic_host_deferrals() -> gen2::Result<()> {
    let pins: Value =
        serde_json::from_str(include_str!("../../benches/fixtures/embedded/models.json")).unwrap();
    let name = env::var("GEN2_PERIODIC_MODEL").unwrap();
    let digest = hex::decode(pins[&name]["sha256"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let policy = match env::var("GEN2_PERIODIC_PREFILL").as_deref() {
        Err(env::VarError::NotPresent) | Ok("responsive") => PrefillPolicy::Responsive,
        Ok("interruptible") => PrefillPolicy::Interruptible,
        _ => panic!("expected responsive or interruptible"),
    };
    let model = Runtime::builder()
        .prefill_policy(policy)
        .execution_history(8)
        .catalog([Candidate::verified_local(&name, path, digest)?])
        .build()?
        .auto()
        .context(2048)
        .load()?;
    let mut file = File::create_new(env::var_os("GEN2_PERIODIC_OUTPUT").unwrap()).unwrap();
    let placement = model.info().offload;
    let arms = match env::var("GEN2_PERIODIC_ADVANCE").as_deref() {
        Err(env::VarError::NotPresent) | Ok("0") => [Arm::Control, Arm::Immediate],
        Ok("1") => [Arm::Reactive, Arm::Advance],
        _ => panic!("expected 0 or 1"),
    };
    for pair in 0..4 {
        let (a, left) = run(&model, arms[pair % 2])?;
        let (b, right) = run(&model, arms[1 - pair % 2])?;
        for run in [&left, &right] {
            let prefill = &run["prefill"];
            if policy == PrefillPolicy::Interruptible {
                assert_eq!(prefill["limited_steps"], prefill["adaptive_steps"]);
                assert!(prefill["max_limited_tokens"].as_u64().unwrap() <= 4);
            } else if run["advance"] == true {
                assert!(prefill["limited_steps"].as_u64().unwrap() > 0);
            } else {
                assert_eq!(prefill["limited_steps"], 0);
            }
        }
        let matched =
            a == b && left["outcome"] == right["outcome"] && left["tokens"] == right["tokens"];
        let row = json!({
            "pair":pair, "model":name, "offload":placement, "matched":matched,
            "period_ns":PERIOD.as_nanos(), "hold_us":HOLD.as_micros(), "runs":[left,right]
        });
        writeln!(file, "{row}").unwrap();
        assert!(matched, "response changed in pair {pair}");
    }
    Ok(())
}

#[test]
#[ignore = "requires a local GGUF whose one-token step exceeds 3 ms"]
fn spaced_background_prefill_honors_cancellation_and_priority() -> gen2::Result<()> {
    use gen2::planning::Outcome;
    let period = Duration::from_millis(20);
    let gap = Duration::from_millis(3);
    for promote in [false, true] {
        let rt = Runtime::builder()
            .execution_history(4)
            .prefill_policy(PrefillPolicy::Interruptible)
            .build()?;
        let model = rt
            .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
            .context(2048)
            .load()?;
        let mut peer = Session::new();
        let job = model
            .turn(&mut peer)
            .user(" apple".repeat(1024))
            .priority(Priority::Background)
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(8);
        let id = job.request_id().unwrap();
        let priority = job.priority_handle();
        let stop = job.canceller();
        let stream = job.stream()?;
        let timing = || stop.controller_timing().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while timing().cooperative_steps == 0 {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_micros(200));
        }
        let mut tick = Instant::now() + period;
        for _ in 0..20 {
            assert!(rt.defer_background_between(tick, tick + period - gap));
            wait_until(tick);
            tick += period;
        }
        let until = Instant::now() + Duration::from_secs(2);
        assert!(rt.defer_background_until(until));
        model.info();
        let held = timing().cooperative_steps;
        if promote {
            priority.set(Priority::Foreground);
            while timing().cooperative_steps < held + 2 {
                assert!(Instant::now() < until);
                thread::sleep(Duration::from_micros(200));
            }
        }
        stop.cancel();
        let reply = stream.finish()?;
        assert_eq!(
            reply.execution_report().unwrap().outcome,
            Outcome::Cancelled
        );
        while timing().slot_released_us.is_none() {
            assert!(Instant::now() < until);
            thread::yield_now();
        }
        assert!(rt.host_state().paused);
        if !promote {
            assert_eq!(timing().cooperative_steps, held);
        }
        let stats = rt.prefill_stats(id).unwrap();
        assert!(stats.spaced_steps > 0 && stats.spaced_steps <= stats.limited_steps);
        assert_eq!(stats.limited_steps, stats.adaptive_steps);
        assert!(stats.max_limited_tokens <= 4);
        assert!(
            rt.explain_analyze(id)
                .unwrap()
                .to_string()
                .contains("spaced after one-token overruns")
        );
        eprintln!(
            "{}",
            json!({"promoted":promote,"held":held,"stats":stats,"timing":timing()})
        );
    }
    Ok(())
}
