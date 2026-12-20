use gen2::{
    Model, Priority, Runtime, Session,
    model::ThinkingMode,
    planning::{Candidate, PrefillPolicy},
};
use serde_json::{Value, json};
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

fn run(model: &Model, defer: bool) -> gen2::Result<(String, Value)> {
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
    let mut tick = Instant::now();
    let mut windows = Vec::new();
    while timing().slot_released_us.is_none() {
        assert!(started.elapsed() < Duration::from_secs(30));
        let end = tick + HOLD;
        let begin = Instant::now();
        let accepted = defer && begin < end && rt.defer_background_until(end);
        let published = Instant::now();
        let before = timing().cooperative_steps;
        wait_until(end - Duration::from_micros(500));
        let after = timing().cooperative_steps;
        let sampled = Instant::now();
        windows.push(json!([
            begin.duration_since(tick).as_micros(),
            published.duration_since(tick).as_micros(),
            sampled.duration_since(tick).as_micros(),
            accepted,
            before,
            after
        ]));
        tick += PERIOD;
        wait_until(tick);
    }
    let reply = stream.finish()?;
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
    Ok((
        reply.text(),
        json!({
            "defer":defer, "outcome":report.outcome,"tokens":report.completion_tokens,
            "prompt":report.prompt_tokens, "release_us":timing().slot_released_us,
            "prefill":stats, "decode":decode, "waits":waits, "windows":windows
        }),
    ))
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
    for pair in 0..4 {
        let (a, left) = run(&model, pair % 2 == 1)?;
        let (b, right) = run(&model, pair % 2 == 0)?;
        for run in [&left, &right] {
            let prefill = &run["prefill"];
            if policy == PrefillPolicy::Interruptible {
                assert_eq!(prefill["limited_steps"], prefill["adaptive_steps"]);
                assert!(prefill["max_limited_tokens"].as_u64().unwrap() <= 4);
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
