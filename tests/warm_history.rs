#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Model, Priority, Runtime, Session, advanced::runtime::KvReuse, model::ThinkingMode,
    planning::Outcome,
};
use serde_json::json;
use std::{env, fs::File, io::Write, time::Instant};

const HISTORY: usize = 2048;
const ADDITION: usize = 32;

fn history(model: &Model, repeats: usize) -> (Session, usize) {
    let mut session = Session::new();
    let seed = "Identify the repeated fruit in one word.".to_owned() + &" apple".repeat(repeats);
    let reply = model
        .turn(&mut session)
        .user(seed)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(1)
        .run()
        .unwrap();
    assert_eq!(reply.usage().completion_tokens, 1);
    assert!(!reply.text().is_empty());
    (session, reply.usage().total_tokens() as usize)
}

fn measure(
    model: &Model,
    session: &mut Session,
    trial: usize,
    case: &str,
    output: &mut File,
) -> ((String, u32), u64) {
    let input = " apple".repeat(ADDITION);
    let start = Instant::now();
    let mut stream = model
        .turn(session)
        .user(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(4)
        .stream()
        .unwrap();
    assert!(stream.any(|e| matches!(e.unwrap(), Event::TextDelta(t) if !t.is_empty())));
    let visible = start.elapsed().as_micros() as u64;
    let response = stream.finish().unwrap();
    let report = response.execution_report().unwrap();
    let controller = model
        .runtime()
        .controller_timing(report.request_id)
        .unwrap();
    assert!(matches!(report.outcome, Outcome::Length | Outcome::Stop));
    assert!(report.first_reasoning_us.is_none());
    let sample = json!({
        "trial":trial, "case":case, "caller_visible_us":visible,
        "controller":controller, "report":report,
    });
    writeln!(output, "{sample}").unwrap();
    if case == "rebuilt" {
        assert_eq!(report.kv_reuse, Some(KvReuse::Cold));
    } else {
        assert!(
            matches!(report.kv_reuse,
                    Some(KvReuse::WarmAppend(n)) if (HISTORY - ADDITION..=HISTORY).contains(&n)
            ),
            "{:?}",
            report.kv_reuse
        );
    }
    ((response.text(), response.usage().prompt_tokens), visible)
}

#[test]
#[ignore = "requires a local GGUF and a new GEN2_LATENCY_OUTPUT file"]
fn retained_history() {
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(20, |n| n.parse().unwrap());
    assert!((1..=1000).contains(&trials));
    let runtime = Runtime::builder()
        .execution_history(8)
        .max_active_sessions(3)
        .build()
        .unwrap();
    let model = runtime
        .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
        .context(4096)
        .load()
        .unwrap();
    let single = history(&model, 1).1;
    assert_eq!(history(&model, ADDITION).1 - single, ADDITION - 1);
    let repeats = HISTORY - (single - 1);
    let mut samples = [vec![], vec![], vec![]];
    let mut matches = [0, 0];
    for trial in 0..=trials {
        let (mut chat, tokens) = history(&model, repeats);
        assert_eq!(tokens, HISTORY);
        let mut rebuilt = Session::from_messages(chat.messages().iter().cloned());
        assert_eq!(chat.messages(), rebuilt.messages());
        let mut order = [("retained", &mut chat), ("rebuilt", &mut rebuilt)];
        if trial % 2 == 1 {
            order.reverse();
        }
        let mut reference = None;
        let mut retained = None;
        for (case, session) in order {
            let result = measure(&model, session, trial, case, &mut output);
            if case == "retained" {
                retained = Some(result);
            } else {
                reference = Some(result);
            }
        }
        let (expected, cold) = reference.unwrap();
        let (actual, warm) = retained.unwrap();
        drop((chat, rebuilt));
        let (mut busy, tokens) = history(&model, repeats);
        assert_eq!(tokens, HISTORY);
        let mut peers = [Session::new(), Session::new()];
        let mut streams = peers.each_mut().map(|session| {
            model
                .turn(session)
                .user("Write a long essay about the ocean.")
                .priority(Priority::Background)
                .reasoning(ThinkingMode::Off)
                .greedy()
                .max_tokens(256)
                .stream()
                .unwrap()
        });
        for stream in &mut streams {
            assert!(stream.any(|e| matches!(e.unwrap(),Event::TextDelta(t) if !t.is_empty())));
        }
        let (contended, loaded) = measure(&model, &mut busy, trial, "contended", &mut output);
        for stream in &streams {
            stream.canceller().cancel();
        }
        for stream in streams {
            assert_eq!(
                stream.finish().unwrap().execution_report().unwrap().outcome,
                Outcome::Cancelled
            );
        }
        writeln!(
            output,
            "{}",
            json!({"trial":trial,"matches":[actual==expected,contended==expected]})
        )
        .unwrap();
        if trial > 0 {
            matches[0] += usize::from(actual == expected);
            matches[1] += usize::from(contended == expected);
            for (group, value) in samples.iter_mut().zip([warm, cold, loaded]) {
                group.push(value);
            }
        }
    }
    for (case, mut times) in ["retained", "rebuilt", "contended"]
        .into_iter()
        .zip(samples)
    {
        times.sort_unstable();
        println!(
            "case={case} n={trials} median_us={} p95_us={}",
            times[(trials - 1) / 2],
            times[(95 * trials).div_ceil(100) - 1]
        );
    }
    assert_eq!(matches, [trials, trials]);
}
