//! Run with --no-default-features --features llama-dflash2,metal.
//! Arguments: target.gguf draft.gguf|- [trials=2] [output_tokens=128] [observe].
use gen2::{
    Runtime,
    advanced::generation::{DFlash2Config, Settings, ThinkingMode},
    event::Event,
};
use serde_json::json;
use std::time::{Duration, Instant};

#[cfg(feature = "backend-llamacpp")]
const REVISION: &str = env!("GEN2_LLAMA_REVISION");
#[cfg(not(feature = "backend-llamacpp"))]
const REVISION: &str = "unknown";

const PROMPT: &str = "Write a complete Python implementation of a thread-safe LRU cache with get, put, eviction, capacity validation and unit tests. Explain the design briefly, then provide the full code.";

fn check_activity(paired: bool, proposed: u32, accepted: u32) -> Result<(), &'static str> {
    if (proposed > 0) != paired || accepted > proposed {
        return Err("speculative activity disagrees with the requested configuration");
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let target = args.get(1).ok_or("target GGUF required")?;
    let draft = args.get(2).ok_or("draft GGUF or '-' required")?;
    let trials: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(2);
    let limit: usize = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(128);
    let observed = match args.get(5).map(String::as_str) {
        None => false,
        Some("observe") if args.len() == 6 => true,
        _ => return Err("expected optional 'observe' after output_tokens".into()),
    };
    if trials == 0 || trials > i32::MAX as usize || !(2..=u32::MAX as usize).contains(&limit) {
        return Err("trials >= 1 and output_tokens >= 2 required".into());
    }
    let mut settings = Settings::default();
    settings.system.ctx_size = Some(8192);
    settings.system.batch_size = Some(512);
    settings.system.threads = Some(4);
    settings.system.threads_batch = Some(4);
    settings.system.gpu_layers = Some(99);
    settings.system.flash_attn = Some(true);
    settings.system.kv_cache_type = Some("q8_0".into());
    settings.prompt.include_meta = Some(false);
    if draft != "-" {
        settings.system.dflash2 = Some(DFlash2Config {
            model_path: draft.into(),
            max_tokens: 5,
        });
    }
    let runtime = Runtime::builder()
        .settings(settings)
        .execution_history(usize::from(observed))
        .build()?;
    let start = Instant::now();
    let model = runtime.load(target)?;
    let load_s = start.elapsed().as_secs_f64();
    println!(
        "BENCH_JSON {}",
        json!({"phase":"load", "load_s":load_s,
        "revision":REVISION, "debug":cfg!(debug_assertions), "observed":observed,
        "offload":format!("{:?}", model.info().offload),
        "backend":format!("gen2-embedded-{}", &REVISION[..7]), "model":target, "draft_model":draft,
        "load_definition":"Runtime.load weights only; context creation and prefill belong to TTFT"})
    );
    for trial in -2..trials as i32 {
        let start = Instant::now();
        let mut first = None;
        let mut last = 0.0;
        let mut arrival = Vec::new();
        // One-shot generate owns a new session: no prompt/KV reuse across trials.
        let mut stream = model
            .generate(PROMPT)
            .greedy()
            .seed(42)
            .reasoning(ThinkingMode::Off)
            .max_tokens(limit)
            .stream()?;
        for event in stream.by_ref() {
            if let Event::TextDelta(text) = event?
                && !text.is_empty()
            {
                last = start.elapsed().as_secs_f64();
                first.get_or_insert(last);
                arrival.push(last);
            }
        }
        let reply = stream.finish()?;
        let wall = start.elapsed().as_secs_f64();
        let stats = reply.stats.execution();
        check_activity(draft != "-", stats.spec_drafted, stats.spec_accepted)?;
        let first = first.ok_or("no visible output")?;
        if last <= first {
            return Err("need at least two distinct visible delivery times".into());
        }
        let n = reply.usage.completion_tokens;
        if n != limit as u32 || reply.reasoning().is_some_and(|s| !s.is_empty()) {
            return Err("unexpected token count or thinking channel".into());
        }
        let mut row = json!({"phase":if trial == -2 {"first_request"} else if trial == -1 {"warmup_short"} else {"short"},
            "trial":trial, "wall_s":wall, "ttft_visible_ms":first*1000.0,
            "prompt_tokens":reply.usage.prompt_tokens, "generated_tokens":n,
            "decode_tps":(n-1) as f64/(last-first), "end_to_end_tps":n as f64/wall,
            "timings":{"draft_n":stats.spec_drafted,"draft_n_accepted":stats.spec_accepted},
            "thinking_requested":false,"thinking_actual":false,"output_text":reply.text(),
            "chunk_intervals_ms":arrival.windows(2).map(|w|(w[1]-w[0])*1000.0).collect::<Vec<_>>() });
        if observed {
            let report = reply.execution_report().ok_or("missing execution report")?;
            let deadline = Instant::now() + Duration::from_secs(2);
            let analysis = loop {
                if let Some(a) = runtime.explain_analyze(report.request_id)
                    && a.controller.slot_released_us.is_some()
                {
                    break a;
                }
                if Instant::now() >= deadline {
                    return Err("controller release measurement timed out".into());
                }
                std::thread::sleep(Duration::from_millis(1));
            };
            let decode = analysis.decode.ok_or("missing decode stats")?;
            if decode.pulls == 0 || report.completion_tokens != Some(n) {
                return Err("missing pulls or inconsistent completion count".into());
            }
            match decode.draft {
                None if draft == "-" => {}
                Some(d)
                    if draft != "-"
                        && d.blocks > 0
                        && d.verified > 0
                        && d.proposed == u64::from(stats.spec_drafted)
                        && d.accepted == u64::from(stats.spec_accepted)
                        && d.accepted <= d.verified
                        && d.verified <= d.proposed => {}
                _ => {
                    return Err(
                        "draft activity disagrees with configuration or terminal counts".into(),
                    );
                }
            }
            row["one_shot"] = json!(analysis.schedule.ok_or("missing schedule")?.one_shot);
            row["decode"] = json!(decode);
            row["native"] = json!(analysis.native);
            row["prefill"] = json!(analysis.prefill);
            row["yields"] = json!(analysis.yields);
            row["kv_reuse"] = json!(report.kv_reuse);
            row["outcome"] = json!(report.outcome);
            row["longest_text_gap_us"] = json!(report.longest_text_gap_us);
        }
        println!("BENCH_JSON {row}");
    }
    Ok(())
}

#[test]
fn speculative_trial_requires_real_proposals_even_if_none_are_accepted() {
    assert!(check_activity(true, 0, 0).is_err());
    assert!(check_activity(true, 5, 0).is_ok());
    assert!(check_activity(true, 5, 6).is_err());
    assert!(check_activity(false, 5, 0).is_err());
    assert!(check_activity(false, 0, 0).is_ok());
}
