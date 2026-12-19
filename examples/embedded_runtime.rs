use gen2::{
    Event, Runtime,
    advanced::runtime::KvCachePolicy,
    model::ThinkingMode,
    planning::{Candidate, Task},
    session::SessionStore,
};
use std::{
    io::{self, Write},
    time::{Duration, Instant},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("expected a GGUF path")?;
    let data = args
        .next()
        .ok_or("expected an application-private directory")?;
    let prompt = args.next().ok_or("expected a user message")?;
    let runtime = Runtime::builder()
        .catalog([Candidate::local("installed", path)])
        .resident_memory_budget_mb(4096)
        .max_active_sessions(2)
        .queue_limits(8, 1024 * 1024)
        .kv_cache(KvCachePolicy::memory("demo", 128 * 1024 * 1024))
        .execution_history(16)
        .build()?;
    let request = runtime.auto().task(Task::Assistant).offline().context(2048);
    eprintln!("{}", request.explain()?);
    let model = request.load()?;
    let store = SessionStore::open(data, "demo", Default::default())?;
    let mut conversation = store.session("conversation")?;
    let turn = model
        .turn(conversation.session_mut())
        .user(prompt.into_string().map_err(|_| "prompt must be UTF-8")?)
        .reasoning(ThinkingMode::Off)
        .start_before(Instant::now() + Duration::from_secs(10))
        .max_tokens(64);
    let mut stream = turn.stream()?;
    let canceller = stream.canceller();
    let cancel_early = std::env::var_os("GEN2_CANCEL_AFTER_TEXT").is_some();
    for event in stream.by_ref() {
        if let Event::TextDelta(text) = event? {
            print!("{text}");
            io::stdout().flush()?;
            if cancel_early {
                canceller.cancel();
            }
        }
    }
    let response = stream.finish()?;
    println!();
    if let Some(report) = response.execution_report() {
        eprintln!("{}", serde_json::to_string(report)?);
        if let Ok(format) = std::env::var("GEN2_EXPLAIN_ANALYZE")
            && let Some(analysis) = runtime.explain_analyze(report.request_id)
        {
            if format == "json" {
                eprintln!("{}", serde_json::to_string(&analysis)?);
            } else {
                eprintln!("{analysis}");
            }
        }
    }
    if !cancel_early {
        conversation.save()?;
    }
    Ok(())
}
