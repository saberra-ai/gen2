use gen2::{
    Event, RequestSchema, Runtime, Session,
    model::RequestCapabilities,
    planning::{Candidate, Measurement, Task},
};

#[derive(serde::Deserialize, gen2::schemars::JsonSchema)]
struct Order {
    reference: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("expected a local GGUF path")?;
    let runtime = Runtime::builder()
        .catalog([Candidate::local("installed", path)])
        .resident_memory_budget_mb(4096)
        .execution_history(2)
        .build()?;
    let request = runtime
        .auto()
        .offline()
        .task(Task::Extraction)
        .require(RequestCapabilities::REQUEST_SCHEMA | RequestCapabilities::EXACT_CONTEXT)
        .context(2048);
    eprintln!("{}", request.explain()?);
    let model = request.load()?;
    let message = "Please send an invoice for order B-219.";
    let schema = RequestSchema::<Order>::new()?
        .string_enum_at("/properties/reference", ["A-349", "B-219", "C-700"])?;
    let mut session = Session::new();
    let turn = model
        .turn(&mut session)
        .user(format!(
            "Extract the order reference into a JSON object with field reference. {message}"
        ))
        .max_tokens(64)
        .greedy();
    let id = turn.request_id().ok_or("enable execution history")?;
    let mut stream = turn.prepare_request(&schema)?.stream()?;
    for event in stream.by_ref() {
        if let Event::TextDelta(delta) = event? {
            eprint!("{delta}");
        }
    }
    eprintln!();
    let order = stream
        .finish()
        .and_then(|answer| answer.check(|order| message.contains(&order.reference)));
    let analysis = runtime.explain_analyze(id).ok_or("analysis evicted")?;
    eprintln!("{analysis}");
    if let Some(sample) = Measurement::validated_json(&analysis, order.is_ok(), 0, 0, None) {
        eprintln!("Turn sample {sample:?}");
    }
    println!("{}", order?.value().reference);
    Ok(())
}
