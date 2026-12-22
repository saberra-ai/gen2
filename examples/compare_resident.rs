//! Compare two approved local model variants with one matched synthetic workload.
//! Run from an idle device. To include MLX, enable backend-mlx on Apple silicon.
use gen2::{
    Event, Model, Runtime,
    model::{RequestCapabilities, ThinkingMode},
    planning::{Costs, Power},
};
use std::{path::PathBuf, time::Instant};

const LENGTH: u32 = 8;
const PROMPT: &str = "List the numbers from 1 to 100 in order, separated by commas.";

fn sample(model: &Model) -> Result<Costs, Box<dyn std::error::Error>> {
    let started = Instant::now();
    let mut reply = model
        .generate(PROMPT)
        .max_tokens(LENGTH as usize)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .stream()?;
    let mut first = None;
    for event in &mut reply {
        if matches!(event?, Event::TextDelta(ref text) if !text.is_empty()) {
            first.get_or_insert_with(|| started.elapsed());
        }
    }
    let response = reply.finish()?;
    let elapsed = started.elapsed();
    let first_visible = first.ok_or("no visible text")?;
    if response.usage().completion_tokens != LENGTH {
        return Err(format!(
            "expected {LENGTH} generated tokens, got {}",
            response.usage().completion_tokens
        )
        .into());
    }
    Ok(Costs {
        first_visible,
        per_token: (elapsed - first_visible) / (LENGTH - 1),
        energy_microjoules: None,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let paths: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    if paths.len() != 2 || paths.iter().any(|p| !p.exists()) {
        return Err("provide two approved local model paths".into());
    }
    let runtime = Runtime::new()?;
    let models = [
        runtime.load(paths[0].canonicalize()?)?,
        runtime.load(paths[1].canonicalize()?)?,
    ];
    if models[0].id() == models[1].id() {
        return Err("expected distinct models".into());
    }
    let mut observations = [Vec::new(), Vec::new()];
    for round in 0..6 {
        for index in [round % 2, 1 - round % 2] {
            let model = &models[index];
            if !runtime.residency().is_resident(model.id()) {
                return Err("both models must fit at once".into());
            }
            let observation = sample(model)?;
            if round > 0 {
                observations[index].push(observation);
            }
        }
    }
    let mut choices = Vec::new();
    for (i, samples) in observations.iter_mut().enumerate() {
        samples.sort_by_key(|c| c.first_visible + c.per_token * (LENGTH - 1));
        let median = samples[samples.len() / 2];
        println!("input {}  {}  {median:?}", i + 1, models[i].id());
        choices.push((&models[i], median));
    }
    let plan = runtime.select_resident(
        &choices,
        RequestCapabilities::empty(),
        LENGTH,
        Power::Balanced,
    )?;
    let winner = plan.selected.ok_or("no supported resident model")?;
    println!("selected {} for {LENGTH} tokens", winner.id());
    Ok(())
}
