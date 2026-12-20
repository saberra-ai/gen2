#![cfg(feature = "backend-llamacpp")]

use gen2::{Model, Priority, Response, Runtime, model::ThinkingMode, output::FinishReason};
use serde_json::{Value, json};
use std::{
    env, thread,
    time::{Duration, Instant},
};

fn prompt(color: &str) -> String {
    format!(
        "Repeat exactly this sentence and nothing else: The {color} bicycle is parked beside the wooden gate at the end of the garden."
    )
}

fn checked(reply: Response, color: &str) -> (String, u32) {
    assert_eq!(reply.finish_reason(), &FinishReason::Stop);
    let text = reply.text();
    assert_eq!(
        text.trim(),
        format!("The {color} bicycle is parked beside the wooden gate at the end of the garden.")
    );
    (text, reply.usage().completion_tokens)
}

fn sample(model: &Model, color: &str, lead_ms: u64, edit: bool) -> ((String, u32), Value) {
    let request = |input: String| {
        model
            .generate(input)
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(48)
    };
    let expected = prompt(color);
    let start = Instant::now();
    let mut work = None;
    if lead_ms > 0 {
        let predicted = if edit {
            prompt("yellow")
        } else {
            expected.clone()
        };
        let generation = request(predicted.clone()).priority(Priority::Background);
        let priority = generation.priority_handle();
        let stream = generation.stream().unwrap();
        let cancel = stream.canceller();
        let task = thread::spawn(move || {
            let result = stream.finish();
            (result, Instant::now())
        });
        work = Some((predicted, priority, cancel, task));
        thread::sleep(Duration::from_millis(lead_ms).saturating_sub(start.elapsed()));
    }
    let submit = Instant::now();
    let mut preview = None;
    let response = if let Some((predicted, priority, cancel, task)) = work {
        let hit = predicted == expected;
        if hit {
            priority.set(Priority::Foreground);
        } else {
            cancel.cancel();
        }
        let (result, done) = task.join().unwrap();
        let turn = result.unwrap();
        preview = Some((
            hit,
            done,
            turn.usage().completion_tokens,
            turn.finish_reason().clone(),
        ));
        if hit {
            turn
        } else {
            request(expected).run().unwrap()
        }
    } else {
        request(expected).run().unwrap()
    };
    let answer = checked(response, color);
    let elapsed = submit.elapsed().as_micros();
    let ahead = preview.map(|(hit, done, tokens, finish)| {
        json!({
            "hit":hit,"ready":done<=submit,"work_us":done.duration_since(start).as_micros(),
            "tokens":tokens,"finish":finish.to_string()
        })
    });
    (
        answer,
        json!({"lead_ms":lead_ms,"actual_lead_us":submit.duration_since(start).as_micros(),
        "elapsed_us":elapsed,"ahead":ahead}),
    )
}

#[test]
#[ignore = "requires PIO_TEST_MODEL in a fresh process"]
fn verified_reply_lead_time() {
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(8192)
        .build()
        .unwrap();
    let model = runtime
        .load(env::var_os("PIO_TEST_MODEL").unwrap())
        .unwrap();
    let cases = [
        (0, false),
        (75, false),
        (500, false),
        (75, true),
        (500, true),
    ];
    let colors = ["blue", "green", "red", "black", "white"];
    let rounds = env::var("GEN2_LEAD_ROUNDS")
        .unwrap_or_else(|_| "20".into())
        .parse::<usize>()
        .unwrap();
    assert!(rounds > 0);
    for i in 0..=rounds {
        let color = colors[i % colors.len()];
        let mut reference = None;
        for j in 0..cases.len() {
            let (lead, edit) = cases[(i + j) % cases.len()];
            let (answer, row) = sample(&model, color, lead, edit);
            assert_eq!(&answer, reference.get_or_insert_with(|| answer.clone()));
            println!(
                "trial {}",
                json!({"round":i,"color":color,"tokens":answer.1,"row":row})
            );
        }
    }
}
