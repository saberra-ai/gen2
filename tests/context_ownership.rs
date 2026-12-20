#![cfg(all(feature = "backend-llamacpp", feature = "resource-audit"))]

use gen2::{
    Event, Runtime, Session,
    advanced::ownership::{self, Counts},
    model::ThinkingMode,
    output::FinishReason,
    planning::{ContextPolicy, GenerationContext, HostSignals, PrefillPolicy, Pressure, Thermal},
};
use std::time::{Duration, Instant};

fn counts(kind: &str) -> Counts {
    ownership::snapshot().get(kind).copied().unwrap_or_default()
}

fn settled(runtime: &Runtime, contexts: u64, charge: u64) -> Counts {
    let start = Instant::now();
    loop {
        let stats = runtime.stats();
        let owners = ownership::snapshot();
        let live = |key: &str| {
            let count = owners.get(key).copied().unwrap_or_default();
            count.created - count.released
        };
        if stats.active_sessions == 0
            && live("llama_sessions") == 0
            && live("llama_contexts") == contexts
            && live("llama_pullers") == 0
            && live("streams") == 0
        {
            assert_eq!(stats.estimated_resident_mb, charge);
            assert_eq!(live("llama_models"), u64::from(charge > 0));
            return counts("llama_contexts");
        }
        assert!(start.elapsed() < Duration::from_secs(3), "{owners:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn publish(runtime: &Runtime, thermal: Option<Thermal>, pressure: Option<Pressure>) {
    let start = Instant::now();
    loop {
        let mut signals = HostSignals::at(Instant::now());
        signals.thermal = thermal;
        signals.pressure = pressure;
        if runtime.update_host_signals(signals) {
            return;
        }
        assert!(start.elapsed() < Duration::from_secs(1));
        std::thread::yield_now();
    }
}

#[test]
#[ignore = "requires an isolated resource-audit process and PIO_TEST_MODEL"]
fn cleared_allocation_is_bounded_and_released() {
    check_ownership(false);
    check_ownership(true);
}

fn check_ownership(cpu_only: bool) {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let mut reference = Vec::new();
    for reuse in [false, true] {
        let rt = Runtime::builder()
            .resident_memory_budget_mb(4096)
            .max_active_sessions(1)
            .shared_gpu_permit(true)
            .execution_history(0)
            .include_meta(false)
            .prefill_policy(PrefillPolicy::FirstText)
            .reuse_one_shot_contexts(reuse)
            .build()
            .unwrap();
        let load = rt.load_with(&path).context(4096);
        let model = if cpu_only { load.gpu_layers(0) } else { load }
            .load()
            .unwrap();
        rt.preload(&model).unwrap();
        let charge = rt.stats().estimated_resident_mb;
        assert!(charge > 0);
        let baseline = settled(&rt, 0, charge);
        let request = |word: &str| {
            model
                .generate(format!(
                    "Repeat this sequence. Respond with only the sequence.\n{}",
                    [word; 16].join(" ")
                ))
                .reasoning(ThinkingMode::Off)
                .greedy()
                .max_tokens(4)
        };
        let check = |word: &str| {
            let response = request(word).run().unwrap();
            assert_eq!(response.text(), [word; 4].join(" "));
            assert_eq!(*response.finish_reason(), FinishReason::Length);
            assert!(response.execution_report().is_none());
        };
        let preview = |enabled| {
            Some(if reuse {
                enabled
            } else {
                ContextPolicy::Disabled
            })
        };
        assert_eq!(
            request("apple").explain_schedule().context_policy,
            preview(ContextPolicy::TryReuse)
        );
        assert_eq!(settled(&rt, 0, charge).created, baseline.created);
        let waiting = request("apple");
        let expect = |context| {
            assert_eq!(
                waiting.explain_schedule().expected_context,
                reuse.then_some(context)
            );
        };
        expect(GenerationContext::Created);
        let parked = u64::from(reuse);
        if reuse {
            let before = ownership::snapshot();
            let permits = rt.gpu_permit_stats().unwrap();
            assert!(waiting.prepare_context().unwrap());
            assert!(!waiting.prepare_context().unwrap());
            if cpu_only {
                assert!(matches!(
                    waiting.prepare_inference(),
                    Err(gen2::Error::Unsupported(_))
                ));
            } else {
                assert!(waiting.prepare_inference().unwrap());
                assert!(!waiting.prepare_context().unwrap());
                assert!(!waiting.prepare_inference().unwrap());
                let short = request("green").prefill_policy(PrefillPolicy::Interruptible);
                assert_eq!(short.explain_schedule().preparation_tokens(), Some(4));
                assert!(short.prepare_inference().unwrap());
                assert!(!short.prepare_inference().unwrap());
                assert_eq!(
                    request("red")
                        .prefill_policy(PrefillPolicy::Responsive)
                        .explain_schedule()
                        .preparation_tokens(),
                    Some(8)
                );
            }
            let ready = settled(&rt, 1, charge);
            assert_eq!(ready.created, baseline.created + 1);
            let after = ownership::snapshot();
            let done = rt.gpu_permit_stats().unwrap();
            assert_eq!(done.grants - permits.grants, 3 * u64::from(!cpu_only));
            assert!(!done.busy && done.waiters == 0);
            for key in ["llama_sessions", "llama_pullers", "streams", "llama_models"] {
                assert_eq!(after.get(key), before.get(key), "{key}");
            }
            expect(GenerationContext::Reused);
        } else {
            assert!(matches!(
                waiting.prepare_context(),
                Err(gen2::Error::Unsupported(_))
            ));
            assert_eq!(waiting.explain_schedule().preparation_tokens(), None);
            assert!(matches!(
                waiting.prepare_inference(),
                Err(gen2::Error::Unsupported(_))
            ));
            assert_eq!(settled(&rt, 0, charge), baseline);
        }
        for word in ["apple", "blue", "green", "apple"] {
            check(word);
            settled(&rt, parked, charge);
            expect(GenerationContext::Reused);
        }
        let created = counts("llama_contexts").created - baseline.created;
        assert_eq!(created, if reuse { 1 } else { 4 });
        let sampled = request("blue").temperature(0.1);
        assert_eq!(
            sampled.explain_schedule().context_policy,
            preview(ContextPolicy::NonGreedy)
        );
        assert_eq!(
            settled(&rt, parked, charge).created,
            baseline.created + created
        );
        assert!(sampled.explain_schedule().expected_context.is_none());
        assert!(matches!(
            sampled.prepare_context(),
            Err(gen2::Error::Unsupported(_))
        ));
        assert!(matches!(
            sampled.prepare_inference(),
            Err(gen2::Error::Unsupported(_))
        ));
        expect(GenerationContext::Reused);
        let sampled = sampled.run().unwrap();
        assert!(!sampled.text().is_empty());
        assert_eq!(
            settled(&rt, 0, charge).created,
            baseline.created + created + 1
        );

        expect(GenerationContext::Created);
        for drain in [true, false] {
            check("apple");
            settled(&rt, parked, charge);
            expect(GenerationContext::Reused);
            let mut stream = model
                .generate("Count from 1 to 500, one number per line.")
                .reasoning(ThinkingMode::Off)
                .greedy()
                .max_tokens(400)
                .stream()
                .unwrap();
            assert!(matches!(
                stream.next().unwrap().unwrap(),
                Event::TextDelta(_)
            ));
            expect(GenerationContext::Created);
            if reuse {
                assert!(matches!(waiting.prepare_context(), Err(gen2::Error::Busy)));
            }
            if drain {
                stream.canceller().cancel();
                assert_eq!(
                    *stream.finish().unwrap().finish_reason(),
                    FinishReason::Cancelled
                );
            } else {
                drop(stream);
            }
            settled(&rt, 0, charge);
            expect(GenerationContext::Created);
        }

        if reuse && !cpu_only {
            for compute in [false, true] {
                let before = settled(&rt, 0, charge);
                if compute {
                    assert!(waiting.prepare_context().unwrap());
                }
                std::thread::scope(|scope| {
                    let handle = scope.spawn(|| {
                        let request = model.generate("discard").greedy();
                        if compute {
                            request.prepare_inference()
                        } else {
                            request.prepare_context()
                        }
                    });
                    let start = Instant::now();
                    while !rt.gpu_permit_stats().unwrap().busy {
                        assert!(!handle.is_finished(), "missed GPU preparation");
                        assert!(start.elapsed() < Duration::from_secs(3));
                        std::thread::yield_now();
                    }
                    publish(&rt, Some(Thermal::Fair), None);
                    publish(&rt, None, None);
                    assert!(matches!(handle.join().unwrap(), Err(gen2::Error::Busy)));
                });
                let after = settled(&rt, 0, charge);
                assert_eq!(after.created, before.created + 1);
                assert_eq!(after.released, before.released + 1);
                expect(GenerationContext::Created);
            }
        }

        check("apple");
        settled(&rt, parked, charge);
        rt.evict(&model).unwrap();
        settled(&rt, 0, 0);
        expect(GenerationContext::Created);
        if reuse {
            assert!(matches!(
                waiting.prepare_context(),
                Err(gen2::Error::ModelNotLoaded)
            ));
            settled(&rt, 0, 0);
        }
        check("blue");
        settled(&rt, parked, charge);

        publish(&rt, Some(Thermal::Fair), None);
        settled(&rt, 0, charge);
        check("apple");
        settled(&rt, 0, charge);
        publish(&rt, None, None);
        check("blue");
        settled(&rt, parked, charge);
        let before_veto = counts("llama_contexts").created;
        publish(&rt, Some(Thermal::Fair), None);
        publish(&rt, None, None);
        expect(GenerationContext::Created);
        check("green");
        assert_eq!(settled(&rt, parked, charge).created, before_veto + 1);

        for (index, input) in [
            "What is the capital of Japan? Answer in one word.",
            "Continue this sequence with three more numbers: 3, 6, 9, 12, 15.",
            "What is the capital of Japan? Answer in one word.",
        ]
        .iter()
        .enumerate()
        {
            let reply = model
                .generate(*input)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(12)
                .run()
                .unwrap();
            assert!(!reply.text().trim().is_empty());
            let observed = (
                reply.text(),
                reply.usage().completion_tokens,
                reply.finish_reason,
            );
            if reuse {
                assert_eq!(observed, reference[index]);
            } else {
                reference.push(observed);
            }
            settled(&rt, parked, charge);
        }

        let before_strict = counts("llama_contexts").created;
        let mut chat = Session::new();
        model
            .turn(&mut chat)
            .user("Say hello.")
            .full_context()
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(4)
            .run()
            .unwrap();
        assert_eq!(rt.stats().active_sessions, 1);
        if reuse {
            assert!(matches!(waiting.prepare_context(), Err(gen2::Error::Busy)));
            assert_eq!(rt.stats().active_sessions, 1);
        }
        let contexts = counts("llama_contexts");
        assert_eq!(contexts.created - contexts.released, 1);
        assert_eq!(contexts.created, before_strict + 1);
        drop(chat);

        check("green");
        settled(&rt, parked, charge);
        #[cfg(feature = "validation")]
        {
            let before = counts("llama_contexts");
            for label in ["green", "blue", "alpha-2026-0042"] {
                let schema = gen2::RequestSchema::<String>::new()
                    .unwrap()
                    .string_enum_at("", [label])
                    .unwrap();
                let answer = request(label)
                    .max_tokens(48)
                    .validated_request(&schema)
                    .unwrap();
                assert_eq!(answer.value(), label);
                assert!(answer.response().execution_report().is_none());
                settled(&rt, parked, charge);
            }
            let created = counts("llama_contexts").created - before.created;
            assert_eq!(created, if reuse { 0 } else { 3 });
        }
        publish(&rt, None, Some(Pressure::Constrained));
        assert_eq!(rt.memory_snapshot().pressure, Pressure::Constrained);
        assert!(waiting.explain_schedule().expected_context.is_none());
        if reuse {
            assert!(matches!(waiting.prepare_context(), Err(gen2::Error::Busy)));
            assert!(matches!(
                waiting.prepare_inference(),
                Err(gen2::Error::Busy)
            ));
        }
        assert_eq!(
            request("blue").explain_schedule().context_policy,
            preview(ContextPolicy::Host)
        );
        settled(&rt, 0, charge);
        check("blue");
        settled(&rt, 0, charge);
        publish(&rt, None, Some(Pressure::Severe));
        assert_eq!(rt.trim_idle().unwrap(), 1);
        settled(&rt, 0, 0);

        drop(model);
        drop(rt);
        for (name, count) in ownership::snapshot() {
            assert_eq!(count.created, count.released, "{name}");
        }
    }
}
