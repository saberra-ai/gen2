use gen2::advanced::generation::{DFlash2Config, DraftConfig, Settings};

#[test]
fn draft_settings_reject_zero_width_missing_paths_and_mixed_modes() {
    let mut settings = Settings::default();
    for config in [
        DraftConfig::Standard {
            model_path: "".into(),
            max_tokens: 3,
        },
        DraftConfig::Mtp { max_tokens: 0 },
        DraftConfig::Mtp { max_tokens: 65 },
    ] {
        settings.system.draft = Some(config);
        assert!(settings.validate().is_err());
    }
    settings.system.draft = Some(DraftConfig::Mtp { max_tokens: 3 });
    assert_eq!(settings.validate().is_ok(), cfg!(feature = "llama-dflash2"));
    settings.system.batch_size = Some(3);
    assert!(settings.validate().is_err());
    settings.system.batch_size = Some(4);
    settings.system.dflash2 = Some(DFlash2Config {
        model_path: "draft.gguf".into(),
        max_tokens: 2,
    });
    assert!(settings.validate().is_err());
}

#[cfg(feature = "llama-dflash2")]
mod live {
    use super::*;
    use gen2::{Runtime, Session, model::ThinkingMode, planning::Speculation};
    use std::path::PathBuf;

    const PROMPT: &str =
        "Complete the sequence of numbers from 1 through 30 in order, one per line. Start at 1.";

    fn runtime(config: Option<DraftConfig>) -> Runtime {
        let mut settings = Settings::default();
        settings.system.draft = config;
        settings.system.ctx_size = Some(512);
        settings.system.batch_size = Some(32);
        settings.system.threads = Some(4);
        settings.system.threads_batch = Some(4);
        settings.system.gpu_layers = Some(0);
        settings.prompt.include_meta = Some(false);
        Runtime::builder()
            .settings(settings)
            .execution_history(8)
            .build()
            .unwrap()
    }

    fn verify(target: PathBuf, config: DraftConfig, mode: Speculation) {
        let caps = [1, 2, 7, 32];
        let (expected, charge) = {
            let rt = runtime(None);
            let model = rt.load(&target).unwrap();
            let text = caps.map(|limit| {
                let reply = model
                    .generate(PROMPT)
                    .greedy()
                    .reasoning(ThinkingMode::Off)
                    .max_tokens(limit)
                    .run()
                    .unwrap();
                assert_eq!(reply.usage.completion_tokens, limit as u32);
                assert_eq!(reply.stats.execution().spec_drafted, 0);
                reply.text()
            });
            (text, rt.admission_ledger().unwrap().resident_models_mb)
        };
        let rt = runtime(Some(config));
        let model = rt.load(target).unwrap();
        let paired = rt.admission_ledger().unwrap().resident_models_mb;
        assert!(paired > charge);
        assert_eq!(
            model.release_idle_draft().unwrap(),
            mode == Speculation::Standard
        );
        assert!(!model.release_idle_draft().unwrap());
        assert!(rt.residency().is_resident(model.id()));
        assert_eq!(rt.admission_ledger().unwrap().resident_models_mb, paired);
        for (limit, expected) in caps.into_iter().zip(expected) {
            let mut session = Session::new();
            let turn = model
                .turn(&mut session)
                .user(PROMPT)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(limit)
                .draft_trial(mode);
            assert_eq!(turn.explain_draft().unwrap().choice, mode);
            let reply = turn.run().unwrap();
            let stats = reply.stats.execution();
            eprintln!(
                "{mode:?} cap={limit} drafted={} accepted={} charge={charge}->{paired} MiB",
                stats.spec_drafted, stats.spec_accepted
            );
            assert_eq!(reply.usage.completion_tokens, limit as u32);
            assert_eq!(reply.text(), expected);
            assert_eq!(stats.spec_drafted > 0, limit > 1);
            assert!(stats.spec_accepted <= stats.spec_drafted);
            if limit == 32 {
                assert!(stats.spec_accepted > 0);
                assert!(!model.release_idle_draft().unwrap());
                if mode == Speculation::Standard {
                    // Make each real block lose against a deliberately tiny
                    // control budget. Backoff and a later probe must both run.
                    use gen2::planning::{Costs, DraftCosts};
                    use std::time::Duration;
                    let costs = |ns| Costs {
                        first_visible: Duration::from_micros(1),
                        per_token: Duration::from_nanos(ns),
                        energy_microjoules: None,
                    };
                    let mut next = Session::new();
                    let turn = model
                        .turn(&mut next)
                        .user(PROMPT)
                        .greedy()
                        .reasoning(ThinkingMode::Off)
                        .max_tokens(limit)
                        .draft_costs(DraftCosts {
                            ordinary: costs(2),
                            drafted: costs(1),
                            expected_output_tokens: 32,
                            first_visible_target: None,
                        });
                    assert_eq!(turn.explain_draft().unwrap().choice, mode);
                    let adapted = turn.run().unwrap();
                    assert_eq!(adapted.text(), expected);
                    let count = adapted.stats.execution().spec_drafted;
                    eprintln!("adaptive proposals={count}");
                    assert!(count > 8 && count < stats.spec_drafted);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires compatible target and draft GGUFs"]
    fn standard_matches_target() {
        verify(
            std::env::var_os("GEN2_STANDARD_TARGET").unwrap().into(),
            DraftConfig::Standard {
                model_path: std::env::var_os("GEN2_STANDARD_DRAFT").unwrap().into(),
                max_tokens: 3,
            },
            Speculation::Standard,
        );
    }

    #[test]
    #[ignore = "requires a Qwen3.5 GGUF with an embedded NextN head"]
    fn mtp_matches_target() {
        verify(
            std::env::var_os("GEN2_MTP_TARGET").unwrap().into(),
            DraftConfig::Mtp { max_tokens: 3 },
            Speculation::Mtp,
        );
    }

    #[test]
    #[ignore = "requires a model without a NextN head"]
    fn missing_head_rejected() {
        let error = runtime(Some(DraftConfig::Mtp { max_tokens: 3 }))
            .load(std::env::var_os("GEN2_STANDARD_DRAFT").unwrap())
            .unwrap_err();
        assert!(error.to_string().contains("NextN"), "{error}");
    }
}
