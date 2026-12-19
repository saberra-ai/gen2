#[cfg(feature = "backend-llamacpp")]
mod store;

#[cfg(not(feature = "backend-llamacpp"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("build this example with --features backend-llamacpp")
}

#[cfg(feature = "backend-llamacpp")]
fn inspect(model: &std::path::Path) -> anyhow::Result<store::Embedded> {
    use llama_cpp_2::{
        llama_backend::LlamaBackend,
        model::{LlamaModel, params::LlamaModelParams},
    };
    use sha2::{Digest, Sha256};

    let mut backend = LlamaBackend::init()?;
    backend.void_logs();
    let params = LlamaModelParams::default().with_vocab_only(true);
    let gguf = LlamaModel::load_from_file(&backend, model, &params)?;
    let template = gguf.chat_template(None)?;
    let text = template.to_str()?;
    anyhow::ensure!(!text.trim().is_empty(), "empty GGUF chat template");
    Ok(store::Embedded {
        tokenizer: gguf.meta_val_str("tokenizer.ggml.model")?,
        vocab: gguf.n_vocab().try_into()?,
        template_sha256: hex::encode(Sha256::digest(text.as_bytes())),
    })
}

#[cfg(feature = "backend-llamacpp")]
fn main() -> anyhow::Result<()> {
    use gen2::advanced::generation::{DFlash2Config, Settings, ThinkingMode};
    use std::{env, fs, path::Path};
    use store::Kind;

    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [verb, approval, weights, output, extra @ ..] if verb == "prepare" && extra.len() <= 1 => {
            let pin = store::prepare(
                &fs::read_to_string(approval)?,
                Path::new(weights),
                extra.first().map(Path::new),
                &env::current_exe()?,
                Path::new(output),
                inspect,
            )?;
            println!("{pin}");
        }
        [verb, bundle, root, pin, limit @ ..] if verb == "install" && limit.len() <= 1 => {
            let budget = limit
                .first()
                .map(|bytes| bytes.parse())
                .transpose()?
                .unwrap_or(u64::MAX);
            store::stage(Path::new(root), Path::new(bundle), pin, budget)?;
            store::activate(Path::new(root), pin)?;
        }
        [verb, root, pin] if verb == "rollback" => store::activate(Path::new(root), pin)?,
        [verb, root, pin, prompt] if verb == "run" => {
            let release = store::open(Path::new(root), pin)?;
            anyhow::ensure!(
                release.runtime == store::pin(&env::current_exe()?)?,
                "use the host executable pinned for this release"
            );
            let mut settings = Settings::default();
            settings.prompt.include_meta = Some(false);
            if let Some((Kind::Draft, path)) = &release.companion {
                settings.system.dflash2 = Some(DFlash2Config {
                    model_path: path.clone(),
                    max_tokens: 5,
                });
            }
            let runtime = gen2::Runtime::builder().settings(settings).build()?;
            let model = match release.companion {
                Some((Kind::Projector, projector)) => {
                    runtime.load_with_projector(release.weights, projector)?
                }
                _ => runtime.load(release.weights)?,
            };
            let reply = model
                .generate(prompt)
                .reasoning(ThinkingMode::Off)
                .max_tokens(64)
                .greedy()
                .text()?;
            anyhow::ensure!(!reply.trim().is_empty(), "empty model response");
            println!("{reply}");
        }
        _ => anyhow::bail!(
            "usage: offline_bundle prepare APPROVAL WEIGHTS OUTPUT [COMPANION] | install BUNDLE ROOT PIN [BYTE_BUDGET] | rollback ROOT PIN | run ROOT PIN PROMPT"
        ),
    }
    Ok(())
}
