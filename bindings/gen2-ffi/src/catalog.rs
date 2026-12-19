use super::{Candidate, DegradationPolicy, INVALID, Request, Result, Runtime, Task, failure};
use gen2::planning::Degradation;
use serde::Deserialize;

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Catalog {
    models: Vec<Entry>,
    min_quality: Option<u8>,
    gpu_layers: Option<u32>,
    #[serde(default)]
    fallback: Vec<Fallback>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    id: String,
    path: String,
    quality: Option<u8>,
    sha256: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Fallback {
    Cpu,
    SmallerModel,
    ReduceContext {
        prompt_tokens: u32,
        output_tokens: u32,
    },
}

pub(super) struct Plan {
    pub runtime: Runtime,
    pub request: Request,
    pub policy: DegradationPolicy,
    pub output_limit: Option<u32>,
}

impl Catalog {
    pub fn single(path: String) -> Self {
        Self {
            models: vec![Entry {
                id: "installed".into(),
                path,
                quality: None,
                sha256: None,
            }],
            ..Self::default()
        }
    }

    pub fn parse(json: &str) -> Result<Self> {
        if json.len() > 1_048_576 {
            return Err((INVALID, "catalog exceeds 1 MiB".into()));
        }
        serde_json::from_str(json).map_err(|e| {
            (
                INVALID,
                format!(
                    "invalid catalog at line {}, column {}",
                    e.line(),
                    e.column()
                ),
            )
        })
    }

    pub fn plan(self, budget_mb: u64, context: u32) -> Result<Plan> {
        if budget_mb == 0 || context == 0 {
            return Err((INVALID, "expected positive budget and context".into()));
        }
        if !(1..=256).contains(&self.models.len()) {
            return Err((INVALID, "expected 1 to 256 local models".into()));
        }
        let mut window = None;
        let mut actions = Vec::new();
        for action in self.fallback {
            actions.push(match action {
                Fallback::Cpu => Degradation::Cpu,
                Fallback::SmallerModel => Degradation::SmallerModel,
                Fallback::ReduceContext {
                    prompt_tokens,
                    output_tokens,
                } => {
                    if window.is_some()
                        || prompt_tokens == 0
                        || output_tokens == 0
                        || prompt_tokens
                            .checked_add(output_tokens)
                            .is_none_or(|n| n >= context)
                    {
                        return Err((
                            INVALID,
                            "expected one smaller positive context reservation".into(),
                        ));
                    }
                    window = Some((prompt_tokens, output_tokens));
                    Degradation::ReduceContext
                }
            });
        }
        let mut models = Vec::with_capacity(self.models.len());
        for entry in self.models {
            if entry.path.is_empty() || entry.path.contains('\0') {
                return Err((INVALID, "invalid model path".into()));
            }
            let mut model = if let Some(digest) = entry.sha256 {
                let mut bytes = [0; 32];
                hex::decode_to_slice(digest, &mut bytes)
                    .map_err(|_| (INVALID, "expected a 64-digit SHA-256 digest".into()))?;
                Candidate::verified_local(entry.id, entry.path, bytes).map_err(failure)?
            } else {
                Candidate::local(entry.id, entry.path)
            };
            if let Some(quality) = entry.quality {
                model = model.quality(Task::Assistant, quality);
            }
            models.push(model);
        }
        let runtime = Runtime::builder()
            .catalog(models)
            .execution_history(1)
            .resident_memory_budget_mb(budget_mb)
            .build()
            .map_err(failure)?;
        let mut request = runtime
            .auto()
            .task(Task::Assistant)
            .offline()
            .context(context);
        if let Some(floor) = self.min_quality {
            request = request.min_quality(floor);
        }
        if let Some(layers) = self.gpu_layers {
            request = request.gpu_layers(layers);
        }
        if let Some((prompt, output)) = window {
            request = request.context_window(context, prompt, output);
        }
        Ok(Plan {
            runtime,
            request,
            policy: DegradationPolicy::new(actions),
            output_limit: window.map(|(_, output)| output),
        })
    }
}
