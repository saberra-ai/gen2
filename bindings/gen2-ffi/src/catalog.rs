use super::{Candidate, DegradationPolicy, Request, Result, Runtime, Task, invalid};
use gen2::planning::{Costs, Degradation, PrefillPolicy};
use serde::{Deserialize, Deserializer};
use std::time::Duration;

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Catalog {
    #[serde(default, deserialize_with = "present")]
    version: Option<u32>,
    models: Vec<Entry>,
    #[serde(default, deserialize_with = "present")]
    index: Option<Index>,
    #[serde(default, deserialize_with = "present")]
    workload_id: Option<String>,
    min_quality: Option<u8>,
    gpu_layers: Option<u32>,
    #[serde(default, deserialize_with = "prefill_policy")]
    prefill_policy: PrefillPolicy,
    #[serde(default)]
    fallback: Vec<Fallback>,
    #[serde(default, deserialize_with = "present")]
    expected_output_tokens: Option<u32>,
    #[serde(default, deserialize_with = "present")]
    first_visible_target_ms: Option<u64>,
    #[serde(default, deserialize_with = "present")]
    completion_target_ms: Option<u64>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Index {
    Local { directory: String, sha256: String },
}

fn digest(value: &str) -> Result<[u8; 32]> {
    let mut bytes = [0; 32];
    hex::decode_to_slice(value, &mut bytes)
        .map_err(|_| invalid("expected a 64-digit SHA-256 digest"))?;
    Ok(bytes)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    id: String,
    path: String,
    #[serde(default, deserialize_with = "present")]
    quality: Option<Option<u8>>,
    #[serde(default, deserialize_with = "present")]
    workloads: Option<Vec<Workload>>,
    sha256: Option<String>,
    #[serde(default, deserialize_with = "present")]
    quality_by_context: Option<Vec<ContextScore>>,
    #[serde(default, deserialize_with = "present")]
    cold_costs: Option<ColdCosts>,
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Workload {
    Approval {
        workload_id: String,
        quality_by_context: Vec<ContextScore>,
        #[serde(default, deserialize_with = "present")]
        cold_costs: Option<ColdCosts>,
    },
}

fn prefill_policy<'de, D: Deserializer<'de>>(
    input: D,
) -> std::result::Result<PrefillPolicy, D::Error> {
    match String::deserialize(input)?.as_str() {
        "responsive" => Ok(PrefillPolicy::Responsive),
        "first_text" => Ok(PrefillPolicy::FirstText),
        "interruptible" => Ok(PrefillPolicy::Interruptible),
        "graph_checkpoints" => Ok(PrefillPolicy::GraphCheckpoints),
        _ => Err(serde::de::Error::custom("invalid prefill policy")),
    }
}

fn workload(value: &str) -> Result<Task> {
    let id = value
        .parse()
        .map_err(|_| invalid("invalid workload UUID"))?;
    let task = Task::Workload(id);
    if id.is_nil() {
        return Err(invalid("nil workload UUID"));
    }
    Ok(task)
}

fn with_scores(
    model: Candidate,
    task: Task,
    rows: Vec<ContextScore>,
    has_task_costs: bool,
) -> Result<Candidate> {
    let scores = rows
        .iter()
        .map(|ContextScore::Row { context, score, .. }| (*context, *score));
    let model = model
        .quality_by_context(task, scores)
        .map_err(|_| invalid("invalid quality_by_context"))?;
    let mut costs = Vec::new();
    for ContextScore::Row {
        context,
        cold_costs,
        ..
    } in rows
    {
        if let Some(cost) = cold_costs {
            costs.push((context, Some(cost.into()), None));
        }
    }
    if costs.is_empty() {
        return Ok(model);
    }
    if has_task_costs {
        return Err(invalid("conflicting cold_costs fields"));
    }
    model
        .task_costs_by_context(task, costs)
        .map_err(|_| invalid("invalid context cold_costs"))
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum ColdCosts {
    Estimate {
        first_visible_us: u64,
        per_token_us: u64,
        #[serde(default, deserialize_with = "present")]
        energy_microjoules: Option<u64>,
    },
}

impl From<ColdCosts> for Costs {
    fn from(value: ColdCosts) -> Self {
        let ColdCosts::Estimate {
            first_visible_us,
            per_token_us,
            energy_microjoules,
        } = value;
        Self {
            first_visible: Duration::from_micros(first_visible_us),
            per_token: Duration::from_micros(per_token_us),
            energy_microjoules,
        }
    }
}

// Legacy catalogs can set quality to null. It still counts as a supplied field.
fn present<'de, D, T>(input: D) -> std::result::Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(input).map(Some)
}

// An untagged struct variant accepts objects only. A struct also accepts [2048, 90].
#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum ContextScore {
    Row {
        context: u32,
        score: u8,
        #[serde(default, deserialize_with = "present")]
        cold_costs: Option<ColdCosts>,
    },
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
                workloads: None,
                quality_by_context: None,
                cold_costs: None,
                sha256: None,
            }],
            ..Self::default()
        }
    }

    pub fn parse(json: &str) -> Result<Self> {
        if json.len() > 1_048_576 {
            return Err(invalid("catalog exceeds 1 MiB"));
        }
        let catalog: Self = serde_json::from_str(json).map_err(|e| {
            invalid(format!(
                "invalid catalog at line {}, column {}",
                e.line(),
                e.column()
            ))
        })?;
        if catalog.version.is_some_and(|v| v != super::SCHEMA_VERSION) {
            return Err(invalid("unsupported catalog version"));
        }
        Ok(catalog)
    }

    pub fn plan(self, budget_mb: u64, context: u32) -> Result<Plan> {
        if budget_mb == 0 || context == 0 {
            return Err(invalid("expected positive budget and context"));
        }
        if !(1..=256).contains(&self.models.len()) {
            return Err(invalid("expected 1 to 256 local models"));
        }
        let task = self
            .workload_id
            .as_deref()
            .map(workload)
            .transpose()?
            .unwrap_or(Task::Assistant);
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
                        return Err(invalid("expected one smaller positive context reservation"));
                    }
                    window = Some((prompt_tokens, output_tokens));
                    Degradation::ReduceContext
                }
            });
        }
        let index = if let Some(Index::Local { directory, sha256 }) = self.index {
            if directory.is_empty()
                || directory.contains('\0')
                || self.models.iter().any(|m| m.sha256.is_none())
            {
                return Err(invalid(
                    "an index needs a directory and approved digests for every model",
                ));
            }
            Some(gen2::planning::CatalogIndex::open(
                directory,
                digest(&sha256)?,
            )?)
        } else {
            None
        };
        let mut models = Vec::with_capacity(self.models.len());
        for entry in self.models {
            if entry.path.is_empty() || entry.path.contains('\0') {
                return Err(invalid("invalid model path"));
            }
            let model = match (&index, entry.sha256) {
                (Some(index), Some(pin)) => index.candidate(entry.id, entry.path, digest(&pin)?)?,
                (None, Some(pin)) => {
                    Candidate::verified_local(entry.id, entry.path, digest(&pin)?)?
                }
                (_, None) => Candidate::local(entry.id, entry.path),
            };
            let model = match (entry.quality, entry.quality_by_context) {
                (Some(_), Some(_)) => return Err(invalid("conflicting quality fields")),
                (None, Some(rows)) => {
                    with_scores(model, Task::Assistant, rows, entry.cold_costs.is_some())?
                }
                (Some(Some(score)), None) => model.quality(Task::Assistant, score),
                _ => model,
            };
            let mut model = match entry.cold_costs {
                Some(costs) => model.cold_costs(costs.into()),
                None => model,
            };
            if let Some(approvals) = entry.workloads {
                if !(1..=32).contains(&approvals.len()) {
                    return Err(invalid("expected 1 to 32 workload approvals"));
                }
                let mut seen = std::collections::BTreeSet::new();
                for Workload::Approval {
                    workload_id,
                    quality_by_context,
                    cold_costs,
                } in approvals
                {
                    let approved = workload(&workload_id)?;
                    if !seen.insert(approved) {
                        return Err(invalid("duplicate workload UUID"));
                    }
                    model = with_scores(model, approved, quality_by_context, cold_costs.is_some())?;
                    if let Some(costs) = cold_costs {
                        model = model.task_costs(approved, Some(costs.into()), None);
                    }
                }
            }
            models.push(model);
        }
        let builder = Runtime::builder();
        #[cfg(all(target_os = "android", feature = "android-compact"))]
        let builder = {
            let mut settings = gen2::advanced::generation::Settings::default();
            settings.system.batch_size = Some(128);
            settings.system.threads = Some(4);
            settings.system.threads_batch = Some(4);
            builder.settings(settings).max_active_sessions(1)
        };
        let runtime = builder
            .catalog(models)
            .execution_history(1)
            .prefill_policy(self.prefill_policy)
            .resident_memory_budget_mb(budget_mb)
            .build()?;
        let mut request = runtime.auto().task(task).offline().context(context);
        if let Some(floor) = self.min_quality {
            request = request.min_quality(floor);
        }
        if let Some(layers) = self.gpu_layers {
            request = request.gpu_layers(layers);
        }
        if let Some((prompt, output)) = window {
            request = request.context_window(context, prompt, output);
        }
        if let Some(tokens) = self.expected_output_tokens {
            request = request.expected_output_tokens(tokens);
        }
        if let Some(ms) = self.first_visible_target_ms {
            request = request.first_visible_target(Duration::from_millis(ms));
        }
        if let Some(ms) = self.completion_target_ms {
            request = request.completion_target(Duration::from_millis(ms));
        }
        Ok(Plan {
            runtime,
            request,
            policy: DegradationPolicy::new(actions),
            output_limit: window.map(|(_, output)| output),
        })
    }
}
