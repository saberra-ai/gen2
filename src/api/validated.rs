//! Opt-in completion checks. Generation still settles the caller's session
//! exactly once. A rejected response retains its message ID, usage and stats.
mod stream;
pub use stream::{PreparedTurn, ValidatedStream};

use super::output::{FinishReason, OutputPart, ToolCall};
use super::{Error, RequestSchema, Response, ToolChoice, ToolSet, Turn};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

#[derive(Clone, PartialEq)]
pub(super) struct SchemaReceipt {
    digest: [u8; 32],
    output_tokens: Option<usize>,
}

fn schema_digest(schema: &Value) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(schema.to_string().as_bytes()).into()
}

impl SchemaReceipt {
    pub(super) fn new(schema: &Value, output_tokens: Option<usize>) -> Self {
        Self {
            digest: schema_digest(schema),
            output_tokens,
        }
    }
}

impl std::fmt::Debug for SchemaReceipt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SchemaReceipt(..)")
    }
}

/// A completed result and its original response. A tool proposal never
/// authorizes or executes a tool.
#[derive(Debug)]
pub struct Validated<T> {
    value: T,
    response: Response,
}

impl<T> Validated<T> {
    /// The typed value or checked proposals, in generation order.
    pub fn value(&self) -> &T {
        &self.value
    }

    /// The generation, including its terminal reason, statistics and session ID.
    pub fn response(&self) -> &Response {
        &self.response
    }

    /// Take ownership of both the value and its generation.
    pub fn into_parts(self) -> (T, Response) {
        (self.value, self.response)
    }

    /// Apply a host rule, retaining the original response on rejection.
    pub fn check(self, accepts: impl FnOnce(&T) -> bool) -> Result<Self, ValidationError> {
        if accepts(&self.value) {
            Ok(self)
        } else {
            Err(rejected(self.response, ValidationFailure::Host))
        }
    }
}

/// Why the terminal response failed a validation check.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub enum ValidationFailure {
    /// Cancellation, length limit, other incomplete finish or wrong output channel.
    Incomplete,
    /// Missing or inconsistent exact-context receipt.
    Context,
    /// No strict JSON grammar was installed or the schema differs from it.
    SchemaMismatch,
    /// The supplied post-generation contract could not be compiled.
    UnsupportedContract,
    /// The visible text is not one complete JSON value.
    Json,
    /// The JSON value violates the frozen schema.
    Schema,
    /// The schema matched but the Rust type rejected the value.
    Deserialize,
    /// A required or named call was absent.
    MissingCall,
    /// An ID was blank, malformed or repeated.
    CallId,
    /// The model proposed an undeclared or disallowed name.
    ToolName,
    /// The arguments were not an object matching the tool's schema.
    Arguments,
    /// The caller's additional rule rejected the result.
    Host,
}

/// Preflight and generation errors have no terminal response. A validation
/// failure after generation always retains the original response.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ValidationError {
    /// The request or backend failed before producing a response.
    #[error(transparent)]
    Generation(#[from] Error),
    /// Invalid or unsupported schema detected before dispatch.
    #[error("unsupported or malformed validation schema")]
    UnsupportedSchema,
    /// The effective definitions or tool choice are ambiguous or invalid.
    #[error("invalid tool definitions or choice")]
    InvalidTools,
    /// A terminal response failed its contract.
    #[error("response validation failed ({reason:?})")]
    Rejected {
        /// The failed check.
        reason: ValidationFailure,
        /// Full original response, including partial output.
        response: Box<Response>,
    },
}

impl ValidationError {
    /// Preserve the cause of a dispatch failure and distinguish a rejected response.
    pub fn failure_kind(&self) -> crate::FailureKind {
        match self {
            Self::Generation(error) => error.failure_kind(),
            Self::UnsupportedSchema | Self::InvalidTools => crate::FailureKind::InvalidRequest,
            Self::Rejected { .. } => crate::FailureKind::ValidationRejected,
        }
    }

    /// The original generation, if one was produced.
    pub fn response(&self) -> Option<&Response> {
        match self {
            Self::Rejected { response, .. } => Some(response),
            _ => None,
        }
    }

    /// The failed terminal check, if any.
    pub fn reason(&self) -> Option<ValidationFailure> {
        match self {
            Self::Rejected { reason, .. } => Some(*reason),
            _ => None,
        }
    }
}

fn rejected(response: Response, reason: ValidationFailure) -> ValidationError {
    ValidationError::Rejected {
        reason,
        response: Box::new(response),
    }
}

// Deny external resolution even if a host enables HTTP or file support
// through Cargo feature unification.
struct LocalOnly;

impl jsonschema::Retrieve for LocalOnly {
    fn retrieve(
        &self,
        _: &jsonschema::Uri<String>,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        Err("external schema resolution disabled".into())
    }
}

fn numeric_domain(domain: &Value) -> bool {
    let types = domain
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_else(|| std::slice::from_ref(domain));
    let numeric = |ty: &Value| matches!(ty.as_str(), Some("integer" | "number"));
    types.iter().any(numeric) && types.iter().all(|ty| numeric(ty) || ty == "null")
}

fn compile(schema: &Value) -> Result<jsonschema::Validator, ValidationError> {
    // Inspect only schema positions. A field named "$ref" or an enum literal
    // containing schema-like keys is data. Bound reference expansion as well
    // as nesting, so a cycle or a branching chain fails before compilation.
    let invalid = || ValidationError::UnsupportedSchema;
    let mut pending = vec![(schema, 0)];
    let mut remaining = 16_384;
    while let Some((node, depth)) = pending.pop() {
        if depth > 64 || remaining == 0 {
            return Err(invalid());
        }
        remaining -= 1;
        if node.is_boolean() {
            continue;
        }
        for (key, value) in node.as_object().ok_or_else(invalid)? {
            match key.as_str() {
                "$schema"
                    if depth == 0 && value == "https://json-schema.org/draft/2020-12/schema" => {}
                "$ref" => {
                    let path = value
                        .as_str()
                        .and_then(|s| s.strip_prefix('#'))
                        .ok_or_else(invalid)?;
                    if !path.starts_with("/$defs/") || path[7..].contains(['/', '%']) {
                        return Err(invalid());
                    }
                    pending.push((schema.pointer(path).ok_or_else(invalid)?, depth + 1));
                }
                "properties" | "$defs" | "patternProperties" => {
                    for item in value.as_object().ok_or_else(invalid)?.values() {
                        pending.push((item, depth + 1));
                    }
                }
                "anyOf" | "allOf" | "prefixItems" => {
                    for item in value.as_array().ok_or_else(invalid)? {
                        pending.push((item, depth + 1));
                    }
                }
                "items" | "additionalProperties" => pending.push((value, depth + 1)),
                // Schemars uses numeric formats as Rust type annotations.
                // The typed deserializer checks range after schema validation.
                "format"
                    if numeric_domain(&node["type"])
                        && matches!(
                            value.as_str(),
                            Some(
                                "int8"
                                    | "int16"
                                    | "int32"
                                    | "int64"
                                    | "int128"
                                    | "uint8"
                                    | "uint16"
                                    | "uint32"
                                    | "uint64"
                                    | "uint128"
                                    | "float"
                                    | "double"
                            )
                        ) => {}
                "type" | "enum" | "const" | "required" | "minItems" | "maxItems"
                | "minProperties" | "maxProperties" | "minLength" | "maxLength" | "pattern"
                | "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum"
                | "multipleOf" | "title" | "description" | "default" | "examples" | "$comment"
                | "readOnly" | "writeOnly" => {}
                _ => return Err(invalid()),
            }
        }
    }
    jsonschema::draft202012::options()
        .with_retriever(LocalOnly)
        .build(schema)
        .map_err(|_| invalid())
}

impl super::Generation<'_> {
    /// Check a single reply against an exact schema with the same completion
    /// requirements as [`Turn::validated_request`]. Set a positive token limit.
    pub fn validated_request<T: JsonSchema + DeserializeOwned>(
        self,
        schema: &RequestSchema<T>,
    ) -> Result<Validated<T>, ValidationError> {
        let (model, mut session, staged) = self.prepare();
        let result = staged.turn(model, &mut session).validated_request(schema);
        model.engine().forget(&session);
        result
    }
}

impl Turn<'_> {
    /// Generate strict JSON for a Rust type. Set a positive explicit
    /// [`Turn::max_tokens`] first. Unlike [`Turn::structured`], this requires
    /// native grammar and exact context enforcement, with no prompt fallback.
    ///
    /// Enable the `validation` and `backend-llamacpp` Cargo features.
    ///
    /// ```no_run
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// #[derive(serde::Deserialize, gen2::schemars::JsonSchema)]
    /// struct Summary { title: String }
    /// let model = gen2::load("model.gguf")?;
    /// let mut session = gen2::Session::new();
    /// let summary = model.turn(&mut session)
    ///     .user("Give this a title: The train leaves at noon.")
    ///     .max_tokens(96)
    ///     .validated_json::<Summary>()?
    ///     .check(|s| !s.title.trim().is_empty())?;
    /// println!("{}", summary.value().title);
    /// # Ok(())
    /// # }
    /// ```
    pub fn validated_json<T: JsonSchema + DeserializeOwned>(
        self,
    ) -> Result<Validated<T>, ValidationError> {
        self.prepare_json()?.run()
    }

    /// Validate the exact request schema before dispatch and again against
    /// the completed value. Uses [`Turn::request_schema`] and [`Turn::full_context`].
    /// The local subset accepts draft 2020-12 primitives, enums, constants,
    /// bounds, patterns, arrays, objects, anyOf/allOf and acyclic references
    /// to root $defs entries. Unsupported keywords are refused.
    pub fn validated_request<T: JsonSchema + DeserializeOwned>(
        self,
        schema: &RequestSchema<T>,
    ) -> Result<Validated<T>, ValidationError> {
        self.prepare_request(schema)?.run()
    }

    /// Preflight the effective tool choice and argument schemas, then check
    /// every assembled call. Auto and None can return an empty list for a
    /// completed text answer. The caller owns authorization and execution.
    pub fn validated_tools(self) -> Result<Validated<Vec<ToolCall>>, ValidationError> {
        self.prepare_tools()?.run()
    }
}

impl Response {
    /// Check a finished response (including a stream's final response) against
    /// the original schema and the exact-context receipt. For preflight
    /// and enforced generation under this schema use [`Turn::validated_request`].
    pub fn validate_request<T: JsonSchema + DeserializeOwned>(
        self,
        schema: &RequestSchema<T>,
    ) -> Result<Validated<T>, ValidationError> {
        let Ok(validator) = compile(schema.as_json()) else {
            return Err(rejected(self, ValidationFailure::UnsupportedContract));
        };
        validate_json(self, schema_digest(schema.as_json()), &validator)
    }

    /// Validate the assembled proposals from a completed stream against
    /// the definitions and choice supplied by the host. For automatic
    /// capture of the effective declarations use [`Turn::validated_tools`].
    pub fn validate_tools(
        self,
        tools: &ToolSet,
        choice: &ToolChoice,
    ) -> Result<Validated<Vec<ToolCall>>, ValidationError> {
        let Ok(contract) = ToolContract::new(tools, choice) else {
            return Err(rejected(self, ValidationFailure::UnsupportedContract));
        };
        contract.validate(self)
    }
}

fn validate_json<T: DeserializeOwned>(
    response: Response,
    digest: [u8; 32],
    validator: &jsonschema::Validator,
) -> Result<Validated<T>, ValidationError> {
    if response.finish_reason != FinishReason::Stop
        || response
            .message
            .content
            .iter()
            .any(|part| !matches!(part, OutputPart::Text(_)))
    {
        return Err(rejected(response, ValidationFailure::Incomplete));
    }
    let usage = response.stats.usage();
    if !response.stats.request_context().is_some_and(|ctx| {
        ctx.prompt_tokens == usage.prompt_tokens
            && usage.completion_tokens > 0
            && usage.completion_tokens < ctx.output_tokens
            && ctx
                .prompt_tokens
                .checked_add(ctx.output_tokens)
                .is_some_and(|n| n <= ctx.capacity_tokens)
    }) {
        return Err(rejected(response, ValidationFailure::Context));
    }
    let output_tokens = response
        .stats
        .request_context()
        .map(|ctx| ctx.output_tokens as usize);
    if response.schema_receipt.as_ref()
        != Some(&SchemaReceipt {
            digest,
            output_tokens,
        })
    {
        return Err(rejected(response, ValidationFailure::SchemaMismatch));
    }
    let text = response.text();
    let Ok(json) = crate::types::unique_json(&text) else {
        return Err(rejected(response, ValidationFailure::Json));
    };
    if !validator.is_valid(&json) {
        return Err(rejected(response, ValidationFailure::Schema));
    }
    let Ok(value) = serde_json::from_str(&text) else {
        return Err(rejected(response, ValidationFailure::Deserialize));
    };
    Ok(Validated { value, response })
}

struct ToolContract {
    allowed: HashMap<String, jsonschema::Validator>,
    required: bool,
}

impl ToolContract {
    fn new(tools: &ToolSet, choice: &ToolChoice) -> Result<Self, ValidationError> {
        let mut allowed = HashMap::new();
        for tool in tools.iter() {
            if matches!(choice, ToolChoice::None)
                || matches!(choice, ToolChoice::Tool(name) if name != &tool.name)
            {
                continue;
            }
            if tool.name.trim().is_empty() || allowed.contains_key(&tool.name) {
                return Err(ValidationError::InvalidTools);
            }
            allowed.insert(tool.name.clone(), compile(&tool.input_schema)?);
        }
        let required = matches!(choice, ToolChoice::Required | ToolChoice::Tool(_));
        if required && allowed.is_empty() {
            return Err(ValidationError::InvalidTools);
        }
        Ok(Self { allowed, required })
    }

    fn validate(self, response: Response) -> Result<Validated<Vec<ToolCall>>, ValidationError> {
        let calls = response.tool_calls();
        if calls.is_empty() && response.finish_reason == FinishReason::Stop {
            if self.required {
                return Err(rejected(response, ValidationFailure::MissingCall));
            }
        } else if calls.is_empty() || response.finish_reason != FinishReason::ToolCall {
            return Err(rejected(response, ValidationFailure::Incomplete));
        }
        let mut ids = HashSet::new();
        for call in &calls {
            let id = call.id().as_str();
            if id.is_empty()
                || id.chars().any(|c| c.is_whitespace() || c.is_control())
                || !ids.insert(id)
            {
                return Err(rejected(response, ValidationFailure::CallId));
            }
            let Some(validator) = self.allowed.get(call.name()) else {
                return Err(rejected(response, ValidationFailure::ToolName));
            };
            if !call.arguments().is_object() || !validator.is_valid(call.arguments()) {
                return Err(rejected(response, ValidationFailure::Arguments));
            }
        }
        Ok(Validated {
            value: calls.into_iter().cloned().collect(),
            response,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::output::{AssistantMessage, GenerationStats};
    use crate::test_support::{Script, Step};
    use crate::types::{ExecutionStats, RequestContext};
    use crate::{Runtime, Session, ToolDefinition};
    use serde_json::json;

    fn reply(text: &str, finish: FinishReason, schema: &Value) -> Response {
        let mut response = Response::assembled(
            AssistantMessage {
                content: vec![OutputPart::Text(text.into())],
            },
            finish,
            GenerationStats::from_reported(Some(ExecutionStats {
                request_context: Some(RequestContext {
                    prompt_tokens: 8,
                    output_tokens: 8,
                    capacity_tokens: 16,
                }),
                prompt_tokens: 8,
                decode_tokens: 3,
                ..Default::default()
            })),
            None,
        );
        response.schema_receipt = Some(SchemaReceipt::new(schema, Some(8)));
        response
    }

    #[test]
    fn strict_completion_checks_terminal_receipt_parse_schema_and_deserialization() {
        let schema = RequestSchema::<String>::new()
            .unwrap()
            .string_enum_at("", ["café"])
            .unwrap();
        let valid = r#""caf\u00e9""#;
        let ok = reply(valid, FinishReason::Stop, schema.as_json())
            .validate_request(&schema)
            .unwrap();
        assert_eq!(ok.value(), "café");
        for (text, finish, reason) in [
            (
                valid,
                FinishReason::Cancelled,
                ValidationFailure::Incomplete,
            ),
            (valid, FinishReason::Length, ValidationFailure::Incomplete),
            (valid, FinishReason::Error, ValidationFailure::Incomplete),
            ("null 42", FinishReason::Stop, ValidationFailure::Json),
            ("\"broken", FinishReason::Stop, ValidationFailure::Json),
            (
                "\"yesterday\"",
                FinishReason::Stop,
                ValidationFailure::Schema,
            ),
        ] {
            let response = reply(text, finish, schema.as_json());
            let err = response.clone().validate_request(&schema).unwrap_err();
            assert_eq!(err.reason(), Some(reason));
            assert_eq!(err.response(), Some(&response));
        }
        let mut response = reply(valid, FinishReason::Stop, schema.as_json());
        response.stats = GenerationStats::default();
        assert_eq!(
            response.validate_request(&schema).unwrap_err().reason(),
            Some(ValidationFailure::Context)
        );

        let mut forged = reply(valid, FinishReason::Stop, schema.as_json());
        forged.schema_receipt = None;
        assert_eq!(
            forged.validate_request(&schema).unwrap_err().reason(),
            Some(ValidationFailure::SchemaMismatch)
        );
        let integer = json!({"type":"integer"});
        let validator = compile(&integer).unwrap();
        let err = validate_json::<u8>(
            reply("256", FinishReason::Stop, &integer),
            schema_digest(&integer),
            &validator,
        )
        .unwrap_err();
        assert_eq!(err.reason(), Some(ValidationFailure::Deserialize));
    }

    #[test]
    fn optional_numeric_annotations_are_valid_only_on_numeric_domains() {
        let optional = RequestSchema::<Option<u32>>::new().unwrap();
        let validator = compile(optional.as_json()).unwrap();
        assert!(validator.is_valid(&json!(null)));
        assert!(validator.is_valid(&json!(4)));
        assert!(!validator.is_valid(&json!("4")));
        assert!(compile(&json!({"type":["integer","string"],"format":"uint32"})).is_err());
    }

    #[test]
    fn contracts_reject_unknown_keywords_unsupported_references_and_malformed_bounds() {
        for item in [
            json!({"properties":{"id":{"constraInt":"unknown"}}}),
            json!({"type":"string","format":"custom"}),
            json!({"$defs":{"x":{"$ref":"#/$defs/x"}},"$ref":"#/$defs/x"}),
            json!({"$ref":"file:///local.json"}),
            json!({"$schema":"https://invalid.example/s"}),
            json!({"type":"string","minLength":-1}),
            json!({"items":{"uniqueItems":true}}),
        ] {
            assert!(compile(&item).is_err(), "{item}");
        }
        let contract = compile(&json!({
            "properties":{"$ref":{"$ref":"#/$defs/Id"}},
            "$defs":{"Id":{"type":"string","minLength":2}},
            "required":["$ref"]
        }))
        .unwrap();
        assert!(contract.is_valid(&json!({"$ref":"ok"})));
        assert!(!contract.is_valid(&json!({"$ref":"x"})));
    }

    fn tools() -> ToolSet {
        ToolSet::new()
            .with(ToolDefinition::new("read").schema(json!({
                "type":"object", "properties":{"id":{"enum":["café"]}},
                "required":["id"], "additionalProperties":false
            })))
            .with(ToolDefinition::new("other"))
    }

    #[test]
    fn split_unicode_call_is_assembled_once_and_validated_after_stream_finish() {
        use crate::backend::common::tool_calls::{ParserOutput, ToolCallParser};
        let mut parser = ToolCallParser::default();
        let raw = r#"<tool_call>{"name":"read","arguments":{"id":"caf\u00e9"}}</tool_call>"#;
        let mut steps = Vec::new();
        for byte in raw.as_bytes().chunks(1) {
            for output in parser.push(std::str::from_utf8(byte).unwrap()) {
                if let ParserOutput::ToolCall(call) = output {
                    steps.push(Step::Emit(crate::generation::TokenEvent::ToolCall(call)));
                }
            }
        }
        assert!(parser.flush().is_empty());
        assert_eq!(steps.len(), 1);
        steps.push(Step::eos());
        let model = Runtime::scripted(Script::new().program(steps));
        let mut session = Session::new();
        let choice = ToolChoice::named("read");
        let mut stream = model
            .turn(&mut session)
            .user("read")
            .tools_override(tools())
            .tool_choice(choice.clone())
            .stream()
            .unwrap();
        let deltas = stream
            .by_ref()
            .filter(|e| matches!(e, Ok(crate::Event::ToolCallArgumentsDelta { .. })))
            .count();
        assert_eq!(deltas, 1);
        let checked = stream
            .finish()
            .unwrap()
            .validate_tools(&tools(), &choice)
            .unwrap();
        assert_eq!(checked.value().len(), 1);
        assert_eq!(checked.value()[0].arguments()["id"], "café");
        assert_eq!(checked.response().finish_reason, FinishReason::ToolCall);
    }

    #[test]
    fn checks_every_proposal_in_the_effective_choice() {
        use crate::generation::{TokenEvent, ToolCall as RawCall};
        let valid = r#"{"id":"café"}"#;
        let call = |id: &str| {
            Step::Emit(TokenEvent::ToolCall(RawCall {
                id: Some(id.into()),
                name: "read".into(),
                arguments: valid.into(),
            }))
        };
        for (steps, reason) in [
            (
                vec![Step::tool_call("other", "{}")],
                ValidationFailure::ToolName,
            ),
            (
                vec![Step::tool_call("read", "{")],
                ValidationFailure::Arguments,
            ),
            (
                vec![call("a"), Step::tool_call("read", r#"{"id":"stale"}"#)],
                ValidationFailure::Arguments,
            ),
            (vec![call("dup"), call("dup")], ValidationFailure::CallId),
            (vec![call(" ")], ValidationFailure::CallId),
        ] {
            let model =
                Runtime::scripted(Script::new().program(steps.into_iter().chain([Step::eos()])));
            let mut session = Session::new();
            let err = model
                .turn(&mut session)
                .user("read")
                .tools_override(tools())
                .tool_choice(ToolChoice::named("read"))
                .validated_tools()
                .unwrap_err();
            assert_eq!(err.reason(), Some(reason), "{err:?}");
            assert_eq!(
                err.response().unwrap().finish_reason,
                FinishReason::ToolCall
            );
        }
        let model = Runtime::scripted(Script::new().program([call("a"), call("b"), Step::eos()]));
        let mut session = Session::new();
        session.set_tools(tools());
        let proposals = model
            .turn(&mut session)
            .user("read")
            .tool_choice(ToolChoice::Required)
            .validated_tools()
            .unwrap();
        assert_eq!(proposals.value().len(), 2);
    }

    #[test]
    fn failed_prepared_generation_cannot_validate_or_reinsert_an_evicted_report() {
        use crate::planning::{Outcome, ValidationOutcome};
        let rt = Runtime::builder().execution_history(1).build().unwrap();
        let model = rt.scripted_in(
            Script::new().program([
                Step::tool_call("read", r#"{"id":"café"}"#),
                Step::FailWith(|| crate::engine::ExecError::Coded {
                    code: "strict_grammar_mask_failed".into(),
                    message: "not part of the report".into(),
                }),
            ]),
            512,
        );
        let mut chat = Session::new();
        let turn = model.turn(&mut chat).user("read").tools_override(tools());
        let id = turn.request_id().unwrap();
        let error = turn
            .prepare_tools()
            .unwrap()
            .stream()
            .unwrap()
            .finish()
            .unwrap_err();
        assert!(matches!(error, ValidationError::Generation(_)));
        let analysis = rt.explain_analyze(id).unwrap();
        assert_eq!(analysis.report.outcome, Outcome::Failed);
        assert_eq!(
            analysis.validation.unwrap().outcome,
            ValidationOutcome::Skipped
        );
        assert!(!analysis.to_string().contains("not part of the report"));

        let other = rt.scripted_in(Script::new().say(["hello"]), 512);
        let mut a = Session::new();
        let mut b = Session::new();
        let turn = other.turn(&mut a).user("first");
        let first = turn.request_id().unwrap();
        let mut pending = turn.prepare_tools().unwrap().stream().unwrap();
        for event in pending.by_ref() {
            event.unwrap();
        }
        let next = other.turn(&mut b).user("second").run().unwrap();
        let last = next.execution_report().unwrap().request_id;
        assert!(rt.explain_analyze(first).is_none());
        pending.finish().unwrap();
        assert!(rt.explain_analyze(first).is_none());
        assert!(rt.explain_analyze(last).unwrap().validation.is_none());
        assert_eq!(rt.execution_reports().len(), 1);
    }

    #[test]
    fn grammar_failures_cannot_become_valid_proposals() {
        for failure in [
            Step::FailWith(|| crate::engine::ExecError::Coded {
                code: "strict_grammar_construction_failed".into(),
                message: "construction".into(),
            }),
            Step::FailWith(|| crate::engine::ExecError::Coded {
                code: "strict_grammar_mask_failed".into(),
                message: "masking".into(),
            }),
        ] {
            let model = Runtime::scripted(
                Script::new().program([Step::tool_call("read", r#"{"id":"café"}"#), failure]),
            );
            let mut session = Session::new();
            let err = model
                .turn(&mut session)
                .user("read")
                .tools_override(tools())
                .validated_tools()
                .unwrap_err();
            assert!(matches!(
                err,
                ValidationError::Generation(Error::Generation { .. })
            ));
        }
    }
}
