use super::{ToolContract, Validated, ValidationError, compile, schema_digest, validate_json};
use crate::{
    Event, EventStream, RequestSchema, Response, Turn,
    event::Canceller,
    output::ToolCall,
    planning::{TurnPlan, ValidationKind, ValidationOutcome, ValidationTrace},
};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use std::{sync::Arc, time::Instant};

type Result<T> = std::result::Result<T, ValidationError>;

/// An immutable turn with its output contract compiled before dispatch.
#[must_use]
pub struct PreparedTurn<'a, T> {
    turn: Turn<'a>,
    contract: Contract<T>,
}

/// Events are provisional. Only consuming the stream with `finish` checks
/// the complete response. Dropping the stream skips that check.
#[must_use]
pub struct ValidatedStream<S, T> {
    stream: S,
    contract: Contract<T>,
}

struct Contract<T> {
    check: Box<dyn FnOnce(Response) -> Result<Validated<T>> + Send>,
    trace: Trace,
}

struct Trace(Option<Arc<ValidationTrace>>);

impl Drop for Trace {
    fn drop(&mut self) {
        if let Some(trace) = self.0.take() {
            trace.finish(ValidationOutcome::Skipped, None);
        }
    }
}

impl<T> Contract<T> {
    fn finish(mut self, response: Response) -> Result<Validated<T>> {
        let Some(trace) = self.trace.0.as_ref() else {
            return (self.check)(response);
        };
        let start = Instant::now();
        let result = (self.check)(response);
        let outcome = match &result {
            Ok(_) => ValidationOutcome::Accepted,
            Err(ValidationError::Rejected { reason, .. }) => ValidationOutcome::Rejected(*reason),
            Err(_) => ValidationOutcome::Skipped,
        };
        trace.finish(outcome, Some(start.elapsed()));
        self.trace.0.take();
        result
    }
}

impl<'a> Turn<'a> {
    /// Compile a strict JSON contract. Set a positive token limit first.
    pub fn prepare_json<T: JsonSchema + DeserializeOwned>(self) -> Result<PreparedTurn<'a, T>> {
        let start = Instant::now();
        let schema = RequestSchema::<T>::new().map_err(|_| ValidationError::UnsupportedSchema)?;
        self.prepare_schema(&schema, start)
    }

    /// Freeze the supplied domain and require exact context for this turn.
    /// The schema can be dropped immediately after preparation.
    ///
    /// ```no_run
    /// # fn run(model: &gen2::Model, chat: &mut gen2::Session) -> Result<(), Box<dyn std::error::Error>> {
    /// use gen2::{Event, RequestSchema};
    /// let choices = RequestSchema::<String>::new()?.string_enum_at("", ["yes", "no"])?;
    /// let mut stream = model.turn(chat)
    ///     .user("Is the train on time?")
    ///     .max_tokens(32)
    ///     .prepare_request(&choices)?
    ///     .stream()?;
    /// for event in stream.by_ref() {
    ///     if let Event::TextDelta(text) = event? {
    ///         print!("{text}");
    ///     }
    /// }
    /// let answer = stream.finish()?;
    /// assert!(matches!(answer.value().as_str(), "yes" | "no"));
    /// # Ok(())
    /// # }
    /// ```
    pub fn prepare_request<T: JsonSchema + DeserializeOwned>(
        self,
        schema: &RequestSchema<T>,
    ) -> Result<PreparedTurn<'a, T>> {
        self.prepare_schema(schema, Instant::now())
    }

    fn prepare_schema<T: JsonSchema + DeserializeOwned>(
        self,
        schema: &RequestSchema<T>,
        start: Instant,
    ) -> Result<PreparedTurn<'a, T>> {
        let validator = compile(schema.as_json())?;
        let digest = schema_digest(schema.as_json());
        let turn = self.request_schema(schema)?.full_context();
        Ok(turn.prepared(ValidationKind::Json, start, move |response| {
            validate_json(response, digest, &validator)
        }))
    }

    /// Freeze the effective tools and choice. Proposals still need host authorization.
    pub fn prepare_tools(self) -> Result<PreparedTurn<'a, Vec<ToolCall>>> {
        let start = Instant::now();
        let (tools, choice) = self.tool_contract();
        let contract = ToolContract::new(tools, choice)?;
        Ok(
            self.prepared(ValidationKind::Tools, start, move |response| {
                contract.validate(response)
            }),
        )
    }

    fn prepared<T>(
        self,
        kind: ValidationKind,
        start: Instant,
        check: impl FnOnce(Response) -> Result<Validated<T>> + Send + 'static,
    ) -> PreparedTurn<'a, T> {
        let trace = self.validation_clock().map(|clock| {
            clock
                .validation
                .get_or_init(|| Arc::new(ValidationTrace::new(kind, start.elapsed())))
                .clone()
        });
        PreparedTurn {
            turn: self,
            contract: Contract {
                check: Box::new(check),
                trace: Trace(trace),
            },
        }
    }
}

impl<'a, T> PreparedTurn<'a, T> {
    pub fn explain(&self) -> TurnPlan {
        self.turn.explain()
    }

    pub fn canceller(&self) -> Canceller {
        self.turn.canceller()
    }

    pub fn run(self) -> Result<Validated<T>> {
        self.stream()?.finish()
    }

    pub fn stream(self) -> Result<ValidatedStream<EventStream<'a>, T>> {
        Ok(ValidatedStream {
            stream: self.turn.stream()?,
            contract: self.contract,
        })
    }
}

fn provisional(event: crate::Result<Event>) -> Option<crate::Result<Event>> {
    match event {
        Ok(Event::Finished(_)) => None,
        other => Some(other),
    }
}

impl<T> Iterator for ValidatedStream<EventStream<'_>, T> {
    type Item = crate::Result<Event>;

    fn next(&mut self) -> Option<Self::Item> {
        self.stream.next().and_then(provisional)
    }
}

impl<T> std::iter::FusedIterator for ValidatedStream<EventStream<'_>, T> {}

impl<T> ValidatedStream<EventStream<'_>, T> {
    pub fn canceller(&self) -> Canceller {
        self.stream.canceller()
    }

    pub fn finish(self) -> Result<Validated<T>> {
        self.contract.finish(self.stream.finish()?)
    }
}

#[cfg(feature = "tokio")]
mod asynchronous {
    use super::*;
    use crate::AsyncEventStream;
    use futures::Stream;
    use std::{
        pin::Pin,
        task::{Context, Poll},
    };

    impl<'a, T: Send + 'static> PreparedTurn<'a, T> {
        pub async fn run_async(self) -> Result<Validated<T>> {
            self.stream_async().await?.finish().await
        }

        pub async fn stream_async(self) -> Result<ValidatedStream<AsyncEventStream<'a>, T>> {
            Ok(ValidatedStream {
                stream: self.turn.stream_async().await?,
                contract: self.contract,
            })
        }
    }

    impl<T> Stream for ValidatedStream<AsyncEventStream<'_>, T> {
        type Item = crate::Result<Event>;

        fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Pin::new(&mut self.get_mut().stream)
                .poll_next(cx)
                .map(|event| event.and_then(provisional))
        }
    }

    impl<T> futures::stream::FusedStream for ValidatedStream<AsyncEventStream<'_>, T> {
        fn is_terminated(&self) -> bool {
            self.stream.is_terminated()
        }
    }

    impl<T: Send + 'static> ValidatedStream<AsyncEventStream<'_>, T> {
        pub fn canceller(&self) -> Canceller {
            self.stream.canceller()
        }

        pub async fn finish(self) -> Result<Validated<T>> {
            let response = self.stream.finish().await?;
            tokio::task::spawn_blocking(move || self.contract.finish(response))
                .await
                .map_err(|_| {
                    crate::Error::generation(
                        "validation_worker".into(),
                        "validation worker stopped".into(),
                    )
                })?
        }
    }
}
