use serde::Serialize;
use std::{sync::OnceLock, time::Duration};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum ValidationKind {
    Json,
    Tools,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum ValidationOutcome {
    Pending,
    Skipped,
    Accepted,
    Rejected(crate::ValidationFailure),
}

/// The contract attached before dispatch. Later checks on a response or host
/// decisions about a proposal never rewrite this record.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct ValidationReport {
    pub kind: ValidationKind,
    pub outcome: ValidationOutcome,
    pub prepare_us: u64,
    pub check_us: Option<u64>,
}

#[derive(Debug)]
pub(crate) struct ValidationTrace {
    initial: ValidationReport,
    terminal: OnceLock<ValidationReport>,
}

fn micros(duration: Duration) -> u64 {
    duration.as_micros().try_into().unwrap_or(u64::MAX)
}

impl ValidationTrace {
    pub(crate) fn new(kind: ValidationKind, prepare: Duration) -> Self {
        Self {
            initial: ValidationReport {
                kind,
                prepare_us: micros(prepare),
                check_us: None,
                outcome: ValidationOutcome::Pending,
            },
            terminal: OnceLock::new(),
        }
    }

    pub(crate) fn finish(&self, outcome: ValidationOutcome, elapsed: Option<Duration>) {
        let _ = self.terminal.set(ValidationReport {
            outcome,
            check_us: elapsed.map(micros),
            ..self.initial
        });
    }

    pub(crate) fn snapshot(&self) -> ValidationReport {
        self.terminal.get().copied().unwrap_or(self.initial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Runtime, Session,
        planning::{Measurement, Outcome},
        test_support::Script,
    };

    #[test]
    fn validated_json_measurements_require_acceptance_and_account_for_each_interval_once() {
        let rt = Runtime::builder().execution_history(1).build().unwrap();
        let model = rt.scripted_in(Script::new().say(["two", " tokens"]), 512);
        let mut session = Session::new();
        let turn = model.turn(&mut session).user("test");
        let id = turn.request_id().unwrap();
        turn.run().unwrap();
        let mut analysis = rt.explain_analyze(id).unwrap();
        let measure = |a: &_| Measurement::validated_json(a, true, 100, 123, Some(75));
        assert_eq!(measure(&analysis), None);
        let report = &mut analysis.report;
        report.first_visible_us = Some(24);
        report.queue_delay_us = Some(4);
        report.elapsed_us = 80;
        report.text_events = 2;
        report.completion_tokens = Some(2);
        let accepted = ValidationReport {
            kind: ValidationKind::Json,
            prepare_us: 7,
            outcome: ValidationOutcome::Accepted,
            check_us: Some(9),
        };
        analysis.validation = Some(accepted);
        let Some(Measurement::Success(sample)) = measure(&analysis) else {
            panic!("missing strict sample")
        };
        assert_eq!(sample.setup_us, 107);
        assert_eq!(sample.queue_us, 4);
        assert_eq!(sample.first_visible_us, 20);
        assert_eq!(sample.remaining_decode_us, 56);
        assert_eq!(sample.validation_us, 9);
        assert_eq!(sample.decode_intervals, 1);
        assert_eq!(sample.energy_microjoules, Some(75));
        assert_eq!(
            Measurement::validated_json(&analysis, false, 0, 0, None),
            Some(Measurement::Failed)
        );
        assert_eq!(
            Measurement::validated_json(&analysis, true, u64::MAX, 0, None),
            None
        );
        for outcome in [ValidationOutcome::Skipped, ValidationOutcome::Pending] {
            analysis.validation = Some(ValidationReport {
                outcome,
                check_us: None,
                ..accepted
            });
            assert_eq!(measure(&analysis), None);
        }
        analysis.validation = Some(ValidationReport {
            kind: ValidationKind::Tools,
            ..accepted
        });
        assert_eq!(measure(&analysis), None);
        analysis.validation = Some(ValidationReport {
            outcome: ValidationOutcome::Rejected(crate::ValidationFailure::Context),
            ..accepted
        });
        assert_eq!(measure(&analysis), Some(Measurement::Failed));
        analysis.report.outcome = Outcome::Cancelled;
        assert_eq!(measure(&analysis), Some(Measurement::Cancelled));
    }
}
