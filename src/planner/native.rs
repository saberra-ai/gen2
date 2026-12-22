use serde::Serialize;
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fmt,
    marker::PhantomData,
    rc::Rc,
    sync::{Arc, Mutex},
};

/// Wall time in an instrumented backend operation, including unsuccessful calls.
/// A native submission may return before the device finishes the work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum NativePhase {
    /// Process-wide llama_backend_init call, recorded only by its initializer.
    BackendInit,
    /// Building the model bundle, including ModelLoad and any ProjectorLoad.
    WeightLoad,
    /// Loading the primary GGUF via llama.cpp.
    ModelLoad,
    /// Loading a multimodal projector via MTMD.
    ProjectorLoad,
    Tokenization,
    GrammarSetup,
    /// Creating a session context, including any paired draft context.
    ContextCreate,
    /// Synchronizing and clearing a completed one-shot context.
    ContextReset,
    /// Acquiring a compatible, empty allocation before fresh prefill.
    ContextReuse,
    Restore,
    /// Verify the native position before consuming prepared next-token scores.
    LogitsCheck,
    /// Evaluating a multimodal prefix with MTMD, including media encoding.
    MediaPrefill,
    Prefill,
    PrefillWait,
    PrefillCleanup,
    /// Waiting for logits, selecting a token and advancing sampler state.
    Sampling,
    #[cfg(feature = "llama-grammar-lookahead")]
    GrammarPreview,
    #[cfg(feature = "llama-grammar-lookahead")]
    ForcedToken,
    /// Submitting a token or verification batch to the context.
    Decode,
    Draft,
    DraftInjection,
}

impl NativePhase {
    /// Stable label shared by EXPLAIN ANALYZE and the backend debug events.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BackendInit => "backend_init",
            Self::WeightLoad => "weight_load",
            Self::ModelLoad => "model_load",
            Self::ProjectorLoad => "projector_load",
            Self::Tokenization => "tokenization",
            Self::GrammarSetup => "grammar_setup",
            Self::ContextCreate => "context_create",
            Self::ContextReset => "context_reset",
            Self::ContextReuse => "context_reuse",
            Self::Restore => "restore",
            Self::LogitsCheck => "logits_check",
            Self::MediaPrefill => "media_prefill",
            Self::Prefill => "prefill",
            Self::PrefillWait => "prefill_wait",
            Self::PrefillCleanup => "prefill_cleanup",
            Self::Sampling => "sampling",
            #[cfg(feature = "llama-grammar-lookahead")]
            Self::GrammarPreview => "grammar_preview",
            #[cfg(feature = "llama-grammar-lookahead")]
            Self::ForcedToken => "forced_token",
            Self::Decode => "decode",
            Self::Draft => "draft",
            Self::DraftInjection => "draft_injection",
        }
    }
}

impl Serialize for NativePhase {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct NativeTiming {
    pub calls: u64,
    pub total_us: u64,
    pub max_us: u64,
    /// Input positions submitted to the target during prefill or decode, including
    /// verification proposals and failed submissions. Absent when unmeasured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub submitted_tokens: Option<u64>,
}

/// Only observed phases have entries. The timings are part of enclosing
/// intervals such as load, prefill and decode.
pub type NativeTimings = BTreeMap<NativePhase, NativeTiming>;

pub(super) fn retained_context(native: &NativeTimings) -> bool {
    use NativePhase::*;
    [ContextCreate, ContextReuse, ContextReset, Restore]
        .iter()
        .all(|phase| !native.contains_key(phase))
}

pub(super) fn prepared_message(native: &NativeTimings) -> bool {
    native
        .get(&NativePhase::LogitsCheck)
        .map(|timing| timing.calls)
        == Some(1)
        && !native.contains_key(&NativePhase::Prefill)
}

pub(super) fn display(f: &mut fmt::Formatter<'_>, timings: &NativeTimings) -> fmt::Result {
    for (phase, entry) in timings {
        write!(
            f,
            "Native {}   Calls {}   Total {} µs   Longest {} µs",
            phase.as_str(),
            entry.calls,
            entry.total_us,
            entry.max_us
        )?;
        if let Some(tokens) = entry.submitted_tokens {
            write!(f, "   Submitted {tokens} tokens")?;
        }
        writeln!(f)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Default)]
pub(crate) struct NativeRecorder(Arc<Mutex<NativeTimings>>);

thread_local! {
    static CURRENT: RefCell<Option<NativeRecorder>> = const { RefCell::new(None) };
}

#[must_use]
pub(crate) struct NativeScope {
    previous: Option<NativeRecorder>,
    local: PhantomData<Rc<()>>,
}

impl Drop for NativeScope {
    fn drop(&mut self) {
        CURRENT.set(self.previous.take());
    }
}

impl NativeRecorder {
    pub(crate) fn current() -> Option<Self> {
        CURRENT.with_borrow(Clone::clone)
    }

    pub(crate) fn enter(&self) -> NativeScope {
        NativeScope {
            previous: CURRENT.replace(Some(self.clone())),
            local: PhantomData,
        }
    }

    pub(super) fn generation_context(
        &self,
        schedule: &super::SchedulePlan,
    ) -> Option<super::GenerationContext> {
        let timings = self.0.lock().unwrap_or_else(|e| e.into_inner());
        super::GenerationContext::observed(schedule, &timings)
    }

    pub(crate) fn snapshot(&self) -> NativeTimings {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    #[cfg(any(test, feature = "backend-llamacpp"))]
    pub(crate) fn active() -> bool {
        CURRENT.with_borrow(Option::is_some)
    }

    #[cfg(any(test, feature = "backend-llamacpp"))]
    pub(crate) fn observe(phase: NativePhase, us: u64, submitted_tokens: Option<u64>) {
        CURRENT.with_borrow(|active| {
            if let Some(recorder) = active {
                let mut timings = recorder.0.lock().unwrap_or_else(|e| e.into_inner());
                let row = timings.entry(phase).or_default();
                row.calls = row.calls.saturating_add(1);
                row.total_us = row.total_us.saturating_add(us);
                row.max_us = row.max_us.max(us);
                if let Some(tokens) = submitted_tokens {
                    let total = row.submitted_tokens.get_or_insert(0);
                    *total = total.saturating_add(tokens);
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::ControllerClock;
    use NativePhase::*;

    #[test]
    fn interleaved_steps_keep_separate_counts_and_peaks() {
        let slot = |record| {
            let clock = Arc::new(ControllerClock::default());
            clock.dispatch.set(std::time::Instant::now()).unwrap();
            let recorder = NativeRecorder::default();
            if record {
                clock.native.set(recorder.clone()).unwrap();
            }
            (clock.acquire().unwrap(), recorder)
        };
        let (a, first) = slot(true);
        let (b, second) = slot(true);
        assert!(slot(false).0.native_scope().is_none());
        {
            let _scope = a.native_scope().unwrap();
            NativeRecorder::observe(ContextCreate, 7, None);
        }
        for (s, us, tokens) in [(&a, 3, 1), (&b, 0, 4), (&a, 9, 8), (&b, 2, 1)] {
            let _scope = s.native_scope().unwrap();
            NativeRecorder::observe(Decode, us, Some(tokens));
        }
        assert!(!NativeRecorder::active());
        assert_eq!(
            serde_json::to_value(first.snapshot()).unwrap(),
            serde_json::json!({
                "context_create":{"calls":1,"total_us":7,"max_us":7},
                "decode":{"calls":2,"total_us":12,"max_us":9,"submitted_tokens":9}
            })
        );
        assert_eq!(
            second.snapshot()[&Decode],
            NativeTiming {
                calls: 2,
                total_us: 2,
                max_us: 2,
                submitted_tokens: Some(5),
            }
        );
    }

    #[test]
    fn nested_scope_restores_the_owner_after_unwind() {
        let outer = NativeRecorder::default();
        let inner = NativeRecorder::default();
        let _scope = outer.enter();
        std::thread::spawn(|| assert!(!NativeRecorder::active()))
            .join()
            .unwrap();
        let failed = std::panic::catch_unwind(|| {
            let _nested = inner.enter();
            NativeRecorder::observe(Prefill, 8, Some(512));
            panic!("native failure");
        });
        assert!(failed.is_err());
        NativeRecorder::observe(Decode, u64::MAX, Some(u64::MAX));
        NativeRecorder::observe(Decode, 1, Some(1));
        assert_eq!(outer.snapshot().len(), 1);
        assert_eq!(outer.snapshot()[&Decode].total_us, u64::MAX);
        assert_eq!(outer.snapshot()[&Decode].submitted_tokens, Some(u64::MAX));
        assert_eq!(inner.snapshot().len(), 1);
        assert_eq!(inner.snapshot()[&Prefill].submitted_tokens, Some(512));
        assert_eq!(inner.snapshot()[&Prefill].calls, 1);
    }
}
