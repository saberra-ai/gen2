//! Cross-backend grammar-constrained decoding.
//!
//! Wraps the `llguidance` crate (JSON-schema / Lark / regex / GBNF →
//! per-step token mask) behind a small stable API that every gen2
//! backend can share. The backend just calls `apply_mask` on its
//! pre-softmax logits and `observe` on the sampled token; llguidance
//! handles the grammar parsing, token-trie traversal, and mask
//! computation.
//!
//! This is the same engine `llama_cpp_2::llguidance_sampler` uses, so a
//! grammar that works against the llama backend also works in MLX /
//! ONNX mode — output constraint semantics are backend-agnostic.

use crate::engine::ExecError;
use std::sync::{Arc, atomic::AtomicBool};

use anyhow::{Context, Result};
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use toktrie::{ApproximateTokEnv, InferenceCapabilities, TokEnv, TokRxInfo, TokTrie};

use super::tokenizer::HfTokenizer;

/// High-level grammar specification. Backend-agnostic — pass one to any
/// gen2 session's `GenSpec` and every backend that wires up
/// `GrammarMatcher` honours it.
#[derive(Debug, Clone, PartialEq)]
pub enum GrammarSpec {
    /// Constrain output to a JSON object (shorthand for schema
    /// `{"type": "object"}`). Fastest way to force "reply with valid
    /// JSON" without writing a schema.
    JsonObject,
    /// Constrain to a specific JSON schema.
    JsonSchema(serde_json::Value),
    /// Constrain to a regex (RE2-compatible via llguidance).
    Regex(String),
    /// Lark grammar text (a superset of GBNF for practical purposes).
    Lark(String),
}

impl GrammarSpec {
    fn into_top_level(self) -> Result<TopLevelGrammar> {
        // NB: we deliberately do NOT force compact JSON via llguidance's
        // `x-guidance: { whitespace_flexible: false }`. It works on
        // llguidance ≥ 1.7.4 (1.7.3 errored "parser stopped in
        // compute_mask"), but empirically it *degrades* small-model output
        // — LFM2-1.2B produced garbage titles (`", "`) ~3/4 of the time
        // when denied pretty-print whitespace. The whitespace-ramble loop
        // it would prevent is instead handled at sampling time by the llama
        // backend's anti-loop frequency penalty, which preserves quality.
        Ok(match self {
            GrammarSpec::JsonObject => {
                TopLevelGrammar::from_json_schema(serde_json::json!({"type": "object"}))
            }
            GrammarSpec::JsonSchema(v) => TopLevelGrammar::from_json_schema(v),
            GrammarSpec::Regex(rx) => TopLevelGrammar::from_regex(&rx),
            GrammarSpec::Lark(lark) => TopLevelGrammar::from_lark(lark),
        })
    }
}

/// A backend-agnostic token vocabulary, sufficient to build an
/// `llguidance` TokEnv without an [`HfTokenizer`]. Each `words[id]` is the
/// raw byte form of token `id` (special/control tokens prefixed with the
/// `0xFF` toktrie marker; empty `Vec` for unused / byte-fallback ids).
///
/// This is the seam that lets the **llama (GGUF) backend** drive
/// grammar-constrained decoding: a GGUF embeds its vocab in the binary and
/// ships no `tokenizer.json`, so it builds a `GrammarVocab` straight from
/// `LlamaModel::token_to_piece_bytes` instead of an `HfTokenizer`.
pub struct GrammarVocab {
    /// token id → byte form (0xFF-prefixed for specials; empty if none).
    pub words: Vec<Vec<u8>>,
    /// End-of-sequence token id (drives the matcher's accepting state).
    pub eos: u32,
    /// Beginning-of-sequence token id, if the model has one.
    pub bos: Option<u32>,
}

/// Lifetime accounting follows the actual retained vocabulary and matcher.
#[derive(Default)]
pub(crate) struct GrammarOwnershipTracker(parking_lot::Mutex<crate::model::GrammarOwnership>);
impl GrammarOwnershipTracker {
    pub(crate) fn snapshot(&self) -> crate::model::GrammarOwnership {
        *self.0.lock()
    }
}
struct VocabularyLifetime(Arc<GrammarOwnershipTracker>);
impl Drop for VocabularyLifetime {
    fn drop(&mut self) {
        let mut counts = self.0.0.lock();
        counts.vocabulary_releases += 1;
        counts.live_vocabularies -= 1;
    }
}
struct MatcherLifetime(Arc<GrammarOwnershipTracker>);
impl Drop for MatcherLifetime {
    fn drop(&mut self) {
        self.0.0.lock().active_matchers -= 1;
    }
}
struct PreparedVocabulary {
    // The factory owns the token environment and its vocabulary slices.
    factory: ParserFactory,
    _lifetime: VocabularyLifetime,
}
impl PreparedVocabulary {
    fn build(vocab: &GrammarVocab, tracker: Arc<GrammarOwnershipTracker>) -> Result<Arc<Self>> {
        let mut factory = ParserFactory::new_simple(&build_tok_env(vocab)?)
            .context("build llguidance ParserFactory")?;
        factory.quiet();
        {
            let mut counts = tracker.0.lock();
            counts.vocabulary_builds += 1;
            counts.live_vocabularies += 1;
        }
        Ok(Arc::new(Self {
            factory,
            _lifetime: VocabularyLifetime(tracker),
        }))
    }
}
// The build lock may be occupied for hundreds of milliseconds. Register
// demand independently and never hold this lock while taking the build lock.
#[derive(Default)]
struct Demand {
    waiting: usize,
    offered: Option<Arc<PreparedVocabulary>>,
}

struct Waiter<'a>(&'a parking_lot::Mutex<Demand>);

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        let mut demand = self.0.lock();
        demand.waiting -= 1;
        if demand.waiting == 0 {
            demand.offered = None;
        }
    }
}

/// A loaded model's grammar vocabulary owner. Requests have separate matchers.
pub(crate) struct GrammarOwner {
    tracker: Arc<GrammarOwnershipTracker>,
    vocabulary: parking_lot::Mutex<Option<Arc<PreparedVocabulary>>>,
    demand: parking_lot::Mutex<Demand>,
}
impl GrammarOwner {
    pub(crate) fn new(tracker: Arc<GrammarOwnershipTracker>) -> Self {
        Self {
            tracker,
            vocabulary: parking_lot::Mutex::new(None),
            demand: Default::default(),
        }
    }
    #[cfg(feature = "backend-mlx")]
    pub(crate) fn matcher_for_tokenizer(
        &self,
        tokenizer: &HfTokenizer,
        spec: GrammarSpec,
    ) -> Result<GrammarMatcher> {
        self.matcher(|| vocab_from_hf(tokenizer), spec)
    }
    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn has_waiters(&self) -> bool {
        self.demand.lock().waiting > 0
    }

    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn prewarm(
        &self,
        vocab: impl FnOnce() -> crate::Result<GrammarVocab>,
        allowed: impl Fn() -> bool,
    ) -> crate::Result<bool> {
        let mut cached = self.vocabulary.try_lock().ok_or(crate::Error::Busy)?;
        if cached.is_some() {
            return Ok(false);
        }
        if self.has_waiters() {
            return Err(crate::Error::Busy);
        }
        let words = vocab()?;
        if !allowed() && !self.has_waiters() {
            return Err(crate::Error::Busy);
        }
        let prepared = PreparedVocabulary::build(&words, self.tracker.clone()).map_err(|e| {
            crate::Error::Load(format!("grammar vocabulary preparation failed: {e}"))
        })?;
        if !allowed() {
            // Only a live matcher can adopt work from a withdrawn hint.
            let mut demand = self.demand.lock();
            if demand.waiting > 0 {
                demand.offered = Some(prepared);
            }
            return Err(crate::Error::Busy);
        }
        *cached = Some(prepared);
        Ok(true)
    }

    #[cfg(any(test, feature = "backend-mlx"))]
    pub(crate) fn matcher(
        &self,
        vocab: impl FnOnce() -> GrammarVocab,
        spec: GrammarSpec,
    ) -> Result<GrammarMatcher> {
        self.matcher_cancellable(|| Ok(vocab()), spec, &AtomicBool::new(false))
    }

    pub(crate) fn matcher_cancellable(
        &self,
        vocab: impl FnOnce() -> Result<GrammarVocab>,
        spec: GrammarSpec,
        cancel: &AtomicBool,
    ) -> Result<GrammarMatcher> {
        let prepared = {
            let _waiter;
            let mut cached = if let Some(guard) = self.vocabulary.try_lock() {
                guard
            } else {
                self.demand.lock().waiting += 1;
                _waiter = Waiter(&self.demand);
                loop {
                    ExecError::check_cancelled(cancel)?;
                    if let Some(guard) = self
                        .vocabulary
                        .try_lock_for(std::time::Duration::from_millis(1))
                    {
                        break guard;
                    }
                }
            };
            ExecError::check_cancelled(cancel)?;
            if cached.is_none() {
                // A new request can acquire the lock ahead of an older waiter.
                let offered = self.demand.lock().offered.take();
                *cached = Some(match offered {
                    Some(prepared) => prepared,
                    None => {
                        let words = vocab()?;
                        ExecError::check_cancelled(cancel)?;
                        PreparedVocabulary::build(&words, self.tracker.clone())?
                    }
                });
            }
            cached.as_ref().expect("prepared vocabulary").clone()
        };
        ExecError::check_cancelled(cancel)?;
        GrammarMatcher::from_prepared(prepared, spec)
    }
}

/// Per-session grammar matcher. Holds an `llguidance::Matcher` tied to
/// the session's tokenizer + the chosen [`GrammarSpec`]. Public constructors
/// prepare a vocabulary; model backends reuse their loaded bundle's owner.
/// Expensive to `apply_mask` on
/// wide vocabs — mask computation touches the full token trie.
pub struct GrammarMatcher {
    matcher: Matcher,
    #[cfg(feature = "llama-grammar-lookahead")]
    pending_mask: Option<GrammarMask>,
    vocab_size: usize,
    // Parser/matcher drops before its guards, then the vocabulary owner.
    _matcher_lifetime: MatcherLifetime,
    _vocabulary: Arc<PreparedVocabulary>,
}

pub(crate) struct GrammarMask {
    allowed: toktrie::SimpleVob,
    vocab_size: usize,
}

impl GrammarMask {
    pub(crate) fn masked_logit(&self, id: usize, logit: f32) -> f32 {
        if id < self.vocab_size && !self.allowed.is_allowed(id as u32) {
            f32::NEG_INFINITY
        } else {
            logit
        }
    }

    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn allowed_for_row(&self, len: usize) -> Option<(&toktrie::SimpleVob, usize)> {
        (len == self.vocab_size && len == self.allowed.len())
            .then(|| (&self.allowed, self.allowed.num_set()))
    }
}

impl GrammarMatcher {
    /// Build a matcher that constrains output to `spec` over the tokens
    /// of `tokenizer`. Convenience wrapper over [`Self::from_vocab`] for
    /// backends that have an [`HfTokenizer`] (MLX).
    pub fn new(tokenizer: &HfTokenizer, spec: GrammarSpec) -> Result<Self> {
        Self::from_vocab(&vocab_from_hf(tokenizer), spec)
    }

    /// Build a matcher from a raw [`GrammarVocab`]. The backend-agnostic
    /// constructor for callers with a raw vocab; also used indirectly by
    /// [`Self::new`] (HF tokenizer). Builds an owned toktrie from
    /// every token's byte form so llguidance can compute exact per-step
    /// masks.
    pub fn from_vocab(vocab: &GrammarVocab, spec: GrammarSpec) -> Result<Self> {
        Self::from_prepared(
            PreparedVocabulary::build(vocab, Arc::new(GrammarOwnershipTracker::default()))?,
            spec,
        )
    }

    fn from_prepared(vocabulary: Arc<PreparedVocabulary>, spec: GrammarSpec) -> Result<Self> {
        let factory = &vocabulary.factory;
        let vocab_size = factory.tok_env().tok_trie().vocab_size();
        let top = spec.into_top_level()?;
        let parser = factory
            .create_parser(top)
            .context("create grammar parser")?;
        let matcher = Matcher::new(Ok(parser));
        let tracker = vocabulary._lifetime.0.clone();
        tracker.0.lock().active_matchers += 1;
        Ok(Self {
            matcher,
            #[cfg(feature = "llama-grammar-lookahead")]
            pending_mask: None,
            vocab_size,
            _matcher_lifetime: MatcherLifetime(tracker),
            _vocabulary: vocabulary,
        })
    }

    /// Zero out logits for tokens that would leave the grammar in an
    /// unreachable state. Mutates `logits` in-place.
    ///
    /// Note: this sets disallowed logits to `f32::NEG_INFINITY`. Soft
    /// masks (strong penalty instead of hard exclusion) are possible by
    /// calling into the matcher directly, but for the common case of
    /// "force schema compliance" hard is what callers want.
    pub fn apply_mask(&mut self, logits: &mut [f32]) -> Result<()> {
        let mask = self.compute_mask()?;
        for (id, logit) in logits.iter_mut().enumerate() {
            *logit = mask.masked_logit(id, *logit);
        }
        Ok(())
    }

    #[cfg(feature = "llama-grammar-lookahead")]
    pub(crate) fn peek_singleton(&mut self, len: usize) -> Result<Option<u32>> {
        if self.pending_mask.is_some() {
            return Ok(None);
        }
        let mask = self.compute_mask()?;
        let mut token = None;
        if let Some((allowed, 1)) = mask.allowed_for_row(len) {
            allowed.iter_set_entries(|id| token = Some(id as u32));
        }
        self.pending_mask = Some(mask);
        Ok(token)
    }

    pub(crate) fn compute_mask(&mut self) -> Result<GrammarMask> {
        #[cfg(feature = "llama-grammar-lookahead")]
        if let Some(mask) = self.pending_mask.take() {
            return Ok(mask);
        }
        // `compute_mask_or_eos` (vs plain `compute_mask`) is the canonical
        // llguidance call: when the grammar has just *completed* (parser
        // stopped) it returns an EOS-only mask instead of erroring, so the
        // model samples EOS and generation ends cleanly. It still errors on
        // a genuine parser error state.
        let mask = self
            .matcher
            .compute_mask_or_eos()
            .context("compute grammar mask")?;
        Ok(GrammarMask {
            allowed: mask,
            vocab_size: self.vocab_size,
        })
    }

    /// Advance the matcher state with a sampled token. Must be called
    /// exactly once per accepted token (after sampling + any post-
    /// sampling filters).
    pub fn observe(&mut self, token_id: u32) -> Result<()> {
        #[cfg(feature = "llama-grammar-lookahead")]
        {
            self.pending_mask = None;
        }
        self.matcher
            .consume_token(token_id)
            .context("consume grammar token")
    }

    /// True when the grammar has reached an accepting state — the
    /// caller can legitimately stop generation here. Orthogonal to
    /// model-emitted EOS.
    pub fn is_accepting(&mut self) -> bool {
        self.matcher.is_accepting().unwrap_or(false)
    }

    #[cfg(any(test, feature = "backend-llamacpp"))]
    pub(crate) fn requires_eos(&mut self) -> bool {
        #[cfg(feature = "llama-grammar-lookahead")]
        if self.pending_mask.is_some() {
            return false;
        }
        self.matcher.stop_reason() == llguidance::api::StopReason::NoExtension
            && self.is_accepting()
    }

    /// True when the matcher has permanently stopped (error or grammar
    /// fully consumed) — no further `observe` is useful.
    pub fn is_stopped(&self) -> bool {
        self.matcher.is_stopped()
    }
}

/// Build a [`GrammarVocab`] from our HfTokenizer. For each token id,
/// decode it to bytes (preserving special tokens with the 0xFF marker).
/// Mirrors the GGUF path in
/// `llama_cpp_2::llguidance_sampler::build_tok_env` so cross-backend
/// grammar semantics stay aligned.
fn vocab_from_hf(tokenizer: &HfTokenizer) -> GrammarVocab {
    let vocab_size = tokenizer.vocab_size();
    let mut words: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size {
        // `decode_keep_specials` renders special tokens as their text
        // form (e.g. `<turn|>`). We prefix those with 0xFF so the
        // tokenizer / trie treats them as atomic special-token bytes —
        // same convention llguidance / toktrie use elsewhere.
        let normal = tokenizer.decode(&[id as u32]).unwrap_or_default();
        if !normal.is_empty() {
            words.push(normal.into_bytes());
            continue;
        }
        let special = tokenizer
            .decode_keep_specials(&[id as u32])
            .unwrap_or_default();
        if !special.is_empty() {
            let mut buf = Vec::with_capacity(special.len() + 1);
            buf.push(0xFF);
            buf.extend_from_slice(special.as_bytes());
            words.push(buf);
        } else {
            words.push(Vec::new());
        }
    }
    GrammarVocab {
        words,
        eos: tokenizer.eos_id().unwrap_or(0),
        bos: tokenizer.bos_id(),
    }
}

/// Build an `llguidance` TokEnv from a [`GrammarVocab`] by feeding every
/// token's byte form into a TokTrie. Backend-agnostic.
fn build_tok_env(vocab: &GrammarVocab) -> Result<TokEnv> {
    let info = TokRxInfo {
        vocab_size: vocab.words.len() as u32,
        tok_eos: vocab.eos,
        tok_bos: vocab.bos,
        tok_pad: None,
        tok_unk: None,
        tok_end_of_turn: None,
    };
    let trie = TokTrie::from(&info, &vocab.words);
    let approx = ApproximateTokEnv::new(trie);
    let tok_env: TokEnv = Arc::new(approx);
    let _ = InferenceCapabilities::default(); // touch to ensure import stays
    Ok(tok_env)
}

#[cfg(test)]
mod tests {
    // Full integration tests require a loaded tokenizer; those live in
    // the backend-specific integration test suites. Unit tests here
    // cover the spec-to-grammar translation.
    use super::*;

    #[test]
    fn json_object_spec_builds() {
        let _top = GrammarSpec::JsonObject.into_top_level().unwrap();
    }

    #[test]
    fn regex_spec_builds() {
        let _top = GrammarSpec::Regex(r"[0-9]+".into())
            .into_top_level()
            .unwrap();
    }

    #[test]
    fn lark_spec_builds() {
        let _top = GrammarSpec::Lark(r#"start: "yes" | "no""#.to_string())
            .into_top_level()
            .unwrap();
    }

    #[test]
    fn a_schema_spec_builds() {
        let _top = GrammarSpec::JsonSchema(serde_json::json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }))
        .into_top_level()
        .unwrap();
    }

    #[test]
    fn a_grammar_that_cannot_be_parsed_is_refused_rather_than_ignored() {
        // Silently dropping an unparseable grammar would give a caller who
        // asked for constrained output unconstrained output, which is the one
        // outcome worse than an error.
        //
        // `into_top_level` does not validate — it wraps the text and hands it
        // on — so the refusal lands where the matcher is built. That is still
        // before a single token is generated, which is what matters.
        let vocab = byte_vocab();
        assert!(
            GrammarMatcher::from_vocab(&vocab, GrammarSpec::Lark("start: ((((".into())).is_err(),
            "a malformed Lark grammar must be refused before generation starts"
        );
        assert!(
            GrammarMatcher::from_vocab(&vocab, GrammarSpec::Regex("[unclosed".into())).is_err(),
            "a malformed regex must be refused before generation starts"
        );
    }

    /// A toy vocabulary: one token per printable byte, plus an EOS.
    ///
    /// Enough to drive a real `llguidance` matcher without a model. Token ids
    /// are the byte values themselves, so a test can name the token it means.
    fn byte_vocab() -> GrammarVocab {
        let mut words: Vec<Vec<u8>> = (0u8..=127).map(|b| vec![b]).collect();
        // 128: the EOS token, which has no byte form.
        words.push(Vec::new());
        GrammarVocab {
            words,
            eos: 128,
            bos: None,
        }
    }

    fn token(c: char) -> usize {
        c as usize
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn revoked_grammar_preparation_releases_the_factory_and_can_retry() {
        let tracker = Arc::new(GrammarOwnershipTracker::default());
        let owner = GrammarOwner::new(tracker.clone());
        let allowed = || tracker.snapshot().vocabulary_builds == 0;
        assert!(matches!(
            owner.prewarm(|| Ok(byte_vocab()), allowed),
            Err(crate::Error::Busy)
        ));
        let counts = tracker.snapshot();
        assert_eq!(
            (
                counts.vocabulary_builds,
                counts.vocabulary_releases,
                counts.live_vocabularies
            ),
            (1, 1, 0)
        );
        assert!(owner.prewarm(|| Ok(byte_vocab()), || true).unwrap());
        assert!(
            !owner
                .prewarm(|| panic!("cache hit read the vocabulary"), || true)
                .unwrap()
        );
        assert_eq!(tracker.snapshot().active_matchers, 0);
        let matcher = owner
            .matcher(
                || panic!("read cached vocabulary"),
                GrammarSpec::Regex("abc".into()),
            )
            .unwrap();
        assert_eq!(tracker.snapshot().vocabulary_builds, 2);
        drop(owner);
        assert_eq!(tracker.snapshot().live_vocabularies, 1);
        drop(matcher);
        assert_eq!(tracker.snapshot().live_vocabularies, 0);
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn competing_grammar_preparation_never_waits_for_the_first_build() {
        let tracker = Arc::new(GrammarOwnershipTracker::default());
        let owner = GrammarOwner::new(tracker.clone());
        let read = || {
            assert!(matches!(
                owner.prewarm(|| panic!("duplicate read"), || true),
                Err(crate::Error::Busy)
            ));
            Ok(byte_vocab())
        };
        assert!(owner.prewarm(read, || true).unwrap());
        assert_eq!(tracker.snapshot().vocabulary_builds, 1);
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn revoked_grammar_build_serves_the_remaining_request_only() {
        use std::{
            sync::atomic::Ordering,
            time::{Duration, Instant},
        };
        let tracker = Arc::new(GrammarOwnershipTracker::default());
        let owner = GrammarOwner::new(tracker.clone());
        let first_cancel = AtomicBool::new(false);
        let deadline = Instant::now() + Duration::from_secs(5);
        let wait_for = |n| {
            while owner.demand.lock().waiting != n {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
        };
        std::thread::scope(|scope| {
            let (ready, rx) = std::sync::mpsc::sync_channel(0);
            let worker = scope.spawn({
                let owner = &owner;
                let tracker = &tracker;
                let first_cancel = &first_cancel;
                move || {
                    owner.prewarm(
                        || Ok(byte_vocab()),
                        || {
                            if tracker.snapshot().vocabulary_builds == 0 {
                                return true;
                            }
                            ready.send(()).unwrap();
                            wait_for(2);
                            first_cancel.store(true, Ordering::Release);
                            wait_for(1);
                            false
                        },
                    )
                }
            });
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let first = scope.spawn(|| {
                let result = owner.matcher_cancellable(
                    || panic!("cancelled request rebuilt"),
                    GrammarSpec::Regex("ab".into()),
                    &first_cancel,
                );
                assert!(matches!(
                    result.err().unwrap().downcast_ref::<ExecError>(),
                    Some(ExecError::Cancelled)
                ));
            });
            let mut second = owner
                .matcher(
                    || panic!("second request rebuilt"),
                    GrammarSpec::Regex("xy".into()),
                )
                .unwrap();
            second.observe(token('x') as u32).unwrap();
            second.observe(token('y') as u32).unwrap();
            assert!(second.is_accepting());
            first.join().unwrap();
            assert!(matches!(worker.join().unwrap(), Err(crate::Error::Busy)));
        });
        assert_eq!(tracker.snapshot().vocabulary_builds, 1);
        assert_eq!(tracker.snapshot().active_matchers, 0);
        assert_eq!(tracker.snapshot().live_vocabularies, 1);
        assert!(!owner.has_waiters());
        drop(owner);
        assert_eq!(tracker.snapshot().vocabulary_releases, 1);
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn cancelling_the_last_grammar_waiter_releases_an_unclaimed_offer() {
        use std::{
            sync::atomic::Ordering,
            time::{Duration, Instant},
        };
        let tracker = Arc::new(GrammarOwnershipTracker::default());
        let owner = GrammarOwner::new(tracker.clone());
        let cancel = AtomicBool::new(false);
        std::thread::scope(|scope| {
            // Hold the build lock across withdrawal so the waiter cannot adopt.
            let building = owner.vocabulary.lock();
            let waiter = scope.spawn(|| {
                let result = owner.matcher_cancellable(
                    || panic!("cancelled request rebuilt"),
                    GrammarSpec::JsonObject,
                    &cancel,
                );
                assert!(matches!(
                    result.err().unwrap().downcast_ref::<ExecError>(),
                    Some(ExecError::Cancelled)
                ));
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while !owner.has_waiters() {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            owner.demand.lock().offered =
                Some(PreparedVocabulary::build(&byte_vocab(), tracker.clone()).unwrap());
            cancel.store(true, Ordering::Release);
            while owner.has_waiters() {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            waiter.join().unwrap();
            assert!(building.is_none());
        });
        assert_eq!(tracker.snapshot().live_vocabularies, 0);
        assert_eq!(tracker.snapshot().vocabulary_releases, 1);
        assert!(owner.prewarm(|| Ok(byte_vocab()), || true).unwrap());
    }

    #[test]
    fn shared_vocabulary_keeps_each_requests_parser_state_private() {
        let tracker = Arc::new(GrammarOwnershipTracker::default());
        let owner = GrammarOwner::new(tracker.clone());
        let matcher = |pattern: &str| owner.matcher(byte_vocab, GrammarSpec::Regex(pattern.into()));
        let mut first = matcher("ab").unwrap();
        first.observe(token('a') as u32).unwrap();
        assert!(matcher("[unclosed").is_err());
        let mut second = matcher("ac").unwrap();
        assert_eq!(tracker.snapshot().vocabulary_builds, 1);
        assert_eq!(tracker.snapshot().active_matchers, 2);
        drop(owner);
        for (m, allowed, blocked) in [(&mut first, 'b', 'a'), (&mut second, 'a', 'b')] {
            let mut logits = vec![0.0; byte_vocab().words.len()];
            m.apply_mask(&mut logits).unwrap();
            assert!(logits[token(allowed)].is_finite());
            assert_eq!(logits[token(blocked)], f32::NEG_INFINITY);
        }
        drop(first);
        assert_eq!(tracker.snapshot().live_vocabularies, 1);
        second.observe(token('a') as u32).unwrap();
        second.observe(token('c') as u32).unwrap();
        assert!(second.is_accepting());
        drop(second);
        assert_eq!(tracker.snapshot().active_matchers, 0);
        assert_eq!(tracker.snapshot().vocabulary_releases, 1);
    }

    #[test]
    fn a_regex_grammar_masks_the_tokens_it_forbids() {
        // The assertion the whole feature rests on: a caller who asked for
        // digits must not be able to sample a letter. Nothing else in this
        // crate checks that constrained decoding constrains anything.
        let vocab = byte_vocab();
        let mut matcher = GrammarMatcher::from_vocab(&vocab, GrammarSpec::Regex("[0-9]+".into()))
            .expect("a digit regex should compile");

        let mut logits = vec![0.0f32; vocab.words.len()];
        matcher
            .apply_mask(&mut logits)
            .expect("mask should compute");

        assert!(
            logits[token('7')].is_finite(),
            "a digit must remain samplable under [0-9]+"
        );
        assert_eq!(
            logits[token('q')],
            f32::NEG_INFINITY,
            "a letter must be masked out under [0-9]+"
        );
    }

    #[test]
    fn observing_a_token_advances_the_grammar() {
        let vocab = byte_vocab();
        let mut matcher = GrammarMatcher::from_vocab(&vocab, GrammarSpec::Regex("ab".into()))
            .expect("a literal regex should compile");

        let mut logits = vec![0.0f32; vocab.words.len()];
        matcher.apply_mask(&mut logits).unwrap();
        assert!(logits[token('a')].is_finite(), "'a' must open the match");
        assert_eq!(
            logits[token('b')],
            f32::NEG_INFINITY,
            "'b' cannot come first in \"ab\""
        );

        matcher.observe(token('a') as u32).expect("consume 'a'");

        let mut logits = vec![0.0f32; vocab.words.len()];
        matcher.apply_mask(&mut logits).unwrap();
        assert!(
            logits[token('b')].is_finite(),
            "after 'a', 'b' is what the grammar now requires"
        );
        assert_eq!(
            logits[token('a')],
            f32::NEG_INFINITY,
            "and 'a' is no longer allowed"
        );
    }

    #[test]
    fn a_completed_grammar_reports_that_it_is_accepting() {
        // What lets a caller stop early: the grammar is satisfied, whatever
        // the model would say next.
        let vocab = byte_vocab();
        let mut matcher =
            GrammarMatcher::from_vocab(&vocab, GrammarSpec::Regex("ab".into())).expect("compile");

        assert!(
            !matcher.is_accepting(),
            "nothing has been generated, so the grammar is not satisfied"
        );
        matcher.observe(token('a') as u32).unwrap();
        assert!(!matcher.is_accepting(), "half of \"ab\" is not \"ab\"");
        matcher.observe(token('b') as u32).unwrap();
        assert!(
            matcher.is_accepting(),
            "the grammar is satisfied and the caller may stop"
        );
    }

    #[cfg(feature = "llama-grammar-lookahead")]
    #[test]
    fn peek_preserves_the_first_choice_for_sampling() {
        let vocab = byte_vocab();
        let mut matcher =
            GrammarMatcher::from_vocab(&vocab, GrammarSpec::Regex("a[bc]".into())).unwrap();
        let len = vocab.words.len();
        assert_eq!(
            matcher.peek_singleton(len).unwrap(),
            Some(token('a') as u32)
        );
        matcher.observe(token('a') as u32).unwrap();
        assert_eq!(matcher.peek_singleton(len).unwrap(), None);
        assert_eq!(matcher.peek_singleton(len).unwrap(), None);
        let mut logits = vec![0.; len];
        matcher.apply_mask(&mut logits).unwrap();
        assert!(logits[token('b')].is_finite());
        assert!(logits[token('c')].is_finite());
        assert_eq!(logits.iter().filter(|x| x.is_finite()).count(), 2);
    }

    #[test]
    fn only_a_non_extendable_match_requires_eos() {
        let vocab = byte_vocab();
        let mut matcher =
            GrammarMatcher::from_vocab(&vocab, GrammarSpec::Regex("ab?".into())).unwrap();
        matcher.observe(token('a') as u32).unwrap();
        assert!(matcher.is_accepting());
        assert!(!matcher.requires_eos());
        matcher.observe(token('b') as u32).unwrap();
        assert!(matcher.requires_eos());
        let mut logits = vec![0.0; vocab.words.len()];
        matcher.apply_mask(&mut logits).unwrap();
        assert!(logits[vocab.eos as usize].is_finite());
        assert_eq!(logits.iter().filter(|x| x.is_finite()).count(), 1);
    }

    #[test]
    fn a_failed_match_does_not_require_eos() {
        let mut matcher =
            GrammarMatcher::from_vocab(&byte_vocab(), GrammarSpec::Regex("a".into())).unwrap();
        assert!(matcher.observe(token('b') as u32).is_err());
        assert!(matcher.is_stopped());
        assert!(!matcher.requires_eos());
    }

    #[test]
    fn a_json_object_grammar_opens_with_a_brace_and_nothing_else() {
        let vocab = byte_vocab();
        let mut matcher = GrammarMatcher::from_vocab(&vocab, GrammarSpec::JsonObject)
            .expect("the JSON-object shorthand should compile");

        let mut logits = vec![0.0f32; vocab.words.len()];
        matcher.apply_mask(&mut logits).unwrap();

        assert!(
            logits[token('{')].is_finite(),
            "a JSON object has to start somewhere"
        );
        assert_eq!(
            logits[token('q')],
            f32::NEG_INFINITY,
            "a bare letter cannot open a JSON object"
        );
    }

    #[test]
    fn a_mask_is_applied_to_short_logit_slices_without_panicking() {
        // A backend whose logit buffer is narrower than the vocabulary is a
        // caller bug, but it must not be an out-of-bounds write.
        let vocab = byte_vocab();
        let mut matcher =
            GrammarMatcher::from_vocab(&vocab, GrammarSpec::Regex("[0-9]+".into())).unwrap();
        let mut short = vec![0.0f32; 8];
        matcher
            .apply_mask(&mut short)
            .expect("a short slice is clamped, not rejected");
    }
}
