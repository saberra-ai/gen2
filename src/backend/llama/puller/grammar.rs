use super::{GrammarMatcher, LlamaToken};
use llama_cpp_2::token::data::LlamaTokenData;
use llama_cpp_2::token::data_array::LlamaTokenDataArray;

pub(in crate::backend::llama) fn grammar_candidates(
    grammar: &mut GrammarMatcher,
    logits: &[f32],
    greedy: bool,
) -> anyhow::Result<LlamaTokenDataArray> {
    let mask = grammar.compute_mask()?;
    let candidate = |id: usize, logit| LlamaTokenData::new(LlamaToken(id as i32), logit, 0.0);
    if greedy
        && !logits.is_empty()
        && let Some((allowed, count)) = mask.allowed_for_row(logits.len())
        && count <= logits.len() / 8
    {
        let mut data = Vec::with_capacity(count + 1);
        // Native greedy starts at id zero and only replaces it on strict
        // improvement. Keep that initial value even for NaN or all -inf rows.
        if !allowed.is_allowed(0) {
            data.push(candidate(0, f32::NEG_INFINITY));
        }
        allowed.iter_set_entries(|id| data.push(candidate(id, logits[id])));
        return Ok(LlamaTokenDataArray::new(data, false));
    }

    // Distribution samplers can depend on the size and order of the full row.
    Ok(LlamaTokenDataArray::from_iter(
        logits
            .iter()
            .enumerate()
            .map(|(id, &logit)| candidate(id, mask.masked_logit(id, logit))),
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::common::grammar::{GrammarSpec, GrammarVocab};
    use llama_cpp_2::sampling::LlamaSampler;

    fn matcher(pattern: &str) -> GrammarMatcher {
        let words = (b'a'..=b'z').map(|b| vec![b]).chain([vec![]]).collect();
        GrammarMatcher::from_vocab(
            &GrammarVocab {
                words,
                eos: 26,
                bos: None,
            },
            GrammarSpec::Regex(pattern.into()),
        )
        .unwrap()
    }

    #[test]
    fn sparse_greedy_keeps_first_id_on_ties_and_no_improvement() {
        for (logit, winner) in [(2.0, 2), (f32::NEG_INFINITY, 0), (f32::NAN, 0)] {
            let mut data = grammar_candidates(&mut matcher("[cz]"), &[logit; 27], true).unwrap();
            assert_eq!(
                data.data.iter().map(|t| t.id().0).collect::<Vec<_>>(),
                [0, 2, 25]
            );
            assert_eq!(data.data[0].logit(), f32::NEG_INFINITY);
            LlamaSampler::greedy().apply(&mut data);
            assert_eq!(data.selected_token(), Some(LlamaToken(winner)));
        }
    }

    #[test]
    fn allowed_zero_appears_once_then_completion_allows_eos() {
        let mut grammar = matcher("a");
        let data = grammar_candidates(&mut grammar, &[1.0; 27], true).unwrap();
        assert_eq!(data.data.len(), 1);
        assert_eq!(data.data[0].id(), LlamaToken(0));
        assert_eq!(data.data[0].logit(), 1.0);
        grammar.observe(0).unwrap();
        let data = grammar_candidates(&mut grammar, &[1.0; 27], true).unwrap();
        assert_eq!(data.data.len(), 2);
        assert_eq!(data.data[0].logit(), f32::NEG_INFINITY);
        assert_eq!(data.data[1].id(), LlamaToken(26));
    }

    #[test]
    fn native_penalties_and_bias_still_address_original_token_ids() {
        use llama_cpp_2::token::logit_bias::LlamaLogitBias;
        let mut logits = [100.0; 27];
        logits[2] = 3.0;
        logits[20] = 9.0;
        logits[25] = 2.8;
        let mut sampler = LlamaSampler::chain_simple(vec![
            LlamaSampler::penalties(27, 8, 1.05, 0.0, 0.8),
            LlamaSampler::logit_bias(
                27,
                &[LlamaLogitBias::new(LlamaToken(20), f32::NEG_INFINITY)],
            ),
            LlamaSampler::greedy(),
        ]);
        for expected in [2, 25, 2] {
            for compact in [true, false] {
                let mut data = grammar_candidates(&mut matcher("[cuz]"), &logits, compact).unwrap();
                assert_eq!(data.data.len(), if compact { 4 } else { 27 });
                sampler.apply(&mut data);
                assert_eq!(data.selected_token(), Some(LlamaToken(expected)));
            }
            sampler.accept(LlamaToken(expected));
        }
    }

    #[test]
    fn sparse_rows_cross_mask_words_in_vocabulary_order() {
        let mut words = (0..=127).map(|b| vec![b]).collect::<Vec<_>>();
        words.push(vec![]);
        let mut grammar = GrammarMatcher::from_vocab(
            &GrammarVocab {
                words,
                eos: 128,
                bos: None,
            },
            GrammarSpec::Regex("[ @Aaz]".into()),
        )
        .unwrap();
        let data = grammar_candidates(&mut grammar, &[0.0; 129], true).unwrap();
        assert_eq!(
            data.data.iter().map(|d| d.id().0).collect::<Vec<_>>(),
            [0, 32, 64, 65, 97, 122]
        );
    }

    #[test]
    fn broad_stochastic_and_mismatched_rows_keep_dense_masking() {
        for (pattern, len, greedy) in [
            ("[a-z]", 27, true),
            ("c", 27, false),
            ("c", 26, true),
            ("c", 28, true),
        ] {
            let mut logits = vec![1.0; len];
            let data = grammar_candidates(&mut matcher(pattern), &logits, greedy).unwrap();
            matcher(pattern).apply_mask(&mut logits).unwrap();
            assert_eq!(data.data.len(), len);
            for (id, token) in data.data.iter().enumerate() {
                assert_eq!(token.id(), LlamaToken(id as i32));
                assert_eq!(token.logit(), logits[id]);
            }
        }
    }
}
