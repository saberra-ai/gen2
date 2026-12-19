use super::Trace;
use llama_cpp_2::{
    context::LlamaContext, llama_batch::LlamaBatch, sampling::LlamaSampler, token::LlamaToken,
};
use std::time::Instant;

const BATCH: usize = 512;

fn catch_up_draft(
    batch: &mut LlamaBatch<'_>,
    cursor: &mut usize,
    prompt: &[LlamaToken],
    output: &[i32],
    proposals: &[LlamaToken],
) -> bool {
    let proposal_start = prompt.len() + output.len();
    let end = proposal_start + proposals.len();
    batch.clear();
    while *cursor < end && batch.n_tokens() < BATCH as i32 {
        let pos = *cursor;
        let token = if pos < prompt.len() {
            prompt[pos]
        } else if pos < proposal_start {
            LlamaToken(output[pos - prompt.len()])
        } else {
            proposals[pos - proposal_start]
        };
        batch.add(token, pos as i32, &[0], pos + 1 == end).unwrap();
        *cursor += 1;
    }
    *cursor == end
}

fn rewind(ctx: &mut LlamaContext<'_>, keep: usize) {
    assert!(
        ctx.clear_kv_cache_seq(Some(0), Some(keep.try_into().unwrap()), None)
            .unwrap()
    );
    assert_eq!(ctx.kv_cache_seq_pos_max(0), keep as i32 - 1);
}

pub(super) fn generate(
    target: &mut LlamaContext<'_>,
    mut draft: Option<&mut LlamaContext<'_>>,
    prompt: &[LlamaToken],
    cap: usize,
    width: usize,
) -> Trace {
    assert!(!prompt.is_empty() && prompt.len() <= BATCH);
    assert!(matches!(
        (draft.is_some(), width),
        (false, 0) | (true, 1 | 2 | 4)
    ));
    assert!(cap <= i32::MAX as usize - prompt.len());
    if cap == 0 {
        return Trace::default();
    }

    let start = Instant::now();
    let mut trace = Trace::default();
    let mut batch = LlamaBatch::new(BATCH, 1);
    let mut greedy = LlamaSampler::greedy();
    batch.add_sequence(prompt, 0, false).unwrap();
    target.decode(&mut batch).unwrap();
    trace.target_calls = 1;
    let first = greedy.sample(target, -1);
    let mut delivered = start.elapsed().as_micros() as u64;
    trace.first_us = delivered;
    trace.ended = target.model.is_eog_token(first);
    if !trace.ended {
        trace.tokens.push(first.0);
    }

    let mut draft_pos = 0;
    let mut proposals = Vec::with_capacity(width);
    while !trace.ended && trace.tokens.len() < cap {
        let anchor = prompt.len() + trace.tokens.len() - 1;
        let count = width.min(cap - trace.tokens.len() - 1);
        proposals.clear();
        if let Some(ctx) = draft.as_deref_mut().filter(|_| count > 0) {
            while proposals.len() < count {
                let ready = catch_up_draft(
                    &mut batch,
                    &mut draft_pos,
                    prompt,
                    &trace.tokens,
                    &proposals,
                );
                ctx.decode(&mut batch).unwrap();
                trace.draft_calls += 1;
                if ready {
                    let token = greedy.sample(ctx, -1);
                    proposals.push(token);
                    if ctx.model.is_eog_token(token) {
                        break;
                    }
                }
            }
        }

        let verify_start = if count > 0 {
            start.elapsed().as_micros() as u64
        } else {
            delivered
        };
        trace.draft_us += verify_start - delivered;
        trace.verified += proposals.len();
        batch.clear();
        batch
            .add(
                LlamaToken(*trace.tokens.last().unwrap()),
                anchor as i32,
                &[0],
                true,
            )
            .unwrap();
        for (i, &token) in proposals.iter().enumerate() {
            batch
                .add(token, (anchor + i + 1) as i32, &[0], true)
                .unwrap();
        }
        target.decode(&mut batch).unwrap();
        trace.target_calls += 1;
        let mut emitted = 0;
        for row in 0..=proposals.len() {
            let token = greedy.sample(target, row as i32);
            emitted += 1;
            trace.ended = target.model.is_eog_token(token);
            if !trace.ended {
                trace.tokens.push(token.0);
            }
            if row == proposals.len() {
                break;
            }
            if proposals[row] != token || trace.ended {
                trace.rewinds += 1;
                let keep = anchor + row + 1;
                rewind(target, keep);
                if draft_pos > keep {
                    rewind(draft.as_deref_mut().unwrap(), keep);
                    draft_pos = keep;
                }
                break;
            }
            trace.accepted += 1;
        }
        let now = start.elapsed().as_micros() as u64;
        trace.block_tokens.push(emitted);
        trace.verify_us += now - verify_start;
        trace.max_block_us = trace.max_block_us.max(now - delivered);
        delivered = now;
    }
    trace.complete_us = delivered;
    let retained = prompt.len() + trace.tokens.len() - usize::from(!trace.ended);
    assert_eq!(target.kv_cache_seq_pos_max(0), retained as i32 - 1);
    trace
}
