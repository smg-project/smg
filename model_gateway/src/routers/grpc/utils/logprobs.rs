use std::{collections::HashMap, convert::Infallible, ops::Range, sync::Arc};

use llm_tokenizer::traits::Tokenizer;
use openai_protocol::common::{ChatLogProbs, ChatLogProbsContent, LogProbs, TopLogProb};

use super::in_chunks;
use crate::routers::grpc::{
    proto_wrapper::{ProtoGenerateComplete, ProtoInputLogProbs, ProtoOutputLogProbs},
    spec::GenerateResponseSpec,
};

/// Converts an output's logprobs, read in place on the engine message, to the OpenAI
/// `ChatLogProbs` format. `decode_token` maps one token id to its text.
///
/// `requested` is how many candidates per position the answer carries: the engine may report
/// more, and only the first `requested` are decoded; `None` keeps every candidate sent.
pub(crate) fn convert_proto_logprobs(
    proto_logprobs: ProtoOutputLogProbs<'_>,
    requested: Option<usize>,
    decode_token: impl Fn(u32) -> String,
) -> ChatLogProbs {
    let count = proto_logprobs.len();
    let mut content_items = Vec::with_capacity(count);
    push_chat_rows(
        &mut content_items,
        proto_logprobs,
        0..count,
        requested,
        &decode_token,
    );
    chat_rows(content_items)
}

pub(crate) async fn chat_logprobs_in_chunks(
    proto_logprobs: ProtoOutputLogProbs<'_>,
    requested: Option<usize>,
    decode_token: impl Fn(u32) -> String,
) -> ChatLogProbs {
    let mut content_items = Vec::with_capacity(proto_logprobs.len());
    let _ = in_chunks(proto_logprobs.len(), |chunk| {
        push_chat_rows(
            &mut content_items,
            proto_logprobs,
            chunk,
            requested,
            &decode_token,
        );
        Ok::<_, Infallible>(false)
    })
    .await;
    chat_rows(content_items)
}

fn chat_rows(content_items: Vec<ChatLogProbsContent>) -> ChatLogProbs {
    ChatLogProbs::Detailed {
        content: (!content_items.is_empty()).then_some(content_items),
        refusal: None,
    }
}

pub(super) fn push_chat_rows(
    content_items: &mut Vec<ChatLogProbsContent>,
    proto_logprobs: ProtoOutputLogProbs<'_>,
    positions: Range<usize>,
    requested: Option<usize>,
    decode_token: &impl Fn(u32) -> String,
) {
    for position in positions.filter_map(|index| proto_logprobs.position(index)) {
        let token_text = decode_token(position.token_id);
        let bytes = Some(token_text.as_bytes().to_vec());

        // A cut of three keeps room for four: three entries fall in a smaller allocator size class,
        // whose thread cache refills more often when a response builds many rows.
        let kept = position
            .top_logprobs
            .len()
            .min(requested.unwrap_or(usize::MAX));
        let top_logprobs = if kept == 0 {
            Vec::new()
        } else {
            let mut top_logprobs = Vec::with_capacity(if kept == 3 { 4 } else { kept });
            for (token_id, logprob) in position.top_logprobs.iter().take(kept) {
                let text = if token_id == position.token_id {
                    token_text.clone()
                } else {
                    decode_token(token_id)
                };
                let bytes = Some(text.as_bytes().to_vec());
                top_logprobs.push(TopLogProb {
                    token: text,
                    logprob,
                    bytes,
                });
            }
            top_logprobs
        };

        content_items.push(ChatLogProbsContent {
            token: token_text,
            logprob: position.logprob,
            bytes,
            top_logprobs,
        });
    }
}

/// The engine may report more candidates (e.g. the chosen token), so every chat path cuts to this
/// count before it decodes.
pub(crate) fn requested_alternatives(top_logprobs: Option<u32>) -> usize {
    top_logprobs.unwrap_or(0) as usize
}

pub(crate) fn convert_proto_to_openai_logprobs(
    proto_logprobs: ProtoOutputLogProbs<'_>,
    tokenizer: &Arc<dyn Tokenizer>,
    top_logprobs: Option<u32>,
) -> ChatLogProbs {
    let requested = Some(requested_alternatives(top_logprobs));
    convert_proto_logprobs(proto_logprobs, requested, token_decoder(tokenizer))
}

pub(crate) fn token_decoder(tokenizer: &Arc<dyn Tokenizer>) -> impl Fn(u32) -> String + '_ {
    move |token_id| {
        tokenizer
            .decode(&[token_id], false)
            .unwrap_or_else(|_| format!("<token_{token_id}>"))
    }
}

pub(crate) fn has_entries(logprobs: Option<&ChatLogProbs>) -> bool {
    matches!(
        logprobs,
        Some(ChatLogProbs::Detailed {
            content: Some(items),
            ..
        }) if !items.is_empty()
    )
}

pub(crate) fn convert_generate_output_logprobs(
    proto_logprobs: ProtoOutputLogProbs<'_>,
) -> Vec<Vec<Option<f64>>> {
    // `positions()` filters, so its size hint is not exact: size from the position count.
    let mut rows = Vec::with_capacity(proto_logprobs.len());
    rows.extend(proto_logprobs.positions().map(|position| {
        vec![
            Some(f64::from(position.logprob)),
            Some(f64::from(position.token_id)),
        ]
    }));
    rows
}

/// Check a single zero-token completion before pairing prompt logprobs with the
/// request's per-position token id lists. A missing or extra value invalidates the reply.
#[expect(clippy::type_complexity)]
pub(crate) fn convert_generate_input_token_ids_logprobs(
    responses: &[ProtoGenerateComplete],
    spec: &GenerateResponseSpec,
) -> Result<Vec<Option<Vec<(f64, u32, ())>>>, &'static str> {
    let [complete] = responses else {
        return Err("expected one completion");
    };
    let ids = spec.input_ids.as_deref().ok_or("missing input ids")?;
    let rows = spec
        .token_ids_logprob_rows
        .as_deref()
        .ok_or("missing requested rows")?;
    let start = usize::try_from(spec.logprob_start_len).map_err(|_| "negative logprob start")?;
    let suffix = ids.get(start..).ok_or("logprob start past the prompt")?;
    if complete.index() != 0 || !matches!(complete.finish_reason(), "length" | "stop") {
        return Err("unexpected completion index or finish reason");
    }
    if complete.prompt_tokens() as usize != ids.len() {
        return Err("prompt token count mismatch");
    }
    if complete.cached_tokens() > complete.prompt_tokens() {
        return Err("cached token count exceeds prompt length");
    }
    if !complete.output_ids().is_empty() || complete.completion_tokens() != 0 {
        return Err("unexpected output tokens");
    }
    let Some(ProtoInputLogProbs::Vllm(prompt)) = complete.input_logprobs() else {
        return Err("missing or incompatible prompt logprobs");
    };
    let values = &prompt.token_ids_logprobs;
    let scalars = &prompt.token_logprobs;
    if prompt.token_ids != suffix {
        return Err("prompt token ids mismatch");
    }
    if scalars.len() != suffix.len() {
        return Err("prompt logprob count mismatch");
    }
    if values.len() != suffix.len() || rows.len() + 1 != suffix.len() {
        return Err("prompt row count mismatch");
    }
    if scalars[0].value.is_some() || !values[0].values.is_empty() {
        return Err("unexpected score at the first position");
    }

    let mut result = Vec::with_capacity(suffix.len());
    result.push(None);
    for (index, row) in rows.iter().enumerate() {
        let position = index + 1;
        let scalar = scalars[position].value.ok_or("missing prompt logprob")?;
        let scores = &values[position].values;
        if !scalar.is_finite() {
            return Err("non-finite prompt logprob");
        }
        if scores.len() != row.len() {
            return Err("prompt row width mismatch");
        }
        let mut entries = Vec::with_capacity(row.len());
        for (&id, &score) in row.iter().zip(scores) {
            if !score.is_finite() {
                return Err("non-finite selected logprob");
            }
            if id == suffix[position] && score.to_bits() != scalar.to_bits() {
                return Err("selected logprob differs from prompt logprob");
            }
            entries.push((f64::from(score), id, ()));
        }
        result.push((!entries.is_empty()).then_some(entries));
    }
    Ok(result)
}

/// Converts an input's logprobs to the Generate format: one `[logprob, token_id]` row per token.
/// The first token's logprob is null.
pub(crate) fn convert_generate_input_logprobs(
    proto_logprobs: &ProtoInputLogProbs<'_>,
) -> Vec<Vec<Option<f64>>> {
    let entry = |token_logprob: Option<f32>, token_id: u32| {
        vec![token_logprob.map(|v| v as f64), Some(token_id as f64)]
    };
    match proto_logprobs {
        ProtoInputLogProbs::Sglang(lp) => lp
            .token_logprobs
            .iter()
            .zip(lp.token_ids.iter())
            .map(|(token_logprob, &token_id)| entry(token_logprob.value, token_id))
            .collect(),
        ProtoInputLogProbs::Vllm(lp) => lp
            .token_logprobs
            .iter()
            .zip(lp.token_ids.iter())
            .map(|(token_logprob, &token_id)| entry(token_logprob.value, token_id))
            .collect(),
        ProtoInputLogProbs::Trtllm(records) => records
            .iter()
            .enumerate()
            .map(|(i, lp)| entry(if i == 0 { None } else { Some(lp.logprob) }, lp.token_id))
            .collect(),
    }
}

/// A position's map holds up to `top_logprobs + 1` entries, the sampled token's first; keys are
/// token texts, so a later candidate of the same text takes the entry.
pub(crate) fn convert_proto_to_completion_logprobs(
    proto_logprobs: ProtoOutputLogProbs<'_>,
    tokenizer: &Arc<dyn Tokenizer>,
    top_logprobs: u32,
    text_offset: &mut u32,
) -> LogProbs {
    completion_logprobs(
        proto_logprobs,
        top_logprobs,
        text_offset,
        token_decoder(tokenizer),
    )
}

pub(crate) fn completion_logprobs(
    proto_logprobs: ProtoOutputLogProbs<'_>,
    top_logprobs: u32,
    text_offset: &mut u32,
    decode_token: impl Fn(u32) -> String,
) -> LogProbs {
    let count = proto_logprobs.len();
    let mut logprobs = no_rows(count);
    push_rows(
        &mut logprobs,
        proto_logprobs,
        0..count,
        top_logprobs,
        text_offset,
        &decode_token,
    );
    logprobs
}

pub(crate) async fn completion_logprobs_in_chunks(
    proto_logprobs: ProtoOutputLogProbs<'_>,
    top_logprobs: u32,
    text_offset: &mut u32,
    decode_token: impl Fn(u32) -> String,
) -> LogProbs {
    let mut logprobs = no_rows(proto_logprobs.len());
    let _ = in_chunks(proto_logprobs.len(), |chunk| {
        push_rows(
            &mut logprobs,
            proto_logprobs,
            chunk,
            top_logprobs,
            text_offset,
            &decode_token,
        );
        Ok::<_, Infallible>(false)
    })
    .await;
    logprobs
}

fn no_rows(count: usize) -> LogProbs {
    LogProbs {
        tokens: Vec::with_capacity(count),
        token_logprobs: Vec::with_capacity(count),
        top_logprobs: Vec::with_capacity(count),
        text_offset: Vec::with_capacity(count),
    }
}

fn push_rows(
    logprobs: &mut LogProbs,
    proto_logprobs: ProtoOutputLogProbs<'_>,
    positions: Range<usize>,
    top_logprobs: u32,
    text_offset: &mut u32,
    decode_token: &impl Fn(u32) -> String,
) {
    let entries = top_logprobs as usize + 1;
    for position in positions.filter_map(|index| proto_logprobs.position(index)) {
        let token = decode_token(position.token_id);
        // The sampled token first, then the candidates, by text; a repeated id (a wire that
        // leads its row with the sampled token and ranks it too) gets no second entry.
        let mut candidates = HashMap::with_capacity(entries.min(position.top_logprobs.len() + 1));
        let mut kept: Vec<u32> = Vec::with_capacity(entries);
        kept.push(position.token_id);
        candidates.insert(token.clone(), position.logprob);
        for (token_id, logprob) in position.top_logprobs.iter() {
            if kept.len() >= entries {
                break;
            }
            if kept.contains(&token_id) {
                continue;
            }
            kept.push(token_id);
            candidates.insert(decode_token(token_id), logprob);
        }
        logprobs.text_offset.push(*text_offset);
        *text_offset =
            text_offset.saturating_add(u32::try_from(token.chars().count()).unwrap_or(u32::MAX));
        logprobs.tokens.push(token);
        logprobs.token_logprobs.push(Some(position.logprob));
        logprobs.top_logprobs.push(Some(candidates));
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/logprobs/tests.rs"]
mod tests;
