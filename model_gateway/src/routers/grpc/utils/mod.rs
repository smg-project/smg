//! Shared utilities for gRPC routers.

use std::{collections::VecDeque, sync::Arc};

use llm_tokenizer::{stop::StopSequenceDecoder, traits::Tokenizer};
use openai_protocol::common::{ChatLogProbs, ChatLogProbsContent};

use super::proto_wrapper::{ProtoGenerateComplete, ProtoGenerateStreamChunk, ProtoOutputLogProbs};

mod chat_utils;
pub(crate) mod isolation;
mod logprobs;
pub(crate) mod message_utils;
mod metrics;
mod parsers;
mod pd_bootstrap;
mod prepared_tools;
pub(crate) mod stream_failure;
pub(crate) mod tonic_ext;

// Re-export all public items so consumer imports stay unchanged.
#[cfg(test)]
pub(crate) use chat_utils::process_content_format_with_order;
pub(crate) use chat_utils::{
    completion_finish_reason, decode_blocking_in_batch, decode_ids_blocking, encode_blocking,
    encode_blocking_in_batch, encode_prompt_blocking, encode_texts_blocking,
    missing_tokenizer_response, parse_finish_reason, render_chat_blocking, resolve_tokenizer,
    send_error_sse, validate_chat_template_content_parts, CallIdFamily, CallTurns, InPlaceBudget,
    MediaListing, PromptError,
};
pub use chat_utils::{
    create_stop_decoder, process_chat_messages, process_chat_messages_with_encoding,
    request_as_rendered, stop_rules,
};
#[cfg(test)]
pub(crate) use logprobs::convert_proto_logprobs;
pub(crate) use logprobs::{
    chat_logprobs_in_chunks, completion_logprobs_in_chunks, convert_generate_input_logprobs,
    convert_generate_output_logprobs, convert_proto_to_completion_logprobs,
    convert_proto_to_openai_logprobs, has_entries, requested_alternatives, token_decoder,
};
pub use message_utils::{process_messages_with_encoding, template_tools};
pub(crate) use metrics::{
    error_reason_for_response, error_type_for_response, error_type_from_status, mark_error_reason,
    route_to_endpoint,
};
#[cfg(test)]
pub(crate) use parsers::messages_reasoning_starts_in_prefill;
/// The format names of the worker cards and the configured gateway.
pub(crate) use parsers::ParserResolver;
// `pub` (not `pub(crate)`) so the Go bindings can reuse the gateway's arming
// predicates instead of duplicating them: the rendered one where they render,
// the request-based guess where they do not.
pub use parsers::{chat_reasoning_starts_in_prefill, chat_reasoning_starts_in_rendered_prefill};
pub(crate) use parsers::{
    chat_reasoning_starts_in_rendered_prefill_for, messages_reasoning_starts_in_prefill_for,
    resolve_user_thinking, ModelNames, Names, TagVocabulary, WorkerDecoding,
};
pub(crate) use pd_bootstrap::{account_pd_side_failure, dead_rendezvous_of, DeadRendezvous};
#[cfg(test)]
pub(crate) use prepared_tools::{forced_calls, prepare_tools, SERIAL as PREPARED_TOOLS_SERIAL};
pub(crate) use prepared_tools::{ForcedCallKey, ForcedCalls, KeptCall};
pub(crate) use stream_failure::{choice_mut, send_stream_failure, StreamFailure, StreamSource};

pub(crate) enum StreamLogprobs<'a> {
    View(ProtoOutputLogProbs<'a>),
    Rows(Vec<ChatLogProbsContent>),
}

impl StreamLogprobs<'_> {
    pub(crate) fn into_chat(
        self,
        tokenizer: &Arc<dyn Tokenizer>,
        top: Option<u32>,
    ) -> ChatLogProbs {
        match self {
            Self::View(view) => convert_proto_to_openai_logprobs(view, tokenizer, top),
            Self::Rows(rows) => ChatLogProbs::Detailed {
                content: Some(rows),
                refusal: None,
            },
        }
    }
}

/// A possible opener can hide a stop until a later chunk rules it out.
/// Keep only the scores still waiting for that decision, in token order.
#[derive(Default)]
pub(crate) struct PendingLogprobs {
    rows: Vec<(usize, ChatLogProbsContent)>,
    /// The last score list: each row's token ID and logprob bits.
    previous: Vec<(u32, u32)>,
    cumulative: bool,
}

impl PendingLogprobs {
    // A cumulative token count can come with per-chunk scores. Only a score
    // list longer than its chunk proves the lists cumulative; each such list
    // holds the last one in order, perhaps with earlier rows filled in. A
    // chunk owns only rows after it that align with its IDs from the end.
    // `None` when the last list is not in it, so none of the list can be placed.
    fn first_new(
        &mut self,
        chunk: &ProtoGenerateStreamChunk,
        scores: ProtoOutputLogProbs<'_>,
    ) -> Option<usize> {
        if chunk.chunk_semantics().is_delta() || scores.is_empty() {
            return Some(0);
        }
        let ids = chunk.token_ids();
        self.cumulative |= scores.len() > ids.len();
        let rows = || {
            scores
                .positions()
                .map(|row| (row.token_id, row.logprob.to_bits()))
        };
        let start = if self.cumulative {
            end_of_subsequence(&self.previous, rows())
        } else {
            Some(0)
        };
        self.previous.clear();
        self.previous.extend(rows());
        Some(scores.len() - latest_score_positions(ids, scores, start?).count())
    }

    pub(crate) fn read<'a>(
        &mut self,
        chunk: &'a ProtoGenerateStreamChunk,
        prior: usize,
        decoder: &StopSequenceDecoder,
        tokenizer: &Arc<dyn Tokenizer>,
        top: Option<u32>,
    ) -> Option<StreamLogprobs<'a>> {
        let Some(view) = chunk.output_logprobs() else {
            return self.release(decoder);
        };
        let Some(skip) = self.first_new(chunk, view) else {
            return self.release(decoder);
        };
        let ids = chunk.token_ids();
        let count = ids.len();
        let through = decoder.tokens_resolved();
        let whole_chunk = through >= prior + count;
        if self.rows.is_empty() && skip == 0 && view.len() <= count && whole_chunk {
            return Some(StreamLogprobs::View(view));
        }
        let keep = if decoder.is_stopped() {
            through.saturating_sub(prior)
        } else {
            count
        };
        let new_scores = view.len() - skip;
        let mut positions = Vec::new();
        let take = if whole_chunk || new_scores == count {
            keep.min(new_scores)
        } else {
            positions.extend(latest_score_positions(ids, view, skip));
            if positions.len() != new_scores {
                return self.release(decoder);
            }
            new_scores - positions.partition_point(|&at| at >= keep)
        };
        if take == 0 {
            return self.release(decoder);
        }
        let mut rows = Vec::with_capacity(take);
        logprobs::push_chat_rows(
            &mut rows,
            view,
            skip..skip + take,
            Some(requested_alternatives(top)),
            &token_decoder(tokenizer),
        );
        if self.rows.is_empty() && (whole_chunk || decoder.is_stopped()) {
            return Some(StreamLogprobs::Rows(rows));
        }
        self.rows
            .extend(rows.into_iter().enumerate().map(|(offset, row)| {
                let at = positions.pop().unwrap_or(offset);
                (prior + at + 1, row)
            }));
        self.release(decoder)
    }

    pub(crate) fn release(
        &mut self,
        decoder: &StopSequenceDecoder,
    ) -> Option<StreamLogprobs<'static>> {
        if self.rows.is_empty() {
            return None;
        }
        let through = decoder.tokens_resolved();
        let count = self.rows.partition_point(|(at, _)| *at <= through);
        let ready = (count != 0)
            .then(|| StreamLogprobs::Rows(self.rows.drain(..count).map(|(_, row)| row).collect()));
        if decoder.is_stopped() {
            self.rows.clear();
        }
        ready
    }
}

// Where the earliest match of `previous` as a subsequence of `rows` ends.
fn end_of_subsequence(
    previous: &[(u32, u32)],
    rows: impl Iterator<Item = (u32, u32)>,
) -> Option<usize> {
    let mut rows = rows.enumerate();
    let mut end = 0;
    for row in previous {
        end = rows.find(|(_, candidate)| candidate == row)?.0 + 1;
    }
    Some(end)
}

// A worker may omit any sampled score. Match backwards so a repeated ID
// is safe to publish as soon as its last possible position is resolved.
fn latest_score_positions<'a>(
    ids: &'a [u32],
    scores: ProtoOutputLogProbs<'a>,
    skip: usize,
) -> impl Iterator<Item = usize> + 'a {
    let mut backward = ids.iter().copied().enumerate().rev();
    (skip..scores.len()).rev().map_while(move |index| {
        let score = scores.position(index)?;
        backward
            .find(|&(_, id)| id == score.token_id)
            .map(|(at, _)| at)
    })
}

/// Like the engine, bill the whole chunk containing the stop. Publish only
/// through the earliest possible match and count later chunks as tail once.
#[derive(Default)]
pub(crate) struct ChunkEnds {
    latest: ChunkEnd,
    unresolved: VecDeque<ChunkEnd>,
    left_out: bool,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ChunkEnd {
    // Decoder positions and the abort tail count actual IDs, even on cumulative streams.
    tokens: usize,
    prompt: u32,
    cached: u32,
    completion: u32,
    reasoning: u32,
    /// Accepted and drafted speculative tokens, which only a Complete reports.
    predictions: (u32, u32),
}

impl ChunkEnd {
    pub(crate) fn input(self) -> (u32, u32) {
        (self.prompt, self.cached)
    }

    pub(crate) fn output(self) -> (u32, u32) {
        (self.completion, self.reasoning)
    }

    pub(crate) fn predictions(self) -> (u32, u32) {
        self.predictions
    }
}

impl ChunkEnds {
    pub(crate) fn read(
        &mut self,
        chunk: &ProtoGenerateStreamChunk,
        completion: u32,
        decoder: &StopSequenceDecoder,
        tail: &mut u64,
    ) -> Option<ChunkEnd> {
        if !decoder.rests_string_stops() && !decoder.is_stopped() {
            return None;
        }
        let mut current = ChunkEnd {
            tokens: self.latest.tokens + chunk.token_ids().len(),
            prompt: chunk.prompt_tokens(),
            cached: chunk.cached_tokens(),
            completion,
            reasoning: chunk.reasoning_tokens(),
            predictions: (0, 0),
        };
        if !decoder.rests_string_stops() {
            return Some(current);
        }
        // A worker's running count can lag the IDs it has already sent.
        current.completion = completion.max(current.tokens as u32);
        let resolved = decoder.tokens_resolved();
        // An empty chunk cannot introduce a second end at the same token.
        if self.latest.tokens >= resolved
            && self.latest.tokens > self.unresolved.back().map_or(0, |end| end.tokens)
        {
            self.unresolved.push_back(self.latest);
        }
        self.latest = current;
        Some(self.through(resolved, decoder.matched_stop().is_some(), tail))
    }

    pub(crate) fn finish(
        &mut self,
        decoder: &StopSequenceDecoder,
        tail: &mut u64,
    ) -> Option<ChunkEnd> {
        let matched = decoder.matched_stop().is_some();
        if !decoder.rests_string_stops() || (!matched && self.unresolved.is_empty()) {
            return None;
        }
        Some(self.through(decoder.tokens_resolved(), matched, tail))
    }

    /// What a matched stop settles at once the Complete arrives: output
    /// through the stop's chunk, never fewer than its IDs, with the Complete's
    /// prompt and cache counts. The Complete's reasoning and prediction counts
    /// stand too unless it counted output past that chunk.
    pub(crate) fn settle(&self, through: ChunkEnd, complete: &ProtoGenerateComplete) -> ChunkEnd {
        // A delta stream's Complete counts only its last delta.
        let past = self.left_out
            || (!complete.chunk_semantics().is_delta()
                && complete.completion_tokens() > through.completion);
        let mut settled = ChunkEnd {
            prompt: complete.prompt_tokens(),
            cached: complete.cached_tokens(),
            ..through
        };
        if !past {
            settled.reasoning = complete.reasoning_tokens();
            settled.predictions = (
                complete.spec_accepted_tokens(),
                complete.spec_draft_tokens(),
            );
        }
        settled
    }

    fn through(&mut self, resolved: usize, matched: bool, tail: &mut u64) -> ChunkEnd {
        while self
            .unresolved
            .front()
            .is_some_and(|end| end.tokens < resolved)
        {
            self.unresolved.pop_front();
        }
        let through = self.unresolved.front().copied().unwrap_or(self.latest);
        if matched {
            *tail += (self.latest.tokens - through.tokens) as u64;
            self.left_out |= self.latest.tokens > through.tokens;
            self.latest = through;
            self.unresolved.clear();
        }
        through
    }
}

/// The most tokens of a whole output decoded between two yields of
/// [`decode_in_chunks`]. Measured on one runtime thread of a release build
/// over an output of 131,072 tokens: a chunk of 256 tokens of ordinary text
/// decodes in about 5 microseconds and a yield costs about 1, so the yields
/// add a fifth to that decode (0.5 ms on 2.7 ms); a decode that takes 18 s
/// in one piece holds the worker 0.13 s at its longest. At 64 tokens the
/// yields add 69 percent to the decode of ordinary text; at 1,024 they add
/// 6.5 percent and the longest hold reads 0.28 s.
const DECODE_CHUNK_TOKENS: usize = 256;

/// Decodes a whole output that is not streamed a chunk of tokens at a time:
/// `read` gets at most [`DECODE_CHUNK_TOKENS`] of `token_ids` a call, in
/// order, and between two chunks the request's task hands the runtime worker
/// back, so that the other tasks of the worker run while a long output
/// decodes. The decode runs on the request's own task: in one piece it holds
/// the worker for as long as it takes, which a decoder that slows down along
/// the output makes seconds. `read` says whether the decoder matched a stop,
/// after which the rest of the tokens are not read; so does this. An output
/// of one chunk never yields.
pub(crate) async fn decode_in_chunks<E>(
    token_ids: &[u32],
    mut read: impl FnMut(&[u32]) -> Result<bool, E>,
) -> Result<bool, E> {
    in_chunks(token_ids.len(), |positions| read(&token_ids[positions])).await
}

/// [`decode_in_chunks`] by position, for what is built per token of a whole
/// output: `read` gets the positions `0..count` a chunk of at most
/// [`DECODE_CHUNK_TOKENS`] at a time, in order, with the same yield between
/// two chunks and the same stop.
pub(crate) async fn in_chunks<E>(
    count: usize,
    mut read: impl FnMut(std::ops::Range<usize>) -> Result<bool, E>,
) -> Result<bool, E> {
    for start in (0..count).step_by(DECODE_CHUNK_TOKENS) {
        if start > 0 {
            tokio::task::yield_now().await;
        }
        if read(start..count.min(start + DECODE_CHUNK_TOKENS))? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// One WARN per choice whose stream recovered from a rewritten decode prefix
/// (see `smg_detokenize_prefix_mismatch_total`): the client got the text as
/// streamed plus the remainder, not the batch text.
pub(crate) fn warn_detokenize_recoveries(
    request_id: &str,
    index: u32,
    decoder: &StopSequenceDecoder,
) {
    let recoveries = decoder.prefix_mismatches();
    if recoveries > 0 {
        tracing::warn!(
            request_id,
            index,
            recoveries,
            "the decoder rewrote text already streamed; the stream kept its text and sent the remainder"
        );
    }
}

/// `refusal` marked [`ReportedRefusal`](crate::middleware::ReportedRefusal),
/// for the stage that wrote the refusal's line itself: one WARN with the
/// cause, for an answer in the client's class, so the pipeline's stage line
/// and the access log's response line for it stay at DEBUG. A failure in the
/// server's class is not marked and keeps its ERROR lines.
pub(crate) fn reported(mut refusal: axum::response::Response) -> axum::response::Response {
    refusal
        .extensions_mut()
        .insert(crate::middleware::ReportedRefusal);
    refusal
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/tests.rs"]
mod tests;
