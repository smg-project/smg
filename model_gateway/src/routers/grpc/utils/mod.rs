//! Shared utilities for gRPC routers.

use std::{collections::VecDeque, sync::Arc};

use llm_tokenizer::{stop::StopSequenceDecoder, traits::Tokenizer};
use openai_protocol::common::{ChatLogProbs, ChatLogProbsContent};

use super::proto_wrapper::{ProtoGenerateStreamChunk, ProtoOutputLogProbs};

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
pub(crate) struct PendingLogprobs(Vec<(usize, ChatLogProbsContent)>);

impl PendingLogprobs {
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
        let count = chunk.token_ids().len();
        let through = decoder.tokens_resolved();
        if self.0.is_empty() && view.len() <= count && through >= prior + view.len() {
            return Some(StreamLogprobs::View(view));
        }
        let keep = if decoder.is_stopped() {
            through.saturating_sub(prior)
        } else {
            count
        };
        if keep == 0 {
            return self.release(decoder);
        }
        // Some workers send per-chunk scores with a cumulative token count.
        let skip = if !chunk.chunk_semantics().is_delta() && view.len() > count {
            prior
        } else {
            0
        };
        if let ChatLogProbs::Detailed {
            content: Some(rows),
            ..
        } = convert_proto_to_openai_logprobs(view, tokenizer, top)
        {
            self.0
                .extend((prior + 1..).zip(rows.into_iter().skip(skip).take(keep)));
        }
        self.release(decoder)
    }

    pub(crate) fn release(
        &mut self,
        decoder: &StopSequenceDecoder,
    ) -> Option<StreamLogprobs<'static>> {
        if self.0.is_empty() {
            return None;
        }
        let through = decoder.tokens_resolved();
        let count = self.0.partition_point(|(at, _)| *at <= through);
        let ready = (count != 0)
            .then(|| StreamLogprobs::Rows(self.0.drain(..count).map(|(_, row)| row).collect()));
        if decoder.is_stopped() {
            self.0.clear();
        }
        ready
    }
}

/// A choice's tokens and completion count at the end of each chunk that may
/// still hold the end of a string stop the worker never saw, so usage counts
/// through the stop's own chunk, not the chunks read to rule out an opener.
#[derive(Default)]
pub(crate) struct ChunkEnds {
    latest: (usize, u32),
    unresolved: VecDeque<(usize, u32)>,
    settled: Option<u32>,
}

impl ChunkEnds {
    /// After each chunk, with the choice's completion count through it.
    pub(crate) fn read(
        &mut self,
        chunk: &ProtoGenerateStreamChunk,
        count: u32,
        decoder: &StopSequenceDecoder,
    ) -> Option<u32> {
        let end = self.latest.0 + chunk.token_ids().len();
        let previous = std::mem::replace(&mut self.latest, (end, count));
        let resolved = decoder.tokens_resolved();
        if previous.0 >= resolved && decoder.rests_string_stops() {
            self.unresolved.push_back(previous);
        }
        // Both the chunk ends and the resolved count only rise.
        while self
            .unresolved
            .front()
            .is_some_and(|&(end, _)| end < resolved)
        {
            self.unresolved.pop_front();
        }
        self.settle(decoder)
    }

    /// The count through the chunk that completed the decoder's string stop,
    /// once one matched where the worker had no string stops.
    pub(crate) fn settle(&mut self, decoder: &StopSequenceDecoder) -> Option<u32> {
        let string_stop = decoder.matched_stop().is_some() && decoder.rests_string_stops();
        if self.settled.is_none() && decoder.is_stopped() && string_stop {
            let resolved = decoder.tokens_resolved();
            self.settled = (self.unresolved.iter().chain([&self.latest]))
                .find(|&&(end, _)| end >= resolved)
                .map(|&(_, count)| count);
        }
        self.settled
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
