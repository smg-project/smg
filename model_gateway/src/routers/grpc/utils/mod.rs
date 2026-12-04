//! Shared utilities for gRPC routers.

mod aliases;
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
pub(crate) use aliases::thought_only;
#[cfg(test)]
pub(crate) use aliases::THOUGHT_ONLY;
pub use aliases::{answering_to, gives_way, ALIASES, UNANSWERED};
#[cfg(test)]
pub(crate) use chat_utils::process_content_format_with_order;
pub(crate) use chat_utils::{
    completion_finish_reason, decode_ids_blocking, encode_blocking, encode_blocking_in_batch,
    encode_prompt_blocking, encode_texts_blocking, generate_tool_call_id, keep_first_tool_call,
    keep_first_tool_call_items, missing_tokenizer_response, parse_finish_reason,
    parse_json_schema_response, render_chat_blocking, resolve_tokenizer, send_error_sse,
    validate_chat_template_content_parts, CallIdFamily, CallTurns, InPlaceBudget, MediaListing,
    PromptError,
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
/// The parser-name resolver, public for its allocation pin
/// (`tests/parser_read_allocation_pins.rs`): a single read's one String.
pub use parsers::ParserResolver;
// `pub` (not `pub(crate)`) so the Go bindings can reuse the gateway's arming
// predicates instead of duplicating them: the rendered one where they render,
// the request-based guess where they do not.
pub use parsers::{chat_reasoning_starts_in_prefill, chat_reasoning_starts_in_rendered_prefill};
pub(crate) use parsers::{
    chat_reasoning_starts_in_rendered_prefill_for, check_reasoning_parser_availability,
    check_tool_parser_availability, create_reasoning_parser, create_tool_parser, get_tool_parser,
    messages_reasoning_starts_in_prefill_for, reasoning_parser_requires_special_tokens,
    rendered_prompt_reasoning_in_prefill, tool_constraints_for_worker, ModelNames, Names,
    TagVocabulary, WorkerDecoding,
};
pub(crate) use pd_bootstrap::{account_pd_side_failure, dead_rendezvous_of, DeadRendezvous};
#[cfg(test)]
pub(crate) use prepared_tools::{forced_calls, prepare_tools, SERIAL as PREPARED_TOOLS_SERIAL};
pub(crate) use prepared_tools::{ForcedCallKey, ForcedCalls, KeptCall};
pub(crate) use stream_failure::{choice_mut, send_stream_failure, StreamFailure, StreamSource};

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
    decoder: &llm_tokenizer::StopSequenceDecoder,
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
