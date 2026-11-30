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
pub use aliases::{answering_to, gives_way, ALIASES, UNANSWERED};
pub(crate) use chat_utils::{
    completion_finish_reason, decode_ids_blocking, encode_blocking, encode_blocking_in_batch,
    encode_prompt_blocking, encode_texts_blocking, filter_chat_request_by_tool_choice,
    filter_tools_by_tool_choice, generate_tool_call_id, keep_first_tool_call,
    keep_first_tool_call_items, missing_tokenizer_response, parse_finish_reason,
    parse_json_schema_response, process_chat_messages_with_kept_calls, resolve_tokenizer,
    send_error_sse, validate_chat_content_parts, validate_chat_template_content_parts,
    CallIdFamily, InPlaceBudget, MediaListing, PromptError,
};
pub use chat_utils::{
    create_stop_decoder, process_chat_messages, process_chat_messages_with_encoding,
    request_as_rendered, stop_rules,
};
pub(crate) use logprobs::{
    convert_generate_input_logprobs, convert_generate_output_logprobs, convert_proto_logprobs,
    convert_proto_to_completion_logprobs, convert_proto_to_openai_logprobs, has_entries,
    requested_alternatives, token_decoder,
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
