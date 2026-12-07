//! Streaming response processor for gRPC routers
//!
//! This module contains shared streaming logic for both Regular and PD router.

use std::{
    collections::{HashMap, HashSet},
    future::Future,
    sync::{atomic::AtomicBool, Arc},
    task::Poll,
    time::Instant,
};

use axum::response::Response;
use bytes::{Bytes, BytesMut};
use futures::future::try_join_all;
use llm_tokenizer::{
    stop::{SequenceDecoderOutput, StopRules, StopSequenceDecoder},
    traits::Tokenizer,
    Sequence,
};
use openai_protocol::{
    chat::ChatStreamChoice,
    common::{
        ChatLogProbs, FunctionCallDelta, StringOrArray, Tool, ToolCallDelta, ToolChoice,
        ToolChoiceValue, Usage,
    },
    completion::{CompletionStreamChoice, CompletionStreamResponse},
    generate::GenerateFinishReason,
    messages::{
        self, ContentBlock, ContentBlockDelta, Message, MessageDelta, MessageDeltaUsage,
        MessageStreamEvent,
    },
};
use reasoning_parser::{ParserFactory as ReasoningParserFactory, ParserResult, ReasoningParser};
use serde::Serialize;
use serde_json::{json, Value};
use symphony::{adapt, EngineFinish, Event, Events};
use tokio::sync::mpsc::error::TrySendError;
use tool_parser::{ParserFactory as ToolParserFactory, StreamingParseResult, ToolParser};
use tracing::{debug, error, warn, Instrument, Span};

use super::{
    processor::generation_start,
    symphony::{
        engine_finish, finished, kimi_internal_content, reasoning_text_tokens, telemetry::Who,
        Assignment, Delta, Reader,
    },
};
use crate::{
    observability::metrics::{metrics_labels, LocalStopAbort, Metrics, StreamingMetricsParams},
    rate_limit::SharedReservationHandle,
    routers::{
        common::{prefill_admission::PrefillLoadGuard, sse::SseSender, sse_rechunk},
        grpc::{
            common::{
                response_collection::{drain_prefill, StreamedAnswer},
                response_formatting::{
                    chat_usage, effective_weight_version, known_spec_drafted,
                    CompletionTokenTracker, TokenCounts,
                },
                responses::{
                    body_guards, build_sse_response_driven, build_sse_response_driven_with,
                    build_sse_response_from_stream, driven_channel, Reading, ReadingEnd,
                },
            },
            context,
            proto_wrapper::{
                ProtoGenerateComplete, ProtoGenerateResponse, ProtoGenerateStreamChunk,
                ProtoInputLogProbs, ProtoOutputLogProbs, ProtoResponseVariant, ProtoStream,
            },
            spec::{
                ChatResponseSpec, CompletionResponseSpec, GenerateResponseSpec,
                MessagesResponseSpec,
            },
            utils,
            utils::{isolation::isolated, message_utils},
            wire::StreamShape,
        },
    },
};

mod completion;
pub(crate) mod frames;
mod internal_content;

use self::{
    completion::{CompletionStream, CompletionStreamOutcome, CompletionStreamUnit},
    frames::{
        assistant_choice, forces_tool_call, opening_choice, push_json, text_delta, ChatChunkFrame,
        CompletionChunkFrame, EscapedText, FrameSink, TextDelta, CHAT_BURST_MARK, CHAT_BURST_ROOM,
        CHUNK_FLUSH_BYTES, FRAME_ROOM,
    },
    internal_content::{ChoiceWithInternalContent, Provenance},
};
#[cfg(test)]
use crate::routers::grpc::common::responses::DrivenBody;

/// Running usage is separate from settlement state: only Complete messages
/// authorize settlement, even when intermediate chunks already report counts.
#[derive(Default)]
struct ChatStreamUsage {
    choices: HashMap<u32, ChatStreamTokenCounts>,
    /// The gateway's reasoning parser runs for this request and counts the
    /// tokens it routes to reasoning (reported even when zero).
    reasoning_parsed: bool,
    /// The choices' counts as a snapshot reports them, moved by every record
    /// so that a snapshot walks no choice.
    totals: TokenCounts,
    /// The sum of the choices' parsed reasoning tokens.
    reasoning_parsed_total: u32,
}

#[derive(Default, Clone, Copy)]
struct ChatStreamTokenCounts {
    prompt: u32,
    completion: u32,
    cached: u32,
    reasoning: u32,
    reasoning_parsed: u32,
    spec_accepted: u32,
    spec_drafted: u32,
}

impl ChatStreamUsage {
    fn new(expected_choices: u32) -> Self {
        Self {
            choices: (0..expected_choices)
                .map(|index| (index, ChatStreamTokenCounts::default()))
                .collect(),
            ..Self::default()
        }
    }

    fn record_chunk(&mut self, chunk: &ProtoGenerateStreamChunk) {
        self.record(chunk.index(), |counts| {
            counts.prompt = chunk.prompt_tokens();
            counts.cached = chunk.cached_tokens();
            counts.reasoning = chunk.reasoning_tokens();
            if chunk.chunk_semantics().is_delta() {
                counts.completion += chunk.token_ids().len() as u32;
            } else {
                counts.completion = chunk.completion_tokens();
            }
        });
    }

    fn record_complete(&mut self, complete: &ProtoGenerateComplete) {
        self.record(complete.index(), |counts| {
            counts.prompt = complete.prompt_tokens();
            counts.cached = complete.cached_tokens();
            counts.reasoning = complete.reasoning_tokens();
            counts.spec_accepted = complete.spec_accepted_tokens();
            counts.spec_drafted = complete.spec_draft_tokens();
            // Match CompletionTokenTracker: delta streams retain their observed
            // token count, including when a local stop suppresses subsequent output.
            if !complete.chunk_semantics().is_delta() {
                counts.completion = complete.completion_tokens();
            }
        });
    }

    /// Tokens of a chunk the reasoning parser attributed to reasoning.
    fn record_reasoning(&mut self, index: u32, tokens: u32) {
        self.record(index, |counts| counts.reasoning_parsed += tokens);
    }

    /// Applies `update` to the counts of choice `index` (a choice first seen
    /// here starts at zero) and moves the totals by what it changed. Only two
    /// changes walk the choices: a choice that held the greatest prompt or
    /// cache hit reporting less, and a choice joining or changing its
    /// speculative counts, which sets the proposal sum again.
    fn record(&mut self, index: u32, update: impl FnOnce(&mut ChatStreamTokenCounts)) {
        let known = self.choices.len();
        let counts = self.choices.entry(index).or_default();
        let old = *counts;
        update(counts);
        let new = *counts;
        let joined = self.choices.len() > known;

        let totals = &mut self.totals;
        totals.completion = totals.completion - old.completion + new.completion;
        totals.reasoning = totals.reasoning - old.reasoning + new.reasoning;
        totals.spec_accepted = totals.spec_accepted - old.spec_accepted + new.spec_accepted;
        self.reasoning_parsed_total =
            self.reasoning_parsed_total - old.reasoning_parsed + new.reasoning_parsed;
        // Choices share one prompt/cache but each generates its own output.
        self.totals.prompt = if new.prompt < old.prompt && old.prompt == self.totals.prompt {
            self.walk().map(|c| c.prompt).max().unwrap_or(0)
        } else {
            self.totals.prompt.max(new.prompt)
        };
        self.totals.cached = if new.cached < old.cached && old.cached == self.totals.cached {
            self.walk().map(|c| c.cached).max().unwrap_or(0)
        } else {
            self.totals.cached.max(new.cached)
        };
        if joined || (old.spec_accepted, old.spec_drafted) != (new.spec_accepted, new.spec_drafted)
        {
            // Expected but unseen choices retain the proto's unknown zero
            // sentinel: they invalidate a measured partial proposal sum while
            // preserving legacy all-zero/no-speculation usage defaults.
            self.totals.spec_drafted =
                known_spec_drafted(self.walk().map(|c| (c.spec_accepted, c.spec_drafted)));
        }
    }

    /// Every choice's counts, for a total that is walked again.
    fn walk(&self) -> impl Iterator<Item = &ChatStreamTokenCounts> {
        #[cfg(test)]
        CHOICES_WALKED.set(CHOICES_WALKED.get() + self.choices.len());
        self.choices.values()
    }

    /// The usage so far, in the shape of the request's final usage.
    fn snapshot(&self, unbilled_prompt_tokens: u32, image_tokens: Option<u32>) -> Usage {
        chat_usage(
            self.totals.usage(),
            self.reasoning_parsed.then_some(self.reasoning_parsed_total),
            unbilled_prompt_tokens,
            image_tokens,
        )
    }
}

#[cfg(test)]
thread_local! {
    /// The choices the usage walks on this thread read. A test reads it to
    /// pin which records walk the choices.
    static CHOICES_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The generate stream's usage, tallied the same way by its two loops (with
/// and without logprobs): each index's running completion count, which every
/// chunk of that index reports as its `completion_tokens`; the prompt and its
/// cache hit, shared by every index (the last `Complete`'s prompt, the
/// greatest hit); each index's reasoning tokens; and the indices whose
/// `Complete` arrived, the only authority for settling the reservation. The
/// completion count is the tokens the chunks carried, on every stream shape,
/// as the loops counted them; `CompletionTokenTracker` and `ChatStreamUsage`
/// read the engine's own count on a cumulative stream instead, and moving the
/// generate loops onto them is a behaviour question, not this tally's.
#[derive(Default)]
struct GenerateStreamUsage {
    completion: HashMap<u32, u32>,
    prompt: u32,
    cached: u32,
    reasoning: HashMap<u32, u32>,
    completed: HashSet<u32>,
}

impl GenerateStreamUsage {
    /// Counts a chunk's tokens for its index; the index's count so far.
    fn record_chunk(&mut self, chunk: &ProtoGenerateStreamChunk) -> u32 {
        let count = self.completion.entry(chunk.index()).or_insert(0);
        *count += chunk.token_ids().len() as u32;
        *count
    }

    /// Records an index's `Complete`; the index's completion count. The
    /// reasoning count is kept no higher than that count: the terminal frame
    /// can count more tokens than the stream delivered for the index, and
    /// the settlement sums what is kept here.
    fn record_complete(&mut self, complete: &ProtoGenerateComplete) -> u32 {
        let index = complete.index();
        let delivered = self.completion.get(&index).copied().unwrap_or(0);
        self.prompt = complete.prompt_tokens();
        self.cached = self.cached.max(complete.cached_tokens());
        self.reasoning
            .insert(index, complete.reasoning_tokens().min(delivered));
        self.completed.insert(index);
        delivered
    }

    /// The completion tokens counted so far across every index.
    fn completion_total(&self) -> u32 {
        self.completion.values().sum()
    }

    /// The tally as the counters every usage reads; a generate stream carries
    /// no speculative counts.
    fn counts(&self) -> TokenCounts {
        TokenCounts {
            prompt: self.prompt,
            completion: self.completion_total(),
            cached: self.cached,
            reasoning: self.reasoning.values().sum(),
            spec_accepted: 0,
            spec_drafted: Some(0),
        }
    }

    /// Settles the reservation with the request's usage once every expected
    /// choice completed; a stream that ended with fewer `Complete`s has only
    /// partial usage and closes the reservation as reserved.
    async fn settle(
        &self,
        reservation: Option<Arc<SharedReservationHandle>>,
        expected_choices: u32,
    ) {
        let Some(handle) = reservation else { return };
        if self.completed.len() as u32 >= expected_choices {
            handle.settle_success(self.counts().settlement()).await;
        } else {
            handle.close_reserved_only().await;
        }
    }
}

/// What a generate stream keeps per choice: its incremental decoder, whole
/// text so far (escaped once per decoded delta; the `/generate` protocol's
/// `text` is cumulative), id, and the last chunk metadata needed if clean EOF
/// releases decoder text without a Complete frame.
struct GenerateChoice {
    text: EscapedText,
    id: String,
    decoder: Sequence,
    scratch: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
    reasoning_tokens: u32,
    weight_version: String,
    finished: bool,
}

impl GenerateChoice {
    fn new(
        request_id: &str,
        index: u32,
        tokenizer: Arc<dyn Tokenizer>,
        weight_version: &str,
    ) -> Self {
        Self {
            text: EscapedText::default(),
            id: format!("{request_id}-{index}"),
            decoder: Sequence::new_with_options(tokenizer, true),
            scratch: String::new(),
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            reasoning_tokens: 0,
            weight_version: weight_version.to_string(),
            finished: false,
        }
    }

    fn append_tokens(&mut self, token_ids: &[u32]) -> Result<(), String> {
        self.scratch.clear();
        for &token_id in token_ids {
            self.decoder
                .append_token_into(token_id, &mut self.scratch)
                .map_err(|e| format!("Failed to decode generate chunk: {e}"))?;
        }
        self.text.push_str(&self.scratch);
        Ok(())
    }

    fn finish(&mut self) -> Result<bool, String> {
        if self.finished {
            return Ok(false);
        }
        let text = self
            .decoder
            .finish()
            .map_err(|e| format!("Failed to finish generate decode: {e}"))?;
        self.finished = true;
        let has_text = !text.is_empty();
        self.text.push_str(&text);
        Ok(has_text)
    }

    fn record_chunk(
        &mut self,
        chunk: &ProtoGenerateStreamChunk,
        completion_tokens: u32,
        weight_version: &str,
    ) {
        self.prompt_tokens = chunk.prompt_tokens();
        self.completion_tokens = completion_tokens;
        self.cached_tokens = chunk.cached_tokens();
        // No higher than the delivered count beside it: the event of the
        // text held to a clean end shows the two as every other event does.
        self.reasoning_tokens = chunk.reasoning_tokens().min(completion_tokens);
        if self.weight_version != weight_version {
            weight_version.clone_into(&mut self.weight_version);
        }
    }
}

/// One event of a generate stream, written from what the loop holds: the
/// text and the ids are borrowed, not copied into a JSON tree per chunk (a
/// 2,000-token answer at four characters a token copied about 16 MB per
/// request that way), and the text goes out in its escaped form, so the event
/// costs the escape of its chunk, not of the whole answer again. The fields
/// are in the order the events always had; [`Self::write_into`] writes them.
struct GenerateEvent<'a> {
    text: &'a EscapedText,
    output_ids: &'a [u32],
    meta_info: GenerateMetaInfo<'a>,
    index: u32,
}

impl GenerateEvent<'_> {
    /// Append the event's JSON to `buffer`: the bytes serde writes for the
    /// struct (its keys as literals, the text's literal from the choice, the
    /// ids and the index through serde, the `meta_info` in one pass by
    /// [`GenerateMetaInfo::write_into`]), pinned by
    /// `tests::generate_event_frames_write_the_bytes_of_the_serialized_event`.
    fn write_into(&self, buffer: &mut BytesMut) -> serde_json::Result<()> {
        // Matched field by field with no rest pattern, so a field added to the
        // event is a compile error here until this write says where it goes.
        let Self {
            text,
            output_ids,
            meta_info,
            index,
        } = self;
        buffer.extend_from_slice(b"{\"text\":");
        text.write_literal(buffer);
        buffer.extend_from_slice(b",\"output_ids\":");
        serde_json::to_writer(FrameSink(buffer), output_ids)?;
        buffer.extend_from_slice(b",\"meta_info\":");
        meta_info.write_into(buffer)?;
        buffer.extend_from_slice(b",\"index\":");
        serde_json::to_writer(FrameSink(buffer), index)?;
        buffer.extend_from_slice(b"}");
        Ok(())
    }
}

/// The `meta_info` of a generate event: the logprob fields on the stream that
/// carries logprobs only (`null` there when it has none), `e2e_latency` on the
/// finish event only, as the events always had them. An event writes it
/// through [`Self::write_into`]; the shape serde writes for it, the oracle of
/// the frame test, stands beside that test.
struct GenerateMetaInfo<'a> {
    id: &'a str,
    finish_reason: Option<GenerateFinishReason>,
    prompt_tokens: u32,
    weight_version: &'a str,
    /// Its two fields stand in the object itself; absent with no pair.
    logprobs: Option<GenerateLogprobs<'a>>,
    completion_tokens: u32,
    cached_tokens: u32,
    /// No higher than `completion_tokens` beside it: the stream's own count
    /// of the ids it delivered for the choice, where the engine's frame
    /// counts its own.
    reasoning_tokens: u32,
    /// Absent on every event but the finish event.
    e2e_latency: Option<f64>,
}

impl GenerateMetaInfo<'_> {
    /// Append the object's JSON to `buffer`: the bytes serde writes for the
    /// shape, its keys and brackets as literals and its values through the
    /// calls serde makes for them (the two strings escaped, the counters in
    /// decimal, the finish reason and the latency as it writes those values;
    /// the logprob lists copied from the texts kept for them), the logprob
    /// pair and the latency present where the stream has them. Walked as a
    /// struct, the object cost an escape
    /// scan and three writes per key on every event (seven keys a token, nine
    /// with the logprob pair) and the flattened field's map dispatch: about a
    /// quarter of a generate stream request's user instructions. Pinned by
    /// `tests::generate_event_frames_write_the_bytes_of_the_serialized_event`.
    fn write_into(&self, buffer: &mut BytesMut) -> serde_json::Result<()> {
        // Matched field by field with no rest pattern, so a field added to the
        // object is a compile error here until this write says where it goes.
        let Self {
            id,
            finish_reason,
            prompt_tokens,
            weight_version,
            logprobs,
            completion_tokens,
            cached_tokens,
            reasoning_tokens,
            e2e_latency,
        } = self;
        buffer.extend_from_slice(b"{\"id\":");
        push_json(FrameSink(buffer), id);
        buffer.extend_from_slice(b",\"finish_reason\":");
        // The finish reason's `Serialize` lives in another crate, so its write
        // keeps the fallible path rather than the infallible one.
        serde_json::to_writer(FrameSink(buffer), finish_reason)?;
        buffer.extend_from_slice(b",\"prompt_tokens\":");
        push_json(FrameSink(buffer), prompt_tokens);
        buffer.extend_from_slice(b",\"weight_version\":");
        push_json(FrameSink(buffer), weight_version);
        if let Some(GenerateLogprobs {
            input_token_logprobs,
            output_token_logprobs,
        }) = logprobs
        {
            buffer.extend_from_slice(b",\"input_token_logprobs\":");
            buffer.extend_from_slice(input_token_logprobs);
            buffer.extend_from_slice(b",\"output_token_logprobs\":");
            buffer.extend_from_slice(output_token_logprobs);
        }
        buffer.extend_from_slice(b",\"completion_tokens\":");
        push_json(FrameSink(buffer), completion_tokens);
        buffer.extend_from_slice(b",\"cached_tokens\":");
        push_json(FrameSink(buffer), cached_tokens);
        buffer.extend_from_slice(b",\"reasoning_tokens\":");
        push_json(FrameSink(buffer), reasoning_tokens);
        if let Some(e2e_latency) = e2e_latency {
            buffer.extend_from_slice(b",\"e2e_latency\":");
            push_json(FrameSink(buffer), e2e_latency);
        }
        buffer.extend_from_slice(b"}");
        Ok(())
    }
}

/// The logprob fields of a generate event on the stream that carries them,
/// each as the JSON text of its value, `null` where the stream has no rows.
/// The prompt's rows are written once for the stream
/// ([`prompt_logprobs_text`]) and a choice's output rows as its chunks bring
/// them ([`LogprobRowsText`]), so an event copies the two texts: written from
/// the rows, every event wrote all rows so far again, a count of row writes
/// that grows with the square of the stream's length.
struct GenerateLogprobs<'a> {
    input_token_logprobs: &'a [u8],
    output_token_logprobs: &'a [u8],
}

/// What an event writes for a logprob field its stream has no rows for.
const NO_LOGPROB_ROWS: &[u8] = b"null";

#[cfg(test)]
thread_local! {
    /// The logprob rows written to their JSON text on this thread: the count
    /// a stream case reads.
    static LOGPROB_ROWS_WRITTEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The JSON text of a stream's prompt logprob rows, `null` with none: the
/// bytes an event wrote for them through the same call.
fn prompt_logprobs_text(rows: Option<&[Vec<Option<f64>>]>) -> BytesMut {
    #[cfg(test)]
    LOGPROB_ROWS_WRITTEN.with(|written| written.set(written.get() + rows.map_or(0, <[_]>::len)));
    let mut text = BytesMut::new();
    push_json(FrameSink(&mut text), &rows);
    text
}

/// A choice's output logprob rows as the JSON text an event writes for them:
/// the list serde writes for the rows, kept whole. A chunk's rows go in ahead
/// of the closing bracket, each through the call an event made for it, so the
/// text is extended in step and never rewritten, as [`EscapedText`] keeps the
/// text of the same event. A cumulative chunk repeats the rows before its own:
/// [`Self::replace`] reads them against the kept ones and writes the rest.
struct LogprobRowsText {
    text: BytesMut,
    /// The rows of `text` as cumulative chunks brought them, each the bits of
    /// its logprob and its token id: what the next such chunk is read
    /// against, 8 bytes a row.
    kept: Vec<(u32, u32)>,
    /// The length of `text` when `kept` last held its rows: rows a delta
    /// chunk appends since are not in `kept`.
    kept_text_len: usize,
}

impl Default for LogprobRowsText {
    fn default() -> Self {
        let text = BytesMut::from(&b"[]"[..]);
        Self {
            kept_text_len: text.len(),
            text,
            kept: Vec::new(),
        }
    }
}

impl LogprobRowsText {
    /// Append `rows` to the list.
    fn extend(&mut self, rows: &[Vec<Option<f64>>]) {
        #[cfg(test)]
        LOGPROB_ROWS_WRITTEN.with(|written| written.set(written.get() + rows.len()));
        // The text ends in the list's closing bracket: the rows take its place.
        self.text.truncate(self.text.len().saturating_sub(1));
        for row in rows {
            if self.text.len() > 1 {
                self.text.extend_from_slice(b",");
            }
            push_json(FrameSink(&mut self.text), row);
        }
        self.text.extend_from_slice(b"]");
    }

    /// Make the list the rows of `chunk`, a cumulative chunk: every row of
    /// its choice so far. The rows the list holds are compared with the
    /// chunk's first rows, which allocates nothing and writes no number, and
    /// only the rows behind them are written, each in the shape
    /// [`utils::convert_generate_output_logprobs`] gives a row. A chunk that
    /// is shorter than the list or differs from it in a row starts the list
    /// over, so the text is always the one a rewrite of every row gives.
    fn replace(&mut self, chunk: ProtoOutputLogProbs<'_>) {
        let mut rows = chunk.positions();
        let repeated = self.text.len() == self.kept_text_len
            && self.kept.iter().all(|kept| {
                rows.next()
                    .is_some_and(|row| (row.logprob.to_bits(), row.token_id) == *kept)
            });
        if !repeated {
            self.clear();
            rows = chunk.positions();
        }
        #[cfg(test)]
        let kept_before = self.kept.len();
        // The text ends in the list's closing bracket: the rows take its place.
        self.text.truncate(self.text.len().saturating_sub(1));
        for row in rows {
            self.push_row(&[Some(f64::from(row.logprob)), Some(f64::from(row.token_id))]);
            self.kept.push((row.logprob.to_bits(), row.token_id));
        }
        self.text.extend_from_slice(b"]");
        self.kept_text_len = self.text.len();
        #[cfg(test)]
        LOGPROB_ROWS_WRITTEN
            .with(|written| written.set(written.get() + self.kept.len() - kept_before));
    }

    /// Write `row` behind the rows of the open list, through the call an
    /// event made for it.
    fn push_row<R: Serialize + ?Sized>(&mut self, row: &R) {
        if self.text.len() > 1 {
            self.text.extend_from_slice(b",");
        }
        push_json(FrameSink(&mut self.text), row);
    }

    /// Start the list over, its room kept.
    fn clear(&mut self) {
        self.text.clear();
        self.text.extend_from_slice(b"[]");
        self.kept.clear();
        self.kept_text_len = self.text.len();
    }

    fn as_bytes(&self) -> &[u8] {
        &self.text
    }
}

/// Shared streaming processor for both single and prefill/decode dispatch modes
#[derive(Clone)]
pub(crate) struct StreamingProcessor {
    tool_parser_factory: ToolParserFactory,
    reasoning_parser_factory: ReasoningParserFactory,
    /// Per-request parser-name resolution (model-card override → configured).
    parser_resolver: utils::ParserResolver,
    backend_type: &'static str,
}

/// Context for generate endpoint streaming - groups config params to reduce function arguments
struct GenerateStreamContext {
    request_id: String,
    weight_version: String,
    return_logprob: bool,
    backend_type: &'static str,
    model: String,
    /// Number of choices (`sampling_params.n`) this request expects to
    /// complete -- a clean EOF with fewer `Complete` messages than this has
    /// only partial usage, not authoritative usage for the whole request.
    expected_choices: u32,
    /// The request's wait ahead of the dispatch the stream's clocks start
    /// at, recorded at the stream's end (see [`context::dispatch_wait`]).
    dispatch_wait: context::DispatchWait,
}

/// The chat stream's frame buffer: the first size of the block its frames are
/// written into, laid before the stream's first frame
/// ([`ChatStream::lay_frame_block`]). The first size, not a bound: a burst's
/// frame takes `CHAT_BURST_ROOM`.
const CHAT_FIRST_BLOCK: usize = 4096;
/// The Messages stream's event buffer: the first size of its block, the chat
/// stream's. Every event is split off it to the connection, and a stream
/// whose engine paces its messages keeps the one block, taken back in place
/// once those frames are dropped. The first size, not a bound: a burst's
/// frame takes `CHAT_BURST_ROOM` ([`StreamingProcessor::take_burst_room`]).
const MESSAGES_FIRST_BLOCK: usize = CHAT_FIRST_BLOCK;
/// The room reserved once per `content_block_delta` frame beyond its string:
/// the event line, the keys and the delta's tag (138 bytes for the longest,
/// `input_json_delta` with a wide index) and a margin for the escapes a JSON
/// delta's quotes take.
const MESSAGES_DELTA_ROOM: usize = 192;
/// The room reserved once per whole-event frame (the message start and delta,
/// a block's start and stop, a ping, an error).
const MESSAGES_EVENT_ROOM: usize = 512;

impl StreamingProcessor {
    pub fn new(
        tool_parser_factory: ToolParserFactory,
        reasoning_parser_factory: ReasoningParserFactory,
        parser_resolver: utils::ParserResolver,
        backend_type: &'static str,
    ) -> Self {
        Self {
            tool_parser_factory,
            reasoning_parser_factory,
            parser_resolver,
            backend_type,
        }
    }

    /// Process streaming chat response and return SSE response
    ///
    /// This is the high-level entry point for streaming responses, handling:
    /// - Channel creation
    /// - Building the reading of the engine's answer, which the response
    ///   body drives (see `DrivenBody`)
    /// - SSE response building
    ///
    /// The `load_guards` (and the reservation's safety net) ride in the
    /// response body, released when it is dropped: at the stream's end or
    /// the client's disconnect.
    #[expect(clippy::too_many_arguments)]
    #[expect(
        clippy::unused_async,
        reason = "async for API consistency with the collected-response entry points: the stages await either"
    )]
    pub async fn process_streaming_response(
        self: Arc<Self>,
        execution_result: context::ExecutionResult,
        mut chat_request: ChatResponseSpec,
        dispatch: context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        skip_special_tokens: bool,
        reservation: Option<Arc<SharedReservationHandle>>,
        load_guards: Option<context::LoadGuards>,
        source: utils::StreamSource,
    ) -> Response {
        let source = source.with_backend(self.backend_type);
        let guards = body_guards(load_guards, reservation.as_ref());
        use bytes::Bytes;

        // A wire that bounds its events' delta sizes (MiniMax's) has the
        // channel re-chunked on its way out by its own numbers: the HTTP
        // relay re-slices the upstream body, here the gateway encodes the
        // frames itself.
        let rechunk = chat_request.wire.rechunk_policy();

        // The request's wait ahead of the dispatch the stream's clocks start
        // at, read here: the reading runs outside the request's scope (see
        // `context::dispatch_wait`).
        let dispatch_wait = context::dispatch_wait(generation_start(&execution_result));
        // The body's channel: the reading parks on it until the body took
        // the frame before (see `driven_channel`).
        let (tx, rx) = driven_channel();
        // Read for this client: the moment the response body is dropped, the
        // request is aborted on the engine (see `ProtoStream::until_client_gone`).
        let execution_result = execution_result.until_client_gone(&tx, &dispatch.request_id);

        // The reading of the engine's answer, by execution mode; the response
        // body drives it (see `DrivenBody`), so its frames reach the
        // connection from the task that polls the body.
        let reading: Reading = match execution_result {
            context::ExecutionResult::Single {
                stream,
                dispatch_start,
            } => {
                let processor = self.clone();
                let tokenizer_clone = tokenizer.clone();
                let table = chat_request.symphony.as_ref().map(Assignment::table);
                // The request's span, for the line a failure writes: the
                // reading runs outside it.
                let span = Span::current();
                Box::pin(async move {
                    // The request's reading, isolated: a panic in it ends
                    // this response with an error event and `[DONE]`, not
                    // the task polling the body (see `utils::isolation`).
                    let result = isolated(processor.process_streaming_chunks_inner(
                        dispatch_start,
                        dispatch_wait,
                        stream,
                        &dispatch,
                        tokenizer_clone,
                        skip_special_tokens,
                        &mut chat_request,
                        &tx,
                        None,
                        reservation,
                    ))
                    .await
                    .unwrap_or_else(|panicked| Err(panicked.read_by(table).into()));

                    if let Err(failure) = &result {
                        utils::send_stream_failure(&tx, failure, &source)
                            .instrument(span)
                            .await;
                    }

                    let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                    ReadingEnd::of(&result)
                })
            }
            context::ExecutionResult::PrefillDecode {
                prefill,
                decode,
                prefill_guards,
                pd_timing,
                // Chat streaming does not emit prompt logprobs.
                prefill_input_logprobs: _,
            } => {
                let processor = self.clone();
                let tokenizer_clone = tokenizer.clone();
                let table = chat_request.symphony.as_ref().map(Assignment::table);
                let span = Span::current();
                Box::pin(async move {
                    let result = isolated(processor.process_prefill_decode_streaming_chunks(
                        prefill,
                        *decode,
                        &dispatch,
                        tokenizer_clone,
                        skip_special_tokens,
                        &mut chat_request,
                        &tx,
                        pd_timing,
                        dispatch_wait,
                        prefill_guards,
                        reservation,
                    ))
                    .await
                    .unwrap_or_else(|panicked| Err(panicked.read_by(table).into()));

                    if let Err(failure) = &result {
                        utils::send_stream_failure(&tx, failure, &source)
                            .instrument(span)
                            .await;
                    }

                    let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                    ReadingEnd::of(&result)
                })
            }
            context::ExecutionResult::Embedding { .. } => Box::pin(async move {
                utils::send_error_sse(
                    &tx,
                    "Embeddings not supported in streaming mode",
                    "invalid_request_error",
                )
                .await;
                let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                ReadingEnd::Failed
            }),
            // Batch results exist only on the completions pipeline.
            context::ExecutionResult::Batch { .. } => Box::pin(async move {
                utils::send_error_sse(
                    &tx,
                    "Batched results not supported in chat streaming",
                    "invalid_request_error",
                )
                .await;
                let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                ReadingEnd::Failed
            }),
        };

        // Return SSE response; its body holds the guards for as long as it lives.
        build_sse_response_driven_with(reading, rx, guards, |stream| match rechunk {
            Some(policy) => build_sse_response_from_stream(sse_rechunk::rechunk_stream(
                policy,
                stream,
                sse_rechunk::NoopObserver,
            )),
            None => build_sse_response_from_stream(stream),
        })
    }

    /// Process streaming chunks from a single stream (Regular mode)
    #[cfg(any(test, feature = "test-util"))]
    #[expect(clippy::too_many_arguments)]
    pub async fn process_streaming_chunks(
        &self,
        grpc_stream: ProtoStream,
        dispatch: context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        stop_params: (Option<StringOrArray>, Option<Vec<u32>>, bool, bool, bool),
        mut original_request: ChatResponseSpec,
        tx: &SseSender,
        reservation: Option<Arc<SharedReservationHandle>>,
    ) -> Result<(), utils::StreamFailure> {
        // The stream reads its stop rules from the spec.
        let (stop, stop_token_ids, skip_special_tokens, no_stop_trim, ignore_eos) = stop_params;
        original_request.stop = stop;
        original_request.stop_token_ids = stop_token_ids;
        original_request.no_stop_trim = no_stop_trim;
        original_request.ignore_eos = ignore_eos;
        self.process_streaming_chunks_inner(
            Instant::now(),
            None,
            grpc_stream,
            &dispatch,
            tokenizer,
            skip_special_tokens,
            &mut original_request,
            tx,
            None,
            reservation,
        )
        .await
    }

    /// Inner implementation shared by single-mode and PD prefill/decode streaming.
    /// `pd_timing` is `Some` only in PD mode and yields honest PD TTFT
    /// (prefill start to first decode token). `dispatch_wait` is the request's
    /// wait ahead of the dispatch at `start_time`, read by the entry point
    /// inside the request's scope (see [`context::dispatch_wait`]).
    ///
    /// The stream is a [`ChatStream`]: its set-up, the loop over the engine's
    /// messages, the parser flush, the finish chunks, the usage chunk and the
    /// settlement are its methods, run here in that order.
    ///
    /// The dispatch record and the spec are borrowed from the caller, whose
    /// future holds each once: an argument an async fn takes by value and
    /// keeps across an await lies in its future twice, as the argument and as
    /// the local it is moved into.
    #[expect(clippy::too_many_arguments)]
    async fn process_streaming_chunks_inner(
        &self,
        start_time: Instant,
        dispatch_wait: context::DispatchWait,
        mut grpc_stream: ProtoStream,
        dispatch: &context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        skip_special_tokens: bool,
        original_request: &mut ChatResponseSpec,
        tx: &SseSender,
        pd_timing: Option<context::PdTiming>,
        reservation: Option<Arc<SharedReservationHandle>>,
    ) -> Result<(), utils::StreamFailure> {
        // The stream owns the rendered prompt a request asked back and lets
        // it go with its first opening chunk; the spec is only read from here.
        let prompt_text = original_request.prompt_text.take();
        let mut stream = ChatStream::open(
            self,
            dispatch,
            tokenizer,
            skip_special_tokens,
            original_request,
            tx,
            pd_timing,
            start_time,
            dispatch_wait,
            prompt_text,
        );
        stream.read_engine(&mut grpc_stream).await?;
        // The stream's verdict, before the engine side is released.
        let client_left = grpc_stream.client_left();
        stream.release_engine(grpc_stream, metrics_labels::ENDPOINT_CHAT);
        // Nothing reaches a client that left, so its read ends with `Ok`
        // here; a sender closed between the read and the sends fails them.
        // Either way the reservation is settled with the stream's actual
        // usage first, and a failed terminal send records no completion
        // metric (the caller records the failure).
        let terminal = if client_left {
            Ok(())
        } else {
            async {
                let usage = stream.usage_snapshot();
                stream.flush_parsers(usage.as_ref()).await?;
                let final_usage = stream.final_usage();
                stream
                    .send_finish_chunks(final_usage.as_ref(), usage.as_ref())
                    .await?;
                stream.write_usage_chunk(final_usage.as_ref());
                // The closing chunks leave here, as one frame.
                StreamingProcessor::flush_chunks(stream.tx, &mut stream.sse_buffer)
                    .await
                    .map_err(utils::StreamFailure::from)
            }
            .await
        };

        stream
            .settle_and_record(reservation, client_left || terminal.is_err())
            .await;
        terminal
    }

    /// Process prefill/decode streaming chunks (prefill + decode) - PD mode
    ///
    /// The dispatch record and the spec are borrowed from the caller, as the
    /// inner body borrows them: the stream's future holds each once.
    #[expect(clippy::too_many_arguments)]
    pub async fn process_prefill_decode_streaming_chunks(
        &self,
        mut prefill_stream: ProtoStream,
        decode_stream: ProtoStream,
        dispatch: &context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        skip_special_tokens: bool,
        original_request: &mut ChatResponseSpec,
        tx: &SseSender,
        pd_timing: context::PdTiming,
        dispatch_wait: context::DispatchWait,
        prefill_guards: Vec<Option<PrefillLoadGuard>>,
        reservation: Option<Arc<SharedReservationHandle>>,
    ) -> Result<(), utils::StreamFailure> {
        // Phase 1.5: Drain prefill stream. Streaming chat does not emit prompt
        // logprobs, but the Prefill reservation must end with this phase, and
        // the client's prompt-side usage is the prefill side's.
        let prefill_cached_tokens = drain_prefill(
            &mut prefill_stream,
            prefill_guards,
            true,
            StreamedAnswer,
            |_| {},
        )
        .await
        .map_err(utils::StreamFailure::prefill)?;
        let decode_stream = decode_stream.decode_side(prefill_cached_tokens);

        // Phase 2-5: Process decode stream (same as single mode). Pass pd_timing
        // so the first decode token yields honest PD TTFT.
        // Note: decode_stream will be marked completed inside process_streaming_chunks
        let result = self
            .process_streaming_chunks_inner(
                pd_timing.prefill_start,
                dispatch_wait,
                decode_stream,
                dispatch,
                tokenizer,
                skip_special_tokens,
                original_request,
                tx,
                Some(pd_timing),
                reservation,
            )
            .await;

        // The prefill stream is marked completed after the decode's read ended
        // well: a decode that failed leaves both streams to abort on drop; a
        // client that left ends the read with `Ok` too, its decode stream
        // aborting the request on drop, the prefill's own request complete.
        if result.is_ok() {
            prefill_stream.mark_completed();
        }

        result
    }

    /// Process streaming generate response and return SSE response
    ///
    /// Simpler than chat - no tool/reasoning parsing, just text accumulation
    ///
    /// The `load_guards` (and the reservation's safety net) ride in the
    /// response body, released when it is dropped: at the stream's end or
    /// the client's disconnect.
    #[expect(clippy::too_many_arguments)]
    #[expect(
        clippy::unused_async,
        reason = "async for API consistency with the collected-response entry points: the stages await either"
    )]
    pub async fn process_streaming_generate(
        self: Arc<Self>,
        execution_result: context::ExecutionResult,
        generate_request: GenerateResponseSpec,
        dispatch: context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        reservation: Option<Arc<SharedReservationHandle>>,
        load_guards: Option<context::LoadGuards>,
        source: utils::StreamSource,
    ) -> Response {
        let source = source.with_backend(self.backend_type);
        let guards = body_guards(load_guards, reservation.as_ref());
        // The request's wait ahead of the dispatch the stream's clocks start
        // at, read here: the reading runs outside the request's scope (see
        // `context::dispatch_wait`).
        let dispatch_wait = context::dispatch_wait(generation_start(&execution_result));
        // The body's channel (see `driven_channel`).
        let (tx, rx) = driven_channel();
        // Read for this client: the moment the response body is dropped, the
        // request is aborted on the engine (see `ProtoStream::until_client_gone`).
        let execution_result = execution_result.until_client_gone(&tx, &dispatch.request_id);

        // Build context once, for the reading
        let ctx = GenerateStreamContext {
            request_id: dispatch.request_id.clone(),
            weight_version: dispatch
                .weight_version
                .clone()
                .unwrap_or_else(|| "default".to_string()),
            return_logprob: generate_request.return_logprob,
            backend_type: self.backend_type,
            model: dispatch.model.clone(),
            expected_choices: generate_request.expected_choices,
            dispatch_wait,
        };

        // The reading of the engine's answer, by execution mode; the response
        // body drives it (see `DrivenBody`).
        let reading: Reading = match execution_result {
            context::ExecutionResult::Single {
                stream,
                dispatch_start,
            } => {
                let tokenizer = tokenizer.clone();
                Box::pin(async move {
                    // The request's reading, isolated: a panic in it ends
                    // this response with an error event and `[DONE]`, not
                    // the task polling the body (see `utils::isolation`).
                    let result = isolated(Self::process_generate_streaming_at(
                        dispatch_start,
                        tokenizer,
                        stream,
                        ctx,
                        &tx,
                        reservation,
                    ))
                    .await
                    .unwrap_or_else(|panicked| Err(panicked.into()));

                    if let Err(failure) = &result {
                        utils::send_stream_failure(&tx, failure, &source).await;
                    }

                    let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                    ReadingEnd::of(&result)
                })
            }
            context::ExecutionResult::PrefillDecode {
                prefill,
                decode,
                prefill_guards,
                pd_timing,
                prefill_input_logprobs,
            } => {
                // For PD mode, need to handle prefill stream for input_logprobs
                let tokenizer = tokenizer.clone();
                Box::pin(async move {
                    let result = isolated(Self::process_generate_prefill_decode_streaming(
                        tokenizer,
                        prefill,
                        *decode,
                        ctx,
                        &tx,
                        pd_timing,
                        prefill_input_logprobs,
                        prefill_guards,
                        reservation,
                    ))
                    .await
                    .unwrap_or_else(|panicked| Err(panicked.into()));

                    if let Err(failure) = &result {
                        utils::send_stream_failure(&tx, failure, &source).await;
                    }

                    let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                    ReadingEnd::of(&result)
                })
            }
            context::ExecutionResult::Embedding { .. } => Box::pin(async move {
                utils::send_error_sse(
                    &tx,
                    "Embeddings not supported in streaming generate",
                    "invalid_request_error",
                )
                .await;
                let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                ReadingEnd::Failed
            }),
            // Batch results exist only on the completions pipeline.
            context::ExecutionResult::Batch { .. } => Box::pin(async move {
                utils::send_error_sse(
                    &tx,
                    "Batched results not supported in streaming generate",
                    "invalid_request_error",
                )
                .await;
                let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                ReadingEnd::Failed
            }),
        };

        // Return SSE response
        build_sse_response_driven(reading, rx, guards)
    }

    /// Process streaming chunks for generate endpoint (no tool/reasoning parsing)
    /// TODO: add streaming logprob support
    #[cfg(any(test, feature = "test-util"))]
    async fn process_generate_streaming(
        tokenizer: Arc<dyn Tokenizer>,
        stream: ProtoStream,
        ctx: GenerateStreamContext,
        tx: &SseSender,
        reservation: Option<Arc<SharedReservationHandle>>,
    ) -> Result<(), utils::StreamFailure> {
        Self::process_generate_streaming_at(Instant::now(), tokenizer, stream, ctx, tx, reservation)
            .await
    }

    async fn process_generate_streaming_at(
        dispatch_start: Instant,
        tokenizer: Arc<dyn Tokenizer>,
        mut stream: ProtoStream,
        ctx: GenerateStreamContext,
        tx: &SseSender,
        reservation: Option<Arc<SharedReservationHandle>>,
    ) -> Result<(), utils::StreamFailure> {
        let start_time = Instant::now();
        let mut first_token_time: Option<Instant> = None;

        // Track state per index for n>1 case
        let mut choices: HashMap<u32, GenerateChoice> = HashMap::new();
        let mut usage = GenerateStreamUsage::default();
        // The frame being written: the events ready at one poll share it
        // (the packed read, as the chat, completion and Messages loops). It
        // starts with the chat stream's room, which a stream whose frames
        // stay small (an engine pacing its tokens, one event per frame; an
        // answer of a few tokens) keeps. Every generate event carries the
        // text so far, so a long answer's frames reach the flush bound: once
        // a full frame has left (`flush_generate_frame`), the first write
        // after it takes the room for two frames, or for a frame that left
        // larger than that room, its length plus one more bound (`write_generate_event`,
        // `FRAME_ROOM`): a burst writes at once, with the frame in flight,
        // into a fresh room, one allocation per frame and not one per event;
        // a paced engine writes 20 ms later, the frame dropped, into the
        // same allocation taken back in place.
        let mut sse_buffer = BytesMut::with_capacity(4096);
        let mut room_owed = 0;
        let mut first_token_out = false;

        loop {
            // The packed read (`StreamingProcessor::next_packed`): the events
            // ready at one poll share a frame; the first token's frame leaves
            // alone, before the engine is polled again, and this stream's
            // first frame is the first token's.
            let next = Self::next_packed(
                &mut stream,
                tx,
                &mut sse_buffer,
                &mut first_token_out,
                first_token_time.is_some(),
                true,
            )
            .await?;
            let Some(response) = next else {
                break;
            };
            let gen_response = match response {
                Ok(response) => response,
                Err(e) => {
                    // What was produced before the failure still goes out.
                    Self::flush_chunks(tx, &mut sse_buffer).await?;
                    return Err(utils::StreamFailure::upstream(e, usage.completion_total()));
                }
            };

            // The message's processing; a failure inside it returns after the
            // chunks written ahead of it have left, as an upstream failure does.
            let read: Result<(), String> = async {
                match gen_response.into_response() {
                    ProtoResponseVariant::Chunk(chunk) => {
                        // Track TTFT immediately on first chunk received from backend
                        if first_token_time.is_none() {
                            first_token_time = Some(Instant::now());
                        }

                        let index = chunk.index();

                        let current_completion_tokens = usage.record_chunk(&chunk);

                        // Decode through the choice's sequence so a character can
                        // span engine chunks, as it can on the chat path.
                        let weight_version = effective_weight_version(
                            chunk.weight_version(),
                            Some(ctx.weight_version.as_str()),
                        );
                        let choice = choices.entry(index).or_insert_with(|| {
                            GenerateChoice::new(
                                &ctx.request_id,
                                index,
                                Arc::clone(&tokenizer),
                                &ctx.weight_version,
                            )
                        });
                        choice.append_tokens(chunk.token_ids())?;
                        choice.record_chunk(&chunk, current_completion_tokens, weight_version);

                        // The streaming response chunk (the engine's own format)
                        let chunk_response = GenerateEvent {
                            text: &choice.text,
                            output_ids: chunk.token_ids(),
                            meta_info: GenerateMetaInfo {
                                id: &choice.id,
                                finish_reason: None,
                                prompt_tokens: chunk.prompt_tokens(),
                                weight_version,
                                logprobs: None,
                                completion_tokens: current_completion_tokens,
                                cached_tokens: chunk.cached_tokens(),
                                reasoning_tokens: chunk
                                    .reasoning_tokens()
                                    .min(current_completion_tokens),
                                e2e_latency: None,
                            },
                            index,
                        };

                        Self::write_generate_event(
                            &mut sse_buffer,
                            &mut room_owed,
                            &chunk_response,
                            "chunk",
                        )?;
                        Self::flush_generate_frame(tx, &mut sse_buffer, &mut room_owed)
                            .await
                            .map_err(|()| "Failed to send chunk".to_string())?;
                    }
                    ProtoResponseVariant::Complete(complete) => {
                        let index = complete.index();
                        let completion_tokens = usage.record_complete(&complete);
                        let choice = choices.entry(index).or_insert_with(|| {
                            GenerateChoice::new(
                                &ctx.request_id,
                                index,
                                Arc::clone(&tokenizer),
                                &ctx.weight_version,
                            )
                        });
                        choice.finish()?;
                        let e2e_latency = start_time.elapsed().as_secs_f64();

                        // Send final chunk with finish_reason
                        let output_ids = complete.output_ids();
                        let finish_response = GenerateEvent {
                            text: &choice.text,
                            output_ids: &output_ids[output_ids.len().saturating_sub(1)..],
                            meta_info: GenerateMetaInfo {
                                id: &choice.id,
                                finish_reason: Some(utils::parse_finish_reason(
                                    complete.finish_reason(),
                                    complete.completion_tokens(),
                                )),
                                prompt_tokens: complete.prompt_tokens(),
                                weight_version: effective_weight_version(
                                    complete.weight_version(),
                                    Some(ctx.weight_version.as_str()),
                                ),
                                logprobs: None,
                                completion_tokens,
                                cached_tokens: complete.cached_tokens(),
                                reasoning_tokens: complete
                                    .reasoning_tokens()
                                    .min(completion_tokens),
                                e2e_latency: Some(e2e_latency),
                            },
                            index,
                        };

                        Self::write_generate_event(
                            &mut sse_buffer,
                            &mut room_owed,
                            &finish_response,
                            "finish",
                        )?;
                        Self::flush_generate_frame(tx, &mut sse_buffer, &mut room_owed)
                            .await
                            .map_err(|()| "Failed to send finish chunk".to_string())?;

                        // Continue to process all completions if n>1
                    }
                    ProtoResponseVariant::None => {}
                }
                Ok(())
            }
            .await;
            if let Err(failure) = read {
                Self::flush_chunks(tx, &mut sse_buffer).await?;
                return Err(failure.into());
            }
        }
        // A clean transport end has no Complete frame to carry text the
        // decoder still holds. Send that text as one last cumulative chunk.
        if !stream.client_left() {
            for (&index, choice) in &mut choices {
                let wrote_tail = match Self::write_finished_generate_choice(
                    &mut sse_buffer,
                    &mut room_owed,
                    choice,
                    index,
                    None,
                ) {
                    Ok(wrote_tail) => wrote_tail,
                    Err(failure) => {
                        Self::flush_chunks(tx, &mut sse_buffer).await?;
                        return Err(failure.into());
                    }
                };
                if !wrote_tail {
                    continue;
                }
                Self::flush_generate_frame(tx, &mut sse_buffer, &mut room_owed)
                    .await
                    .map_err(|()| "Failed to send chunk".to_string())?;
            }
        }
        // The frame being written leaves at the read's end; a client that
        // left gets nothing more (as on the chat path).
        if !stream.client_left() {
            Self::flush_chunks(tx, &mut sse_buffer).await?;
        }

        // Mark stream as completed successfully to prevent abort on drop
        stream.mark_completed();

        // Record streaming metrics
        let counts = usage.counts();
        usage.settle(reservation, ctx.expected_choices).await;
        // The read ended with the client's leaving, not with the engine's end:
        // no terminal router metric for it, as the HTTP router has none for a
        // disconnect (neither a completed request nor a failure).
        if stream.client_left() {
            return Ok(());
        }
        Self::record_generate_metrics(dispatch_start, first_token_time, counts, &ctx);

        Ok(())
    }

    /// Process prefill/decode streaming for generate endpoint (PD mode with logprobs support)
    #[expect(
        clippy::too_many_arguments,
        reason = "streaming PD generate keeps phase streams, metadata, guards and reservation separate"
    )]
    async fn process_generate_prefill_decode_streaming(
        tokenizer: Arc<dyn Tokenizer>,
        mut prefill_stream: ProtoStream,
        decode_stream: ProtoStream,
        ctx: GenerateStreamContext,
        tx: &SseSender,
        pd_timing: context::PdTiming,
        prefill_input_logprobs: Option<ProtoInputLogProbs<'static>>,
        prefill_guards: Vec<Option<PrefillLoadGuard>>,
        reservation: Option<Arc<SharedReservationHandle>>,
    ) -> Result<(), utils::StreamFailure> {
        // Drain prefill stream. Collect input_logprobs only when requested.
        // Sequential PD drained the stream in the execution stage, so its
        // logprobs arrive via `prefill_input_logprobs` instead.
        let mut input_token_logprobs = if ctx.return_logprob {
            prefill_input_logprobs
                .as_ref()
                .map(utils::convert_generate_input_logprobs)
        } else {
            None
        };
        let prefill_cached_tokens = drain_prefill(
            &mut prefill_stream,
            prefill_guards,
            true,
            StreamedAnswer,
            |complete| {
                if ctx.return_logprob && input_token_logprobs.is_none() {
                    input_token_logprobs = complete
                        .input_logprobs()
                        .as_ref()
                        .map(utils::convert_generate_input_logprobs);
                }
            },
        )
        .await
        .map_err(utils::StreamFailure::prefill)?;
        // The client's prompt-side usage is the prefill side's.
        let decode_stream = decode_stream.decode_side(prefill_cached_tokens);

        // Process decode stream with input_logprobs prepended. Pass pd_timing so
        // the first decode token yields honest PD TTFT.
        // Note: decode_stream will be marked completed inside the function
        let result = Self::process_generate_streaming_with_input_logprobs(
            tokenizer,
            decode_stream,
            ctx,
            input_token_logprobs,
            tx,
            Some(pd_timing),
            reservation,
        )
        .await;

        // The prefill stream is marked completed after the decode's read ended
        // well: a decode that failed leaves both streams to abort on drop; a
        // client that left ends the read with `Ok` too, its decode stream
        // aborting the request on drop, the prefill's own request complete.
        if result.is_ok() {
            prefill_stream.mark_completed();
        }

        result
    }

    /// Process generate streaming with optional input_logprobs
    async fn process_generate_streaming_with_input_logprobs(
        tokenizer: Arc<dyn Tokenizer>,
        mut stream: ProtoStream,
        ctx: GenerateStreamContext,
        input_token_logprobs: Option<Vec<Vec<Option<f64>>>>,
        tx: &SseSender,
        pd_timing: Option<context::PdTiming>,
        reservation: Option<Arc<SharedReservationHandle>>,
    ) -> Result<(), utils::StreamFailure> {
        let start_time = Instant::now();
        // The stream's one anchor: the prefill dispatch of a disaggregated
        // pair, else this read. `start_time` itself stays the response's
        // e2e clock.
        let stream_base = pd_timing
            .as_ref()
            .map_or(start_time, |timing| timing.prefill_start);
        let mut first_token_time: Option<Instant> = None;

        // Track state per index for n>1 case
        let mut choices: HashMap<u32, GenerateChoice> = HashMap::new();
        // The prompt's rows as the JSON text every event carries, written
        // once; the rows themselves are read no more.
        let input_logprobs_text = prompt_logprobs_text(input_token_logprobs.as_deref());
        drop(input_token_logprobs);
        let mut accumulated_output_logprobs: HashMap<u32, LogprobRowsText> = HashMap::new();
        let mut usage = GenerateStreamUsage::default();
        // The frame being written: the events ready at one poll share it
        // (the packed read, as the chat, completion and Messages loops). It
        // starts with the chat stream's room, which a stream whose frames
        // stay small (an engine pacing its tokens, one event per frame; an
        // answer of a few tokens) keeps. Every generate event carries the
        // text so far, so a long answer's frames reach the flush bound: once
        // a full frame has left (`flush_generate_frame`), the first write
        // after it takes the room for two frames, or for a frame that left
        // larger than that room, its length plus one more bound (`write_generate_event`,
        // `FRAME_ROOM`): a burst writes at once, with the frame in flight,
        // into a fresh room, one allocation per frame and not one per event;
        // a paced engine writes 20 ms later, the frame dropped, into the
        // same allocation taken back in place.
        let mut sse_buffer = BytesMut::with_capacity(4096);
        let mut room_owed = 0;
        let mut first_token_out = false;

        loop {
            // The packed read (`StreamingProcessor::next_packed`): the events
            // ready at one poll share a frame; the first token's frame leaves
            // alone, before the engine is polled again, and this stream's
            // first frame is the first token's.
            let next = Self::next_packed(
                &mut stream,
                tx,
                &mut sse_buffer,
                &mut first_token_out,
                first_token_time.is_some(),
                true,
            )
            .await?;
            let Some(response) = next else {
                break;
            };
            let gen_response = match response {
                Ok(response) => response,
                Err(e) => {
                    // What was produced before the failure still goes out.
                    Self::flush_chunks(tx, &mut sse_buffer).await?;
                    return Err(utils::StreamFailure::upstream(e, usage.completion_total()));
                }
            };

            // The message's processing; a failure inside it returns after the
            // chunks written ahead of it have left, as an upstream failure does.
            let read: Result<(), String> = async {
                match gen_response.into_response() {
                    ProtoResponseVariant::Chunk(chunk) => {
                        // Track TTFT immediately on first chunk received from backend
                        if first_token_time.is_none() {
                            first_token_time = Some(Instant::now());
                            if let Some(timing) = &pd_timing {
                                timing.record_first_decode_token(ctx.backend_type, &ctx.model);
                            }
                        }

                        let index = chunk.index();

                        let current_completion_tokens = usage.record_chunk(&chunk);

                        // Decode through the choice's sequence so a character can
                        // span engine chunks (see `process_generate_streaming`).
                        let weight_version = effective_weight_version(
                            chunk.weight_version(),
                            Some(ctx.weight_version.as_str()),
                        );
                        let choice = choices.entry(index).or_insert_with(|| {
                            GenerateChoice::new(
                                &ctx.request_id,
                                index,
                                Arc::clone(&tokenizer),
                                &ctx.weight_version,
                            )
                        });
                        choice.append_tokens(chunk.token_ids())?;
                        choice.record_chunk(&chunk, current_completion_tokens, weight_version);

                        // Handle output logprobs by the stream's chunk semantics:
                        // cumulative chunks replace, delta chunks accumulate.
                        if let Some(output_logprobs) = chunk.output_logprobs() {
                            let rows = accumulated_output_logprobs.entry(index).or_default();
                            if chunk.chunk_semantics().is_delta() {
                                // Delta - extend existing logprobs
                                rows.extend(&utils::convert_generate_output_logprobs(
                                    output_logprobs,
                                ));
                            } else {
                                // Cumulative - replace
                                rows.replace(output_logprobs);
                            }
                        }

                        // The streaming response chunk with the accumulated logprobs
                        let current_output_logprobs = accumulated_output_logprobs
                            .get(&index)
                            .map_or(NO_LOGPROB_ROWS, LogprobRowsText::as_bytes);

                        let chunk_response = GenerateEvent {
                            text: &choice.text,
                            output_ids: chunk.token_ids(),
                            meta_info: GenerateMetaInfo {
                                id: &choice.id,
                                finish_reason: None,
                                prompt_tokens: chunk.prompt_tokens(),
                                weight_version,
                                logprobs: Some(GenerateLogprobs {
                                    input_token_logprobs: &input_logprobs_text,
                                    output_token_logprobs: current_output_logprobs,
                                }),
                                completion_tokens: current_completion_tokens,
                                cached_tokens: chunk.cached_tokens(),
                                reasoning_tokens: chunk
                                    .reasoning_tokens()
                                    .min(current_completion_tokens),
                                e2e_latency: None,
                            },
                            index,
                        };

                        Self::write_generate_event(
                            &mut sse_buffer,
                            &mut room_owed,
                            &chunk_response,
                            "chunk",
                        )?;
                        Self::flush_generate_frame(tx, &mut sse_buffer, &mut room_owed)
                            .await
                            .map_err(|()| "Failed to send chunk".to_string())?;
                    }
                    ProtoResponseVariant::Complete(complete) => {
                        let index = complete.index();
                        let completion_tokens = usage.record_complete(&complete);
                        let choice = choices.entry(index).or_insert_with(|| {
                            GenerateChoice::new(
                                &ctx.request_id,
                                index,
                                Arc::clone(&tokenizer),
                                &ctx.weight_version,
                            )
                        });
                        choice.finish()?;
                        let final_output_logprobs = accumulated_output_logprobs
                            .get(&index)
                            .map_or(NO_LOGPROB_ROWS, LogprobRowsText::as_bytes);
                        let e2e_latency = start_time.elapsed().as_secs_f64();

                        // Parse finish_reason
                        let finish_reason = utils::parse_finish_reason(
                            complete.finish_reason(),
                            complete.completion_tokens(),
                        );

                        // Send final chunk with finish_reason
                        let output_ids = complete.output_ids();
                        let finish_response = GenerateEvent {
                            text: &choice.text,
                            output_ids: &output_ids[output_ids.len().saturating_sub(1)..],
                            meta_info: GenerateMetaInfo {
                                id: &choice.id,
                                finish_reason: Some(finish_reason),
                                prompt_tokens: complete.prompt_tokens(),
                                weight_version: effective_weight_version(
                                    complete.weight_version(),
                                    Some(ctx.weight_version.as_str()),
                                ),
                                logprobs: Some(GenerateLogprobs {
                                    input_token_logprobs: &input_logprobs_text,
                                    output_token_logprobs: final_output_logprobs,
                                }),
                                completion_tokens,
                                cached_tokens: complete.cached_tokens(),
                                reasoning_tokens: complete
                                    .reasoning_tokens()
                                    .min(completion_tokens),
                                e2e_latency: Some(e2e_latency),
                            },
                            index,
                        };

                        Self::write_generate_event(
                            &mut sse_buffer,
                            &mut room_owed,
                            &finish_response,
                            "finish",
                        )?;
                        Self::flush_generate_frame(tx, &mut sse_buffer, &mut room_owed)
                            .await
                            .map_err(|()| "Failed to send finish chunk".to_string())?;

                        // Continue to process all completions if n>1
                    }
                    ProtoResponseVariant::None => {}
                }
                Ok(())
            }
            .await;
            if let Err(failure) = read {
                Self::flush_chunks(tx, &mut sse_buffer).await?;
                return Err(failure.into());
            }
        }
        // A clean transport end has no Complete frame to carry text the
        // decoder still holds. Send that text as one last cumulative chunk.
        if !stream.client_left() {
            for (&index, choice) in &mut choices {
                let current_output_logprobs = accumulated_output_logprobs
                    .get(&index)
                    .map_or(NO_LOGPROB_ROWS, LogprobRowsText::as_bytes);
                let wrote_tail = match Self::write_finished_generate_choice(
                    &mut sse_buffer,
                    &mut room_owed,
                    choice,
                    index,
                    Some(GenerateLogprobs {
                        input_token_logprobs: &input_logprobs_text,
                        output_token_logprobs: current_output_logprobs,
                    }),
                ) {
                    Ok(wrote_tail) => wrote_tail,
                    Err(failure) => {
                        Self::flush_chunks(tx, &mut sse_buffer).await?;
                        return Err(failure.into());
                    }
                };
                if !wrote_tail {
                    continue;
                }
                Self::flush_generate_frame(tx, &mut sse_buffer, &mut room_owed)
                    .await
                    .map_err(|()| "Failed to send chunk".to_string())?;
            }
        }
        // The frame being written leaves at the read's end; a client that
        // left gets nothing more (as on the chat path).
        if !stream.client_left() {
            Self::flush_chunks(tx, &mut sse_buffer).await?;
        }

        // Mark stream as completed successfully to prevent abort on drop
        stream.mark_completed();

        // Record streaming metrics
        let counts = usage.counts();
        usage.settle(reservation, ctx.expected_choices).await;
        // The read ended with the client's leaving, not with the engine's end:
        // no terminal router metric for it, as the HTTP router has none for a
        // disconnect (neither a completed request nor a failure).
        if stream.client_left() {
            return Ok(());
        }
        Self::record_generate_metrics(stream_base, first_token_time, counts, &ctx);

        Ok(())
    }

    // ========================================================================
    // Helper Methods
    // ========================================================================

    /// The token and latency records of a generate stream at its end, from
    /// the tally's `counts`: the prompt and its cache hit once per request
    /// (the tally's, shared by every index), the completion tokens of every
    /// index. `stream_base` is the stream's one anchor, the RPC dispatch its
    /// caller handed in (the prefill dispatch for PD): headers may arrive
    /// with the first chunk, so TTFT and the generation duration run from it.
    fn record_generate_metrics(
        stream_base: Instant,
        first_token_time: Option<Instant>,
        counts: TokenCounts,
        ctx: &GenerateStreamContext,
    ) {
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: ctx.backend_type,
            model_id: &ctx.model,
            endpoint: metrics_labels::ENDPOINT_GENERATE,
            ttft: first_token_time.map(|t| t.duration_since(stream_base)),
            dispatch_wait: ctx.dispatch_wait.map(|waited| waited.since_entry),
            dispatch_wait_after_body: ctx.dispatch_wait.map(|waited| waited.since_body),
            generation_duration: stream_base.elapsed(),
            input_tokens: Some(u64::from(counts.prompt)),
            cached_tokens: Some(u64::from(counts.cached)),
            output_tokens: u64::from(counts.completion),
        });
    }

    /// Process a chunk of tokens through the stop decoder
    ///
    /// Decode errors are propagated instead of being treated as `Held`:
    /// swallowing them would drop the affected text while any configured
    /// stop sequence silently stops matching, letting the stream run on
    /// with missing output.
    fn process_chunk_tokens(
        stop_decoder: &mut StopSequenceDecoder,
        token_ids: &[u32],
    ) -> Result<(String, bool), String> {
        let mut chunk_text = String::new();

        for &token_id in token_ids {
            let step = stop_decoder
                .process_token_into(token_id, &mut chunk_text)
                .map_err(|e| format!("Stop decoder failed to process token {token_id}: {e}"))?;
            if step.stopped() {
                return Ok((chunk_text, true));
            }
        }
        Ok((chunk_text, false))
    }

    /// Helper: Process reasoning content in streaming mode
    /// `None` marks EOF and releases the parser's held text.
    /// Returns the normal text, the choice carrying the reasoning delta (if any),
    /// whether the parser is still inside reasoning, and how many of the chunk's
    /// `chunk_tokens` are reasoning tokens.
    #[expect(clippy::too_many_arguments)]
    fn process_reasoning_stream(
        &self,
        delta: Option<&str>,
        chunk_tokens: u32,
        index: u32,
        reasoning_parser: &mut Option<Box<dyn ReasoningParser>>,
        thinking_override: bool,
        think_in_prefill: bool,
        // A structured JSON response: a typed parser keeps its framing
        // spellings inside JSON strings.
        json_mode: bool,
        // Resolved once per request by the caller: re-resolving here could
        // disagree with the upfront availability check if the worker registry
        // changed mid-stream, turning the `expect` below into a panic.
        reasoning_parser_name: Option<&str>,
        model: &str,
    ) -> (String, Option<ChatStreamChoice>, bool, u32) {
        // Create fresh parser for this index (not pooled, to avoid state pollution)
        #[expect(
            clippy::expect_used,
            reason = "parser availability is checked upfront before streaming begins"
        )]
        let parser = reasoning_parser.get_or_insert_with(|| {
            let mut parser = utils::create_reasoning_parser(
                &self.reasoning_parser_factory,
                reasoning_parser_name,
                model,
            )
            .expect("Parser should be available - checked upfront");
            parser.set_json_mode(json_mode);
            if thinking_override {
                parser.mark_reasoning_started();
                if think_in_prefill {
                    parser.mark_think_start_stripped();
                }
            }
            parser
        });

        {
            let (parse_result, was_in_reasoning, in_reasoning) = {
                let was_in_reasoning = parser.is_in_reasoning();
                let result = match delta {
                    Some(text) => parser.parse_reasoning_streaming_incremental(text),
                    None => parser.flush(),
                };
                let in_reasoning = parser.is_in_reasoning();
                (result, was_in_reasoning, in_reasoning)
            };

            match parse_result {
                Ok(ParserResult {
                    reasoning_text,
                    normal_text,
                }) => {
                    // The chunk's tokens are reasoning when its text came out
                    // as reasoning or it stayed inside the block (text held
                    // back); the delimiters opening or closing the block are
                    // not, like the engines' own counts. A chunk that carries
                    // both reasoning and content splits by text share.
                    let reasoning_tokens = if reasoning_text.is_empty() {
                        if was_in_reasoning && in_reasoning {
                            chunk_tokens
                        } else {
                            0
                        }
                    } else {
                        // The reasoning text's share of the chunk's text: the
                        // whole chunk when it is all reasoning, less when the
                        // chunk also carries a delimiter or content. An
                        // approximation: the stream has the chunk's token count
                        // and its decoded text, not the offset of each token,
                        // which the non-streaming count attributes by.
                        let chunk_len = delta.map_or(0, str::len).max(1) as f64;
                        let share = reasoning_text.len() as f64 / chunk_len;
                        (f64::from(chunk_tokens) * share.min(1.0)).round() as u32
                    };
                    let choice = if reasoning_text.is_empty() {
                        None
                    } else {
                        Some(assistant_choice(index, None, Some(reasoning_text), None))
                    };
                    return (normal_text, choice, in_reasoning, reasoning_tokens);
                }
                Err(e) => {
                    warn!("Reasoning parsing error: {}", e);
                }
            }
        }

        (delta.unwrap_or_default().to_string(), None, false, 0)
    }

    /// Helper: Process specific function case - emit tool call deltas with arguments
    fn process_specific_function_stream(
        delta: &str,
        index: u32,
        has_tool_calls: &mut bool,
        tool_choice: Option<&ToolChoice>,
        model: &str,
        history_tool_calls_count: usize,
    ) -> Vec<ChatStreamChoice> {
        let mut chunks = Vec::new();

        if let Some(ToolChoice::Function { function, .. }) = tool_choice {
            let is_first_call = !*has_tool_calls;

            if is_first_call {
                // First chunk: send name and id
                *has_tool_calls = true;

                let tool_call_id = utils::generate_tool_call_id(
                    model,
                    &function.name,
                    0,
                    history_tool_calls_count,
                );

                chunks.push(assistant_choice(
                    index,
                    None,
                    None,
                    Some(vec![ToolCallDelta {
                        index: 0,
                        id: Some(tool_call_id),
                        tool_type: Some("function".to_string()),
                        function: Some(FunctionCallDelta {
                            name: Some(function.name.clone()),
                            arguments: None,
                        }),
                    }]),
                ));
            }

            // Emit arguments delta
            if !delta.is_empty() {
                chunks.push(assistant_choice(
                    index,
                    None,
                    None,
                    Some(vec![ToolCallDelta {
                        index: 0,
                        id: None,
                        tool_type: None,
                        function: Some(FunctionCallDelta {
                            name: None,
                            arguments: Some(delta.to_string()),
                        }),
                    }]),
                ));
            }
        }

        chunks
    }

    /// Helper: Process tool calls in streaming mode
    #[expect(clippy::too_many_arguments)]
    async fn process_tool_calls_stream(
        &self,
        delta: &str,
        index: u32,
        tool_parser: &mut Option<Box<dyn ToolParser>>,
        has_tool_calls: &mut bool,
        tools: &[Tool],
        // Resolved once per request by the caller (see process_reasoning_stream).
        tool_parser_name: Option<&str>,
        model: &str,
        history_tool_calls_count: usize,
        use_json_parser: bool,
        first_tool_call_only: bool,
        // A structured JSON response: a typed parser keeps its framing
        // spellings inside JSON strings.
        json_mode: bool,
    ) -> Vec<ChatStreamChoice> {
        let mut chunks = Vec::new();

        // Create fresh parser for this index (not pooled, to avoid state pollution)
        #[expect(
            clippy::expect_used,
            reason = "parser availability is checked upfront before streaming begins"
        )]
        let parser = tool_parser.get_or_insert_with(|| {
            let mut parser = if use_json_parser {
                utils::create_tool_parser(&self.tool_parser_factory, Some("json"), model)
                    .expect("JSON parser should be available")
            } else {
                utils::create_tool_parser(&self.tool_parser_factory, tool_parser_name, model)
                    .expect("Parser should be available - checked upfront")
            };
            parser.set_json_mode(json_mode);
            parser
        });

        {
            match parser.parse_incremental(delta, tools).await {
                Ok(StreamingParseResult {
                    normal_text,
                    mut calls,
                }) => {
                    if first_tool_call_only {
                        utils::keep_first_tool_call_items(&mut calls);
                    }
                    // Emit normal text if present
                    if !normal_text.is_empty() {
                        chunks.push(assistant_choice(index, Some(normal_text), None, None));
                    }

                    // Emit tool call chunks
                    for tool_call_item in calls {
                        *has_tool_calls = true;

                        let tool_call_id = if let Some(ref name) = tool_call_item.name {
                            Some(utils::generate_tool_call_id(
                                model,
                                name,
                                tool_call_item.tool_index,
                                history_tool_calls_count,
                            ))
                        } else {
                            None
                        };

                        let tool_call_delta = ToolCallDelta {
                            index: tool_call_item.tool_index as u32,
                            id: tool_call_id,
                            tool_type: if tool_call_item.name.is_some() {
                                Some("function".to_string())
                            } else {
                                None
                            },
                            function: Some(FunctionCallDelta {
                                name: tool_call_item.name,
                                arguments: if tool_call_item.parameters.is_empty() {
                                    None
                                } else {
                                    Some(tool_call_item.parameters)
                                },
                            }),
                        };

                        chunks.push(assistant_choice(
                            index,
                            None,
                            None,
                            Some(vec![tool_call_delta]),
                        ));
                    }

                    return chunks;
                }
                Err(e) => {
                    error!("Tool call parsing error: {}", e);
                }
            }
        }

        chunks
    }

    /// Write one chat chunk carrying `choice` into `buffer`. The buffer goes
    /// to the channel as one frame, without a copy, by [`Self::flush_chunks`]
    /// once the engine has nothing more ready (the chat loop's
    /// `read_engine`: the messages ready at one poll share a frame, after the
    /// first token's) and after the chunks that close the stream, or here
    /// once it holds [`CHUNK_FLUSH_BYTES`].
    async fn push_chunk<C: Serialize>(
        tx: &SseSender,
        buffer: &mut BytesMut,
        frame: &ChatChunkFrame,
        choice: &C,
        usage: Option<&Usage>,
        emit_usage_null: bool,
    ) -> Result<(), ()> {
        frame.write_chunk(buffer, choice, usage, emit_usage_null);
        Self::flush_when_full(tx, buffer).await
    }

    /// Hand the buffered chunks to the channel as one frame once they hold
    /// [`CHUNK_FLUSH_BYTES`], so one frame stays a bounded burst.
    async fn flush_when_full(tx: &SseSender, buffer: &mut BytesMut) -> Result<(), ()> {
        if buffer.len() >= CHUNK_FLUSH_BYTES {
            tx.send(Ok(buffer.split().freeze())).await.map_err(|_| ())?;
        }
        Ok(())
    }

    /// The generate loops' [`Self::flush_when_full`]: a full frame that
    /// leaves here holds the buffer's allocation until the connection has
    /// written it, so the room for the next frame is not taken now but owed
    /// (`room_owed`, in bytes) to the first write after it, see
    /// [`Self::write_generate_event`]. The room owed is [`FRAME_ROOM`], or, for
    /// a frame that left larger than that room (one event, the text so far),
    /// its length plus one more bound: the next event is about as large, so it
    /// still fits in one allocation. A frame leaves at the flush bound, so its
    /// length plus a bound is never under the room: frames up to the room keep
    /// the room's exact size.
    async fn flush_generate_frame(
        tx: &SseSender,
        buffer: &mut BytesMut,
        room_owed: &mut usize,
    ) -> Result<(), ()> {
        if buffer.len() >= CHUNK_FLUSH_BYTES {
            let frame = buffer.split().freeze();
            // A frame past the room is one event (the text so far) and the next
            // one is about as large: it gets its own length plus a bound. Any
            // other frame left at the flush bound and keeps the room as it is.
            *room_owed = if frame.len() > FRAME_ROOM {
                frame.len() + CHUNK_FLUSH_BYTES
            } else {
                FRAME_ROOM
            };
            tx.send(Ok(frame)).await.map_err(|_| ())?;
        }
        Ok(())
    }

    /// Write one generate event (`what`: its chunk or its finish) into
    /// `buffer` as its `data:` frame, straight into the frame being written:
    /// the bytes the shared SSE encoder makes, without the event-sized copy
    /// it hands back and without escaping the text so far again
    /// ([`GenerateEvent::write_into`]). A failed serialization
    /// leaves the buffer at the event's start, so the events ahead of it still
    /// leave whole. The frame leaves by [`Self::flush_generate_frame`] once it
    /// holds [`CHUNK_FLUSH_BYTES`], or by [`Self::flush_chunks`] at the read's
    /// end. The first write after a full frame left takes the room owed for
    /// the next frame (`room_owed`, see [`Self::flush_generate_frame`]): in
    /// place when the connection has dropped the sent frame by now (a paced
    /// engine), a fresh room while the frame is still in flight (a burst).
    fn write_generate_event(
        buffer: &mut BytesMut,
        room_owed: &mut usize,
        event: &GenerateEvent<'_>,
        what: &str,
    ) -> Result<(), String> {
        let room = std::mem::take(room_owed);
        if room > 0 {
            buffer.reserve(room);
        }
        let start = buffer.len();
        buffer.extend_from_slice(b"data: ");
        if let Err(error) = event.write_into(buffer) {
            buffer.truncate(start);
            return Err(format!("Failed to serialize generate {what}: {error}"));
        }
        buffer.extend_from_slice(b"\n\n");
        Ok(())
    }

    /// Finish one choice at clean EOF and write the cumulative chunk only
    /// when the decoder releases text.
    fn write_finished_generate_choice(
        buffer: &mut BytesMut,
        room_owed: &mut usize,
        choice: &mut GenerateChoice,
        index: u32,
        logprobs: Option<GenerateLogprobs<'_>>,
    ) -> Result<bool, String> {
        if !choice.finish()? {
            return Ok(false);
        }
        let tail_response = GenerateEvent {
            text: &choice.text,
            output_ids: &[],
            meta_info: GenerateMetaInfo {
                id: &choice.id,
                finish_reason: None,
                prompt_tokens: choice.prompt_tokens,
                weight_version: &choice.weight_version,
                logprobs,
                completion_tokens: choice.completion_tokens,
                cached_tokens: choice.cached_tokens,
                reasoning_tokens: choice.reasoning_tokens,
                e2e_latency: None,
            },
            index,
        };
        Self::write_generate_event(buffer, room_owed, &tail_response, "chunk")?;
        Ok(true)
    }

    /// Write the chunks Symphony's events make for the choice at `index`: the
    /// delta each event has, the chunk's logprobs on its first delta (or on an
    /// empty delta after them, when the events made none: a thought's opener
    /// alone, a call's end), as the engine's own server sends them. The
    /// `Finish` event writes nothing here: the finish chunk is the loop's, with
    /// the matched stop. The opening chunk carried the role, so the deltas do
    /// not repeat it, as the older path's do not (and are built without it, one
    /// allocation per delta saved). The step's events are consumed
    /// out of the buffer, which keeps its room for the next step: what an event
    /// owns moves into its chunk, and a text the event borrows from the delta
    /// is written from there, with no copy of its own. A bare text delta, the
    /// per-token case, is written in one pass ([`ChatChunkFrame::write_text_delta`];
    /// with the token's logprobs, [`ChatChunkFrame::write_text_delta_logprobs_view`],
    /// straight from the engine message's view, the chunk's logprobs riding on
    /// the step's first delta); every other chunk goes through serde.
    ///
    /// Returns whether the buffer reached its flush size, checked after every
    /// event: the caller then awaits the flush and calls again until the
    /// step's events (its `Drain`, which the caller holds across the flush -
    /// one dropped early would discard the rest) are exhausted, so one frame
    /// stays a bounded burst; a step whose frames fit makes one call and
    /// builds and moves no future.
    #[expect(clippy::too_many_arguments)]
    fn write_events(
        buffer: &mut BytesMut,
        frame: &ChatChunkFrame,
        index: u32,
        events: &mut std::vec::Drain<'_, Event<'_>>,
        mut provenance: Option<&mut Provenance>,
        logprobs: &mut Option<ProtoOutputLogProbs<'_>>,
        tokenizer: &Arc<dyn Tokenizer>,
        top_logprobs: Option<u32>,
        usage: Option<&Usage>,
        emit_usage_null: bool,
    ) -> bool {
        while let Some(event) = events.next() {
            let internal = provenance.as_deref_mut().and_then(|provenance| {
                let closing = match (&event, events.as_slice().first()) {
                    (
                        Event::ToolCallArguments { index, .. },
                        Some(Event::ToolCallEnd { index: end, .. }),
                    ) if index == end => events.next(),
                    _ => None,
                };
                provenance.observe(&event, closing.as_ref())
            });
            let Some(mut choice) = adapt::chat::into_delta_ref(index, event) else {
                continue;
            };
            if choice.finish_reason.is_some() {
                continue;
            }
            // The chunk's logprobs ride on the step's first delta: a bare text
            // delta writes them straight from the view; another shape carries
            // them converted, inside its serialized choice.
            if let Some(internal) = internal {
                choice.logprobs = logprobs.take().map(|view| {
                    utils::convert_proto_to_openai_logprobs(view, tokenizer, top_logprobs)
                });
                frame.write_chunk(
                    buffer,
                    &ChoiceWithInternalContent {
                        choice,
                        internal_content: [internal],
                    },
                    usage,
                    emit_usage_null,
                );
            } else if let Some((field, text)) = text_delta(&choice) {
                match logprobs.take() {
                    Some(view) => frame.write_text_delta_logprobs_view(
                        buffer,
                        index,
                        field,
                        text,
                        view,
                        utils::requested_alternatives(top_logprobs),
                        utils::token_decoder(tokenizer),
                        usage,
                        emit_usage_null,
                    ),
                    None => {
                        frame.write_text_delta(buffer, index, field, text, usage, emit_usage_null);
                    }
                }
            } else {
                choice.logprobs = logprobs.take().map(|view| {
                    utils::convert_proto_to_openai_logprobs(view, tokenizer, top_logprobs)
                });
                frame.write_chunk(buffer, &choice, usage, emit_usage_null);
            }
            if buffer.len() >= CHUNK_FLUSH_BYTES {
                return true;
            }
        }
        let leftover = logprobs
            .take()
            .map(|view| utils::convert_proto_to_openai_logprobs(view, tokenizer, top_logprobs));
        if utils::has_entries(leftover.as_ref()) {
            let mut choice = assistant_choice(index, None, None, None);
            choice.logprobs = leftover;
            frame.write_chunk(buffer, &choice, usage, emit_usage_null);
        }
        buffer.len() >= CHUNK_FLUSH_BYTES
    }

    /// Hand the buffered chunks, if any, to the channel as one frame.
    async fn flush_chunks(tx: &SseSender, buffer: &mut BytesMut) -> Result<(), String> {
        if buffer.is_empty() {
            return Ok(());
        }
        tx.send(Ok(buffer.split().freeze()))
            .await
            .map_err(|_| "Failed to send chunks".to_string())
    }

    /// The engine's next message as the packed loops read it (the
    /// completion and Messages streams; the chat loop keeps its own copy of
    /// the block, by measurement). The engine is polled once in place before
    /// the events written into `buffer` leave: a message it has ready joins
    /// the frame being written, so the messages ready at one poll leave as
    /// one frame; when it has none ready, the frame leaves before the reader
    /// parks, so no text waits for the engine. The frame carrying the first
    /// token leaves before the engine is polled again, whatever is ready
    /// behind it: the client's first token waits for nothing. The one poll
    /// registers the reader's wake where the message will come from; when
    /// the engine has nothing ready the frame leaves from inside that poll
    /// ([`Self::flush_in_poll`]) and the reader parks on its wake, so a
    /// stream whose engine paces its tokens costs one poll per message, as
    /// the plain read did; `next` resumes the read only after a flush that
    /// had to wait for the channel. `first_token_out` turns true once that
    /// frame has left (`first_token_seen`: the stream has produced its first
    /// token); the yields there hand the frame to the connection through the
    /// body driving this reading (see `DrivenBody`): one lets the body hand
    /// the frame out, a second lets the body answer the connection's next
    /// pull with pending, so the connection writes the frame before the
    /// reading runs on. The body yields once after its own first frame:
    /// where the first token's frame is that frame
    /// (`first_frame_is_first_token`: the completion stream, as the chat
    /// stream) one yield here makes the two; where it is not (the Messages
    /// stream, whose first frame is `message_start`) this read yields
    /// twice. One yield short, the connection pulls the reading's next
    /// frame first, and under a burst of engine messages that frame comes
    /// only when the burst has been read: the first token would reach the
    /// client behind the burst. A failed flush is the channel's end.
    async fn next_packed(
        grpc_stream: &mut ProtoStream,
        tx: &SseSender,
        buffer: &mut BytesMut,
        first_token_out: &mut bool,
        first_token_seen: bool,
        first_frame_is_first_token: bool,
    ) -> Result<Option<Result<ProtoGenerateResponse, tonic::Status>>, String> {
        let mut next = std::pin::pin!(grpc_stream.next());
        if !*first_token_out {
            let frame_out = !buffer.is_empty();
            Self::flush_chunks(tx, buffer).await?;
            if frame_out && first_token_seen {
                *first_token_out = true;
                tokio::task::yield_now().await;
                if !first_frame_is_first_token {
                    tokio::task::yield_now().await;
                }
            }
            return Ok(next.await);
        }
        let mut waiting = None;
        let polled = std::future::poll_fn(|cx| match next.as_mut().poll(cx) {
            Poll::Ready(item) => Poll::Ready(Ok(Some(item))),
            Poll::Pending => match Self::flush_in_poll(tx, buffer) {
                Ok(None) => Poll::Pending,
                Ok(Some(frame)) => {
                    waiting = Some(frame);
                    Poll::Ready(Ok(None))
                }
                Err(error) => Poll::Ready(Err(error)),
            },
        })
        .await?;
        if let Some(item) = polled {
            return Ok(item);
        }
        if let Some(frame) = waiting {
            tx.send(Ok(frame))
                .await
                .map_err(|_| "Failed to send chunks".to_string())?;
        }
        Ok(next.await)
    }

    /// The room of a burst's frame, taken in one step by the chat loop and
    /// the Messages loop (`ChatStream::read_engine`,
    /// `MessagesStream::read_engine`): a message ready with
    /// [`CHAT_BURST_MARK`] unsent is a burst's and its frame is on the way to
    /// the flush bound, so the buffer takes [`CHAT_BURST_ROOM`] at once;
    /// doubled up from the stream's first block, the frame was copied at
    /// every step. A paced engine's frame has left before its next message:
    /// it stays under the mark and the stream keeps its first block.
    #[inline]
    fn take_burst_room(buffer: &mut BytesMut) {
        let unsent = buffer.len();
        if unsent >= CHAT_BURST_MARK {
            buffer.reserve(CHAT_BURST_ROOM.saturating_sub(unsent));
        }
    }

    /// The flush of the frame being written from inside the poll that found
    /// the engine with nothing ready: the frame takes a free slot of the
    /// channel without a wait, so the reader parks on that one poll's wake.
    /// `None` once the frame has left, or when there was none to send; the
    /// frame back when the channel has no free slot (the connection behind),
    /// for the caller to send with a wait. A closed channel is the client's
    /// end.
    fn flush_in_poll(tx: &SseSender, buffer: &mut BytesMut) -> Result<Option<Bytes>, String> {
        if buffer.is_empty() {
            return Ok(None);
        }
        match tx.try_send(Ok(buffer.split().freeze())) {
            Ok(()) => Ok(None),
            Err(TrySendError::Full(Ok(frame))) => Ok(Some(frame)),
            Err(_) => Err("Failed to send chunks".to_string()),
        }
    }

    /// The chunk that opens a choice: the assistant role with the public
    /// API's first delta ([`opening_choice`]).
    async fn send_role_chunk(
        tx: &SseSender,
        buffer: &mut BytesMut,
        frame: &ChatChunkFrame,
        index: u32,
        opens_tool_call: bool,
        usage: Option<&Usage>,
        emit_usage_null: bool,
    ) -> Result<(), String> {
        let opening = opening_choice(index, opens_tool_call);
        Self::push_chunk(tx, buffer, frame, &opening, usage, emit_usage_null)
            .await
            .map_err(|()| "Failed to send first chunk".to_string())
    }

    // =========================================================================
    // Messages API streaming support
    // =========================================================================

    /// Map a `MessageStreamEvent` variant to its SSE event type string.
    fn message_event_type_name(event: &MessageStreamEvent) -> &'static str {
        match event {
            MessageStreamEvent::MessageStart { .. } => "message_start",
            MessageStreamEvent::MessageDelta { .. } => "message_delta",
            MessageStreamEvent::MessageStop => "message_stop",
            MessageStreamEvent::ContentBlockStart { .. } => "content_block_start",
            MessageStreamEvent::ContentBlockDelta { .. } => "content_block_delta",
            MessageStreamEvent::ContentBlockStop { .. } => "content_block_stop",
            MessageStreamEvent::Ping => "ping",
            MessageStreamEvent::Error { .. } => "error",
        }
    }

    /// Format a `MessageStreamEvent` as Anthropic SSE onto the end of `buffer`.
    ///
    /// Appends `event: {type}\ndata: {json}\n\n` to `buffer`, which a sender
    /// splits off to the channel without a copy, alone
    /// ([`Self::send_messages_event`]) or with the events written before it
    /// ([`Self::write_messages_event`]); the buffer keeps its room.
    ///
    /// The `content_block_delta` frames of the four string deltas, the frames a
    /// stream sends per token, are written in one pass by
    /// [`Self::format_string_delta_frame_into`]: their constant text (the
    /// event's tag, the `index` and `delta` keys, the delta's tag and its one
    /// key) goes in as literals and serde writes only the index and the delta's
    /// string, so a frame costs the escape of its text, not the walk of two
    /// tagged enums. The bytes are those of the serialized event, which
    /// `tests::messages_delta_frames_write_the_bytes_of_the_serialized_event`
    /// pins; every other event, `citations_delta` included, is serialized whole.
    #[inline]
    pub(crate) fn format_messages_sse_into(
        buffer: &mut BytesMut,
        event: &MessageStreamEvent,
    ) -> Result<(), String> {
        let string_delta: Option<(&u32, &'static [u8], &str)> = match event {
            MessageStreamEvent::ContentBlockDelta { index, delta } => match delta {
                ContentBlockDelta::TextDelta { text } => {
                    Some((index, Self::TEXT_DELTA_HEAD, text.as_str()))
                }
                ContentBlockDelta::InputJsonDelta { partial_json } => Some((
                    index,
                    b",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":".as_slice(),
                    partial_json.as_str(),
                )),
                ContentBlockDelta::ThinkingDelta { thinking } => Some((
                    index,
                    b",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":".as_slice(),
                    thinking.as_str(),
                )),
                ContentBlockDelta::SignatureDelta { signature } => Some((
                    index,
                    b",\"delta\":{\"type\":\"signature_delta\",\"signature\":".as_slice(),
                    signature.as_str(),
                )),
                ContentBlockDelta::CitationsDelta { .. } => None,
            },
            _ => None,
        };
        if let Some((index, delta_head, text)) = string_delta {
            return Self::format_string_delta_frame_into(buffer, *index, delta_head, text);
        }
        // One reserve per whole-event frame, ahead of its writes (a string
        // delta's reserve is its writer's own).
        buffer.reserve(MESSAGES_EVENT_ROOM);
        let event_type = Self::message_event_type_name(event);
        buffer.extend_from_slice(b"event: ");
        buffer.extend_from_slice(event_type.as_bytes());
        buffer.extend_from_slice(b"\ndata: ");
        serde_json::to_writer(FrameSink(buffer), event).map_err(Self::serialize_failed)?;
        buffer.extend_from_slice(b"\n\n");
        Ok(())
    }

    /// The constant text between a `content_block_delta` frame's index and a `text_delta`'s text.
    const TEXT_DELTA_HEAD: &[u8] = b",\"delta\":{\"type\":\"text_delta\",\"text\":";

    fn serialize_failed(e: serde_json::Error) -> String {
        format!("Failed to serialize messages event: {e}")
    }

    /// The `content_block_delta` frame of one string delta, written in one pass onto the end of
    /// `buffer`: the constant text as literals (`delta_head` is the delta's type and key, the
    /// `text_delta` one [`Self::TEXT_DELTA_HEAD`]) and serde for the index and the text, so the
    /// frame costs the escape of its text. The bytes are those of the serialized event, which
    /// `tests::messages_delta_frames_write_the_bytes_of_the_serialized_event` pins; the lane's
    /// end-to-end bytes are the `messages_symphony_text` scenario of `tests::messages_bytes`.
    #[inline]
    fn format_string_delta_frame_into(
        buffer: &mut BytesMut,
        index: u32,
        delta_head: &'static [u8],
        text: &str,
    ) -> Result<(), String> {
        // One reserve per frame, ahead of its writes: the constant text and the
        // delta's string (an escape grows the frame in place, as before).
        buffer.reserve(MESSAGES_DELTA_ROOM + text.len());
        buffer.extend_from_slice(
            b"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":",
        );
        serde_json::to_writer(FrameSink(buffer), &index).map_err(Self::serialize_failed)?;
        buffer.extend_from_slice(delta_head);
        serde_json::to_writer(FrameSink(buffer), text).map_err(Self::serialize_failed)?;
        buffer.extend_from_slice(b"}}\n\n");
        Ok(())
    }

    /// Ends Symphony's reading of the message: `flushed`, the text the decoder released last,
    /// then the engine's `finish`; the events go through the machine ([`Self::send_symphony_blocks`],
    /// `thinking_text` as there) and the reasoning tokens they cost are added to `thinking_tokens`,
    /// under `who` for the telemetry of the output's end. The stream's `delta` and `spare` buffer
    /// are read as a step's are, so events that wait in `spare` (the prompt's, when the message
    /// ends before any chunk) go out in their order; the machine writes into `blocks` as a step's
    /// does, under the stream's object rule (`input`).
    #[expect(clippy::too_many_arguments)]
    async fn end_symphony_message(
        tx: &SseSender,
        buffer: &mut BytesMut,
        (reader, machine): (&mut Reader, &mut adapt::messages::Stream),
        (delta, spare, blocks, input): (
            &mut Delta,
            &mut Events<'static>,
            &mut Vec<MessageStreamEvent>,
            &mut ToolInput,
        ),
        flushed: Option<String>,
        finish: EngineFinish,
        who: Who<'_>,
        thinking_tokens: &mut u32,
    ) -> Result<Option<messages::StopReason>, utils::StreamFailure> {
        let mut events: Events<'_> = std::mem::take(spare);
        if let Some(text) = flushed {
            reader.tail(text, delta, &mut events)?;
        }
        reader.end(finish, who, &mut events)?;
        *thinking_tokens += reasoning_text_tokens(events.as_slice());
        let stop =
            Self::send_symphony_blocks(tx, buffer, (machine, blocks, input), events.as_slice())
                .await;
        *spare = events.recycle();
        stop
    }

    /// Feeds Symphony's `events` to the content-block `machine` and writes the stream events it
    /// gives, in order (the machine knows the request's `thinking.display`: under `omitted` it
    /// keeps the thinking block, its start, its signature and its stop, and no text); the stop
    /// reason when a `Finish` was among the events. The machine writes into the stream's `blocks`
    /// buffer, emptied here before the step: one buffer serves every step, as `buffer` does.
    /// The step that is one text delta into the open text block does not come here:
    /// `MessagesStream::read_chunk` writes it from the borrowed text.
    /// A `tool_use` block's `input_json_delta`s leave under the stream's object rule (`input`,
    /// [`ToolInput`]): the machine hands a call's fragments over as written, as the fold hands the
    /// buffered answer the whole value, and the gateway keeps the block an object on both,
    /// as `processor::object_inputs` does for the buffered answer.
    async fn send_symphony_blocks(
        tx: &SseSender,
        buffer: &mut BytesMut,
        (machine, blocks, input): (
            &mut adapt::messages::Stream,
            &mut Vec<MessageStreamEvent>,
            &mut ToolInput,
        ),
        events: &[Event<'_>],
    ) -> Result<Option<messages::StopReason>, utils::StreamFailure> {
        let mut stop = None;
        blocks.clear();
        for event in events {
            stop = machine.feed(event, blocks).or(stop);
        }
        for block in blocks.iter() {
            match block {
                MessageStreamEvent::ContentBlockStart {
                    content_block: ContentBlock::ToolUse { id, .. },
                    ..
                } => input.opened(id),
                MessageStreamEvent::ContentBlockDelta {
                    delta: ContentBlockDelta::InputJsonDelta { partial_json },
                    ..
                } if !input.takes("StreamingProcessor::send_symphony_blocks", partial_json) => {
                    continue;
                }
                _ => {}
            }
            Self::write_messages_event(tx, buffer, block).await?;
        }
        Ok(stop)
    }

    /// Write a `MessageStreamEvent` into `buffer` and hand it to the SSE
    /// channel as one frame at once: the written bytes are split off, no
    /// copy, and the buffer keeps its room for the next event. The send-now
    /// primitive of the error paths; the stream loops write through
    /// [`Self::write_messages_event`] and flush, as the chat stream's
    /// `push_chunk` buffers.
    async fn send_messages_event(
        tx: &SseSender,
        buffer: &mut BytesMut,
        event: &MessageStreamEvent,
    ) -> Result<(), String> {
        let start = buffer.len();
        if let Err(error) = Self::format_messages_sse_into(buffer, event) {
            buffer.truncate(start);
            return Err(error);
        }
        tx.send(Ok(buffer.split().freeze()))
            .await
            .map_err(|_| "Client disconnected".to_string())
    }

    /// Write one Messages event into `buffer`. The buffer goes to the channel
    /// as one frame, without a copy, by [`Self::flush_chunks`] once the
    /// engine has nothing more ready (the Messages loop's `read_engine`: the
    /// events ready at one poll share a frame, after the first token's), at
    /// the stream's end, or here once it holds [`CHUNK_FLUSH_BYTES`].
    async fn write_messages_event(
        tx: &SseSender,
        buffer: &mut BytesMut,
        event: &MessageStreamEvent,
    ) -> Result<(), String> {
        let start = buffer.len();
        if let Err(error) = Self::format_messages_sse_into(buffer, event) {
            // A frame whose serialization failed is not left half-written: the
            // buffer goes back to the event's start, so the events ahead of it
            // still leave whole with the next frame.
            buffer.truncate(start);
            return Err(error);
        }
        Self::flush_when_full(tx, buffer)
            .await
            .map_err(|()| "Client disconnected".to_string())
    }

    /// Write the `text_delta` event of `text` for the open block `index` into
    /// `buffer`, from the borrowed text: the common delta of a Symphony Messages
    /// stream (`MessagesStream::read_chunk`), the same bytes as the event's
    /// frame; it leaves as [`Self::write_messages_event`]'s writes do.
    async fn write_text_delta(
        tx: &SseSender,
        buffer: &mut BytesMut,
        index: u32,
        text: &str,
    ) -> Result<(), String> {
        let start = buffer.len();
        if let Err(error) =
            Self::format_string_delta_frame_into(buffer, index, Self::TEXT_DELTA_HEAD, text)
        {
            buffer.truncate(start);
            return Err(error);
        }
        Self::flush_when_full(tx, buffer)
            .await
            .map_err(|()| "Client disconnected".to_string())
    }

    /// Stop the open text or `tool_use` block, if any, so the next block gets
    /// the next index: reasoning, text and tool calls can alternate. A
    /// thinking block closes through [`ContentBlocks::stop_open`], with its
    /// signature.
    async fn stop_open_block(
        tx: &SseSender,
        buffer: &mut BytesMut,
        index: &mut u32,
        open: [&mut bool; 2],
    ) -> Result<(), String> {
        if open
            .into_iter()
            .fold(false, |any, open| std::mem::take(open) | any)
        {
            let stop = MessageStreamEvent::ContentBlockStop { index: *index };
            Self::write_messages_event(tx, buffer, &stop).await?;
            *index += 1;
        }
        Ok(())
    }

    /// Send tool call arguments to the open `tool_use` block. Reasoning can
    /// stop that block in the middle of a call, and the arguments after it
    /// have no block to go to, so they are dropped.
    async fn send_tool_arguments(
        tx: &SseSender,
        buffer: &mut BytesMut,
        index: u32,
        tool_block_open: bool,
        partial_json: String,
    ) -> Result<(), String> {
        if partial_json.is_empty() {
            return Ok(());
        }
        if !tool_block_open {
            debug!("Dropping tool arguments without an open tool_use block");
            return Ok(());
        }
        let delta = MessageStreamEvent::ContentBlockDelta {
            index,
            delta: ContentBlockDelta::InputJsonDelta { partial_json },
        };
        Self::write_messages_event(tx, buffer, &delta).await
    }

    /// Process reasoning content in Messages streaming mode (n=1 only).
    ///
    /// Returns `(normal_text, reasoning_text, in_reasoning)`.
    /// `None` marks EOF and releases the parser's held text.
    /// Caller handles SSE event emission.
    fn process_messages_reasoning(
        &self,
        delta: Option<&str>,
        reasoning_parser: &mut Option<Box<dyn ReasoningParser>>,
        thinking_override: bool,
        think_in_prefill: bool,
        // Resolved once per request by the caller (see process_reasoning_stream).
        reasoning_parser_name: Option<&str>,
        model: &str,
    ) -> (String, String, bool) {
        // Lazily create parser
        if reasoning_parser.is_none() {
            if let Some(mut parser) = utils::create_reasoning_parser(
                &self.reasoning_parser_factory,
                reasoning_parser_name,
                model,
            ) {
                if thinking_override {
                    parser.mark_reasoning_started();
                    if think_in_prefill {
                        parser.mark_think_start_stripped();
                    }
                }
                *reasoning_parser = Some(parser);
            }
        }

        if let Some(parser) = reasoning_parser {
            let (parse_result, in_reasoning) = {
                let result = match delta {
                    Some(text) => parser.parse_reasoning_streaming_incremental(text),
                    None => parser.flush(),
                };
                let in_reasoning = parser.is_in_reasoning();
                (result, in_reasoning)
            };
            match parse_result {
                Ok(ParserResult {
                    reasoning_text,
                    normal_text,
                }) => {
                    return (normal_text, reasoning_text, in_reasoning);
                }
                Err(e) => {
                    warn!("Reasoning parsing error in messages streaming: {}", e);
                }
            }
        }

        (delta.unwrap_or_default().to_string(), String::new(), false)
    }

    /// Process streaming Messages API response and return SSE response.
    ///
    /// Parallel to [`Self::process_streaming_response`] for chat, but emits
    /// Anthropic SSE format (`event: {type}\ndata: {json}\n\n`). The
    /// `load_guards` (and the reservation's safety net) ride in the response
    /// body, released when it is dropped.
    #[expect(clippy::too_many_arguments)]
    #[expect(
        clippy::unused_async,
        reason = "async for API consistency with the collected-response entry points: the stages await either"
    )]
    pub async fn process_messages_streaming_response(
        self: Arc<Self>,
        execution_result: context::ExecutionResult,
        mut messages_request: MessagesResponseSpec,
        dispatch: context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        skip_special_tokens: bool,
        reservation: Option<Arc<SharedReservationHandle>>,
        load_guards: Option<context::LoadGuards>,
        source: utils::StreamSource,
    ) -> Response {
        let source = source.with_backend(self.backend_type);
        let guards = body_guards(load_guards, reservation.as_ref());
        // The stream's decoder takes the spec's stop sequences; nothing reads
        // them from the spec after this.
        let stop_params = (
            messages_request.stop_sequences.take(),
            None::<Vec<u32>>, // No stop_token_ids in Messages API
            skip_special_tokens,
            false, // no_stop_trim
            false, // ignore_eos — not available in Messages API
        );

        // The request's wait ahead of the dispatch the stream's clocks start
        // at, read here: the reading runs outside the request's scope (see
        // `context::dispatch_wait`).
        let dispatch_wait = context::dispatch_wait(generation_start(&execution_result));
        // The body's channel (see `driven_channel`).
        let (tx, rx) = driven_channel();
        // Read for this client: the moment the response body is dropped, the
        // request is aborted on the engine (see `ProtoStream::until_client_gone`).
        let execution_result = execution_result.until_client_gone(&tx, &dispatch.request_id);

        // The reading of the engine's answer, by execution mode; the response
        // body drives it (see `DrivenBody`).
        let reading: Reading = match execution_result {
            context::ExecutionResult::Single {
                stream,
                dispatch_start,
            } => {
                let processor = self.clone();
                let tokenizer_clone = tokenizer.clone();
                let table = messages_request.symphony.as_ref().map(Assignment::table);
                // The request's span, for the line a failure writes: the
                // reading runs outside it.
                let span = Span::current();
                Box::pin(async move {
                    // The request's reading, isolated: a panic in it ends
                    // this message with an error event, not the task polling
                    // the body (see `utils::isolation`).
                    let result = isolated(processor.process_messages_streaming_chunks_inner(
                        dispatch_start,
                        dispatch_wait,
                        stream,
                        &dispatch,
                        tokenizer_clone,
                        stop_params,
                        &messages_request,
                        &tx,
                        None,
                        reservation,
                    ))
                    .await
                    .unwrap_or_else(|panicked| Err(panicked.read_by(table).into()));

                    if let Err(failure) = &result {
                        span.in_scope(|| source.account(failure));
                        let error_event = MessageStreamEvent::Error {
                            error: messages::ErrorResponse::new(
                                failure.messages_error_type(),
                                failure.to_string(),
                            ),
                        };
                        let mut buf = BytesMut::with_capacity(MESSAGES_EVENT_ROOM);
                        let _ = Self::send_messages_event(&tx, &mut buf, &error_event).await;
                    }
                    // No data: [DONE] — Anthropic uses message_stop instead
                    ReadingEnd::of(&result)
                })
            }
            context::ExecutionResult::PrefillDecode {
                prefill,
                decode,
                prefill_guards,
                pd_timing,
                ..
            } => {
                let processor = self.clone();
                let tokenizer_clone = tokenizer.clone();
                let table = messages_request.symphony.as_ref().map(Assignment::table);
                let span = Span::current();
                Box::pin(async move {
                    let result =
                        isolated(processor.process_prefill_decode_messages_streaming_chunks(
                            prefill,
                            *decode,
                            &dispatch,
                            tokenizer_clone,
                            stop_params,
                            &messages_request,
                            &tx,
                            pd_timing,
                            dispatch_wait,
                            prefill_guards,
                            reservation,
                        ))
                        .await
                        .unwrap_or_else(|panicked| Err(panicked.read_by(table).into()));

                    if let Err(failure) = &result {
                        // A decode side the engine failed without a reason is read against
                        // the pair's bootstrap port first, as the chat event is (see
                        // `StreamSource::explain`), so the event names a dead rendezvous.
                        let explained = source.explain(failure).await;
                        let failure = explained.as_ref().unwrap_or(failure);
                        span.in_scope(|| source.account(failure));
                        let error_event = MessageStreamEvent::Error {
                            error: messages::ErrorResponse::new(
                                failure.messages_error_type(),
                                failure.to_string(),
                            ),
                        };
                        let mut buf = BytesMut::with_capacity(MESSAGES_EVENT_ROOM);
                        let _ = Self::send_messages_event(&tx, &mut buf, &error_event).await;
                    }
                    ReadingEnd::of(&result)
                })
            }
            context::ExecutionResult::Embedding { .. } => Box::pin(async move {
                let error_event = MessageStreamEvent::Error {
                    error: messages::ErrorResponse::new(
                        "invalid_request_error",
                        "Embeddings not supported for Messages API",
                    ),
                };
                let mut buf = BytesMut::with_capacity(MESSAGES_EVENT_ROOM);
                let _ = Self::send_messages_event(&tx, &mut buf, &error_event).await;
                ReadingEnd::Failed
            }),
            // Batch results exist only on the completions pipeline.
            context::ExecutionResult::Batch { .. } => Box::pin(async move {
                let error_event = MessageStreamEvent::Error {
                    error: messages::ErrorResponse::new(
                        "invalid_request_error",
                        "Batched results not supported for Messages API",
                    ),
                };
                let mut buf = BytesMut::with_capacity(MESSAGES_EVENT_ROOM);
                let _ = Self::send_messages_event(&tx, &mut buf, &error_event).await;
                ReadingEnd::Failed
            }),
        };

        build_sse_response_driven(reading, rx, guards)
    }

    /// Process Messages API streaming chunks from a single stream.
    ///
    /// Implements the Anthropic streaming protocol with content block
    /// state tracking. Always n=1 (no per-index HashMap). The phases are
    /// the methods of [`MessagesStream`], run in order.
    #[cfg(any(test, feature = "test-util"))]
    #[expect(clippy::too_many_arguments)]
    pub async fn process_messages_streaming_chunks(
        &self,
        grpc_stream: ProtoStream,
        dispatch: context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        stop_params: (Option<StringOrArray>, Option<Vec<u32>>, bool, bool, bool),
        original_request: MessagesResponseSpec,
        tx: &SseSender,
        reservation: Option<Arc<SharedReservationHandle>>,
    ) -> Result<(), utils::StreamFailure> {
        self.process_messages_streaming_chunks_inner(
            Instant::now(),
            None,
            grpc_stream,
            &dispatch,
            tokenizer,
            stop_params,
            &original_request,
            tx,
            None,
            reservation,
        )
        .await
    }

    /// Inner implementation shared by single-mode and PD prefill/decode
    /// Messages streaming. `pd_timing` is `Some` only in PD mode and yields
    /// honest PD TTFT (prefill start to first decode token). `dispatch_wait`
    /// is the request's wait ahead of the dispatch at `start_time`, read by
    /// the entry point inside the request's scope (see
    /// [`context::dispatch_wait`]).
    #[expect(clippy::too_many_arguments)]
    async fn process_messages_streaming_chunks_inner(
        &self,
        start_time: Instant,
        dispatch_wait: context::DispatchWait,
        mut grpc_stream: ProtoStream,
        dispatch: &context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        stop_params: (Option<StringOrArray>, Option<Vec<u32>>, bool, bool, bool),
        original_request: &MessagesResponseSpec,
        tx: &SseSender,
        pd_timing: Option<context::PdTiming>,
        reservation: Option<Arc<SharedReservationHandle>>,
    ) -> Result<(), utils::StreamFailure> {
        let mut stream = MessagesStream::open(
            self,
            dispatch,
            tokenizer,
            stop_params,
            original_request,
            tx,
            pd_timing,
            start_time,
            dispatch_wait,
        )?;
        stream.send_message_start().await?;
        stream.read_engine(&mut grpc_stream).await?;
        // The stream's verdict, before the engine side is released.
        let client_left = grpc_stream.client_left();
        stream.release_engine(grpc_stream);
        // As for chat: nothing for a client that left, the settlement with
        // the actual usage before a failed send is returned.
        let terminal = if client_left {
            Ok(())
        } else {
            // The tail's events leave whole, ahead of a tail failure's event
            // as ahead of the stop: the flush runs either way.
            let tail = async {
                stream.flush_parsers().await?;
                stream.close_open_blocks().await?;
                stream.send_message_delta().await?;
                stream.send_message_stop().await
            }
            .await;
            let flushed = StreamingProcessor::flush_chunks(stream.tx, &mut stream.sse_buffer)
                .await
                .map_err(utils::StreamFailure::from);
            tail.and(flushed)
        };

        stream
            .settle_and_record(reservation, client_left || terminal.is_err())
            .await;
        terminal
    }

    /// Process prefill/decode streaming chunks for Messages API (PD mode).
    ///
    /// Consumes prefill stream then delegates to
    /// [`Self::process_messages_streaming_chunks_inner`] with the decode
    /// stream and `pd_timing`, so the first decode token yields honest PD
    /// TTFT.
    ///
    /// The dispatch record and the spec are borrowed from the caller, as the
    /// inner body borrows them: the stream's future holds each once.
    #[expect(clippy::too_many_arguments)]
    pub async fn process_prefill_decode_messages_streaming_chunks(
        &self,
        mut prefill_stream: ProtoStream,
        decode_stream: ProtoStream,
        dispatch: &context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        stop_params: (Option<StringOrArray>, Option<Vec<u32>>, bool, bool, bool),
        original_request: &MessagesResponseSpec,
        tx: &SseSender,
        pd_timing: context::PdTiming,
        dispatch_wait: context::DispatchWait,
        prefill_guards: Vec<Option<PrefillLoadGuard>>,
        reservation: Option<Arc<SharedReservationHandle>>,
    ) -> Result<(), utils::StreamFailure> {
        // Consume prefill stream (Messages API does not expose prompt logprobs);
        // the client's prompt-side usage is the prefill side's.
        let prefill_cached_tokens = drain_prefill(
            &mut prefill_stream,
            prefill_guards,
            true,
            StreamedAnswer,
            |_| {},
        )
        .await
        .map_err(utils::StreamFailure::prefill)?;
        let decode_stream = decode_stream.decode_side(prefill_cached_tokens);

        let result = self
            .process_messages_streaming_chunks_inner(
                pd_timing.prefill_start,
                dispatch_wait,
                decode_stream,
                dispatch,
                tokenizer,
                stop_params,
                original_request,
                tx,
                Some(pd_timing),
                reservation,
            )
            .await;

        if result.is_ok() {
            prefill_stream.mark_completed();
        }

        result
    }

    // =========================================================================
    // Completions API streaming support
    // =========================================================================

    /// Entry point for `/v1/completions` streaming.
    ///
    /// Batched requests fan out into one stream unit per prompt; all units
    /// write typed SSE events (with prompt-major index offsets) into one
    /// channel, and the coordinator emits the single aggregated usage chunk,
    /// metrics record, and `[DONE]`. The `load_guards` (and the reservation's
    /// safety net) ride in the response body, released when it is dropped.
    #[expect(clippy::too_many_arguments)]
    #[expect(
        clippy::unused_async,
        reason = "async for API consistency with the collected-response entry points: the stages await either"
    )]
    pub async fn process_completion_streaming_response(
        self: Arc<Self>,
        execution_result: context::ExecutionResult,
        completion_request: CompletionResponseSpec,
        dispatch: context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        reservation: Option<Arc<SharedReservationHandle>>,
        load_guards: Option<context::LoadGuards>,
        source: utils::StreamSource,
    ) -> Response {
        let source = source.with_backend(self.backend_type);
        let guards = body_guards(load_guards, reservation.as_ref());
        // The request's wait ahead of the dispatch the stream's clocks start
        // at, read here: the reading runs outside the request's scope (see
        // `context::dispatch_wait`).
        let dispatch_wait = context::dispatch_wait(generation_start(&execution_result));
        // The body's channel (see `driven_channel`).
        let (tx, rx) = driven_channel();
        // Read for this client: the moment the response body is dropped, the
        // request is aborted on the engine (see `ProtoStream::until_client_gone`).
        let execution_result = execution_result.until_client_gone(&tx, &dispatch.request_id);

        let units = match Self::completion_stream_units(execution_result) {
            Ok(units) => units,
            Err(message) => {
                let reading = async move {
                    utils::send_error_sse(&tx, message, "invalid_request_error").await;
                    let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                    ReadingEnd::Failed
                };
                return build_sse_response_driven(Box::pin(reading), rx, guards);
            }
        };

        let processor = self;
        // The reading of the units' answers; the response body drives it
        // (see `DrivenBody`).
        let reading = async move {
            // Headers may wait for the first chunk. Both clocks start at
            // the earliest RPC dispatch (prefill dispatch for PD).
            let stream_base = units
                .iter()
                .map(CompletionStreamUnit::generation_start)
                .min()
                .unwrap_or_else(Instant::now);
            let choices_per_prompt = completion_request.choices_per_prompt;
            let echo = completion_request.echo;
            let include_usage = completion_request.include_usage;

            // Fail-fast: the first stream error cancels the remaining units
            // (their streams abort on drop) and fails the whole request.
            let completion_request = &completion_request;
            // The body's first frame, claimed by the first unit to send a
            // frame of any kind (see `BodysFirstFrame`).
            let body_first_frame = AtomicBool::new(false);
            // The units' reading, isolated: a panic in it ends this response
            // with an error event and `[DONE]`, not the task polling the
            // body (see `utils::isolation`).
            let outcomes = isolated(try_join_all(units.into_iter().enumerate().map(
                |(prompt_index, unit)| {
                    let stop_params = (
                        completion_request.stop.clone(),
                        completion_request.stop_token_ids.clone(),
                        completion_request.skip_special_tokens,
                        completion_request.no_stop_trim,
                        completion_request.ignore_eos,
                    );
                    let dispatch = dispatch.clone();
                    let tokenizer = tokenizer.clone();
                    let prompt_text = if echo {
                        match completion_request.prompt_texts.get(prompt_index) {
                            Some(text) => text.as_str(),
                            None => {
                                warn!(
                                    prompt_index,
                                    prompt_texts_len = completion_request.prompt_texts.len(),
                                    "echo requested but no prompt text for this prompt index"
                                );
                                ""
                            }
                        }
                    } else {
                        ""
                    };
                    let index_offset = prompt_index as u32 * choices_per_prompt;
                    let processor = &processor;
                    let tx = &tx;
                    let body_first_frame = &body_first_frame;
                    async move {
                        match unit {
                            CompletionStreamUnit::Single { stream, .. } => {
                                processor
                                    .process_completion_streaming_chunks(
                                        stream,
                                        dispatch,
                                        tokenizer,
                                        stop_params,
                                        completion_request,
                                        prompt_text,
                                        index_offset,
                                        tx,
                                        Some(body_first_frame),
                                    )
                                    .await
                            }
                            CompletionStreamUnit::PrefillDecode {
                                prefill,
                                decode,
                                prefill_guards,
                                pd_timing,
                            } => {
                                processor
                                    .process_prefill_decode_completion_streaming_chunks(
                                        prefill,
                                        *decode,
                                        dispatch,
                                        tokenizer,
                                        stop_params,
                                        completion_request,
                                        prompt_text,
                                        index_offset,
                                        tx,
                                        pd_timing,
                                        prefill_guards,
                                        Some(body_first_frame),
                                    )
                                    .await
                            }
                        }
                    }
                },
            )))
            .await
            .unwrap_or_else(|panicked| Err(panicked.into()));

            let end = match outcomes {
                Err(failure) => {
                    utils::send_stream_failure(&tx, &failure, &source).await;
                    ReadingEnd::Failed
                }
                Ok(outcomes) => {
                    let mut total_prompt = 0u32;
                    let mut total_cached = 0u32;
                    let mut total_reasoning = 0u32;
                    let mut total_spec_accepted = 0u32;
                    let mut total_spec_drafted = 0u32;
                    let mut has_unknown_spec_draft_tokens = false;
                    let mut has_unavailable_spec_draft_tokens = false;
                    let mut total_completion = 0u32;
                    let mut first_token_time: Option<Instant> = None;
                    let mut all_saw_complete = true;
                    for outcome in outcomes {
                        total_prompt += outcome.prompt_tokens;
                        total_cached += outcome.cached_tokens;
                        total_reasoning += outcome.reasoning_tokens;
                        total_spec_accepted += outcome.spec_accepted_tokens;
                        total_spec_drafted += outcome.spec_draft_tokens.unwrap_or(0);
                        has_unavailable_spec_draft_tokens |= outcome.spec_draft_tokens.is_none();
                        has_unknown_spec_draft_tokens |= outcome.spec_draft_tokens.is_none()
                            || outcome.spec_draft_tokens == Some(0);
                        total_completion += outcome.completion_tokens;
                        all_saw_complete &= outcome.saw_complete;
                        first_token_time = match (first_token_time, outcome.first_token_time) {
                            (Some(current), Some(candidate)) => Some(current.min(candidate)),
                            (current, candidate) => current.or(candidate),
                        };
                    }

                    // The request's counts, read once: the settlement and the
                    // usage chunk take the same reasoning count.
                    let counts = TokenCounts {
                        prompt: total_prompt,
                        completion: total_completion,
                        cached: total_cached,
                        reasoning: total_reasoning,
                        spec_accepted: total_spec_accepted,
                        spec_drafted: if has_unknown_spec_draft_tokens
                            && (total_spec_drafted > 0
                                || total_spec_accepted > 0
                                || has_unavailable_spec_draft_tokens)
                        {
                            None
                        } else {
                            Some(total_spec_drafted)
                        },
                    };

                    // All units succeeded (fail-fast `try_join_all` above), so
                    // this is the one settle point for every mode (Single/PD/Batch).
                    // But a unit that never saw a `Complete` message has no
                    // authoritative usage to contribute -- settling the
                    // aggregate anyway would understate total_prompt/total_completion
                    // and incorrectly refund part of the reservation.
                    if let Some(handle) = &reservation {
                        if all_saw_complete {
                            handle.settle_success(counts.settlement()).await;
                        } else {
                            handle.close_reserved_only().await;
                        }
                    }

                    // A clean EOF may preserve partial text without completing
                    // every choice; its counters are not final request usage.
                    if include_usage && all_saw_complete {
                        let usage_chunk = CompletionStreamResponse {
                            id: dispatch.request_id.clone(),
                            object: "text_completion".to_string(),
                            created: dispatch.created,
                            choices: vec![],
                            model: dispatch.model.clone(),
                            system_fingerprint: dispatch.weight_version.clone(),
                            // The usage object the non-streamed answer carries.
                            usage: Some(counts.usage()),
                        };
                        let mut sse_buffer = Vec::with_capacity(256);
                        Self::format_completion_sse_into(&mut sse_buffer, &usage_chunk);
                        let _ = tx.send(Ok(Bytes::from(sse_buffer))).await;
                    }
                    // The units' streams are read for this client (the sender
                    // the watch reads): a sender closed by now says the client
                    // left and ended the read, which is no completed
                    // generation and gets no terminal router metric.
                    if tx.is_closed() {
                        return ReadingEnd::Complete;
                    }
                    Metrics::record_streaming_metrics(StreamingMetricsParams {
                        router_type: metrics_labels::ROUTER_GRPC,
                        backend_type: processor.backend_type,
                        model_id: &dispatch.model,
                        endpoint: metrics_labels::ENDPOINT_COMPLETIONS,
                        ttft: first_token_time.map(|t| t.duration_since(stream_base)),
                        dispatch_wait: dispatch_wait.map(|waited| waited.since_entry),
                        dispatch_wait_after_body: dispatch_wait.map(|waited| waited.since_body),
                        generation_duration: stream_base.elapsed(),
                        input_tokens: Some(total_prompt as u64),
                        cached_tokens: Some(u64::from(total_cached)),
                        output_tokens: total_completion as u64,
                    });
                    ReadingEnd::Complete
                }
            };

            let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
            end
        };

        build_sse_response_driven(Box::pin(reading), rx, guards)
    }

    /// Split an execution result into per-prompt stream units, in prompt order.
    fn completion_stream_units(
        execution_result: context::ExecutionResult,
    ) -> Result<Vec<CompletionStreamUnit>, &'static str> {
        match execution_result {
            context::ExecutionResult::Single {
                stream,
                dispatch_start,
            } => Ok(vec![CompletionStreamUnit::Single {
                stream,
                dispatch_start,
            }]),
            context::ExecutionResult::PrefillDecode {
                prefill,
                decode,
                prefill_guards,
                pd_timing,
                ..
            } => Ok(vec![CompletionStreamUnit::PrefillDecode {
                prefill,
                decode,
                prefill_guards,
                pd_timing,
            }]),
            context::ExecutionResult::Batch { results } => results
                .into_iter()
                .map(|result| match result {
                    context::ExecutionResult::Single {
                        stream,
                        dispatch_start,
                    } => Ok(CompletionStreamUnit::Single {
                        stream,
                        dispatch_start,
                    }),
                    context::ExecutionResult::PrefillDecode {
                        prefill,
                        decode,
                        prefill_guards,
                        pd_timing,
                        ..
                    } => Ok(CompletionStreamUnit::PrefillDecode {
                        prefill,
                        decode,
                        prefill_guards,
                        pd_timing,
                    }),
                    _ => Err("Nested batch or embedding result in completion streaming"),
                })
                .collect(),
            context::ExecutionResult::Embedding { .. } => {
                Err("Embeddings not supported in streaming mode")
            }
        }
    }

    /// Process completion streaming chunks from a single stream.
    ///
    /// Decodes tokens through stop decoder, handles `echo` (first chunk) and
    /// `suffix` (after final chunk), and emits `CompletionStreamResponse` SSE
    /// events with `index_offset`-shifted choice indices. Supports n>1 via
    /// per-index tracking. Returns per-stream totals for the coordinator's
    /// usage chunk and metrics record. The phases are the methods of
    /// [`CompletionStream`], run in order.
    #[expect(clippy::too_many_arguments)]
    async fn process_completion_streaming_chunks(
        &self,
        grpc_stream: ProtoStream,
        dispatch: context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        stop_params: (Option<StringOrArray>, Option<Vec<u32>>, bool, bool, bool),
        completion_request: &CompletionResponseSpec,
        prompt_text: &str,
        index_offset: u32,
        tx: &SseSender,
        first_frame: Option<&AtomicBool>,
    ) -> Result<CompletionStreamOutcome, utils::StreamFailure> {
        self.process_completion_streaming_chunks_inner(
            grpc_stream,
            dispatch,
            tokenizer,
            stop_params,
            completion_request,
            prompt_text,
            index_offset,
            tx,
            None,
            first_frame,
        )
        .await
    }

    /// Inner implementation shared by single-mode and PD prefill/decode
    /// completion units. `pd_timing` is `Some` only in PD mode and yields
    /// honest PD TTFT (prefill start to first decode token).
    #[expect(clippy::too_many_arguments)]
    async fn process_completion_streaming_chunks_inner(
        &self,
        mut grpc_stream: ProtoStream,
        dispatch: context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        stop_params: (Option<StringOrArray>, Option<Vec<u32>>, bool, bool, bool),
        completion_request: &CompletionResponseSpec,
        prompt_text: &str,
        index_offset: u32,
        tx: &SseSender,
        pd_timing: Option<context::PdTiming>,
        first_frame: Option<&AtomicBool>,
    ) -> Result<CompletionStreamOutcome, utils::StreamFailure> {
        let mut stream = CompletionStream::open(
            &dispatch,
            tokenizer,
            stop_params,
            completion_request,
            prompt_text,
            index_offset,
            tx,
            pd_timing,
            self.backend_type,
            first_frame,
        );
        stream.read_engine(&mut grpc_stream).await?;
        // The stream's verdict, before the engine side is released: a client
        // that left gets no finish of its open choices (the held tail would go
        // to a closed sender), as on the chat and Messages paths.
        let client_left = grpc_stream.client_left();
        stream.release_engine(grpc_stream);
        if !client_left {
            stream.finish_open_choices().await?;
        }

        Ok(stream.outcome())
    }

    /// PD prefill/decode variant: consume prefill stream, then delegate decode
    /// stream to [`Self::process_completion_streaming_chunks_inner`] with
    /// `pd_timing`, so the first decode token yields honest PD TTFT.
    #[expect(clippy::too_many_arguments)]
    async fn process_prefill_decode_completion_streaming_chunks(
        &self,
        mut prefill_stream: ProtoStream,
        decode_stream: ProtoStream,
        dispatch: context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        stop_params: (Option<StringOrArray>, Option<Vec<u32>>, bool, bool, bool),
        original_request: &CompletionResponseSpec,
        prompt_text: &str,
        index_offset: u32,
        tx: &SseSender,
        pd_timing: context::PdTiming,
        prefill_guards: Vec<Option<PrefillLoadGuard>>,
        first_frame: Option<&AtomicBool>,
    ) -> Result<CompletionStreamOutcome, utils::StreamFailure> {
        // The client's prompt-side usage is the prefill side's.
        let prefill_cached_tokens = drain_prefill(
            &mut prefill_stream,
            prefill_guards,
            true,
            StreamedAnswer,
            |_| {},
        )
        .await
        .map_err(utils::StreamFailure::prefill)?;
        let decode_stream = decode_stream.decode_side(prefill_cached_tokens);

        let result = self
            .process_completion_streaming_chunks_inner(
                decode_stream,
                dispatch,
                tokenizer,
                stop_params,
                original_request,
                prompt_text,
                index_offset,
                tx,
                Some(pd_timing),
                first_frame,
            )
            .await;

        // The prefill stream is marked completed after the decode's read ended
        // well: a decode that failed leaves both streams to abort on drop; a
        // client that left ends the read with `Ok` too, its decode stream
        // aborting the request on drop, the prefill's own request complete.
        if result.is_ok() {
            prefill_stream.mark_completed();
        }

        result
    }

    /// Format a `CompletionStreamResponse` into the SSE buffer.
    #[inline]
    fn format_completion_sse_into(buffer: &mut Vec<u8>, chunk: &CompletionStreamResponse) {
        buffer.clear();
        buffer.extend_from_slice(b"data: ");
        if let Err(e) = serde_json::to_writer(&mut *buffer, chunk) {
            error!("Failed to serialize completion SSE chunk: {}", e);
            buffer.clear();
            buffer.extend_from_slice(b"data: ");
            let error_msg = json!({
                "error": {
                    "message": format!("Failed to serialize completion chunk: {e}"),
                    "type": "internal_error"
                }
            })
            .to_string();
            buffer.extend_from_slice(error_msg.as_bytes());
        }
        buffer.extend_from_slice(b"\n\n");
    }

    /// Write one completion chunk carrying `choice` into `buffer`. The buffer
    /// goes to the channel as one frame, without a copy, by
    /// [`Self::flush_chunks`] once the engine has nothing more ready (the
    /// completion loop's `read_engine`: the chunks ready at one poll share a
    /// frame, after the first token's), at the unit's end, or here once it
    /// holds [`CHUNK_FLUSH_BYTES`].
    async fn write_completion_chunk(
        tx: &SseSender,
        buffer: &mut BytesMut,
        frame: &CompletionChunkFrame,
        choice: &CompletionStreamChoice,
    ) -> Result<(), String> {
        frame.write_chunk(buffer, choice);
        Self::flush_when_full(tx, buffer)
            .await
            .map_err(|()| "Channel closed".to_string())
    }

    /// Skeleton usage for the `message_start` event, written before the
    /// engine's first frame: the rendered prompt's whole token count as
    /// `input_tokens`, where the public API writes the prompt's count, and
    /// no output yet. The gateway cannot know the engine's prefix-cache hit
    /// before that frame, so on a hit the final `message_delta` reports the
    /// prompt outside the cache as `input_tokens` and the hit as
    /// `cache_read_input_tokens` (their sum this count), where the public
    /// API's skeleton already excludes the hit. Cache counters are integer
    /// zeros, never null: the
    /// Anthropic wire contract has always-present cache counters and clients
    /// do arithmetic on them; the cache-creation breakdown, service tier and
    /// inference geography are written on the skeleton too, as the public
    /// API writes them. The engine's measured prompt and cache-read counts
    /// come with the final `message_delta`
    /// ([`Self::final_messages_delta_usage`]).
    fn initial_messages_usage(prompt_tokens: u32) -> messages::Usage {
        messages::Usage::from_counts(prompt_tokens, 0)
    }

    /// Usage for the final `message_delta` event. `authoritative_prompt` is
    /// the engine's whole prompt count only when a `Complete` was seen; a
    /// clean EOF without one must serialize `input_tokens: null` rather than
    /// claim a zero-token prompt. `cached_tokens` is the engine's prefix-cache
    /// hit on the prompt, read from the same frame and settled as such; the
    /// Anthropic wire splits the two: `input_tokens` is the input outside the
    /// cache and `cache_read_input_tokens` the hit, their sum the prompt.
    /// `cache_creation_input_tokens` stays zero, as the gateway writes no
    /// breakpoint-driven cache entries of its own. Cache counters follow the
    /// same integer-not-null contract as [`Self::initial_messages_usage`];
    /// `thinking_tokens` is reported when the turn ran with thinking, no higher
    /// than `output_tokens`: a part of the output, even when a count of
    /// reasoning ran past the engine's count of its output.
    fn final_messages_delta_usage(
        output_tokens: u32,
        authoritative_prompt: Option<u32>,
        cached_tokens: u32,
        thinking_tokens: Option<u32>,
    ) -> MessageDeltaUsage {
        MessageDeltaUsage {
            output_tokens,
            input_tokens: authoritative_prompt.map(|prompt| prompt.saturating_sub(cached_tokens)),
            cache_creation_input_tokens: Some(0),
            cache_read_input_tokens: Some(cached_tokens),
            server_tool_use: None,
            output_tokens_details: thinking_tokens.map(|thinking_tokens| {
                messages::OutputTokensDetails {
                    thinking_tokens: thinking_tokens.min(output_tokens),
                }
            }),
        }
    }
}

/// Text a choice's decoder released for one engine message, on its way to
/// the parsers and the client: the choice index, the text, the logprobs that
/// ride with it (the engine message's view, read in place: the plain text
/// delta writes them straight from it, every other chunk shape converts them
/// where it takes them), and the tokens it stands for (held ones included).
type PendingText<'a> = (u32, String, Option<ProtoOutputLogProbs<'a>>, u32);

/// What one pass of the loop over the engine's end yields.
enum StreamEnd {
    /// Every choice's decoder and parsers have had their turn; the loop ends.
    Finished,
    /// This pass released nothing to emit.
    Nothing,
    /// Text to emit, and whether it is the parsers' EOF turn for its choice.
    Text(PendingText<'static>, bool),
}

/// The failure of a choice's decoder: where Symphony reads the choice and its output is not over,
/// the reader's failed output, counted as such; the error's text either way. A reader whose output
/// ended already has its outcome: a decoder finished a second time (the Messages stream's end after
/// a `Complete`) counts nothing more.
fn decoding_failed(
    reader: Option<&mut Reader>,
    error: impl std::fmt::Display,
) -> utils::StreamFailure {
    match reader.filter(|reader| !reader.ended()) {
        Some(reader) => reader.failed(error.to_string()).into(),
        None => utils::StreamFailure::from(error.to_string()),
    }
}

/// What a chat stream keeps per choice (`n > 1` streams several): its
/// counters, flags, decoder, parsers and reader, in one entry of the
/// stream's vector indexed by the choice index, which the engines send
/// dense from zero. Nothing is hashed per engine message, and a one-choice
/// stream allocates one entry instead of a map per field.
#[derive(Default)]
struct ChoiceState {
    /// The role chunk went out.
    opened: bool,
    /// The finish reason once known: "stop" when the local stop decoder
    /// fired (pinned first, later engine output for the choice is ignored),
    /// else the engine's.
    finish_reason: Option<String>,
    /// The matched stop recorded with the finish reason.
    matched_stop: Option<Value>,
    /// The local stop decoder fired.
    stopped: bool,
    /// The engine's `Complete` came. A choice is closed by its Complete or
    /// by its local stop; once every expected choice is closed while a
    /// stopped one streams on without its Complete, the engine has outlived
    /// the client's stream (see [`ChatStream::engine_outlived_now`]).
    completed: bool,
    /// The engine streamed a chunk for the choice after its stop: it is
    /// generating past the stop, which only a stop it cannot see does (an
    /// engine that saw the stop ends the choice on that step and sends its
    /// Complete next).
    tailed: bool,
    /// The prompt count the choice's close reported: its `Complete`'s, or
    /// the chunk's the gateway's own stop matched in. `Some` once closed.
    prompt_tokens: Option<u32>,
    cached_tokens: u32,
    reasoning_tokens: u32,
    /// Tokens the gateway's reasoning parser routed to reasoning, and tokens
    /// of chunks that decoded to no text yet (counted with the chunk that
    /// releases their text).
    parsed_reasoning_tokens: u32,
    held_tokens: u32,
    spec_accepted: u32,
    spec_drafted: u32,
    /// The parsers, made on the choice's first text (not pooled: streaming
    /// parsers keep state); this stream's own, nothing else reaches them.
    reasoning_parser: Option<Box<dyn ReasoningParser>>,
    tool_parser: Option<Box<dyn ToolParser>>,
    has_tool_calls: bool,
    /// The choice's stop decoder, made on its first chunk.
    stop_decoder: Option<StopSequenceDecoder>,
    /// Symphony's reader when request building assigned the response a
    /// table (see `regular::symphony`): one per choice in place of both
    /// parsers, seeded with the prompt it replays. The role chunk, the stop
    /// decoder, the finish chunks and the usage are the same; only the
    /// reading of the tokens differs.
    reader: Option<Reader>,
    provenance: Option<Box<Provenance>>,
}

/// One chat completion's SSE stream being read off the engine: what the
/// spec and the dispatch decide for the whole stream, the per-choice
/// trackers, decoders, parsers and readers the loop keeps, and the frame,
/// encoder and buffer the chunks leave through. Each phase of the stream is
/// a method; `StreamingProcessor::process_streaming_chunks_inner` runs them
/// in order.
struct ChatStream<'a> {
    processor: &'a StreamingProcessor,
    spec: &'a ChatResponseSpec,
    /// Dispatch metadata, for consistent response fields.
    dispatch: &'a context::DispatchMetadata,
    tx: &'a SseSender,
    tokenizer: Arc<dyn Tokenizer>,
    /// The request's stop rules, built once; each choice's decoder copies them.
    stop_rules: StopRules,
    skip_special_tokens: bool,
    include_internal_content: bool,
    pd_timing: Option<context::PdTiming>,

    // Metrics timing
    start_time: Instant,
    /// The request's wait ahead of the dispatch at `start_time`, recorded
    /// at the stream's end (see [`context::dispatch_wait`]).
    dispatch_wait: context::DispatchWait,
    first_token_time: Option<Instant>,

    /// The wire's rules for this stream, resolved once when it opened
    /// (`Wire::stream`).
    shape: StreamShape,
    /// `shape.usage_null_placeholder`, read as every chunk is written.
    emit_usage_null: bool,
    continuous_usage: Option<ChatStreamUsage>,

    /// Per-request effective parser names (model-card override -> configured),
    /// and whether each parser is there (checked once upfront, so the warning
    /// is logged once per request).
    reasoning_parser_name: Option<String>,
    tool_parser_name: Option<String>,
    reasoning_parser_available: bool,
    tool_parser_available: bool,
    /// Request building decided whether the rendered prompt ends inside the
    /// model's thinking block; the parsers then start in reasoning mode.
    thinking_override: bool,
    think_in_prefill: bool,
    /// Whether a JSON schema constraint was used (specific function or
    /// required mode), and whether it is the specific-function case (the
    /// model generates the parameters only, no name field; native formats
    /// include framing tokens the parser must handle).
    used_json_schema: bool,
    is_specific_function: bool,
    /// The first delta's shape: a forced tool call opens as the public API
    /// opens a tool-call stream; anything else as a text stream.
    opens_tool_call: bool,

    /// The per-choice state, one entry per choice the request expects
    /// (`spec.expected_choices`), indexed by the choice index the engine
    /// sends; an index past the end is a decoding failure.
    choices: Vec<ChoiceState>,
    /// The engine was streaming past a stop when every choice had closed:
    /// the loop stopped polling it, and the driver aborts it instead of
    /// marking it completed (see [`Self::release_engine`]).
    engine_outlived: bool,
    /// Tokens the engine streamed for choices after their local stop, read
    /// before the abort: the tail generated for nobody.
    tail_tokens: u64,
    completion_tokens: CompletionTokenTracker,
    /// The step's delta and the stream's event buffer, when Symphony reads
    /// the response: a step's events fill the buffer and borrow the delta's
    /// text, and the buffer is recycled once the step's chunks are out (the
    /// crate's `docs/engine.md`, the shape of a step's events). Taken out
    /// for the step and put back after it; a buffer lost to an error is a
    /// stream that ended.
    delta: Delta,
    spare: Events<'static>,
    /// After the engine's end: the (index, parser-EOF) turns still to take,
    /// one per pass of the loop.
    final_indices: Option<Vec<(u32, bool)>>,

    /// The per-chunk SSE frames: the invariant head of every chunk of this
    /// stream is serialized once; per chunk only its choice (and usage) is
    /// serialized into `sse_buffer`, whose written bytes are split off for
    /// the channel instead of being copied.
    chunk_frame: ChatChunkFrame,
    /// Without a block until the first frame ([`Self::lay_frame_block`]).
    sse_buffer: BytesMut,
    /// The frame carrying the stream's first token has left. Until then the
    /// buffer leaves before the engine is polled again, so the first token
    /// waits for nothing; after it, the engine messages ready at one poll
    /// share a frame (see [`Self::read_engine`]).
    first_token_out: bool,
    /// The rendered prompt the request asked back (`return_prompt_text`),
    /// until the first choice to open takes it ([`Self::open_choice`]).
    prompt_text: Option<String>,
    /// The prompt's chunk left as the body's first frame, so the first
    /// token's frame is not the body's first ([`Self::read_engine`]).
    prompt_frame_out: bool,
}

impl<'a> ChatStream<'a> {
    /// Phase 1: what the spec, the dispatch and the tokenizer decide for the
    /// whole stream, and the empty per-choice state.
    #[expect(clippy::too_many_arguments)]
    fn open(
        processor: &'a StreamingProcessor,
        dispatch: &'a context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        skip_special_tokens: bool,
        spec: &'a ChatResponseSpec,
        tx: &'a SseSender,
        pd_timing: Option<context::PdTiming>,
        start_time: Instant,
        dispatch_wait: context::DispatchWait,
        prompt_text: Option<String>,
    ) -> Self {
        let model = &dispatch.model;
        // The stop rules are read from the spec the stream borrows: the
        // request's stop strings and ids are copied once, into the rules.
        let stop_rules = utils::stop_rules(
            &tokenizer,
            spec.stop.as_ref(),
            spec.stop_token_ids.as_ref(),
            spec.no_stop_trim,
            spec.ignore_eos,
        );

        // The wire's rules for this stream, decided once here.
        let shape = spec.wire.stream(spec.stream_options.as_ref());
        let mut continuous_usage = shape
            .continuous_usage
            .then(|| ChatStreamUsage::new(spec.expected_choices));

        let reasoning_parser_name = processor
            .parser_resolver
            .reasoning_parser_for(spec.parser_names.as_ref(), model);
        let tool_parser_name = processor
            .parser_resolver
            .tool_parser_for(spec.parser_names.as_ref(), model);

        // Where a Symphony table reads the response its reader takes the thought, and no
        // legacy parser is built to be asked whether one is available.
        let reasoning_parser_available = spec.separate_reasoning
            && spec.symphony.is_none()
            && utils::check_reasoning_parser_availability(
                &processor.reasoning_parser_factory,
                reasoning_parser_name.as_deref(),
                model,
            );

        if let Some(usage) = &mut continuous_usage {
            usage.reasoning_parsed = reasoning_parser_available || spec.symphony.is_some();
        }

        let native_tool_format = processor
            .tool_parser_factory
            .registry()
            .uses_native_tool_format(tool_parser_name.as_deref());
        let used_json_schema = if native_tool_format {
            false
        } else {
            spec.tool_choice
                .as_ref()
                .is_some_and(ToolChoice::forces_call)
        };
        let is_specific_function =
            used_json_schema && matches!(spec.tool_choice, Some(ToolChoice::Function { .. }));

        let tool_parser_available = spec.tools.is_some()
            && spec.symphony.is_none()
            && utils::check_tool_parser_availability(
                &processor.tool_parser_factory,
                tool_parser_name.as_deref(),
                model,
            );

        if spec.separate_reasoning && spec.symphony.is_none() && !reasoning_parser_available {
            debug!(
                "No reasoning parser found for model '{}', skipping reasoning parsing",
                model
            );
        }

        if spec.tools.is_some() && spec.symphony.is_none() && !tool_parser_available {
            debug!(
                "No tool parser found for model '{}', skipping tool call parsing",
                model
            );
        }

        let chunk_frame = ChatChunkFrame::new(
            &dispatch.request_id,
            model,
            dispatch.created,
            dispatch.weight_version.as_deref(),
        );

        Self {
            processor,
            spec,
            dispatch,
            tx,
            think_in_prefill: tokenizer.think_in_prefill(),
            tokenizer,
            stop_rules,
            skip_special_tokens,
            include_internal_content: kimi_internal_content(
                spec.symphony.as_ref(),
                spec.stream_options.as_ref(),
            ),
            pd_timing,
            start_time,
            dispatch_wait,
            first_token_time: None,
            shape,
            emit_usage_null: shape.usage_null_placeholder,
            continuous_usage,
            reasoning_parser_name,
            tool_parser_name,
            reasoning_parser_available,
            tool_parser_available,
            thinking_override: spec.reasoning_in_prefill,
            used_json_schema,
            is_specific_function,
            opens_tool_call: forces_tool_call(spec),
            choices: std::iter::repeat_with(ChoiceState::default)
                .take(spec.expected_choices as usize)
                .collect(),
            engine_outlived: false,
            tail_tokens: 0,
            completion_tokens: CompletionTokenTracker::new(),
            delta: Delta::default(),
            spare: Events::new(),
            final_indices: None,
            chunk_frame,
            sse_buffer: BytesMut::new(),
            first_token_out: false,
            prompt_text,
            prompt_frame_out: false,
        }
    }

    /// The usage a chunk carries when the client asked for continuous usage.
    fn usage_snapshot(&self) -> Option<Usage> {
        self.continuous_usage.as_ref().map(|tracker| {
            tracker.snapshot(self.spec.unbilled_prompt_tokens, self.spec.image_tokens)
        })
    }

    /// The stream's first engine output, for the TTFT.
    fn note_first_token(&mut self) {
        if self.first_token_time.is_none() {
            self.first_token_time = Some(Instant::now());
            if let Some(timing) = &self.pd_timing {
                timing.record_first_decode_token(self.processor.backend_type, &self.dispatch.model);
            }
        }
    }

    /// The frame buffer takes its block before the stream's first frame, not
    /// at [`Self::open`]: a stream waiting for its engine's first message
    /// holds none. The block is laid with its capacity, not grown into: a
    /// block that replaces it while written frames are still held has this
    /// first size. Every frame is written behind [`Self::open_choice`], but
    /// the usage chunk that closes a stream no choice opened
    /// ([`Self::write_usage_chunk`]).
    fn lay_frame_block(&mut self) {
        if self.sse_buffer.capacity() == 0 {
            self.sse_buffer = BytesMut::with_capacity(CHAT_FIRST_BLOCK);
        }
    }

    /// A choice's first output opens it with the role chunk, as the engine's
    /// own server does, whether or not that output decodes to visible text (a
    /// special token the decoder skips, a partial UTF-8 sequence): a client
    /// timing its first chunk otherwise waits for the next step's text.
    async fn open_choice(&mut self, index: u32) -> Result<(), String> {
        debug_assert!(!self.is_open(index), "open_choice after the choice opened");
        self.lay_frame_block();
        let usage = self.usage_snapshot();
        if let Some(prompt_text) = self.prompt_text.take() {
            self.send_prompt_chunk(index, usage.as_ref(), prompt_text)
                .await?;
        } else {
            StreamingProcessor::send_role_chunk(
                self.tx,
                &mut self.sse_buffer,
                &self.chunk_frame,
                index,
                self.opens_tool_call,
                usage.as_ref(),
                self.emit_usage_null,
            )
            .await?;
        }
        self.choices[index as usize].opened = true;
        Ok(())
    }

    /// The chunk that opens the stream's first choice when the request asked
    /// its rendered prompt back: the role chunk with `prompt_text`, as a
    /// frame of its own that leaves at once. Written into the stream's
    /// buffer, which lives as long as the stream, it would grow that buffer
    /// to the prompt's size. A function of its own: a stream that was not
    /// asked runs none of it.
    async fn send_prompt_chunk(
        &mut self,
        index: u32,
        usage: Option<&Usage>,
        prompt_text: String,
    ) -> Result<(), String> {
        debug_assert!(
            self.sse_buffer.is_empty(),
            "the prompt rides the stream's first chunk"
        );
        // Room for the prompt and the chunk around it; a prompt whose text
        // needs escapes grows the frame.
        let mut own = BytesMut::with_capacity(prompt_text.len() + 1024);
        self.chunk_frame.write_chunk_with_prompt(
            &mut own,
            &prompt_text,
            &opening_choice(index, self.opens_tool_call),
            usage,
            self.emit_usage_null,
        );
        drop(prompt_text);
        self.prompt_frame_out = true;
        self.tx
            .send(Ok(own.freeze()))
            .await
            .map_err(|_| "Failed to send first chunk".to_string())?;
        // The body driving this reading hands the prompt's frame out on this
        // yield (see `DrivenBody`), so the channel is empty behind it: a
        // frame that sits there at the top of the reading's loop before the
        // first token's hand-off is a data frame ([`Self::read_engine`]).
        tokio::task::yield_now().await;
        Ok(())
    }

    /// Whether the choice's opening chunk went out. The check sits before
    /// every `open_choice` await: a chunk of an open choice, the common one,
    /// builds and moves no future for it.
    fn is_open(&self, index: u32) -> bool {
        self.choices[index as usize].opened
    }

    /// The logprobs of an engine chunk whose text made no delta (a marker a
    /// parser consumed, text a tool parser holds, tokens that decoded to
    /// nothing) go out on a chunk with an empty delta, as the engine's own
    /// server sends a step whose text made none: every generated token's
    /// entry reaches the client once, in order. Nothing without entries.
    async fn push_bare_logprobs(
        &mut self,
        index: u32,
        logprobs: Option<ChatLogProbs>,
        usage: Option<&Usage>,
    ) -> Result<(), String> {
        if !utils::has_entries(logprobs.as_ref()) {
            return Ok(());
        }
        let mut choice = assistant_choice(index, None, None, None);
        choice.logprobs = logprobs;
        StreamingProcessor::push_chunk(
            self.tx,
            &mut self.sse_buffer,
            &self.chunk_frame,
            &choice,
            usage,
            self.emit_usage_null,
        )
        .await
        .map_err(|()| "Failed to send logprobs chunk".to_string())
    }

    /// A chunk's logprobs view converted to the public API's shape, for the
    /// chunk shapes that carry them inside a serialized choice (a reasoning
    /// delta, a tool-call delta, a chunk with an empty delta); the plain text
    /// delta writes them straight from the view instead.
    fn logprobs_from(&self, view: Option<ProtoOutputLogProbs<'_>>) -> Option<ChatLogProbs> {
        view.map(|proto_logprobs| {
            utils::convert_proto_to_openai_logprobs(
                proto_logprobs,
                &self.tokenizer,
                self.spec.top_logprobs,
            )
        })
    }

    /// Phase 2: the main loop. The engine stream is polled once in place
    /// before the chunks written so far leave as a frame, so the messages
    /// ready at one poll leave as one frame, after the first token's, which
    /// leaves alone; the text a message releases goes through the one
    /// emission below, so nothing reaches the client without being parsed.
    /// After the engine's end the loop keeps turning until every choice's
    /// decoder and parsers have flushed.
    async fn read_engine(
        &mut self,
        grpc_stream: &mut ProtoStream,
    ) -> Result<(), utils::StreamFailure> {
        loop {
            // An engine that outlived the client's stream (every choice
            // closed, a locally stopped one streaming on past its stop) is
            // not polled again: the loop ends as it does at the engine's
            // end, and the driver aborts the engine stream.
            if self.final_indices.is_none() && !self.engine_outlived && self.engine_outlived_now() {
                self.engine_outlived = true;
            }
            let response = if self.final_indices.is_none() && !self.engine_outlived {
                // The packed read, kept inline here: the Messages and
                // completion loops read through
                // `StreamingProcessor::next_packed`, the same read as a
                // shared future, which on this stream cost about 85
                // instructions per delta (+1.1 percent of a 128-delta
                // request on the pair of record); this loop is the
                // most-travelled one, so its twin stays by measurement. It
                // yields once at the first token, as `next_packed` does for
                // the completion stream: this stream's first frame carries
                // the first token, and `DrivenBody` yields after its first
                // frame on its own (`next_packed` yields twice for the
                // Messages stream, whose first frame is `message_start`).
                // The engine is polled once in place before the chunks
                // written so far leave: a message it has ready joins the
                // frame being written, so the messages ready at one poll
                // leave as one frame; when it has none ready, the frame
                // leaves before the reader parks, so no text waits for the
                // engine. The frame carrying the first token leaves before
                // the engine is polled again, whatever is ready behind it:
                // the client's first token waits for nothing. The one poll
                // registers the reader's wake where the message will come
                // from; when the engine has nothing ready the frame leaves
                // from inside that poll (`flush_in_poll`) and the reader
                // parks on its wake, one poll per message on a paced
                // engine; `next` resumes the read only after a flush that
                // had to wait for the channel.
                let item = {
                    let mut next = std::pin::pin!(grpc_stream.next());
                    if self.first_token_out {
                        let mut waiting = None;
                        let polled = std::future::poll_fn(|cx| match next.as_mut().poll(cx) {
                            Poll::Ready(item) => Poll::Ready(Ok(Some(item))),
                            Poll::Pending => match StreamingProcessor::flush_in_poll(
                                self.tx,
                                &mut self.sse_buffer,
                            ) {
                                Ok(None) => Poll::Pending,
                                Ok(Some(frame)) => {
                                    waiting = Some(frame);
                                    Poll::Ready(Ok(None))
                                }
                                Err(error) => Poll::Ready(Err(error)),
                            },
                        })
                        .await?;
                        match polled {
                            Some(item) => {
                                // A message ready behind a burst's unsent
                                // bytes: its frame takes its room in one step.
                                StreamingProcessor::take_burst_room(&mut self.sse_buffer);
                                item
                            }
                            None => {
                                if let Some(frame) = waiting {
                                    self.tx
                                        .send(Ok(frame))
                                        .await
                                        .map_err(|_| "Failed to send chunks".to_string())?;
                                }
                                next.await
                            }
                        }
                    } else {
                        let frame_out = !self.sse_buffer.is_empty();
                        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
                        // Behind the prompt's chunk a first data frame
                        // that reached the flush bound left from inside
                        // its turn and sits in the channel: it is handed
                        // off as a frame that leaves here is.
                        if self.first_token_time.is_some()
                            && (frame_out || (self.prompt_frame_out && self.tx.capacity() == 0))
                        {
                            self.first_token_out = true;
                            // The first token's frame reaches the
                            // connection before the engine is read
                            // again: the body driving this reading
                            // hands it out on this yield and writes it
                            // (see `DrivenBody`).
                            tokio::task::yield_now().await;
                            // Behind the prompt's chunk this frame is not
                            // the body's first, and the body yields for
                            // its first frame alone: the reading yields
                            // once more, so the first token's frame is
                            // written too before the engine is read on.
                            if self.prompt_frame_out {
                                tokio::task::yield_now().await;
                            }
                        }
                        next.await
                    }
                };
                if item.is_none() && grpc_stream.client_left() {
                    // The client's departure ends the read here: text the
                    // decoder or a parser still holds can reach nobody, and
                    // the EOF flush would fail on the closed sender before
                    // the caller settles what was read.
                    return Ok(());
                }
                match item.transpose() {
                    Ok(response) => response,
                    Err(e) => {
                        // What was produced before the failure still goes out.
                        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
                        return Err(utils::StreamFailure::upstream(
                            e,
                            self.completion_tokens.delivered(),
                        ));
                    }
                }
            } else {
                None
            };
            let mut final_chunk = response.is_none();

            // The variant stays in this frame and the readers borrow it:
            // moving it into a reader's future by value would memmove the
            // whole variant once per message.
            let response = response.map(|response| response.into_response());
            // Text the stop decoder produced for this response, if any. Per-chunk
            // text and the end-of-stream flush both funnel into the shared emission
            // below, so neither can reach the client without being parsed.
            let pending = match &response {
                Some(ProtoResponseVariant::Chunk(chunk)) => self.read_chunk(chunk).await?,
                Some(ProtoResponseVariant::Complete(complete)) => {
                    self.read_complete(complete).await?
                }
                Some(ProtoResponseVariant::None) => continue,
                None => match self.read_end().await? {
                    StreamEnd::Finished => break,
                    StreamEnd::Nothing => continue,
                    StreamEnd::Text(pending, parser_eof) => {
                        final_chunk = parser_eof;
                        Some(pending)
                    }
                },
            };
            let Some(pending) = pending else {
                continue;
            };
            self.emit(pending, final_chunk).await?;
        }

        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
        Ok(())
    }

    /// An engine chunk: the choice's tokens through its stop decoder (or
    /// Symphony's reader, which emits its events here) into the text the
    /// emission parses, with the tokens of chunks that decoded to nothing
    /// yet counted with it.
    async fn read_chunk<'c>(
        &mut self,
        chunk: &'c ProtoGenerateStreamChunk,
    ) -> Result<Option<PendingText<'c>>, utils::StreamFailure> {
        // Track TTFT immediately on first chunk received from backend
        self.note_first_token();

        let index = chunk.index();

        // Once the local stop decoder has fired for an index, any further
        // engine chunk for it is the tail the engine generated for nobody
        // (an engine that saw the stop sends its Complete instead): counted,
        // not read; the request is aborted once every choice has closed,
        // until then another choice may still be streaming.
        let choice = utils::choice_mut(&mut self.choices, index)?;
        if choice.stopped {
            self.tail_tokens += chunk.token_ids().len() as u64;
            choice.tailed = true;
            return Ok(None);
        }

        self.completion_tokens.record_chunk(chunk);
        if let Some(usage) = &mut self.continuous_usage {
            usage.record_chunk(chunk);
        }

        if !self.is_open(index) {
            self.open_choice(index).await?;
        }

        // The choice's stop decoder, made on its first chunk as a copy of the
        // request's rules with a decode state of its own, and the fields the
        // step records into.
        let ChoiceState {
            stop_decoder,
            reader,
            finish_reason,
            matched_stop,
            stopped: choice_stopped,
            prompt_tokens,
            cached_tokens,
            reasoning_tokens,
            parsed_reasoning_tokens,
            ..
        } = &mut self.choices[index as usize];
        let stop_decoder = stop_decoder.get_or_insert_with(|| {
            StopSequenceDecoder::with_rules(
                self.tokenizer.clone(),
                self.stop_rules.clone(),
                self.skip_special_tokens,
            )
        });

        // Process tokens through stop decoder: Symphony's reader takes
        // them with their spans and gives events, the older path the text.
        // The step's events borrow the delta, so both leave the stream's
        // state for the step and come back once the chunks are out.
        let mut delta = std::mem::take(&mut self.delta);
        let symphony_events = match self.spec.symphony.as_ref() {
            Some(assignment) => {
                let mut events: Events<'_> = std::mem::take(&mut self.spare);
                let reader = match reader {
                    Some(reader) => reader,
                    None => reader.insert(
                        Reader::new(
                            assignment,
                            self.spec.tools.clone().unwrap_or_default(),
                            &mut events,
                        )?
                        .first_call_only(self.spec.first_tool_call_only)
                        .starts_calls_at_name(),
                    ),
                };
                let stopped =
                    reader.read(stop_decoder, chunk.token_ids(), &mut delta, &mut events)?;
                Some((events, stopped))
            }
            None => None,
        };
        let (chunk_text, should_stop) = match &symphony_events {
            Some((_, stopped)) => (String::new(), *stopped),
            None => StreamingProcessor::process_chunk_tokens(stop_decoder, chunk.token_ids())?,
        };

        if should_stop {
            // Stop-decoder match takes precedence: pin "stop" even if
            // the backend's eventual Complete carries "length" (the
            // local stop sequence fired first). Any pre-stop text in
            // `chunk_text` is still emitted by `emit` before the finish
            // reason is flushed in Phase 4.
            if finish_reason.is_none() {
                *finish_reason = Some("stop".to_string());
                *matched_stop = stop_decoder
                    .matched_stop()
                    .map(|s| Value::String(s.to_string()));
            }
            *choice_stopped = true;
            // The choice closes here, as its Complete would close it: the
            // counts of the chunk the stop matched in are its counts (the
            // engine's own server counts a stopped request through that
            // step as well), and the tracker settles what the stream had
            // reached. What the engine generates past this step is the tail
            // the abort cuts, never the client's usage.
            *prompt_tokens = Some(chunk.prompt_tokens());
            *cached_tokens = chunk.cached_tokens();
            *reasoning_tokens = chunk.reasoning_tokens();
            self.completion_tokens.record_local_stop(index);
        }

        if let Some((mut events, _)) = symphony_events {
            // Recorded before the usage is snapshotted, so a continuous
            // usage counts the reasoning text it rides with.
            let chunk_reasoning_tokens = reasoning_text_tokens(events.as_slice());
            if chunk_reasoning_tokens > 0 {
                *parsed_reasoning_tokens += chunk_reasoning_tokens;
                if let Some(tracker) = &mut self.continuous_usage {
                    tracker.record_reasoning(index, chunk_reasoning_tokens);
                }
            }
            let usage = self.usage_snapshot();
            let mut choice_logprobs = chunk.output_logprobs();
            let provenance = &mut self.choices[index as usize].provenance;
            if self.include_internal_content && matches!(chunk, ProtoGenerateStreamChunk::Sglang(_))
            {
                provenance
                    .get_or_insert_with(|| {
                        Box::new(Provenance::new(self.spec.reasoning_in_prefill))
                    })
                    .record(self.tokenizer.as_ref(), self.skip_special_tokens, chunk);
            }
            if !self.spec.logprobs && provenance.is_some() {
                // These scores were requested for internal_content only.
                choice_logprobs = None;
            }
            let mut pending = events.consume();
            while StreamingProcessor::write_events(
                &mut self.sse_buffer,
                &self.chunk_frame,
                index,
                &mut pending,
                provenance.as_deref_mut(),
                &mut choice_logprobs,
                &self.tokenizer,
                self.spec.top_logprobs,
                usage.as_ref(),
                self.emit_usage_null,
            ) {
                StreamingProcessor::flush_when_full(self.tx, &mut self.sse_buffer)
                    .await
                    .map_err(|()| "Failed to send chunk".to_string())?;
            }
            drop(pending);
            self.spare = events.recycle();
            self.delta = delta;
            // The stop ended the choice's output: the reader ends it now,
            // with the finish "stop", as its Complete would have (the
            // decoder holds no tail past a stop).
            if should_stop {
                self.end_reader(index, None).await?;
            }
            return Ok(None);
        }
        self.delta = delta;

        if chunk_text.is_empty() {
            self.choices[index as usize].held_tokens += chunk.token_ids().len() as u32;
            // The chunk's logprobs still reach the client, on a chunk with
            // an empty delta, as the engine's own server sends a step whose
            // text made no delta: every generated token's entry goes out once.
            let logprobs = self.logprobs_from(chunk.output_logprobs());
            if utils::has_entries(logprobs.as_ref()) {
                let usage = self.usage_snapshot();
                self.push_bare_logprobs(index, logprobs, usage.as_ref())
                    .await?;
            }
            return Ok(None);
        }

        let choice_logprobs = chunk.output_logprobs();

        let chunk_tokens = chunk.token_ids().len() as u32
            + std::mem::take(&mut self.choices[index as usize].held_tokens);
        Ok(Some((index, chunk_text, choice_logprobs, chunk_tokens)))
    }

    /// A choice's Complete: its decoder finished, its counts and finish
    /// reason recorded (a local stop match keeps precedence), and, for a
    /// choice Symphony reads, its output ended here; otherwise the text the
    /// decoder still held goes to the emission. The Complete of a choice the
    /// engine streamed past its local stop adds only its speculative counts.
    async fn read_complete(
        &mut self,
        complete: &ProtoGenerateComplete,
    ) -> Result<Option<PendingText<'static>>, utils::StreamFailure> {
        let index = complete.index();
        let request_id = &self.dispatch.request_id;

        // The Complete of a choice the engine generated past its local stop
        // (another choice kept the stream open) is the tail's end: the
        // choice closed at its stop with that step's counts, so only the
        // counts the stop could not know are taken from it.
        let choice = utils::choice_mut(&mut self.choices, index)?;
        if choice.tailed {
            choice.completed = true;
            choice.spec_accepted = complete.spec_accepted_tokens();
            choice.spec_drafted = complete.spec_draft_tokens();
            return Ok(None);
        }

        // Complete byte decoding before routing held text through the
        // same reasoning/tool parsers as ordinary chunks.
        let ChoiceState {
            stop_decoder,
            reader,
            stopped,
            finish_reason,
            matched_stop,
            completed,
            prompt_tokens,
            ..
        } = choice;
        let flushed = match stop_decoder {
            Some(decoder) => {
                let tail = decoder
                    .finish()
                    .map_err(|e| decoding_failed(reader.as_mut(), e))?;
                utils::warn_detokenize_recoveries(request_id, index, decoder);
                if decoder.is_stopped() {
                    *stopped = true;
                    *finish_reason = Some("stop".to_string());
                    *matched_stop = decoder.matched_stop().map(|s| Value::String(s.to_string()));
                }
                match tail {
                    SequenceDecoderOutput::Text(text)
                    | SequenceDecoderOutput::StoppedWithText(text)
                        if !text.is_empty() =>
                    {
                        Some(text)
                    }
                    _ => None,
                }
            }
            None => None,
        };

        // Store metadata
        *completed = true;
        *prompt_tokens = Some(complete.prompt_tokens());

        self.completion_tokens.record_complete(complete);
        if let Some(usage) = &mut self.continuous_usage {
            usage.record_complete(complete);
        }

        // A choice's first engine output may be its Complete (a
        // completion with no tokens: a finish that carries none
        // comes without a Chunk). It opens the choice as a first
        // Chunk does, the role chunk before the finish chunk, and
        // records the stream's first-token time; its usage, as a
        // first Chunk's, counts the output it rides on.
        self.note_first_token();
        if !self.is_open(index) {
            self.open_choice(index).await?;
        }

        let choice = &mut self.choices[index as usize];
        choice.cached_tokens = complete.cached_tokens();
        choice.reasoning_tokens = complete.reasoning_tokens();
        choice.spec_accepted = complete.spec_accepted_tokens();
        choice.spec_drafted = complete.spec_draft_tokens();

        // A local stop-decoder match already pinned "stop" for this
        // index; don't let the engine's finish reason overwrite it.
        if !choice.stopped {
            choice.finish_reason = Some(complete.finish_reason().to_string());
            choice.matched_stop = complete.matched_stop_json();
        }

        // Symphony ends the choice's output here: the decoder's last
        // text, then the engine's finish (a choice the gateway's own stop
        // ended was ended at its stop). The finish chunk is Phase 4's, with
        // the matched stop; the `Finish` event gives it the calls made, and
        // the usage the reasoning tokens. A choice whose first engine output
        // is its Complete has no reader yet: it gets one for its end, so an
        // output of no tokens is recorded as every output is.
        if self.spec.symphony.is_some() {
            if !choice.reader.as_ref().is_some_and(|reader| reader.ended()) {
                self.end_reader(index, flushed).await?;
            }
            return Ok(None);
        }

        // Don't break - continue reading all Complete messages for n>1
        // Text the decoder held for a partial stop match: the
        // tokens that produced it were counted as held.
        Ok(flushed.map(|text| {
            (
                index,
                text,
                None,
                std::mem::take(&mut self.choices[index as usize].held_tokens),
            )
        }))
    }

    /// A choice Symphony reads ends: the decoder's last text (`flushed`) is
    /// the reader's, then its output ends with the choice's finish reason
    /// (the engine's, or the "stop" a local stop pinned), a stop sequence's
    /// as another finish than the model's stop ([`engine_finish`]). The
    /// `Finish` event says what the Complete frame would have: the calls
    /// made, for the finish reason, and the reasoning tokens, for the usage.
    /// A choice without a reader yet (its first engine output is its
    /// Complete) gets one for its end, so an output of no tokens is recorded
    /// as every output is.
    async fn end_reader(
        &mut self,
        index: u32,
        flushed: Option<String>,
    ) -> Result<(), utils::StreamFailure> {
        let Some(assignment) = self.spec.symphony.as_ref() else {
            return Ok(());
        };
        let request_id = &self.dispatch.request_id;
        let mut delta = std::mem::take(&mut self.delta);
        let mut events: Events<'_> = std::mem::take(&mut self.spare);
        let ChoiceState {
            finish_reason,
            matched_stop,
            reader,
            has_tool_calls,
            parsed_reasoning_tokens,
            ..
        } = &mut self.choices[index as usize];
        let reason = finish_reason.as_deref().unwrap_or("stop");
        let finish = engine_finish(reason, matched_stop.as_ref());
        let reader = match reader {
            Some(reader) => reader,
            None => reader.insert(
                Reader::new(
                    assignment,
                    self.spec.tools.clone().unwrap_or_default(),
                    &mut events,
                )?
                .first_call_only(self.spec.first_tool_call_only)
                .starts_calls_at_name(),
            ),
        };
        if let Some(text) = flushed {
            reader.tail(text, &mut delta, &mut events)?;
        }
        let who = Who {
            request_id,
            model: &self.dispatch.model,
            choice: index,
        };
        reader.end(finish, who, &mut events)?;
        if let Some(finished) = finished(events.as_slice()) {
            *has_tool_calls = finished.tool_calls > 0;
            *parsed_reasoning_tokens = finished.reasoning_tokens;
        }
        let usage = self.usage_snapshot();
        let mut no_logprobs: Option<ProtoOutputLogProbs<'_>> = None;
        let mut pending = events.consume();
        while StreamingProcessor::write_events(
            &mut self.sse_buffer,
            &self.chunk_frame,
            index,
            &mut pending,
            self.choices[index as usize].provenance.as_deref_mut(),
            &mut no_logprobs,
            &self.tokenizer,
            self.spec.top_logprobs,
            usage.as_ref(),
            self.emit_usage_null,
        ) {
            StreamingProcessor::flush_when_full(self.tx, &mut self.sse_buffer)
                .await
                .map_err(|()| "Failed to send chunk".to_string())?;
        }
        drop(pending);
        self.spare = events.recycle();
        self.delta = delta;
        Ok(())
    }

    /// Whether the engine has outlived the client's stream: every expected
    /// choice is closed (its Complete came or its local stop fired) while a
    /// stopped choice without its Complete has streamed on past its stop,
    /// so the engine is generating a tail nobody receives. A stopped choice
    /// whose next message has not come yet is waited for: an engine that
    /// saw the stop (an EOS id, a stop the request also gave it) ends the
    /// choice on that step and its Complete is the next message, so nothing
    /// is aborted and the Complete is read as always; a chunk instead is
    /// the tail. Nothing to look at while no stop has fired.
    fn engine_outlived_now(&self) -> bool {
        let mut open_stops = 0u32;
        let mut completed = 0u32;
        let mut tailed = false;
        for choice in &self.choices {
            if choice.completed {
                completed += 1;
            } else if choice.stopped {
                open_stops += 1;
                tailed |= choice.tailed;
            }
        }
        tailed && completed + open_stops >= self.spec.expected_choices
    }

    /// The engine stream, released before the client's finish is written.
    /// An engine the gateway's own stop outlived is aborted now: dropping
    /// the stream un-marked is the abort path a client disconnect takes (the
    /// abort RPC or frame, and the worker's end of the stream drained off
    /// this task), so the slot goes back to the engine's batch within a step
    /// instead of running to `max_tokens` for nobody. Its end states this
    /// reader's three counts ([`ProtoStream::abort_past_stop`]). An engine
    /// that ended on its own is marked completed, so that its drop sends no
    /// abort.
    fn release_engine(&self, mut grpc_stream: ProtoStream, endpoint: &'static str) {
        if !self.engine_outlived {
            grpc_stream.mark_completed();
            return;
        }
        Metrics::record_local_stop_abort(LocalStopAbort {
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: self.processor.backend_type,
            model_id: &self.dispatch.model,
            endpoint,
            tail_tokens: self.tail_tokens,
        });
        grpc_stream.abort_past_stop(|| {
            let counts = self.counts();
            (counts.prompt, counts.completion, counts.cached)
        });
    }

    /// The engine's end, one pass per call: first the choices Symphony reads
    /// whose Complete never came are ended as aborts, then every remaining
    /// choice's decoder and parsers get their turn, one (index, EOF) turn
    /// per pass, until none is left.
    async fn read_end(&mut self) -> Result<StreamEnd, utils::StreamFailure> {
        let request_id = &self.dispatch.request_id;

        // A choice Symphony reads whose Complete never came: the decoder's
        // last text is the reader's, then the output ends as an abort so
        // what the engine holds goes out, as the older parsers' flush
        // below sends theirs. Those indices are not the loop's below.
        let unended: Vec<u32> = (0..self.choices.len() as u32)
            .filter(|index| {
                self.choices[*index as usize]
                    .reader
                    .as_ref()
                    .is_some_and(|reader| !reader.ended())
            })
            .collect();
        for index in unended {
            let ChoiceState {
                reader,
                stop_decoder,
                stopped,
                finish_reason,
                matched_stop,
                has_tool_calls,
                parsed_reasoning_tokens,
                ..
            } = &mut self.choices[index as usize];
            let Some(reader) = reader else {
                continue;
            };
            let mut delta = std::mem::take(&mut self.delta);
            let mut events: Events<'_> = std::mem::take(&mut self.spare);
            if let Some(decoder) = stop_decoder {
                let tail = decoder.finish().map_err(|e| reader.failed(e.to_string()))?;
                utils::warn_detokenize_recoveries(request_id, index, decoder);
                if decoder.is_stopped() {
                    *stopped = true;
                    *finish_reason = Some("stop".to_string());
                    *matched_stop = decoder.matched_stop().map(|s| Value::String(s.to_string()));
                }
                if let SequenceDecoderOutput::Text(text)
                | SequenceDecoderOutput::StoppedWithText(text) = tail
                {
                    reader.tail(text, &mut delta, &mut events)?;
                }
            }
            let who = Who {
                request_id,
                model: &self.dispatch.model,
                choice: index,
            };
            reader.end(EngineFinish::Abort, who, &mut events)?;
            // The `Finish` event says what the Complete frame would have:
            // the calls made, for the finish reason, and the reasoning
            // tokens, for the usage.
            if let Some(finished) = finished(events.as_slice()) {
                *has_tool_calls = finished.tool_calls > 0;
                *parsed_reasoning_tokens = finished.reasoning_tokens;
            }
            let usage = self.usage_snapshot();
            let mut no_logprobs: Option<ProtoOutputLogProbs<'_>> = None;
            let mut pending = events.consume();
            while StreamingProcessor::write_events(
                &mut self.sse_buffer,
                &self.chunk_frame,
                index,
                &mut pending,
                self.choices[index as usize].provenance.as_deref_mut(),
                &mut no_logprobs,
                &self.tokenizer,
                self.spec.top_logprobs,
                usage.as_ref(),
                self.emit_usage_null,
            ) {
                StreamingProcessor::flush_when_full(self.tx, &mut self.sse_buffer)
                    .await
                    .map_err(|()| "Failed to send chunk".to_string())?;
            }
            drop(pending);
            self.spare = events.recycle();
            self.delta = delta;
        }

        // Finish decoder text before sending EOF to the parsers. A
        // clean transport EOF does not supply Complete metadata.
        let choices = &self.choices;
        let indices = self.final_indices.get_or_insert_with(|| {
            (0..choices.len() as u32)
                .filter(|index| {
                    let choice = &choices[*index as usize];
                    (choice.stop_decoder.is_some() || choice.reasoning_parser.is_some())
                        && choice.reader.is_none()
                })
                .flat_map(|index| [(index, true), (index, false)])
                .collect()
        });
        let Some((index, parser_eof)) = indices.pop() else {
            return Ok(StreamEnd::Finished);
        };
        let text = if parser_eof {
            String::new()
        } else {
            let ChoiceState {
                stop_decoder,
                stopped,
                finish_reason,
                matched_stop,
                ..
            } = &mut self.choices[index as usize];
            match stop_decoder {
                Some(decoder) => {
                    let tail = decoder.finish().map_err(|e| e.to_string())?;
                    utils::warn_detokenize_recoveries(request_id, index, decoder);
                    if decoder.is_stopped() {
                        *stopped = true;
                        *finish_reason = Some("stop".to_string());
                        *matched_stop =
                            decoder.matched_stop().map(|s| Value::String(s.to_string()));
                    }
                    match tail {
                        SequenceDecoderOutput::Text(text)
                        | SequenceDecoderOutput::StoppedWithText(text) => text,
                        _ => String::new(),
                    }
                }
                None => String::new(),
            }
        };
        if !parser_eof && text.is_empty() {
            return Ok(StreamEnd::Nothing);
        }
        Ok(StreamEnd::Text(
            (
                index,
                text,
                None,
                std::mem::take(&mut self.choices[index as usize].held_tokens),
            ),
            parser_eof,
        ))
    }

    /// The one emission: text a message released goes through the reasoning
    /// parser, then the tool parsers, then out as content, each as the chunks
    /// the public API streams; `final_chunk` is the parsers' EOF turn.
    async fn emit(
        &mut self,
        pending: PendingText<'_>,
        final_chunk: bool,
    ) -> Result<(), utils::StreamFailure> {
        let (index, text, mut choice_logprobs, chunk_tokens) = pending;
        let model = &self.dispatch.model;
        let mut usage = self.usage_snapshot();

        // Text that reaches here without an engine chunk before it (a
        // decoder flush on the terminal frame) still opens its choice.
        if !self.is_open(index) {
            self.open_choice(index).await?;
        }

        // Calculate delta
        let mut delta = text;

        // Reasoning content handling
        let in_reasoning = if self.spec.separate_reasoning && self.reasoning_parser_available {
            let (normal_text, reasoning_choice, in_reasoning, chunk_reasoning_tokens) =
                self.processor.process_reasoning_stream(
                    (!final_chunk).then_some(delta.as_str()),
                    chunk_tokens,
                    index,
                    &mut self.choices[index as usize].reasoning_parser,
                    self.thinking_override,
                    self.think_in_prefill,
                    self.spec.json_mode,
                    self.reasoning_parser_name.as_deref(),
                    model,
                );
            // Recorded before this frame's usage is snapshotted again, so
            // a continuous usage counts the reasoning text it rides with,
            // and the content or tool chunks that follow in the frame
            // agree with it.
            if chunk_reasoning_tokens > 0 {
                self.choices[index as usize].parsed_reasoning_tokens += chunk_reasoning_tokens;
                if let Some(tracker) = &mut self.continuous_usage {
                    tracker.record_reasoning(index, chunk_reasoning_tokens);
                    usage = Some(
                        tracker.snapshot(self.spec.unbilled_prompt_tokens, self.spec.image_tokens),
                    );
                }
            }
            if let Some(mut choice) = reasoning_choice {
                // The chunk's token logprobs ride on its reasoning delta when
                // none of its text is content, as on a content delta.
                if normal_text.is_empty() {
                    choice.logprobs = self.logprobs_from(choice_logprobs.take());
                }
                StreamingProcessor::push_chunk(
                    self.tx,
                    &mut self.sse_buffer,
                    &self.chunk_frame,
                    &choice,
                    usage.as_ref(),
                    self.emit_usage_null,
                )
                .await
                .map_err(|()| "Failed to send reasoning chunk".to_string())?;
            }
            delta = normal_text;
            in_reasoning
        } else {
            false
        };

        if final_chunk && delta.is_empty() {
            return Ok(());
        }

        // Tool call handling
        let tool_choice_enabled = !matches!(
            self.spec.tool_choice,
            Some(ToolChoice::Value(ToolChoiceValue::None))
        );

        if let Some(tools_ref) = self.spec.tools.as_ref() {
            if !in_reasoning
                && tool_choice_enabled
                && (self.tool_parser_available || self.used_json_schema)
            {
                let ChoiceState {
                    tool_parser,
                    has_tool_calls,
                    ..
                } = &mut self.choices[index as usize];
                let mut tool_choices = if self.is_specific_function {
                    // Handle specific function case - emit tool call deltas with arguments
                    StreamingProcessor::process_specific_function_stream(
                        &delta,
                        index,
                        has_tool_calls,
                        self.spec.tool_choice.as_ref(),
                        model,
                        self.spec.history_tool_calls_count,
                    )
                } else {
                    // Use incremental parser for regular/required modes
                    self.processor
                        .process_tool_calls_stream(
                            &delta,
                            index,
                            tool_parser,
                            has_tool_calls,
                            tools_ref,
                            self.tool_parser_name.as_deref(),
                            model,
                            self.spec.history_tool_calls_count,
                            self.used_json_schema,
                            self.spec.first_tool_call_only,
                            self.spec.json_mode,
                        )
                        .await
                };

                // The chunk's logprobs ride on the first of its tool-call
                // deltas, as on a content delta; a chunk the parser holds
                // whole goes out as an empty delta with them.
                if let Some(first) = tool_choices.first_mut() {
                    first.logprobs = self.logprobs_from(choice_logprobs.take());
                }
                for choice in &tool_choices {
                    StreamingProcessor::push_chunk(
                        self.tx,
                        &mut self.sse_buffer,
                        &self.chunk_frame,
                        choice,
                        usage.as_ref(),
                        self.emit_usage_null,
                    )
                    .await
                    .map_err(|()| "Failed to send tool call chunk".to_string())?;
                }
                let leftover = self.logprobs_from(choice_logprobs);
                self.push_bare_logprobs(index, leftover, usage.as_ref())
                    .await?;

                // Always skip regular content when tool parsing is active
                // Parser either emitted chunks or buffered content
                return Ok(());
            }
        }

        // Regular content emission: a delta carrying the token's logprobs (the
        // common chunk of a logprobs stream) is written in one pass from the
        // engine message's view.
        if !delta.is_empty() {
            if let Some(view) = choice_logprobs.take() {
                self.chunk_frame.write_text_delta_logprobs_view(
                    &mut self.sse_buffer,
                    index,
                    TextDelta::Content,
                    &delta,
                    view,
                    utils::requested_alternatives(self.spec.top_logprobs),
                    utils::token_decoder(&self.tokenizer),
                    usage.as_ref(),
                    self.emit_usage_null,
                );
                StreamingProcessor::flush_when_full(self.tx, &mut self.sse_buffer)
                    .await
                    .map_err(|()| "Failed to send content chunk".to_string())?;
            } else {
                let choice = assistant_choice(index, Some(delta), None, None);
                StreamingProcessor::push_chunk(
                    self.tx,
                    &mut self.sse_buffer,
                    &self.chunk_frame,
                    &choice,
                    usage.as_ref(),
                    self.emit_usage_null,
                )
                .await
                .map_err(|()| "Failed to send content chunk".to_string())?;
            }
        }
        // A chunk whose text made no delta (a marker the reasoning parser
        // consumed) still carries its logprobs, on a chunk with an empty delta.
        let leftover = self.logprobs_from(choice_logprobs);
        self.push_bare_logprobs(index, leftover, usage.as_ref())
            .await?;
        Ok(())
    }

    /// Phase 3: the end-of-stream parser flush: first any text still buffered
    /// as a prospective tool call that never materialized (dropping it
    /// produced fully-empty streams), then any parsed-but-unstreamed tool
    /// arguments.
    async fn flush_parsers(&mut self, usage: Option<&Usage>) -> Result<(), utils::StreamFailure> {
        for (index, choice) in self.choices.iter_mut().enumerate() {
            let Some(parser_guard) = &mut choice.tool_parser else {
                continue;
            };
            debug_assert!(
                choice.opened,
                "a tool parser for a choice that never opened"
            );
            let index = index as u32;
            let leftover_text = parser_guard.take_unstreamed_normal_text();
            if !leftover_text.is_empty() {
                StreamingProcessor::push_chunk(
                    self.tx,
                    &mut self.sse_buffer,
                    &self.chunk_frame,
                    &assistant_choice(index, Some(leftover_text), None, None),
                    usage,
                    self.emit_usage_null,
                )
                .await
                .map_err(|()| "Failed to send flushed content chunk".to_string())?;
            }

            if let Some(mut unstreamed_items) = parser_guard.get_unstreamed_tool_args() {
                if self.spec.first_tool_call_only {
                    utils::keep_first_tool_call_items(&mut unstreamed_items);
                }
                for tool_call_item in unstreamed_items {
                    let tool_call_delta = ToolCallDelta {
                        index: tool_call_item.tool_index as u32,
                        id: None,
                        tool_type: None,
                        function: Some(FunctionCallDelta {
                            name: None,
                            arguments: if tool_call_item.parameters.is_empty() {
                                None
                            } else {
                                Some(tool_call_item.parameters)
                            },
                        }),
                    };

                    StreamingProcessor::push_chunk(
                        self.tx,
                        &mut self.sse_buffer,
                        &self.chunk_frame,
                        &assistant_choice(index, None, None, Some(vec![tool_call_delta])),
                        usage,
                        self.emit_usage_null,
                    )
                    .await
                    .map_err(|()| "Failed to send unstreamed tool args".to_string())?;
                }
            }
        }
        Ok(())
    }

    /// How many choices have closed: each has the prompt count its close
    /// reported, from its `Complete` or from the chunk the gateway's own stop
    /// matched in.
    fn closed_choices(&self) -> u32 {
        self.choices
            .iter()
            .filter(|choice| choice.prompt_tokens.is_some())
            .count() as u32
    }

    /// The counters once, for the usage chunk, the settlement and the
    /// metrics: every choice shares one prompt, so prompt/cache counts take
    /// max; completion and reasoning counts sum across choices.
    fn counts(&self) -> TokenCounts {
        let choices = &self.choices;
        TokenCounts {
            prompt: choices
                .iter()
                .filter_map(|choice| choice.prompt_tokens)
                .max()
                .unwrap_or(0),
            completion: self.completion_tokens.total(),
            cached: choices
                .iter()
                .map(|choice| choice.cached_tokens)
                .max()
                .unwrap_or(0),
            reasoning: choices.iter().map(|choice| choice.reasoning_tokens).sum(),
            spec_accepted: choices.iter().map(|choice| choice.spec_accepted).sum(),
            spec_drafted: known_spec_drafted(
                choices
                    .iter()
                    .map(|choice| (choice.spec_accepted, choice.spec_drafted)),
            ),
        }
    }

    /// The stream's usage when its wire reports one, from [`Self::counts`].
    /// Built by the non-streamed answer's builder: the usage chunk carries
    /// the usage object that answer carries.
    fn final_usage(&self) -> Option<Usage> {
        self.shape.reports_usage.then(|| {
            chat_usage(
                self.counts().usage(),
                (self.reasoning_parser_available || self.spec.symphony.is_some()).then(|| {
                    self.choices
                        .iter()
                        .map(|choice| choice.parsed_reasoning_tokens)
                        .sum()
                }),
                self.spec.unbilled_prompt_tokens,
                self.spec.image_tokens,
            )
        })
    }

    /// Phase 4: the finish reason chunks. Partial counters are not advertised
    /// as a final aggregate if the backend omitted a choice's Complete frame.
    async fn send_finish_chunks(
        &mut self,
        final_usage: Option<&Usage>,
        usage: Option<&Usage>,
    ) -> Result<(), utils::StreamFailure> {
        let complete_usage = self.closed_choices() >= self.spec.expected_choices;
        // One finish chunk per finished choice, in index order.
        let finished = self
            .choices
            .iter()
            .filter(|choice| choice.finish_reason.is_some())
            .count();
        let mut position = 0;
        for (index, choice) in self.choices.iter().enumerate() {
            let Some(finish_reason) = choice.finish_reason.as_deref() else {
                continue;
            };
            debug_assert!(
                choice.opened,
                "a finish chunk for a choice that never opened"
            );
            let index = index as u32;
            position += 1;
            let final_finish_reason = if choice.has_tool_calls && finish_reason == "stop" {
                "tool_calls".to_string()
            } else {
                finish_reason.to_string()
            };

            let matched_stop_value = choice.matched_stop.clone();

            // The wire says which finish chunk carries the final usage
            // (DeepSeek's last one).
            let finish_usage =
                if complete_usage && self.shape.final_usage_on.carries(position, finished) {
                    final_usage
                } else {
                    usage
                };
            let finish_choice = ChatStreamChoice {
                finish_reason: Some(final_finish_reason),
                matched_stop: matched_stop_value,
                ..assistant_choice(index, None, None, None)
            };
            StreamingProcessor::push_chunk(
                self.tx,
                &mut self.sse_buffer,
                &self.chunk_frame,
                &finish_choice,
                finish_usage,
                self.emit_usage_null,
            )
            .await
            .map_err(|()| "Failed to send finish chunk".to_string())?;
        }
        Ok(())
    }

    /// Phase 5: the usage-only chunk of the wires that close with one.
    fn write_usage_chunk(&mut self, final_usage: Option<&Usage>) {
        if self.shape.final_usage_on.sends_usage_chunk() {
            if let Some(final_usage) = final_usage {
                self.lay_frame_block();
                self.chunk_frame
                    .write_usage_chunk(&mut self.sse_buffer, final_usage);
            }
        }
    }

    /// The end: the reservation settled with what the stream used
    /// ([`Self::counts`] as [`TokenCounts::settlement`] takes them), and the
    /// streaming metrics recorded.
    /// `client_left` says the read ended with the client's leaving, not with the engine's end:
    /// the reservation is still settled, but no terminal router metric is recorded for it, as
    /// the HTTP router has none for a disconnect (neither a completed request nor a failure).
    async fn settle_and_record(
        self,
        reservation: Option<Arc<SharedReservationHandle>>,
        client_left: bool,
    ) {
        let model = &self.dispatch.model;
        let counts = self.counts();
        let (total_prompt, total_completion) = (counts.prompt, counts.completion);
        if let Some(handle) = reservation {
            // `prompt_tokens` has one entry per closed index: from its
            // `Complete`, or from the chunk the gateway's own stop matched
            // in. A clean EOF that didn't close every expected `n>1` choice
            // has only partial usage -- settling with that would understate
            // the real cost. Keep the reserved amount as final instead.
            let expected_choices = self.spec.expected_choices;
            if self.closed_choices() < expected_choices {
                handle.close_reserved_only().await;
            } else {
                handle.settle_success(counts.settlement()).await;
            }
        }
        if client_left {
            return;
        }
        // Both clocks include the RPC's wait for response headers: they run
        // from the dispatch carried in `start_time` (the prefill dispatch for PD).
        let stream_base = self.start_time;
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: self.processor.backend_type,
            model_id: model,
            endpoint: metrics_labels::ENDPOINT_CHAT,
            ttft: self.first_token_time.map(|t| t.duration_since(stream_base)),
            dispatch_wait: self.dispatch_wait.map(|waited| waited.since_entry),
            dispatch_wait_after_body: self.dispatch_wait.map(|waited| waited.since_body),
            generation_duration: stream_base.elapsed(),
            input_tokens: Some(total_prompt as u64),
            cached_tokens: Some(u64::from(counts.cached)),
            output_tokens: total_completion as u64,
        });
    }
}

/// The Messages content-block machine: the index of the block being
/// written and which kind of block is open (at most one at a time), with
/// the events that open and stop them. Reasoning, text and tool calls can
/// alternate; every stop gives the next block the next index.
#[derive(Default)]
struct ContentBlocks {
    index: u32,
    thinking_open: bool,
    text_open: bool,
    tool_open: bool,
    /// The open `tool_use` block's object rule: whether its arguments were
    /// seen to open an object, and its id for the log line when not.
    tool_input: ToolInput,
    /// The request's `thinking.display` withholds the thinking text
    /// (`omitted`): a thinking block closes with one empty `thinking_delta`
    /// before its signature.
    thinking_text_withheld: bool,
}

/// The object rule of a streamed `tool_use` block's `input`, kept per open
/// block by both machines of the Messages stream (the parsers'
/// [`ContentBlocks`], and Symphony's, whose events
/// [`StreamingProcessor::send_symphony_blocks`] writes): the block's
/// `input_json_delta`s go out once the arguments' first non-blank byte has
/// opened an object; arguments that open with anything else are not
/// written, so the block keeps the empty object it started with, as the
/// buffered answer's does (`processor::object_input`), and the fallback is
/// named once in the log. A `tool_use` block's `input` is an object in the
/// Messages contract; a stream whose pieces spelled an array or a string
/// would assemble at the client into a block that no request side, this
/// gateway's included, takes back.
#[derive(Default, Debug)]
struct ToolInput {
    /// The open block's id, for the log line.
    id: String,
    /// What the open block's arguments have shown so far.
    arguments: ToolArguments,
}

impl ToolInput {
    /// A `tool_use` block opened for the call `id`: its arguments' first
    /// non-blank byte decides.
    fn opened(&mut self, id: &str) {
        self.id.clear();
        self.id.push_str(id);
        self.arguments = ToolArguments::Undecided;
    }

    /// Whether `partial_json` goes out as the open block's `input_json_delta`:
    /// the first non-blank byte decides for the block, and the log line of a
    /// block whose arguments open no object names `function`; blank pieces
    /// before that byte go nowhere either.
    fn takes(&mut self, function: &'static str, partial_json: &str) -> bool {
        if self.arguments == ToolArguments::Undecided {
            let Some(first) = partial_json.trim_start().chars().next() else {
                return false;
            };
            if first == '{' {
                self.arguments = ToolArguments::Object;
            } else {
                self.arguments = ToolArguments::Dropped;
                warn!(
                    function = function,
                    tool_call_id = %self.id,
                    error = %format!(
                        "the arguments do not open an object (they open like {})",
                        argument_kind(first)
                    ),
                    "Failed to parse tool call arguments, defaulting to empty object"
                );
            }
        }
        self.arguments == ToolArguments::Object
    }
}

/// What the open `tool_use` block's arguments have shown so far: nothing
/// yet, an opening brace, or a first byte that is no object's.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
enum ToolArguments {
    #[default]
    Undecided,
    Object,
    Dropped,
}

/// What the first non-blank byte of a call's arguments opens like, for the
/// log line of a call whose arguments do not open an object: the byte is
/// all the stream has read, so the words claim no more than it shows (the
/// buffered answer's log names the parsed kind, having parsed).
fn argument_kind(first: char) -> &'static str {
    match first {
        '[' => "an array",
        '"' => "a string",
        '-' | '0'..='9' => "a number",
        't' | 'f' | 'n' => "a literal",
        _ => "something that is not JSON",
    }
}

impl ContentBlocks {
    /// The machine of a stream whose display withholds the thinking text
    /// when `thinking_text_withheld`.
    fn new(thinking_text_withheld: bool) -> Self {
        Self {
            thinking_text_withheld,
            ..Self::default()
        }
    }

    /// Stop the open content block, if any, so the next block gets the next
    /// index. The one exit of a thinking block: it closes as the public API
    /// closes one ([`MessageStreamEvent::thinking_block_close`]), the
    /// signature just before the stop, and one empty `thinking_delta` first
    /// when the display withheld the text.
    async fn stop_open(&mut self, tx: &SseSender, buffer: &mut BytesMut) -> Result<(), String> {
        if std::mem::take(&mut self.thinking_open) {
            for event in
                MessageStreamEvent::thinking_block_close(self.index, self.thinking_text_withheld)
            {
                StreamingProcessor::write_messages_event(tx, buffer, &event).await?;
            }
            self.index += 1;
            Ok(())
        } else {
            StreamingProcessor::stop_open_block(
                tx,
                buffer,
                &mut self.index,
                [&mut self.text_open, &mut self.tool_open],
            )
            .await
        }
    }

    /// Start `content_block` at the current index, after stopping the open
    /// block.
    async fn start(
        &mut self,
        tx: &SseSender,
        buffer: &mut BytesMut,
        content_block: ContentBlock,
    ) -> Result<(), String> {
        self.stop_open(tx, buffer).await?;
        StreamingProcessor::write_messages_event(
            tx,
            buffer,
            &MessageStreamEvent::ContentBlockStart {
                index: self.index,
                content_block,
            },
        )
        .await
    }

    /// A thinking block opens.
    async fn open_thinking(&mut self, tx: &SseSender, buffer: &mut BytesMut) -> Result<(), String> {
        self.start(
            tx,
            buffer,
            ContentBlock::Thinking {
                thinking: String::new(),
                signature: String::new(),
            },
        )
        .await?;
        self.thinking_open = true;
        Ok(())
    }

    /// A `tool_use` block opens for the call `tool_call_id` of `name`.
    async fn open_tool(
        &mut self,
        tx: &SseSender,
        buffer: &mut BytesMut,
        tool_call_id: &str,
        name: String,
    ) -> Result<(), String> {
        let id = message_utils::anthropic_tool_use_id(tool_call_id);
        self.tool_input.opened(&id);
        self.start(
            tx,
            buffer,
            ContentBlock::ToolUse {
                id,
                name,
                input: Value::Object(serde_json::Map::new()),
                caller: messages::ToolUseCaller::Direct,
            },
        )
        .await?;
        self.tool_open = true;
        Ok(())
    }

    /// `text` goes out as a text delta, in the open text block or in one
    /// that opens for it.
    async fn text_delta(
        &mut self,
        tx: &SseSender,
        buffer: &mut BytesMut,
        text: String,
    ) -> Result<(), String> {
        if !self.text_open {
            self.start(
                tx,
                buffer,
                ContentBlock::Text {
                    text: String::new(),
                    citations: None,
                },
            )
            .await?;
            self.text_open = true;
        }
        StreamingProcessor::write_messages_event(
            tx,
            buffer,
            &MessageStreamEvent::ContentBlockDelta {
                index: self.index,
                delta: ContentBlockDelta::TextDelta { text },
            },
        )
        .await
    }

    /// Tool call arguments go to the open `tool_use` block (see
    /// [`StreamingProcessor::send_tool_arguments`]) under the stream's
    /// object rule ([`ToolInput::takes`]): once their first non-blank byte
    /// has opened an object, and not at all when it opened anything else.
    async fn tool_arguments(
        &mut self,
        tx: &SseSender,
        buffer: &mut BytesMut,
        partial_json: String,
    ) -> Result<(), String> {
        if !self
            .tool_input
            .takes("ContentBlocks::tool_arguments", &partial_json)
        {
            return Ok(());
        }
        StreamingProcessor::send_tool_arguments(
            tx,
            buffer,
            self.index,
            self.tool_open,
            partial_json,
        )
        .await
    }
}

/// Text an engine message released for the emission, with the tokens it
/// counts for (its own and those of the chunks that decoded to nothing
/// before it).
type MessagesPendingText = (String, u32);

/// One Messages response's SSE stream being read off the engine: what the
/// spec and the dispatch decide for the whole stream, the content-block
/// machine, the stop decoder, the parsers (or Symphony's reader), the token
/// counts, and the buffer the events leave through. Each phase of the
/// stream is a method; `StreamingProcessor::process_messages_streaming_chunks`
/// runs them in order. Messages is always n=1, so this is one choice's
/// state.
struct MessagesStream<'a> {
    processor: &'a StreamingProcessor,
    spec: &'a MessagesResponseSpec,
    /// Dispatch metadata, for consistent response fields.
    dispatch: &'a context::DispatchMetadata,
    tx: &'a SseSender,
    pd_timing: Option<context::PdTiming>,

    // Metrics timing
    start_time: Instant,
    /// The request's wait ahead of the dispatch at `start_time`, recorded
    /// at the stream's end (see [`context::dispatch_wait`]).
    dispatch_wait: context::DispatchWait,
    first_token_time: Option<Instant>,
    /// Whether the frame carrying the first token has left: until it has,
    /// the engine is not polled before a flush, so that frame leaves alone.
    first_token_out: bool,

    /// The buffer every event is written into and split off from without a
    /// copy, as the chat stream's (`StreamingProcessor::write_messages_event`):
    /// the events ready at one poll leave as one frame.
    sse_buffer: BytesMut,

    blocks: ContentBlocks,
    has_tool_calls: bool,

    /// Parser state (simple fields: Messages is always n=1); the parsers are
    /// this stream's own, nothing else reaches them. The tool parser is a
    /// fresh streaming parser (not pooled: streaming parsers maintain state).
    reasoning_parser: Option<Box<dyn ReasoningParser>>,
    streaming_tool_parser: Option<Box<dyn ToolParser>>,
    stop_decoder: StopSequenceDecoder,
    /// Symphony's reader and the content-block machine, when a table reads
    /// the message (see `regular::symphony`): the engine's tokens go through
    /// the reader, its events through the machine, and the parsers above are
    /// not run. The `Finish` event gives the stop reason.
    symphony: Option<(Reader, adapt::messages::Stream)>,
    symphony_stop: Option<messages::StopReason>,
    /// The step's delta and the stream's event buffer, as the chat stream
    /// keeps them; the prompt's events wait in the buffer for the first step's.
    delta: Delta,
    spare: Events<'static>,
    /// The machine's step buffer: the stream events a step's Symphony events
    /// become, kept across steps like `sse_buffer` and `spare`.
    machine_blocks: Vec<MessageStreamEvent>,
    /// The object rule of the machine's open `tool_use` block
    /// ([`ToolInput`]), kept across steps as the block is.
    machine_input: ToolInput,

    // Token tracking
    completion_tokens: CompletionTokenTracker,
    prompt_tokens: u32,
    /// Authoritative usage only ever arrives via a `Complete` message; a
    /// clean EOF without one leaves `prompt_tokens` at its 0 initializer,
    /// which is indistinguishable from a genuinely empty prompt -- tracked
    /// separately so settle can tell "no usage" from "zero tokens".
    saw_complete: bool,
    finish_reason_str: String,
    matched_stop: Option<Value>,
    /// Set once the local stop decoder fires: pins "stop" and ignores later
    /// engine output (the backend has no stop-string detection over ZMQ).
    stopped: bool,
    /// The gateway's own stop closed the message with the counts of the
    /// chunk it matched in: its usage is as settled as a Complete's.
    closed_by_stop: bool,
    /// The engine streamed a chunk after the local stop: it is generating
    /// past the stop, which only a stop it cannot see does (an engine that
    /// saw the stop ends the request on that step and sends its Complete
    /// next).
    tailed: bool,
    /// The engine was streaming past the stop when the message had closed:
    /// the loop stopped polling it, and the driver aborts it instead of
    /// marking it completed (see [`Self::release_engine`]).
    engine_outlived: bool,
    /// Tokens the engine streamed after the local stop, read before the
    /// abort: the tail generated for nobody.
    tail_tokens: u64,
    /// Thinking tokens of the turn: the engine's count when it keeps one,
    /// else the tokens the parser routed to thinking, chunk by chunk.
    parsed_thinking_tokens: u32,
    engine_thinking_tokens: u32,
    /// The engine's cache hit on the prompt, read from the frame that carries
    /// the prompt count: the settlement's cached count and the final
    /// `message_delta` usage's `cache_read_input_tokens`.
    cached_tokens: u32,
    was_in_reasoning: bool,
    held_tokens: u32,

    /// Per-request effective reasoning parser name (model-card override ->
    /// configured) and whether the parser is there, checked once upfront:
    /// it runs when the user explicitly enabled thinking, or when the
    /// selected parser needs structural special tokens.
    reasoning_parser_name: Option<String>,
    reasoning_parser_available: bool,
    /// Request building decided whether the rendered prompt ends inside the
    /// model's thinking block; the parser then starts in reasoning mode.
    thinking_override: bool,
    think_in_prefill: bool,
    /// Whether the model output is arguments-only for a specific function
    /// (`ToolChoice::Tool`); only when a JSON schema is used, native formats
    /// include framing tokens.
    is_specific_function: bool,

    /// After the engine's end without a `Complete`: the decoder flushed,
    /// the parsers' EOF turn still to take.
    decoder_finished_at_eof: bool,
}

impl<'a> MessagesStream<'a> {
    /// What the spec, the dispatch and the tokenizer decide for the whole
    /// stream, the stop decoder, the parsers (or Symphony's reader), and
    /// the empty counts.
    #[expect(clippy::too_many_arguments)]
    fn open(
        processor: &'a StreamingProcessor,
        dispatch: &'a context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        stop_params: (Option<StringOrArray>, Option<Vec<u32>>, bool, bool, bool),
        spec: &'a MessagesResponseSpec,
        tx: &'a SseSender,
        pd_timing: Option<context::PdTiming>,
        start_time: Instant,
        dispatch_wait: context::DispatchWait,
    ) -> Result<Self, utils::StreamFailure> {
        let model = &dispatch.model;
        let has_tools = spec.has_tools;

        // Stop decoder
        let stop_decoder = {
            let (ref stop, ref stop_token_ids, skip_special_tokens, no_stop_trim, ignore_eos) =
                stop_params;
            utils::create_stop_decoder(
                &tokenizer,
                stop.as_ref(),
                stop_token_ids.as_ref(),
                skip_special_tokens,
                no_stop_trim,
                ignore_eos,
            )
        };

        // The request's parser names as its preparation resolved them (the spec carries
        // them); resolved here only where the spec carries none.
        let reasoning_parser_name = processor
            .parser_resolver
            .reasoning_parser_for(spec.parser_names.as_ref(), model);
        let tool_parser_name = processor
            .parser_resolver
            .tool_parser_for(spec.parser_names.as_ref(), model);

        // Check parser availability once upfront. Run parser when the user explicitly
        // enabled thinking, or when the selected parser needs structural special tokens.
        // Where a Symphony table reads the message its reader takes the thought, and no
        // legacy parser is built to be asked.
        let legacy_reads = spec.symphony.is_none();
        let reasoning_requires_special_tokens = legacy_reads
            && utils::reasoning_parser_requires_special_tokens(
                &processor.reasoning_parser_factory,
                reasoning_parser_name.as_deref(),
                model,
            );
        let separate_reasoning = reasoning_requires_special_tokens || spec.thinking_requested;
        let reasoning_parser_available = separate_reasoning
            && legacy_reads
            && utils::check_reasoning_parser_availability(
                &processor.reasoning_parser_factory,
                reasoning_parser_name.as_deref(),
                model,
            );

        let thinking_override = spec.reasoning_in_prefill;
        let think_in_prefill = tokenizer.think_in_prefill();

        let tool_choice_enabled = !matches!(&spec.tool_choice, Some(messages::ToolChoice::None));

        let tool_parser_available = has_tools
            && tool_choice_enabled
            && legacy_reads
            && utils::check_tool_parser_availability(
                &processor.tool_parser_factory,
                tool_parser_name.as_deref(),
                model,
            );

        let native_tool_format = processor
            .tool_parser_factory
            .registry()
            .uses_native_tool_format(tool_parser_name.as_deref());
        let used_json_schema = !native_tool_format
            && matches!(
                &spec.tool_choice,
                Some(messages::ToolChoice::Tool { .. } | messages::ToolChoice::Any { .. })
            );

        // Check if model output is arguments-only for a specific function (ToolChoice::Tool).
        // Only applies when json_schema is used — native formats include framing tokens.
        let is_specific_function = used_json_schema
            && matches!(&spec.tool_choice, Some(messages::ToolChoice::Tool { .. }));

        // Create fresh streaming tool parser (not pooled — streaming parsers maintain state)
        let streaming_tool_parser: Option<Box<dyn ToolParser>> = if has_tools
            && tool_choice_enabled
            && spec.symphony.is_none()
            && (tool_parser_available || used_json_schema)
        {
            let parser_name = if used_json_schema {
                Some("json")
            } else {
                tool_parser_name.as_deref()
            };
            utils::create_tool_parser(&processor.tool_parser_factory, parser_name, model)
        } else {
            None
        };
        let mut spare = Events::new();
        let symphony = spec
            .symphony
            .as_ref()
            .map(|assignment| {
                Reader::new(assignment, Arc::clone(&spec.chat_tools), &mut spare).map(|reader| {
                    reader
                        .first_call_only(spec.first_tool_call_only)
                        .starts_calls_at_name()
                })
            })
            .transpose()?
            .map(|reader| {
                let machine = adapt::messages::Stream::new();
                let machine = if spec.thinking_text_returned {
                    machine
                } else {
                    machine.withholding_thinking_text()
                };
                (reader, machine)
            });
        let blocks = ContentBlocks::new(!spec.thinking_text_returned);

        Ok(Self {
            processor,
            spec,
            dispatch,
            tx,
            pd_timing,
            start_time,
            dispatch_wait,
            first_token_time: None,
            first_token_out: false,
            sse_buffer: BytesMut::with_capacity(MESSAGES_FIRST_BLOCK),
            blocks,
            has_tool_calls: false,
            reasoning_parser: None,
            streaming_tool_parser,
            stop_decoder,
            symphony,
            symphony_stop: None,
            machine_blocks: Vec::new(),
            machine_input: ToolInput::default(),
            delta: Delta::default(),
            spare,
            completion_tokens: CompletionTokenTracker::new(),
            prompt_tokens: 0,
            saw_complete: false,
            finish_reason_str: String::new(),
            matched_stop: None,
            stopped: false,
            closed_by_stop: false,
            tailed: false,
            engine_outlived: false,
            tail_tokens: 0,
            parsed_thinking_tokens: 0,
            engine_thinking_tokens: 0,
            cached_tokens: 0,
            was_in_reasoning: false,
            held_tokens: 0,
            reasoning_parser_name,
            reasoning_parser_available,
            thinking_override,
            think_in_prefill,
            is_specific_function,
            decoder_finished_at_eof: false,
        })
    }

    /// The local stop decoder fired: "stop" is pinned over the engine's
    /// eventual finish reason (the local stop sequence fired first), and
    /// the matched sequence is kept for the stop reason of the message.
    fn note_local_stop(&mut self) {
        self.stopped = true;
        self.finish_reason_str = "stop".to_string();
        self.matched_stop = self
            .stop_decoder
            .matched_stop()
            .map(|s| Value::String(s.to_string()));
    }

    /// The gateway's own stop closed the message, as its Complete would
    /// close it: the counts of the chunk the stop matched in are the
    /// message's (the engine's own server counts a stopped request through
    /// that step as well), and the tracker settles what the stream had
    /// reached. What the engine generates past this step is the tail the
    /// abort cuts, never the client's usage.
    fn close_on_local_stop(&mut self, chunk: &ProtoGenerateStreamChunk) {
        self.prompt_tokens = chunk.prompt_tokens();
        self.cached_tokens = chunk.cached_tokens();
        self.engine_thinking_tokens = chunk.reasoning_tokens();
        self.completion_tokens.record_local_stop(0);
        self.closed_by_stop = true;
    }

    /// The engine stream, released before the message's end is written.
    /// An engine the gateway's own stop outlived is aborted now: dropping
    /// the stream un-marked is the abort path a client disconnect takes, so
    /// the slot goes back to the engine's batch within a step instead of
    /// running to `max_tokens` for nobody. Its end states this reader's
    /// three counts ([`ProtoStream::abort_past_stop`]). An engine that ended
    /// on its own is marked completed, so that its drop sends no abort.
    fn release_engine(&self, mut grpc_stream: ProtoStream) {
        if !self.engine_outlived {
            grpc_stream.mark_completed();
            return;
        }
        Metrics::record_local_stop_abort(LocalStopAbort {
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: self.processor.backend_type,
            model_id: &self.dispatch.model,
            endpoint: metrics_labels::ENDPOINT_MESSAGES,
            tail_tokens: self.tail_tokens,
        });
        grpc_stream.abort_past_stop(|| {
            let completion = self.completion_tokens.total();
            (self.prompt_tokens, completion, self.cached_tokens)
        });
    }

    /// Phase 1: the `message_start` with the skeleton message.
    async fn send_message_start(&mut self) -> Result<(), utils::StreamFailure> {
        let start_message = Message {
            id: self.dispatch.request_id.clone(),
            message_type: "message".to_string(),
            role: "assistant".to_string(),
            content: vec![],
            model: self.dispatch.model.clone(),
            stop_reason: None,
            stop_sequence: None,
            stop_details: None,
            usage: StreamingProcessor::initial_messages_usage(self.spec.prompt_tokens),
            container: None,
        };
        StreamingProcessor::write_messages_event(
            self.tx,
            &mut self.sse_buffer,
            &MessageStreamEvent::MessageStart {
                message: start_message,
            },
        )
        .await?;
        Ok(())
    }

    /// Phase 2: the main loop. Text the stop decoder produced for a
    /// response, if any, and the end-of-stream flush both funnel into the
    /// one emission, so neither can reach the client without being parsed;
    /// after the engine's end the loop turns once more for the parsers'
    /// EOF turn.
    async fn read_engine(
        &mut self,
        grpc_stream: &mut ProtoStream,
    ) -> Result<(), utils::StreamFailure> {
        let mut final_chunk = false;
        while !final_chunk {
            // An engine that outlived the message (the local stop closed
            // it, and the engine streamed on instead of sending its
            // Complete) is not polled again: the loop ends as it does at
            // the engine's end, and the driver aborts the engine stream.
            if !self.decoder_finished_at_eof && self.stopped && !self.saw_complete && self.tailed {
                self.engine_outlived = true;
            }
            let response = if self.decoder_finished_at_eof || self.engine_outlived {
                None
            } else {
                // The packed read, as the chat loop's
                // (`StreamingProcessor::next_packed`): the events ready at one
                // poll share a frame; the first token's frame leaves alone,
                // before the engine is polled again, with two yields at its
                // hand-off: this stream's first frame is `message_start`,
                // not the first token's, so the body's own yield is spent
                // before it.
                let next = StreamingProcessor::next_packed(
                    grpc_stream,
                    self.tx,
                    &mut self.sse_buffer,
                    &mut self.first_token_out,
                    self.first_token_time.is_some(),
                    false,
                )
                .await?;
                if matches!(next, Some(Ok(_))) {
                    StreamingProcessor::take_burst_room(&mut self.sse_buffer);
                }
                if next.is_none() && grpc_stream.client_left() {
                    // As on the chat path: the departure ends the read before
                    // held-back text is flushed to the closed sender.
                    return Ok(());
                }
                match next.transpose() {
                    Ok(response) => response,
                    Err(e) => {
                        // What was produced before the failure still goes out.
                        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
                        return Err(utils::StreamFailure::upstream(
                            e,
                            self.completion_tokens.delivered(),
                        ));
                    }
                }
            };
            final_chunk = response.is_none() && self.decoder_finished_at_eof;

            // As on the chat path: the variant stays here, the readers borrow it.
            let response = response.map(|response| response.into_response());
            let pending = match &response {
                Some(ProtoResponseVariant::Chunk(chunk)) => self.read_chunk(chunk).await,
                Some(ProtoResponseVariant::Complete(complete)) => {
                    self.read_complete(complete).await
                }
                Some(ProtoResponseVariant::None) => continue,
                None if !self.decoder_finished_at_eof => self.read_end().await,
                None if self.reasoning_parser.is_some() => Ok(Some((String::new(), 0))),
                None => break,
            };
            let pending = match pending {
                Ok(pending) => pending,
                Err(failure) => return self.fail_after_flush(failure).await,
            };

            let Some((chunk_text, chunk_tokens)) = pending else {
                continue;
            };
            if let Err(failure) = self.emit(chunk_text, chunk_tokens, final_chunk).await {
                return self.fail_after_flush(failure).await;
            }
        }
        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
        Ok(())
    }

    /// A failure inside the processing of a message returns after the
    /// events written since the last frame have left, as an upstream
    /// failure does: the failure's event follows every event the stream
    /// produced. The processing failure is the stream's failure, as the
    /// tail's is over its flush's: a flush that fails here is the client
    /// gone, and the failure's event would reach nobody, so its result
    /// does not replace what is reported.
    async fn fail_after_flush(
        &mut self,
        failure: utils::StreamFailure,
    ) -> Result<(), utils::StreamFailure> {
        let _ = StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await;
        Err(failure)
    }

    /// An engine chunk: its tokens through the stop decoder (or Symphony's
    /// reader, which emits its events here) into the text the emission
    /// parses, with the tokens of chunks that decoded to nothing yet
    /// counted with it.
    async fn read_chunk(
        &mut self,
        chunk: &ProtoGenerateStreamChunk,
    ) -> Result<Option<MessagesPendingText>, utils::StreamFailure> {
        if self.first_token_time.is_none() {
            self.first_token_time = Some(Instant::now());
            if let Some(timing) = &self.pd_timing {
                timing.record_first_decode_token(self.processor.backend_type, &self.dispatch.model);
            }
        }

        // Once the local stop decoder has fired, a further engine chunk is
        // the tail the engine generated for nobody (an engine that saw the
        // stop sends its Complete instead): counted, not read; the request
        // is aborted as soon as the loop turns.
        if self.stopped {
            self.tail_tokens += chunk.token_ids().len() as u64;
            self.tailed = true;
            return Ok(None);
        }

        self.completion_tokens.record_chunk(chunk);
        let mut chunk_tokens = chunk.token_ids().len() as u32;

        if let Some((reader, machine)) = self.symphony.as_mut() {
            let mut events: Events<'_> = std::mem::take(&mut self.spare);
            let should_stop = reader.read(
                &mut self.stop_decoder,
                chunk.token_ids(),
                &mut self.delta,
                &mut events,
            )?;
            // One text delta into the open text block is the steady state of a streamed answer:
            // it goes from the borrowed text into the buffer, with no owned event, no `String`
            // and no pass through the machine, when the machine would send exactly that.
            let direct = match events.as_slice() {
                [Event::Content(text)] => machine
                    .direct_text_index(&text.text)
                    .map(|index| (index, &*text.text)),
                _ => None,
            };
            if let Some((index, text)) = direct {
                StreamingProcessor::write_text_delta(self.tx, &mut self.sse_buffer, index, text)
                    .await?;
            } else {
                self.parsed_thinking_tokens += reasoning_text_tokens(events.as_slice());
                self.symphony_stop = StreamingProcessor::send_symphony_blocks(
                    self.tx,
                    &mut self.sse_buffer,
                    (machine, &mut self.machine_blocks, &mut self.machine_input),
                    events.as_slice(),
                )
                .await?
                .or_else(|| self.symphony_stop.take());
            }
            self.spare = events.recycle();
            if should_stop {
                self.note_local_stop();
                self.close_on_local_stop(chunk);
            }
            return Ok(None);
        }

        let (chunk_text, should_stop) =
            StreamingProcessor::process_chunk_tokens(&mut self.stop_decoder, chunk.token_ids())?;

        if should_stop {
            // Stop-decoder match takes precedence over the engine's
            // eventual finish reason (the local stop sequence fired
            // first). Pre-stop text in `chunk_text` is still emitted
            // below; Phase 4 derives StopSequence from `matched_stop`.
            self.note_local_stop();
            self.close_on_local_stop(chunk);
        }

        if chunk_text.is_empty() {
            self.held_tokens += chunk_tokens;
            return Ok(None);
        }

        chunk_tokens += std::mem::take(&mut self.held_tokens);
        Ok(Some((chunk_text, chunk_tokens)))
    }

    /// The engine's `Complete`: the decoder's tail, the authoritative usage
    /// and the engine's finish reason (unless the local stop decoder pinned
    /// "stop"); under Symphony the reader ends the message here.
    async fn read_complete(
        &mut self,
        complete: &ProtoGenerateComplete,
    ) -> Result<Option<MessagesPendingText>, utils::StreamFailure> {
        let tail = self
            .stop_decoder
            .finish()
            .map_err(|e| decoding_failed(self.symphony.as_mut().map(|(reader, _)| reader), e))?;
        utils::warn_detokenize_recoveries(&self.dispatch.request_id, 0, &self.stop_decoder);
        if self.stop_decoder.is_stopped() {
            self.note_local_stop();
        }
        let flushed = match tail {
            SequenceDecoderOutput::Text(text) | SequenceDecoderOutput::StoppedWithText(text)
                if !text.is_empty() =>
            {
                Some(text)
            }
            _ => None,
        };

        self.prompt_tokens = complete.prompt_tokens();
        self.saw_complete = true;
        self.completion_tokens.record_complete(complete);
        self.engine_thinking_tokens = complete.reasoning_tokens();
        self.cached_tokens = complete.cached_tokens();
        // A local stop-decoder match already pinned "stop"; don't let
        // the engine's finish reason overwrite it.
        if !self.stopped {
            self.finish_reason_str = complete.finish_reason().to_string();
            self.matched_stop = complete.matched_stop_json();
        }
        let mut chunk_tokens = 0;
        if flushed.is_some() {
            chunk_tokens = std::mem::take(&mut self.held_tokens);
        }
        if let Some((reader, machine)) = self.symphony.as_mut() {
            self.symphony_stop = StreamingProcessor::end_symphony_message(
                self.tx,
                &mut self.sse_buffer,
                (reader, machine),
                (
                    &mut self.delta,
                    &mut self.spare,
                    &mut self.machine_blocks,
                    &mut self.machine_input,
                ),
                flushed,
                engine_finish(&self.finish_reason_str, self.matched_stop.as_ref()),
                Who {
                    request_id: &self.dispatch.request_id,
                    model: &self.dispatch.model,
                    choice: 0,
                },
                &mut self.parsed_thinking_tokens,
            )
            .await?
            .or_else(|| self.symphony_stop.take());
            return Ok(None);
        }
        Ok(flushed.map(|text| (text, chunk_tokens)))
    }

    /// The engine's end without a `Complete`: the pending byte text goes
    /// out, then the parser flushes on the next pass without pretending the
    /// engine sent `Complete`.
    async fn read_end(&mut self) -> Result<Option<MessagesPendingText>, utils::StreamFailure> {
        self.decoder_finished_at_eof = true;
        let tail = self
            .stop_decoder
            .finish()
            .map_err(|e| decoding_failed(self.symphony.as_mut().map(|(reader, _)| reader), e))?;
        utils::warn_detokenize_recoveries(&self.dispatch.request_id, 0, &self.stop_decoder);
        if self.stop_decoder.is_stopped() {
            self.note_local_stop();
        }
        let mut chunk_tokens = 0;
        let flushed = match tail {
            SequenceDecoderOutput::Text(text) | SequenceDecoderOutput::StoppedWithText(text)
                if !text.is_empty() =>
            {
                chunk_tokens = std::mem::take(&mut self.held_tokens);
                Some(text)
            }
            _ => None,
        };
        if let Some((reader, machine)) = self.symphony.as_mut() {
            // A stream that ends without Complete is cut: the reader ends on an
            // abort, which leaves an open call cut, as the message says. A
            // stop the decoder matched first ends it as the stop it was: a
            // stop sequence leaves the call cut as well, and the model's stop
            // token closes what the table closes at the stop.
            if reader.ended() {
                return Ok(None);
            }
            let finish = if self.finish_reason_str.is_empty() {
                EngineFinish::Abort
            } else {
                engine_finish(&self.finish_reason_str, self.matched_stop.as_ref())
            };
            self.symphony_stop = StreamingProcessor::end_symphony_message(
                self.tx,
                &mut self.sse_buffer,
                (reader, machine),
                (
                    &mut self.delta,
                    &mut self.spare,
                    &mut self.machine_blocks,
                    &mut self.machine_input,
                ),
                flushed,
                finish,
                Who {
                    request_id: &self.dispatch.request_id,
                    model: &self.dispatch.model,
                    choice: 0,
                },
                &mut self.parsed_thinking_tokens,
            )
            .await?
            .or_else(|| self.symphony_stop.take());
            return Ok(None);
        }
        Ok(flushed.map(|text| (text, chunk_tokens)))
    }

    /// The one emission: the text a message released goes through the
    /// reasoning parser, then the tool parser, then out as content-block
    /// events; `final_chunk` is the parsers' EOF turn.
    async fn emit(
        &mut self,
        chunk_text: String,
        chunk_tokens: u32,
        final_chunk: bool,
    ) -> Result<(), utils::StreamFailure> {
        let chunk_text_len = chunk_text.len();

        // Apply reasoning parser
        let (normal_text, reasoning_chunk_text, in_reasoning) = if self.reasoning_parser_available {
            self.processor.process_messages_reasoning(
                (!final_chunk).then_some(chunk_text.as_str()),
                &mut self.reasoning_parser,
                self.thinking_override,
                self.think_in_prefill,
                self.reasoning_parser_name.as_deref(),
                &self.dispatch.model,
            )
        } else {
            (chunk_text, String::new(), false)
        };
        // The chunk's tokens are thinking when its text came out as
        // thinking or it stayed inside the block (text held back); a
        // chunk carrying both thinking and content splits by text share,
        // as the chat stream counts its reasoning tokens.
        if self.reasoning_parser_available {
            self.parsed_thinking_tokens += if !reasoning_chunk_text.is_empty() {
                let share = reasoning_chunk_text.len() as f64 / chunk_text_len.max(1) as f64;
                (f64::from(chunk_tokens) * share.min(1.0)).round() as u32
            } else if self.was_in_reasoning && in_reasoning {
                chunk_tokens
            } else {
                0
            };
            self.was_in_reasoning = in_reasoning;
        }

        // Emit thinking content block deltas
        if !reasoning_chunk_text.is_empty() {
            if !self.blocks.thinking_open {
                self.blocks
                    .open_thinking(self.tx, &mut self.sse_buffer)
                    .await?;
            }
            if self.spec.thinking_text_returned {
                StreamingProcessor::write_messages_event(
                    self.tx,
                    &mut self.sse_buffer,
                    &MessageStreamEvent::ContentBlockDelta {
                        index: self.blocks.index,
                        delta: ContentBlockDelta::ThinkingDelta {
                            thinking: reasoning_chunk_text,
                        },
                    },
                )
                .await?;
            }
        }

        if final_chunk && normal_text.is_empty() {
            return Ok(());
        }

        // Transition: reasoning ended, close thinking block
        if self.blocks.thinking_open && !in_reasoning && !normal_text.is_empty() {
            self.blocks.stop_open(self.tx, &mut self.sse_buffer).await?;
        }

        // Tool call handling: incremental streaming parser
        if !in_reasoning && self.streaming_tool_parser.is_some() {
            if self.is_specific_function {
                self.emit_specific_function_arguments(normal_text).await?;
            } else {
                self.emit_parsed_tool_calls(normal_text).await?;
            }
            return Ok(());
        }

        // Regular text emission (no tools active)
        if !normal_text.is_empty() {
            self.blocks
                .text_delta(self.tx, &mut self.sse_buffer, normal_text)
                .await?;
        }
        Ok(())
    }

    /// Specific function: the entire output is the arguments of one tool,
    /// whose `tool_use` block opens on the first text.
    async fn emit_specific_function_arguments(
        &mut self,
        arguments: String,
    ) -> Result<(), utils::StreamFailure> {
        if !self.has_tool_calls {
            self.has_tool_calls = true;
            let tool_name = match &self.spec.tool_choice {
                Some(messages::ToolChoice::Tool { name, .. }) => name.clone(),
                _ => String::new(),
            };
            let tool_call_id = utils::generate_tool_call_id(
                &self.dispatch.model,
                &tool_name,
                0,
                self.spec.history_tool_calls_count,
            );
            // Close the open block before starting the tool block.
            self.blocks
                .open_tool(self.tx, &mut self.sse_buffer, &tool_call_id, tool_name)
                .await?;
        }
        // Emit arguments delta, unless reasoning stopped the block
        self.blocks
            .tool_arguments(self.tx, &mut self.sse_buffer, arguments)
            .await?;
        Ok(())
    }

    /// Regular/required tool choice: `text` through the incremental tool
    /// parser; arguments that finish the open call come before the text
    /// after it in the same chunk, then the calls that open.
    async fn emit_parsed_tool_calls(&mut self, text: String) -> Result<(), utils::StreamFailure> {
        let Some(parser) = self.streaming_tool_parser.as_mut() else {
            return Ok(());
        };
        match parser.parse_incremental(&text, &self.spec.chat_tools).await {
            Ok(StreamingParseResult {
                normal_text: text,
                mut calls,
            }) => {
                if self.spec.first_tool_call_only {
                    utils::keep_first_tool_call_items(&mut calls);
                }
                // Arguments that finish the open call come before
                // the text after it in the same chunk.
                let finishing = if self.blocks.tool_open {
                    calls
                        .iter()
                        .position(|call| call.name.is_some())
                        .unwrap_or(calls.len())
                } else {
                    0
                };
                for tool_call_item in calls.drain(..finishing) {
                    self.blocks
                        .tool_arguments(self.tx, &mut self.sse_buffer, tool_call_item.parameters)
                        .await?;
                }

                // Emit normal text from parser as text content blocks
                if !text.is_empty() {
                    self.blocks
                        .text_delta(self.tx, &mut self.sse_buffer, text)
                        .await?;
                }

                // Emit tool call events
                for tool_call_item in calls {
                    self.has_tool_calls = true;

                    if let Some(ref name) = tool_call_item.name {
                        // New tool call: close previous blocks, emit start
                        let tool_call_id = utils::generate_tool_call_id(
                            &self.dispatch.model,
                            name,
                            tool_call_item.tool_index,
                            self.spec.history_tool_calls_count,
                        );
                        self.blocks
                            .open_tool(self.tx, &mut self.sse_buffer, &tool_call_id, name.clone())
                            .await?;
                    }

                    // Emit incremental arguments
                    self.blocks
                        .tool_arguments(self.tx, &mut self.sse_buffer, tool_call_item.parameters)
                        .await?;
                }
            }
            Err(e) => {
                error!("Tool call parsing error in messages streaming: {}", e);
            }
        }
        Ok(())
    }

    /// Phase 3: the end-of-stream parser flush: first any text still
    /// buffered as a prospective tool call that never materialized (dropping
    /// it produced fully-empty streams), then any parsed-but-unstreamed tool
    /// arguments.
    async fn flush_parsers(&mut self) -> Result<(), utils::StreamFailure> {
        if let Some(parser) = self.streaming_tool_parser.as_mut() {
            let leftover_text = parser.take_unstreamed_normal_text();
            if !leftover_text.is_empty() {
                self.blocks
                    .text_delta(self.tx, &mut self.sse_buffer, leftover_text)
                    .await?;
            }
        }

        if let Some(parser) = self.streaming_tool_parser.as_ref() {
            if let Some(mut unstreamed_items) = parser.get_unstreamed_tool_args() {
                if self.spec.first_tool_call_only {
                    utils::keep_first_tool_call_items(&mut unstreamed_items);
                }
                for tool_call_item in unstreamed_items {
                    self.has_tool_calls = true;

                    if let Some(ref name) = tool_call_item.name {
                        // Close the open block before starting the tool block.
                        let tool_call_id = utils::generate_tool_call_id(
                            &self.dispatch.model,
                            name,
                            tool_call_item.tool_index,
                            self.spec.history_tool_calls_count,
                        );
                        self.blocks
                            .open_tool(self.tx, &mut self.sse_buffer, &tool_call_id, name.clone())
                            .await?;
                    }

                    self.blocks
                        .tool_arguments(self.tx, &mut self.sse_buffer, tool_call_item.parameters)
                        .await?;
                }
            }
        }
        Ok(())
    }

    /// Phase 3.5: close any open content blocks.
    async fn close_open_blocks(&mut self) -> Result<(), utils::StreamFailure> {
        if self.blocks.thinking_open {
            self.blocks.stop_open(self.tx, &mut self.sse_buffer).await?;
        }

        if self.blocks.text_open {
            StreamingProcessor::write_messages_event(
                self.tx,
                &mut self.sse_buffer,
                &MessageStreamEvent::ContentBlockStop {
                    index: self.blocks.index,
                },
            )
            .await?;
            self.blocks.index += 1;
        }

        if self.blocks.tool_open {
            StreamingProcessor::write_messages_event(
                self.tx,
                &mut self.sse_buffer,
                &MessageStreamEvent::ContentBlockStop {
                    index: self.blocks.index,
                },
            )
            .await?;
        }
        Ok(())
    }

    /// Phase 4: the `message_delta` with the stop reason and the usage. A
    /// truncation stays a truncation after a tool call started, as Chat keeps
    /// `length`: the call may be cut short.
    async fn send_message_delta(&mut self) -> Result<(), utils::StreamFailure> {
        // The engines report the request's budget and the model's window
        // alike as `length`; the spec tells them apart from the counts.
        let truncation = self
            .spec
            .length_stop_reason(self.prompt_tokens, self.completion_tokens.total());
        let stop_reason = if self.finish_reason_str == "length" {
            Some(truncation.clone())
        } else if self.has_tool_calls || self.finish_reason_str == "tool_calls" {
            Some(messages::StopReason::ToolUse)
        } else if self.matched_stop.as_ref().is_some_and(Value::is_string) {
            // A stop sequence of the request's (the matched string) is `stop_sequence`; the
            // engine's own stop token (a matched id, the EOS it stops on) ends the turn, as the
            // whole message says.
            Some(messages::StopReason::StopSequence)
        } else {
            Some(messages::StopReason::EndTurn)
        };
        // Symphony's stop reason is the `Finish` event's; a stop sequence the decoder or the
        // engine matched is reported as such, as the message says, and its `max_tokens` is the
        // engine's `length`, read against the budget as above.
        let stop_reason = match self.symphony_stop.take() {
            Some(messages::StopReason::EndTurn)
                if self.matched_stop.as_ref().is_some_and(Value::is_string) =>
            {
                Some(messages::StopReason::StopSequence)
            }
            Some(messages::StopReason::MaxTokens) => Some(truncation),
            Some(stop) => Some(stop),
            None => stop_reason,
        };

        let stop_sequence = if matches!(stop_reason, Some(messages::StopReason::StopSequence)) {
            self.matched_stop
                .as_ref()
                .and_then(|v| v.as_str().map(String::from))
        } else {
            None
        };

        StreamingProcessor::write_messages_event(
            self.tx,
            &mut self.sse_buffer,
            &MessageStreamEvent::MessageDelta {
                delta: MessageDelta {
                    stop_reason,
                    stop_sequence,
                    stop_details: None,
                    container: None,
                },
                usage: StreamingProcessor::final_messages_delta_usage(
                    self.completion_tokens.total(),
                    // The input count is the engine's Complete's, or the
                    // count of the chunk the gateway's own stop matched in;
                    // the cache hit came with the same frame.
                    (self.saw_complete || self.closed_by_stop).then_some(self.prompt_tokens),
                    self.cached_tokens,
                    self.spec
                        .thinking_requested
                        .then_some(self.engine_thinking_tokens.max(self.parsed_thinking_tokens)),
                ),
            },
        )
        .await?;
        Ok(())
    }

    /// Phase 5: the `message_stop`.
    async fn send_message_stop(&mut self) -> Result<(), utils::StreamFailure> {
        StreamingProcessor::write_messages_event(
            self.tx,
            &mut self.sse_buffer,
            &MessageStreamEvent::MessageStop,
        )
        .await?;
        Ok(())
    }

    /// The reservation settled with the usage the engine reported (or
    /// closed without one), and the stream's metrics recorded.
    /// `client_left` says the read ended with the client's leaving, not with the engine's end:
    /// the reservation is still settled, but no terminal router metric is recorded for it, as
    /// the HTTP router has none for a disconnect (neither a completed request nor a failure).
    async fn settle_and_record(
        self,
        reservation: Option<Arc<SharedReservationHandle>>,
        client_left: bool,
    ) {
        if let Some(handle) = reservation {
            // The usage is settled by the engine's Complete, or by the
            // gateway's own stop with the counts of the chunk it matched in.
            if self.saw_complete || self.closed_by_stop {
                // Through the counts, as the collected message settles, so
                // both take one read of the engine's thinking count.
                let counts = TokenCounts {
                    prompt: self.prompt_tokens,
                    completion: self.completion_tokens.total(),
                    cached: self.cached_tokens,
                    reasoning: self.engine_thinking_tokens,
                    ..TokenCounts::default()
                };
                handle.settle_success(counts.settlement()).await;
            } else {
                handle.close_reserved_only().await;
            }
        }

        if client_left {
            return;
        }
        // Both clocks include the RPC's wait for response headers, as the
        // chat stream's do: they run from the dispatch carried in `start_time`
        // (the prefill dispatch for PD).
        let stream_base = self.start_time;
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: self.processor.backend_type,
            model_id: &self.dispatch.model,
            endpoint: metrics_labels::ENDPOINT_MESSAGES,
            ttft: self.first_token_time.map(|t| t.duration_since(stream_base)),
            dispatch_wait: self.dispatch_wait.map(|waited| waited.since_entry),
            dispatch_wait_after_body: self.dispatch_wait.map(|waited| waited.since_body),
            generation_duration: stream_base.elapsed(),
            input_tokens: Some(u64::from(self.prompt_tokens)),
            cached_tokens: Some(u64::from(self.cached_tokens)),
            output_tokens: u64::from(self.completion_tokens.total()),
        });
    }
}

// The stream tests drive the stages over a channel of their own and read
// its frames directly.
#[cfg(test)]
use crate::routers::common::sse::sse_channel;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/regular/streaming/tests/mod.rs"]
pub(crate) mod tests;

#[cfg(any(test, feature = "test-util"))]
pub(crate) mod bench;

#[cfg(any(test, feature = "test-util"))]
pub(crate) mod character_tokenizer;
