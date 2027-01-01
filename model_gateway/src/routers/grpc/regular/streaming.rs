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
    common::{StringOrArray, Usage},
    completion::{CompletionStreamChoice, CompletionStreamResponse},
    generate::GenerateFinishReason,
    messages::{
        self, ContentBlock, ContentBlockDelta, Message, MessageDelta, MessageDeltaUsage,
        MessageStreamEvent,
    },
};
use serde::Serialize;
use serde_json::{json, Value};
use symphony::{adapt, EngineFinish, Event, Events};
use tokio::sync::mpsc::error::TrySendError;
use tracing::{error, warn, Instrument, Span};

use super::{
    processor::generation_start,
    symphony::{engine_finish, finished, reasoning_text_tokens, telemetry::Who, Delta, Reader},
};
use crate::{
    observability::{
        metrics::{metrics_labels, LocalStopAbort, Metrics, StreamingMetricsParams},
        selection_tag::PickClass,
    },
    rate_limit::SharedReservationHandle,
    routers::{
        common::{prefill_load::PrefillLoadGuard, sse::SseSender, sse_rechunk},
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
            utils::{isolation::isolated, ChunkEnd, ChunkEnds, PendingLogprobs, StreamLogprobs},
            wire::StreamShape,
        },
    },
};

mod completion;
pub(crate) mod frames;

use self::{
    completion::{CompletionStream, CompletionStreamOutcome, CompletionStreamUnit},
    frames::{
        assistant_choice, forces_tool_call, opening_choice, push_json, text_delta, ChatChunkFrame,
        CompletionChunkFrame, EscapedText, FrameSink, CHAT_BURST_MARK, CHAT_BURST_ROOM,
        CHUNK_FLUSH_BYTES, FRAME_ROOM,
    },
};
#[cfg(test)]
use crate::routers::grpc::common::responses::DrivenBody;

#[derive(Default)]
struct ChatStreamUsage {
    choices: HashMap<u32, ChatStreamTokenCounts>,
    reasoning_parsed: bool,
    totals: TokenCounts,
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

    fn record_reasoning(&mut self, index: u32, tokens: u32) {
        self.record(index, |counts| counts.reasoning_parsed += tokens);
    }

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
            // Expected but unseen choices retain the proto's unknown zero sentinel: they invalidate
            // a measured partial proposal sum.
            self.totals.spec_drafted =
                known_spec_drafted(self.walk().map(|c| (c.spec_accepted, c.spec_drafted)));
        }
    }

    fn walk(&self) -> impl Iterator<Item = &ChatStreamTokenCounts> {
        #[cfg(test)]
        CHOICES_WALKED.set(CHOICES_WALKED.get() + self.choices.len());
        self.choices.values()
    }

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
    static CHOICES_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Default)]
struct GenerateStreamUsage {
    completion: HashMap<u32, u32>,
    prompt: u32,
    cached: u32,
    reasoning: HashMap<u32, u32>,
    completed: HashSet<u32>,
}

impl GenerateStreamUsage {
    fn record_chunk(&mut self, chunk: &ProtoGenerateStreamChunk) -> u32 {
        let count = self.completion.entry(chunk.index()).or_insert(0);
        *count += chunk.token_ids().len() as u32;
        *count
    }

    /// The reasoning count is kept no higher than the completion count: the terminal frame can
    /// count more tokens than the stream delivered for the index.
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

    fn completion_total(&self) -> u32 {
        self.completion.values().sum()
    }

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

    fn is_whole(&self, expected_choices: u32) -> bool {
        self.completed.len() as u32 >= expected_choices
    }

    async fn settle(
        &self,
        reservation: Option<Arc<SharedReservationHandle>>,
        expected_choices: u32,
    ) {
        let Some(handle) = reservation else { return };
        if self.is_whole(expected_choices) {
            handle.settle_success(self.counts().settlement()).await;
        } else {
            handle.close_reserved_only().await;
        }
    }
}

struct GenerateChoice {
    output_logprobs: Option<Box<LogprobRowsText>>,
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
            output_logprobs: None,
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
        return_logprob: bool,
    ) {
        if let Some(scores) = chunk
            .output_logprobs()
            .filter(|s| return_logprob && !s.is_empty())
        {
            // SGLang reports cumulative counts but scores only the new tokens.
            let first = self.output_logprobs.is_none();
            let rows = self.output_logprobs.get_or_insert_default();
            if first || scores.len() > chunk.token_ids().len() {
                rows.replace(scores);
            } else {
                rows.extend(&utils::convert_generate_output_logprobs(scores));
            }
        }
        self.prompt_tokens = chunk.prompt_tokens();
        self.completion_tokens = completion_tokens;
        self.cached_tokens = chunk.cached_tokens();
        self.reasoning_tokens = chunk.reasoning_tokens().min(completion_tokens);
        if self.weight_version != weight_version {
            weight_version.clone_into(&mut self.weight_version);
        }
    }

    fn record_final_logprobs(&mut self, complete: &ProtoGenerateComplete) {
        let Some(scores) = complete.output_logprobs().filter(|s| !s.is_empty()) else {
            return;
        };
        // Complete can repeat just the last chunk. Only a full snapshot supersedes earlier rows.
        if scores.len() == self.completion_tokens as usize
            && scores
                .positions()
                .map(|row| row.token_id)
                .eq(complete.output_ids().iter().copied())
        {
            self.output_logprobs.get_or_insert_default().replace(scores);
        }
    }

    fn logprobs<'a>(&'a self, input: Option<&'a [u8]>) -> Option<GenerateLogprobs<'a>> {
        let output = self.output_logprobs.as_deref();
        if input.is_none() && output.is_none() {
            return None;
        }
        Some(GenerateLogprobs {
            input_token_logprobs: input,
            output_token_logprobs: output.map_or(NO_LOGPROB_ROWS, LogprobRowsText::as_bytes),
        })
    }
}

struct GenerateEvent<'a> {
    text: &'a EscapedText,
    output_ids: &'a [u32],
    meta_info: GenerateMetaInfo<'a>,
    index: u32,
}

impl GenerateEvent<'_> {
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

struct GenerateMetaInfo<'a> {
    id: &'a str,
    finish_reason: Option<GenerateFinishReason>,
    prompt_tokens: u32,
    weight_version: &'a str,
    logprobs: Option<GenerateLogprobs<'a>>,
    completion_tokens: u32,
    cached_tokens: u32,
    reasoning_tokens: u32,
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
            if let Some(input) = input_token_logprobs {
                buffer.extend_from_slice(b",\"input_token_logprobs\":");
                buffer.extend_from_slice(input);
            }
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

struct GenerateLogprobs<'a> {
    input_token_logprobs: Option<&'a [u8]>,
    output_token_logprobs: &'a [u8],
}

const NO_LOGPROB_ROWS: &[u8] = b"null";

#[cfg(test)]
thread_local! {
    static LOGPROB_ROWS_WRITTEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn prompt_logprobs_text(rows: Option<&[Vec<Option<f64>>]>) -> BytesMut {
    #[cfg(test)]
    LOGPROB_ROWS_WRITTEN.with(|written| written.set(written.get() + rows.map_or(0, <[_]>::len)));
    let mut text = BytesMut::new();
    push_json(FrameSink(&mut text), &rows);
    text
}

struct LogprobRowsText {
    text: BytesMut,
    kept: Vec<(u32, u32)>,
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
    fn extend(&mut self, rows: &[Vec<Option<f64>>]) {
        #[cfg(test)]
        LOGPROB_ROWS_WRITTEN.with(|written| written.set(written.get() + rows.len()));
        self.text.truncate(self.text.len().saturating_sub(1));
        for row in rows {
            if self.text.len() > 1 {
                self.text.extend_from_slice(b",");
            }
            push_json(FrameSink(&mut self.text), row);
        }
        self.text.extend_from_slice(b"]");
    }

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

    fn push_row<R: Serialize + ?Sized>(&mut self, row: &R) {
        if self.text.len() > 1 {
            self.text.extend_from_slice(b",");
        }
        push_json(FrameSink(&mut self.text), row);
    }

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

#[derive(Clone)]
pub(crate) struct StreamingProcessor {
    backend_type: &'static str,
}

struct GenerateStreamContext {
    request_id: String,
    weight_version: String,
    return_logprob: bool,
    backend_type: &'static str,
    model: String,
    /// A clean EOF with fewer `Complete` messages than this has only partial usage, not
    /// authoritative usage for the whole request.
    expected_choices: u32,
    dispatch_wait: context::DispatchWait,
    selection: Option<PickClass>,
}

const CHAT_FIRST_BLOCK: usize = 4096;
const MESSAGES_FIRST_BLOCK: usize = CHAT_FIRST_BLOCK;
const MESSAGES_DELTA_ROOM: usize = 192;
const MESSAGES_EVENT_ROOM: usize = 512;

impl StreamingProcessor {
    pub fn new(backend_type: &'static str) -> Self {
        Self { backend_type }
    }

    /// Process streaming chat response and return SSE response.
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

        let wire = chat_request.wire;

        // Read here: the reading runs outside the request's scope.
        let dispatch_wait = context::dispatch_wait(generation_start(&execution_result));
        let (tx, rx) = driven_channel();
        let execution_result = execution_result.until_client_gone(&tx, &dispatch.request_id);

        let reading: Reading = match execution_result {
            context::ExecutionResult::Single {
                stream,
                dispatch_start,
            } => {
                let processor = self.clone();
                let tokenizer_clone = tokenizer.clone();
                let table = Some(chat_request.symphony.table());
                let span = Span::current();
                Box::pin(async move {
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
                prefill_input_logprobs: _,
            } => {
                let processor = self.clone();
                let tokenizer_clone = tokenizer.clone();
                let table = Some(chat_request.symphony.table());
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

        build_sse_response_driven_with(reading, rx, guards, |stream| match wire.rechunker() {
            Some(rechunker) => {
                build_sse_response_from_stream(sse_rechunk::rechunk_stream(rechunker, stream))
            }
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
        if let Err(failure) = stream.read_engine(&mut grpc_stream).await {
            // The engine may have completed before the final content delta reached the client;
            // settle from the same counts as a disconnect during the terminal sends.
            drop(grpc_stream);
            if tx.is_closed() {
                stream.settle_and_record(reservation, true).await;
            }
            return Err(failure);
        }
        // The stream's verdict, before the engine side is released.
        let client_left = grpc_stream.client_left();
        stream.release_engine(grpc_stream, metrics_labels::ENDPOINT_CHAT);
        let terminal = if client_left {
            Ok(())
        } else {
            async {
                let usage = stream.usage_snapshot();
                let final_usage = stream.final_usage();
                stream
                    .send_finish_chunks(final_usage.as_ref(), usage.as_ref())
                    .await?;
                stream.write_usage_chunk(final_usage.as_ref());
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

    /// Process prefill/decode streaming chunks (prefill + decode) - PD mode.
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
        // The Prefill reservation must end with this phase, and the client's prompt-side usage is
        // the prefill side's.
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

        // The prefill stream is marked completed only after the decode's read ended well; a decode
        // that failed leaves both streams to abort on drop.
        if result.is_ok() {
            prefill_stream.mark_completed();
        }

        result
    }

    /// Process streaming generate response and return SSE response.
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
        let dispatch_wait = context::dispatch_wait(generation_start(&execution_result));
        let (tx, rx) = driven_channel();
        let execution_result = execution_result.until_client_gone(&tx, &dispatch.request_id);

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
            selection: dispatch.selection,
        };

        let reading: Reading = match execution_result {
            context::ExecutionResult::Single {
                stream,
                dispatch_start,
            } => {
                let tokenizer = tokenizer.clone();
                Box::pin(async move {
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

        build_sse_response_driven(reading, rx, guards)
    }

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

        let mut choices: HashMap<u32, GenerateChoice> = HashMap::new();
        let mut usage = GenerateStreamUsage::default();
        let mut sse_buffer = BytesMut::with_capacity(4096);
        let mut room_owed = 0;
        let mut first_token_out = false;

        loop {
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
                    Self::flush_chunks(tx, &mut sse_buffer).await?;
                    return Err(utils::StreamFailure::upstream(e, usage.completion_total()));
                }
            };

            let read: Result<(), String> = async {
                match gen_response.into_response() {
                    ProtoResponseVariant::Chunk(chunk) => {
                        if first_token_time.is_none() {
                            first_token_time = Some(Instant::now());
                        }

                        let index = chunk.index();

                        let current_completion_tokens = usage.record_chunk(&chunk);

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
                        choice.record_chunk(
                            &chunk,
                            current_completion_tokens,
                            weight_version,
                            ctx.return_logprob,
                        );

                        let chunk_response = GenerateEvent {
                            text: &choice.text,
                            output_ids: chunk.token_ids(),
                            meta_info: GenerateMetaInfo {
                                id: &choice.id,
                                finish_reason: None,
                                prompt_tokens: chunk.prompt_tokens(),
                                weight_version,
                                logprobs: choice.logprobs(None),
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
                        if ctx.return_logprob {
                            choice.record_final_logprobs(&complete);
                        }
                        let e2e_latency = start_time.elapsed().as_secs_f64();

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
                                logprobs: choice.logprobs(None),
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
        if !stream.client_left() {
            Self::flush_chunks(tx, &mut sse_buffer).await?;
        }

        // Mark stream as completed successfully to prevent abort on drop
        stream.mark_completed();

        usage.settle(reservation, ctx.expected_choices).await;
        // A read ended by the client's leaving records no terminal router metric, as the HTTP
        // router has none for a disconnect.
        if stream.client_left() {
            return Ok(());
        }
        Self::record_generate_metrics(dispatch_start, first_token_time, &usage, &ctx);

        Ok(())
    }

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
        // Sequential PD drained the prefill stream in the execution stage, so its logprobs arrive
        // via `prefill_input_logprobs` instead.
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
        let decode_stream = decode_stream.decode_side(prefill_cached_tokens);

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

        // The prefill stream is marked completed only after the decode's read ended well; a decode
        // that failed leaves both streams to abort on drop.
        if result.is_ok() {
            prefill_stream.mark_completed();
        }

        result
    }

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

        let mut choices: HashMap<u32, GenerateChoice> = HashMap::new();
        let input_logprobs_text = prompt_logprobs_text(input_token_logprobs.as_deref());
        drop(input_token_logprobs);
        let mut usage = GenerateStreamUsage::default();
        let mut sse_buffer = BytesMut::with_capacity(4096);
        let mut room_owed = 0;
        let mut first_token_out = false;

        loop {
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
                    Self::flush_chunks(tx, &mut sse_buffer).await?;
                    return Err(utils::StreamFailure::upstream(e, usage.completion_total()));
                }
            };

            let read: Result<(), String> = async {
                match gen_response.into_response() {
                    ProtoResponseVariant::Chunk(chunk) => {
                        if first_token_time.is_none() {
                            first_token_time = Some(Instant::now());
                            if let Some(timing) = &pd_timing {
                                timing.record_first_decode_token(ctx.backend_type, &ctx.model);
                            }
                        }

                        let index = chunk.index();

                        let current_completion_tokens = usage.record_chunk(&chunk);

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
                        choice.record_chunk(
                            &chunk,
                            current_completion_tokens,
                            weight_version,
                            ctx.return_logprob,
                        );

                        let chunk_response = GenerateEvent {
                            text: &choice.text,
                            output_ids: chunk.token_ids(),
                            meta_info: GenerateMetaInfo {
                                id: &choice.id,
                                finish_reason: None,
                                prompt_tokens: chunk.prompt_tokens(),
                                weight_version,
                                logprobs: choice.logprobs(Some(&input_logprobs_text)),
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
                        if ctx.return_logprob {
                            choice.record_final_logprobs(&complete);
                        }
                        let e2e_latency = start_time.elapsed().as_secs_f64();

                        let finish_reason = utils::parse_finish_reason(
                            complete.finish_reason(),
                            complete.completion_tokens(),
                        );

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
                                logprobs: choice.logprobs(Some(&input_logprobs_text)),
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
        if !stream.client_left() {
            for (&index, choice) in &mut choices {
                let wrote_tail = match Self::write_finished_generate_choice(
                    &mut sse_buffer,
                    &mut room_owed,
                    choice,
                    index,
                    Some(&input_logprobs_text),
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
        if !stream.client_left() {
            Self::flush_chunks(tx, &mut sse_buffer).await?;
        }

        stream.mark_completed();

        usage.settle(reservation, ctx.expected_choices).await;
        if stream.client_left() {
            return Ok(());
        }
        Self::record_generate_metrics(stream_base, first_token_time, &usage, &ctx);

        Ok(())
    }

    fn record_generate_metrics(
        stream_base: Instant,
        first_token_time: Option<Instant>,
        usage: &GenerateStreamUsage,
        ctx: &GenerateStreamContext,
    ) {
        let counts = usage.counts();
        let whole = usage.is_whole(ctx.expected_choices);
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: whole.then_some(&ctx.request_id),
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
            selection: ctx.selection,
        });
    }

    /// Decode errors are propagated, not treated as `Held`: swallowing them drops text while stop
    /// sequences silently stop matching.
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

    async fn flush_when_full(tx: &SseSender, buffer: &mut BytesMut) -> Result<(), ()> {
        if buffer.len() >= CHUNK_FLUSH_BYTES {
            tx.send(Ok(buffer.split().freeze())).await.map_err(|_| ())?;
        }
        Ok(())
    }

    /// A full frame that leaves holds the buffer's allocation until written, so the room for the
    /// next frame is owed to the first write after it, not taken now.
    async fn flush_generate_frame(
        tx: &SseSender,
        buffer: &mut BytesMut,
        room_owed: &mut usize,
    ) -> Result<(), ()> {
        if buffer.len() >= CHUNK_FLUSH_BYTES {
            let frame = buffer.split().freeze();
            *room_owed = if frame.len() > FRAME_ROOM {
                frame.len() + CHUNK_FLUSH_BYTES
            } else {
                FRAME_ROOM
            };
            tx.send(Ok(frame)).await.map_err(|_| ())?;
        }
        Ok(())
    }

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

    fn write_finished_generate_choice(
        buffer: &mut BytesMut,
        room_owed: &mut usize,
        choice: &mut GenerateChoice,
        index: u32,
        input_logprobs: Option<&[u8]>,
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
                logprobs: choice.logprobs(input_logprobs),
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
    /// not repeat it. Building each delta without the role saves an allocation.
    /// The step's events are consumed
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
    fn write_events<'d>(
        buffer: &mut BytesMut,
        frame: &ChatChunkFrame,
        index: u32,
        events: &mut impl Iterator<Item = Event<'d>>,
        logprobs: &mut Option<StreamLogprobs<'_>>,
        tokenizer: &Arc<dyn Tokenizer>,
        top_logprobs: Option<u32>,
        usage: Option<&Usage>,
        emit_usage_null: bool,
    ) -> bool {
        for event in events.by_ref() {
            let Some(mut choice) = adapt::chat::into_delta_ref(index, event) else {
                continue;
            };
            if choice.finish_reason.is_some() {
                continue;
            }
            // The chunk's logprobs ride on the step's first delta: a bare text
            // delta writes them straight from the view; another shape carries
            // them converted, inside its serialized choice.
            match (text_delta(&choice), logprobs.take()) {
                (Some((field, text)), Some(StreamLogprobs::View(view))) => {
                    frame.write_text_delta_logprobs_view(
                        buffer,
                        index,
                        field,
                        text,
                        view,
                        utils::requested_alternatives(top_logprobs),
                        utils::token_decoder(tokenizer),
                        usage,
                        emit_usage_null,
                    );
                }
                (Some((field, text)), None) => {
                    frame.write_text_delta(buffer, index, field, text, usage, emit_usage_null);
                }
                (_, scores) => {
                    choice.logprobs =
                        scores.map(|scores| scores.into_chat(tokenizer, top_logprobs));
                    frame.write_chunk(buffer, &choice, usage, emit_usage_null);
                }
            }
            if buffer.len() >= CHUNK_FLUSH_BYTES {
                return true;
            }
        }
        let leftover = logprobs
            .take()
            .map(|scores| scores.into_chat(tokenizer, top_logprobs));
        if utils::has_entries(leftover.as_ref()) {
            let mut choice = assistant_choice(index, None, None, None);
            choice.logprobs = leftover;
            frame.write_chunk(buffer, &choice, usage, emit_usage_null);
        }
        buffer.len() >= CHUNK_FLUSH_BYTES
    }

    async fn flush_chunks(tx: &SseSender, buffer: &mut BytesMut) -> Result<(), String> {
        if buffer.is_empty() {
            return Ok(());
        }
        tx.send(Ok(buffer.split().freeze()))
            .await
            .map_err(|_| "Failed to send chunks".to_string())
    }

    /// The first token's frame leaves before the engine is polled again; one yield short, the
    /// connection pulls the next frame first and the first token reaches the client behind a burst.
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

    #[inline]
    fn take_burst_room(buffer: &mut BytesMut) {
        let unsent = buffer.len();
        if unsent >= CHAT_BURST_MARK {
            buffer.reserve(CHAT_BURST_ROOM.saturating_sub(unsent));
        }
    }

    /// `None` once the frame has left or there was none; the frame back when the channel has no
    /// free slot, for the caller to send with a wait; a closed channel is the client's end.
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
        buffer.reserve(MESSAGES_EVENT_ROOM);
        let event_type = Self::message_event_type_name(event);
        buffer.extend_from_slice(b"event: ");
        buffer.extend_from_slice(event_type.as_bytes());
        buffer.extend_from_slice(b"\ndata: ");
        serde_json::to_writer(FrameSink(buffer), event).map_err(Self::serialize_failed)?;
        buffer.extend_from_slice(b"\n\n");
        Ok(())
    }

    const TEXT_DELTA_HEAD: &[u8] = b",\"delta\":{\"type\":\"text_delta\",\"text\":";

    fn serialize_failed(e: serde_json::Error) -> String {
        format!("Failed to serialize messages event: {e}")
    }

    #[inline]
    fn format_string_delta_frame_into(
        buffer: &mut BytesMut,
        index: u32,
        delta_head: &'static [u8],
        text: &str,
    ) -> Result<(), String> {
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

    async fn write_messages_event(
        tx: &SseSender,
        buffer: &mut BytesMut,
        event: &MessageStreamEvent,
    ) -> Result<(), String> {
        let start = buffer.len();
        if let Err(error) = Self::format_messages_sse_into(buffer, event) {
            // The buffer goes back to the event's start, so the events ahead of it still leave
            // whole with the next frame.
            buffer.truncate(start);
            return Err(error);
        }
        Self::flush_when_full(tx, buffer)
            .await
            .map_err(|()| "Client disconnected".to_string())
    }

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

    /// Process streaming Messages API response and return SSE response.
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
        let stop_params = (
            messages_request.stop_sequences.take(),
            None::<Vec<u32>>, // No stop_token_ids in Messages API
            skip_special_tokens,
            false, // no_stop_trim
            false, // ignore_eos — not available in Messages API
        );

        let dispatch_wait = context::dispatch_wait(generation_start(&execution_result));
        let (tx, rx) = driven_channel();
        let execution_result = execution_result.until_client_gone(&tx, &dispatch.request_id);

        let reading: Reading = match execution_result {
            context::ExecutionResult::Single {
                stream,
                dispatch_start,
            } => {
                let processor = self.clone();
                let tokenizer_clone = tokenizer.clone();
                let table = Some(messages_request.symphony.table());
                let span = Span::current();
                Box::pin(async move {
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
                let table = Some(messages_request.symphony.table());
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
        if let Err(failure) = stream.read_engine(&mut grpc_stream).await {
            drop(grpc_stream);
            if tx.is_closed() {
                stream.settle_and_record(reservation, true).await;
            }
            return Err(failure);
        }
        let client_left = grpc_stream.client_left();
        stream.release_engine(grpc_stream);
        let terminal = if client_left {
            Ok(())
        } else {
            let tail = async {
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

    /// Entry point for `/v1/completions` streaming.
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
        let dispatch_wait = context::dispatch_wait(generation_start(&execution_result));
        let (tx, rx) = driven_channel();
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
        let reading = async move {
            let stream_base = units
                .iter()
                .map(CompletionStreamUnit::generation_start)
                .min()
                .unwrap_or_else(Instant::now);
            let choices_per_prompt = completion_request.choices_per_prompt;
            let echo = completion_request.echo;
            let include_usage = completion_request.include_usage;

            let completion_request = &completion_request;
            let body_first_frame = AtomicBool::new(false);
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

                    // A unit that never saw a `Complete` has no authoritative usage; settling the
                    // aggregate would understate it and wrongly refund part of the reservation.
                    if let Some(handle) = &reservation {
                        if all_saw_complete {
                            handle.settle_success(counts.settlement()).await;
                        } else {
                            handle.close_reserved_only().await;
                        }
                    }

                    if include_usage && all_saw_complete {
                        let usage_chunk = CompletionStreamResponse {
                            id: dispatch.request_id.clone(),
                            object: "text_completion".to_string(),
                            created: dispatch.created,
                            choices: vec![],
                            model: dispatch.model.clone(),
                            system_fingerprint: dispatch.weight_version.clone(),
                            usage: Some(counts.usage()),
                        };
                        let mut sse_buffer = Vec::with_capacity(256);
                        Self::format_completion_sse_into(&mut sse_buffer, &usage_chunk);
                        let _ = tx.send(Ok(Bytes::from(sse_buffer))).await;
                    }
                    // A sender closed by now says the client left and ended the read, which gets no
                    // terminal router metric.
                    if tx.is_closed() {
                        return ReadingEnd::Complete;
                    }
                    Metrics::record_streaming_metrics(StreamingMetricsParams {
                        request_id: all_saw_complete.then_some(&dispatch.request_id),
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
                        selection: dispatch.selection,
                    });
                    ReadingEnd::Complete
                }
            };

            let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
            end
        };

        build_sse_response_driven(Box::pin(reading), rx, guards)
    }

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
        // A client that left gets no finish of its open choices: the held tail would go to a closed
        // sender.
        let client_left = grpc_stream.client_left();
        stream.release_engine(grpc_stream);
        if !client_left {
            stream.finish_open_choices().await?;
        }

        Ok(stream.outcome())
    }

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

        if result.is_ok() {
            prefill_stream.mark_completed();
        }

        result
    }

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

    /// Cache counters are integer zeros, never null: the Anthropic wire contract has always-present
    /// cache counters and clients do arithmetic on them.
    fn initial_messages_usage(prompt_tokens: u32) -> messages::Usage {
        messages::Usage::from_counts(prompt_tokens, 0)
    }

    /// With neither a `Complete` nor a local stop's counts, `input_tokens` serializes as null
    /// rather than claim a zero-token prompt; the Anthropic wire puts the cache hit in
    /// `cache_read_input_tokens`.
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

fn decoding_failed(
    reader: Option<&mut Reader>,
    error: impl std::fmt::Display,
) -> utils::StreamFailure {
    match reader.filter(|reader| !reader.ended()) {
        Some(reader) => reader.failed(error.to_string()).into(),
        None => utils::StreamFailure::from(error.to_string()),
    }
}

/// The engines send choice indices dense from zero.
#[derive(Default)]
struct ChoiceState {
    opened: bool,
    finish_reason: Option<String>,
    matched_stop: Option<Value>,
    stopped: bool,
    completed: bool,
    tailed: bool,
    /// Set only when the choice closes (its `Complete` or its local stop's chunk);
    /// `closed_choices` counts it.
    prompt_tokens: Option<u32>,
    cached_tokens: u32,
    reasoning_tokens: u32,
    parsed_reasoning_tokens: u32,
    spec_accepted: u32,
    spec_drafted: u32,
    has_tool_calls: bool,
    stop_decoder: Option<StopSequenceDecoder>,
    logprobs: PendingLogprobs,
    chunk_ends: ChunkEnds,
    /// Each choice replays the prompt into its own reader.
    reader: Option<Reader>,
}

impl ChoiceState {
    fn finish_decoding(
        &mut self,
        tail_tokens: &mut u64,
    ) -> Result<(Option<String>, Option<ChunkEnd>), utils::StreamFailure> {
        let Some(decoder) = &mut self.stop_decoder else {
            return Ok((None, None));
        };
        let tail = decoder
            .finish()
            .map_err(|e| decoding_failed(self.reader.as_mut(), e))?;
        if decoder.is_stopped() && !self.stopped {
            self.stopped = true;
            self.finish_reason = Some("stop".into());
            self.matched_stop = decoder.matched_stop().map(|s| Value::String(s.to_owned()));
        }
        Ok((
            tail_text(tail),
            self.chunk_ends.finish(decoder, tail_tokens),
        ))
    }
}

fn tail_text(tail: SequenceDecoderOutput) -> Option<String> {
    match tail {
        SequenceDecoderOutput::Text(text) | SequenceDecoderOutput::StoppedWithText(text)
            if !text.is_empty() =>
        {
            Some(text)
        }
        _ => None,
    }
}

struct ChatStream<'a> {
    processor: &'a StreamingProcessor,
    spec: &'a ChatResponseSpec,
    dispatch: &'a context::DispatchMetadata,
    tx: &'a SseSender,
    tokenizer: Arc<dyn Tokenizer>,
    /// The request's stop rules, built once; each choice's decoder copies them.
    stop_rules: StopRules,
    skip_special_tokens: bool,
    pd_timing: Option<context::PdTiming>,

    // Metrics timing
    start_time: Instant,
    dispatch_wait: context::DispatchWait,
    first_token_time: Option<Instant>,

    shape: StreamShape,
    emit_usage_null: bool,
    continuous_usage: Option<ChatStreamUsage>,
    /// The first delta's shape: a forced tool call opens as the public API
    /// opens a tool-call stream; anything else as a text stream.
    opens_tool_call: bool,
    /// A clean close of the first accepted call can end this request.
    /// A malformed fragment disables early stopping across chunks.
    stop_after_call: bool,

    /// The per-choice state, one entry per choice the request expects
    /// (`spec.expected_choices`), indexed by the choice index the engine
    /// sends; an index past the end is a decoding failure.
    choices: Vec<ChoiceState>,
    engine_outlived: bool,
    tail_tokens: u64,
    completion_tokens: CompletionTokenTracker,
    delta: Delta,
    spare: Events<'static>,

    chunk_frame: ChatChunkFrame,
    sse_buffer: BytesMut,
    first_token_out: bool,
    prompt_text: Option<String>,
    prompt_frame_out: bool,
}

impl<'a> ChatStream<'a> {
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
        let stop_rules = utils::stop_rules(
            &tokenizer,
            spec.stop.as_ref(),
            spec.stop_token_ids.as_ref(),
            spec.no_stop_trim,
            spec.ignore_eos,
        );

        // The wire's rules for this stream, decided once here.
        let opens_tool_call = forces_tool_call(spec);
        let shape = spec.wire.stream(spec.stream_options.as_ref());
        let mut continuous_usage = shape
            .continuous_usage
            .then(|| ChatStreamUsage::new(spec.expected_choices));

        if let Some(usage) = &mut continuous_usage {
            usage.reasoning_parsed = true;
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
            tokenizer,
            stop_rules,
            skip_special_tokens,
            pd_timing,
            start_time,
            dispatch_wait,
            first_token_time: None,
            shape,
            emit_usage_null: shape.usage_null_placeholder,
            continuous_usage,
            opens_tool_call,
            stop_after_call: opens_tool_call
                && spec.first_tool_call_only
                && spec.expected_choices == 1
                && !spec.ignore_eos
                // Logprobs cover the whole chunk, including any text after the call.
                && !spec.logprobs,
            choices: std::iter::repeat_with(ChoiceState::default)
                .take(spec.expected_choices as usize)
                .collect(),
            engine_outlived: false,
            tail_tokens: 0,
            completion_tokens: CompletionTokenTracker::new(),
            delta: Delta::default(),
            spare: Events::new(),
            chunk_frame,
            sse_buffer: BytesMut::new(),
            first_token_out: false,
            prompt_text,
            prompt_frame_out: false,
        }
    }

    fn usage_snapshot(&self) -> Option<Usage> {
        self.continuous_usage.as_ref().map(|tracker| {
            tracker.snapshot(self.spec.unbilled_prompt_tokens, self.spec.image_tokens)
        })
    }

    fn note_first_token(&mut self) {
        if self.first_token_time.is_none() {
            self.first_token_time = Some(Instant::now());
            if let Some(timing) = &self.pd_timing {
                timing.record_first_decode_token(self.processor.backend_type, &self.dispatch.model);
            }
        }
    }

    /// A stream waiting for its engine's first message holds no block; the block is laid with its
    /// capacity, not grown into.
    fn lay_frame_block(&mut self) {
        if self.sse_buffer.capacity() == 0 {
            self.sse_buffer = BytesMut::with_capacity(CHAT_FIRST_BLOCK);
        }
    }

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
        // The body hands the prompt's frame out on this yield, so the channel is empty behind it.
        tokio::task::yield_now().await;
        Ok(())
    }

    fn is_open(&self, index: u32) -> bool {
        self.choices[index as usize].opened
    }

    async fn read_engine(
        &mut self,
        grpc_stream: &mut ProtoStream,
    ) -> Result<(), utils::StreamFailure> {
        loop {
            // A worker error after the last local stop cannot undo that finish.
            if !self.engine_outlived && self.engine_outlived_now() {
                self.engine_outlived = true;
            }
            let response = if self.engine_outlived {
                None
            } else {
                // Kept inline rather than through `next_packed` by measurement; it yields once at
                // the first token because this stream's first frame carries it and `DrivenBody`
                // yields after its first frame.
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
                        // Behind the prompt's chunk, a first data frame that reached the flush
                        // bound left from inside its turn and sits in the channel; it is handed off
                        // as a frame that leaves here is.
                        if self.first_token_time.is_some()
                            && (frame_out || (self.prompt_frame_out && self.tx.capacity() == 0))
                        {
                            self.first_token_out = true;
                            tokio::task::yield_now().await;
                            // Behind the prompt's chunk this frame is not the body's first, and the
                            // body yields for its first frame alone, so the reading yields once
                            // more.
                            if self.prompt_frame_out {
                                tokio::task::yield_now().await;
                            }
                        }
                        next.await
                    }
                };
                if item.is_none() && grpc_stream.client_left() {
                    // The client's departure ends the read here: the EOF flush would fail on the
                    // closed sender before the caller settles what was read.
                    return Ok(());
                }
                match item.transpose() {
                    Ok(response) => response,
                    Err(e) => {
                        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
                        return Err(utils::StreamFailure::upstream(
                            e,
                            self.completion_tokens.delivered(),
                        ));
                    }
                }
            };

            let response = response.map(|response| response.into_response());
            match &response {
                Some(ProtoResponseVariant::Chunk(chunk)) => self.read_chunk(chunk).await?,
                Some(ProtoResponseVariant::Complete(complete)) => {
                    self.read_complete(complete).await?;
                }
                Some(ProtoResponseVariant::None) => continue,
                None => {
                    self.read_end().await?;
                    break;
                }
            }
        }

        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
        Ok(())
    }

    async fn read_chunk(
        &mut self,
        chunk: &ProtoGenerateStreamChunk,
    ) -> Result<(), utils::StreamFailure> {
        self.note_first_token();

        let index = chunk.index();

        let choice = utils::choice_mut(&mut self.choices, index)?;
        if choice.stopped {
            self.tail_tokens += chunk.token_ids().len() as u64;
            choice.tailed = true;
            return Ok(());
        }

        let counted = self.completion_tokens.record_chunk(chunk);
        let opening = !self.is_open(index);
        if let Some(usage) = &mut self.continuous_usage {
            // The opening frame includes its first chunk. Later chunks may be lookahead.
            if opening || self.spec.stop_rest.is_none() {
                usage.record_chunk(chunk);
            }
        }
        if opening {
            self.open_choice(index).await?;
        }

        let ChoiceState {
            stop_decoder,
            reader,
            finish_reason,
            matched_stop,
            stopped: choice_stopped,
            parsed_reasoning_tokens,
            logprobs,
            chunk_ends,
            ..
        } = &mut self.choices[index as usize];
        let assignment = &self.spec.symphony;
        let tools = &self.spec.tools;
        let stop_decoder = stop_decoder.get_or_insert_with(|| {
            let mut decoder = StopSequenceDecoder::with_rules(
                self.tokenizer.clone(),
                self.stop_rules.clone(),
                self.skip_special_tokens,
            );
            if let Some(rest) = &self.spec.stop_rest {
                rest.apply(&mut decoder, tools.clone(), self.spec.min_tokens);
            }
            decoder
        });

        let mut delta = std::mem::take(&mut self.delta);
        let mut events: Events<'_> = std::mem::take(&mut self.spare);
        let reader = match reader {
            Some(reader) => reader,
            None => reader.insert(
                Reader::new(assignment, tools.clone().unwrap_or_default(), &mut events)?
                    .first_call_only(self.spec.first_tool_call_only)
                    .starts_calls_at_name(),
            ),
        };
        let prior = stop_decoder.tokens_read();
        let should_stop = reader.read(stop_decoder, chunk.token_ids(), &mut delta, &mut events)?;
        // Scores can go out before the stop decoder releases the corresponding
        // text. Once a worker sends scores, keep the normal finish path.
        if self.stop_after_call
            && chunk
                .output_logprobs()
                .is_some_and(|scores| !scores.is_empty())
        {
            self.stop_after_call = false;
        }
        // The reader has filtered forbidden calls. Trust its close event:
        // formats such as JSON may close a call without a separate marker.
        let mut visible = events.len();
        if self.stop_after_call && !should_stop {
            for (at, event) in events.iter().enumerate() {
                match event {
                    Event::Malformed { .. } => {
                        self.stop_after_call = false;
                        break;
                    }
                    Event::ToolCallEnd {
                        index: 0, ended, ..
                    } if ended.is_closed() && counted >= self.spec.min_tokens => {
                        visible = at + 1;
                        self.engine_outlived = true;
                        break;
                    }
                    _ => {}
                }
            }
        }
        let through = if self.engine_outlived {
            // No Complete will correct a running count that lags the received IDs.
            let received = stop_decoder.tokens_read();
            Some(ChunkEnd::at_chunk(
                chunk,
                counted.max(received as u32),
                received,
            ))
        } else {
            chunk_ends.read(chunk, counted, stop_decoder, &mut self.tail_tokens)
        };

        if should_stop || self.engine_outlived {
            // The local stop precedes a later "length" from the engine.
            if finish_reason.is_none() {
                *finish_reason = Some("stop".to_string());
                *matched_stop = stop_decoder
                    .matched_stop()
                    .map(|s| Value::String(s.to_string()));
            }
            *choice_stopped = true;
        }

        // Continuous usage includes the reasoning released in this chunk.
        let chunk_reasoning_tokens = reasoning_text_tokens(&events.as_slice()[..visible]);
        if chunk_reasoning_tokens > 0 {
            *parsed_reasoning_tokens += chunk_reasoning_tokens;
            if let Some(tracker) = &mut self.continuous_usage {
                tracker.record_reasoning(index, chunk_reasoning_tokens);
            }
        }
        let mut choice_logprobs = logprobs.read(
            chunk,
            prior,
            stop_decoder,
            &self.spec.engine_stop_ids,
            &self.tokenizer,
            self.spec.top_logprobs,
        );
        if let Some(end) = through {
            self.record_usage(index, end);
        }
        let usage = self.usage_snapshot();
        let mut pending = events.consume().take(visible);
        while StreamingProcessor::write_events(
            &mut self.sse_buffer,
            &self.chunk_frame,
            index,
            &mut pending,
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
        // End after emitting the text that preceded the stop.
        if should_stop || self.engine_outlived {
            self.end_reader(index, None).await?;
        }
        Ok(())
    }

    async fn read_complete(
        &mut self,
        complete: &ProtoGenerateComplete,
    ) -> Result<(), utils::StreamFailure> {
        let index = complete.index();
        let choice = utils::choice_mut(&mut self.choices, index)?;
        choice.completed = true;
        if choice.tailed {
            return Ok(());
        }

        let (flushed, through) = choice.finish_decoding(&mut self.tail_tokens)?;
        let local = through
            .filter(|_| choice.stopped)
            .map(|end| choice.chunk_ends.settle(end, complete));
        if let Some(end) = local {
            self.record_usage(index, end);
        } else {
            choice.prompt_tokens = Some(complete.prompt_tokens());
            choice.cached_tokens = complete.cached_tokens();
            choice.reasoning_tokens = complete.reasoning_tokens();
            choice.spec_accepted = complete.spec_accepted_tokens();
            choice.spec_drafted = complete.spec_draft_tokens();
            self.completion_tokens.record_complete(complete);
            if let Some(usage) = &mut self.continuous_usage {
                usage.record_complete(complete);
                if let Some(end) = through.filter(|_| complete.chunk_semantics().is_delta()) {
                    usage.record(index, |counts| counts.completion = end.output().0);
                }
            }
        }

        self.note_first_token();
        if !self.is_open(index) {
            self.open_choice(index).await?;
        }

        let choice = &mut self.choices[index as usize];
        // A local stop-decoder match already pinned "stop" for this
        // index; don't let the engine's finish reason overwrite it.
        if !choice.stopped {
            choice.finish_reason = Some(complete.finish_reason().to_string());
            choice.matched_stop = complete.matched_stop_json();
        }

        if !choice.reader.as_ref().is_some_and(|reader| reader.ended()) {
            self.end_reader(index, flushed).await?;
        }
        Ok(())
    }

    async fn end_reader(
        &mut self,
        index: u32,
        flushed: Option<String>,
    ) -> Result<(), utils::StreamFailure> {
        let assignment = &self.spec.symphony;
        let request_id = &self.dispatch.request_id;
        let mut delta = std::mem::take(&mut self.delta);
        let mut events: Events<'_> = std::mem::take(&mut self.spare);
        let ChoiceState {
            finish_reason,
            matched_stop,
            reader,
            has_tool_calls,
            parsed_reasoning_tokens,
            logprobs,
            stop_decoder,
            ..
        } = &mut self.choices[index as usize];
        if let Some(decoder) = stop_decoder.as_ref() {
            utils::warn_detokenize_recoveries(request_id, index, decoder);
        }
        let reason = finish_reason.as_deref().unwrap_or("abort");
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
        if self.engine_outlived {
            // The call ended mid-chunk. Keep the reasoning count through
            // that call and discard anything the reader flushed after it.
            *has_tool_calls = true;
            return Ok(());
        }
        if let Some(finished) = finished(events.as_slice()) {
            *has_tool_calls = finished.tool_calls > 0;
            *parsed_reasoning_tokens = finished.reasoning_tokens;
        }
        let mut remaining = stop_decoder
            .as_ref()
            .and_then(|decoder| logprobs.release(decoder));
        let usage = self.usage_snapshot();
        let mut pending = events.consume();
        while StreamingProcessor::write_events(
            &mut self.sse_buffer,
            &self.chunk_frame,
            index,
            &mut pending,
            &mut remaining,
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

    fn engine_outlived_now(&self) -> bool {
        let mut abort = false;
        for choice in &self.choices {
            if !choice.completed {
                if !choice.stopped {
                    return false;
                }
                abort |= choice.tailed
                    || (self.spec.stop_rest.is_some() && choice.matched_stop.is_some());
            }
        }
        abort
    }

    /// Dropping the stream un-marked is the abort path a client disconnect takes; an engine that
    /// ended on its own is marked completed so its drop sends no abort.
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

    async fn read_end(&mut self) -> Result<(), utils::StreamFailure> {
        for index in 0..self.choices.len() as u32 {
            let choice = &mut self.choices[index as usize];
            if choice.reader.as_ref().is_none_or(Reader::ended) {
                continue;
            }
            let (flushed, through) = choice.finish_decoding(&mut self.tail_tokens)?;
            if let Some(end) = through {
                self.record_usage(index, end);
            }
            self.end_reader(index, flushed).await?;
        }
        Ok(())
    }

    fn record_usage(&mut self, index: u32, through: ChunkEnd) {
        let choice = &mut self.choices[index as usize];
        let (completion, reasoning) = through.output();
        let (prompt, cached) = through.input();
        let (accepted, drafted) = through.predictions();
        if choice.stopped {
            choice.prompt_tokens = Some(prompt);
            choice.cached_tokens = cached;
            choice.reasoning_tokens = reasoning;
            choice.spec_accepted = accepted;
            choice.spec_drafted = drafted;
            self.completion_tokens
                .record_local_stop(index, Some(completion));
        }
        if let Some(usage) = &mut self.continuous_usage {
            usage.record(index, |counts| {
                counts.prompt = prompt;
                counts.cached = cached;
                counts.completion = completion;
                counts.reasoning = reasoning;
                counts.spec_accepted = accepted;
                counts.spec_drafted = drafted;
            });
        }
    }

    fn closed_choices(&self) -> u32 {
        self.choices
            .iter()
            .filter(|choice| choice.prompt_tokens.is_some())
            .count() as u32
    }

    fn closed_every_choice(&self) -> bool {
        self.closed_choices() >= self.spec.expected_choices
    }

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

    /// Final aggregate usage for the stream. Returns `None` when the stream ended before every
    /// expected choice closed, matching `settle_and_record`.
    fn final_usage(&self) -> Option<Usage> {
        if !self.closed_every_choice() {
            return None;
        }
        self.shape.reports_usage.then(|| {
            chat_usage(
                self.counts().usage(),
                Some({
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

    async fn send_finish_chunks(
        &mut self,
        final_usage: Option<&Usage>,
        usage: Option<&Usage>,
    ) -> Result<(), utils::StreamFailure> {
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

            let finish_usage = final_usage
                .filter(|_| self.shape.final_usage_on.carries(position, finished))
                .or(usage);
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

    fn write_usage_chunk(&mut self, final_usage: Option<&Usage>) {
        if self.shape.final_usage_on.sends_usage_chunk() {
            if let Some(final_usage) = final_usage {
                self.lay_frame_block();
                self.chunk_frame
                    .write_usage_chunk(&mut self.sse_buffer, final_usage);
            }
        }
    }

    async fn settle_and_record(
        self,
        reservation: Option<Arc<SharedReservationHandle>>,
        client_left: bool,
    ) {
        let model = &self.dispatch.model;
        let counts = self.counts();
        let (total_prompt, total_completion) = (counts.prompt, counts.completion);
        if let Some(handle) = reservation {
            // A clean EOF that didn't close every expected choice has only partial usage; keep the
            // reserved amount as final instead.
            if self.closed_every_choice() {
                handle.settle_success(counts.settlement()).await;
            } else {
                handle.close_reserved_only().await;
            }
        }
        if client_left {
            return;
        }
        let stream_base = self.start_time;
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: self
                .closed_every_choice()
                .then_some(&self.dispatch.request_id),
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
            selection: self.dispatch.selection,
        });
    }
}

/// A `tool_use` block's `input` is an object in the Messages contract; arguments that open with
/// anything else are not written, so the block keeps its empty object.
#[derive(Default, Debug)]
struct ToolInput {
    id: String,
    arguments: ToolArguments,
}

impl ToolInput {
    fn opened(&mut self, id: &str) {
        self.id.clear();
        self.id.push_str(id);
        self.arguments = ToolArguments::Undecided;
    }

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

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
enum ToolArguments {
    #[default]
    Undecided,
    Object,
    Dropped,
}

fn argument_kind(first: char) -> &'static str {
    match first {
        '[' => "an array",
        '"' => "a string",
        '-' | '0'..='9' => "a number",
        't' | 'f' | 'n' => "a literal",
        _ => "something that is not JSON",
    }
}

struct MessagesStream<'a> {
    processor: &'a StreamingProcessor,
    spec: &'a MessagesResponseSpec,
    dispatch: &'a context::DispatchMetadata,
    tx: &'a SseSender,
    pd_timing: Option<context::PdTiming>,

    start_time: Instant,
    dispatch_wait: context::DispatchWait,
    first_token_time: Option<Instant>,
    first_token_out: bool,

    sse_buffer: BytesMut,

    stop_decoder: StopSequenceDecoder,
    symphony: (Reader, adapt::messages::Stream),
    symphony_stop: Option<messages::StopReason>,
    delta: Delta,
    /// Holds the reader's prompt events until the first step takes it, so a step starts from it.
    spare: Events<'static>,
    machine_blocks: Vec<MessageStreamEvent>,
    machine_input: ToolInput,

    completion_tokens: CompletionTokenTracker,
    prompt_tokens: u32,
    /// A clean EOF with neither a `Complete` nor a local stop leaves `prompt_tokens` at 0,
    /// indistinguishable from an empty prompt, so settle uses this to tell "no usage" from "zero
    /// tokens".
    saw_complete: bool,
    finish_reason_str: String,
    matched_stop: Option<Value>,
    /// Set once the local stop decoder fires: pins "stop" and ignores later
    /// engine output (the backend has no stop-string detection over ZMQ).
    stopped: bool,
    /// The gateway's own stop closed the message with its chunk's counts, which count as a
    /// `Complete`'s.
    closed_by_stop: bool,
    tailed: bool,
    engine_outlived: bool,
    tail_tokens: u64,
    chunk_ends: ChunkEnds,
    parsed_thinking_tokens: u32,
    engine_thinking_tokens: u32,
    cached_tokens: u32,
}

impl<'a> MessagesStream<'a> {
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
        let mut stop_decoder = {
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
        if let Some(rest) = &spec.stop_rest {
            let tools = spec.has_tools.then(|| Arc::clone(&spec.chat_tools));
            rest.apply(&mut stop_decoder, tools, 0);
        }

        let mut spare = Events::new();
        let assignment = &spec.symphony;
        let reader = Reader::new(assignment, Arc::clone(&spec.chat_tools), &mut spare)?
            .first_call_only(spec.first_tool_call_only)
            .starts_calls_at_name();
        let machine = adapt::messages::Stream::new();
        let machine = if spec.thinking_text_returned {
            machine
        } else {
            machine.withholding_thinking_text()
        };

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
            stop_decoder,
            symphony: (reader, machine),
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
            chunk_ends: ChunkEnds::default(),
            parsed_thinking_tokens: 0,
            engine_thinking_tokens: 0,
            cached_tokens: 0,
        })
    }

    fn note_local_stop(
        &mut self,
        chunk: Option<ChunkEnd>,
        complete: Option<&ProtoGenerateComplete>,
    ) {
        self.stopped = true;
        self.finish_reason_str = "stop".to_string();
        self.matched_stop = self
            .stop_decoder
            .matched_stop()
            .map(|s| Value::String(s.to_string()));
        let through = chunk.or_else(|| {
            self.chunk_ends
                .finish(&self.stop_decoder, &mut self.tail_tokens)
        });
        let through = match complete {
            Some(complete) => through.map(|end| self.chunk_ends.settle(end, complete)),
            None => through,
        };
        if let Some(through) = through {
            (self.prompt_tokens, self.cached_tokens) = through.input();
            let (completion, reasoning) = through.output();
            self.engine_thinking_tokens = reasoning;
            self.completion_tokens
                .record_local_stop(0, Some(completion));
            self.closed_by_stop = true;
        }
    }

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

    async fn read_engine(
        &mut self,
        grpc_stream: &mut ProtoStream,
    ) -> Result<(), utils::StreamFailure> {
        loop {
            if self.stopped
                && !self.saw_complete
                && (self.tailed || (self.spec.stop_rest.is_some() && self.matched_stop.is_some()))
            {
                self.engine_outlived = true;
            }
            let response = if self.engine_outlived {
                None
            } else {
                // Two yields at the first token's hand-off: this stream's first frame is
                // `message_start`, so the body's own yield is spent before it.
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
                        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
                        return Err(utils::StreamFailure::upstream(
                            e,
                            self.completion_tokens.delivered(),
                        ));
                    }
                }
            };

            let response = response.map(|response| response.into_response());
            let ended = response.is_none();
            let read = match &response {
                Some(ProtoResponseVariant::Chunk(chunk)) => self.read_chunk(chunk).await,
                Some(ProtoResponseVariant::Complete(complete)) => {
                    self.read_complete(complete).await
                }
                Some(ProtoResponseVariant::None) => continue,
                None => self.read_end().await,
            };
            if let Err(failure) = read {
                return self.fail_after_flush(failure).await;
            }
            if ended {
                break;
            }
        }
        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
        Ok(())
    }

    /// A flush that fails here is the client gone, so its result does not replace the processing
    /// failure that is reported.
    async fn fail_after_flush(
        &mut self,
        failure: utils::StreamFailure,
    ) -> Result<(), utils::StreamFailure> {
        let _ = StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await;
        Err(failure)
    }

    async fn read_chunk(
        &mut self,
        chunk: &ProtoGenerateStreamChunk,
    ) -> Result<(), utils::StreamFailure> {
        if self.first_token_time.is_none() {
            self.first_token_time = Some(Instant::now());
            if let Some(timing) = &self.pd_timing {
                timing.record_first_decode_token(self.processor.backend_type, &self.dispatch.model);
            }
        }

        if self.stopped {
            self.tail_tokens += chunk.token_ids().len() as u64;
            self.tailed = true;
            return Ok(());
        }

        let counted = self.completion_tokens.record_chunk(chunk);
        let (reader, machine) = &mut self.symphony;
        let mut events: Events<'_> = std::mem::take(&mut self.spare);
        let should_stop = reader.read(
            &mut self.stop_decoder,
            chunk.token_ids(),
            &mut self.delta,
            &mut events,
        )?;
        let through =
            self.chunk_ends
                .read(chunk, counted, &self.stop_decoder, &mut self.tail_tokens);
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
            self.note_local_stop(through, None);
        }
        Ok(())
    }

    fn finish_decoding(&mut self) -> Result<Option<String>, utils::StreamFailure> {
        let tail = self
            .stop_decoder
            .finish()
            .map_err(|e| decoding_failed(Some(&mut self.symphony.0), e))?;
        utils::warn_detokenize_recoveries(&self.dispatch.request_id, 0, &self.stop_decoder);
        Ok(tail_text(tail))
    }

    async fn read_complete(
        &mut self,
        complete: &ProtoGenerateComplete,
    ) -> Result<(), utils::StreamFailure> {
        let flushed = self.finish_decoding()?;
        self.prompt_tokens = complete.prompt_tokens();
        self.saw_complete = true;
        self.completion_tokens.record_complete(complete);
        self.engine_thinking_tokens = complete.reasoning_tokens();
        self.cached_tokens = complete.cached_tokens();
        if self.stop_decoder.is_stopped() {
            self.note_local_stop(None, Some(complete));
        }
        if !self.stopped {
            self.finish_reason_str = complete.finish_reason().to_string();
            self.matched_stop = complete.matched_stop_json();
        }
        let (reader, machine) = &mut self.symphony;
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
        Ok(())
    }

    async fn read_end(&mut self) -> Result<(), utils::StreamFailure> {
        if self.symphony.0.ended() {
            return Ok(());
        }
        let flushed = self.finish_decoding()?;
        if self.stop_decoder.is_stopped() {
            self.note_local_stop(None, None);
        }
        let (reader, machine) = &mut self.symphony;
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
        Ok(())
    }

    async fn send_message_delta(&mut self) -> Result<(), utils::StreamFailure> {
        // The engines report the request's budget and the model's window
        // alike as `length`; the spec tells them apart from the counts.
        let truncation = self
            .spec
            .length_stop_reason(self.prompt_tokens, self.completion_tokens.total());
        let stop_reason = if self.finish_reason_str == "length" {
            Some(truncation.clone())
        } else if self.finish_reason_str == "tool_calls" {
            Some(messages::StopReason::ToolUse)
        } else if self.matched_stop.as_ref().is_some_and(Value::is_string) {
            // A stop sequence of the request's (the matched string) is `stop_sequence`; the
            // engine's own stop token ends the turn.
            Some(messages::StopReason::StopSequence)
        } else {
            Some(messages::StopReason::EndTurn)
        };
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

    async fn send_message_stop(&mut self) -> Result<(), utils::StreamFailure> {
        StreamingProcessor::write_messages_event(
            self.tx,
            &mut self.sse_buffer,
            &MessageStreamEvent::MessageStop,
        )
        .await?;
        Ok(())
    }

    async fn settle_and_record(
        self,
        reservation: Option<Arc<SharedReservationHandle>>,
        client_left: bool,
    ) {
        let whole = self.saw_complete || self.closed_by_stop;
        if let Some(handle) = reservation {
            if whole {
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
        let stream_base = self.start_time;
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: whole.then_some(&self.dispatch.request_id),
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
            selection: self.dispatch.selection,
        });
    }
}

#[cfg(test)]
use crate::routers::common::sse::sse_channel;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/regular/streaming/tests/mod.rs"]
pub(crate) mod tests;

#[cfg(any(test, feature = "test-util"))]
pub(crate) mod bench;

#[cfg(any(test, feature = "test-util"))]
pub(crate) mod character_tokenizer;
