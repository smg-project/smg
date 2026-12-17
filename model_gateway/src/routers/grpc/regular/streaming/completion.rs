//! The `/v1/completions` stream state machine: one engine stream's choices read to their stops,
//! every chunk written through the shared frame, the totals handed back to the processor for the
//! usage chunk and the metrics record. The processor's completion entry points in `streaming.rs`
//! drive it.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use bytes::BytesMut;
use llm_tokenizer::{
    stop::{SequenceDecoderOutput, StopRules, StopSequenceDecoder},
    traits::Tokenizer,
};
use openai_protocol::{
    common::{LogProbs, StringOrArray},
    completion::CompletionStreamChoice,
};

use super::{CompletionChunkFrame, StreamingProcessor};
use crate::{
    observability::metrics::{metrics_labels, LocalStopAbort, Metrics},
    routers::{
        common::{prefill_admission::PrefillLoadGuard, sse::SseSender},
        grpc::{
            common::response_formatting::{known_spec_drafted, CompletionTokenTracker},
            context,
            proto_wrapper::{
                ProtoGenerateComplete, ProtoGenerateStreamChunk, ProtoResponseVariant, ProtoStream,
            },
            spec::CompletionResponseSpec,
            utils,
        },
    },
};

/// One backend stream of a `/v1/completions` request. Batched requests fan
/// out into several, each remapped by a prompt-major choice-index offset.
pub(super) enum CompletionStreamUnit {
    Single {
        stream: ProtoStream,
        dispatch_start: Instant,
    },
    PrefillDecode {
        prefill: ProtoStream,
        decode: Box<ProtoStream>,
        prefill_guards: Vec<Option<PrefillLoadGuard>>,
        /// PD timing context, for PD TTFT (prefill start to first decode token).
        pd_timing: context::PdTiming,
    },
}

impl CompletionStreamUnit {
    /// The dispatch instant both TTFT and generation duration start from.
    pub(super) fn generation_start(&self) -> Instant {
        match self {
            Self::Single { dispatch_start, .. } => *dispatch_start,
            Self::PrefillDecode { pd_timing, .. } => pd_timing.prefill_start,
        }
    }
}

/// Per-stream token and timing totals the coordinator aggregates into the single usage chunk
/// and metrics record.
pub(super) struct CompletionStreamOutcome {
    pub(super) prompt_tokens: u32,
    pub(super) cached_tokens: u32,
    pub(super) reasoning_tokens: u32,
    pub(super) spec_accepted_tokens: u32,
    pub(super) spec_draft_tokens: Option<u32>,
    pub(super) completion_tokens: u32,
    pub(super) first_token_time: Option<Instant>,
    /// Whether *every* expected `n>1` choice in this unit closed, by its `Complete` message
    /// (the only source of authoritative usage) or its local stop. A clean EOF partway through
    /// leaves it `false`, so a partial result is never taken for full usage.
    pub(super) saw_complete: bool,
}

/// One completion stream unit read off the engine: one prompt of a possibly batched request,
/// its choices at `index_offset` and up. Holds the per-choice decoders and flags, the frame
/// and buffer chunks leave through, and the totals for the usage chunk and metrics record.
/// `StreamingProcessor::process_completion_streaming_chunks` runs its phases in order.
pub(super) struct CompletionStream<'a> {
    /// Dispatch metadata, for consistent response fields.
    dispatch: &'a context::DispatchMetadata,
    tokenizer: Arc<dyn Tokenizer>,
    /// The request's stop rules, built once; each choice's decoder copies them.
    stop_rules: StopRules,
    skip_special_tokens: bool,
    spec: &'a CompletionResponseSpec,
    prompt_text: &'a str,
    index_offset: u32,
    tx: &'a SseSender,
    pd_timing: Option<context::PdTiming>,
    /// The processor's backend label, for the PD first-token pair and the local-stop abort
    /// record.
    backend_type: &'static str,

    first_token_time: Option<Instant>,
    /// Whether the frame carrying the first token has left; until then the read flushes
    /// before every poll ([`StreamingProcessor::next_packed`]).
    first_token_out: bool,
    /// The body's first frame as this unit sees it; the hand-off yield rule is on
    /// [`BodysFirstFrame`].
    first_frame: BodysFirstFrame<'a>,

    /// The per-choice state, one entry per choice the request expects
    /// (`spec.choices_per_prompt`), at the engine's index.
    choices: Vec<ChoiceState>,
    /// Every choice closed while the engine streamed past a stop: the loop stopped polling,
    /// and the driver aborts it instead of marking it completed ([`Self::release_engine`]).
    engine_outlived: bool,
    /// Tokens the engine streamed for choices after their local stop, read
    /// before the abort: the tail generated for nobody.
    tail_tokens: u64,

    /// The bytes around a chunk's choice are the same for every chunk and serialized once;
    /// per chunk only its choice goes into `sse_buffer`, whose written bytes are split off.
    frame: CompletionChunkFrame,
    sse_buffer: BytesMut,

    /// For n>1, each index shares the same prompt: the max across Complete messages, not
    /// the sum (the prompt is tokenized once, not per choice).
    total_prompt: u32,
    total_cached: u32,
    total_completion: CompletionTokenTracker,
}

/// One choice of the unit: its decoder, made on its first chunk, and the
/// flags and counts the loop keeps for it.
#[derive(Default)]
struct ChoiceState {
    stop_decoder: Option<StopSequenceDecoder>,
    /// The choice's first output went out (the echo goes in front of it).
    started: bool,
    /// Characters so far, where the next chunk's logprobs offsets start (the echoed prompt's
    /// first); read only when the request asked for logprobs.
    text_offset: u32,
    /// The local stop decoder fired. By design "stop" is emitted even if the backend's
    /// eventual Complete carries "length"; later engine output for the choice is ignored.
    stopped: bool,
    /// The engine's `Complete` came. A choice closes by its Complete or its local stop (usage
    /// settled in `read_chunk`); the completeness gate counts the closed choices.
    completed: bool,
    /// A chunk came after the stop, so the engine cannot see this stop (one that did ends the
    /// choice on that step and sends its Complete next).
    tailed: bool,
    reasoning_tokens: u32,
    spec_accepted: u32,
    spec_drafted: u32,
}

/// A completion chunk's choice: `text` at `index`, with its finish reason.
fn completion_choice(
    index: u32,
    text: String,
    finish_reason: Option<String>,
) -> CompletionStreamChoice {
    CompletionStreamChoice {
        text,
        index,
        logprobs: None,
        finish_reason,
    }
}

/// The chunk's logprobs when the request asked for them: positions in the legacy shape,
/// offsets continuing `text_offset` (the choice's characters so far). `None` when the message
/// scored no position (a wire may send it empty), so a chunk without text goes out only with
/// a position to carry.
fn chunk_logprobs(
    spec: &CompletionResponseSpec,
    tokenizer: &Arc<dyn Tokenizer>,
    text_offset: &mut u32,
    chunk: &ProtoGenerateStreamChunk,
) -> Option<LogProbs> {
    let top_logprobs = spec.logprobs?;
    let proto_logprobs = chunk.output_logprobs()?;
    Some(utils::convert_proto_to_completion_logprobs(
        proto_logprobs,
        tokenizer,
        top_logprobs,
        text_offset,
    ))
    .filter(|logprobs| !logprobs.tokens.is_empty())
}

impl<'a> CompletionStream<'a> {
    /// Opens the unit with empty per-choice state and totals. `pd_timing` is `Some` only in
    /// PD mode.
    #[expect(clippy::too_many_arguments)]
    pub(super) fn open(
        dispatch: &'a context::DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        stop_params: (Option<StringOrArray>, Option<Vec<u32>>, bool, bool, bool),
        spec: &'a CompletionResponseSpec,
        prompt_text: &'a str,
        index_offset: u32,
        tx: &'a SseSender,
        pd_timing: Option<context::PdTiming>,
        backend_type: &'static str,
        first_frame: Option<&'a AtomicBool>,
    ) -> Self {
        let frame = CompletionChunkFrame::new(
            &dispatch.request_id,
            &dispatch.model,
            dispatch.created,
            dispatch.weight_version.as_deref(),
            spec.include_usage,
        );
        // Every choice's logprobs offsets start after the echoed prompt, counted only when
        // logprobs and echo are both set.
        let text_offset = match spec.logprobs {
            Some(_) if spec.echo => u32::try_from(prompt_text.chars().count()).unwrap_or(u32::MAX),
            _ => 0,
        };
        let (stop, stop_token_ids, skip_special_tokens, no_stop_trim, ignore_eos) = stop_params;
        let stop_rules = utils::stop_rules(
            &tokenizer,
            stop.as_ref(),
            stop_token_ids.as_ref(),
            no_stop_trim,
            ignore_eos,
        );
        Self {
            dispatch,
            tokenizer,
            stop_rules,
            skip_special_tokens,
            spec,
            prompt_text,
            index_offset,
            tx,
            pd_timing,
            backend_type,
            first_token_time: None,
            choices: (0..spec.choices_per_prompt)
                .map(|_| ChoiceState {
                    text_offset,
                    ..Default::default()
                })
                .collect(),
            first_token_out: false,
            first_frame: BodysFirstFrame {
                shared: first_frame,
                frame_out: false,
            },
            engine_outlived: false,
            tail_tokens: 0,
            frame,
            sse_buffer: BytesMut::with_capacity(4096),
            total_prompt: 0,
            total_cached: 0,
            total_completion: CompletionTokenTracker::new(),
        }
    }

    /// The loop over the engine's messages: each is processed as it arrives and its chunks
    /// are written into the unit's buffer. The chunks of the messages ready at one poll leave
    /// as one frame, the first token's alone (the packed read, as the chat loop's). The first
    /// token's frame pays its hand-off yield as set out on [`BodysFirstFrame`]; one the chunk
    /// writer sent itself pays it there ([`after_write`]). A failure inside a message's
    /// processing returns after the chunks written ahead of it have left, as an upstream
    /// failure does.
    pub(super) async fn read_engine(
        &mut self,
        grpc_stream: &mut ProtoStream,
    ) -> Result<(), utils::StreamFailure> {
        loop {
            // Until the first token's frame is out, the packed read flushes before the poll.
            // When that is this unit's first frame, the flush decides whether it is the body's
            // first (a finish with no token ahead of it claims it as a first-token frame does).
            let first_frame_is_first_token = self.frame_leaves();
            let next = StreamingProcessor::next_packed(
                grpc_stream,
                self.tx,
                &mut self.sse_buffer,
                &mut self.first_token_out,
                self.first_token_time.is_some(),
                first_frame_is_first_token,
            )
            .await?;
            let Some(response) = next else {
                if grpc_stream.client_left() {
                    // A departed client ends the read before held-back text is flushed to
                    // the closed sender.
                    return Ok(());
                }
                break;
            };
            let gen_response = match response {
                Ok(response) => response,
                Err(e) => {
                    // Output produced before the failure still goes out (a first frame of
                    // any kind claims the body's first).
                    self.frame_leaves();
                    StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
                    return Err(utils::StreamFailure::upstream(
                        e,
                        self.total_completion.delivered(),
                    ));
                }
            };

            // The variant stays here; the readers borrow it.
            let response = gen_response.into_response();
            let read = match &response {
                ProtoResponseVariant::Chunk(chunk) => self.read_chunk(chunk).await,
                ProtoResponseVariant::Complete(complete) => self.read_complete(complete).await,
                ProtoResponseVariant::None => continue,
            };
            if let Err(failure) = read {
                // Chunks written since the last flush still go out ahead of the failure's
                // event, as for an upstream failure.
                self.frame_leaves();
                StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
                return Err(failure);
            }
            // An engine that outlived the unit (every choice closed, a locally stopped one
            // streaming on past its stop) is not polled again; the driver aborts it.
            if self.engine_outlived_now() {
                self.engine_outlived = true;
                break;
            }
        }
        self.frame_leaves();
        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
        Ok(())
    }

    /// For when a flush is due (before a poll, on failure, at the read's end, at the finish of
    /// the open choices): whether the frame about to leave is the body's first
    /// ([`BodysFirstFrame::leaves`]). False when the buffer is empty and after this unit's
    /// first frame.
    fn frame_leaves(&mut self) -> bool {
        !self.first_token_out && !self.sse_buffer.is_empty() && self.first_frame.leaves()
    }

    /// An engine chunk, read through the choice's stop decoder (made on its first chunk); the
    /// prompt is echoed before the first text when `echo` is set, and a local stop writes the
    /// suffix and the "stop" finish. A chunk for a choice past the ones the request expects is
    /// a decoding failure.
    async fn read_chunk(
        &mut self,
        chunk: &ProtoGenerateStreamChunk,
    ) -> Result<(), utils::StreamFailure> {
        if self.first_token_time.is_none() {
            self.first_token_time = Some(Instant::now());
            if let Some(timing) = &self.pd_timing {
                timing.record_first_decode_token(self.backend_type, &self.dispatch.model);
            }
        }

        let index = self.index_offset + chunk.index();
        let choice = utils::choice_mut(&mut self.choices, chunk.index())?;

        // A chunk after the choice's local stop is tail generated for nobody (an engine that
        // saw the stop sends its Complete instead): counted, not read. The unit is aborted
        // once every choice has closed; until then another choice may still be streaming.
        if choice.stopped {
            self.tail_tokens += chunk.token_ids().len() as u64;
            choice.tailed = true;
            return Ok(());
        }

        self.total_completion.record_chunk(chunk);

        let stop_decoder = choice.stop_decoder.get_or_insert_with(|| {
            StopSequenceDecoder::with_rules(
                self.tokenizer.clone(),
                self.stop_rules.clone(),
                self.skip_special_tokens,
            )
        });

        let (mut text, stopped) =
            StreamingProcessor::process_chunk_tokens(stop_decoder, chunk.token_ids())?;

        if !choice.started {
            if self.spec.echo {
                text.insert_str(0, self.prompt_text);
            }
            choice.started = true;
        }

        // Logprobs, when asked for, go out even for a chunk whose tokens made no text yet.
        let logprobs = chunk_logprobs(self.spec, &self.tokenizer, &mut choice.text_offset, chunk);
        if !text.is_empty() || logprobs.is_some() {
            StreamingProcessor::write_completion_chunk(
                self.tx,
                &mut self.sse_buffer,
                &self.frame,
                &CompletionStreamChoice {
                    text,
                    index,
                    logprobs,
                    finish_reason: None,
                },
            )
            .await?;
            after_write(
                &self.sse_buffer,
                &mut self.first_frame,
                self.first_token_time,
                &mut self.first_token_out,
            )
            .await;
        }

        if stopped {
            choice.stopped = true;
            // The choice closes here, as its Complete would close it: the counts of the chunk
            // the stop matched in are its counts (the engine's own server counts a stopped
            // request through that step too), and the tracker settles what the stream had
            // reached. What the engine generates past this step is tail the abort cuts, never
            // the client's usage.
            self.total_prompt = self.total_prompt.max(chunk.prompt_tokens());
            self.total_cached = self.total_cached.max(chunk.cached_tokens());
            choice.reasoning_tokens = chunk.reasoning_tokens();
            // The tracker keys by the engine's choice index, as its chunks and Completes do;
            // `index` is the client's.
            self.total_completion.record_local_stop(chunk.index(), None);

            if let Some(sfx) = self.spec.suffix.as_deref() {
                StreamingProcessor::write_completion_chunk(
                    self.tx,
                    &mut self.sse_buffer,
                    &self.frame,
                    &completion_choice(index, sfx.to_string(), None),
                )
                .await?;
                after_write(
                    &self.sse_buffer,
                    &mut self.first_frame,
                    self.first_token_time,
                    &mut self.first_token_out,
                )
                .await;
            }

            StreamingProcessor::write_completion_chunk(
                self.tx,
                &mut self.sse_buffer,
                &self.frame,
                &completion_choice(index, String::new(), Some("stop".to_string())),
            )
            .await?;
            after_write(
                &self.sse_buffer,
                &mut self.first_frame,
                self.first_token_time,
                &mut self.first_token_out,
            )
            .await;
        }
        Ok(())
    }

    /// The engine's `Complete` for a choice: its counts into the totals (only its speculative
    /// counts for a choice the engine streamed past its local stop). Unless a local stop
    /// closed the choice already: the echo if no chunk carried it, the decoder's tail, the
    /// suffix and the finish chunk.
    async fn read_complete(
        &mut self,
        complete: &ProtoGenerateComplete,
    ) -> Result<(), utils::StreamFailure> {
        let index = self.index_offset + complete.index();
        let choice = utils::choice_mut(&mut self.choices, complete.index())?;
        choice.completed = true;
        choice.spec_accepted = complete.spec_accepted_tokens();
        choice.spec_drafted = complete.spec_draft_tokens();
        // A Complete after a tail (another choice kept the stream open) ends the tail: the
        // choice closed at its stop with that step's counts, and only the counts the stop
        // could not know are taken from it.
        if choice.tailed {
            return Ok(());
        }
        self.total_prompt = self.total_prompt.max(complete.prompt_tokens());
        self.total_cached = self.total_cached.max(complete.cached_tokens());
        choice.reasoning_tokens = complete.reasoning_tokens();
        self.total_completion.record_complete(complete);

        if choice.stopped {
            return Ok(());
        }

        // Echo here when Complete arrives with no preceding chunk (e.g. max_tokens=0); the
        // chunk arm otherwise prepends the prompt to the first text.
        if !choice.started && self.spec.echo && !self.prompt_text.is_empty() {
            StreamingProcessor::write_completion_chunk(
                self.tx,
                &mut self.sse_buffer,
                &self.frame,
                &completion_choice(index, self.prompt_text.to_string(), None),
            )
            .await?;
            after_write(
                &self.sse_buffer,
                &mut self.first_frame,
                self.first_token_time,
                &mut self.first_token_out,
            )
            .await;
            choice.started = true;
        }

        if let Some(decoder) = choice.stop_decoder.as_mut() {
            let tail = decoder.finish().map_err(|e| e.to_string())?;
            utils::warn_detokenize_recoveries(&self.dispatch.request_id, index, decoder);
            if decoder.is_stopped() {
                choice.stopped = true;
            }
            if let SequenceDecoderOutput::Text(text)
            | SequenceDecoderOutput::StoppedWithText(text) = tail
            {
                if !text.is_empty() {
                    StreamingProcessor::write_completion_chunk(
                        self.tx,
                        &mut self.sse_buffer,
                        &self.frame,
                        &completion_choice(index, text, None),
                    )
                    .await?;
                    after_write(
                        &self.sse_buffer,
                        &mut self.first_frame,
                        self.first_token_time,
                        &mut self.first_token_out,
                    )
                    .await;
                }
            }
        }

        if let Some(sfx) = self.spec.suffix.as_deref() {
            StreamingProcessor::write_completion_chunk(
                self.tx,
                &mut self.sse_buffer,
                &self.frame,
                &completion_choice(index, sfx.to_string(), None),
            )
            .await?;
            after_write(
                &self.sse_buffer,
                &mut self.first_frame,
                self.first_token_time,
                &mut self.first_token_out,
            )
            .await;
        }

        let finish_reason =
            utils::completion_finish_reason(choice.stopped, complete.finish_reason()).to_string();

        StreamingProcessor::write_completion_chunk(
            self.tx,
            &mut self.sse_buffer,
            &self.frame,
            &completion_choice(index, String::new(), Some(finish_reason)),
        )
        .await?;
        after_write(
            &self.sse_buffer,
            &mut self.first_frame,
            self.first_token_time,
            &mut self.first_token_out,
        )
        .await;
        Ok(())
    }

    /// After the engine's end: pending text and locally matched stops of the choices no
    /// `Complete` closed go out, in choice order, without inventing engine usage. A local stop
    /// still honors the requested suffix.
    pub(super) async fn finish_open_choices(&mut self) -> Result<(), utils::StreamFailure> {
        for (at, choice) in self.choices.iter_mut().enumerate() {
            if choice.completed || choice.stopped {
                continue;
            }
            let Some(decoder) = choice.stop_decoder.as_mut() else {
                continue;
            };
            let index = self.index_offset + at as u32;
            // As at the read's two failure exits: an earlier choice's tail already in the
            // buffer reaches the client ahead of this failure.
            let tail = match decoder.finish() {
                Ok(tail) => tail,
                Err(failure) => {
                    self.frame_leaves();
                    StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
                    return Err(failure.to_string().into());
                }
            };
            utils::warn_detokenize_recoveries(&self.dispatch.request_id, index, decoder);
            let stopped = decoder.is_stopped();
            let mut text = match tail {
                SequenceDecoderOutput::Text(text)
                | SequenceDecoderOutput::StoppedWithText(text) => text,
                _ => String::new(),
            };
            if stopped {
                if let Some(sfx) = self.spec.suffix.as_deref() {
                    text.push_str(sfx);
                }
            }
            if text.is_empty() && !stopped {
                continue;
            }
            StreamingProcessor::write_completion_chunk(
                self.tx,
                &mut self.sse_buffer,
                &self.frame,
                &completion_choice(index, text, stopped.then(|| "stop".to_string())),
            )
            .await?;
            after_write(
                &self.sse_buffer,
                &mut self.first_frame,
                self.first_token_time,
                &mut self.first_token_out,
            )
            .await;
        }
        // The finish of the open choices is written after the read's end flush, so it leaves
        // as its own frame.
        self.frame_leaves();
        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
        Ok(())
    }

    /// Choices closed by their Complete or by their local stop.
    fn closed_choices(&self) -> u32 {
        self.choices
            .iter()
            .filter(|choice| choice.completed || choice.stopped)
            .count() as u32
    }

    /// Whether the engine has outlived the unit: every expected choice is closed while a
    /// stopped choice without its Complete has streamed a chunk past its stop (a tail nobody
    /// receives). A stopped choice with no chunk past its stop is waited for: an engine that
    /// saw the stop sends its Complete next, so nothing is aborted.
    fn engine_outlived_now(&self) -> bool {
        let mut tailed = false;
        for choice in &self.choices {
            if choice.stopped && !choice.completed {
                tailed |= choice.tailed;
            }
        }
        tailed && self.closed_choices() >= self.spec.choices_per_prompt
    }

    /// Releases the engine stream before the unit's open choices are finished. An engine the
    /// gateway's own stop outlived is aborted: dropping the stream un-marked is the abort path
    /// of a client disconnect, so the slot returns to the engine's batch within a step instead
    /// of running to `max_tokens` for nobody. Its end states this reader's three counts
    /// ([`ProtoStream::abort_past_stop`]). An engine that ended on its own is marked completed,
    /// so its drop sends no abort.
    pub(super) fn release_engine(&self, mut grpc_stream: ProtoStream) {
        if !self.engine_outlived {
            grpc_stream.mark_completed();
            return;
        }
        Metrics::record_local_stop_abort(LocalStopAbort {
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: self.backend_type,
            model_id: &self.dispatch.model,
            endpoint: metrics_labels::ENDPOINT_COMPLETIONS,
            tail_tokens: self.tail_tokens,
        });
        grpc_stream.abort_past_stop(|| {
            let completion = self.total_completion.total();
            (self.total_prompt, completion, self.total_cached)
        });
    }

    /// The unit's totals for the coordinator; `saw_complete` says whether they are full usage.
    pub(super) fn outcome(self) -> CompletionStreamOutcome {
        let expected_choices = self.spec.choices_per_prompt;
        let saw_complete = self.closed_choices() >= expected_choices;
        CompletionStreamOutcome {
            prompt_tokens: self.total_prompt,
            cached_tokens: self.total_cached,
            reasoning_tokens: self.choices.iter().map(|c| c.reasoning_tokens).sum(),
            spec_accepted_tokens: self.choices.iter().map(|c| c.spec_accepted).sum(),
            spec_draft_tokens: known_spec_drafted(
                self.choices
                    .iter()
                    .map(|c| (c.spec_accepted, c.spec_drafted)),
            ),
            completion_tokens: self.total_completion.total(),
            first_token_time: self.first_token_time,
            saw_complete,
        }
    }
}

/// The body's first frame, as the units of one request see it. The first unit to send a frame
/// of any kind (a first token's, a finish with no token ahead of it, the chunk writer's own
/// send of a full buffer) claims it.
///
/// A first-token frame's hand-off yields once if it claimed the body's first frame (the body's
/// own yield after that frame makes two), and twice if it did not (as the Messages stream's);
/// otherwise the frame would reach the connection behind the burst read after it.
struct BodysFirstFrame<'a> {
    /// The flag shared by the units of one batched request (`None`: this
    /// unit is the body's only one).
    shared: Option<&'a AtomicBool>,
    /// Whether a frame of this unit has left.
    frame_out: bool,
}

impl BodysFirstFrame<'_> {
    /// A frame of this unit leaves or has just left. The first call claims the body's first
    /// frame and answers whether this unit's frame is it; every later call answers false.
    /// Relaxed ordering is enough: the claim publishes nothing else.
    fn leaves(&mut self) -> bool {
        if self.frame_out {
            return false;
        }
        self.frame_out = true;
        self.shared
            .is_none_or(|shared| !shared.swap(true, Ordering::Relaxed))
    }
}

/// After a chunk write ([`StreamingProcessor::write_completion_chunk`]): an empty buffer means
/// the writer sent the full buffer itself (a first chunk past the flush size, the echo of a
/// long prompt before the first token), so a frame of the unit has gone and may claim the
/// body's first frame. If it carried the first token, the packed read's flush will not pay
/// its hand-off (the buffer is empty at the next poll), so it is paid here, as
/// [`StreamingProcessor::next_packed`] pays it.
async fn after_write(
    buffer: &BytesMut,
    first_frame: &mut BodysFirstFrame<'_>,
    first_token_time: Option<Instant>,
    first_token_out: &mut bool,
) {
    if !buffer.is_empty() {
        return;
    }
    let bodys_first = first_frame.leaves();
    if first_token_time.is_none() || *first_token_out {
        return;
    }
    *first_token_out = true;
    tokio::task::yield_now().await;
    if !bodys_first {
        tokio::task::yield_now().await;
    }
}
