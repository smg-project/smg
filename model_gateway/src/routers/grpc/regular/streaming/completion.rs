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

pub(super) enum CompletionStreamUnit {
    Single {
        stream: ProtoStream,
        dispatch_start: Instant,
    },
    PrefillDecode {
        prefill: ProtoStream,
        decode: Box<ProtoStream>,
        prefill_guards: Vec<Option<PrefillLoadGuard>>,
        pd_timing: context::PdTiming,
    },
}

impl CompletionStreamUnit {
    pub(super) fn generation_start(&self) -> Instant {
        match self {
            Self::Single { dispatch_start, .. } => *dispatch_start,
            Self::PrefillDecode { pd_timing, .. } => pd_timing.prefill_start,
        }
    }
}

pub(super) struct CompletionStreamOutcome {
    pub(super) prompt_tokens: u32,
    pub(super) cached_tokens: u32,
    pub(super) reasoning_tokens: u32,
    pub(super) spec_accepted_tokens: u32,
    pub(super) spec_draft_tokens: Option<u32>,
    pub(super) completion_tokens: u32,
    pub(super) first_token_time: Option<Instant>,
    /// Whether every expected `n>1` choice closed by its `Complete` or its local stop; a clean EOF
    /// partway through leaves it `false`, so partial usage is never taken as full.
    pub(super) saw_complete: bool,
}

pub(super) struct CompletionStream<'a> {
    dispatch: &'a context::DispatchMetadata,
    tokenizer: Arc<dyn Tokenizer>,
    stop_rules: StopRules,
    skip_special_tokens: bool,
    spec: &'a CompletionResponseSpec,
    prompt_text: &'a str,
    index_offset: u32,
    tx: &'a SseSender,
    pd_timing: Option<context::PdTiming>,
    backend_type: &'static str,

    first_token_time: Option<Instant>,
    first_token_out: bool,
    first_frame: BodysFirstFrame<'a>,

    choices: Vec<ChoiceState>,
    /// Every choice closed while the engine streamed past a stop: the loop stopped polling,
    /// and the driver aborts it instead of marking it completed ([`Self::release_engine`]).
    engine_outlived: bool,
    tail_tokens: u64,

    frame: CompletionChunkFrame,
    sse_buffer: BytesMut,

    /// For n>1 every index shares the prompt: the max across Complete messages, not the sum.
    total_prompt: u32,
    total_cached: u32,
    total_completion: CompletionTokenTracker,
}

#[derive(Default)]
struct ChoiceState {
    stop_decoder: Option<StopSequenceDecoder>,
    started: bool,
    text_offset: u32,
    /// The local stop decoder fired. By design "stop" is emitted even if the backend's
    /// eventual Complete carries "length"; later engine output for the choice is ignored.
    stopped: bool,
    completed: bool,
    tailed: bool,
    reasoning_tokens: u32,
    spec_accepted: u32,
    spec_drafted: u32,
}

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

    pub(super) async fn read_engine(
        &mut self,
        grpc_stream: &mut ProtoStream,
    ) -> Result<(), utils::StreamFailure> {
        loop {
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
                    self.frame_leaves();
                    StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
                    return Err(utils::StreamFailure::upstream(
                        e,
                        self.total_completion.delivered(),
                    ));
                }
            };

            let response = gen_response.into_response();
            let read = match &response {
                ProtoResponseVariant::Chunk(chunk) => self.read_chunk(chunk).await,
                ProtoResponseVariant::Complete(complete) => self.read_complete(complete).await,
                ProtoResponseVariant::None => continue,
            };
            if let Err(failure) = read {
                self.frame_leaves();
                StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
                return Err(failure);
            }
            if self.engine_outlived_now() {
                self.engine_outlived = true;
                break;
            }
        }
        self.frame_leaves();
        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
        Ok(())
    }

    /// Call before every flush even when the answer is unused: this unit's first frame of any kind
    /// claims the body's first.
    fn frame_leaves(&mut self) -> bool {
        !self.first_token_out && !self.sse_buffer.is_empty() && self.first_frame.leaves()
    }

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

        // A chunk after the local stop is tail generated for nobody: counted, not read. The unit is
        // aborted only once every choice has closed.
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
            // The counts of the chunk the stop matched in are the choice's counts (the engine
            // counts a stopped request through that step too); tokens past it are never the
            // client's usage.
            self.total_prompt = self.total_prompt.max(chunk.prompt_tokens());
            self.total_cached = self.total_cached.max(chunk.cached_tokens());
            choice.reasoning_tokens = chunk.reasoning_tokens();
            // The tracker keys by the engine's choice index; `index` is the client's.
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

    async fn read_complete(
        &mut self,
        complete: &ProtoGenerateComplete,
    ) -> Result<(), utils::StreamFailure> {
        let index = self.index_offset + complete.index();
        let choice = utils::choice_mut(&mut self.choices, complete.index())?;
        choice.completed = true;
        choice.spec_accepted = complete.spec_accepted_tokens();
        choice.spec_drafted = complete.spec_draft_tokens();
        // A Complete after a tail only supplies the counts the stop could not know; the choice
        // closed at its stop with that step's counts.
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

        // Echo here when Complete arrives with no preceding chunk (e.g. max_tokens=0).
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

    pub(super) async fn finish_open_choices(&mut self) -> Result<(), utils::StreamFailure> {
        for (at, choice) in self.choices.iter_mut().enumerate() {
            if choice.completed || choice.stopped {
                continue;
            }
            let Some(decoder) = choice.stop_decoder.as_mut() else {
                continue;
            };
            let index = self.index_offset + at as u32;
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
        self.frame_leaves();
        StreamingProcessor::flush_chunks(self.tx, &mut self.sse_buffer).await?;
        Ok(())
    }

    fn closed_choices(&self) -> u32 {
        self.choices
            .iter()
            .filter(|choice| choice.completed || choice.stopped)
            .count() as u32
    }

    /// A stopped choice with no chunk past its stop is waited for: an engine that saw the stop
    /// sends its Complete next.
    fn engine_outlived_now(&self) -> bool {
        let mut tailed = false;
        for choice in &self.choices {
            if choice.stopped && !choice.completed {
                tailed |= choice.tailed;
            }
        }
        tailed && self.closed_choices() >= self.spec.choices_per_prompt
    }

    /// Dropping the stream un-marked is the client-disconnect abort path, so the slot returns to
    /// the engine's batch instead of running to `max_tokens`; a stream that ended on its own is
    /// marked completed.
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

/// A first-token frame's hand-off yields once if it claimed the body's first frame and twice if
/// not; otherwise the frame reaches the connection behind the burst read after it.
struct BodysFirstFrame<'a> {
    shared: Option<&'a AtomicBool>,
    frame_out: bool,
}

impl BodysFirstFrame<'_> {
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

/// An empty buffer means the writer sent the full buffer itself, so the packed read's flush will
/// not pay the first token's hand-off; it is paid here.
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
