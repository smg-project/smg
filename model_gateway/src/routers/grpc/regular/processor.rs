use std::{cell::Cell, sync::Arc, time::Instant};

use futures::future::try_join_all;
use llm_tokenizer::{
    stop::{SequenceDecoderOutput, StopSequenceDecoder},
    traits::Tokenizer,
};
use openai_protocol::{
    chat::{ChatChoice, ChatCompletionResponse},
    completion::{CompletionChoice, CompletionResponse},
    generate::{GenerateMetaInfo, GenerateResponse},
    messages::{self, Message},
};
use symphony::{adapt, Events};
use tracing::{error, warn};

use crate::{
    observability::metrics::{metrics_labels, Metrics, StreamingMetricsParams},
    routers::{
        common::retry::mark_non_retryable,
        error,
        grpc::{
            common::{response_collection, response_formatting},
            context::{self, DispatchMetadata, ExecutionResult},
            proto_wrapper::ProtoGenerateComplete,
            regular::symphony::{
                engine_finish, finished,
                telemetry::{self, Who},
                Assignment, Delta, Reader, SymphonyError,
            },
            spec::{
                ChatResponseSpec, CompletionResponseSpec, GenerateResponseSpec,
                MessagesResponseSpec,
            },
            utils::{
                self,
                isolation::{isolated, Panicked, READER_PANICKED_CODE},
            },
        },
    },
};

tokio::task_local! {
    pub(in crate::routers::grpc) static SCORE_LAYOUT: Cell<RankLayout>;
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::routers::grpc) enum RankLayout {
    #[default]
    Ranked,
    LegacyVllm,
}

#[derive(Clone)]
pub(crate) struct ResponseProcessor {
    backend_type: &'static str,
}

impl ResponseProcessor {
    pub fn new() -> Self {
        Self {
            backend_type: metrics_labels::BACKEND_REGULAR,
        }
    }

    /// The processor with its records labeled `backend_type`.
    pub fn with_backend(mut self, backend_type: &'static str) -> Self {
        self.backend_type = backend_type;
        self
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) async fn process_single_choice(
        &self,
        request_id: &str,
        complete: &ProtoGenerateComplete,
        index: usize,
        original_request: &ChatResponseSpec,
        model: &str,
        tokenizer: &Arc<dyn Tokenizer>,
        stop_decoder: &mut StopSequenceDecoder,
    ) -> Result<(ChatChoice, u32), String> {
        let assignment = &original_request.symphony;
        stop_decoder.reset();
        let tools = original_request.tools.clone().unwrap_or_default();
        let mut delta = Delta::default();
        let mut flushed = Delta::default();
        let mut events = Events::new();
        let mut reader = Reader::new(assignment, tools, &mut events)?
            .first_call_only(original_request.first_tool_call_only);
        let stopped = reader
            .read_whole(stop_decoder, complete.output_ids(), &mut delta, &mut events)
            .await?;
        let tail = stop_decoder
            .finish()
            .map_err(|e| reader.failed(format!("Failed to finish token decoding: {e}")))?;
        utils::warn_detokenize_recoveries(request_id, index as u32, stop_decoder);
        if let SequenceDecoderOutput::Text(text) | SequenceDecoderOutput::StoppedWithText(text) =
            tail
        {
            reader.tail(text, &mut flushed, &mut events)?;
        }
        let reason = finish_after_local_stop(stopped || stop_decoder.is_stopped(), complete);
        let matched_stop = matched_stop_value(stop_decoder, complete);
        let who = Who {
            request_id,
            model,
            choice: index as u32,
        };
        reader.end(
            engine_finish(reason, matched_stop.as_ref()),
            who,
            &mut events,
        )?;
        let reasoning_tokens =
            finished(events.as_slice()).map_or(0, |finished| finished.reasoning_tokens);
        let mut choice = adapt::chat::message(index as u32, &events);
        choice.matched_stop = matched_stop;
        // The engine reports one logprob per generated token, including calls and reasoning.
        choice.logprobs = match complete.output_logprobs() {
            Some(scores) if SCORE_LAYOUT.try_get().is_ok() => {
                Self::output_text_logprobs(
                    request_id,
                    &events,
                    complete.output_ids(),
                    scores,
                    tokenizer,
                    stop_decoder.skip_special_tokens(),
                    original_request,
                )
                .await?
            }
            Some(proto_logprobs) => Some(
                utils::chat_logprobs_in_chunks(
                    proto_logprobs,
                    Some(utils::requested_alternatives(original_request.top_logprobs)),
                    utils::token_decoder(tokenizer),
                )
                .await,
            ),
            None => None,
        };
        Ok((choice, reasoning_tokens))
    }

    async fn read_messages_with_symphony(
        dispatch: &DispatchMetadata,
        assignment: &Assignment,
        complete: &ProtoGenerateComplete,
        request: &MessagesResponseSpec,
        stop_decoder: &mut StopSequenceDecoder,
    ) -> Result<Message, SymphonyError> {
        let mut delta = Delta::default();
        let mut flushed = Delta::default();
        let mut events = Events::new();
        let mut reader = Reader::new(assignment, Arc::clone(&request.chat_tools), &mut events)?
            .first_call_only(request.first_tool_call_only);
        stop_decoder.reset();
        let stopped = reader
            .read_whole(stop_decoder, complete.output_ids(), &mut delta, &mut events)
            .await?;
        let tail = stop_decoder
            .finish()
            .map_err(|e| reader.failed(format!("Failed to finish token decoding: {e}")))?;
        utils::warn_detokenize_recoveries(&dispatch.request_id, 0, stop_decoder);
        if let SequenceDecoderOutput::Text(text) | SequenceDecoderOutput::StoppedWithText(text) =
            tail
        {
            reader.tail(text, &mut flushed, &mut events)?;
        }
        let reason = finish_after_local_stop(stopped || stop_decoder.is_stopped(), complete);
        let matched_stop = matched_stop_value(stop_decoder, complete);
        let who = Who {
            request_id: &dispatch.request_id,
            model: &dispatch.model,
            choice: 0,
        };
        reader.end(
            engine_finish(reason, matched_stop.as_ref()),
            who,
            &mut events,
        )?;
        let mut output = adapt::messages::output(&events);
        // A call whose arguments no `input` value holds would leave as `{}` with no word, so the
        // message is refused, naming the call.
        if let Some(refused) = output.refused.first() {
            return Err(SymphonyError::InputRefused(format!(
                "the tool_use input of call {} ({}) cannot carry the arguments the model wrote: {}",
                refused.index, refused.name, refused.why
            )));
        }
        // Arguments that are a whole value of another kind (a double-encoded or
        // bare string, an array) become `{}` with a warning; Messages requires an object.
        object_inputs(&mut output.content, "read_messages_with_symphony");
        if !request.thinking_text_returned {
            utils::message_utils::omit_thinking_text(&mut output.content);
        }
        let stop_sequence = matched_stop_string(stop_decoder, complete);
        let stop_reason = match output.stop_reason {
            Some(messages::StopReason::EndTurn) if stop_sequence.is_some() => {
                Some(messages::StopReason::StopSequence)
            }
            Some(messages::StopReason::MaxTokens) => Some(
                request.length_stop_reason(complete.prompt_tokens(), complete.completion_tokens()),
            ),
            stop_reason => stop_reason,
        };
        let stop_sequence = stop_sequence
            .filter(|_| matches!(stop_reason, Some(messages::StopReason::StopSequence)));
        let thinking_requested = request.thinking_requested;
        let reasoning_tokens =
            finished(events.as_slice()).map_or(0, |finished| finished.reasoning_tokens);
        Ok(Message {
            id: dispatch.request_id.clone(),
            message_type: "message".to_string(),
            role: "assistant".to_string(),
            content: output.content,
            model: dispatch.model.clone(),
            stop_reason,
            stop_sequence,
            stop_details: None,
            usage: messages_usage_from_counts(
                complete.prompt_tokens(),
                complete.completion_tokens(),
                complete.cached_tokens(),
                thinking_requested.then_some(complete.reasoning_tokens().max(reasoning_tokens)),
            ),
            container: None,
        })
    }

    /// Collects every response of a non-streaming chat request and builds the chat completion with
    /// its token counts, or the error response to send.
    pub async fn process_non_streaming_chat_response(
        &self,
        execution_result: ExecutionResult,
        chat_request: ChatResponseSpec,
        dispatch: DispatchMetadata,
        tokenizer: Arc<dyn Tokenizer>,
        stop_decoder: &mut StopSequenceDecoder,
        request_logprobs: bool,
    ) -> Result<(ChatCompletionResponse, response_formatting::TokenCounts), axum::response::Response>
    {
        let started = generation_start(&execution_result);
        let model = &dispatch.model;
        if request_logprobs {
            let _ = SCORE_LAYOUT.try_with(|layout| {
                let unverified = match &execution_result {
                    ExecutionResult::Single { stream, .. } => stream.has_unverified_vllm_ranks(),
                    ExecutionResult::PrefillDecode { decode, .. } => {
                        decode.has_unverified_vllm_ranks()
                    }
                    _ => false,
                };
                layout.set(if unverified {
                    RankLayout::LegacyVllm
                } else {
                    RankLayout::Ranked
                });
            });
        }
        let all_responses =
            response_collection::collect_responses(execution_result, request_logprobs).await?;

        // A panic in a choice's reading is this request's 500, not the connection's end.
        let assignment = &chat_request.symphony;
        let mut choices = Vec::new();
        let mut parsed_reasoning_tokens = 0;
        for (index, complete) in all_responses.iter().enumerate() {
            let read = isolated(self.process_single_choice(
                &dispatch.request_id,
                complete,
                index,
                &chat_request,
                model,
                &tokenizer,
                stop_decoder,
            ))
            .await;
            match read {
                Ok(Ok((choice, reasoning_tokens))) => {
                    choices.push(choice);
                    parsed_reasoning_tokens += reasoning_tokens;
                }
                Ok(Err(e)) => {
                    return Err(error::internal_error(
                        "process_choice_failed",
                        format!("Failed to process choice {index}: {e}"),
                    ));
                }
                Err(panicked) => {
                    let panicked = panicked.read_by(Some(assignment.table()));
                    panicked.record(&dispatch.request_id, model);
                    return Err(reader_panicked(&panicked));
                }
            }
        }

        let counts = response_formatting::TokenCounts::of_collected(
            &all_responses,
            chat_request.expected_choices,
        );
        let usage = response_formatting::chat_usage(
            counts.usage(),
            Some(parsed_reasoning_tokens),
            chat_request.unbilled_prompt_tokens,
            chat_request.image_tokens,
        );

        let response = ChatCompletionResponse::builder(&dispatch.request_id, &dispatch.model)
            .created(dispatch.created)
            .choices(choices)
            .usage(usage)
            .maybe_system_fingerprint(dispatch.weight_version.clone())
            .build();
        let waited = context::dispatch_wait(started);
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: Some(&dispatch.request_id),
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: self.backend_type,
            model_id: &dispatch.model,
            endpoint: metrics_labels::ENDPOINT_CHAT,
            ttft: None,
            dispatch_wait: waited.map(|waited| waited.since_entry),
            dispatch_wait_after_body: waited.map(|waited| waited.since_body),
            generation_duration: started.elapsed(),
            input_tokens: Some(u64::from(counts.prompt)),
            cached_tokens: Some(u64::from(counts.cached)),
            output_tokens: u64::from(counts.completion),
            selection: dispatch.selection,
        });
        Ok((response, counts))
    }

    /// Collects every response of a non-streaming generate request and builds one response per
    /// output, or the error response to send.
    pub async fn process_non_streaming_generate_response(
        &self,
        execution_result: ExecutionResult,
        dispatch: DispatchMetadata,
        stop_decoder: &mut StopSequenceDecoder,
        spec: Option<&GenerateResponseSpec>,
        start_time: Instant,
        metrics_endpoint: &'static str,
    ) -> Result<Vec<GenerateResponse>, axum::response::Response> {
        let started = generation_start(&execution_result);
        let request_logprobs = spec.is_some_and(|spec| spec.return_logprob);
        let input_ids = spec
            .filter(|spec| spec.return_prompt_token_ids)
            .and_then(|spec| spec.input_ids.as_ref());
        // Collect all responses from the execution result
        let all_responses =
            response_collection::collect_responses(execution_result, request_logprobs).await?;

        let mut input_token_ids_logprobs =
            if let Some(spec) = spec.filter(|spec| spec.token_ids_logprob_rows.is_some()) {
                Some(
                    utils::convert_generate_input_token_ids_logprobs(&all_responses, spec)
                        .map_err(|reason| {
                            warn!(
                                request_id = %dispatch.request_id,
                                reason,
                                "Invalid selected prompt logprobs from worker"
                            );
                            let mut response = error::bad_gateway(
                                "invalid_generate_response",
                                "Invalid selected prompt logprobs from worker.",
                            );
                            mark_non_retryable(&mut response);
                            response
                        })?,
                )
            } else {
                None
            };

        // Process each completion
        let mut result_array = Vec::new();
        for complete in all_responses {
            let decoded =
                decode_complete(stop_decoder, complete.output_ids(), &dispatch.request_id, 0)
                    .await
                    .map_err(|e| error::internal_error("process_tokens_failed", e.to_string()))?;
            let decoded_text = decoded.text;

            let output_ids = complete.output_ids().to_vec();
            let finish_reason = utils::parse_finish_reason(
                finish_after_local_stop(decoded.stopped, &complete),
                complete.completion_tokens(),
            );
            let matched_stop = matched_stop_value(stop_decoder, &complete);

            let input_token_logprobs = if request_logprobs {
                complete
                    .input_logprobs()
                    .as_ref()
                    .map(utils::convert_generate_input_logprobs)
            } else {
                None
            };

            let output_token_logprobs = if request_logprobs {
                complete
                    .output_logprobs()
                    .map(utils::convert_generate_output_logprobs)
            } else {
                None
            };

            let meta_info = GenerateMetaInfo {
                id: dispatch.request_id.clone(),
                finish_reason,
                prompt_tokens: complete.prompt_tokens(),
                weight_version: response_formatting::effective_weight_version(
                    complete.weight_version(),
                    dispatch.weight_version.as_deref(),
                )
                .to_string(),
                input_token_logprobs,
                input_token_ids_logprobs: input_token_ids_logprobs.take(),
                output_token_logprobs,
                completion_tokens: complete.completion_tokens(),
                cached_tokens: complete.cached_tokens(),
                reasoning_tokens: Some(complete.reasoning_tokens()),
                e2e_latency: start_time.elapsed().as_secs_f64(),
                matched_stop,
            };

            result_array.push(GenerateResponse {
                text: decoded_text,
                output_ids,
                prompt_token_ids: input_ids.cloned(),
                meta_info,
            });
        }

        let counts = response_formatting::TokenCounts::of_generated(&result_array);
        let waited = context::dispatch_wait(started);
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: Some(&dispatch.request_id),
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: self.backend_type,
            model_id: &dispatch.model,
            endpoint: metrics_endpoint,
            ttft: None,
            dispatch_wait: waited.map(|waited| waited.since_entry),
            dispatch_wait_after_body: waited.map(|waited| waited.since_body),
            generation_duration: started.elapsed(),
            input_tokens: Some(u64::from(counts.prompt)),
            cached_tokens: Some(u64::from(counts.cached)),
            output_tokens: u64::from(counts.completion),
            selection: dispatch.selection,
        });
        Ok(result_array)
    }

    pub async fn process_non_streaming_messages_response(
        &self,
        execution_result: ExecutionResult,
        messages_request: MessagesResponseSpec,
        dispatch: DispatchMetadata,
        stop_decoder: &mut StopSequenceDecoder,
    ) -> Result<(Message, response_formatting::TokenCounts), axum::response::Response> {
        let started = generation_start(&execution_result);
        let all_responses = response_collection::collect_responses(execution_result, false).await?;

        if all_responses.is_empty() {
            error!(
                function = "process_non_streaming_messages_response",
                "No responses received"
            );
            return Err(error::internal_error(
                "no_responses",
                "No responses received from backend",
            ));
        }
        if all_responses.len() > 1 {
            error!(
                function = "process_non_streaming_messages_response",
                response_count = all_responses.len(),
                "Messages API expected exactly one response"
            );
            return Err(error::internal_error(
                "unexpected_response_count",
                format!(
                    "Messages API received {} responses, expected exactly one",
                    all_responses.len()
                ),
            ));
        }
        #[expect(clippy::unwrap_used, reason = "safe: checked len == 1 above")]
        let complete = all_responses.into_iter().next().unwrap();
        let counts = response_formatting::TokenCounts::of(std::slice::from_ref(&complete));
        let record = || {
            let waited = context::dispatch_wait(started);
            Metrics::record_streaming_metrics(StreamingMetricsParams {
                request_id: Some(&dispatch.request_id),
                router_type: metrics_labels::ROUTER_GRPC,
                backend_type: self.backend_type,
                model_id: &dispatch.model,
                endpoint: metrics_labels::ENDPOINT_MESSAGES,
                ttft: None,
                dispatch_wait: waited.map(|waited| waited.since_entry),
                dispatch_wait_after_body: waited.map(|waited| waited.since_body),
                generation_duration: started.elapsed(),
                input_tokens: Some(u64::from(counts.prompt)),
                cached_tokens: Some(u64::from(counts.cached)),
                output_tokens: u64::from(counts.completion),
                selection: dispatch.selection,
            });
        };
        let assignment = &messages_request.symphony;
        let read = isolated(Self::read_messages_with_symphony(
            &dispatch,
            assignment,
            &complete,
            &messages_request,
            stop_decoder,
        ))
        .await;
        match read {
            Ok(Ok(message)) => {
                record();
                Ok((message, counts))
            }
            Ok(Err(SymphonyError::InputRefused(why))) => {
                telemetry::record_refused(telemetry::table_label(assignment.format.name()));
                warn!(function = "process_non_streaming_messages_response", error = %why, "the message's tool_use input cannot carry the model's arguments");
                Err(error::internal_error(
                    "symphony_tool_use_input_refused",
                    why,
                ))
            }
            Ok(Err(e)) => {
                error!(function = "process_non_streaming_messages_response", error = %e, "Symphony failed to read the message");
                Err(error::internal_error("symphony_read_failed", e.to_string()))
            }
            Err(panicked) => {
                let panicked = panicked.read_by(Some(assignment.table()));
                panicked.record(&dispatch.request_id, &dispatch.model);
                Err(reader_panicked(&panicked))
            }
        }
    }

    pub async fn process_non_streaming_completion_response(
        &self,
        execution_result: ExecutionResult,
        completion_req: CompletionResponseSpec,
        dispatch: DispatchMetadata,
        tokenizer: &Arc<dyn Tokenizer>,
        stop_decoder: &mut StopSequenceDecoder,
    ) -> Result<CompletionResponse, axum::response::Response> {
        let started = generation_start(&execution_result);
        let request_logprobs = completion_req.logprobs.is_some();
        let per_prompt_results = match execution_result {
            ExecutionResult::Batch { results } => results,
            other => vec![other],
        };
        let choices_per_prompt = completion_req.choices_per_prompt;
        let prompt_texts = &completion_req.prompt_texts;

        // Decoding below stays sequential because the stop decoder is shared.
        let collected = try_join_all(
            per_prompt_results
                .into_iter()
                .map(|result| response_collection::collect_responses(result, request_logprobs)),
        )
        .await?;

        let mut total_prompt = 0u32;
        let mut total_completion = 0u32;
        let mut total_cached = 0u32;
        let mut total_reasoning = 0u32;
        let mut total_spec_accepted = 0u32;
        // Membership is per prompt: another prompt's choice cannot stand in for a missing terminal
        // here.
        let spec_drafted =
            response_formatting::known_spec_drafted(collected.iter().flatten().map(|complete| {
                (
                    complete.spec_accepted_tokens(),
                    complete.spec_draft_tokens(),
                )
            }))
            .filter(|_| {
                collected.iter().all(|responses| {
                    response_formatting::all_choices_completed(responses, choices_per_prompt)
                })
            });
        let mut choices = Vec::new();

        for (prompt_index, all_responses) in collected.into_iter().enumerate() {
            let prompt_text = prompt_texts
                .get(prompt_index)
                .map(String::as_str)
                .unwrap_or_default();
            let index_offset = prompt_index as u32 * choices_per_prompt;
            // n>1 choices share one prompt: max within a prompt, summed across prompts.
            let mut prompt_tokens = 0u32;
            let mut cached_tokens = 0u32;

            // Arrival order, not `complete.index()`: SGLang non-streaming
            // Complete frames carry index 0 for every choice.
            for (i, complete) in all_responses.into_iter().enumerate() {
                let decoded = decode_complete(
                    stop_decoder,
                    complete.output_ids(),
                    &dispatch.request_id,
                    index_offset + i as u32,
                )
                .await
                .map_err(|e| error::internal_error("process_tokens_failed", e.to_string()))?;
                let decoded_text = decoded.text;
                let stopped = decoded.stopped;

                prompt_tokens = prompt_tokens.max(complete.prompt_tokens());
                cached_tokens = cached_tokens.max(complete.cached_tokens());
                total_completion += complete.completion_tokens();
                total_reasoning += complete.reasoning_tokens();
                total_spec_accepted += complete.spec_accepted_tokens();

                let finish_reason =
                    utils::completion_finish_reason(stopped, complete.finish_reason());

                let matched_stop = matched_stop_value(stop_decoder, &complete);

                let suffix_len = completion_req.suffix.as_ref().map_or(0, |s| s.len());
                let echo_len = if completion_req.echo {
                    prompt_text.len()
                } else {
                    0
                };
                let mut text = String::with_capacity(echo_len + decoded_text.len() + suffix_len);
                if completion_req.echo {
                    text.push_str(prompt_text);
                }
                text.push_str(&decoded_text);
                if let Some(ref sfx) = completion_req.suffix {
                    text.push_str(sfx);
                }

                // The logprob offsets count from the end of the echoed prompt.
                let mut text_offset = if completion_req.echo {
                    u32::try_from(prompt_text.chars().count()).unwrap_or(u32::MAX)
                } else {
                    0
                };
                let scored = completion_req.logprobs.and_then(|top_logprobs| {
                    complete
                        .output_logprobs()
                        .map(|proto_logprobs| (top_logprobs, proto_logprobs))
                });
                let logprobs = match scored {
                    Some((top_logprobs, proto_logprobs)) => Some(
                        utils::completion_logprobs_in_chunks(
                            proto_logprobs,
                            top_logprobs,
                            &mut text_offset,
                            utils::token_decoder(tokenizer),
                        )
                        .await,
                    ),
                    None => None,
                };

                choices.push(CompletionChoice {
                    text,
                    index: index_offset + i as u32,
                    logprobs,
                    finish_reason: Some(finish_reason.to_string()),
                    matched_stop,
                });
            }

            total_prompt += prompt_tokens;
            total_cached += cached_tokens;
        }

        let waited = context::dispatch_wait(started);
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: Some(&dispatch.request_id),
            router_type: metrics_labels::ROUTER_GRPC,
            backend_type: self.backend_type,
            model_id: &dispatch.model,
            endpoint: metrics_labels::ENDPOINT_COMPLETIONS,
            ttft: None,
            dispatch_wait: waited.map(|waited| waited.since_entry),
            dispatch_wait_after_body: waited.map(|waited| waited.since_body),
            generation_duration: started.elapsed(),
            input_tokens: Some(u64::from(total_prompt)),
            cached_tokens: Some(u64::from(total_cached)),
            output_tokens: u64::from(total_completion),
            selection: dispatch.selection,
        });

        Ok(CompletionResponse {
            id: dispatch.request_id.clone(),
            object: "text_completion".to_string(),
            created: dispatch.created,
            model: dispatch.model.clone(),
            choices,
            usage: Some(
                response_formatting::TokenCounts {
                    prompt: total_prompt,
                    completion: total_completion,
                    cached: total_cached,
                    reasoning: total_reasoning,
                    spec_accepted: total_spec_accepted,
                    spec_drafted,
                }
                .usage(),
            ),
            system_fingerprint: dispatch.weight_version.clone(),
        })
    }
}

pub(crate) fn generation_start(execution_result: &ExecutionResult) -> Instant {
    match execution_result {
        ExecutionResult::Single { dispatch_start, .. } => *dispatch_start,
        ExecutionResult::PrefillDecode { pd_timing, .. } => pd_timing.prefill_start,
        ExecutionResult::Batch { results } => results
            .iter()
            .map(generation_start)
            .min()
            .unwrap_or_else(Instant::now),
        ExecutionResult::Embedding { .. } => Instant::now(),
    }
}

/// Never retried: another attempt would run the engine again for the same reading.
fn reader_panicked(panicked: &Panicked) -> axum::response::Response {
    let mut response = error::internal_error(READER_PANICKED_CODE, panicked.to_string());
    mark_non_retryable(&mut response);
    response
}

#[derive(Debug)]
struct Decoded {
    text: String,
    stopped: bool,
}

#[derive(Debug)]
enum DecodeFailure {
    Process(String),
    Finish(String),
}

impl std::fmt::Display for DecodeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Process(e) => write!(f, "Failed to process tokens: {e}"),
            Self::Finish(e) => write!(f, "Failed to finish token decoding: {e}"),
        }
    }
}

async fn decode_complete(
    stop_decoder: &mut StopSequenceDecoder,
    output_ids: &[u32],
    request_id: &str,
    index: u32,
) -> Result<Decoded, DecodeFailure> {
    stop_decoder.reset();
    let mut text = String::new();
    let mut stopped = utils::decode_in_chunks(output_ids, |chunk| {
        for &token_id in chunk {
            let step = stop_decoder
                .process_token_into(token_id, &mut text)
                .map_err(|e| DecodeFailure::Process(e.to_string()))?;
            if step.stopped() {
                return Ok(true);
            }
        }
        Ok(false)
    })
    .await?;

    stop_decoder
        .finish_into(&mut text)
        .map_err(|e| DecodeFailure::Finish(e.to_string()))?;
    utils::warn_detokenize_recoveries(request_id, index, stop_decoder);
    stopped |= stop_decoder.is_stopped();
    Ok(Decoded { text, stopped })
}

/// A local stop-decoder match takes precedence over the engine's finish reason, which is "length"
/// when stop strings are enforced gateway-side.
fn finish_after_local_stop(stopped: bool, complete: &ProtoGenerateComplete) -> &str {
    if stopped {
        "stop"
    } else {
        complete.finish_reason()
    }
}

/// The string stop the local decoder matched (the engine reports no stop over
/// the ZMQ path), else the engine's value: a stop token's id stays reported.
fn matched_stop_value(
    stop_decoder: &StopSequenceDecoder,
    complete: &ProtoGenerateComplete,
) -> Option<serde_json::Value> {
    stop_decoder
        .matched_stop()
        .map(|s| serde_json::Value::String(s.to_string()))
        .or_else(|| complete.matched_stop_json())
}

fn matched_stop_string(
    stop_decoder: &StopSequenceDecoder,
    complete: &ProtoGenerateComplete,
) -> Option<String> {
    stop_decoder.matched_stop().map(String::from).or_else(|| {
        complete
            .matched_stop_json()
            .and_then(|v| v.as_str().map(String::from))
    })
}

/// Cache counters are integers, never null: clients do arithmetic on them. `input_tokens` excludes
/// the cache hit, so `input_tokens + cache_read_input_tokens` is the prompt.
fn messages_usage_from_counts(
    prompt_tokens: u32,
    output_tokens: u32,
    cached_tokens: u32,
    thinking_tokens: Option<u32>,
) -> messages::Usage {
    let usage =
        messages::Usage::from_counts(prompt_tokens.saturating_sub(cached_tokens), output_tokens)
            .with_cache_read_input_tokens(cached_tokens);
    match thinking_tokens {
        // A part of the output, even when a count of reasoning ran past the
        // engine's count of its output.
        Some(thinking_tokens) => usage.with_thinking_tokens(thinking_tokens.min(output_tokens)),
        None => usage,
    }
}

fn object_input(
    value: serde_json::Value,
    function: &'static str,
    tool_call_id: &str,
) -> serde_json::Value {
    if value.is_object() {
        return value;
    }
    let kind = match value {
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::Bool(_) => "boolean",
        _ => "null",
    };
    warn!(
        function = function,
        tool_call_id = %tool_call_id,
        error = %format!("the arguments are valid JSON but not an object ({kind})"),
        "Failed to parse tool call arguments, defaulting to empty object"
    );
    serde_json::Value::Object(serde_json::Map::new())
}

fn object_inputs(content: &mut [messages::ContentBlock], function: &'static str) {
    for block in content {
        if let messages::ContentBlock::ToolUse { id, input, .. } = block {
            if !input.is_object() {
                *input = object_input(std::mem::take(input), function, id);
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/regular/processor/tool_use_input_tests.rs"]
mod tool_use_input_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/regular/processor/messages_usage_wire_tests.rs"]
mod messages_usage_wire_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/regular/processor/responses_finish_reason_tests.rs"]
mod responses_finish_reason_tests;
