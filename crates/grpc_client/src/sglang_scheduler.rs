use openai_protocol::{
    chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
    messages::CreateMessageRequest, sampling_params::SamplingParams as GenerateSamplingParams,
};
use tonic::Request;
use tracing::{debug, warn};

use crate::{
    channel::{Channel, ENCODE_CONNS_PER_ENDPOINT},
    framed::{call_with_frames, sglang_frames},
    request_fields::{
        body_format, completion_constraint, logit_bias_by_token_text, plain_constraint,
        stop_strings, ConstraintKind, FormatSetAside, OutputConstraint, PlainSampling,
    },
    sglang_encoder_proto::sglang_encoder_client::SglangEncoderClient,
    BoxedTraceInjector,
};

#[expect(
    clippy::allow_attributes,
    reason = "the generator decides which lints fire, so these allows cannot be expects"
)]
pub mod proto {
    #![allow(clippy::all, clippy::absolute_paths, unused_qualifications)]
    tonic::include_proto!("sglang.grpc.scheduler");
}

/// Streaming `generate()` response that auto-aborts on drop.
pub type AbortOnDropStream =
    crate::AbortOnDropStream<Box<proto::GenerateResponse>, SglangSchedulerClient>;

/// Managed EPD manifests (up to 32 MiB per `sglang_managed::Limits`) ride on
/// `GenerateResponse.prepared_input` and can exceed tonic's 4 MiB default limit.
const GENERATE_MAX_DECODING_MESSAGE_SIZE: usize = 36 * 1024 * 1024;

/// gRPC client for SGLang scheduler.
#[derive(Clone)]
pub struct SglangSchedulerClient {
    client: proto::sglang_scheduler_client::SglangSchedulerClient<Channel>,
    trace_injector: BoxedTraceInjector,
    channel: Channel,
}

/// Optional request data used when building SGLang generation requests.
#[derive(Default)]
pub struct SglangGenerateRequestOptions {
    pub multimodal_inputs: Option<proto::MultimodalInputs>,
    pub tool_call_constraint: Option<(String, String)>,
    /// Which of a chat body's own format fields `tool_call_constraint`
    /// answers, read as absent; a Messages body names none.
    pub format_set_aside: FormatSetAside,
    pub require_reasoning: bool,
    /// The chat renderer confirmed that the prompt disables thinking.
    pub thinking_disabled: bool,
}

crate::impl_abort_for_drop_with_reason!(SglangSchedulerClient);

/// Never turn an explicitly empty or conflicting selection into base-model inference.
fn lora_selector(path: Option<&str>, id: Option<&str>) -> Result<String, String> {
    if path.is_some_and(|value| value.trim().is_empty())
        || id.is_some_and(|value| value.trim().is_empty())
    {
        return Err("lora_path and lora_id must be non-empty when provided".to_string());
    }
    if matches!((path, id), (Some(path), Some(id)) if path != id) {
        return Err("Specify only one of lora_path or lora_id".to_string());
    }
    Ok(path.or(id).unwrap_or_default().to_string())
}

impl SglangSchedulerClient {
    crate::impl_engine_client_basics!(
        proto,
        proto::sglang_scheduler_client::SglangSchedulerClient<Channel>,
        "SGLang scheduler",
        "sglang.grpc.scheduler.SglangScheduler",
        proto::sglang_scheduler_server::SERVICE_NAME,
        Some(GENERATE_MAX_DECODING_MESSAGE_SIZE)
    );

    crate::impl_embed!(proto);

    fn encode_channel(&self) -> Channel {
        self.channel.next_sibling(ENCODE_CONNS_PER_ENDPOINT)
    }

    /// Sends an SGLang `Encode` request over a pooled sibling HTTP/2 channel, failing with
    /// `DeadlineExceeded` once `timeout` passes.
    pub async fn encode_native(
        &self,
        request: crate::sglang_encoder_proto::EncodeRequest,
        timeout: std::time::Duration,
    ) -> Result<(), tonic::Status> {
        let mut request = Request::new(request);
        if let Err(e) = self.trace_injector.inject(request.metadata_mut()) {
            warn!("Failed to inject trace context: {}", e);
        }
        request.set_timeout(timeout);
        let mut client =
            SglangEncoderClient::new(self.encode_channel()).max_encoding_message_size(usize::MAX);
        tokio::time::timeout(timeout, client.encode(request))
            .await
            .map_err(|_| tonic::Status::deadline_exceeded("encoder deadline expired"))??;
        Ok(())
    }

    pub async fn abort_request(
        &self,
        request_id: String,
        reason: String,
    ) -> Result<(), tonic::Status> {
        debug!(
            "Sending abort request for {} (reason: {})",
            request_id, reason
        );
        let request = Request::new(proto::AbortRequest {
            request_id: request_id.clone(),
            reason,
        });

        let mut client = self.client.clone();
        let response = client.abort(request).await?;
        debug!(
            "Abort response for {}: success={}, message={}",
            request_id,
            response.get_ref().success,
            response.get_ref().message
        );
        Ok(())
    }

    /// Get load metrics from the scheduler.
    pub async fn get_loads(
        &self,
        include: Vec<String>,
    ) -> Result<proto::GetLoadsResponse, tonic::Status> {
        debug!("Requesting load metrics");
        let request = Request::new(proto::GetLoadsRequest {
            dp_rank: None,
            include,
        });

        let mut client = self.client.clone();
        let response = client.get_loads(request).await?;
        debug!("Load metrics response received");
        Ok(response.into_inner())
    }

    crate::impl_get_tokenizer!();
    crate::impl_subscribe_kv_events!();
    crate::impl_admin_ops!();

    /// Build a single SGLang EmbedRequest.
    #[expect(
        clippy::unused_self,
        reason = "method receiver kept for consistent public API"
    )]
    pub fn build_embed_request(
        &self,
        request_id: String,
        original_text: Option<String>,
        token_ids: Vec<u32>,
    ) -> proto::EmbedRequest {
        proto::EmbedRequest {
            request_id,
            tokenized: Some(proto::TokenizedInput {
                original_text: original_text.unwrap_or_default(),
                input_ids: token_ids,
            }),
            ..Default::default()
        }
    }

    /// Build a prefill-only next-token scoring request with explicit defaults.
    pub fn build_score_request(
        request_id: String,
        token_ids: Vec<u32>,
        label_ids: Vec<u32>,
    ) -> proto::GenerateRequest {
        proto::GenerateRequest {
            request_id,
            tokenized: Some(proto::TokenizedInput {
                input_ids: token_ids,
                original_text: String::new(),
            }),
            sampling_params: Some(proto::SamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                top_k: -1,
                repetition_penalty: 1.0,
                max_new_tokens: Some(0),
                n: 1,
                ..Default::default()
            }),
            return_logprob: true,
            logprob_start_len: -1,
            token_ids_logprob: label_ids,
            stream: false,
            require_reasoning: false,
            ..Default::default()
        }
    }

    /// Build a single SGLang GenerateRequest from OpenAI ChatCompletionRequest.
    #[expect(
        clippy::unused_self,
        reason = "method receiver kept for consistent public API"
    )]
    pub fn build_generate_request_from_chat(
        &self,
        request_id: String,
        body: &ChatCompletionRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        options: SglangGenerateRequestOptions,
    ) -> Result<proto::GenerateRequest, String> {
        Self::build_generate_request_from_chat_parts(
            request_id,
            body,
            processed_text,
            token_ids,
            options,
        )
    }

    /// [`Self::build_generate_request_from_chat`] without a receiver, for callers that hold no
    /// client.
    pub fn build_generate_request_from_chat_parts(
        request_id: String,
        body: &ChatCompletionRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        options: SglangGenerateRequestOptions,
    ) -> Result<proto::GenerateRequest, String> {
        let sampling_params = Self::build_grpc_sampling_params_from_chat(
            body,
            OutputConstraint {
                tool: options.tool_call_constraint,
                set_aside: options.format_set_aside,
            },
        )?;

        if sampling_params.thinking_token_budget.is_some()
            && !options.require_reasoning
            && !options.thinking_disabled
        {
            return Err(
                "thinking_token_budget requires an active reasoning grammar on this SGLang request"
                    .into(),
            );
        }

        let grpc_request = proto::GenerateRequest {
            request_id,
            tokenized: Some(proto::TokenizedInput {
                original_text: processed_text,
                input_ids: token_ids,
            }),
            mm_inputs: options.multimodal_inputs.map(Box::new),
            sampling_params: Some(sampling_params),
            return_logprob: body.logprobs,
            logprob_start_len: -1,
            top_logprobs_num: body.top_logprobs.unwrap_or(0) as i32,
            return_hidden_states: body.return_hidden_states,
            stream: body.stream,
            require_reasoning: options.require_reasoning,
            lora_id: lora_selector(body.lora_path.as_deref(), None)?,
            ..Default::default()
        };

        Ok(grpc_request)
    }

    /// Build a basic GenerateRequest from the SGLang spec GenerateRequest.
    #[expect(
        clippy::unused_self,
        reason = "method receiver kept for consistent public API"
    )]
    pub fn build_plain_generate_request(
        &self,
        request_id: String,
        body: &GenerateRequest,
        original_text: Option<String>,
        token_ids: Vec<u32>,
    ) -> Result<proto::GenerateRequest, String> {
        Self::build_plain_generate_request_parts(request_id, body, original_text, token_ids)
    }

    /// [`Self::build_plain_generate_request`] without a receiver.
    pub fn build_plain_generate_request_parts(
        request_id: String,
        body: &GenerateRequest,
        original_text: Option<String>,
        token_ids: Vec<u32>,
    ) -> Result<proto::GenerateRequest, String> {
        let sampling_params =
            Self::build_sampling_params_from_plain(body.sampling_params.as_ref())?;
        let require_reasoning = body
            .other
            .get("require_reasoning")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);

        let grpc_request = proto::GenerateRequest {
            request_id,
            tokenized: Some(proto::TokenizedInput {
                original_text: original_text.unwrap_or_default(),
                input_ids: token_ids,
            }),
            sampling_params: Some(sampling_params),
            return_logprob: body.return_logprob.unwrap_or(false),
            logprob_start_len: body.logprob_start_len.unwrap_or(-1),
            top_logprobs_num: body.top_logprobs_num.unwrap_or(0),
            token_ids_logprob: body.token_ids_logprob.clone().unwrap_or_default(),
            return_hidden_states: body.return_hidden_states,
            stream: body.stream,
            log_metrics: body.log_metrics,
            require_reasoning,
            lora_id: lora_selector(body.lora_path.as_deref(), body.lora_id.as_deref())?,
            ..Default::default()
        };

        Ok(grpc_request)
    }

    fn build_grpc_sampling_params_from_chat(
        request: &ChatCompletionRequest,
        constraint: OutputConstraint,
    ) -> Result<proto::SamplingParams, String> {
        let stop_sequences = stop_strings(request.stop.as_ref());

        let max_new_tokens = request.output_token_cap();

        // Hardcode to true: gRPC backends return raw token IDs, not decoded text.
        // Detokenization happens on the SMG Rust side (StopDecoder/Sequence).
        let skip_special_tokens = true;

        Ok(proto::SamplingParams {
            thinking_token_budget: request
                .resolved_thinking_token_budget()
                .map_err(|e| e.to_string())?,
            temperature: request.temperature.unwrap_or(1.0),
            top_p: request.top_p.unwrap_or(1.0),
            top_k: request.top_k.unwrap_or(-1),
            min_p: request.min_p.unwrap_or(0.0),
            frequency_penalty: request.frequency_penalty.unwrap_or(0.0),
            presence_penalty: request.presence_penalty.unwrap_or(0.0),
            repetition_penalty: request.repetition_penalty.unwrap_or(1.0),
            max_new_tokens,
            min_new_tokens: request.min_tokens.unwrap_or(0),
            stop: stop_sequences,
            stop_token_ids: request.stop_token_ids.clone().unwrap_or_default(),
            skip_special_tokens,
            spaces_between_special_tokens: true, // Default from Python SamplingParams
            ignore_eos: request.ignore_eos,
            no_stop_trim: request.no_stop_trim,
            n: request.n.unwrap_or(1),
            logit_bias: logit_bias_by_token_text(request.logit_bias.as_ref()),
            constraint: Self::build_constraint_for_chat(request, constraint)?,
            ..Default::default()
        })
    }

    fn build_constraint_for_chat(
        request: &ChatCompletionRequest,
        OutputConstraint { tool, set_aside }: OutputConstraint,
    ) -> Result<Option<proto::sampling_params::Constraint>, String> {
        let mut constraints = Vec::new();

        let format = body_format(request, set_aside)?;
        if let Some(constraint) = Self::constraint_of(format.format) {
            constraints.push(constraint);
        }

        if let Some(ebnf) = format.ebnf {
            constraints.push(proto::sampling_params::Constraint::EbnfGrammar(
                ebnf.to_string(),
            ));
        }

        if let Some(regex) = format.regex {
            constraints.push(proto::sampling_params::Constraint::Regex(regex.to_string()));
        }

        // If response_format already set a constraint, drop the tool constraint (matches SGLang
        // HTTP behavior where response_format takes priority).
        if let Some((constraint_type, constraint_value)) = tool {
            if constraints.is_empty() {
                let tool_constraint = match constraint_type.as_str() {
                    "structural_tag" => {
                        proto::sampling_params::Constraint::StructuralTag(constraint_value)
                    }
                    "json_schema" => {
                        proto::sampling_params::Constraint::JsonSchema(constraint_value)
                    }
                    "ebnf" => proto::sampling_params::Constraint::EbnfGrammar(constraint_value),
                    "regex" => proto::sampling_params::Constraint::Regex(constraint_value),
                    _ => return Err(format!("Unknown constraint type: {constraint_type}")),
                };
                constraints.push(tool_constraint);
            } else {
                warn!("Constrained decoding is not compatible with tool calls, dropping tool constraint");
            }
        }

        match constraints.len() {
            0 => Ok(None),
            1 => Ok(constraints.pop()),
            _ => Err("Multiple constraints are not allowed.".to_string()),
        }
    }

    fn build_constraint_for_responses(
        constraint: Option<(String, String)>,
    ) -> Result<Option<proto::sampling_params::Constraint>, String> {
        if let Some((constraint_type, constraint_value)) = constraint {
            let parsed_constraint = match constraint_type.as_str() {
                "structural_tag" => {
                    proto::sampling_params::Constraint::StructuralTag(constraint_value)
                }
                "json_schema" => proto::sampling_params::Constraint::JsonSchema(constraint_value),
                "ebnf" => proto::sampling_params::Constraint::EbnfGrammar(constraint_value),
                "regex" => proto::sampling_params::Constraint::Regex(constraint_value),
                _ => return Err(format!("Unknown constraint type: {constraint_type}")),
            };
            Ok(Some(parsed_constraint))
        } else {
            Ok(None)
        }
    }

    /// Build a GenerateRequest from CreateMessageRequest (Anthropic Messages API)
    #[expect(
        clippy::unused_self,
        reason = "method receiver kept for consistent public API"
    )]
    pub fn build_generate_request_from_messages(
        &self,
        request_id: String,
        body: &CreateMessageRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        options: SglangGenerateRequestOptions,
    ) -> Result<proto::GenerateRequest, String> {
        Self::build_generate_request_from_messages_parts(
            request_id,
            body,
            processed_text,
            token_ids,
            options,
        )
    }

    /// [`Self::build_generate_request_from_messages`] without a receiver.
    pub fn build_generate_request_from_messages_parts(
        request_id: String,
        body: &CreateMessageRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        options: SglangGenerateRequestOptions,
    ) -> Result<proto::GenerateRequest, String> {
        let sampling_params =
            Self::build_grpc_sampling_params_from_messages(body, options.tool_call_constraint)?;

        let grpc_request = proto::GenerateRequest {
            request_id,
            tokenized: Some(proto::TokenizedInput {
                original_text: processed_text,
                input_ids: token_ids,
            }),
            mm_inputs: options.multimodal_inputs.map(Box::new),
            sampling_params: Some(sampling_params),
            return_logprob: false,
            logprob_start_len: -1,
            top_logprobs_num: 0,
            return_hidden_states: false,
            stream: body.stream.unwrap_or(false),
            require_reasoning: options.require_reasoning,
            ..Default::default()
        };

        Ok(grpc_request)
    }

    fn build_grpc_sampling_params_from_messages(
        request: &CreateMessageRequest,
        tool_call_constraint: Option<(String, String)>,
    ) -> Result<proto::SamplingParams, String> {
        let stop_sequences = request.stop_sequences.clone().unwrap_or_default();

        let skip_special_tokens = true;

        Ok(proto::SamplingParams {
            temperature: request.temperature.unwrap_or(1.0) as f32,
            top_p: request.top_p.unwrap_or(1.0) as f32,
            top_k: request.top_k.map(|v| v as i32).unwrap_or(-1),
            min_p: 0.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            max_new_tokens: Some(request.max_tokens),
            stop: stop_sequences,
            stop_token_ids: vec![],
            skip_special_tokens,
            spaces_between_special_tokens: true,
            ignore_eos: false,
            no_stop_trim: false,
            n: 1,
            constraint: Self::build_constraint_for_responses(tool_call_constraint)?,
            ..Default::default()
        })
    }

    #[expect(
        clippy::unused_self,
        reason = "method receiver kept for consistent public API"
    )]
    pub fn build_generate_request_from_completion(
        &self,
        request_id: String,
        body: &CompletionRequest,
        original_text: String,
        token_ids: Vec<u32>,
    ) -> Result<proto::GenerateRequest, String> {
        Self::build_generate_request_from_completion_parts(
            request_id,
            body,
            original_text,
            token_ids,
        )
    }

    /// [`Self::build_generate_request_from_completion`] without a receiver.
    pub fn build_generate_request_from_completion_parts(
        request_id: String,
        body: &CompletionRequest,
        original_text: String,
        token_ids: Vec<u32>,
    ) -> Result<proto::GenerateRequest, String> {
        let sampling_params = Self::build_grpc_sampling_params_from_completion(body)?;

        let grpc_request = proto::GenerateRequest {
            request_id,
            tokenized: Some(proto::TokenizedInput {
                original_text,
                input_ids: token_ids,
            }),
            mm_inputs: None,
            sampling_params: Some(sampling_params),
            return_logprob: body.logprobs.is_some(),
            logprob_start_len: -1,
            top_logprobs_num: body.logprobs.unwrap_or(0) as i32,
            return_hidden_states: body.return_hidden_states,
            stream: body.stream,
            require_reasoning: false,
            lora_id: lora_selector(body.lora_path.as_deref(), None)?,
            ..Default::default()
        };

        Ok(grpc_request)
    }

    fn build_grpc_sampling_params_from_completion(
        request: &CompletionRequest,
    ) -> Result<proto::SamplingParams, String> {
        let stop_sequences = stop_strings(request.stop.as_ref());

        let constraint = Self::constraint_of(completion_constraint(request)?);

        Ok(proto::SamplingParams {
            temperature: request.temperature.unwrap_or(1.0),
            top_p: request.top_p.unwrap_or(1.0),
            top_k: request.top_k.unwrap_or(-1),
            min_p: request.min_p.unwrap_or(0.0),
            frequency_penalty: request.frequency_penalty.unwrap_or(0.0),
            presence_penalty: request.presence_penalty.unwrap_or(0.0),
            repetition_penalty: request.repetition_penalty.unwrap_or(1.0),
            max_new_tokens: request.max_tokens,
            min_new_tokens: request.min_tokens.unwrap_or(0),
            stop: stop_sequences,
            stop_token_ids: request.stop_token_ids.clone().unwrap_or_default(),
            skip_special_tokens: request.skip_special_tokens,
            spaces_between_special_tokens: true,
            ignore_eos: request.ignore_eos,
            no_stop_trim: request.no_stop_trim,
            n: request.n.unwrap_or(1),
            logit_bias: logit_bias_by_token_text(request.logit_bias.as_ref()),
            constraint,
            ..Default::default()
        })
    }

    fn constraint_of(
        constraint: Option<(ConstraintKind, String)>,
    ) -> Option<proto::sampling_params::Constraint> {
        constraint.map(|(kind, value)| match kind {
            ConstraintKind::JsonSchema => proto::sampling_params::Constraint::JsonSchema(value),
            ConstraintKind::Regex => proto::sampling_params::Constraint::Regex(value),
            ConstraintKind::Ebnf => proto::sampling_params::Constraint::EbnfGrammar(value),
            ConstraintKind::StructuralTag => {
                proto::sampling_params::Constraint::StructuralTag(value)
            }
        })
    }

    fn build_sampling_params_from_plain(
        params: Option<&GenerateSamplingParams>,
    ) -> Result<proto::SamplingParams, String> {
        let plain = PlainSampling::read(params);
        Ok(proto::SamplingParams {
            temperature: plain.temperature,
            top_p: plain.top_p,
            top_k: plain.top_k.unwrap_or(-1),
            min_p: plain.min_p.unwrap_or(0.0),
            frequency_penalty: plain.frequency_penalty.unwrap_or(0.0),
            presence_penalty: plain.presence_penalty.unwrap_or(0.0),
            repetition_penalty: plain.repetition_penalty,
            max_new_tokens: plain.max_new_tokens,
            stop: plain.stop,
            stop_token_ids: plain.stop_token_ids,
            skip_special_tokens: plain.skip_special_tokens,
            spaces_between_special_tokens: true,
            ignore_eos: plain.ignore_eos,
            no_stop_trim: plain.no_stop_trim,
            n: plain.n,
            min_new_tokens: plain.min_new_tokens.unwrap_or(0),
            constraint: match params {
                Some(p) => Self::constraint_of(plain_constraint(p)?),
                None => None,
            },
            ..Default::default()
        })
    }
}

impl From<proto::SchedulerLoad> for openai_protocol::worker::SchedulerLoadSnapshot {
    fn from(load: proto::SchedulerLoad) -> Self {
        // Disaggregation queue depths: prefill = prealloc + inflight, decode = prealloc + transfer
        // + retracted.
        let disagg = load.disaggregation;
        let memory =
            load.memory.map(
                |memory| openai_protocol::worker::EngineMemoryMetricsSnapshot {
                    weight_gb: memory.weight_gb,
                    kv_cache_gb: memory.kv_cache_gb,
                    graph_gb: memory.graph_gb,
                    token_capacity: memory.token_capacity,
                },
            );
        let queues =
            load.queues.map(
                |queues| openai_protocol::worker::EngineQueueMetricsSnapshot {
                    waiting: queues.waiting,
                    grammar: queues.grammar,
                    paused: queues.paused,
                    retracted: queues.retracted,
                },
            );
        Self {
            // Set only by a gateway reporting a fleet; an engine reports
            // ranks, not which worker they came from.
            worker: None,
            worker_type: None,
            is_placeholder: load.is_placeholder,
            dp_rank: load.dp_rank,
            num_running_reqs: load.num_running_reqs,
            num_waiting_reqs: load.num_waiting_reqs,
            num_waiting_uncached_tokens: load.num_waiting_uncached_tokens,
            num_total_reqs: load.num_total_reqs,
            num_used_tokens: load.num_used_tokens,
            max_total_num_tokens: load.max_total_num_tokens,
            token_usage: load.token_usage,
            active_token_usage: load.active_token_usage,
            num_resident_tokens: None,
            estimated_running_prefill_tokens: None,
            estimated_prefill_token_rate: None,
            gen_throughput: load.gen_throughput,
            prefill_throughput: load.prefill_throughput,
            cache_hit_rate: load.cache_hit_rate,
            utilization: load.utilization,
            max_running_requests: load.max_running_requests,
            memory,
            queues,
            kv_transfer_latency_ms: disagg.as_ref().map(|d| d.kv_transfer_latency_ms),
            kv_transfer_speed_gb_s: disagg.as_ref().map(|d| d.kv_transfer_speed_gb_s),
            prefill_queue_reqs: disagg.as_ref().map(|d| {
                d.prefill_prealloc_queue_reqs
                    .saturating_add(d.prefill_inflight_queue_reqs)
            }),
            decode_queue_reqs: disagg.as_ref().map(|d| {
                d.decode_prealloc_queue_reqs
                    .saturating_add(d.decode_transfer_queue_reqs)
                    .saturating_add(d.decode_retracted_queue_reqs)
            }),
            disagg_mode: disagg.map(|d| d.mode),
            values: crate::stated_values(&load.values),
            kept: Default::default(),
            kept_used_tokens_age_ms: None,
            kept_total_tokens_age_ms: None,
            sampled_at: None,
            verdict_excluded: false,
        }
    }
}

impl From<proto::GetLoadsResponse> for openai_protocol::worker::WorkerLoadResponse {
    fn from(resp: proto::GetLoadsResponse) -> Self {
        let aggregate = resp.aggregate.map(|aggregate| {
            openai_protocol::worker::EngineAggregateMetricsSnapshot {
                total_running_reqs: aggregate.total_running_reqs,
                total_waiting_reqs: aggregate.total_waiting_reqs,
                total_reqs: aggregate.total_reqs,
                avg_token_usage: aggregate.avg_token_usage,
                avg_throughput: aggregate.avg_throughput,
                avg_utilization: aggregate.avg_utilization,
            }
        });
        Self {
            timestamp: resp.timestamp,
            version: resp.version,
            dp_rank_count: resp.dp_rank_count,
            loads: resp.loads.into_iter().map(Into::into).collect(),
            aggregate,
            sampled_at: None,
            dp_rank_count_unverified: !resp.dp_rank_count_verified,
            source: openai_protocol::worker::LoadReportSource::Poll,
        }
    }
}

impl SglangSchedulerClient {
    /// The request becomes its frames before the future exists, so the future holds the frame list,
    /// not the request; the trace context is injected at the first poll.
    pub fn generate_framed(
        &self,
        req: proto::GenerateRequest,
    ) -> impl std::future::Future<Output = Result<AbortOnDropStream, tonic::Status>> + '_ {
        let request_id = req.request_id.clone();
        let frames = sglang_frames(req);
        async move {
            let frames = frames?;
            let mut carrier = Request::new(());
            if let Err(e) = self.trace_injector.inject(carrier.metadata_mut()) {
                warn!("Failed to inject trace context: {}", e);
            }
            let (metadata, _extensions, ()) = carrier.into_parts();
            let stream = call_with_frames::<Box<proto::GenerateResponse>>(
                self.channel(),
                "/sglang.grpc.scheduler.SglangScheduler/Generate",
                metadata.into_headers(),
                frames,
                Some(GENERATE_MAX_DECODING_MESSAGE_SIZE),
            )
            .await?;
            Ok(AbortOnDropStream::new(stream, request_id, self.clone()))
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::channel::testing::refused_endpoint;

    /// The future of each generate call holds a request, inside jemalloc's 640-byte size class; a
    /// field that needs more room is boxed in `build.rs`.
    #[test]
    fn the_request_stays_in_the_640_byte_allocator_class() {
        let bytes = size_of::<proto::GenerateRequest>();
        assert!(bytes <= 640, "an SGLang request is {bytes} bytes");
    }

    #[test]
    fn score_request_uses_unscaled_prefill_only_logprobs() {
        let request = SglangSchedulerClient::build_score_request(
            "score".to_string(),
            vec![1, 2, 3],
            vec![42, 5],
        );
        assert_eq!(request.request_id, "score");
        assert_eq!(request.tokenized.unwrap().input_ids, vec![1, 2, 3]);
        assert_eq!(request.token_ids_logprob, vec![42, 5]);
        assert!(request.return_logprob);
        assert_eq!(request.logprob_start_len, -1);
        assert_eq!(request.top_logprobs_num, 0);
        assert!(!request.stream && !request.require_reasoning);
        let params = request.sampling_params.unwrap();
        assert_eq!(params.max_new_tokens, Some(0));
        assert_eq!(params.temperature, 1.0);
        assert_eq!(params.top_p, 1.0);
        assert_eq!(params.top_k, -1);
        assert_eq!(params.repetition_penalty, 1.0);
        assert_eq!(params.n, 1);
        assert!(params.constraint.is_none() && params.logit_bias.is_empty());
    }

    #[test]
    fn lora_selection_reaches_chat_completion_and_native_generate() {
        for stream in [false, true] {
            let chat = serde_json::from_value(json!({
                "model": "base", "messages": [], "lora_path": "adapter", "stream": stream
            }))
            .unwrap();
            let req = SglangSchedulerClient::build_generate_request_from_chat_parts(
                "chat".into(),
                &chat,
                "hi".into(),
                vec![1],
                Default::default(),
            )
            .unwrap();
            assert_eq!(req.lora_id, "adapter");
            assert_eq!(req.stream, stream);

            let completion = serde_json::from_value(json!({
                "model": "base", "prompt": "hi", "lora_path": "adapter", "stream": stream
            }))
            .unwrap();
            let req = SglangSchedulerClient::build_generate_request_from_completion_parts(
                "completion".into(),
                &completion,
                "hi".into(),
                vec![1],
            )
            .unwrap();
            assert_eq!(req.lora_id, "adapter");
            assert_eq!(req.stream, stream);

            for field in ["lora_path", "lora_id"] {
                let mut body = json!({"text": "hi", "stream": stream});
                body[field] = json!("adapter");
                let req = SglangSchedulerClient::build_plain_generate_request_parts(
                    "native".into(),
                    &serde_json::from_value(body).unwrap(),
                    None,
                    vec![1],
                )
                .unwrap();
                assert_eq!(req.lora_id, "adapter");
                assert_eq!(req.stream, stream);
            }
        }
    }

    #[test]
    fn native_generate_refuses_empty_or_conflicting_lora_selection() {
        for selection in [
            json!({"lora_path": ""}),
            json!({"lora_id": " "}),
            json!({"lora_path": "adapter", "lora_id": "different"}),
        ] {
            let body = serde_json::from_value(selection).unwrap();
            assert!(SglangSchedulerClient::build_plain_generate_request_parts(
                "native".into(),
                &body,
                None,
                vec![1],
            )
            .is_err());
        }
        let body = serde_json::from_value(json!({"text": "hi"})).unwrap();
        assert!(SglangSchedulerClient::build_plain_generate_request_parts(
            "base".into(),
            &body,
            None,
            vec![1],
        )
        .unwrap()
        .lora_id
        .is_empty());
    }

    #[test]
    fn chat_and_completion_sampling_params_carry_logit_bias() {
        let bias = json!({"1": -100, "2": 100});
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}], "logit_bias": bias
        }))
        .expect("a chat request");
        let params = SglangSchedulerClient::build_grpc_sampling_params_from_chat(
            &chat,
            OutputConstraint::default(),
        )
        .expect("build sampling params");
        assert_eq!(params.logit_bias["1"], -100.0);
        assert_eq!(params.logit_bias["2"], 100.0);
        assert_eq!(params.logit_bias.len(), 2);
        let completion: CompletionRequest = serde_json::from_value(json!({
            "model": "m", "prompt": "hi", "logit_bias": bias
        }))
        .expect("a completion request");
        let params = SglangSchedulerClient::build_grpc_sampling_params_from_completion(&completion)
            .expect("build sampling params");
        assert_eq!(params.logit_bias["1"], -100.0);
        assert_eq!(params.logit_bias.len(), 2);
        let plain: CompletionRequest =
            serde_json::from_value(json!({"model": "m", "prompt": "hi"})).expect("a request");
        let params = SglangSchedulerClient::build_grpc_sampling_params_from_completion(&plain)
            .expect("build sampling params");
        assert!(params.logit_bias.is_empty());
    }

    #[test]
    fn chat_and_completion_sampling_params_carry_min_tokens() {
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}], "min_tokens": 30
        }))
        .expect("a chat request");
        let params = SglangSchedulerClient::build_grpc_sampling_params_from_chat(
            &chat,
            OutputConstraint::default(),
        )
        .expect("build sampling params");
        assert_eq!(params.min_new_tokens, 30);
        let completion: CompletionRequest = serde_json::from_value(json!({
            "model": "m", "prompt": "hi", "min_tokens": 30
        }))
        .expect("a completion request");
        let params = SglangSchedulerClient::build_grpc_sampling_params_from_completion(&completion)
            .expect("build sampling params");
        assert_eq!(params.min_new_tokens, 30);
        let unset: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}]
        }))
        .expect("a chat request");
        let params = SglangSchedulerClient::build_grpc_sampling_params_from_chat(
            &unset,
            OutputConstraint::default(),
        )
        .expect("build sampling params");
        assert_eq!(params.min_new_tokens, 0);
    }

    /// An explicit zero is a prefill-only turn, not an unset limit.
    #[test]
    fn completion_max_tokens_zero_reaches_the_proto_as_zero() {
        let scoring: CompletionRequest = serde_json::from_value(json!({
            "model": "m", "prompt": "hi", "echo": true, "logprobs": 1, "max_tokens": 0
        }))
        .expect("a completion request");
        let params = SglangSchedulerClient::build_grpc_sampling_params_from_completion(&scoring)
            .expect("build sampling params");
        assert_eq!(
            params.max_new_tokens,
            Some(0),
            "an explicit zero is prefill only, not an unset limit"
        );
    }

    #[test]
    fn test_scheduler_load_maps_disagg_section() {
        let load = proto::SchedulerLoad {
            dp_rank: 0,
            num_running_reqs: 3,
            disaggregation: Some(proto::DisaggregationMetrics {
                mode: "prefill".to_string(),
                prefill_prealloc_queue_reqs: 2,
                prefill_inflight_queue_reqs: 5,
                decode_prealloc_queue_reqs: 1,
                decode_transfer_queue_reqs: 4,
                decode_retracted_queue_reqs: 7,
                kv_transfer_speed_gb_s: 12.5,
                kv_transfer_latency_ms: 3.25,
            }),
            ..Default::default()
        };

        let snap = openai_protocol::worker::SchedulerLoadSnapshot::from(load);

        assert_eq!(snap.disagg_mode.as_deref(), Some("prefill"));
        assert_eq!(snap.kv_transfer_latency_ms, Some(3.25));
        assert_eq!(snap.kv_transfer_speed_gb_s, Some(12.5));
        assert_eq!(snap.prefill_queue_reqs, Some(7)); // 2 + 5
        assert_eq!(snap.decode_queue_reqs, Some(12)); // 1 + 4 + 7
    }

    #[test]
    fn test_scheduler_load_disagg_absent_is_none() {
        let snap = openai_protocol::worker::SchedulerLoadSnapshot::from(proto::SchedulerLoad {
            num_running_reqs: 1,
            ..Default::default()
        });

        assert!(snap.disagg_mode.is_none());
        assert!(snap.kv_transfer_latency_ms.is_none());
        assert!(snap.prefill_queue_reqs.is_none());
        assert!(snap.decode_queue_reqs.is_none());
    }

    #[test]
    fn test_generate_request_construction() {
        let sampling_params = proto::SamplingParams {
            temperature: 0.7,
            max_new_tokens: Some(128),
            top_p: 0.9,
            top_k: 50,
            stop: vec!["</s>".to_string()],
            ..Default::default()
        };

        let gen_req = proto::GenerateRequest {
            request_id: "test-req-123".to_string(),
            tokenized: Some(proto::TokenizedInput {
                original_text: "Hello world".to_string(),
                input_ids: vec![9906, 1917], // Mock token IDs for "Hello world"
            }),
            sampling_params: Some(sampling_params),
            return_logprob: true,
            logprob_start_len: 0,
            top_logprobs_num: 5,
            ..Default::default()
        };

        assert_eq!(gen_req.request_id, "test-req-123");
        if let Some(ref tokenized) = &gen_req.tokenized {
            assert_eq!(tokenized.original_text, "Hello world");
        }
        assert!(gen_req.return_logprob);
        assert_eq!(gen_req.top_logprobs_num, 5);

        let params = gen_req.sampling_params.unwrap();
        assert_eq!(params.temperature, 0.7);
        assert_eq!(params.max_new_tokens, Some(128));
        assert_eq!(params.stop, vec!["</s>"]);
    }

    #[test]
    fn test_abort_request_construction() {
        let abort_req = proto::AbortRequest {
            request_id: "req-456".to_string(),
            reason: "User canceled".to_string(),
        };
        assert_eq!(abort_req.request_id, "req-456");
        assert_eq!(abort_req.reason, "User canceled");
    }

    #[test]
    fn test_sampling_params_defaults() {
        let params = proto::SamplingParams::default();
        assert_eq!(params.temperature, 0.0);
        assert_eq!(params.top_p, 0.0);
        assert_eq!(params.top_k, 0);
        assert_eq!(params.repetition_penalty, 0.0);
        assert_eq!(params.n, 0);
        assert!(!params.skip_special_tokens);
        assert!(!params.spaces_between_special_tokens);
        assert!(!params.ignore_eos);
        assert!(!params.no_stop_trim);
        assert_eq!(params.max_new_tokens, None);
        assert_eq!(params.stream_interval, None);
        assert_eq!(params.min_p, 0.0);
        assert_eq!(params.frequency_penalty, 0.0);
        assert_eq!(params.presence_penalty, 0.0);
        assert!(params.stop.is_empty());
    }

    #[test]
    fn test_multimodal_inputs() {
        let mm_inputs = proto::MultimodalInputs {
            image_urls: vec!["http://example.com/image.jpg".to_string()],
            video_urls: vec![],
            audio_urls: vec![],
            image_data: vec![],
            video_data: vec![],
            audio_data: vec![],
            modalities: vec!["image".to_string()],
            ..Default::default()
        };

        assert_eq!(mm_inputs.image_urls.len(), 1);
        assert_eq!(mm_inputs.image_urls[0], "http://example.com/image.jpg");
        assert_eq!(mm_inputs.modalities[0], "image");
    }

    #[test]
    fn test_plain_generate_request_forwards_require_reasoning_bool_only() {
        let enabled: GenerateRequest = serde_json::from_value(json!({
            "text": "hello",
            "require_reasoning": true
        }))
        .expect("parse generate request");
        let enabled_proto = SglangSchedulerClient::build_plain_generate_request_parts(
            "enabled".to_string(),
            &enabled,
            Some("hello".into()),
            vec![1],
        )
        .expect("build request");
        assert!(enabled_proto.require_reasoning);

        let disabled: GenerateRequest = serde_json::from_value(json!({
            "text": "hello",
            "require_reasoning": false
        }))
        .expect("parse generate request");
        let disabled_proto = SglangSchedulerClient::build_plain_generate_request_parts(
            "disabled".to_string(),
            &disabled,
            Some("hello".into()),
            vec![1],
        )
        .expect("build request");
        assert!(!disabled_proto.require_reasoning);

        let non_bool: GenerateRequest = serde_json::from_value(json!({
            "text": "hello",
            "require_reasoning": "true"
        }))
        .expect("parse generate request");
        let non_bool_proto = SglangSchedulerClient::build_plain_generate_request_parts(
            "non-bool".to_string(),
            &non_bool,
            Some("hello".into()),
            vec![1],
        )
        .expect("build request");
        assert!(!non_bool_proto.require_reasoning);
    }

    #[test]
    fn test_chat_options_forward_require_reasoning() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .expect("parse chat request");

        let proto = SglangSchedulerClient::build_generate_request_from_chat_parts(
            "chat".to_string(),
            &request,
            "hello".to_string(),
            vec![1],
            SglangGenerateRequestOptions {
                require_reasoning: true,
                ..Default::default()
            },
        )
        .expect("build request");

        assert!(proto.require_reasoning);
    }

    #[test]
    fn thinking_token_budget_requires_a_grammar_or_a_rendered_off_switch() {
        let chat = serde_json::from_value(json!({"model": "m", "messages": [],
            "chat_template_kwargs": {"enable_thinking": false}, "thinking_token_budget": 0}))
        .unwrap();
        let build = |require_reasoning, thinking_disabled| {
            SglangSchedulerClient::build_generate_request_from_chat_parts(
                "budget".into(),
                &chat,
                "hello".into(),
                vec![1],
                SglangGenerateRequestOptions {
                    require_reasoning,
                    thinking_disabled,
                    ..Default::default()
                },
            )
        };
        assert!(build(false, false)
            .unwrap_err()
            .contains("active reasoning grammar"));
        for (require_reasoning, disabled) in [(true, false), (false, true)] {
            let request = build(require_reasoning, disabled).unwrap();
            assert_eq!(request.require_reasoning, require_reasoning);
            assert_eq!(
                request.sampling_params.unwrap().thinking_token_budget,
                Some(0)
            );
        }
    }

    #[test]
    fn test_messages_options_forward_require_reasoning() {
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16
        }))
        .expect("parse messages request");

        let proto = SglangSchedulerClient::build_generate_request_from_messages_parts(
            "messages".to_string(),
            &request,
            "hello".to_string(),
            vec![1],
            SglangGenerateRequestOptions {
                require_reasoning: true,
                ..Default::default()
            },
        )
        .expect("build request");

        assert!(proto.require_reasoning);
    }

    #[test]
    fn test_embed_request() {
        let embed_req = proto::EmbedRequest {
            request_id: "embed-req-202".to_string(),
            tokenized: Some(proto::TokenizedInput {
                original_text: "This is a test sentence for embedding".to_string(),
                input_ids: vec![2028, 374, 264, 1296, 11914, 369, 28537], // Mock token IDs
            }),
            data_parallel_rank: 0,
            ..Default::default()
        };

        assert_eq!(embed_req.request_id, "embed-req-202");
        if let Some(ref tokenized) = &embed_req.tokenized {
            assert_eq!(
                tokenized.original_text,
                "This is a test sentence for embedding"
            );
        }
        assert_eq!(embed_req.data_parallel_rank, 0);
    }

    #[tokio::test]
    async fn connect_fails_on_a_malformed_or_refused_endpoint() {
        let malformed = SglangSchedulerClient::connect("not an endpoint").await;
        assert!(
            malformed.is_err(),
            "a malformed endpoint fails before the dial"
        );
        let refused = refused_endpoint();
        let result = SglangSchedulerClient::connect(&refused.url).await;
        assert!(result.is_err(), "a refused dial fails the connect");
    }

    #[test]
    fn test_tokenized_input() {
        let tokenized = proto::TokenizedInput {
            original_text: "Hello world".to_string(),
            input_ids: vec![1, 15043, 1917, 2],
        };

        assert_eq!(tokenized.original_text, "Hello world");
        assert_eq!(tokenized.input_ids, vec![1, 15043, 1917, 2]);
    }

    #[test]
    fn test_generate_stream_chunk() {
        let chunk = proto::GenerateStreamChunk {
            token_ids: vec![1234, 5678],
            prompt_tokens: 5,
            completion_tokens: 2,
            cached_tokens: 3,
            ..Default::default()
        };

        assert_eq!(chunk.token_ids, vec![1234, 5678]);
        assert_eq!(chunk.prompt_tokens, 5);
        assert_eq!(chunk.completion_tokens, 2);
        assert_eq!(chunk.cached_tokens, 3);
    }

    #[test]
    fn a_response_format_set_aside_leaves_the_tag_as_the_one_constraint() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}}
        }))
        .expect("a chat request");
        let tag = Some(("structural_tag".to_string(), "tag".to_string()));
        let constraint_of = |options: SglangGenerateRequestOptions| {
            SglangSchedulerClient::build_generate_request_from_chat_parts(
                "id".to_string(),
                &request,
                "hi".to_string(),
                vec![1],
                options,
            )
            .expect("built")
            .sampling_params
            .expect("sampling params")
            .constraint
        };

        assert_eq!(
            constraint_of(SglangGenerateRequestOptions {
                tool_call_constraint: tag.clone(),
                ..Default::default()
            }),
            Some(proto::sampling_params::Constraint::JsonSchema(
                r#"{"type":"object"}"#.to_string()
            ))
        );
        assert_eq!(
            constraint_of(SglangGenerateRequestOptions {
                tool_call_constraint: tag,
                format_set_aside: FormatSetAside {
                    response_format: true,
                    grammar: false,
                },
                ..Default::default()
            }),
            Some(proto::sampling_params::Constraint::StructuralTag(
                "tag".to_string()
            ))
        );
    }

    #[test]
    fn constraint_of_maps_each_kind_to_the_engines_variant() {
        use crate::request_fields::ConstraintKind;
        for (kind, expected) in [
            (
                ConstraintKind::JsonSchema,
                proto::sampling_params::Constraint::JsonSchema("v".to_string()),
            ),
            (
                ConstraintKind::Regex,
                proto::sampling_params::Constraint::Regex("v".to_string()),
            ),
            (
                ConstraintKind::Ebnf,
                proto::sampling_params::Constraint::EbnfGrammar("v".to_string()),
            ),
            (
                ConstraintKind::StructuralTag,
                proto::sampling_params::Constraint::StructuralTag("v".to_string()),
            ),
        ] {
            assert_eq!(
                SglangSchedulerClient::constraint_of(Some((kind, "v".to_string()))),
                Some(expected)
            );
        }
        assert_eq!(SglangSchedulerClient::constraint_of(None), None);
    }

    #[test]
    fn decode_limit_covers_managed_manifest_budget() {
        use crate::sglang_managed::Limits;

        assert!(GENERATE_MAX_DECODING_MESSAGE_SIZE > Limits::default().manifest_bytes);
    }

    #[test]
    fn get_loads_response_fails_closed_without_verified_bit() {
        let legacy = proto::GetLoadsResponse {
            dp_rank_count: 1,
            loads: vec![proto::SchedulerLoad {
                dp_rank: 0,
                max_total_num_tokens: 4_000,
                ..Default::default()
            }],
            dp_rank_count_verified: false,
            ..Default::default()
        };
        let legacy_converted = openai_protocol::worker::WorkerLoadResponse::from(legacy);
        assert!(legacy_converted.dp_rank_count_unverified);
        assert_eq!(legacy_converted.verified_dp_rank_count(), None);

        let verified = proto::GetLoadsResponse {
            dp_rank_count: 1,
            loads: vec![proto::SchedulerLoad {
                dp_rank: 0,
                max_total_num_tokens: 4_000,
                ..Default::default()
            }],
            dp_rank_count_verified: true,
            ..Default::default()
        };
        let verified_converted = openai_protocol::worker::WorkerLoadResponse::from(verified);
        assert!(!verified_converted.dp_rank_count_unverified);
        assert_eq!(verified_converted.verified_dp_rank_count(), Some(1));
    }

    #[tokio::test]
    async fn encode_native_lazily_pools_four_sibling_connections_while_keeping_control_plane_on_primary(
    ) {
        use std::{
            collections::{HashMap, HashSet},
            sync::{
                atomic::{AtomicBool, AtomicUsize, Ordering},
                Arc, Mutex,
            },
            time::Duration,
        };

        use smg_worker::worker::EngineDial;
        use tokio::{net::TcpListener, sync::Notify};
        use tonic::codegen::{http, Bytes};

        use crate::NoopTraceInjector;

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback listener");
        let addr = listener.local_addr().expect("listener address");
        let next_conn = Arc::new(AtomicUsize::new(0));
        let paths_by_conn: Arc<Mutex<HashMap<usize, Vec<String>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let held_encode_conns: Arc<Mutex<HashSet<usize>>> = Arc::new(Mutex::new(HashSet::new()));
        let hold_encodes = Arc::new(AtomicBool::new(true));
        let all_four_in_flight = Arc::new(Notify::new());
        let release_encodes = Arc::new(Notify::new());
        let conn_tasks = Arc::new(Mutex::new(Vec::new()));

        let server = {
            let next_conn = Arc::clone(&next_conn);
            let paths_by_conn = Arc::clone(&paths_by_conn);
            let held_encode_conns = Arc::clone(&held_encode_conns);
            let hold_encodes = Arc::clone(&hold_encodes);
            let all_four_in_flight = Arc::clone(&all_four_in_flight);
            let release_encodes = Arc::clone(&release_encodes);
            let conn_tasks = Arc::clone(&conn_tasks);
            #[expect(clippy::disallowed_methods, reason = "test-only peer, aborted on exit")]
            tokio::spawn(async move {
                loop {
                    let (stream, _) = listener.accept().await.expect("accept");
                    let conn_id = next_conn.fetch_add(1, Ordering::SeqCst);
                    let paths = Arc::clone(&paths_by_conn);
                    let held = Arc::clone(&held_encode_conns);
                    let hold = Arc::clone(&hold_encodes);
                    let ready = Arc::clone(&all_four_in_flight);
                    let release = Arc::clone(&release_encodes);
                    #[expect(clippy::disallowed_methods, reason = "test-only peer connection")]
                    let task = tokio::spawn(async move {
                        let mut conn = h2::server::handshake(stream).await.expect("h2 handshake");
                        while let Some(Ok((req, mut respond))) = conn.accept().await {
                            let path = req.uri().path().to_owned();
                            paths
                                .lock()
                                .expect("paths lock")
                                .entry(conn_id)
                                .or_default()
                                .push(path.clone());
                            let should_hold =
                                path.ends_with("/Encode") && hold.load(Ordering::Acquire);
                            if should_hold {
                                let notified = release.notified();
                                tokio::pin!(notified);
                                notified.as_mut().enable();
                                let count = {
                                    let mut set = held.lock().expect("held lock");
                                    set.insert(conn_id);
                                    set.len()
                                };
                                if count == 4 {
                                    ready.notify_waiters();
                                }
                                if hold.load(Ordering::Acquire) {
                                    notified.await;
                                }
                            }
                            let response = http::Response::builder()
                                .status(200)
                                .header("content-type", "application/grpc")
                                .body(())
                                .expect("response");
                            let mut send = respond.send_response(response, false).expect("headers");
                            send.send_data(Bytes::from_static(&[0, 0, 0, 0, 0]), false)
                                .expect("body");
                            let mut trailers = http::HeaderMap::new();
                            trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                            send.send_trailers(trailers).expect("trailers");
                        }
                    });
                    conn_tasks.lock().expect("conn_tasks lock").push(task);
                }
            })
        };

        let client = SglangSchedulerClient::connect_with(
            &format!("grpc://{addr}"),
            Arc::new(NoopTraceInjector),
            &EngineDial::default(),
        )
        .await
        .expect("connect primary channel");
        let pre_init_clone = client.clone();

        client.health_check().await.expect("health_check #1");
        pre_init_clone
            .health_check()
            .await
            .expect("health_check #2");
        assert!(!client.channel().sibling_pool_initialized());
        assert_eq!(next_conn.load(Ordering::SeqCst), 1);

        let make_req = |idx: usize| crate::sglang_encoder_proto::EncodeRequest {
            mm_items: vec![format!("https://example.com/img-{idx}.png")],
            req_id: format!("req-{idx}"),
            num_parts: 1,
            part_idx: 0,
            prefill_host: "127.0.0.1".to_string(),
            modality: "image".to_string(),
            ..Default::default()
        };
        let timeout = Duration::from_secs(5);
        let ready = all_four_in_flight.notified();
        tokio::pin!(ready);
        ready.as_mut().enable();

        let inflight: Vec<_> = (0..4)
            .map(|idx| {
                let target = if idx % 2 == 0 {
                    client.clone()
                } else {
                    pre_init_clone.clone()
                };
                #[expect(clippy::disallowed_methods, reason = "test-only concurrent encode")]
                tokio::spawn(async move { target.encode_native(make_req(idx), timeout).await })
            })
            .collect();

        tokio::time::timeout(timeout, ready)
            .await
            .expect("four distinct sibling connections accept concurrent encodes");
        assert_eq!(held_encode_conns.lock().expect("held lock").len(), 4);

        tokio::time::timeout(timeout, client.health_check())
            .await
            .expect("primary health_check completes while all four encodes are held")
            .expect("health_check #3");

        hold_encodes.store(false, Ordering::Release);
        release_encodes.notify_waiters();
        for task in inflight {
            tokio::time::timeout(timeout, task)
                .await
                .expect("encode finishes after release")
                .expect("join")
                .expect("encode ok");
        }

        for idx in 4..8 {
            let target = if idx % 2 == 0 {
                &client
            } else {
                &pre_init_clone
            };
            target
                .encode_native(make_req(idx), timeout)
                .await
                .expect("reused sibling encode");
        }
        assert!(client.channel().sibling_pool_initialized());
        assert!(pre_init_clone.channel().sibling_pool_initialized());
        assert_eq!(next_conn.load(Ordering::SeqCst), 5);

        let recorded = paths_by_conn.lock().expect("paths lock").clone();
        assert_eq!(recorded.len(), 5);
        assert_eq!(recorded.get(&0).map(Vec::len), Some(3));
        assert!(recorded[&0].iter().all(|p| p.ends_with("/HealthCheck")));
        for sibling_id in 1..=4 {
            let sibling_paths = &recorded[&sibling_id];
            assert_eq!(sibling_paths.len(), 2);
            assert!(sibling_paths.iter().all(|p| p.ends_with("/Encode")));
        }

        server.abort();
        let _ = server.await;
        let tasks = std::mem::take(&mut *conn_tasks.lock().expect("conn_tasks lock"));
        for task in tasks {
            task.abort();
            let _ = task.await;
        }
    }
}
