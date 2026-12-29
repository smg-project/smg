use openai_protocol::{
    chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
    messages::CreateMessageRequest, sampling_params::SamplingParams as GenerateSamplingParams,
};
use serde::Deserialize;
use serde_json::{Map, Value};
use tonic::Request;
use tracing::{debug, warn};

pub use crate::abort_on_drop::RANKED_LOGPROBS_HEADER;
use crate::{
    channel::Channel,
    framed::{call_with_frames, vllm_frames},
    request_fields::{
        body_format, completion_constraint, logit_bias_by_token_id, plain_constraint,
        seeded_folded_i32, seeded_i32, stop_strings, ConstraintKind, OutputConstraint,
        PlainSampling,
    },
    BoxedTraceInjector,
};

#[expect(
    clippy::allow_attributes,
    reason = "the generator decides which lints fire, so these allows cannot be expects"
)]
pub mod proto {
    #![allow(clippy::all, clippy::absolute_paths, unused_qualifications)]
    tonic::include_proto!("vllm.grpc.engine");
}

/// Streaming `generate()` response that auto-aborts on drop.
pub type AbortOnDropStream =
    crate::AbortOnDropStream<Box<proto::GenerateResponse>, VllmEngineClient>;

/// gRPC client for the vLLM engine.
#[derive(Clone)]
pub struct VllmEngineClient {
    client: proto::vllm_engine_client::VllmEngineClient<Channel>,
    trace_injector: BoxedTraceInjector,
    channel: Channel,
}

crate::impl_abort_for_drop_with_reason!(VllmEngineClient);

impl VllmEngineClient {
    crate::impl_engine_client_basics!(
        proto,
        proto::vllm_engine_client::VllmEngineClient<Channel>,
        "vLLM",
        "vllm.grpc.engine.VllmEngine",
        proto::vllm_engine_server::SERVICE_NAME
    );

    fn tokenized_request(
        request_id: String,
        original_text: String,
        token_ids: Vec<u32>,
        sampling_params: proto::SamplingParams,
        stream: bool,
        mm_inputs: Option<proto::MultimodalInputs>,
    ) -> proto::GenerateRequest {
        proto::GenerateRequest {
            request_id,
            input: Some(proto::generate_request::Input::Tokenized(
                proto::TokenizedInput {
                    original_text,
                    input_ids: token_ids,
                },
            )),
            sampling_params: Some(sampling_params),
            stream,
            kv_transfer_params: None,
            kv_transfer_params_json: None,
            data_parallel_rank: None,
            mm_inputs,
            media_refs: None,
            extra_mm_inputs: Vec::new(),
            ..Default::default()
        }
    }

    crate::impl_abort_without_reason!(proto);

    crate::impl_admin_ops!();
    crate::impl_get_tokenizer!();
    crate::impl_subscribe_kv_events!();

    /// Get load metrics from the vLLM engine.
    pub async fn get_loads(
        &self,
        include: Vec<String>,
    ) -> Result<proto::GetLoadsResponse, tonic::Status> {
        debug!("Requesting vLLM load metrics");
        let request = Request::new(proto::GetLoadsRequest {
            dp_rank: None,
            include,
        });

        let mut client = self.client.clone();
        let response = client.get_loads(request).await?;
        debug!("vLLM load metrics response received");
        Ok(response.into_inner())
    }

    /// Build a single vLLM GenerateRequest from OpenAI ChatCompletionRequest.
    pub fn build_generate_request_from_chat(
        request_id: String,
        body: &ChatCompletionRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        multimodal_inputs: Option<proto::MultimodalInputs>,
        constraint: OutputConstraint,
    ) -> Result<proto::GenerateRequest, String> {
        let sampling_params = Self::build_grpc_sampling_params_from_chat(body, constraint)?;

        Ok(Self::tokenized_request(
            request_id,
            processed_text,
            token_ids,
            sampling_params,
            body.stream,
            multimodal_inputs,
        ))
    }

    /// Build a basic GenerateRequest from the vLLM spec GenerateRequest.
    pub fn build_plain_generate_request(
        request_id: String,
        body: &GenerateRequest,
        original_text: Option<String>,
        token_ids: Vec<u32>,
    ) -> Result<proto::GenerateRequest, String> {
        let sampling_params =
            Self::build_sampling_params_from_plain(body.sampling_params.as_ref())?;

        Ok(Self::tokenized_request(
            request_id,
            original_text.unwrap_or_default(),
            token_ids,
            sampling_params,
            body.stream,
            None,
        ))
    }

    #[expect(
        deprecated,
        reason = "ChatCompletionRequest.seed is marked Legacy by openai-protocol, but vLLM still honors it"
    )]
    fn build_grpc_sampling_params_from_chat(
        request: &ChatCompletionRequest,
        constraint: OutputConstraint,
    ) -> Result<proto::SamplingParams, String> {
        let stop_sequences = stop_strings(request.stop.as_ref());

        let max_tokens = request.output_token_cap();

        // Hardcode to true: gRPC backends return raw token IDs, not decoded text.
        // Detokenization happens on the SMG Rust side (StopDecoder/Sequence).
        let skip_special_tokens = true;

        // Map logprobs: if request.logprobs is true, use top_logprobs value (or 1 if not specified)
        // OpenAI API only exposes output logprobs, not prompt logprobs, for chat completions
        let logprobs = if request.logprobs {
            Some(request.top_logprobs.unwrap_or(1).min(20) as i32)
        } else {
            None
        };

        Ok(proto::SamplingParams {
            temperature: request.temperature,
            top_p: request.top_p.unwrap_or(1.0),
            top_k: request.top_k.map(|v| v.max(0) as u32).unwrap_or(0), // 0 means disabled in vLLM
            min_p: request.min_p.unwrap_or(0.0),
            frequency_penalty: request.frequency_penalty.unwrap_or(0.0),
            presence_penalty: request.presence_penalty.unwrap_or(0.0),
            repetition_penalty: request.repetition_penalty.unwrap_or(1.0),
            max_tokens,
            min_tokens: request.min_tokens.unwrap_or(0),
            stop: stop_sequences,
            stop_token_ids: request.stop_token_ids.clone().unwrap_or_default(),
            skip_special_tokens,
            spaces_between_special_tokens: true, // Default from Python SamplingParams
            ignore_eos: request.ignore_eos,
            include_stop_str_in_output: request.no_stop_trim,
            n: request.n.unwrap_or(1),
            logprobs,
            logit_bias: logit_bias_by_token_id(request.logit_bias.as_ref()),
            // The proto seed is a signed 32-bit word: `sampling_seed` (u64) wins, bits folded; else
            // `seed` as is when it fits, else folded. Never -1, which the engine reads as "no
            // seed".
            seed: request
                .sampling_seed
                .map(seeded_folded_i32)
                .or_else(|| request.seed.map(seeded_i32)),
            constraint: Self::build_constraint_for_chat(request, constraint)?,
            repetition_detection: repetition_detection(&request.other)?,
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
            constraints.push(proto::sampling_params::Constraint::Grammar(
                ebnf.to_string(),
            ));
        }

        if let Some(regex) = format.regex {
            constraints.push(proto::sampling_params::Constraint::Regex(regex.to_string()));
        }

        // Tool constraint wins over response_format, matching vLLM HTTP behavior where tool calling
        // overrides response_format.
        if let Some((constraint_type, constraint_value)) = tool {
            if !constraints.is_empty() {
                warn!(
                    "Constrained decoding is not compatible with tool calls, using tool constraint"
                );
                constraints.clear();
            }
            let tool_constraint = match constraint_type.as_str() {
                "structural_tag" => {
                    proto::sampling_params::Constraint::StructuralTag(constraint_value)
                }
                "json_schema" => proto::sampling_params::Constraint::JsonSchema(constraint_value),
                "grammar" | "ebnf" => proto::sampling_params::Constraint::Grammar(constraint_value),
                "regex" => proto::sampling_params::Constraint::Regex(constraint_value),
                _ => return Err(format!("Unknown constraint type: {constraint_type}")),
            };
            constraints.push(tool_constraint);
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
                "grammar" | "ebnf" => proto::sampling_params::Constraint::Grammar(constraint_value),
                "regex" => proto::sampling_params::Constraint::Regex(constraint_value),
                _ => return Err(format!("Unknown constraint type: {constraint_type}")),
            };
            Ok(Some(parsed_constraint))
        } else {
            Ok(None)
        }
    }

    /// Build a GenerateRequest from CreateMessageRequest (Anthropic Messages API)
    pub fn build_generate_request_from_messages(
        request_id: String,
        body: &CreateMessageRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        multimodal_inputs: Option<proto::MultimodalInputs>,
        constraint: OutputConstraint,
    ) -> Result<proto::GenerateRequest, String> {
        let sampling_params =
            Self::build_grpc_sampling_params_from_messages(body, constraint.tool)?;

        Ok(Self::tokenized_request(
            request_id,
            processed_text,
            token_ids,
            sampling_params,
            body.stream.unwrap_or(false),
            multimodal_inputs,
        ))
    }

    fn build_grpc_sampling_params_from_messages(
        request: &CreateMessageRequest,
        tool_call_constraint: Option<(String, String)>,
    ) -> Result<proto::SamplingParams, String> {
        let stop_sequences = request.stop_sequences.clone().unwrap_or_default();

        let skip_special_tokens = true;

        Ok(proto::SamplingParams {
            temperature: Some(request.temperature.unwrap_or(1.0) as f32),
            top_p: request.top_p.unwrap_or(1.0) as f32,
            top_k: request.top_k.unwrap_or(0), // 0 means disabled in vLLM
            min_p: 0.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            max_tokens: Some(request.max_tokens),
            stop: stop_sequences,
            stop_token_ids: vec![],
            skip_special_tokens,
            spaces_between_special_tokens: true,
            ignore_eos: false,
            n: 1,
            logprobs: None,
            constraint: Self::build_constraint_for_responses(tool_call_constraint)?,
            ..Default::default()
        })
    }

    pub fn build_generate_request_from_completion(
        request_id: String,
        body: &CompletionRequest,
        original_text: String,
        token_ids: Vec<u32>,
    ) -> Result<proto::GenerateRequest, String> {
        let sampling_params = Self::build_grpc_sampling_params_from_completion(body)?;

        Ok(Self::tokenized_request(
            request_id,
            original_text,
            token_ids,
            sampling_params,
            body.stream,
            None,
        ))
    }

    /// Build an EmbedRequest for embedding/classify endpoints.
    #[expect(
        clippy::unused_self,
        reason = "method receiver kept for consistent public API across gRPC backends"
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
        }
    }

    crate::impl_embed!(proto);

    fn build_grpc_sampling_params_from_completion(
        request: &CompletionRequest,
    ) -> Result<proto::SamplingParams, String> {
        let stop_sequences = stop_strings(request.stop.as_ref());

        let logprobs = request.logprobs.map(|v| v.min(20) as i32);

        let constraint = Self::constraint_of(completion_constraint(request)?);

        Ok(proto::SamplingParams {
            temperature: request.temperature,
            top_p: request.top_p.unwrap_or(1.0),
            top_k: request.top_k.map(|v| v.max(0) as u32).unwrap_or(0),
            min_p: request.min_p.unwrap_or(0.0),
            frequency_penalty: request.frequency_penalty.unwrap_or(0.0),
            presence_penalty: request.presence_penalty.unwrap_or(0.0),
            repetition_penalty: request.repetition_penalty.unwrap_or(1.0),
            max_tokens: request.max_tokens,
            min_tokens: request.min_tokens.unwrap_or(0),
            stop: stop_sequences,
            stop_token_ids: request.stop_token_ids.clone().unwrap_or_default(),
            skip_special_tokens: request.skip_special_tokens,
            spaces_between_special_tokens: true,
            ignore_eos: request.ignore_eos,
            include_stop_str_in_output: request.no_stop_trim,
            n: request.n.unwrap_or(1),
            logprobs,
            logit_bias: logit_bias_by_token_id(request.logit_bias.as_ref()),
            seed: request
                .sampling_seed
                .map(seeded_folded_i32)
                .or_else(|| request.seed.map(seeded_i32)),
            constraint,
            repetition_detection: repetition_detection(&request.other)?,
            ..Default::default()
        })
    }

    fn constraint_of(
        constraint: Option<(ConstraintKind, String)>,
    ) -> Option<proto::sampling_params::Constraint> {
        constraint.map(|(kind, value)| match kind {
            ConstraintKind::JsonSchema => proto::sampling_params::Constraint::JsonSchema(value),
            ConstraintKind::Regex => proto::sampling_params::Constraint::Regex(value),
            ConstraintKind::Ebnf => proto::sampling_params::Constraint::Grammar(value),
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
            temperature: Some(plain.temperature),
            top_p: plain.top_p,
            top_k: plain.top_k.map_or(0, |k| k.max(0) as u32), // 0 means disabled in vLLM
            min_p: plain.min_p.unwrap_or(0.0),
            frequency_penalty: plain.frequency_penalty.unwrap_or(0.0),
            presence_penalty: plain.presence_penalty.unwrap_or(0.0),
            repetition_penalty: plain.repetition_penalty,
            max_tokens: plain.max_new_tokens,
            min_tokens: plain.min_new_tokens.unwrap_or(0),
            stop: plain.stop,
            stop_token_ids: plain.stop_token_ids,
            skip_special_tokens: plain.skip_special_tokens,
            spaces_between_special_tokens: true,
            ignore_eos: plain.ignore_eos,
            include_stop_str_in_output: plain.no_stop_trim,
            n: plain.n,
            // The proto seed is a signed 32-bit word, the plain seed a u64: its bits folded, never -1.
            seed: plain.sampling_seed.map(seeded_folded_i32),
            constraint: match params {
                Some(p) => Self::constraint_of(plain_constraint(p)?),
                None => None,
            },
            ..Default::default()
        })
    }
}

/// vLLM's `repetition_detection`, which the request types keep among their unknown fields.
fn repetition_detection(
    other: &Map<String, Value>,
) -> Result<Option<proto::RepetitionDetectionParams>, String> {
    other.get("repetition_detection").map_or(Ok(None), |rule| {
        Option::deserialize(rule).map_err(|error| format!("repetition_detection: {error}"))
    })
}

// The disaggregation fields stay absent until this wire exposes them.
crate::impl_rank_load_conversions!(proto, values, active_token_usage);

impl VllmEngineClient {
    /// Large inline tensors go as their own body frames; the request becomes frames before the
    /// future exists, and the trace context is injected at the first poll.
    pub fn generate_framed(
        &self,
        req: proto::GenerateRequest,
    ) -> impl std::future::Future<Output = Result<AbortOnDropStream, tonic::Status>> + '_ {
        let request_id = req.request_id.clone();
        let frames = vllm_frames(req);
        async move {
            let frames = frames?;
            let mut carrier = Request::new(());
            if let Err(e) = self.trace_injector.inject(carrier.metadata_mut()) {
                warn!("Failed to inject trace context: {}", e);
            }
            let (metadata, _extensions, ()) = carrier.into_parts();
            let response = call_with_frames::<Box<proto::GenerateResponse>>(
                self.channel(),
                "/vllm.grpc.engine.VllmEngine/Generate",
                metadata.into_headers(),
                frames,
                None,
            )
            .await?;
            Ok(AbortOnDropStream::new(response, request_id, self.clone()))
        }
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::completion::CompletionPrompt;

    use super::*;
    use crate::channel::testing::refused_endpoint;

    fn minimal_completion_request() -> CompletionRequest {
        CompletionRequest {
            model: String::new(),
            prompt: CompletionPrompt::Text(String::new()),
            best_of: None,
            echo: false,
            frequency_penalty: None,
            logit_bias: None,
            logprobs: None,
            max_tokens: None,
            n: None,
            presence_penalty: None,
            seed: None,
            stop: None,
            stream: false,
            stream_options: None,
            suffix: None,
            temperature: None,
            top_p: None,
            user: None,
            top_k: None,
            min_p: None,
            min_tokens: None,
            repetition_penalty: None,
            regex: None,
            ebnf: None,
            json_schema: None,
            stop_token_ids: None,
            no_stop_trim: false,
            ignore_eos: false,
            skip_special_tokens: true,
            lora_path: None,
            session_params: None,
            return_hidden_states: false,
            sampling_seed: None,
            rid: None,
            other: Default::default(),
        }
    }

    #[test]
    fn test_generate_request_construction() {
        let sampling_params = proto::SamplingParams {
            temperature: Some(0.7),
            max_tokens: Some(128),
            top_p: 0.9,
            top_k: 50,
            stop: vec!["</s>".to_string()],
            ..Default::default()
        };

        let gen_req = proto::GenerateRequest {
            request_id: "test-req-123".to_string(),
            input: Some(proto::generate_request::Input::Tokenized(
                proto::TokenizedInput {
                    original_text: "Hello world".to_string(),
                    input_ids: vec![9906, 1917], // Mock token IDs for "Hello world"
                },
            )),
            sampling_params: Some(sampling_params),
            stream: false,
            kv_transfer_params: None,
            kv_transfer_params_json: None,
            data_parallel_rank: None,
            mm_inputs: None,
            media_refs: None,
            extra_mm_inputs: Vec::new(),
            ..Default::default()
        };

        assert_eq!(gen_req.request_id, "test-req-123");
        if let Some(proto::generate_request::Input::Tokenized(ref tokenized)) = gen_req.input {
            assert_eq!(tokenized.original_text, "Hello world");
        }

        let params = gen_req.sampling_params.unwrap();
        assert_eq!(params.temperature, Some(0.7));
        assert_eq!(params.max_tokens, Some(128));
        assert_eq!(params.stop, vec!["</s>"]);
    }

    #[test]
    fn test_abort_request_construction() {
        let abort_req = proto::AbortRequest {
            request_ids: vec!["req-456".to_string(), "req-789".to_string()],
        };
        assert_eq!(abort_req.request_ids, vec!["req-456", "req-789"]);
    }

    #[test]
    fn plain_sampling_seed_reaches_the_proto_seed_folded() {
        let seeded = |seed| GenerateSamplingParams {
            sampling_seed: seed,
            ..Default::default()
        };
        let seed = |params| {
            VllmEngineClient::build_sampling_params_from_plain(Some(&params))
                .unwrap()
                .seed
        };
        assert_eq!(seed(seeded(Some(7))), Some(7));
        assert_eq!(seed(seeded(Some(1 << 32))), Some(1));
        assert_eq!(seed(seeded(Some(u64::MAX))), Some(0));
        // The fold lands this seed on -1, which the engine reads as "no seed": it is carried as the
        // word's minimum instead.
        assert_eq!(seed(seeded(Some(u64::from(u32::MAX)))), Some(i32::MIN));
        assert_eq!(seed(seeded(None)), None);
    }

    #[test]
    fn chat_and_completion_sampling_seed_reaches_the_engine_request() {
        let chat = |sampling_seed: Option<u64>, seed: Option<i64>| {
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
                "sampling_seed": sampling_seed, "seed": seed
            }))
            .expect("a chat request");
            VllmEngineClient::build_grpc_sampling_params_from_chat(
                &request,
                OutputConstraint::default(),
            )
            .expect("build sampling params")
            .seed
        };
        let completion = |sampling_seed: Option<u64>, seed: Option<i64>| {
            let request: CompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "prompt": "hi", "sampling_seed": sampling_seed, "seed": seed
            }))
            .expect("a completion request");
            VllmEngineClient::build_grpc_sampling_params_from_completion(&request)
                .expect("build sampling params")
                .seed
        };
        let both =
            |sampling_seed, seed| (chat(sampling_seed, seed), completion(sampling_seed, seed));
        assert_eq!(both(Some(7), None), (Some(7), Some(7)));
        assert_eq!(both(Some(7), Some(42)), (Some(7), Some(7)));
        assert_eq!(both(Some(1 << 32), None), (Some(1), Some(1)));
        assert_eq!(both(None, Some(42)), (Some(42), Some(42)));
        assert_eq!(both(None, None), (None, None));
    }

    #[test]
    fn test_sampling_params_defaults() {
        let params = proto::SamplingParams::default();
        assert_eq!(params.temperature, None);
        assert_eq!(params.top_p, 0.0);
        assert_eq!(params.top_k, 0);
        assert_eq!(params.repetition_penalty, 0.0);
        assert_eq!(params.n, 0);
        assert!(!params.skip_special_tokens);
        assert!(!params.spaces_between_special_tokens);
        assert!(!params.ignore_eos);
        assert!(!params.include_stop_str_in_output);
        assert_eq!(params.max_tokens, None);
        assert_eq!(params.logprobs, None);
        assert_eq!(params.min_p, 0.0);
        assert_eq!(params.frequency_penalty, 0.0);
        assert_eq!(params.presence_penalty, 0.0);
        assert!(params.stop.is_empty());
    }

    #[test]
    #[expect(
        deprecated,
        reason = "ChatCompletionRequest.seed is marked Legacy by openai-protocol, but vLLM still honors it"
    )]
    fn test_chat_sampling_params_seed_is_passed_through() {
        let request = ChatCompletionRequest {
            seed: Some(42),
            ..Default::default()
        };
        let params = VllmEngineClient::build_grpc_sampling_params_from_chat(
            &request,
            OutputConstraint::default(),
        )
        .expect("build sampling params");
        assert_eq!(params.seed, Some(42));

        let unset = ChatCompletionRequest {
            seed: None,
            ..Default::default()
        };
        let unset_params = VllmEngineClient::build_grpc_sampling_params_from_chat(
            &unset,
            OutputConstraint::default(),
        )
        .expect("build sampling params");
        assert_eq!(unset_params.seed, None);

        // A wide seed is folded, not clamped, so wide seeds do not all land on one value.
        let huge = ChatCompletionRequest {
            seed: Some(i64::MAX),
            ..Default::default()
        };
        let huge_params = VllmEngineClient::build_grpc_sampling_params_from_chat(
            &huge,
            OutputConstraint::default(),
        )
        .expect("build sampling params");
        assert_eq!(huge_params.seed, Some(i32::MIN));
        let next = ChatCompletionRequest {
            seed: Some(i64::MAX - 1),
            ..Default::default()
        };
        let next_params = VllmEngineClient::build_grpc_sampling_params_from_chat(
            &next,
            OutputConstraint::default(),
        )
        .expect("build sampling params");
        assert_eq!(next_params.seed, Some(i32::MIN + 1));
        // The engine reads -1 as "no seed": a public -1, and a seed that folds to it, are carried
        // as the word's minimum instead, so the request stays seeded.
        for seed in [-1, i64::from(u32::MAX)] {
            let sentinel = ChatCompletionRequest {
                seed: Some(seed),
                ..Default::default()
            };
            let sentinel_params = VllmEngineClient::build_grpc_sampling_params_from_chat(
                &sentinel,
                OutputConstraint::default(),
            )
            .expect("build sampling params");
            assert_eq!(sentinel_params.seed, Some(i32::MIN), "{seed}");
        }
    }

    #[test]
    fn test_completion_sampling_params_seed_is_passed_through() {
        let request = CompletionRequest {
            seed: Some(42),
            ..minimal_completion_request()
        };
        let params = VllmEngineClient::build_grpc_sampling_params_from_completion(&request)
            .expect("build sampling params");
        assert_eq!(params.seed, Some(42));

        let unset = CompletionRequest {
            seed: None,
            ..minimal_completion_request()
        };
        let unset_params = VllmEngineClient::build_grpc_sampling_params_from_completion(&unset)
            .expect("build sampling params");
        assert_eq!(unset_params.seed, None);

        let huge = CompletionRequest {
            seed: Some(i64::MAX),
            ..minimal_completion_request()
        };
        let huge_params = VllmEngineClient::build_grpc_sampling_params_from_completion(&huge)
            .expect("build sampling params");
        assert_eq!(huge_params.seed, Some(i32::MIN));
        let next = CompletionRequest {
            seed: Some(i64::MAX - 1),
            ..minimal_completion_request()
        };
        let next_params = VllmEngineClient::build_grpc_sampling_params_from_completion(&next)
            .expect("build sampling params");
        assert_eq!(next_params.seed, Some(i32::MIN + 1));
        for seed in [-1, i64::from(u32::MAX)] {
            let sentinel = CompletionRequest {
                seed: Some(seed),
                ..minimal_completion_request()
            };
            let sentinel_params =
                VllmEngineClient::build_grpc_sampling_params_from_completion(&sentinel)
                    .expect("build sampling params");
            assert_eq!(sentinel_params.seed, Some(i32::MIN), "{seed}");
        }
    }

    #[test]
    fn chat_and_completion_sampling_params_carry_logit_bias() {
        let bias: std::collections::HashMap<String, f32> =
            [("1".to_string(), -100.0), ("2".to_string(), 100.0)].into();
        let chat = ChatCompletionRequest {
            logit_bias: Some(bias.clone()),
            ..Default::default()
        };
        let params = VllmEngineClient::build_grpc_sampling_params_from_chat(
            &chat,
            OutputConstraint::default(),
        )
        .expect("build sampling params");
        assert_eq!(params.logit_bias, [(1, -100.0), (2, 100.0)].into());
        let completion = CompletionRequest {
            logit_bias: Some(bias),
            ..minimal_completion_request()
        };
        let params = VllmEngineClient::build_grpc_sampling_params_from_completion(&completion)
            .expect("build sampling params");
        assert_eq!(params.logit_bias, [(1, -100.0), (2, 100.0)].into());
        let params = VllmEngineClient::build_grpc_sampling_params_from_completion(
            &minimal_completion_request(),
        )
        .expect("build sampling params");
        assert!(params.logit_bias.is_empty());
    }

    #[test]
    fn chat_and_completion_sampling_params_carry_min_tokens() {
        let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}], "min_tokens": 30
        }))
        .expect("a chat request");
        let params = VllmEngineClient::build_grpc_sampling_params_from_chat(
            &chat,
            OutputConstraint::default(),
        )
        .expect("build sampling params");
        assert_eq!(params.min_tokens, 30);
        let completion: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "prompt": "hi", "min_tokens": 30
        }))
        .expect("a completion request");
        let params = VllmEngineClient::build_grpc_sampling_params_from_completion(&completion)
            .expect("build sampling params");
        assert_eq!(params.min_tokens, 30);
        let params = VllmEngineClient::build_grpc_sampling_params_from_chat(
            &ChatCompletionRequest::default(),
            OutputConstraint::default(),
        )
        .expect("build sampling params");
        assert_eq!(params.min_tokens, 0);
    }

    fn sampling_with_repetition_detection(
        value: Value,
    ) -> [Result<proto::SamplingParams, String>; 2] {
        let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "repetition_detection": value.clone()
        }))
        .expect("a chat request");
        let completion: CompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "prompt": "hi", "repetition_detection": value
        }))
        .expect("a completion request");
        [
            VllmEngineClient::build_grpc_sampling_params_from_chat(
                &chat,
                OutputConstraint::default(),
            ),
            VllmEngineClient::build_grpc_sampling_params_from_completion(&completion),
        ]
    }

    #[test]
    fn chat_and_completion_sampling_params_carry_repetition_detection() {
        let rule = |max_pattern_size, min_pattern_size, min_count| {
            Some(proto::RepetitionDetectionParams {
                max_pattern_size,
                min_pattern_size,
                min_count,
            })
        };
        for (value, expected) in [
            (
                serde_json::json!({"max_pattern_size": 128, "min_pattern_size": 4, "min_count": 8}),
                rule(128, 4, 8),
            ),
            (
                serde_json::json!({"max_pattern_size": 128, "min_count": 8}),
                rule(128, 0, 8),
            ),
            (serde_json::json!({}), rule(0, 0, 0)),
            (Value::Null, None),
        ] {
            for params in sampling_with_repetition_detection(value.clone()) {
                let params = params.expect("build sampling params");
                assert_eq!(params.repetition_detection, expected, "{value}");
            }
        }
    }

    #[test]
    fn a_malformed_repetition_detection_is_refused() {
        for value in [
            serde_json::json!(true),
            serde_json::json!({"max_pattern_size": -1, "min_count": 8}),
            serde_json::json!({"max_pattern_size": "128", "min_count": 8}),
        ] {
            for params in sampling_with_repetition_detection(value.clone()) {
                let error = params.expect_err("refused");
                assert!(
                    error.starts_with("repetition_detection"),
                    "{value}: {error}"
                );
            }
        }
    }

    #[test]
    fn test_completion_sampling_params_pass_up_to_20_logprobs() {
        for (logprobs, expected) in [(0, 0), (5, 5), (20, 20)] {
            let request = CompletionRequest {
                logprobs: Some(logprobs),
                ..minimal_completion_request()
            };
            let params = VllmEngineClient::build_grpc_sampling_params_from_completion(&request)
                .expect("build sampling params");
            assert_eq!(params.logprobs, Some(expected));
        }
    }

    #[test]
    fn test_embed_request() {
        let embed_req = proto::EmbedRequest {
            request_id: "embed-req-202".to_string(),
            tokenized: Some(proto::TokenizedInput {
                original_text: "This is a test sentence for embedding".to_string(),
                input_ids: vec![2028, 374, 264, 1296, 11914, 369, 28537], // Mock token IDs
            }),
        };

        assert_eq!(embed_req.request_id, "embed-req-202");
        if let Some(ref tokenized) = &embed_req.tokenized {
            assert_eq!(
                tokenized.original_text,
                "This is a test sentence for embedding"
            );
        }
    }

    #[tokio::test]
    async fn connect_fails_on_a_malformed_or_refused_endpoint() {
        let malformed = VllmEngineClient::connect("not an endpoint").await;
        assert!(
            malformed.is_err(),
            "a malformed endpoint fails before the dial"
        );
        let refused = refused_endpoint();
        let result = VllmEngineClient::connect(&refused.url).await;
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
            output_logprobs: None,
            input_logprobs: None,
            index: 0,
        };

        assert_eq!(chunk.token_ids, vec![1234, 5678]);
        assert_eq!(chunk.prompt_tokens, 5);
        assert_eq!(chunk.completion_tokens, 2);
        assert_eq!(chunk.cached_tokens, 3);
        assert_eq!(chunk.index, 0);
    }

    #[test]
    fn a_format_field_set_aside_reads_as_absent() {
        use crate::request_fields::FormatSetAside;
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "regex": "[a-z]+"
        }))
        .expect("a chat request");

        let read = VllmEngineClient::build_grpc_sampling_params_from_chat(
            &request,
            OutputConstraint::default(),
        )
        .expect("params");
        assert_eq!(
            read.constraint,
            Some(proto::sampling_params::Constraint::Regex(
                "[a-z]+".to_string()
            ))
        );

        let set_aside = VllmEngineClient::build_grpc_sampling_params_from_chat(
            &request,
            OutputConstraint {
                tool: None,
                set_aside: FormatSetAside {
                    response_format: false,
                    grammar: true,
                },
            },
        )
        .expect("params");
        assert_eq!(
            set_aside.constraint, None,
            "a grammar set aside is not read"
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
                proto::sampling_params::Constraint::Grammar("v".to_string()),
            ),
            (
                ConstraintKind::StructuralTag,
                proto::sampling_params::Constraint::StructuralTag("v".to_string()),
            ),
        ] {
            assert_eq!(
                VllmEngineClient::constraint_of(Some((kind, "v".to_string()))),
                Some(expected)
            );
        }
        assert_eq!(VllmEngineClient::constraint_of(None), None);
    }
}
