use openai_protocol::{
    chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
    messages::CreateMessageRequest, sampling_params::SamplingParams as GenerateSamplingParams,
};

use crate::{
    channel::Channel,
    request_fields::{
        logit_bias_by_token_id, non_negative_folded_i32, non_negative_seed_i32, OutputConstraint,
    },
    BoxedTraceInjector,
};

#[expect(
    clippy::allow_attributes,
    reason = "the generator decides which lints fire, so these allows cannot be expects"
)]
pub mod proto {
    #![allow(clippy::all, clippy::absolute_paths, unused_qualifications)]
    tonic::include_proto!("mlx.grpc.engine");
}

/// Streaming `generate()` response that auto-aborts on drop.
pub type AbortOnDropStream =
    crate::AbortOnDropStream<Box<proto::GenerateResponse>, MlxEngineClient>;

/// gRPC client for MLX engine.
#[derive(Clone)]
pub struct MlxEngineClient {
    client: proto::mlx_engine_client::MlxEngineClient<Channel>,
    trace_injector: BoxedTraceInjector,
    channel: Channel,
}

crate::impl_abort_for_drop_with_reason!(MlxEngineClient);

impl MlxEngineClient {
    crate::impl_engine_client_basics!(
        proto,
        proto::mlx_engine_client::MlxEngineClient<Channel>,
        "MLX",
        "mlx.grpc.engine.MlxEngine",
        proto::mlx_engine_server::SERVICE_NAME
    );

    crate::impl_abort_without_reason!(proto);

    crate::impl_get_tokenizer!();

    // TODO(mlx): convert stop strings to token IDs in the preparation stage and pass them as
    // `stop_token_ids`.

    fn reject_constraint(constraint: Option<&(String, String)>) -> Result<(), String> {
        if let Some((kind, _)) = constraint {
            return Err(format!(
                "MLX backend does not support structured output constraint: {kind}"
            ));
        }
        Ok(())
    }

    fn reject_n(n: Option<u32>) -> Result<(), String> {
        if n.is_some_and(|n| n > 1) {
            return Err("MLX backend does not support n > 1 (parallel samples)".to_string());
        }
        Ok(())
    }

    fn reject_stop_strings(has_stop_strings: bool) -> Result<(), String> {
        if has_stop_strings {
            return Err("MLX backend does not support string stop sequences".to_string());
        }
        Ok(())
    }

    fn reject_response_format(has_response_format: bool) -> Result<(), String> {
        if has_response_format {
            return Err(
                "MLX backend does not support response_format (structured outputs)".to_string(),
            );
        }
        Ok(())
    }

    fn reject_if_any_constraint(
        json_schema: Option<&String>,
        regex: Option<&String>,
        ebnf: Option<&String>,
    ) -> Result<(), String> {
        if json_schema.is_some() || regex.is_some() || ebnf.is_some() {
            return Err("MLX backend does not support structured output constraints".to_string());
        }
        Ok(())
    }

    /// Build an MLX generate request from a chat completion request; an error when it asks for
    /// what MLX does not support, such as `n`, stop strings, a tool constraint or response format.
    #[expect(
        clippy::unused_self,
        reason = "method receiver kept for consistent public API across gRPC backends"
    )]
    pub fn build_generate_request_from_chat(
        &self,
        request_id: String,
        body: &ChatCompletionRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        constraint: OutputConstraint,
    ) -> Result<proto::GenerateRequest, String> {
        Self::reject_constraint(constraint.tool.as_ref())?;
        Self::reject_n(body.n)?;
        Self::reject_stop_strings(body.stop.as_ref().is_some_and(|s| !s.is_empty()))?;
        Self::reject_response_format(
            body.response_format.is_some() && !constraint.set_aside.response_format,
        )?;

        let sampling_params = Self::build_sampling_params_from_chat(body);
        Ok(Self::make_generate_request(
            request_id,
            processed_text,
            token_ids,
            sampling_params,
            body.stream,
        ))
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
        Self::reject_n(body.n)?;
        Self::reject_stop_strings(body.stop.as_ref().is_some_and(|s| !s.is_empty()))?;
        Self::reject_if_any_constraint(
            body.json_schema.as_ref(),
            body.regex.as_ref(),
            body.ebnf.as_ref(),
        )?;

        let sampling_params = Self::build_sampling_params_from_completion(body);
        Ok(Self::make_generate_request(
            request_id,
            original_text,
            token_ids,
            sampling_params,
            body.stream,
        ))
    }

    /// Build an MLX generate request from an Anthropic Messages request; an error when it asks
    /// for a tool constraint or stop sequences, which MLX does not support.
    #[expect(
        clippy::unused_self,
        reason = "method receiver kept for consistent public API across gRPC backends"
    )]
    pub fn build_generate_request_from_messages(
        &self,
        request_id: String,
        body: &CreateMessageRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        constraint: OutputConstraint,
    ) -> Result<proto::GenerateRequest, String> {
        Self::reject_constraint(constraint.tool.as_ref())?;
        Self::reject_stop_strings(body.stop_sequences.as_ref().is_some_and(|s| !s.is_empty()))?;

        let sampling_params = Self::build_sampling_params_from_messages(body);
        Ok(Self::make_generate_request(
            request_id,
            processed_text,
            token_ids,
            sampling_params,
            body.stream.unwrap_or(false),
        ))
    }

    /// Build an MLX generate request from a native generate request; an error when it asks for what
    /// MLX does not support, such as `n`, stop strings or a constraint.
    #[expect(
        clippy::unused_self,
        reason = "method receiver kept for consistent public API across gRPC backends"
    )]
    pub fn build_plain_generate_request(
        &self,
        request_id: String,
        body: &GenerateRequest,
        original_text: Option<String>,
        token_ids: Vec<u32>,
    ) -> Result<proto::GenerateRequest, String> {
        if let Some(ref sp) = body.sampling_params {
            Self::reject_n(sp.n)?;
            Self::reject_stop_strings(sp.stop.as_ref().is_some_and(|s| !s.is_empty()))?;
            Self::reject_if_any_constraint(
                sp.json_schema.as_ref(),
                sp.regex.as_ref(),
                sp.ebnf.as_ref(),
            )?;
        }

        let sampling_params = Self::build_sampling_params_from_plain(body.sampling_params.as_ref());
        Ok(Self::make_generate_request(
            request_id,
            original_text.unwrap_or_default(),
            token_ids,
            sampling_params,
            body.stream,
        ))
    }

    fn make_generate_request(
        request_id: String,
        text: String,
        token_ids: Vec<u32>,
        sampling_params: proto::SamplingParams,
        stream: bool,
    ) -> proto::GenerateRequest {
        proto::GenerateRequest {
            request_id,
            input: Some(proto::generate_request::Input::Tokenized(
                proto::TokenizedInput {
                    original_text: text,
                    input_ids: token_ids,
                },
            )),
            sampling_params: Some(sampling_params),
            stream,
        }
    }

    /// The MLX servicer returns no logprobs at all for a count of zero, so a request for the
    /// sampled token's logprob alone asks it for one candidate. The gateway cuts each answer to
    /// the count the client asked for.
    fn at_least_one_candidate(count: i32) -> i32 {
        count.max(1)
    }

    #[expect(deprecated, reason = "seed is legacy but still forwarded to backends")]
    fn build_sampling_params_from_chat(request: &ChatCompletionRequest) -> proto::SamplingParams {
        let logprobs = if request.logprobs {
            Some(request.top_logprobs.unwrap_or(1).min(20) as i32)
        } else {
            None
        };

        proto::SamplingParams {
            temperature: request.temperature,
            top_p: request.top_p.unwrap_or(1.0),
            top_k: request.top_k.map(|v| v.max(0) as u32).unwrap_or(0),
            min_p: request.min_p.unwrap_or(0.0),
            frequency_penalty: request.frequency_penalty.unwrap_or(0.0),
            presence_penalty: request.presence_penalty.unwrap_or(0.0),
            repetition_penalty: request.repetition_penalty.unwrap_or(1.0),
            max_tokens: request.output_token_cap(),
            stop_token_ids: request.stop_token_ids.clone().unwrap_or_default(),
            ignore_eos: request.ignore_eos,
            logprobs: logprobs.map(Self::at_least_one_candidate),
            logit_bias: logit_bias_by_token_id(request.logit_bias.as_ref()),
            // The engine behind this wire seeds an unsigned word: never a negative value.
            seed: request
                .sampling_seed
                .map(non_negative_folded_i32)
                .or_else(|| request.seed.map(non_negative_seed_i32)),
        }
    }

    fn build_sampling_params_from_completion(request: &CompletionRequest) -> proto::SamplingParams {
        let logprobs = request.logprobs.map(|v| v.min(20) as i32);

        proto::SamplingParams {
            temperature: request.temperature,
            top_p: request.top_p.unwrap_or(1.0),
            top_k: request.top_k.map(|v| v.max(0) as u32).unwrap_or(0),
            min_p: request.min_p.unwrap_or(0.0),
            frequency_penalty: request.frequency_penalty.unwrap_or(0.0),
            presence_penalty: request.presence_penalty.unwrap_or(0.0),
            repetition_penalty: request.repetition_penalty.unwrap_or(1.0),
            max_tokens: request.max_tokens,
            stop_token_ids: request.stop_token_ids.clone().unwrap_or_default(),
            ignore_eos: request.ignore_eos,
            logprobs: logprobs.map(Self::at_least_one_candidate),
            logit_bias: logit_bias_by_token_id(request.logit_bias.as_ref()),
            seed: request
                .sampling_seed
                .map(non_negative_folded_i32)
                .or_else(|| request.seed.map(non_negative_seed_i32)),
        }
    }

    fn build_sampling_params_from_messages(
        request: &CreateMessageRequest,
    ) -> proto::SamplingParams {
        proto::SamplingParams {
            temperature: Some(request.temperature.unwrap_or(1.0) as f32),
            top_p: request.top_p.unwrap_or(1.0) as f32,
            top_k: request.top_k.unwrap_or(0),
            max_tokens: Some(request.max_tokens),
            repetition_penalty: 1.0, // 1.0 = no penalty (0.0 would penalize everything)
            ..Default::default()
        }
    }

    fn build_sampling_params_from_plain(
        params: Option<&GenerateSamplingParams>,
    ) -> proto::SamplingParams {
        let mut sampling = proto::SamplingParams {
            temperature: Some(1.0),
            top_p: 1.0,
            repetition_penalty: 1.0, // 1.0 = no penalty
            ..Default::default()
        };

        let Some(p) = params else {
            return sampling;
        };

        if let Some(val) = p.temperature {
            sampling.temperature = Some(val);
        }
        if let Some(val) = p.top_p {
            sampling.top_p = val;
        }
        if let Some(val) = p.top_k {
            sampling.top_k = val.max(0) as u32;
        }
        if let Some(val) = p.frequency_penalty {
            sampling.frequency_penalty = val;
        }
        if let Some(val) = p.presence_penalty {
            sampling.presence_penalty = val;
        }
        if let Some(val) = p.repetition_penalty {
            sampling.repetition_penalty = val;
        }
        if let Some(val) = p.min_p {
            sampling.min_p = val;
        }
        if let Some(val) = p.ignore_eos {
            sampling.ignore_eos = val;
        }
        if let Some(stop_token_ids) = &p.stop_token_ids {
            sampling.stop_token_ids.clone_from(stop_token_ids);
        }
        if let Some(max_new_tokens) = p.max_new_tokens {
            sampling.max_tokens = Some(max_new_tokens);
        }
        if let Some(seed) = p.sampling_seed {
            sampling.seed = Some(non_negative_folded_i32(seed));
        }

        sampling
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channel::testing::refused_endpoint;

    #[test]
    fn plain_sampling_seed_reaches_the_wire_non_negative() {
        let seeded = |seed| GenerateSamplingParams {
            sampling_seed: seed,
            ..Default::default()
        };
        let plain =
            |seed| MlxEngineClient::build_sampling_params_from_plain(Some(&seeded(seed))).seed;
        assert_eq!(plain(Some(7)), Some(7));
        assert_eq!(plain(Some(u64::MAX)), Some(0));
        assert_eq!(plain(Some(1 << 31)), Some(0));
        assert_eq!(plain(None), None);
    }

    #[test]
    #[expect(deprecated, reason = "seed is legacy but still forwarded to backends")]
    fn legacy_seed_reaches_the_wire_non_negative() {
        let chat = |seed| {
            MlxEngineClient::build_sampling_params_from_chat(&ChatCompletionRequest {
                seed,
                ..Default::default()
            })
            .seed
        };
        assert_eq!(chat(Some(42)), Some(42));
        assert_eq!(chat(Some(-1)), Some(i32::MAX));
        assert_eq!(chat(Some(i64::MAX)), Some(0));
        assert_eq!(chat(Some(1 << 31)), Some(0));
        assert_eq!(chat(None), None);
    }

    #[test]
    fn chat_and_completion_sampling_seed_reaches_the_engine_request() {
        let chat = |sampling_seed: Option<u64>, seed: Option<i64>| {
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
                "sampling_seed": sampling_seed, "seed": seed
            }))
            .expect("a chat request");
            MlxEngineClient::build_sampling_params_from_chat(&request).seed
        };
        let completion = |sampling_seed: Option<u64>, seed: Option<i64>| {
            let request: CompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "prompt": "hi", "sampling_seed": sampling_seed, "seed": seed
            }))
            .expect("a completion request");
            MlxEngineClient::build_sampling_params_from_completion(&request).seed
        };
        let both =
            |sampling_seed, seed| (chat(sampling_seed, seed), completion(sampling_seed, seed));
        assert_eq!(both(Some(7), None), (Some(7), Some(7)));
        assert_eq!(both(Some(7), Some(42)), (Some(7), Some(7)));
        assert_eq!(both(Some(u64::MAX), None), (Some(0), Some(0)));
        assert_eq!(both(None, Some(42)), (Some(42), Some(42)));
        assert_eq!(both(None, None), (None, None));
    }

    #[test]
    fn zero_alternatives_still_asks_the_engine_for_the_sampled_logprob() {
        let chat = |logprobs: bool, top_logprobs: Option<u32>| {
            let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "messages": [{"role": "user", "content": "hi"}],
                "logprobs": logprobs, "top_logprobs": top_logprobs
            }))
            .expect("a chat request");
            MlxEngineClient::build_sampling_params_from_chat(&request).logprobs
        };
        let completion = |logprobs: Option<u32>| {
            let request: CompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "m", "prompt": "hi", "logprobs": logprobs
            }))
            .expect("a completion request");
            MlxEngineClient::build_sampling_params_from_completion(&request).logprobs
        };
        let both = |count| (chat(true, count), completion(count));
        assert_eq!(both(Some(0)), (Some(1), Some(1)));
        assert_eq!(both(Some(5)), (Some(5), Some(5)));
        assert_eq!(both(None), (Some(1), None));
        assert_eq!(chat(false, None), None);
    }

    #[tokio::test]
    async fn connect_fails_on_a_malformed_or_refused_endpoint() {
        let malformed = MlxEngineClient::connect("not an endpoint").await;
        assert!(
            malformed.is_err(),
            "a malformed endpoint fails before the dial"
        );
        let refused = refused_endpoint();
        let result = MlxEngineClient::connect(&refused.url).await;
        assert!(result.is_err(), "a refused dial fails the connect");
    }
}
