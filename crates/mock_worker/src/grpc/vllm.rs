use std::{pin::Pin, sync::Arc};

use futures::{Stream, StreamExt};
use prost::Message;
use serde_json::{json, Value};
use smg_grpc_client::{common_proto as common, vllm_proto as vllm};
use tonic::{Request, Response, Status};
use vllm::{
    generate_response::Response as GenResp,
    vllm_engine_server::{VllmEngine, VllmEngineServer},
};

use super::{
    constraint, media_id, media_identity, media_of, Frame, GenerateInput, LogProbs, Media,
    MediaSpan, MockScheduler, Rendezvous, Shaping, TokenizerStream,
};
use crate::{
    config::{Config, Role},
    drain::InFlight,
    engine::KvEventStream,
    kv_transfer::{override_text, vllm_prefill_transfer_params, PrefillHandoff},
    overrides::WorkerOverrides,
    replay::f32_json,
    script::{self, MatchedStop},
};

const MODEL_INFO_CALL: &str = "/vllm.grpc.engine.VllmEngine/GetModelInfo";
const SERVER_INFO_CALL: &str = "/vllm.grpc.engine.VllmEngine/GetServerInfo";
const TOKENIZER_CALL: &str = "/vllm.grpc.engine.VllmEngine/GetTokenizer";

pub(super) fn recorded_model() -> Option<super::RecordedModel> {
    let recorded = script::recorded_info(MODEL_INFO_CALL)?;
    let info = vllm::GetModelInfoResponse::decode(recorded).ok()?;
    Some(super::RecordedModel {
        max_context_length: i32::try_from(info.max_context_length).unwrap_or(i32::MAX),
        max_req_input_len: info.max_req_input_len,
        vocab_size: i32::try_from(info.vocab_size).unwrap_or(i32::MAX),
        supports_vision: info.supports_vision,
        model_type: info.model_type,
        architectures: info.architectures,
        eos_token_ids: info.eos_token_ids,
        pad_token_id: info.pad_token_id,
        bos_token_id: info.bos_token_id,
        default_sampling_params_json: info.default_sampling_params_json,
    })
}

pub(super) fn asked(request: &vllm::GenerateRequest) -> Value {
    use vllm::sampling_params::Constraint;
    let batches = || request.mm_inputs.iter().chain(&request.extra_mm_inputs);
    let references = || request.media_refs.iter().flat_map(|refs| &refs.items);
    let media: Vec<String> = batches()
        .flat_map(|batch| {
            let unstated = batch.mm_hashes.is_empty().then(|| media_id("", &[]));
            let stated = batch.mm_hashes.iter().map(|hash| media_id(hash, &[]));
            stated.chain(unstated)
        })
        .chain(references().map(|item| {
            let hints = item.item_hints();
            let key = match (
                hints.max_long_side_pixel,
                hints.fps,
                hints.detail.as_deref(),
            ) {
                (None, None, None) => format!("{}\n{}", item.modality, item.url),
                (cap, fps, None) => format!(
                    "{}\n{}\nmax_long_side_pixel={cap:?}\nfps={fps:?}",
                    item.modality, item.url
                ),
                (cap, fps, Some(detail)) => format!(
                    "{}\n{}\nmax_long_side_pixel={cap:?}\nfps={fps:?}\ndetail={detail:?}",
                    item.modality, item.url
                ),
            };
            media_id("", key.as_bytes())
        }))
        .collect();
    let unset = vllm::SamplingParams::default();
    let params = request.sampling_params.as_ref().unwrap_or(&unset);
    let shaping = Shaping {
        min_p: params.min_p,
        frequency_penalty: params.frequency_penalty,
        presence_penalty: params.presence_penalty,
        repetition_penalty: params.repetition_penalty,
        min_new_tokens: params.min_tokens,
        ignore_eos: params.ignore_eos,
        no_stop_trim: params.include_stop_str_in_output,
        logit_bias: (params.logit_bias.iter())
            .map(|(token, bias)| (token.to_string(), *bias))
            .collect(),
        score_ids: &[],
    };
    let mut asked = shaping.join(json!({
        "stream": request.stream,
        "max_new_tokens": params.max_tokens,
        "n": params.n,
        "temperature": params.temperature.map(f32_json),
        "top_p": f32_json(params.top_p),
        "top_k": params.top_k,
        "seed": params.seed,
        "stop": params.stop,
        "stop_token_ids": params.stop_token_ids,
        "logprobs": params.logprobs,
        "media": batches().map(|batch| batch.mm_hashes.len().max(1)).sum::<usize>()
            + references().count(),
        "media_ids": media,
        "constraint": params.constraint.as_ref().map(|c| match c {
            Constraint::JsonSchema(v) => constraint("json_schema", v.as_str()),
            Constraint::Regex(v) => constraint("regex", v.as_str()),
            Constraint::Grammar(v) => constraint("ebnf_grammar", v.as_str()),
            Constraint::StructuralTag(v) => constraint("structural_tag", v.as_str()),
            Constraint::JsonObject(v) => constraint("json_object", *v),
            Constraint::Choice(v) => constraint("choice", v.choices.clone()),
        }),
    }));
    if let Some(fields) = asked.as_object_mut() {
        if params.grammar_from_first_token && params.constraint.is_some() {
            fields.insert("grammar_from_first_token".to_string(), json!(true));
        }
        if let Some(kwargs) = &request.chat_template_kwargs_json {
            match serde_json::from_str::<Value>(kwargs) {
                Ok(parsed) => fields.insert("chat_template_kwargs".to_string(), parsed),
                Err(_) => fields.insert("chat_template_kwargs_json".to_string(), json!(kwargs)),
            };
        }
        if parse_kv_transfer_params(
            request.kv_transfer_params_json.as_deref(),
            request.kv_transfer_params.as_ref(),
        )
        .is_err()
        {
            fields.insert("kv_transfer_params_refused".to_string(), json!(true));
        }
    }
    asked
}

pub(super) type Server = VllmEngineServer<MockScheduler>;
type GenStream = Pin<Box<dyn Stream<Item = Result<vllm::GenerateResponse, Status>> + Send>>;

const SERVER_TYPE: &str = "vllm-grpc";
#[cfg(test)]
const KV_CONNECTOR: &str = "MooncakeConnector";
const EC_CONNECTOR: &str = "ECCPUConnector";
const MOCK_PROCESSOR: &str = "mock";
const MOCK_REF_SCHEMES: &str = "http,https,data";

#[tonic::async_trait]
impl VllmEngine for MockScheduler {
    type GenerateStream = GenStream;
    type SubscribeKvEventsStream = KvEventStream;
    type GetTokenizerStream = TokenizerStream;

    async fn generate(
        &self,
        request: Request<vllm::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        let traceparent = super::trace_context(request.metadata());
        let mut req = request.into_inner();
        let kv_input = parse_kv_transfer_params(
            req.kv_transfer_params_json.as_deref(),
            req.kv_transfer_params.as_ref(),
        )?;
        validate_max_tokens(req.sampling_params.as_ref())?;
        let asked = script::recorded().then(|| asked(&req));
        if self.cfg.role == Some(Role::Encode) {
            let in_flight = InFlight::enter_on(&self.in_flight);
            let request_id = std::mem::take(&mut req.request_id);
            let pin = req.data_parallel_rank;
            let taken = media_taken(&req);
            // Checked before the hooks: a request sent to the wrong pool spends no armed fault.
            let mut complete = encoder_completion(&self.cfg, self.port(), req)?;
            let (finish_error, rank) = self.admit_without_tokens(&request_id, pin).await?;
            if finish_error {
                if let Some(vllm::generate_response::Response::Complete(complete)) =
                    complete.response.as_mut()
                {
                    complete.finish_reason = "error".to_string();
                }
            }
            self.ops.record_encode();
            if !finish_error {
                self.encode_media(rank, &taken).await;
            }
            let stream: GenStream =
                Box::pin(in_flight.until_done(futures::stream::once(async move { Ok(complete) })));
            return Ok(Response::new(stream));
        }
        // Where a batch carries tensors, the i-th hash of each such batch keys its i-th placeholder
        // span; a batch without tensors keys nothing.
        let batches = || req.mm_inputs.iter().chain(&req.extra_mm_inputs);
        let tensors = |batch: &&vllm::MultimodalInputs| {
            batch.pixel_values.is_some() || !batch.model_specific_tensors.is_empty()
        };
        let mut media: Vec<MediaSpan> = batches()
            .filter(tensors)
            .flat_map(|batch| {
                let spans = batch.mm_hashes.iter().zip(&batch.mm_placeholders);
                spans.map(|(hash, span)| MediaSpan {
                    identity: media_identity(hash.as_bytes()),
                    offset: span.offset,
                    length: span.length,
                    slot: batch.im_token_id,
                })
            })
            .collect();
        // Where no batch carries tensors, as on the decode side of a pair, every batch's hashes in
        // order salt the prompt as a whole, folded with its first token into the key of that token.
        let salt = if batches().any(|batch| tensors(&batch)) {
            String::new()
        } else {
            batches()
                .flat_map(|batch| batch.mm_hashes.iter().map(String::as_str))
                .collect::<Vec<_>>()
                .join(",")
        };
        let (prompt_ids, rendered) = match req.input {
            Some(vllm::generate_request::Input::Tokenized(tokenized)) => {
                (tokenized.input_ids, tokenized.original_text)
            }
            // The gateway tokenizes every prompt itself; the mock has no
            // tokenizer on its request path.
            Some(vllm::generate_request::Input::Text(_)) => {
                return Err(Status::invalid_argument(
                    "mock-worker: this wire takes token ids, not a text prompt",
                ));
            }
            None => (Vec::new(), String::new()),
        };
        if let Some(first) = prompt_ids.first().filter(|_| !salt.is_empty()) {
            media.push(MediaSpan {
                identity: media_identity(format!("{first}:{salt}").as_bytes()),
                offset: 0,
                length: 1,
                slot: None,
            });
        }
        let params = req.sampling_params.unwrap_or_default();
        let (rendezvous, kv_json) = match kv_input {
            KvTransferInput::Json(map) => (Rendezvous::Opaque, Some(map)),
            KvTransferInput::Legacy => (Rendezvous::Opaque, None),
            KvTransferInput::None => (Rendezvous::None, None),
        };
        let handoff = PrefillTransfer::from_request(self, &req.request_id, kv_json);
        let frames = self
            .generate_frames(GenerateInput {
                request_id: req.request_id,
                prompt_ids,
                rendered,
                choices: usize::try_from(params.n).unwrap_or(usize::MAX),
                max_new: params.max_tokens,
                stream: req.stream,
                // -1 (all) reads as none beyond the sampled token's own.
                logprobs: params.logprobs.map(|top| usize::try_from(top).unwrap_or(0)),
                score_ids: Vec::new(),
                named_logprobs: params.logprobs.map(i64::from),
                named_score_ids: Vec::new(),
                pin: req.data_parallel_rank,
                rendezvous,
                encode_items: 0,
                media: Box::new(move || media),
                asked,
                traceparent,
            })
            .await?;
        Ok(Response::new(Box::pin(frames.map(move |item| {
            item.map(|frame| response(frame, handoff.as_ref()))
        }))))
    }

    async fn embed(
        &self,
        request: Request<vllm::EmbedRequest>,
    ) -> Result<Response<vllm::EmbedResponse>, Status> {
        let request = request.into_inner();
        let input_ids = request
            .tokenized
            .as_ref()
            .map(|tokenized| tokenized.input_ids.as_slice())
            .unwrap_or(&[]);
        let embedding = super::embedding_of(input_ids);
        Ok(Response::new(vllm::EmbedResponse {
            embedding_dim: embedding.len() as u32,
            embedding,
            prompt_tokens: input_ids.len() as u32,
        }))
    }

    async fn health_check(
        &self,
        _request: Request<vllm::HealthCheckRequest>,
    ) -> Result<Response<vllm::HealthCheckResponse>, Status> {
        let (healthy, message) = self.health();
        Ok(Response::new(vllm::HealthCheckResponse {
            healthy,
            message: message.to_string(),
        }))
    }

    async fn flush_cache(
        &self,
        _request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Ok(Response::new(self.flush_cache_response()))
    }

    async fn start_profile(
        &self,
        request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Ok(Response::new(
            self.start_profile_response(request.into_inner()),
        ))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Ok(Response::new(self.stop_profile_response()))
    }

    async fn abort(
        &self,
        request: Request<vllm::AbortRequest>,
    ) -> Result<Response<vllm::AbortResponse>, Status> {
        for request_id in &request.into_inner().request_ids {
            self.abort_everywhere(request_id);
        }
        Ok(Response::new(vllm::AbortResponse {}))
    }

    async fn get_model_info(
        &self,
        _request: Request<vllm::GetModelInfoRequest>,
    ) -> Result<Response<vllm::GetModelInfoResponse>, Status> {
        self.overrides.model_info().refusal("model info")?;
        if let Some(recorded) = script::recorded_info(MODEL_INFO_CALL) {
            let mut info = vllm::GetModelInfoResponse::decode(recorded)
                .map_err(|e| Status::internal(format!("the recorded model info: {e}")))?;
            if super::own_tokenizer(&self.cfg) {
                info.tokenizer_path = self.cfg.advertised_tokenizer_path().to_string();
            }
            return Ok(Response::new(info));
        }
        let mut info = vllm::GetModelInfoResponse {
            model_path: self.cfg.model_id.clone(),
            is_generation: true,
            max_context_length: self.cfg.context_length,
            vocab_size: 32000,
            // On this wire the field is the servicer's own verdict, so the gateway reads a `false`
            // as one; an encode worker reads as vision-capable unless the admin API says otherwise.
            supports_vision: self
                .overrides
                .info_bool("supports_vision")
                .unwrap_or_else(|| self.cfg.role == Some(Role::Encode)),
            served_model_name: self.cfg.model_id.clone(),
            tokenizer_path: self.cfg.advertised_tokenizer_path().to_string(),
            model_type: "mock".to_string(),
            architectures: vec!["MockForCausalLM".to_string()],
            eos_token_ids: vec![2],
            pad_token_id: 0,
            bos_token_id: 1,
            max_req_input_len: self.cfg.context_length.min(i32::MAX as u32) as i32,
            default_sampling_params_json: self.cfg.default_sampling_params_json.clone(),
        };
        if let Some(model) = super::recorded_model() {
            info.max_context_length = u32::try_from(model.max_context_length).unwrap_or(0);
            info.max_req_input_len = model.max_req_input_len;
            info.vocab_size = u32::try_from(model.vocab_size).unwrap_or(0);
            info.supports_vision = model.supports_vision;
            info.model_type = model.model_type;
            info.architectures = model.architectures;
            info.eos_token_ids = model.eos_token_ids;
            info.pad_token_id = model.pad_token_id;
            info.bos_token_id = model.bos_token_id;
            info.default_sampling_params_json = model.default_sampling_params_json;
        }
        Ok(Response::new(info))
    }

    async fn get_server_info(
        &self,
        _request: Request<vllm::GetServerInfoRequest>,
    ) -> Result<Response<vllm::GetServerInfoResponse>, Status> {
        self.overrides.server_info().refusal("server info")?;
        if let Some(recorded) = script::recorded_info(SERVER_INFO_CALL) {
            return vllm::GetServerInfoResponse::decode(recorded)
                .map(Response::new)
                .map_err(|e| Status::internal(format!("the recorded server info: {e}")));
        }
        let mut info = vllm::GetServerInfoResponse {
            server_type: SERVER_TYPE.to_string(),
            data_parallel_size: i32::try_from(self.dp_size()).unwrap_or(i32::MAX),
            pairing_protocol: self.cfg.pairing_protocol.clone().unwrap_or_default(),
            ..Default::default()
        };
        if let Some(role) = self.cfg.role {
            let kv_role = match role {
                Role::Prefill => Some("kv_producer"),
                Role::Decode => Some("kv_consumer"),
                Role::Encode => None,
            };
            if let Some(kv_role) = kv_role {
                info.kv_connector = self.cfg.kv_connector.vllm_name().to_string();
                info.kv_role = kv_role.to_string();
            }
            let ec_role = match role {
                Role::Encode => Some("ec_producer"),
                Role::Prefill => Some("ec_consumer"),
                Role::Decode => None,
            };
            if let Some(ec_role) = ec_role {
                info.supports_ec_transfer = true;
                info.ec_connector = EC_CONNECTOR.to_string();
                info.ec_role = ec_role.to_string();
            }
            if role == Role::Encode {
                info.mm_processor = MOCK_PROCESSOR.to_string();
                info.mm_media_ref_schemes = MOCK_REF_SCHEMES.to_string();
            }
        }
        for (key, value) in &self.cfg.server_args {
            set_field(&mut info, key, &Value::String(value.clone()));
        }
        for (key, value) in &self.overrides.info() {
            set_field(&mut info, key, value);
        }
        Ok(Response::new(info))
    }

    async fn get_loads(
        &self,
        request: Request<vllm::GetLoadsRequest>,
    ) -> Result<Response<vllm::GetLoadsResponse>, Status> {
        let wanted = request.into_inner().dp_rank;
        let loads: Vec<vllm::SchedulerLoad> = self
            .load_rows(wanted)?
            .into_iter()
            .map(|(dp_rank, s, fields)| vllm::SchedulerLoad {
                is_placeholder: false,
                dp_rank,
                num_running_reqs: s.num_running_reqs,
                num_waiting_reqs: s.num_waiting_reqs,
                num_total_reqs: s.num_running_reqs.saturating_add(s.num_waiting_reqs),
                num_used_tokens: s.num_used_tokens,
                max_total_num_tokens: s.max_total_num_tokens,
                token_usage: s.token_usage,
                active_token_usage: fields.active_token_usage.flatten(),
                gen_throughput: s.gen_throughput,
                prefill_throughput: s.prefill_throughput,
                cache_hit_rate: s.cache_hit_rate,
                utilization: s.token_usage,
                max_running_requests: s.max_running_requests,
                num_waiting_uncached_tokens: s.num_waiting_uncached_tokens,
                values: fields.into_values(),
            })
            .collect();
        let (dp_rank_count, dp_rank_count_verified) = self.load_rank_count(wanted, loads.len());
        Ok(Response::new(vllm::GetLoadsResponse {
            timestamp: String::new(),
            version: "mock".to_string(),
            dp_rank_count,
            loads,
            dp_rank_count_verified,
        }))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        match super::recorded_tokenizer(&self.cfg, TOKENIZER_CALL).await? {
            Some(chunks) => Ok(Response::new(chunks)),
            None => Err(Status::unimplemented("mock-worker")),
        }
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Ok(Response::new(self.kv_events(request.into_inner())?))
    }
}

enum KvTransferInput {
    None,
    Json(serde_json::Map<String, Value>),
    Legacy,
}

fn parse_kv_transfer_params(
    json: Option<&str>,
    legacy: Option<&vllm::KvTransferParams>,
) -> Result<KvTransferInput, Status> {
    if let Some(raw) = json {
        let value: Value = serde_json::from_str(raw).map_err(|e| {
            Status::invalid_argument(format!("Invalid kv_transfer_params_json: {e}"))
        })?;
        return match value {
            Value::Object(map) => Ok(KvTransferInput::Json(map)),
            _ => Err(Status::invalid_argument(
                "kv_transfer_params_json must be a JSON object",
            )),
        };
    }
    if let Some(params) = legacy {
        if params.remote_host.is_empty() || !(1..=65535).contains(&params.remote_port) {
            return Err(Status::invalid_argument(
                "Invalid kv_transfer_params: remote_host must be set and remote_port must be in [1, 65535].",
            ));
        }
        return Ok(KvTransferInput::Legacy);
    }
    Ok(KvTransferInput::None)
}

fn validate_max_tokens(params: Option<&vllm::SamplingParams>) -> Result<(), Status> {
    if params.is_some_and(|params| params.max_tokens == Some(0)) {
        return Err(Status::invalid_argument(
            "max_tokens must be at least 1, got 0",
        ));
    }
    Ok(())
}

struct PrefillTransfer {
    cfg: Arc<Config>,
    overrides: Arc<WorkerOverrides>,
    worker_name: String,
    request_id: String,
    req_params: serde_json::Map<String, Value>,
}

impl PrefillTransfer {
    fn from_request(
        scheduler: &MockScheduler,
        request_id: &str,
        req_params: Option<serde_json::Map<String, Value>>,
    ) -> Option<Self> {
        if scheduler.cfg.role != Some(Role::Prefill) {
            return None;
        }
        let req_params = req_params?;
        if req_params.get("do_remote_decode") != Some(&Value::Bool(true)) {
            return None;
        }
        Some(Self {
            cfg: Arc::clone(&scheduler.cfg),
            overrides: Arc::clone(&scheduler.overrides),
            worker_name: scheduler.name.clone(),
            request_id: request_id.to_string(),
            req_params,
        })
    }

    fn build(&self, prompt_tokens: u32, cached_tokens: u32) -> Option<Value> {
        let info_overrides = self.overrides.info();
        vllm_prefill_transfer_params(PrefillHandoff {
            cfg: &self.cfg,
            info_overrides: &info_overrides,
            worker_name: &self.worker_name,
            request_id: &self.request_id,
            prompt_tokens: prompt_tokens as usize,
            cached_tokens,
            req_params: &self.req_params,
        })
    }
}

fn typed_transfer_params(params: &Value) -> Option<vllm::KvTransferParams> {
    let remote_host = params
        .get("remote_host")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;
    let remote_port = params
        .get("remote_port")
        .and_then(Value::as_u64)
        .and_then(|n| u16::try_from(n).ok())
        .filter(|&p| p != 0)?;
    Some(vllm::KvTransferParams {
        remote_host: remote_host.to_string(),
        remote_port: u32::from(remote_port),
    })
}

fn response(frame: Frame, handoff: Option<&PrefillTransfer>) -> vllm::GenerateResponse {
    let response = match frame {
        Frame::Chunk(chunk) => GenResp::Chunk(vllm::GenerateStreamChunk {
            token_ids: chunk.token_ids,
            prompt_tokens: chunk.prompt_tokens,
            completion_tokens: chunk.completion_tokens,
            cached_tokens: chunk.cached_tokens,
            output_logprobs: chunk.logprobs.map(logprobs),
            input_logprobs: None,
            index: chunk.index,
        }),
        Frame::Complete(complete) => {
            let kv_params = (complete.finish_reason == "stop")
                .then(|| handoff?.build(complete.prompt_tokens, complete.cached_tokens))
                .flatten();
            let kv_transfer_params = kv_params.as_ref().and_then(typed_transfer_params);
            let kv_transfer_params_json = kv_params.map(|params| params.to_string());
            GenResp::Complete(vllm::GenerateComplete {
                output_ids: complete.output_ids,
                finish_reason: complete.finish_reason,
                prompt_tokens: complete.prompt_tokens,
                completion_tokens: complete.completion_tokens,
                cached_tokens: complete.cached_tokens,
                output_logprobs: complete.logprobs.map(logprobs),
                matched_stop: complete.matched_stop.map(|stop| match stop {
                    MatchedStop::Token(id) => {
                        vllm::generate_complete::MatchedStop::MatchedTokenId(id)
                    }
                    MatchedStop::Text(text) => {
                        vllm::generate_complete::MatchedStop::MatchedStopStr(text)
                    }
                }),
                index: complete.index,
                kv_transfer_params,
                kv_transfer_params_json,
                ..Default::default()
            })
        }
    };
    vllm::GenerateResponse {
        response: Some(response),
    }
}

fn logprobs(logprobs: LogProbs) -> vllm::OutputLogProbs {
    vllm::OutputLogProbs {
        token_logprobs: logprobs.token_logprobs,
        token_ids: logprobs.token_ids,
        top_logprobs: logprobs
            .top
            .into_iter()
            .map(|position| vllm::TopLogProbs {
                values: position.values,
                token_ids: position.ids,
            })
            .collect(),
    }
}

fn media_taken(req: &vllm::GenerateRequest) -> [(Media, usize); 3] {
    let mut taken = [(Media::Image, 0), (Media::Video, 0), (Media::Audio, 0)];
    let mut take = |modality, references| taken[media_of(modality) as usize].1 += references;
    if let Some(refs) = req
        .media_refs
        .as_ref()
        .filter(|refs| !refs.items.is_empty())
    {
        for item in &refs.items {
            take(item.modality(), 1);
        }
    } else {
        for batch in req.mm_inputs.iter().chain(&req.extra_mm_inputs) {
            take(batch.modality(), batch.mm_hashes.len());
        }
    }
    taken
}

fn encoder_completion(
    cfg: &Config,
    port: u16,
    req: vllm::GenerateRequest,
) -> Result<vllm::GenerateResponse, Status> {
    let params = req
        .ec_transfer_params_json
        .as_deref()
        .filter(|params| !params.is_empty())
        .ok_or_else(|| {
            Status::invalid_argument(
                "mock-worker: an encode worker takes requests with ec_transfer_params_json; one \
                 without them was sent to the wrong pool",
            )
        })?;
    let params: Value = serde_json::from_str(params).map_err(|e| {
        Status::invalid_argument(format!(
            "mock-worker: ec_transfer_params_json is not JSON: {e}"
        ))
    })?;
    if !params.is_object() {
        return Err(Status::invalid_argument(
            "mock-worker: ec_transfer_params_json must be a JSON object",
        ));
    }
    let prompt_token_ids = match req.input {
        Some(vllm::generate_request::Input::Tokenized(tokenized)) => tokenized.input_ids,
        Some(vllm::generate_request::Input::Text(_)) => {
            return Err(Status::invalid_argument(
                "mock-worker: this wire takes token ids, not a text prompt",
            ));
        }
        None => Vec::new(),
    };
    let (mm_inputs, extra_mm_inputs) = match req.media_refs.filter(|refs| !refs.items.is_empty()) {
        Some(refs) => {
            let mm_hashes: Vec<String> = refs.items.iter().map(reference_hash).collect();
            let mm_placeholders = (0..mm_hashes.len())
                .map(|index| vllm::PlaceholderRange {
                    offset: u32::try_from(index).unwrap_or(u32::MAX),
                    length: 1,
                })
                .collect();
            let batch = vllm::MultimodalInputs {
                mm_hashes,
                mm_placeholders,
                modality: refs.items[0].modality,
                ..Default::default()
            };
            (Some(batch), Vec::new())
        }
        None => (
            req.mm_inputs.map(without_tensors),
            req.extra_mm_inputs
                .into_iter()
                .map(without_tensors)
                .collect(),
        ),
    };
    let hashes: Vec<&String> = mm_inputs
        .iter()
        .chain(extra_mm_inputs.iter())
        .flat_map(|batch| batch.mm_hashes.iter())
        .collect();
    if hashes.is_empty() {
        return Err(Status::invalid_argument(
            "mock-worker: an encode worker takes a request with a media item (media_refs, or \
             mm_hashes on its multimodal inputs)",
        ));
    }
    let handles: serde_json::Map<String, Value> = hashes
        .iter()
        .enumerate()
        .map(|(index, hash)| {
            (
                (*hash).clone(),
                json!({
                    "peer_host": cfg.host,
                    "peer_port": port,
                    "size_bytes": 4096 * (index + 1),
                }),
            )
        })
        .collect();
    let prompt_tokens = u32::try_from(prompt_token_ids.len()).unwrap_or(u32::MAX);
    Ok(vllm::GenerateResponse {
        response: Some(GenResp::Complete(vllm::GenerateComplete {
            finish_reason: "stop".to_string(),
            prompt_tokens,
            media_identity: Some(vllm::MediaIdentity {
                prompt_token_ids,
                mm_inputs,
                extra_mm_inputs,
            }),
            ec_transfer_params_json: Some(Value::Object(handles).to_string()),
            ..Default::default()
        })),
    })
}

fn reference_hash(item: &vllm::MediaRef) -> String {
    let hints = item.item_hints();
    let hinted = match (
        hints.max_long_side_pixel,
        hints.fps,
        hints.detail.as_deref(),
    ) {
        (None, None, None) => None,
        (cap, fps, None) => Some(format!("\nmax_long_side_pixel={cap:?}\nfps={fps:?}")),
        (cap, fps, Some(detail)) => Some(format!(
            "\nmax_long_side_pixel={cap:?}\nfps={fps:?}\ndetail={detail:?}"
        )),
    };
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in item
        .modality
        .to_le_bytes()
        .iter()
        .chain(item.url.as_bytes())
        .chain(hinted.as_deref().unwrap_or_default().as_bytes())
    {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("mock-{hash:016x}")
}

fn without_tensors(batch: vllm::MultimodalInputs) -> vllm::MultimodalInputs {
    vllm::MultimodalInputs {
        im_token_id: batch.im_token_id,
        mm_placeholders: batch.mm_placeholders,
        mm_hashes: batch.mm_hashes,
        modality: batch.modality,
        ..Default::default()
    }
}

fn set_field(info: &mut vllm::GetServerInfoResponse, key: &str, value: &Value) {
    let text = || override_text(value);
    let number = || {
        value
            .as_i64()
            .or_else(|| value.as_str().and_then(|text| text.parse().ok()))
            .and_then(|number| i32::try_from(number).ok())
    };
    let flag = || {
        value
            .as_bool()
            .or_else(|| value.as_str().map(|text| text == "true"))
            .unwrap_or(false)
    };
    match key {
        "kv_connector" => info.kv_connector = text(),
        "kv_role" => info.kv_role = text(),
        "kv_engine_id" => info.kv_engine_id = text(),
        "supports_ec_transfer" => info.supports_ec_transfer = flag(),
        "ec_connector" => info.ec_connector = text(),
        "ec_role" => info.ec_role = text(),
        "ec_zmq_addrs" => {
            info.ec_zmq_addrs = match value {
                Value::Array(addrs) => addrs
                    .iter()
                    .map(|addr| {
                        addr.as_str()
                            .map_or_else(|| addr.to_string(), str::to_string)
                    })
                    .collect(),
                other => other
                    .as_str()
                    .unwrap_or_default()
                    .split(',')
                    .map(str::trim)
                    .filter(|addr| !addr.is_empty())
                    .map(str::to_string)
                    .collect(),
            }
        }
        "shm_namespace_id" => info.shm_namespace_id = text(),
        "kv_cache_dtype" => info.kv_cache_dtype = text(),
        "attention_backend" => info.attention_backend = text(),
        "model_dtype" => info.model_dtype = text(),
        "pairing_protocol" => info.pairing_protocol = text(),
        "mm_processor" => info.mm_processor = text(),
        "mm_media_ref_schemes" => info.mm_media_ref_schemes = text(),
        "mm_processor_source" => info.mm_processor_source = text(),
        "mm_item_limits" => info.mm_item_limits = text(),
        "multimodal_encoder_dtype" => info.multimodal_encoder_dtype = text(),
        "engine_reasoning_parser" => info.engine_reasoning_parser = text(),
        "constrained_decoding_start" => info.constrained_decoding_start = text(),
        "structural_tag_vocabulary" => info.structural_tag_vocabulary = text(),
        "data_parallel_size" | "dp_size" => {
            if let Some(width) = number() {
                info.data_parallel_size = width;
            }
        }
        "block_size" => {
            if let Some(size) = number() {
                info.block_size = size;
            }
        }
        "max_num_seqs" | "max_running_requests" => {
            if let Some(window) = number() {
                info.max_num_seqs = window;
            }
        }
        "mm_encoder_budget" => {
            if let Some(budget) = number() {
                info.mm_encoder_budget = budget;
            }
        }
        "mm_device_do_normalize" => info.mm_device_do_normalize = flag(),
        "mm_item_hints" => info.mm_item_hints = flag(),
        "mm_item_detail" => info.mm_item_detail = flag(),
        "supports_vision" => {}
        other => tracing::warn!(
            "server info on the vllm wire has no field {other:?}; the entry is dropped"
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;
    use smg_grpc_client::tokenspeed_proto as ts;
    use tonic::{transport::Channel, Code};
    use tonic_health::pb::{
        health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
    };
    use vllm::vllm_engine_client::VllmEngineClient;

    use super::*;
    use crate::{
        config::{Config, SchedulerWire},
        engine,
        script::{self, Answer},
    };

    fn disaggregated(mut req: vllm::GenerateRequest) -> vllm::GenerateRequest {
        req.kv_transfer_params_json = Some(r#"{"do_remote_decode":true}"#.to_string());
        req
    }

    fn request(id: &str, input_ids: &[u32], stream: bool) -> vllm::GenerateRequest {
        vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: input_ids.to_vec(),
                },
            )),
            sampling_params: Some(vllm::SamplingParams::default()),
            stream,
            ..Default::default()
        }
    }

    async fn read_frames(service: &MockScheduler, req: vllm::GenerateRequest) -> Vec<GenResp> {
        let mut stream = service
            .generate(Request::new(req))
            .await
            .expect("accepted")
            .into_inner();
        let mut frames = Vec::new();
        while let Some(item) = stream.next().await {
            frames.push(item.expect("a frame").response.expect("a response"));
        }
        frames
    }

    #[tokio::test]
    async fn a_scripted_answer_takes_this_wires_shape() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_201);
        script::enqueue(
            &service.name,
            vec![Answer::parse(&json!({
                "output_ids": [7, 8, 9], "logprobs": [-0.1, -0.2, -0.3],
                "finish_reason": "stop", "matched_stop": "</s>", "cached_tokens": 2
            }))
            .expect("an answer")],
        )
        .expect("a registered worker");
        let mut req = request("vw-script", &[1, 2, 3, 4], true);
        req.sampling_params = Some(vllm::SamplingParams {
            logprobs: Some(2),
            ..Default::default()
        });
        let frames = read_frames(&service, req).await;
        assert_eq!(frames.len(), 4, "three chunks and the completion");
        let chunk = match &frames[1] {
            GenResp::Chunk(chunk) => chunk,
            other @ GenResp::Complete(_) => panic!("not a chunk: {other:?}"),
        };
        assert_eq!(chunk.token_ids, vec![8]);
        assert_eq!((chunk.prompt_tokens, chunk.completion_tokens), (4, 2));
        let logprobs = chunk.output_logprobs.as_ref().expect("logprobs");
        assert_eq!(logprobs.token_ids, vec![8]);
        assert_eq!(
            logprobs.top_logprobs[0].token_ids.len(),
            2,
            "two alternatives"
        );
        match &frames[3] {
            GenResp::Complete(complete) => {
                assert_eq!(complete.output_ids, vec![7, 8, 9]);
                assert_eq!(complete.finish_reason, "stop");
                assert_eq!(
                    (
                        complete.prompt_tokens,
                        complete.completion_tokens,
                        complete.cached_tokens
                    ),
                    (4, 3, 2)
                );
                assert_eq!(
                    complete.matched_stop,
                    Some(vllm::generate_complete::MatchedStop::MatchedStopStr(
                        "</s>".to_string()
                    ))
                );
                assert_eq!(
                    complete
                        .output_logprobs
                        .as_ref()
                        .expect("logprobs")
                        .token_logprobs
                        .len(),
                    3
                );
            }
            other @ GenResp::Chunk(_) => panic!("not a completion: {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_request_for_several_choices_completes_each_under_its_index() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_202);
        script::enqueue(
            &service.name,
            vec![
                Answer::parse(&json!({"output_ids": [11]})).expect("an answer"),
                Answer::parse(&json!({"output_ids": [12, 13]})).expect("an answer"),
            ],
        )
        .expect("a registered worker");
        let mut req = request("vw-choices", &[5], false);
        req.sampling_params = Some(vllm::SamplingParams {
            n: 2,
            ..Default::default()
        });
        let frames = read_frames(&service, req).await;
        let completions: Vec<(u32, Vec<u32>)> = frames
            .iter()
            .map(|frame| match frame {
                GenResp::Complete(complete) => (complete.index, complete.output_ids.clone()),
                other @ GenResp::Chunk(_) => {
                    panic!("a non-streaming request reads completions only: {other:?}")
                }
            })
            .collect();
        assert_eq!(completions, vec![(0, vec![11]), (1, vec![12, 13])]);
    }

    #[tokio::test]
    async fn a_scripted_call_leaves_what_it_asked() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_474);
        script::enqueue(
            &service.name,
            vec![
                Answer::parse(&json!({"output_ids": [11], "logprobs": [-0.1]})).expect("an answer"),
                Answer::parse(&json!({"output_ids": [12, 13], "logprobs": [-0.2, -0.3]}))
                    .expect("an answer"),
            ],
        )
        .expect("a registered worker");
        let mut req = request("vw-asked", &[7, 8], true);
        req.sampling_params = Some(vllm::SamplingParams {
            n: 2,
            max_tokens: Some(4),
            logprobs: Some(-1),
            ..Default::default()
        });
        let frames = read_frames(&service, req).await;
        assert!(!frames.is_empty(), "the scripted answers stream");

        assert_eq!(
            script::asked(&service.name),
            Some(vec![json!({
                "request_id": "vw-asked",
                "prompt_ids": [7, 8],
                "n": 2,
                "max_new_tokens": 4,
                "stream": true,
                "logprobs": -1,
                "score_ids": [],
            })])
        );
    }

    #[tokio::test]
    async fn a_scripted_call_keeps_its_trace_context() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_481);
        script::enqueue(
            &service.name,
            vec![Answer::parse(&json!({"output_ids": [11]})).expect("an answer")],
        )
        .expect("a registered worker");
        let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
        let mut call = Request::new(request("vw-trace", &[7, 8], false));
        call.metadata_mut()
            .insert("traceparent", traceparent.parse().expect("an ASCII value"));
        let mut stream = service.generate(call).await.expect("accepted").into_inner();
        while let Some(item) = stream.next().await {
            item.expect("a frame");
        }
        let asked = script::asked(&service.name).expect("a registered worker");
        assert_eq!(asked.len(), 1, "one scripted call");
        assert_eq!(asked[0]["traceparent"], traceparent, "vLLM");
    }

    #[tokio::test]
    async fn a_scripted_call_refused_at_the_encoding_is_kept() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_476);
        script::enqueue(
            &service.name,
            vec![Answer::parse(&json!({"output_text": "no ids"})).expect("an answer")],
        )
        .expect("a registered worker");
        let refused = match service
            .generate(Request::new(request("vw-refused", &[7, 8], false)))
            .await
        {
            Ok(stream) => stream
                .into_inner()
                .next()
                .await
                .expect("an item")
                .expect_err("refused"),
            Err(refused) => refused,
        };
        assert_eq!(refused.code(), Code::FailedPrecondition, "{refused:?}");
        let status = script::status(&service.name).expect("a registered worker");
        assert_eq!(status["hits"], 1, "{status}");
        let asked = script::asked(&service.name).expect("a registered worker");
        assert_eq!(asked.len(), 1, "{asked:?}");
        assert_eq!(asked[0]["request_id"], "vw-refused");
    }

    #[tokio::test]
    async fn the_canned_answer_streams_and_a_text_prompt_is_refused() {
        let (service, _stop) = MockScheduler::for_tests(
            Config {
                output_tokens: 2,
                ..Config::default()
            },
            65_203,
        );
        let frames = read_frames(&service, request("vw-canned", &[1], true)).await;
        assert!(matches!(&frames[0], GenResp::Chunk(chunk) if chunk.token_ids == vec![100]));
        assert!(matches!(&frames[2], GenResp::Complete(c) if c.output_ids == vec![100, 101]));
        let mut text = request("vw-text", &[], false);
        text.input = Some(vllm::generate_request::Input::Text("hello".to_string()));
        let refused = match service.generate(Request::new(text)).await {
            Err(status) => status,
            Ok(_) => panic!("a text prompt was served"),
        };
        assert_eq!(refused.code(), Code::InvalidArgument);
    }

    #[tokio::test]
    async fn a_pinned_request_runs_on_its_rank_and_the_info_carries_the_width() {
        let (service, _stop) = MockScheduler::for_tests(
            Config {
                realistic: true,
                grpc_dp_size: 3,
                engine: engine::EngineParams {
                    timing: engine::TimingModel::linear(),
                    ..Default::default()
                },
                ..Config::default()
            },
            65_204,
        );
        let mut req = request("vw-pin-2", &[1, 2, 3], true);
        req.data_parallel_rank = Some(2);
        req.sampling_params = Some(vllm::SamplingParams {
            max_tokens: Some(2),
            ..Default::default()
        });
        let frames = read_frames(&service, req).await;
        assert!(matches!(frames.last(), Some(GenResp::Complete(_))));
        let record = engine::records_since(0, usize::MAX)
            .into_iter()
            .find(|record| record.request_id == "vw-pin-2")
            .expect("the request was admitted");
        assert_eq!(record.worker, "grpc:65204:r2");
        let mut past = request("vw-pin-3", &[1], true);
        past.data_parallel_rank = Some(3);
        let refused = match service.generate(Request::new(past)).await {
            Err(status) => status,
            Ok(_) => panic!("a pin past the ranks was accepted"),
        };
        assert_eq!(refused.code(), Code::InvalidArgument);
        let info = service
            .get_server_info(Request::new(vllm::GetServerInfoRequest {}))
            .await
            .expect("info")
            .into_inner();
        assert_eq!(info.data_parallel_size, 3);
        assert_eq!(info.server_type, SERVER_TYPE);
        let loads = service
            .get_loads(Request::new(vllm::GetLoadsRequest {
                dp_rank: None,
                include: Vec::new(),
            }))
            .await
            .expect("loads")
            .into_inner();
        assert_eq!(loads.dp_rank_count, 3);
        assert_eq!(
            loads
                .loads
                .iter()
                .map(|load| load.dp_rank)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        let one = service
            .get_loads(Request::new(vllm::GetLoadsRequest {
                dp_rank: Some(1),
                include: Vec::new(),
            }))
            .await
            .expect("loads")
            .into_inner();
        assert_eq!((one.dp_rank_count, one.loads[0].dp_rank), (1, 1));
    }

    #[tokio::test]
    async fn a_decode_worker_refuses_a_request_without_its_kv_transfer_params() {
        for (role, port) in [(Role::Prefill, 65_215), (Role::Decode, 65_216)] {
            let (worker, _stop) = MockScheduler::for_tests(
                Config {
                    role: Some(role),
                    grpc_wire: SchedulerWire::Vllm,
                    ..Config::default()
                },
                port,
            );
            let bare = request("vw-r1", &[1, 2, 3], false);
            if role == Role::Prefill {
                let frames = read_frames(&worker, bare).await;
                assert!(
                    !frames.is_empty(),
                    "a prefill worker takes a request without the parameters"
                );
            } else {
                let refused = worker
                    .generate(Request::new(bare))
                    .await
                    .err()
                    .expect("no parameters, not a stream");
                assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
                assert!(
                    refused.message().contains("kv_transfer_params_json"),
                    "{refused:?}"
                );
            }
            let mut typed = request("vw-r2", &[1, 2, 3], false);
            typed.kv_transfer_params = Some(vllm::KvTransferParams {
                remote_host: "10.0.0.9".to_string(),
                remote_port: 8998,
            });
            let frames = read_frames(&worker, typed).await;
            assert!(
                !frames.is_empty(),
                "{role:?}: the typed parameters are a rendezvous"
            );
            let frames =
                read_frames(&worker, disaggregated(request("vw-r3", &[1, 2, 3], false))).await;
            assert!(
                !frames.is_empty(),
                "{role:?}: the JSON parameters are a rendezvous"
            );
        }
    }

    #[tokio::test]
    async fn an_emptied_typed_pair_is_refused_under_its_own_field() {
        const EXPECTED_MSG: &str = "Invalid kv_transfer_params: remote_host must be set and remote_port must be in [1, 65535].";
        for (role, port) in [
            (Some(Role::Decode), 65_236),
            (Some(Role::Prefill), 65_237),
            (Some(Role::Encode), 65_266),
            (None, 65_267),
        ] {
            let (worker, _stop) = MockScheduler::for_tests(
                Config {
                    role,
                    grpc_wire: SchedulerWire::Vllm,
                    ..Config::default()
                },
                port,
            );
            for (label, remote_host, remote_port) in [
                ("emptied", "", 0),
                ("empty-host-valid-port", "", 5600),
                ("empty-host-high-port", "", 3_000_000_000),
                ("port-zero", "10.0.0.9", 0),
                ("port-above-65535", "10.0.0.9", 65_536),
                ("port-far-above-65535", "10.0.0.9", 3_000_000_000),
            ] {
                let mut req = request(&format!("vw-legacy-{label}"), &[1, 2, 3], false);
                req.kv_transfer_params = Some(vllm::KvTransferParams {
                    remote_host: remote_host.to_string(),
                    remote_port,
                });
                let refused = worker
                    .generate(Request::new(req))
                    .await
                    .err()
                    .unwrap_or_else(|| panic!("{role:?} {label}: expected InvalidArgument"));
                assert_eq!(
                    refused.code(),
                    Code::InvalidArgument,
                    "{role:?} {label}: {refused:?}"
                );
                assert_eq!(
                    refused.message(),
                    EXPECTED_MSG,
                    "{role:?} {label}: {refused:?}"
                );
            }
            if role != Some(Role::Encode) {
                for (label, remote_port) in [("port-1", 1), ("port-65535", 65_535)] {
                    let mut req = request(&format!("vw-legacy-ok-{label}"), &[1, 2, 3], false);
                    req.kv_transfer_params = Some(vllm::KvTransferParams {
                        remote_host: "10.0.0.9".to_string(),
                        remote_port,
                    });
                    let frames = read_frames(&worker, req).await;
                    assert!(
                        !frames.is_empty(),
                        "{role:?} {label}: boundary port should complete"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn kv_transfer_params_json_must_be_a_json_object_across_all_roles() {
        for (role, port) in [
            (Some(Role::Prefill), 65_251),
            (Some(Role::Decode), 65_252),
            (Some(Role::Encode), 65_253),
            (None, 65_254),
        ] {
            let (worker, _stop) = MockScheduler::for_tests(
                Config {
                    role,
                    grpc_wire: SchedulerWire::Vllm,
                    ..Config::default()
                },
                port,
            );
            for (label, payload, with_legacy) in [
                ("malformed-word", "not-json", false),
                ("malformed-brace", "{", false),
                ("empty-alone", "", false),
                ("empty-with-legacy", "", true),
            ] {
                let mut req = request(&format!("vw-bad-{label}"), &[1, 2, 3], false);
                req.kv_transfer_params_json = Some(payload.to_string());
                if with_legacy {
                    req.kv_transfer_params = Some(vllm::KvTransferParams {
                        remote_host: "10.0.0.9".to_string(),
                        remote_port: 5600,
                    });
                }
                let refused = worker
                    .generate(Request::new(req))
                    .await
                    .err()
                    .unwrap_or_else(|| panic!("{role:?} {label}: expected InvalidArgument"));
                assert_eq!(
                    refused.code(),
                    Code::InvalidArgument,
                    "{role:?} {label}: {refused:?}"
                );
                assert!(
                    refused
                        .message()
                        .starts_with("Invalid kv_transfer_params_json: "),
                    "{role:?} {label}: {refused:?}"
                );
            }
            for (label, payload) in [
                ("array", "[1, 2]"),
                ("number", "42"),
                ("null", "null"),
                ("string", r#""str""#),
                ("bool", "true"),
            ] {
                let mut req = request(&format!("vw-nonobj-{label}"), &[1, 2, 3], false);
                req.kv_transfer_params_json = Some(payload.to_string());
                let refused = worker
                    .generate(Request::new(req))
                    .await
                    .err()
                    .unwrap_or_else(|| panic!("{role:?} {label}: expected InvalidArgument"));
                assert_eq!(
                    refused.code(),
                    Code::InvalidArgument,
                    "{role:?} {label}: {refused:?}"
                );
                assert_eq!(
                    refused.message(),
                    "kv_transfer_params_json must be a JSON object",
                    "{role:?} {label}: {refused:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn kv_transfer_params_json_accepts_objects_with_arbitrary_field_types() {
        for (role, port) in [
            (Some(Role::Prefill), 65_255),
            (Some(Role::Decode), 65_256),
            (None, 65_257),
        ] {
            let (worker, _stop) = MockScheduler::for_tests(
                Config {
                    role,
                    grpc_wire: SchedulerWire::Vllm,
                    kv_connector: crate::config::KvConnector::Nixl,
                    ..Config::default()
                },
                port,
            );
            for (id, payload) in [
                (
                    "vw-obj-types",
                    r#"{"do_remote_decode":"yes","remote_port":"bad","remote_host":123}"#,
                ),
                ("vw-obj-empty", "{}"),
            ] {
                let mut req = request(id, &[1, 2, 3], false);
                req.kv_transfer_params_json = Some(payload.to_string());
                let frames = read_frames(&worker, req).await;
                assert!(!frames.is_empty(), "{role:?} {id}: expected completion");
                if role == Some(Role::Prefill) {
                    let done = complete_frame(frames);
                    assert_eq!(done.kv_transfer_params_json, None, "{id}");
                    assert_eq!(done.kv_transfer_params, None, "{id}");
                }
            }
            if role == Some(Role::Decode) {
                for (id, legacy) in [
                    (
                        "vw-obj-over-emptied-legacy",
                        vllm::KvTransferParams::default(),
                    ),
                    (
                        "vw-obj-over-high-port-legacy",
                        vllm::KvTransferParams {
                            remote_host: "10.0.0.9".to_string(),
                            remote_port: 65_536,
                        },
                    ),
                ] {
                    let mut req = request(id, &[1, 2, 3], false);
                    req.kv_transfer_params_json = Some("{}".to_string());
                    req.kv_transfer_params = Some(legacy);
                    let frames = read_frames(&worker, req).await;
                    assert!(
                        !frames.is_empty(),
                        "{id}: valid JSON takes precedence over an invalid legacy pair"
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn invalid_kv_transfer_params_json_spends_no_armed_fault_or_script_capture() {
        let (faulty, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                grpc_wire: SchedulerWire::Vllm,
                realistic: true,
                ..Config::default()
            },
            65_258,
        );
        faulty.ranks[0]
            .engine
            .fault_fail(Some(engine::RequestFault {
                status: 503,
                stall: std::time::Duration::ZERO,
                after_tokens: None,
                finish_error: false,
                error: None,
                scope: engine::FaultScope::Requests(1),
            }))
            .expect("armed");
        let mut bad = request("vw-bad-before-fault", &[1, 2, 3], false);
        bad.kv_transfer_params_json = Some("[1]".to_string());
        let refused = faulty
            .generate(Request::new(bad))
            .await
            .err()
            .expect("invalid JSON refused before fault hook");
        assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
        assert_eq!(
            refused.message(),
            "kv_transfer_params_json must be a JSON object"
        );
        let armed = faulty
            .generate(Request::new(disaggregated(request(
                "vw-hits-armed-fault",
                &[1, 2, 3],
                false,
            ))))
            .await
            .err()
            .expect("armed 503 fault still triggers on the next valid request");
        assert_eq!(armed.code(), Code::Unavailable, "{armed:?}");

        let (scripted, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Decode),
                grpc_wire: SchedulerWire::Vllm,
                ..Config::default()
            },
            65_259,
        );
        script::enqueue(
            &scripted.name,
            vec![Answer::parse(&json!({"output_ids": [11]})).expect("an answer")],
        )
        .expect("a registered worker");
        let mut bad_script = request("vw-bad-script", &[7, 8], false);
        bad_script.kv_transfer_params_json = Some("{".to_string());
        let refused = scripted
            .generate(Request::new(bad_script))
            .await
            .err()
            .expect("malformed JSON refused before script capture");
        assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
        assert!(
            refused
                .message()
                .starts_with("Invalid kv_transfer_params_json: "),
            "{refused:?}"
        );
        let status = script::status(&scripted.name).expect("a registered worker");
        assert_eq!(status["hits"], 0, "{status}");
        assert_eq!(script::asked(&scripted.name), Some(vec![]));

        let frames = read_frames(
            &scripted,
            disaggregated(request("vw-good-script", &[7, 8], false)),
        )
        .await;
        assert!(!frames.is_empty(), "queued scripted answer still served");
        let status = script::status(&scripted.name).expect("a registered worker");
        assert_eq!(status["hits"], 1, "{status}");
        let asked = script::asked(&scripted.name).expect("a registered worker");
        assert_eq!(asked.len(), 1, "{asked:?}");
        assert_eq!(asked[0]["request_id"], "vw-good-script");
    }

    #[tokio::test]
    async fn invalid_legacy_kv_transfer_params_spends_no_armed_fault_or_script_capture() {
        const EXPECTED_MSG: &str = "Invalid kv_transfer_params: remote_host must be set and remote_port must be in [1, 65535].";
        let (faulty, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                grpc_wire: SchedulerWire::Vllm,
                realistic: true,
                ..Config::default()
            },
            65_268,
        );
        faulty.ranks[0]
            .engine
            .fault_fail(Some(engine::RequestFault {
                status: 503,
                stall: std::time::Duration::ZERO,
                after_tokens: None,
                finish_error: false,
                error: None,
                scope: engine::FaultScope::Requests(1),
            }))
            .expect("arm 503 fault");
        let mut bad = request("vw-legacy-before-fault", &[1, 2, 3], false);
        bad.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: "10.0.0.9".to_string(),
            remote_port: 65_536,
        });
        let refused = faulty
            .generate(Request::new(bad))
            .await
            .err()
            .expect("invalid legacy pair refused before fault hook");
        assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
        assert_eq!(refused.message(), EXPECTED_MSG);

        let mut good = request("vw-legacy-hits-fault", &[1, 2, 3], false);
        good.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: "10.0.0.9".to_string(),
            remote_port: 65_535,
        });
        let armed = faulty
            .generate(Request::new(good))
            .await
            .err()
            .expect("armed 503 fault still triggers on the next valid request");
        assert_eq!(armed.code(), Code::Unavailable, "{armed:?}");

        let (scripted, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Decode),
                grpc_wire: SchedulerWire::Vllm,
                ..Config::default()
            },
            65_265,
        );
        script::enqueue(
            &scripted.name,
            vec![Answer::parse(&json!({"output_ids": [11]})).expect("an answer")],
        )
        .expect("a registered worker");
        let mut bad_script = request("vw-legacy-bad-script", &[7, 8], false);
        bad_script.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: String::new(),
            remote_port: 5600,
        });
        let refused = scripted
            .generate(Request::new(bad_script))
            .await
            .err()
            .expect("invalid legacy pair refused before script capture");
        assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
        assert_eq!(refused.message(), EXPECTED_MSG);
        let status = script::status(&scripted.name).expect("a registered worker");
        assert_eq!(status["hits"], 0, "{status}");
        assert_eq!(script::asked(&scripted.name), Some(vec![]));

        let mut good_script = request("vw-legacy-good-script", &[7, 8], false);
        good_script.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: "10.0.0.9".to_string(),
            remote_port: 1,
        });
        let frames = read_frames(&scripted, good_script).await;
        assert!(!frames.is_empty(), "queued scripted answer still served");
        let status = script::status(&scripted.name).expect("a registered worker");
        assert_eq!(status["hits"], 1, "{status}");
        let asked = script::asked(&scripted.name).expect("a registered worker");
        assert_eq!(asked.len(), 1, "{asked:?}");
        assert_eq!(asked[0]["request_id"], "vw-legacy-good-script");
    }

    #[tokio::test]
    async fn zero_max_tokens_is_refused_across_call_shapes_and_roles_while_one_and_unset_pass() {
        const EXPECTED_MSG: &str = "max_tokens must be at least 1, got 0";
        for (role, port) in [
            (None, 65_280),
            (Some(Role::Prefill), 65_281),
            (Some(Role::Decode), 65_282),
            (Some(Role::Encode), 65_283),
        ] {
            let (worker, _stop) = MockScheduler::for_tests(
                Config {
                    role,
                    grpc_wire: SchedulerWire::Vllm,
                    realistic: true,
                    ..Config::default()
                },
                port,
            );
            for (stream, n) in [(false, 1u32), (true, 1), (false, 3), (true, 3)] {
                let mut req = request("vw-zero-max", &[1, 2, 3], stream);
                req.sampling_params = Some(vllm::SamplingParams {
                    max_tokens: Some(0),
                    n,
                    ..Default::default()
                });
                let err = worker
                    .generate(Request::new(req))
                    .await
                    .err()
                    .unwrap_or_else(|| {
                        panic!("role={role:?} stream={stream} n={n} must refuse max_tokens=0")
                    });
                assert_eq!(err.code(), Code::InvalidArgument, "{err:?}");
                assert_eq!(err.message(), EXPECTED_MSG);
            }
            assert_eq!(worker.ops.status()["requests"], 0, "role={role:?}");
            assert_eq!(worker.ops.status()["encodes"], 0, "role={role:?}");
            assert_eq!(worker.in_flight.get(), 0, "role={role:?}");
            let load = worker.ranks[0].engine.load();
            assert_eq!(worker.ranks[0].engine.in_flight(), 0, "role={role:?}");
            assert_eq!(
                (load.num_running_reqs, load.num_waiting_reqs),
                (0, 0),
                "role={role:?}"
            );
            assert!(
                crate::admin_ops::AdminOps::received(&worker.name, 0, 10).is_empty(),
                "role={role:?}: refused call must leave no receipt"
            );
        }

        let (regular, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                realistic: true,
                output_tokens: 2,
                ..Config::default()
            },
            65_284,
        );
        for (label, limit, want_tokens) in [("one", Some(1u32), 1usize), ("unset", None, 2usize)] {
            let mut req = request(&format!("vw-ok-{label}"), &[1, 2, 3], false);
            req.sampling_params = Some(vllm::SamplingParams {
                max_tokens: limit,
                n: 1,
                ..Default::default()
            });
            let frames = read_frames(&regular, req).await;
            assert_eq!(frames.len(), 1, "{label}: {frames:?}");
            let GenResp::Complete(done) = &frames[0] else {
                panic!("{label}: expected Complete, got {:?}", frames[0]);
            };
            assert_eq!(done.output_ids.len(), want_tokens, "{label}");
        }
        let mut no_params = request("vw-ok-no-params", &[1, 2, 3], false);
        no_params.sampling_params = None;
        let frames = read_frames(&regular, no_params).await;
        assert_eq!(frames.len(), 1, "sampling_params=None must succeed");

        let mut bad_json_and_zero = request("vw-bad-json-and-zero", &[1, 2, 3], false);
        bad_json_and_zero.kv_transfer_params_json = Some("[1]".to_string());
        bad_json_and_zero.sampling_params = Some(vllm::SamplingParams {
            max_tokens: Some(0),
            n: 1,
            ..Default::default()
        });
        let err = regular
            .generate(Request::new(bad_json_and_zero))
            .await
            .err()
            .expect("bad kv_transfer_params_json refused ahead of max_tokens=0");
        assert_eq!(err.code(), Code::InvalidArgument, "{err:?}");
        assert_eq!(
            err.message(),
            "kv_transfer_params_json must be a JSON object"
        );

        let mut bad_legacy_and_zero = request("vw-bad-legacy-and-zero", &[1, 2, 3], false);
        bad_legacy_and_zero.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: String::new(),
            remote_port: 5600,
        });
        bad_legacy_and_zero.sampling_params = Some(vllm::SamplingParams {
            max_tokens: Some(0),
            n: 1,
            ..Default::default()
        });
        let err = regular
            .generate(Request::new(bad_legacy_and_zero))
            .await
            .err()
            .expect("bad legacy kv_transfer_params refused ahead of max_tokens=0");
        assert_eq!(err.code(), Code::InvalidArgument, "{err:?}");
        assert_eq!(
            err.message(),
            "Invalid kv_transfer_params: remote_host must be set and remote_port must be in [1, 65535]."
        );
    }

    #[tokio::test]
    async fn zero_max_tokens_refusal_spends_no_scripted_answer_or_armed_fault() {
        const EXPECTED_MSG: &str = "max_tokens must be at least 1, got 0";
        let (scripted, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                ..Config::default()
            },
            65_285,
        );
        script::enqueue(
            &scripted.name,
            vec![Answer::parse(&json!({"output_ids": [11]})).expect("an answer")],
        )
        .expect("a registered worker");
        let mut bad = request("vw-zero-script", &[7, 8], false);
        bad.sampling_params = Some(vllm::SamplingParams {
            max_tokens: Some(0),
            n: 1,
            ..Default::default()
        });
        let refused = scripted
            .generate(Request::new(bad))
            .await
            .err()
            .expect("max_tokens=0 refused before script take");
        assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
        assert_eq!(refused.message(), EXPECTED_MSG);
        assert_eq!(script::status(&scripted.name).expect("worker")["hits"], 0);
        assert_eq!(script::asked(&scripted.name), Some(vec![]));
        assert_eq!(scripted.ops.status()["requests"], 0);

        let frames = read_frames(&scripted, request("vw-good-script", &[7, 8], false)).await;
        assert_eq!(frames.len(), 1);
        assert_eq!(script::status(&scripted.name).expect("worker")["hits"], 1);
        let asked = script::asked(&scripted.name).expect("worker");
        assert_eq!(asked.len(), 1, "{asked:?}");
        assert_eq!(asked[0]["request_id"], "vw-good-script");

        let (faulty, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                realistic: true,
                ..Config::default()
            },
            65_286,
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("ephemeral admin port");
        let addr = listener.local_addr().expect("local addr");
        let fail_url = format!(
            "http://{addr}/admin/fault/{}/fail?status=503&count=1",
            faulty.name
        );
        crate::tls::install_crypto_provider();
        #[expect(clippy::disallowed_methods, reason = "crypto provider installed above")]
        let http = reqwest::Client::builder().no_proxy().build().expect("http");
        let armed_resp = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            tokio::select! {
                () = crate::admin::serve_with_listener_until(
                    Arc::clone(&faulty.cfg),
                    listener,
                    std::future::pending(),
                ) => panic!("admin server exited early"),
                resp = http.post(&fail_url).send() => resp,
            }
        })
        .await
        .expect("timed out arming fail hook via admin")
        .expect("admin fail request");
        assert_eq!(armed_resp.status(), reqwest::StatusCode::OK);

        let mut bad_fault = request("vw-zero-before-fault", &[1, 2, 3], false);
        bad_fault.sampling_params = Some(vllm::SamplingParams {
            max_tokens: Some(0),
            n: 1,
            ..Default::default()
        });
        let refused = faulty
            .generate(Request::new(bad_fault))
            .await
            .err()
            .expect("max_tokens=0 refused before fault hook");
        assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
        assert_eq!(refused.message(), EXPECTED_MSG);
        assert_eq!(faulty.ranks[0].engine.fault_status().failed_total, 0);
        assert_eq!(faulty.ops.status()["requests"], 0);

        let armed = faulty
            .generate(Request::new(request("vw-hits-fault", &[1, 2, 3], false)))
            .await
            .err()
            .expect("armed 503 fault must still trigger on next valid request");
        assert_eq!(armed.code(), Code::Unavailable, "{armed:?}");
        assert_eq!(faulty.ranks[0].engine.fault_status().failed_total, 1);
    }

    #[tokio::test]
    async fn other_grpc_dialects_still_accept_zero_max_new_tokens() {
        use smg_grpc_client::{
            sglang_proto::{self as sglang, sglang_scheduler_server::SglangScheduler},
            tokenspeed_scheduler::tokenspeed_proto::{
                self as tokenspeed, token_speed_scheduler_server::TokenSpeedScheduler,
            },
        };

        let (sg, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Sglang,
                realistic: true,
                output_tokens: 4,
                ..Config::default()
            },
            65_287,
        );
        let sg_req = sglang::GenerateRequest {
            request_id: "sg-zero-max".to_string(),
            tokenized: Some(sglang::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            }),
            sampling_params: Some(sglang::SamplingParams {
                max_new_tokens: Some(0),
                n: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut sg_stream = SglangScheduler::generate(&sg, Request::new(sg_req))
            .await
            .expect("SGLang dialect accepts max_new_tokens=0")
            .into_inner();
        let sg_items: Vec<sglang::GenerateResponse> =
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                let mut out = Vec::new();
                while let Some(item) = sg_stream.next().await {
                    out.push(item.expect("ok frame"));
                }
                out
            })
            .await
            .expect("timed out draining SGLang zero-limit stream");
        assert_eq!(sg_items.len(), 1);
        let Some(sglang::generate_response::Response::Complete(done)) = &sg_items[0].response
        else {
            panic!("expected SGLang Complete, got {:?}", sg_items[0]);
        };
        assert!(done.output_ids.is_empty());
        assert_eq!(done.matched_stop, None);

        let (ts, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::TokenSpeed,
                realistic: true,
                output_tokens: 4,
                ..Config::default()
            },
            65_288,
        );
        let ts_req = tokenspeed::GenerateRequest {
            request_id: "ts-zero-max".to_string(),
            tokenized: Some(tokenspeed::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            }),
            sampling_params: Some(tokenspeed::SamplingParams {
                max_new_tokens: Some(0),
                n: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut ts_stream = TokenSpeedScheduler::generate(&ts, Request::new(ts_req))
            .await
            .expect("TokenSpeed dialect accepts max_new_tokens=0")
            .into_inner();
        let ts_items: Vec<tokenspeed::GenerateResponse> =
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                let mut out = Vec::new();
                while let Some(item) = ts_stream.next().await {
                    out.push(item.expect("ok frame"));
                }
                out
            })
            .await
            .expect("timed out draining TokenSpeed zero-limit stream");
        assert_eq!(ts_items.len(), 1);
        let Some(tokenspeed::generate_response::Response::Complete(done)) = &ts_items[0].response
        else {
            panic!("expected TokenSpeed Complete, got {:?}", ts_items[0]);
        };
        assert!(done.output_ids.is_empty());
    }

    #[tokio::test]
    async fn kv_transfer_entry_refusals_leave_requests_and_received_unchanged() {
        let received_ids = |worker: &str| -> Vec<String> {
            serde_json::to_value(crate::admin_ops::AdminOps::received(worker, 0, usize::MAX))
                .expect("receipts serialize")
                .as_array()
                .expect("receipt array")
                .iter()
                .map(|r| {
                    r["request_id"]
                        .as_str()
                        .expect("receipt request_id")
                        .to_string()
                })
                .collect()
        };
        for (role, port) in [
            (Some(Role::Prefill), 65_270),
            (Some(Role::Decode), 65_271),
            (Some(Role::Encode), 65_272),
            (None, 65_273),
        ] {
            let (worker, _stop) = MockScheduler::for_tests(
                Config {
                    role,
                    grpc_wire: SchedulerWire::Vllm,
                    ..Config::default()
                },
                port,
            );
            assert_eq!(worker.ops.requests(), 0, "{role:?}: starts at zero");
            assert!(
                received_ids(&worker.name).is_empty(),
                "{role:?}: starts empty"
            );

            let base_request = |id: &str| {
                let mut req = request(id, &[1, 2, 3], false);
                if role == Some(Role::Encode) {
                    req.ec_transfer_params_json = Some("{}".to_string());
                    req.mm_inputs = Some(vllm::MultimodalInputs {
                        mm_hashes: vec!["h1".to_string()],
                        ..Default::default()
                    });
                }
                req
            };

            let mut bad_legacy = base_request("vw-cnt-legacy");
            bad_legacy.kv_transfer_params = Some(vllm::KvTransferParams {
                remote_host: "10.0.0.9".to_string(),
                remote_port: 0,
            });
            let err = worker
                .generate(Request::new(bad_legacy))
                .await
                .err()
                .unwrap_or_else(|| panic!("{role:?}: invalid legacy pair must be refused"));
            assert_eq!(err.code(), Code::InvalidArgument, "{role:?}: {err:?}");
            assert_eq!(
                err.message(),
                "Invalid kv_transfer_params: remote_host must be set and remote_port must be in [1, 65535].",
                "{role:?}: {err:?}"
            );
            assert_eq!(
                worker.ops.requests(),
                0,
                "{role:?}: legacy refusal uncounted"
            );
            assert!(
                received_ids(&worker.name).is_empty(),
                "{role:?}: legacy refusal files no receipt"
            );

            let mut bad_json = base_request("vw-cnt-json");
            bad_json.kv_transfer_params_json = Some("[1]".to_string());
            let err = worker
                .generate(Request::new(bad_json))
                .await
                .err()
                .unwrap_or_else(|| panic!("{role:?}: non-object JSON must be refused"));
            assert_eq!(err.code(), Code::InvalidArgument, "{role:?}: {err:?}");
            assert_eq!(
                err.message(),
                "kv_transfer_params_json must be a JSON object",
                "{role:?}: {err:?}"
            );
            assert_eq!(worker.ops.requests(), 0, "{role:?}: JSON refusal uncounted");
            assert!(
                received_ids(&worker.name).is_empty(),
                "{role:?}: JSON refusal files no receipt"
            );

            if role == Some(Role::Decode) {
                let missing = request("vw-cnt-missing", &[1, 2, 3], false);
                let err = worker
                    .generate(Request::new(missing))
                    .await
                    .err()
                    .expect("decode missing rendezvous refused by check_rendezvous");
                assert_eq!(err.code(), Code::InvalidArgument, "{err:?}");
                assert!(err.message().contains("kv_transfer_params_json"), "{err:?}");
                assert_eq!(
                    worker.ops.requests(),
                    1,
                    "missing-rendezvous refusal is counted"
                );
                assert_eq!(
                    received_ids(&worker.name),
                    vec!["vw-cnt-missing".to_string()],
                    "missing-rendezvous refusal files a receipt"
                );
            }

            let mut valid = base_request("vw-cnt-valid");
            if role != Some(Role::Encode) {
                valid.kv_transfer_params_json = Some("{}".to_string());
            }
            let frames = read_frames(&worker, valid).await;
            assert!(!frames.is_empty(), "{role:?}: valid request completes");

            match role {
                Some(Role::Decode) => {
                    assert_eq!(worker.ops.requests(), 2);
                    assert_eq!(
                        received_ids(&worker.name),
                        vec!["vw-cnt-missing".to_string(), "vw-cnt-valid".to_string()]
                    );
                }
                Some(Role::Encode) => {
                    assert_eq!(worker.ops.requests(), 0);
                    assert!(received_ids(&worker.name).is_empty());
                }
                Some(Role::Prefill) | None => {
                    assert_eq!(worker.ops.requests(), 1);
                    assert_eq!(received_ids(&worker.name), vec!["vw-cnt-valid".to_string()]);
                }
            }
        }
    }

    #[tokio::test]
    async fn the_roles_are_advertised_as_kv_role_behind_the_connector() {
        let (prefill, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                ..Config::default()
            },
            65_205,
        );
        let frames = read_frames(
            &prefill,
            disaggregated(request("vw-prefill", &[1, 2, 3, 4, 5], true)),
        )
        .await;
        match frames.as_slice() {
            [GenResp::Complete(complete)] => {
                assert!(complete.output_ids.is_empty());
                assert_eq!((complete.prompt_tokens, complete.completion_tokens), (5, 0));
            }
            other => panic!("not the prompt side's completion alone: {other:?}"),
        }
        let info = prefill
            .get_server_info(Request::new(vllm::GetServerInfoRequest {}))
            .await
            .expect("info")
            .into_inner();
        assert_eq!(
            (info.kv_connector.as_str(), info.kv_role.as_str()),
            (KV_CONNECTOR, "kv_producer")
        );
        assert_eq!(
            (
                info.supports_ec_transfer,
                info.ec_connector.as_str(),
                info.ec_role.as_str()
            ),
            (true, EC_CONNECTOR, "ec_consumer"),
            "a prefill worker consumes the encoder's cache"
        );
        let (decode, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Decode),
                ..Config::default()
            },
            65_206,
        );
        let info = decode
            .get_server_info(Request::new(vllm::GetServerInfoRequest {}))
            .await
            .expect("info")
            .into_inner();
        assert_eq!(info.kv_role, "kv_consumer");
        assert!(
            !info.supports_ec_transfer && info.ec_connector.is_empty() && info.ec_role.is_empty(),
            "a decode worker takes no part in the encoder-cache handoff"
        );
        for (connector, want, port) in [
            (crate::config::KvConnector::Nixl, "NixlConnector", 65_209),
            (
                crate::config::KvConnector::MoriIo,
                "MoRIIOConnector",
                65_210,
            ),
        ] {
            let (worker, _stop) = MockScheduler::for_tests(
                Config {
                    role: Some(Role::Prefill),
                    kv_connector: connector,
                    ..Config::default()
                },
                port,
            );
            let info = worker
                .get_server_info(Request::new(vllm::GetServerInfoRequest {}))
                .await
                .expect("info")
                .into_inner();
            assert_eq!(info.kv_connector, want);
            assert_eq!(info.kv_role, "kv_producer");
        }
        let (encode, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Encode),
                grpc_wire: SchedulerWire::Vllm,
                ..Config::default()
            },
            65_210,
        );
        let info = encode
            .get_server_info(Request::new(vllm::GetServerInfoRequest {}))
            .await
            .expect("info")
            .into_inner();
        assert_eq!(
            (
                info.supports_ec_transfer,
                info.ec_connector.as_str(),
                info.ec_role.as_str()
            ),
            (true, EC_CONNECTOR, "ec_producer")
        );
        assert!(
            info.kv_connector.is_empty() && info.kv_role.is_empty(),
            "an encode worker moves no KV cache"
        );
        assert_eq!(
            (
                info.mm_processor.as_str(),
                info.mm_media_ref_schemes.as_str()
            ),
            (MOCK_PROCESSOR, MOCK_REF_SCHEMES),
            "an encode worker takes the media references the gateway forwards"
        );
        let model = encode
            .get_model_info(Request::new(vllm::GetModelInfoRequest {}))
            .await
            .expect("model info")
            .into_inner();
        assert!(
            model.supports_vision,
            "an encode worker is its fleet's vision side"
        );
        let model = prefill
            .get_model_info(Request::new(vllm::GetModelInfoRequest {}))
            .await
            .expect("model info")
            .into_inner();
        assert!(!model.supports_vision, "the other roles stay text-only");
        let (regular, _stop) = MockScheduler::for_tests(Config::default(), 65_207);
        let info = regular
            .get_server_info(Request::new(vllm::GetServerInfoRequest {}))
            .await
            .expect("info")
            .into_inner();
        assert!(info.kv_connector.is_empty() && info.kv_role.is_empty());
        assert!(!info.supports_ec_transfer && info.ec_role.is_empty());
    }

    fn complete_frame(frames: Vec<GenResp>) -> vllm::GenerateComplete {
        assert_eq!(frames.len(), 1, "expected one complete frame");
        match frames.into_iter().next().expect("frame") {
            GenResp::Complete(complete) => complete,
            other @ GenResp::Chunk(_) => panic!("expected Complete, got {other:?}"),
        }
    }

    fn kv_request(id: &str, prompt: &[u32], kv_json: Option<&str>) -> vllm::GenerateRequest {
        let mut req = request(id, prompt, false);
        req.kv_transfer_params_json = kv_json.map(str::to_string);
        req
    }

    #[tokio::test]
    async fn prefill_returns_nixl_and_moriio_transfer_params_on_generate_complete() {
        let (nixl, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                role: Some(Role::Prefill),
                kv_connector: crate::config::KvConnector::Nixl,
                ..Config::default()
            },
            65_240,
        );
        let complete = complete_frame(
            read_frames(
                &nixl,
                kv_request(
                    "req-nixl-1",
                    &[1, 2, 3, 4, 5],
                    Some(r#"{"do_remote_decode":true,"do_remote_prefill":false}"#),
                ),
            )
            .await,
        );
        assert!(complete.output_ids.is_empty());
        assert_eq!(complete.finish_reason, "stop");
        assert_eq!(
            (
                complete.prompt_tokens,
                complete.completion_tokens,
                complete.cached_tokens
            ),
            (5, 0, 0)
        );
        let parsed: Value = serde_json::from_str(
            complete
                .kv_transfer_params_json
                .as_deref()
                .expect("NIXL kv_transfer_params_json"),
        )
        .expect("valid JSON");
        assert_eq!(
            parsed,
            json!({
                "do_remote_prefill": true,
                "do_remote_decode": false,
                "remote_block_ids": [[1]],
                "remote_engine_id": "grpc:65240",
                "remote_request_id": "req-nixl-1",
                "remote_host": "127.0.0.1",
                "remote_port": 5600,
                "tp_size": 1,
                "dcp_size": 1,
                "pp_size": 1,
                "remote_num_tokens": 5,
                "remote_blocks_expiry_time": Value::Null,
                "remote_lease_extension": Value::Null,
                "remote_registration_generation": 0,
                "transfer_mode": "pull",
                "remote_prefill_cached_tokens": 0,
            })
        );
        assert_eq!(
            complete.kv_transfer_params,
            Some(vllm::KvTransferParams {
                remote_host: "127.0.0.1".to_string(),
                remote_port: 5600,
            })
        );

        let (empty_host, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                role: Some(Role::Prefill),
                kv_connector: crate::config::KvConnector::Nixl,
                host: String::new(),
                ..Config::default()
            },
            65_241,
        );
        let empty_complete = complete_frame(
            read_frames(
                &empty_host,
                kv_request(
                    "req-nixl-no-host",
                    &[1, 2],
                    Some(r#"{"do_remote_decode":true,"do_remote_prefill":false}"#),
                ),
            )
            .await,
        );
        assert!(empty_complete.kv_transfer_params_json.is_some());
        assert_eq!(empty_complete.kv_transfer_params, None);

        let (moriio, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                role: Some(Role::Prefill),
                kv_connector: crate::config::KvConnector::MoriIo,
                ..Config::default()
            },
            65_242,
        );
        let moriio_complete = complete_frame(
            read_frames(
                &moriio,
                kv_request(
                    "req-moriio-1",
                    &[10, 20, 30],
                    Some(
                        r#"{"do_remote_decode":true,"do_remote_prefill":false,"transfer_id":"tx-grpc-1","remote_dp_rank":2,"remote_dp_size":4}"#,
                    ),
                ),
            )
            .await,
        );
        let moriio_parsed: Value = serde_json::from_str(
            moriio_complete
                .kv_transfer_params_json
                .as_deref()
                .expect("MoRI-IO kv_transfer_params_json"),
        )
        .expect("valid JSON");
        assert_eq!(
            moriio_parsed,
            json!({
                "do_remote_prefill": true,
                "do_remote_decode": false,
                "remote_block_ids": [[1]],
                "remote_engine_id": "grpc:65242",
                "remote_host": "127.0.0.1",
                "remote_handshake_port": 6301,
                "remote_notify_port": 61005,
                "remote_dp_rank": 2,
                "remote_dp_rank_override": true,
                "remote_dp_size": 4,
                "remote_dp_size_local": 4,
                "tp_size": 1,
                "transfer_id": "tx-grpc-1",
                "remote_prefill_cached_tokens": 0,
            })
        );
        assert_eq!(moriio_complete.kv_transfer_params, None);

        let no_tid = complete_frame(
            read_frames(
                &moriio,
                kv_request(
                    "req-moriio-no-tid",
                    &[10, 20],
                    Some(r#"{"do_remote_decode":true,"do_remote_prefill":false}"#),
                ),
            )
            .await,
        );
        assert_eq!(no_tid.kv_transfer_params_json, None);
        assert_eq!(no_tid.kv_transfer_params, None);
    }

    #[tokio::test]
    async fn prefill_engine_reports_real_cached_tokens_in_nixl_transfer_params() {
        let (worker, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                realistic: true,
                role: Some(Role::Prefill),
                prefill_engine: true,
                kv_connector: crate::config::KvConnector::Nixl,
                engine: engine::EngineParams {
                    block_size: 16,
                    prefix_cache: true,
                    timing: engine::TimingModel::Linear {
                        prefill_tps: 1e9,
                        decode_base_ms: 0.0,
                        decode_per_req_ms: 0.0,
                    },
                    ..Default::default()
                },
                ..Config::default()
            },
            65_243,
        );
        let prompt: Vec<u32> = (1..=32).collect();
        let handoff = Some(r#"{"do_remote_decode":true,"do_remote_prefill":false}"#);

        let first =
            complete_frame(read_frames(&worker, kv_request("req-cache-1", &prompt, handoff)).await);
        assert_eq!(first.cached_tokens, 0);
        let first_json: Value = serde_json::from_str(
            first
                .kv_transfer_params_json
                .as_deref()
                .expect("first NIXL params"),
        )
        .expect("json");
        assert_eq!(first_json["remote_num_tokens"], 32);
        assert_eq!(first_json["remote_prefill_cached_tokens"], 0);

        let second =
            complete_frame(read_frames(&worker, kv_request("req-cache-2", &prompt, handoff)).await);
        assert_eq!(second.cached_tokens, 16);
        let second_json: Value = serde_json::from_str(
            second
                .kv_transfer_params_json
                .as_deref()
                .expect("second NIXL params"),
        )
        .expect("json");
        assert_eq!(second_json["remote_num_tokens"], 32);
        assert_eq!(second_json["remote_prefill_cached_tokens"], 16);
    }

    #[tokio::test]
    async fn prefill_engine_reports_real_cached_tokens_in_moriio_transfer_params() {
        let (worker, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                realistic: true,
                role: Some(Role::Prefill),
                prefill_engine: true,
                kv_connector: crate::config::KvConnector::MoriIo,
                engine: engine::EngineParams {
                    block_size: 16,
                    prefix_cache: true,
                    timing: engine::TimingModel::Linear {
                        prefill_tps: 1e9,
                        decode_base_ms: 0.0,
                        decode_per_req_ms: 0.0,
                    },
                    ..Default::default()
                },
                ..Config::default()
            },
            65_249,
        );
        let prompt: Vec<u32> = (1..=32).collect();

        let first = complete_frame(
            read_frames(
                &worker,
                kv_request(
                    "req-moriio-cache-1",
                    &prompt,
                    Some(
                        r#"{"do_remote_decode":true,"do_remote_prefill":false,"transfer_id":"tx-cache-1"}"#,
                    ),
                ),
            )
            .await,
        );
        assert_eq!(first.cached_tokens, 0);
        let first_json: Value = serde_json::from_str(
            first
                .kv_transfer_params_json
                .as_deref()
                .expect("first MoRI-IO params"),
        )
        .expect("json");
        assert_eq!(first_json["transfer_id"], "tx-cache-1");
        assert_eq!(first_json["remote_prefill_cached_tokens"], 0);

        let second = complete_frame(
            read_frames(
                &worker,
                kv_request(
                    "req-moriio-cache-2",
                    &prompt,
                    Some(
                        r#"{"do_remote_decode":true,"do_remote_prefill":false,"transfer_id":"tx-cache-2"}"#,
                    ),
                ),
            )
            .await,
        );
        assert_eq!(second.cached_tokens, 16);
        let second_json: Value = serde_json::from_str(
            second
                .kv_transfer_params_json
                .as_deref()
                .expect("second MoRI-IO params"),
        )
        .expect("json");
        assert_eq!(second_json["transfer_id"], "tx-cache-2");
        assert_eq!(second_json["remote_prefill_cached_tokens"], 16);
    }

    #[tokio::test]
    async fn prefill_omits_transfer_params_when_connector_request_role_or_fault_forbids_them() {
        let handoff = Some(r#"{"do_remote_decode":true,"do_remote_prefill":false}"#);

        let (mooncake, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                role: Some(Role::Prefill),
                kv_connector: crate::config::KvConnector::Mooncake,
                ..Config::default()
            },
            65_244,
        );
        let mc =
            complete_frame(read_frames(&mooncake, kv_request("req-mc", &[1, 2, 3], handoff)).await);
        assert_eq!(mc.kv_transfer_params_json, None);
        assert_eq!(mc.kv_transfer_params, None);

        let (nixl, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                role: Some(Role::Prefill),
                kv_connector: crate::config::KvConnector::Nixl,
                ..Config::default()
            },
            65_245,
        );
        for (id, payload) in [
            ("req-false", Some(r#"{"do_remote_decode":false}"#)),
            ("req-absent", Some(r#"{"do_remote_prefill":false}"#)),
            ("req-none", None),
        ] {
            let done = complete_frame(read_frames(&nixl, kv_request(id, &[1, 2], payload)).await);
            assert_eq!(done.kv_transfer_params_json, None, "{id}");
            assert_eq!(done.kv_transfer_params, None, "{id}");
        }

        let mut unknown = serde_json::Map::new();
        unknown.insert("kv_connector".to_string(), json!("LMCacheConnectorV1"));
        nixl.overrides.patch_info(&unknown);
        let done = complete_frame(
            read_frames(&nixl, kv_request("req-unknown-conn", &[1, 2], handoff)).await,
        );
        assert_eq!(done.kv_transfer_params_json, None);
        assert_eq!(done.kv_transfer_params, None);

        let (faulty, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                realistic: true,
                role: Some(Role::Prefill),
                kv_connector: crate::config::KvConnector::Nixl,
                ..Config::default()
            },
            65_246,
        );
        faulty.ranks[0]
            .engine
            .fault_fail(Some(engine::RequestFault {
                status: 0,
                stall: std::time::Duration::ZERO,
                after_tokens: Some(0),
                finish_error: true,
                error: None,
                scope: engine::FaultScope::Requests(1),
            }))
            .expect("armed");
        let err_done =
            complete_frame(read_frames(&faulty, kv_request("req-err", &[1, 2, 3], handoff)).await);
        assert_eq!(err_done.finish_reason, "error");
        assert_eq!(err_done.kv_transfer_params_json, None);
        assert_eq!(err_done.kv_transfer_params, None);

        let (decode, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                role: Some(Role::Decode),
                kv_connector: crate::config::KvConnector::Nixl,
                output_tokens: 2,
                ..Config::default()
            },
            65_247,
        );
        let decode_frames =
            read_frames(&decode, kv_request("req-decode", &[1, 2, 3], handoff)).await;
        let decode_complete = match decode_frames.into_iter().last().expect("complete") {
            GenResp::Complete(c) => c,
            other @ GenResp::Chunk(_) => panic!("expected Complete, got {other:?}"),
        };
        assert_eq!(decode_complete.kv_transfer_params_json, None);
        assert_eq!(decode_complete.kv_transfer_params, None);
    }

    #[tokio::test]
    async fn prefill_transfer_params_follow_admin_patch_and_server_arg_for_connector_and_engine_id()
    {
        let mut server_args = std::collections::BTreeMap::new();
        server_args.insert("kv_engine_id".to_string(), "arg-engine".to_string());
        let (worker, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                role: Some(Role::Prefill),
                kv_connector: crate::config::KvConnector::Mooncake,
                server_args,
                ..Config::default()
            },
            65_248,
        );
        let handoff =
            Some(r#"{"do_remote_decode":true,"do_remote_prefill":false,"transfer_id":"tx-patch"}"#);

        let before =
            complete_frame(read_frames(&worker, kv_request("req-p0", &[1, 2], handoff)).await);
        assert_eq!(before.kv_transfer_params_json, None);

        let mut patch = serde_json::Map::new();
        patch.insert("kv_connector".to_string(), json!("NixlConnector"));
        worker.overrides.patch_info(&patch);
        let nixl_done =
            complete_frame(read_frames(&worker, kv_request("req-p1", &[1, 2], handoff)).await);
        let nixl_json: Value = serde_json::from_str(
            nixl_done
                .kv_transfer_params_json
                .as_deref()
                .expect("patched NIXL params"),
        )
        .expect("json");
        assert_eq!(nixl_json["transfer_mode"], "pull");
        assert_eq!(nixl_json["remote_engine_id"], "arg-engine");
        assert_eq!(
            nixl_done.kv_transfer_params,
            Some(vllm::KvTransferParams {
                remote_host: "127.0.0.1".to_string(),
                remote_port: 5600,
            })
        );

        patch.insert("kv_engine_id".to_string(), json!("patch-engine"));
        worker.overrides.patch_info(&patch);
        let id_done =
            complete_frame(read_frames(&worker, kv_request("req-p2", &[1, 2], handoff)).await);
        let id_json: Value = serde_json::from_str(
            id_done
                .kv_transfer_params_json
                .as_deref()
                .expect("patched engine_id params"),
        )
        .expect("json");
        assert_eq!(id_json["remote_engine_id"], "patch-engine");

        patch.insert("kv_connector".to_string(), json!("MoRIIOConnector"));
        patch.insert("moriio_handshake_port".to_string(), json!(7301));
        patch.insert("moriio_notify_port".to_string(), json!(" 7302 "));
        worker.overrides.patch_info(&patch);
        let moriio_done =
            complete_frame(read_frames(&worker, kv_request("req-p3", &[1, 2], handoff)).await);
        let moriio_json: Value = serde_json::from_str(
            moriio_done
                .kv_transfer_params_json
                .as_deref()
                .expect("patched MoRI-IO params"),
        )
        .expect("json");
        assert_eq!(moriio_json["remote_engine_id"], "patch-engine");
        assert_eq!(moriio_json["remote_handshake_port"], 7301);
        assert_eq!(moriio_json["remote_notify_port"], 7302);
        assert_eq!(moriio_json["transfer_id"], "tx-patch");
        assert_eq!(moriio_done.kv_transfer_params, None);

        patch.insert("kv_connector".to_string(), json!("NixlConnector"));
        patch.insert("kv_engine_id".to_string(), json!(42));
        worker.overrides.patch_info(&patch);
        let info = worker
            .get_server_info(Request::new(vllm::GetServerInfoRequest {}))
            .await
            .expect("info")
            .into_inner();
        assert_eq!(info.kv_engine_id, "42");
        let num_done =
            complete_frame(read_frames(&worker, kv_request("req-p4", &[1, 2], handoff)).await);
        let num_json: Value = serde_json::from_str(
            num_done
                .kv_transfer_params_json
                .as_deref()
                .expect("numeric engine_id params"),
        )
        .expect("json");
        assert_eq!(num_json["remote_engine_id"], "42");

        patch.insert("kv_engine_id".to_string(), json!(""));
        worker.overrides.patch_info(&patch);
        let empty_done =
            complete_frame(read_frames(&worker, kv_request("req-p5", &[1, 2], handoff)).await);
        let empty_json: Value = serde_json::from_str(
            empty_done
                .kv_transfer_params_json
                .as_deref()
                .expect("fallback engine_id params"),
        )
        .expect("json");
        assert_eq!(empty_json["remote_engine_id"], "arg-engine");
    }

    #[tokio::test]
    async fn prefill_engine_omits_transfer_params_when_aborted_via_rpc() {
        let (worker, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                realistic: true,
                role: Some(Role::Prefill),
                prefill_engine: true,
                kv_connector: crate::config::KvConnector::Nixl,
                engine: engine::EngineParams {
                    block_size: 16,
                    prefix_cache: true,
                    timing: engine::TimingModel::Linear {
                        prefill_tps: 1e9,
                        decode_base_ms: 0.0,
                        decode_per_req_ms: 0.0,
                    },
                    ..Default::default()
                },
                ..Config::default()
            },
            65_250,
        );
        worker.ranks[0].engine.pause();
        worker.ranks[0]
            .engine
            .restart_publisher()
            .await
            .expect("restarted");

        let mut stream = worker
            .generate(Request::new(kv_request(
                "req-abort-prefill",
                &[1, 2, 3, 4],
                Some(r#"{"do_remote_decode":true,"do_remote_prefill":false}"#),
            )))
            .await
            .expect("accepted")
            .into_inner();
        worker.ranks[0]
            .engine
            .restart_publisher()
            .await
            .expect("restarted");
        assert_eq!(worker.ranks[0].engine.in_flight(), 1);

        worker
            .abort(Request::new(vllm::AbortRequest {
                request_ids: vec!["req-abort-prefill".to_string()],
            }))
            .await
            .expect("abort rpc");

        let frames = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let mut out = Vec::new();
            while let Some(frame) = stream.next().await {
                out.push(frame.expect("clean frame").response.expect("response"));
            }
            out
        })
        .await
        .expect("abort completes stream");
        let done = complete_frame(frames);
        assert_eq!(done.finish_reason, "abort");
        assert_eq!(done.kv_transfer_params_json, None);
        assert_eq!(done.kv_transfer_params, None);
    }

    #[tokio::test]
    async fn an_encode_worker_answers_the_encoder_completion_with_a_handle_per_item() {
        let (encode, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Encode),
                grpc_wire: SchedulerWire::Vllm,
                ..Config::default()
            },
            65_211,
        );
        let refs = |urls: &[&str]| vllm::MediaRefs {
            items: urls
                .iter()
                .map(|url| vllm::MediaRef {
                    modality: common::Modality::Image as i32,
                    url: (*url).to_string(),
                    ..Default::default()
                })
                .collect(),
        };
        let handles_of = |complete: &vllm::GenerateComplete| -> serde_json::Map<String, Value> {
            serde_json::from_str::<Value>(
                complete
                    .ec_transfer_params_json
                    .as_deref()
                    .expect("the handles"),
            )
            .expect("JSON")
            .as_object()
            .expect("an object")
            .clone()
        };

        let mut req = request("vw-encode", &[1, 2, 3], false);
        req.media_refs = Some(refs(&[
            "https://x/a.png",
            "https://x/b.png",
            "https://x/a.png",
        ]));
        req.ec_transfer_params_json = Some("{}".to_string());
        let frames = read_frames(&encode, req).await;
        let [GenResp::Complete(complete)] = frames.as_slice() else {
            panic!("not the encoder's completion alone: {frames:?}");
        };
        assert!(complete.output_ids.is_empty());
        assert_eq!(
            (complete.finish_reason.as_str(), complete.prompt_tokens),
            ("stop", 3)
        );
        let identity = complete.media_identity.as_ref().expect("the identity");
        assert_eq!(identity.prompt_token_ids, vec![1, 2, 3]);
        let batch = identity.mm_inputs.as_ref().expect("one batch");
        assert_eq!(batch.mm_hashes.len(), 3);
        assert_eq!(
            batch.mm_hashes[0], batch.mm_hashes[2],
            "the same reference hashes the same"
        );
        assert_ne!(batch.mm_hashes[0], batch.mm_hashes[1]);
        assert_eq!(
            batch
                .mm_placeholders
                .iter()
                .map(|range| (range.offset, range.length))
                .collect::<Vec<_>>(),
            vec![(0, 1), (1, 1), (2, 1)]
        );
        assert!(batch.pixel_values.is_none());
        let handles = handles_of(complete);
        assert_eq!(handles.len(), 2, "one handle per distinct hash");
        for hash in &batch.mm_hashes {
            let handle = &handles[hash];
            assert_eq!(handle["peer_host"], "127.0.0.1");
            assert_eq!(handle["peer_port"], 65_211);
            assert!(handle["size_bytes"].as_u64().is_some_and(|size| size > 0));
        }

        let mut req = request("vw-encode-pixels", &[4, 5], false);
        req.mm_inputs = Some(vllm::MultimodalInputs {
            pixel_values: Some(vllm::TensorData::default()),
            mm_hashes: vec!["h1".to_string(), "h2".to_string()],
            mm_placeholders: vec![
                vllm::PlaceholderRange {
                    offset: 0,
                    length: 1,
                },
                vllm::PlaceholderRange {
                    offset: 1,
                    length: 1,
                },
            ],
            ..Default::default()
        });
        req.ec_transfer_params_json = Some("{}".to_string());
        let frames = read_frames(&encode, req).await;
        let [GenResp::Complete(complete)] = frames.as_slice() else {
            panic!("not the encoder's completion alone: {frames:?}");
        };
        let batch = complete
            .media_identity
            .as_ref()
            .and_then(|identity| identity.mm_inputs.as_ref())
            .expect("the batch");
        assert_eq!(batch.mm_hashes, vec!["h1", "h2"]);
        assert!(
            batch.pixel_values.is_none(),
            "the identity carries no tensors"
        );
        assert_eq!(
            handles_of(complete).keys().cloned().collect::<Vec<_>>(),
            vec!["h1", "h2"]
        );

        let plain = request("vw-encode-plain", &[1], false);
        let status = encode
            .generate(Request::new(plain))
            .await
            .err()
            .expect("refused without transfer parameters");
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(status.message().contains("ec_transfer_params_json"));
        let mut bare = request("vw-encode-bare", &[1], false);
        bare.ec_transfer_params_json = Some("{}".to_string());
        let status = encode
            .generate(Request::new(bare))
            .await
            .err()
            .expect("refused without a media item");
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(status.message().contains("media item"));
        assert_eq!(
            encode.ops.status()["encodes"],
            2,
            "the two completions are counted on the admin status, the refusals are not"
        );
    }

    #[test]
    fn server_args_and_info_patches_set_the_fields_they_name() {
        let mut info = vllm::GetServerInfoResponse::default();
        set_field(&mut info, "max_running_requests", &json!(8));
        set_field(&mut info, "dp_size", &json!("4"));
        set_field(&mut info, "kv_engine_id", &json!("engine-a"));
        set_field(&mut info, "mm_device_do_normalize", &json!(true));
        set_field(&mut info, "mm_item_hints", &json!("true"));
        set_field(&mut info, "mm_item_detail", &json!("true"));
        set_field(&mut info, "supports_ec_transfer", &json!("true"));
        set_field(&mut info, "ec_role", &json!("ec_consumer"));
        set_field(&mut info, "ec_connector", &json!("ECMooncakeConnector"));
        set_field(&mut info, "ec_zmq_addrs", &json!(["tcp://10.0.0.1:1", ""]));
        set_field(&mut info, "rl.control_url", &json!("http://127.0.0.1:1"));
        assert_eq!(
            (
                info.max_num_seqs,
                info.data_parallel_size,
                info.kv_engine_id.as_str()
            ),
            (8, 4, "engine-a")
        );
        assert!(info.mm_device_do_normalize);
        assert!(info.mm_item_hints);
        assert!(info.mm_item_detail);
        assert_eq!(
            (
                info.supports_ec_transfer,
                info.ec_role.as_str(),
                info.ec_connector.as_str(),
                info.ec_zmq_addrs.clone()
            ),
            (
                true,
                "ec_consumer",
                "ECMooncakeConnector",
                vec!["tcp://10.0.0.1:1".to_string(), String::new()]
            )
        );
        set_field(
            &mut info,
            "ec_zmq_addrs",
            &json!("tcp://10.0.0.2:2, tcp://10.0.0.3:3"),
        );
        assert_eq!(
            info.ec_zmq_addrs,
            vec!["tcp://10.0.0.2:2", "tcp://10.0.0.3:3"]
        );
    }

    #[tokio::test]
    async fn the_admin_fan_out_rpcs_answer_on_this_wire() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_208);
        let flushed = VllmEngine::flush_cache(
            &service,
            Request::new(common::FlushCacheRequest { timeout_s: 0.0 }),
        )
        .await
        .expect("flush")
        .into_inner();
        assert!(flushed.success, "{}", flushed.message);
        assert!(
            flushed.message.ends_with("cache cleared on 0 engine(s)"),
            "{}",
            flushed.message
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let traces = dir.path().join("traces");
        let started = VllmEngine::start_profile(
            &service,
            Request::new(common::StartProfileRequest {
                output_dir: Some(traces.display().to_string()),
                num_steps: Some(2),
                ..Default::default()
            }),
        )
        .await
        .expect("start")
        .into_inner();
        assert!(started.success, "{}", started.message);
        let stopped =
            VllmEngine::stop_profile(&service, Request::new(common::StopProfileRequest {}))
                .await
                .expect("stop")
                .into_inner();
        assert!(stopped.success, "{}", stopped.message);
        let files = std::fs::read_dir(&traces)
            .expect("the output directory")
            .count();
        assert_eq!(files, 1, "{}", stopped.message);
        let again = VllmEngine::stop_profile(&service, Request::new(common::StopProfileRequest {}))
            .await
            .expect("stop")
            .into_inner();
        assert!(!again.success, "a stop with no run in progress is refused");
    }

    #[tokio::test]
    async fn the_served_worker_answers_this_wires_health_check_alone() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("local addr");
        #[expect(
            clippy::disallowed_methods,
            reason = "the server serves until the test process exits"
        )]
        let _server = tokio::spawn(super::super::serve_with_listener(
            Arc::new(Config {
                grpc_wire: SchedulerWire::Vllm,
                ..Config::default()
            }),
            listener,
        ));
        let channel = Channel::from_shared(format!("http://{addr}"))
            .expect("endpoint")
            .connect()
            .await
            .expect("connect");
        let answer = VllmEngineClient::new(channel.clone())
            .health_check(vllm::HealthCheckRequest {})
            .await
            .expect("this wire's health check")
            .into_inner();
        assert!(answer.healthy);
        let other =
            ts::token_speed_scheduler_client::TokenSpeedSchedulerClient::new(channel.clone())
                .health_check(ts::HealthCheckRequest {})
                .await
                .expect_err("another wire's health check");
        assert_eq!(other.code(), Code::Unimplemented);
        let mut health = HealthClient::new(channel);
        let status = |service: &str| HealthCheckRequest {
            service: service.to_string(),
        };
        let served = health
            .check(status(super::super::service_name(SchedulerWire::Vllm)))
            .await
            .expect("the served service")
            .into_inner();
        assert_eq!(served.status(), ServingStatus::Serving);
        let unknown = health
            .check(status(super::super::service_name(
                SchedulerWire::TokenSpeed,
            )))
            .await
            .expect_err("a service the worker does not serve");
        assert_eq!(unknown.code(), Code::NotFound);
    }

    #[tokio::test]
    async fn a_media_items_tokens_are_cached_by_the_item() {
        let (service, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Vllm,
                supports_vision: Some(true),
                realistic: true,
                engine: engine::EngineParams {
                    timing: engine::TimingModel::linear(),
                    ..Default::default()
                },
                ..Config::default()
            },
            65_261,
        );
        let info = service
            .get_model_info(Request::new(vllm::GetModelInfoRequest {}))
            .await
            .expect("model info")
            .into_inner();
        assert!(info.supports_vision, "the start flag's answer");
        let ids: Vec<u32> = (100..116).chain([9; 32]).chain(200..219).collect();
        let mut events = service
            .subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest::default()))
            .await
            .expect("subscribed")
            .into_inner();
        let batch = |hashes: &[&str], spans: &[(u32, u32)], slot, pixels: bool| {
            let span = |&(offset, length)| vllm::PlaceholderRange { offset, length };
            vllm::MultimodalInputs {
                im_token_id: slot,
                mm_hashes: hashes.iter().map(ToString::to_string).collect(),
                mm_placeholders: spans.iter().map(span).collect(),
                pixel_values: pixels.then(vllm::TensorData::default),
                ..Default::default()
            }
        };
        let image = [(16, 32)];
        let mut cached = Vec::new();
        for (id, at, token, batches) in [
            (
                "vw-media-a1",
                16,
                9,
                vec![batch(&["a"], &image, None, true)],
            ),
            (
                "vw-media-a2",
                16,
                9,
                vec![batch(&["a"], &image, None, true)],
            ),
            ("vw-media-b", 16, 9, vec![batch(&["b"], &image, None, true)]),
            (
                "vw-media-b2",
                16,
                9,
                vec![batch(&["b", "c"], &[(16, 32), (16, 32)], None, true)],
            ),
            (
                "vw-media-m7",
                16,
                7,
                vec![batch(&["b"], &image, Some(9), true)],
            ),
            (
                "vw-media-m8",
                16,
                8,
                vec![batch(&["b"], &image, Some(9), true)],
            ),
            (
                "vw-media-o-p",
                16,
                7,
                vec![
                    batch(&["b"], &image, Some(9), true),
                    batch(&["p"], &[(16, 1)], Some(7), true),
                ],
            ),
            (
                "vw-media-o-q",
                16,
                7,
                vec![
                    batch(&["b"], &image, Some(9), true),
                    batch(&["q"], &[(16, 1)], Some(7), true),
                ],
            ),
            (
                "vw-media-b-c",
                16,
                9,
                vec![
                    batch(&["b"], &[(16, 16)], None, true),
                    batch(&["c"], &image, Some(9), true),
                ],
            ),
            (
                "vw-media-a-x",
                16,
                9,
                vec![
                    batch(&["a"], &image, None, true),
                    batch(&["x"], &[], None, false),
                ],
            ),
            (
                "vw-media-d-a1",
                16,
                9,
                vec![batch(&["a"], &[], None, false)],
            ),
            (
                "vw-media-d-a2",
                16,
                9,
                vec![batch(&["a"], &[], None, false)],
            ),
            (
                "vw-media-d-b1",
                16,
                9,
                vec![batch(&["b"], &image, None, false)],
            ),
            (
                "vw-media-d-b2",
                16,
                9,
                vec![batch(&["b"], &[], None, false)],
            ),
            (
                "vw-media-d-a3",
                0,
                99,
                vec![batch(&["a"], &[], None, false)],
            ),
        ] {
            let mut ids = ids.clone();
            ids[at] = token;
            let mut req = request(id, &ids, false);
            let mut batches = batches.into_iter();
            req.mm_inputs = batches.next();
            req.extra_mm_inputs = batches.collect();
            read_frames(&service, req).await;
            cached.push(
                engine::records_since(0, usize::MAX)
                    .into_iter()
                    .find(|record| record.request_id == id)
                    .map(|record| record.cached_tokens),
            );
        }
        let expected = [0, 64, 16, 64, 16, 16, 16, 16, 32, 64, 0, 64, 0, 64, 0].map(Some);
        assert_eq!(cached, expected);
        let stored = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let batch = events.next().await.expect("an item").expect("a batch");
                let stored = batch.events.into_iter().find_map(|event| match event.data {
                    Some(common::kv_cache_event::Data::Stored(stored)) => Some(stored),
                    _ => None,
                });
                if let Some(stored) = stored {
                    break stored;
                }
            }
        })
        .await
        .expect("a stored batch in time");
        assert_eq!(stored.blocks[1].token_ids, [9; 16]);
    }

    #[test]
    fn a_media_reference_keys_on_its_modality_and_its_url() {
        let asked_with = |modality: common::Modality, url: &str| {
            let mut req = request("r", &[1, 2, 3], false);
            req.media_refs = Some(vllm::MediaRefs {
                items: vec![vllm::MediaRef {
                    modality: modality as i32,
                    url: url.to_string(),
                    ..Default::default()
                }],
            });
            asked(&req)
        };
        let image = asked_with(common::Modality::Image, "http://a/1");
        assert_eq!(image, asked_with(common::Modality::Image, "http://a/1"));
        assert_ne!(image, asked_with(common::Modality::Image, "http://a/2"));
        assert_ne!(image, asked_with(common::Modality::Video, "http://a/1"));
        assert!(!image.to_string().contains("http://"), "{image}");
    }

    #[test]
    fn a_hinted_reference_hashes_apart_and_a_plain_one_as_before() {
        let reference = |hints: smg_grpc_client::MediaItemHints| {
            let mut item = vllm::MediaRef {
                modality: common::Modality::Image as i32,
                url: "http://a/1".to_string(),
                ..Default::default()
            };
            item.set_item_hints(hints);
            item
        };
        let plain = reference(smg_grpc_client::MediaItemHints::default());
        let capped = |cap| {
            reference(smg_grpc_client::MediaItemHints {
                max_long_side_pixel: Some(cap),
                fps: None,
                detail: None,
            })
        };
        let detailed = |detail: &str| {
            reference(smg_grpc_client::MediaItemHints {
                max_long_side_pixel: None,
                fps: None,
                detail: Some(detail.to_string()),
            })
        };
        assert_ne!(reference_hash(&plain), reference_hash(&capped(504)));
        assert_ne!(reference_hash(&capped(504)), reference_hash(&capped(1008)));
        assert_ne!(reference_hash(&plain), reference_hash(&detailed("low")));
        assert_ne!(
            reference_hash(&detailed("low")),
            reference_hash(&detailed("high"))
        );
        let mut legacy: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in plain
            .modality
            .to_le_bytes()
            .iter()
            .chain(plain.url.as_bytes())
        {
            legacy ^= u64::from(*byte);
            legacy = legacy.wrapping_mul(0x0100_0000_01b3);
        }
        assert_eq!(reference_hash(&plain), format!("mock-{legacy:016x}"));
    }

    #[test]
    fn a_hinted_reference_keys_apart_from_the_plain_copy() {
        let asked_with = |hints: smg_grpc_client::MediaItemHints| {
            let mut item = vllm::MediaRef {
                modality: common::Modality::Video as i32,
                url: "http://a/1".to_string(),
                ..Default::default()
            };
            item.set_item_hints(hints);
            let mut req = request("r", &[1, 2, 3], false);
            req.media_refs = Some(vllm::MediaRefs { items: vec![item] });
            asked(&req)
        };
        let plain = asked_with(smg_grpc_client::MediaItemHints::default());
        let capped = asked_with(smg_grpc_client::MediaItemHints {
            max_long_side_pixel: Some(504),
            fps: None,
            detail: None,
        });
        let sampled = asked_with(smg_grpc_client::MediaItemHints {
            max_long_side_pixel: None,
            fps: Some(2.0),
            detail: None,
        });
        let low_detail = asked_with(smg_grpc_client::MediaItemHints {
            max_long_side_pixel: None,
            fps: None,
            detail: Some("low".to_string()),
        });
        let high_detail = asked_with(smg_grpc_client::MediaItemHints {
            max_long_side_pixel: None,
            fps: None,
            detail: Some("high".to_string()),
        });
        assert_ne!(plain, capped);
        assert_ne!(plain, sampled);
        assert_ne!(capped, sampled);
        assert_ne!(plain, low_detail);
        assert_ne!(low_detail, high_detail);
        assert_ne!(capped, low_detail);
        let legacy = media_id(
            "",
            format!("{}\nhttp://a/1", common::Modality::Video as i32).as_bytes(),
        );
        assert_eq!(
            plain["media_ids"][0],
            Value::String(legacy),
            "a plain reference folds as before hints existed"
        );
    }

    #[test]
    fn a_first_token_grammar_and_template_kwargs_key_apart() {
        let first_token = |mut req: vllm::GenerateRequest| {
            if let Some(params) = req.sampling_params.as_mut() {
                params.grammar_from_first_token = true;
            }
            req
        };
        let mut plain = request("r", &[1, 2, 3], false);
        if let Some(params) = plain.sampling_params.as_mut() {
            params.constraint = Some(vllm::sampling_params::Constraint::Regex("a+".into()));
        }
        assert_ne!(
            asked(&first_token(plain.clone())),
            asked(&plain),
            "a first-token grammar keys apart"
        );
        let free = request("r", &[1, 2, 3], false);
        assert_eq!(asked(&first_token(free.clone())), asked(&free));
        let kwargs = |text: &str| {
            let mut req = plain.clone();
            req.chat_template_kwargs_json = Some(text.to_string());
            asked(&req)
        };
        let enabled = kwargs(r#"{"thinking_mode":"enabled"}"#);
        assert_ne!(enabled, asked(&plain), "template kwargs key apart");
        assert_eq!(enabled, kwargs(r#"{ "thinking_mode": "enabled" }"#));
        assert_ne!(enabled, kwargs(r#"{"thinking_mode":"disabled"}"#));
        assert_ne!(kwargs(""), asked(&plain));
        let neither = asked(&plain);
        for name in [
            "grammar_from_first_token",
            "chat_template_kwargs",
            "chat_template_kwargs_json",
        ] {
            assert!(neither.get(name).is_none(), "{name}: {neither}");
        }
    }

    #[test]
    fn asked_marks_refused_kv_transfer_params_without_moving_valid_keys() {
        let plain = request("r", &[1, 2, 3], false);
        let plain_asked = asked(&plain);
        assert!(plain_asked.get("kv_transfer_params_refused").is_none());

        let mut valid_legacy = plain.clone();
        valid_legacy.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: "10.0.0.9".to_string(),
            remote_port: 5600,
        });
        assert_eq!(asked(&valid_legacy), plain_asked);

        let mut valid_json = plain.clone();
        valid_json.kv_transfer_params_json = Some(r#"{"do_remote_prefill":true}"#.to_string());
        assert_eq!(asked(&valid_json), plain_asked);

        let mut valid_json_over_bad_legacy = valid_json;
        valid_json_over_bad_legacy.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: "10.0.0.9".to_string(),
            remote_port: 65_536,
        });
        assert_eq!(asked(&valid_json_over_bad_legacy), plain_asked);

        let mut bad_legacy = plain.clone();
        bad_legacy.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: "10.0.0.9".to_string(),
            remote_port: 65_536,
        });
        let bad_legacy_asked = asked(&bad_legacy);
        assert_eq!(bad_legacy_asked["kv_transfer_params_refused"], json!(true));
        assert_ne!(
            script::ask_fold(&bad_legacy_asked),
            script::ask_fold(&plain_asked)
        );

        let mut bad_json = plain;
        bad_json.kv_transfer_params_json = Some("[1]".to_string());
        let bad_json_asked = asked(&bad_json);
        assert_eq!(bad_json_asked["kv_transfer_params_refused"], json!(true));
        assert_ne!(
            script::ask_fold(&bad_json_asked),
            script::ask_fold(&plain_asked)
        );
    }

    #[tokio::test]
    async fn an_encode_worker_takes_its_media_at_the_cost_per_item() {
        use std::time::Duration;

        use common::Modality::{Image, Video};
        use futures::FutureExt;

        use crate::grpc::encode_wait;

        let encode = |items: &[(common::Modality, &str)]| {
            let mut req = request("vw-encode-cost", &[1, 2, 3], false);
            req.media_refs = Some(vllm::MediaRefs {
                items: items
                    .iter()
                    .map(|(modality, url)| vllm::MediaRef {
                        modality: *modality as i32,
                        url: (*url).to_string(),
                        ..Default::default()
                    })
                    .collect(),
            });
            req.ec_transfer_params_json = Some("{}".to_string());
            req
        };
        let worker = |encode_ms_per_item, port| {
            MockScheduler::for_tests(
                Config {
                    role: Some(Role::Encode),
                    grpc_wire: SchedulerWire::Vllm,
                    encode_ms_per_item,
                    ..Config::default()
                },
                port,
            )
        };
        let media = [(Image, "https://x/a.png"), (Video, "https://x/v.mp4")];
        let (free, _stop) = worker(0, 65_415);
        VllmEngine::generate(&free, Request::new(encode(&media)))
            .now_or_never()
            .expect("no cost per item: out at the first poll")
            .expect("the encoder's completion");
        let mut batch = request("vw-encode-batch", &[1, 2], false);
        batch.mm_inputs = Some(vllm::MultimodalInputs {
            mm_hashes: vec!["h-a".to_string(), "h-b".to_string()],
            modality: Video as i32,
            ..Default::default()
        });
        batch.ec_transfer_params_json = Some("{}".to_string());
        read_frames(&free, batch).await;
        let status = free.ops.status();
        assert_eq!(status["encodes"], 2);
        assert_eq!(
            status["encode_references"],
            json!({"image": 1, "video": 3, "audio": 0})
        );

        let (priced, _stop) = worker(20, 65_416);
        let call = VllmEngine::generate(&priced, Request::new(encode(&media)));
        tokio::pin!(call);
        assert!(
            call.as_mut().now_or_never().is_none(),
            "the completion waits for its media"
        );
        let status = priced.ops.status();
        assert_eq!(status["encodes"], 1);
        assert_eq!(
            status["encode_references"],
            json!({"image": 1, "video": 1, "audio": 0})
        );
        assert_eq!(
            encode_wait(20, 2),
            Duration::from_millis(40),
            "the wait: 20 ms for each of the two counted"
        );
        tokio::time::timeout(Duration::from_secs(60), call)
            .await
            .expect("the priced completion comes")
            .expect("the encoder's completion");
    }
}
