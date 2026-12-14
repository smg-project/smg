//! The vLLM engine service of the mock gRPC worker: this proto's `Generate`
//! read into the core's input (its logprobs ride in the sampling params, its
//! prompt in a `oneof` the gateway always fills with token ids) and the
//! core's frames shaped into its chunks and completions; its info (a struct
//! of named fields, not a bag of server args: the width is
//! `data_parallel_size`, a role is `kv_role` behind `kv_connector` and, for
//! the encoder-cache handoff, `ec_role` behind `ec_connector`), loads and
//! KV-event subscription. An encode worker answers the encoder's completion
//! alone ([`encoder_completion`]).
//! The admin fan-out's flush and profile RPCs are answered by the core, the
//! same on every wire.

use std::pin::Pin;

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
    admin_ops::Call,
    config::{Config, Role},
    drain::InFlight,
    engine::KvEventStream,
    replay::f32_json,
    script::{self, MatchedStop},
};

/// The gRPC paths of this wire's two info calls, as a recorder writes them
/// beside a record file ([`script::recorded_info`]).
const MODEL_INFO_CALL: &str = "/vllm.grpc.engine.VllmEngine/GetModelInfo";
const SERVER_INFO_CALL: &str = "/vllm.grpc.engine.VllmEngine/GetServerInfo";
const TOKENIZER_CALL: &str = "/vllm.grpc.engine.VllmEngine/GetTokenizer";

/// The model of a record file made on this wire ([`super::recorded_model`]).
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

/// What a `Generate` request asks beyond its prompt, under the names every
/// wire's recorded lines use (`recorded.asked`): the recorder writes it and a
/// replay keys on it ([`script::ask_fold`]). A media item reads as its
/// content hash, a batch that states no hash as the one item with no hash
/// it counts for, at its place, and a media reference as the fold of its
/// modality and URL whatever its length, with its per-item hints when it
/// carries some ([`media_id`]): a reference can carry a credential, and a
/// record file keeps what this returns. A reference without hints folds as
/// it did before hints existed. A constraint started at the first token
/// (where the request has a constraint, as the engine reads it) and the chat
/// template's kwargs (the value they parse to, so their spelling moves no
/// key; text that does not parse keys as itself) are part of it only where the
/// request sets them, so a request that sets neither keeps its key.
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
        // An item for each hash a batch states, as the other two wires
        // count the same items, and one for a batch that states none.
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
    }
    asked
}

pub(super) type Server = VllmEngineServer<MockScheduler>;
type GenStream = Pin<Box<dyn Stream<Item = Result<vllm::GenerateResponse, Status>> + Send>>;

/// What this wire's servicer calls itself.
const SERVER_TYPE: &str = "vllm-grpc";
/// The connector a disaggregated mock worker advertises on this wire: the one
/// that carries the mock's transport (`super::KV_TRANSPORT`), which the
/// gateway reads the transport off.
const KV_CONNECTOR: &str = "MooncakeConnector";
/// The encoder-cache connector an encode worker and a prefill worker
/// advertise on this wire: the pull connector, whose handles name the
/// encoder's own address (`peer_host`, `peer_port`) and whose consumer
/// advertises no destination list, so the gateway reserves nothing before
/// the encode and validates the handles alone.
const EC_CONNECTOR: &str = "ECCPUConnector";
/// The media processor an encode worker advertises (`mm_processor`): the
/// gateway forwards media references to a vLLM encoder that names one, and
/// this worker turns each reference into a hash and a handle.
const MOCK_PROCESSOR: &str = "mock";
/// The reference schemes an encode worker takes (`mm_media_ref_schemes`):
/// it fetches nothing, so any scheme the gateway forwards is fine.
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
        let asked = script::recorded().then(|| asked(&req));
        // An encode worker answers the encoder's completion alone: nothing
        // reaches the core and no script is read, but the realistic engine's
        // fault and admission hooks apply as to the prefill role, and the
        // request counts in flight until its completion is out. The
        // completion's own checks come first, as the prefill role checks its
        // input before the hooks: a request sent to the wrong pool is refused
        // without spending an armed fault.
        if self.cfg.role == Some(Role::Encode) {
            let in_flight = InFlight::enter_on(&self.in_flight);
            let request_id = std::mem::take(&mut req.request_id);
            let pin = req.data_parallel_rank;
            let taken = media_taken(&req);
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
        // One road for a request's media, chosen as the engine's servicer
        // chooses it. Where a batch carries tensors (pixels, or the grid
        // tensors the decode side of a pair keeps), the i-th hash of each
        // such batch keys the batch's i-th placeholder span, the tokens of
        // the batch's image token id alone where it names one, and a batch
        // without tensors keys nothing.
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
        // Where no batch carries tensors, as on the decode side of a pair
        // that holds the language model alone, every batch's hashes, in
        // order, salt the prompt as a whole, folded with its first token
        // into the key of that token.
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
        // The pair's rendezvous on this wire is the connector's parameters,
        // opaque to the mock: present in either form, or absent. A typed
        // pair that names no host or port is carried, not absent: the check
        // reports it under its own field, not as a missing JSON form.
        let rendezvous = if req
            .kv_transfer_params_json
            .as_deref()
            .is_some_and(|json| !json.is_empty())
        {
            Rendezvous::Opaque
        } else {
            match req.kv_transfer_params {
                Some(params) if !params.remote_host.is_empty() && params.remote_port > 0 => {
                    Rendezvous::Opaque
                }
                Some(params) => Rendezvous::Emptied {
                    field: "kv_transfer_params",
                    host: params.remote_host,
                    port: params.remote_port,
                },
                None => Rendezvous::None,
            }
        };
        let frames = self
            .generate_frames(GenerateInput {
                request_id: req.request_id,
                prompt_ids,
                rendered,
                choices: usize::try_from(params.n).unwrap_or(usize::MAX),
                max_new: params.max_tokens,
                stream: req.stream,
                // The alternatives per token; -1 (all) reads as none beyond
                // the sampled token's own.
                logprobs: params.logprobs.map(|top| usize::try_from(top).unwrap_or(0)),
                // This proto carries no scores row for requested token ids.
                score_ids: Vec::new(),
                named_logprobs: params.logprobs.map(i64::from),
                named_score_ids: Vec::new(),
                pin: req.data_parallel_rank,
                rendezvous,
                // The encoder answers before the gateway sends the prefill
                // its handles: nothing is left to wait for.
                encode_items: 0,
                media: Box::new(move || media),
                asked,
                traceparent,
            })
            .await?;
        Ok(Response::new(Box::pin(
            frames.map(|item| item.map(response)),
        )))
    }

    /// One vector per request, deterministic from the input's ids
    /// ([`super::embedding_of`]); the prompt tokens are the ids' count.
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
        self.ops.record_call(Call::Health);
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
        self.ops.record_call(Call::GetModelInfo);
        self.overrides.model_info().refusal("model info")?;
        // A replay of a record file made on this wire answers what the
        // recorded engine did; a tokenizer stated on the command line is the
        // one of this host, so its path goes in place of the engine's own.
        if let Some(recorded) = script::recorded_info(MODEL_INFO_CALL) {
            let mut info = vllm::GetModelInfoResponse::decode(recorded)
                .map_err(|e| Status::internal(format!("the recorded model info: {e}")))?;
            if super::own_tokenizer(&self.cfg) {
                info.tokenizer_path.clone_from(&self.cfg.tokenizer_path);
            }
            return Ok(Response::new(info));
        }
        let mut info = vllm::GetModelInfoResponse {
            model_path: self.cfg.model_id.clone(),
            is_generation: true,
            max_context_length: self.cfg.context_length,
            vocab_size: 32000,
            // On this wire the field is the servicer's own verdict, so the
            // gateway reads a `false` as one: a text-only mock, unless the
            // admin API says otherwise. An encode worker is the vision side
            // of its fleet: it takes the media, so it reads as vision-capable
            // unless the admin API says otherwise.
            supports_vision: self
                .overrides
                .info_bool("supports_vision")
                .unwrap_or_else(|| self.cfg.role == Some(Role::Encode)),
            served_model_name: self.cfg.model_id.clone(),
            tokenizer_path: self.cfg.tokenizer_path.clone(),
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
        self.ops.record_call(Call::GetServerInfo);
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
        // A disaggregated worker advertises its role as this wire's servicer
        // does: the connector of the KV handoff and its side of it (the
        // prefill side produces, the decode side consumes), and the connector
        // of the encoder-cache handoff and its side of it (an encode worker
        // produces, a prefill worker consumes; a decode worker takes no
        // part). The rendezvous port is the operator's to tell the gateway,
        // as for the engine.
        if let Some(role) = self.cfg.role {
            let kv_role = match role {
                Role::Prefill => Some("kv_producer"),
                Role::Decode => Some("kv_consumer"),
                Role::Encode => None,
            };
            if let Some(kv_role) = kv_role {
                info.kv_connector = KV_CONNECTOR.to_string();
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
            // An encode worker processes the media references the gateway
            // forwards to it (it names each one by a digest and hands out a
            // handle), as an engine encoder with a worker-side processor
            // does, so it advertises one and the schemes it takes.
            if role == Role::Encode {
                info.mm_processor = MOCK_PROCESSOR.to_string();
                info.mm_media_ref_schemes = MOCK_REF_SCHEMES.to_string();
            }
        }
        // The configured server args and the admin API's info patch land in
        // the fields they name.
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
        self.ops.record_call(Call::GetLoads);
        let loads: Vec<vllm::SchedulerLoad> = self
            .load_rows(request.into_inner().dp_rank)?
            .into_iter()
            .map(|(dp_rank, s, fields)| vllm::SchedulerLoad {
                dp_rank,
                num_running_reqs: s.num_running_reqs,
                num_waiting_reqs: s.num_waiting_reqs,
                num_total_reqs: s.num_running_reqs.saturating_add(s.num_waiting_reqs),
                num_used_tokens: s.num_used_tokens,
                max_total_num_tokens: s.max_total_num_tokens,
                token_usage: s.token_usage,
                gen_throughput: s.gen_throughput,
                prefill_throughput: s.prefill_throughput,
                cache_hit_rate: s.cache_hit_rate,
                utilization: s.token_usage,
                max_running_requests: s.max_running_requests,
                num_waiting_uncached_tokens: s.num_waiting_uncached_tokens,
                values: fields.into_values(),
            })
            .collect();
        Ok(Response::new(vllm::GetLoadsResponse {
            timestamp: String::new(),
            version: "mock".to_string(),
            dp_rank_count: i32::try_from(loads.len()).unwrap_or(i32::MAX),
            loads,
        }))
    }

    async fn get_tokenizer(
        &self,
        _request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        self.ops.record_call(Call::GetTokenizer);
        // A replay hands back the fetch its record holds; the mock has no
        // tokenizer artifacts of its own to serve.
        match super::recorded_tokenizer(&self.cfg, TOKENIZER_CALL)? {
            Some(chunks) => Ok(Response::new(chunks)),
            None => Err(Status::unimplemented("mock-worker")),
        }
    }

    async fn subscribe_kv_events(
        &self,
        request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        self.ops.record_call(Call::SubscribeKvEvents);
        Ok(Response::new(self.kv_events(request.into_inner())?))
    }
}

/// A frame in this wire's shape (its responses carry no request id). A
/// chunk carries the running counts and the completion the whole output and
/// the totals, as the Rust servicer streams them; the deprecated Python
/// servicer streamed per-chunk deltas, and the gateway sums the chunk ids
/// under either shape.
fn response(frame: Frame) -> vllm::GenerateResponse {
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
        Frame::Complete(complete) => GenResp::Complete(vllm::GenerateComplete {
            output_ids: complete.output_ids,
            finish_reason: complete.finish_reason,
            prompt_tokens: complete.prompt_tokens,
            completion_tokens: complete.completion_tokens,
            cached_tokens: complete.cached_tokens,
            output_logprobs: complete.logprobs.map(logprobs),
            matched_stop: complete.matched_stop.map(|stop| match stop {
                MatchedStop::Token(id) => vllm::generate_complete::MatchedStop::MatchedTokenId(id),
                MatchedStop::Text(text) => {
                    vllm::generate_complete::MatchedStop::MatchedStopStr(text)
                }
            }),
            index: complete.index,
            ..Default::default()
        }),
    };
    vllm::GenerateResponse {
        response: Some(response),
    }
}

/// The frame's logprobs in this wire's shape, one top entry per position.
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

/// The media an encoder completion takes, by [`Media`] in its order: each
/// media reference under its own modality, or each hash of a
/// router-preprocessed batch under the batch's, as [`encoder_completion`]
/// answers one hash per media item.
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

/// An encode worker's answer to a `Generate`: the encoder's token-less
/// completion the gateway consumes (`finish_reason` stop, no output), with
/// the media identity (the prompt ids as sent, one hash per media item under
/// its placeholder) and one encoder-cache transfer handle per hash in the
/// pull connector's shape (`peer_host`, `peer_port`, `size_bytes`). The
/// hashes are the request's own for router-preprocessed batches, whose
/// tensors the identity drops, and a digest of each reference's URL for
/// media references, so a repeated image repeats its hash and its handle.
/// A request without transfer parameters, or without a media item, is
/// refused: the gateway sends such a request to a worker it did not select
/// as an encoder.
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

/// The hash an encode worker gives a media reference: a digest of its
/// modality and URL (FNV-1a over the bytes), with its per-item hints and
/// detail when it carries some, hex under a `mock-` prefix, the same for the
/// same reference. A reference without hints hashes as it did before hints
/// existed.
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

/// A multimodal batch without its tensors: the hashes, placeholders, token id
/// and modality a decode side reads, as a prefill side's identity carries them.
fn without_tensors(batch: vllm::MultimodalInputs) -> vllm::MultimodalInputs {
    vllm::MultimodalInputs {
        im_token_id: batch.im_token_id,
        mm_placeholders: batch.mm_placeholders,
        mm_hashes: batch.mm_hashes,
        modality: batch.modality,
        ..Default::default()
    }
}

/// Set the field of `info` that `key` names, from a configured server arg
/// or an admin info patch: the keys the gateway reads off this wire's info,
/// with the other wires' spellings of the width and the running window
/// taken too. A key naming no field of this info is dropped with a warning
/// (the wires whose info is a struct of server args carry any key).
fn set_field(info: &mut vllm::GetServerInfoResponse, key: &str, value: &Value) {
    let text = || match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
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
        // The model info's, read there.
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

    /// The request with the connector parameters the gateway sets for a
    /// disaggregated pair on this wire, opaque to the mock.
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

    /// A scripted answer streams as this wire's chunks (one per token, the
    /// running count on each) and ends with its completion; the logprobs
    /// ride along with the alternatives the sampling params ask for, and
    /// the matched stop text comes back in the proto's `oneof`.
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

    /// A request for two choices takes one scripted answer per choice, each
    /// completion under its index, as a non-streaming request reads them.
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

    /// A call on this wire that takes a scripted answer leaves what it asked
    /// under its worker ([`script::asked`]): the choices as the request names
    /// them (`n`), its token limit (`max_tokens`), the stream flag and the
    /// top logprobs as it names them (`logprobs`: -1 here, every
    /// alternative); this proto has no ids to score.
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

    /// A scripted call keeps the `traceparent` its metadata carries.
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

    /// A call is kept as it takes its answer, beside the hit: one whose
    /// scripted text cannot go on the wire (no tokenizer is loaded here) is
    /// refused, and what it asked stands under its worker all the same.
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

    /// The canned ids come as they do on every wire; a text prompt is the
    /// one input this wire carries that the mock does not serve.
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

    /// A pinned request runs on its rank's engine, a pin past the ranks is
    /// refused as the servicers refuse it, and the width is this wire's
    /// `data_parallel_size`.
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

    /// A decode worker on this wire refuses a request without the connector
    /// parameters the gateway sets for the pair, as the HTTP wire refuses a
    /// request without its `bootstrap_room`. A prefill worker takes one: the
    /// gateway names the pair to the decode side, and relays the parameters
    /// to the prefill under some connectors alone. With either form of them
    /// (the JSON, the typed host and port) both sides answer.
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

    /// A typed pair that names no host or no port is refused as that pair,
    /// not as a missing `kv_transfer_params_json`: the legacy connector path
    /// sends the typed pair, so an unresolved bootstrap host there reads under
    /// its own field, with the port as the wire carried it. The prefill side
    /// takes it, as it takes a request without the parameters.
    #[tokio::test]
    async fn an_emptied_typed_pair_is_refused_under_its_own_field() {
        let (decode, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Decode),
                grpc_wire: SchedulerWire::Vllm,
                ..Config::default()
            },
            65_236,
        );
        let mut emptied = request("vw-e1", &[1, 2, 3], false);
        emptied.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: String::new(),
            remote_port: 0,
        });
        let refused = decode
            .generate(Request::new(emptied))
            .await
            .err()
            .expect("an emptied pair, not a stream");
        assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
        assert!(
            refused
                .message()
                .contains("kv_transfer_params names no rendezvous (host \"\", port 0)"),
            "{refused:?}"
        );
        let mut no_port = request("vw-e2", &[1, 2, 3], false);
        no_port.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: "10.0.0.9".to_string(),
            remote_port: 0,
        });
        let refused = decode
            .generate(Request::new(no_port))
            .await
            .err()
            .expect("no port, not a stream");
        assert!(
            refused.message().contains("host \"10.0.0.9\", port 0"),
            "{refused:?}"
        );
        // The other half of the guard, with a port the wire's uint32 carries
        // and an i32 would not: the refusal names it whole.
        let mut no_host = request("vw-e4", &[1, 2, 3], false);
        no_host.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: String::new(),
            remote_port: 3_000_000_000,
        });
        let refused = decode
            .generate(Request::new(no_host))
            .await
            .err()
            .expect("no host, not a stream");
        assert!(
            refused.message().contains("host \"\", port 3000000000"),
            "{refused:?}"
        );
        let (prefill, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                grpc_wire: SchedulerWire::Vllm,
                ..Config::default()
            },
            65_237,
        );
        let mut emptied = request("vw-e3", &[1, 2, 3], false);
        emptied.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: String::new(),
            remote_port: 0,
        });
        assert!(
            !read_frames(&prefill, emptied).await.is_empty(),
            "the prefill side takes an emptied pair, as it takes none"
        );
    }

    /// A prefill worker answers the prompt side's completion alone and
    /// advertises its roles as this wire's servicer does: the KV connector
    /// and the producer side of that handoff, the encoder-cache connector and
    /// the consumer side of that one; a decode worker the KV consumer side
    /// alone; an encode worker the encoder-cache producer side alone; a
    /// regular worker none of them.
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

    /// An encode worker answers the encoder's completion alone, in the shape
    /// the gateway's encode stage consumes: no output, `stop`, the prompt
    /// ids as sent, one hash per media item under its placeholder, and one
    /// pull-connector handle per hash naming this worker's address. A
    /// reference's hash is a digest of the reference, so a repeated image
    /// repeats it; a router-preprocessed batch keeps its own hashes and
    /// loses its tensors. A request without transfer parameters or without
    /// a media item is refused.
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

        // A router-preprocessed batch: its hashes and placeholders stay, its
        // tensors go, the handles follow its hashes.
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

        // Refusals: no transfer parameters, and no media item.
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

    /// A configured server arg or an admin info patch lands in the field it
    /// names, the other wires' spellings included; an unknown key is dropped.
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

    /// The admin fan-out's three RPCs on this wire call the core's answers:
    /// the flush succeeds, a profiling run starts and stops with one trace
    /// file in the requested directory, and a second stop is refused.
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

    /// The served worker answers this wire's health check and names its
    /// service on the standard health service; the other wires' checks are
    /// unimplemented there, which is how the gateway tells the runtime.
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

    /// A regular worker started with `--supports-vision true` reports it, and
    /// the realistic engine keys a media item's tokens by the item's hash:
    /// the same item is served from the cache, another item under the same
    /// placeholder id parts the prompt at the item's first token.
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
        // A block of text, two blocks under the image token id, text again.
        let ids: Vec<u32> = (100..116).chain([9; 32]).chain(200..219).collect();
        let mut events = service
            .subscribe_kv_events(Request::new(common::SubscribeKvEventsRequest::default()))
            .await
            .expect("subscribed")
            .into_inner();
        // A batch as a request carries it: its hashes, its spans, the image
        // token id it names and whether it carries pixels.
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
        // A request's batches and one token it sends by its place: 9 at 16 is
        // the prompt as it stands. "b2" names the span twice: the hash that
        // comes first keys it, so it is the prompt of "b". "m7" and "m8" name
        // the image token id and send a marker first under the span, which
        // stays as sent: the image of "b" behind another marker parts there.
        // "o-p" and "o-q" name that marker's id for a second item over the
        // first one's span: the marker is the second item's, and another
        // such item parts the prompt there. "b-c" ends an item of no named
        // id halfway under an item of "c" that names the image token id: the
        // first keeps its tokens and the rest are the second's, the prompt
        // of "b" for one block more. "a-x" carries a batch of hashes
        // alone beside the pixels of "a": it keys nothing. The last five
        // carry no tensor, as the decode side of a pair does: the hashes
        // salt the whole prompt whether or not a span is named, and the last
        // of them, under the hashes of "d-a1", differs from it in the first
        // token alone.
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
        // The item is in a block's key alone: the stored-block events keep
        // the ids as sent, as the gateway's index hashes a request's. The
        // first request's second block is the image token id sixteen times.
        let stored = loop {
            let batch = events.next().await.expect("an item").expect("a batch");
            let stored = batch.events.into_iter().find_map(|event| match event.data {
                Some(common::kv_cache_event::Data::Stored(stored)) => Some(stored),
                _ => None,
            });
            if let Some(stored) = stored {
                break stored;
            }
        };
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
        // The same URL under another modality asks another answer.
        assert_ne!(image, asked_with(common::Modality::Video, "http://a/1"));
        // A record file keeps the fold of a reference, never its URL.
        assert!(!image.to_string().contains("http://"), "{image}");
    }

    /// An encode worker's hash of a reference folds its hints in when it
    /// carries some, so two differently capped copies of one URL get two
    /// handles; a reference without hints hashes as it did before hints
    /// existed.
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

    /// A reference's per-item hints are part of what it asks: a hinted copy
    /// of a URL keys apart from the plain one and from another hint, and the
    /// plain one keys as it did before hints existed.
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

    /// A constraint started at the first token and the chat template's
    /// kwargs are part of what a request asks: each keys apart from the
    /// request that sets neither, the start only where the request has a
    /// constraint and the kwargs whatever their spelling; that request states
    /// neither, as a line recorded before they were read does.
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
        // With no constraint the start leaves the answer alone.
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
        // Text that does not parse keys as itself, apart from no kwargs.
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

    /// An encode worker's completion counts each media reference under its
    /// own modality in the admin answer, and each hash of a preprocessed
    /// batch under the batch's; under `encode_ms_per_item` the completion
    /// waits for them: still pending at its first poll, the media counted,
    /// its wait the cost of each times the media counted, then out. At the
    /// default 0 it is out at its first poll.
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
