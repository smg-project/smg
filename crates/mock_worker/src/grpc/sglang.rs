//! The SGLang scheduler service of the mock gRPC worker: this proto's
//! `Generate` read into the core's input and the core's frames shaped into
//! its chunks and completions (under the request's id, as this wire repeats
//! it); its info (a struct of server args, as the TokenSpeed wire's: the
//! width `dp_size`, a role `disaggregation_mode` with the prefill side's
//! bootstrap port), loads and KV-event subscription. Its embedding and LoRA
//! RPCs are unimplemented, as the mock serves generation alone.
//! The admin fan-out's flush and profile RPCs are answered by the core, the
//! same on every wire.

use std::{collections::BTreeMap, pin::Pin};

use enc::sglang_encoder_server::{SglangEncoder, SglangEncoderServer};
use engine_zmq_client::protocol::sglang::multimodal::SglangWireTensor;
use futures::{Stream, StreamExt};
use prost::Message;
use sg::{
    generate_response::Response as GenResp,
    sglang_scheduler_server::{SglangScheduler, SglangSchedulerServer},
};
use smg_grpc_client::{
    common_proto as common, sglang_encoder_proto as enc,
    sglang_managed::{
        proto as epd, validate_binding, validate_encode_plan, validate_prepared_request, Limits,
        VERSION,
    },
    sglang_proto as sg,
};
use tonic::{Request, Response, Status};

use super::{
    constraint, media_id, media_identity, Frame, GenerateInput, LogProbs, Media, MediaSpan,
    MockScheduler, Rendezvous, Shaping, TokenizerStream,
};
use crate::{
    admin_ops::Call,
    config::Role,
    drain::InFlight,
    engine::KvEventStream,
    replay::f32_json,
    script::{self, MatchedStop},
};

/// The gRPC paths of this wire's two info calls, as a recorder writes them
/// beside a record file ([`script::recorded_info`]).
const MODEL_INFO_CALL: &str = "/sglang.grpc.scheduler.SglangScheduler/GetModelInfo";
const SERVER_INFO_CALL: &str = "/sglang.grpc.scheduler.SglangScheduler/GetServerInfo";
const TOKENIZER_CALL: &str = "/sglang.grpc.scheduler.SglangScheduler/GetTokenizer";

/// The model of a record file made on this wire ([`super::recorded_model`]).
pub(super) fn recorded_model() -> Option<super::RecordedModel> {
    let recorded = script::recorded_info(MODEL_INFO_CALL)?;
    let info = sg::GetModelInfoResponse::decode(recorded).ok()?;
    Some(super::RecordedModel {
        max_context_length: info.max_context_length,
        max_req_input_len: info.max_req_input_len,
        vocab_size: info.vocab_size,
        supports_vision: info.supports_vision,
        model_type: info.model_type,
        architectures: info.architectures,
        eos_token_ids: info.eos_token_ids,
        pad_token_id: info.pad_token_id,
        bos_token_id: info.bos_token_id,
        default_sampling_params_json: info.default_sampling_params_json,
    })
}

/// The one identity of a media batch: the feature hash it states, else a
/// fold of its pixel tensor, as the gateway's request states none. It keys
/// all the spans of the batch, as this wire's engine pads a request's images
/// as one item, and it joins the key of a recorded line ([`asked`]). The
/// tensor is tens of megabytes an image, so the fold takes eight bytes a
/// step.
fn batch_identity(batch: &sg::MultimodalInputs) -> u64 {
    batch.feature_hash.unwrap_or_else(|| {
        let pixels = batch.pixel_values.as_ref();
        let pixels = pixels.map_or(&[][..], |tensor| &tensor.data[..]);
        let (words, rest) = pixels.as_chunks::<8>();
        words.iter().fold(media_identity(rest), |digest, word| {
            let word = u64::from_le_bytes(*word);
            let digest = (digest ^ word).wrapping_mul(0x0100_0000_01b3);
            digest ^ (digest >> 32)
        })
    })
}

/// What a `Generate` request asks beyond its prompt, under the names every
/// wire's recorded lines use (`recorded.asked`): the recorder writes it and a
/// replay keys on it ([`script::ask_fold`]). A media batch reads as the
/// feature hash it states, else as the fold of its pixel values
/// ([`batch_identity`]), and each
/// reference in it as the fold of its modality and URL, in the batch's order
/// ([`media_id`]): a reference can carry a credential, and a record file
/// keeps what this returns. This wire carries no seed. The reasoning switch
/// (`require_reasoning`), by which the engine counts reasoning tokens and
/// holds a grammar back until the reasoning ends, is part of it only where
/// the request sets it beside a constraint, as the vLLM wire keys a
/// constraint started at the first token: a replay serves no reasoning
/// count, so a request with no constraint keeps its key either way.
pub(super) fn asked(request: &sg::GenerateRequest) -> serde_json::Value {
    use sg::sampling_params::Constraint;
    let media: Vec<String> = request
        .mm_inputs
        .as_deref()
        .into_iter()
        .chain(&request.extra_mm_inputs)
        .flat_map(|batch| {
            let content = match batch.feature_hash {
                Some(hash) => format!("{hash:016x}"),
                None => format!("fold:{:016x}", batch_identity(batch)),
            };
            // Pixels that state no hash key under their modality too: the
            // same bytes read as a video ask another answer. A batch that
            // names no modality is an image batch.
            let content = match &batch.pixel_values {
                Some(_) if batch.feature_hash.is_none() => {
                    let named = &batch.modalities;
                    let video = !named.is_empty() && named.iter().all(|name| name == "video");
                    format!("{}:{content}", if video { "video" } else { "image" })
                }
                _ => content,
            };
            // A batch of references states no hash and carries no pixels:
            // each URL joins the key under its modality, in its order.
            let references = [
                ("image", &batch.image_urls),
                ("video", &batch.video_urls),
                ("audio", &batch.audio_urls),
            ];
            let references = references.into_iter().flat_map(|(modality, urls)| {
                urls.iter()
                    .map(move |url| media_id("", format!("{modality}\n{url}").as_bytes()))
            });
            std::iter::once(content).chain(references)
        })
        .collect();
    let unset = sg::SamplingParams::default();
    let params = request.sampling_params.as_ref().unwrap_or(&unset);
    let shaping = Shaping {
        min_p: params.min_p,
        frequency_penalty: params.frequency_penalty,
        presence_penalty: params.presence_penalty,
        repetition_penalty: params.repetition_penalty,
        min_new_tokens: params.min_new_tokens,
        ignore_eos: params.ignore_eos,
        no_stop_trim: params.no_stop_trim,
        logit_bias: (params.logit_bias.iter())
            .map(|(token, bias)| (token.clone(), *bias))
            .collect(),
        score_ids: &request.token_ids_logprob,
    };
    let mut asked = shaping.join(serde_json::json!({
        "stream": request.stream,
        "max_new_tokens": params.max_new_tokens,
        "n": params.n,
        "temperature": f32_json(params.temperature),
        "top_p": f32_json(params.top_p),
        "top_k": params.top_k,
        "seed": serde_json::Value::Null,
        "stop": params.stop,
        "stop_token_ids": params.stop_token_ids,
        "logprobs": request.return_logprob.then_some(request.top_logprobs_num),
        "media": media.len(),
        "media_ids": media,
        "constraint": params.constraint.as_ref().map(|c| match c {
            Constraint::JsonSchema(v) => constraint("json_schema", v.as_str()),
            Constraint::Regex(v) => constraint("regex", v.as_str()),
            Constraint::EbnfGrammar(v) => constraint("ebnf_grammar", v.as_str()),
            Constraint::StructuralTag(v) => constraint("structural_tag", v.as_str()),
        }),
    }));
    if let Some(fields) = asked.as_object_mut() {
        if request.require_reasoning && params.constraint.is_some() {
            fields.insert("require_reasoning".to_string(), serde_json::json!(true));
        }
    }
    asked
}

pub(super) type Server = SglangSchedulerServer<MockScheduler>;
pub(super) type EncoderServer = SglangEncoderServer<MockScheduler>;
type GenStream = Pin<Box<dyn Stream<Item = Result<sg::GenerateResponse, Status>> + Send>>;

/// Hold a request that asks hidden states to the cap this worker's server
/// args state, as the engine holds it to the cap of its own launch. The
/// entries are the engine's, a string `return_hidden_states_mode` and the
/// earlier flag `enable_return_hidden_states`, in the engine's order:
/// `last` refuses the ask, `full` or a true flag passes it, and any other
/// stated value refuses it, each with the engine's text behind the
/// mock's prefix. The flag is read in both forms a worker states it in: a
/// boolean, and a string (every launch entry of this worker is a string),
/// which is true as `true` or `1` in any case and false as any other
/// string. An entry of another kind is read as not stated. A worker whose
/// server args state neither entry passes the ask, as an engine without the
/// cap does. The mock reads the server args it reports, at each request
/// that asks hidden states, and reads no recorded server info. No answer of
/// the mock carries hidden states.
fn hidden_states(args: Option<&prost_types::Struct>) -> Result<(), Status> {
    use prost_types::value::Kind;

    fn entry<'a>(args: Option<&'a prost_types::Struct>, key: &str) -> Option<&'a Kind> {
        args?.fields.get(key)?.kind.as_ref()
    }

    let mode = match entry(args, "return_hidden_states_mode") {
        Some(Kind::StringValue(mode)) => Some(mode.as_str()),
        _ => None,
    };
    let legacy = match entry(args, "enable_return_hidden_states") {
        Some(Kind::BoolValue(legacy)) => Some(*legacy),
        Some(Kind::StringValue(legacy)) => {
            Some(legacy.eq_ignore_ascii_case("true") || legacy == "1")
        }
        _ => None,
    };
    let refusal = |cause: &str| {
        Status::invalid_argument(format!(
            "mock-worker: {cause} Please launch with `--return-hidden-states-mode full` to \
             allow return_hidden_states=True."
        ))
    };
    match (mode, legacy) {
        (Some("last"), _) => Err(refusal(
            "The requested return_hidden_states mode exceeds the server maximum `last`.",
        )),
        (Some("full"), _) | (_, Some(true)) | (None, None) => Ok(()),
        _ => Err(refusal(
            "The server is not configured to return hidden states.",
        )),
    }
}

/// A request's media batches (`mm_inputs` and `extra_mm_inputs`, one per
/// modality) against the shape the engine's adapter requires before it
/// places their embeddings; the gateway builds them, so a wrong batch is a
/// gateway regression the canned answer would otherwise hide. The reference
/// form (media URLs without a pixel tensor: what the gateway hands a worker
/// that processes media itself, resolved by the worker's processor or an
/// encoder) is the primary batch's alone and travels with no extra batch; it
/// is accepted as it stands, as the mock has neither. Each tensor batch: one
/// modality, image or video (an empty list is an image batch), placed once
/// across the request, a video's placeholder token id, its pixel tensor read
/// as the wire reads it (or a feature hash standing in for a validated
/// identity) and its model-specific tensors read the same way, placeholder
/// spans inside the prompt and disjoint across the request's batches, and,
/// when the batch names its placeholder token id, that the prompt's tokens
/// of that id are exactly the spans'. A batch without spans is left to the
/// engine, which finds the placeholder tokens itself.
fn check_mm_inputs(req: &sg::GenerateRequest) -> Result<(), Status> {
    let Some(primary) = req.mm_inputs.as_deref() else {
        if req.extra_mm_inputs.is_empty() {
            return Ok(());
        }
        return Err(Status::invalid_argument(format!(
            "mock-worker: {} extra media batch(es) without a primary mm_inputs batch",
            req.extra_mm_inputs.len()
        )));
    };
    if names_references(primary) {
        if !req.extra_mm_inputs.is_empty() {
            return Err(Status::invalid_argument(format!(
                "mock-worker: media batch 0 names media references and {} extra tensor \
                 batch(es) ride beside it; the reference form travels alone",
                req.extra_mm_inputs.len()
            )));
        }
        return Ok(());
    }
    let prompt_ids = req
        .tokenized
        .as_ref()
        .map_or(&[][..], |tokenized| tokenized.input_ids.as_slice());
    let mut covered: BTreeMap<u32, usize> = BTreeMap::new();
    let mut claimed = Vec::new();
    let mut placed: Vec<&str> = Vec::new();
    let batches = std::iter::once(primary).chain(req.extra_mm_inputs.iter());
    for (index, mm) in batches.enumerate() {
        let what = format!("media batch {index}");
        let modality = if mm.modalities.iter().all(|name| name == "image") {
            "image"
        } else if mm.modalities.iter().all(|name| name == "video") {
            "video"
        } else {
            return Err(Status::invalid_argument(format!(
                "mock-worker: {what} names modalities {:?}; a tensor batch is image or video, \
                 one modality per batch (an empty list is an image batch)",
                mm.modalities
            )));
        };
        if modality == "video" && mm.im_token_id.is_none() {
            return Err(Status::invalid_argument(format!(
                "mock-worker: {what} is a video batch without its placeholder token id"
            )));
        }
        if names_references(mm) {
            return Err(Status::invalid_argument(format!(
                "mock-worker: {what} carries media references but no pixel_values; the \
                 reference form is the primary batch's alone"
            )));
        }
        match &mm.pixel_values {
            Some(tensor) => check_tensor(&what, "pixel_values", tensor)?,
            None if mm.feature_hash.is_some() => {}
            None => {
                return Err(Status::invalid_argument(format!(
                    "mock-worker: {what} carries no pixel_values and no feature hash"
                )));
            }
        }
        for (key, tensor) in &mm.model_specific_tensors {
            check_tensor(&what, key, tensor)?;
        }
        if !mm.mm_placeholders.is_empty() {
            let spans = mm
                .mm_placeholders
                .iter()
                .map(|placeholder| (placeholder.offset, placeholder.length));
            let length = super::check_placeholder_spans(
                Some(prompt_ids),
                spans,
                mm.im_token_id,
                &mut claimed,
                &what,
            )?;
            if let Some(id) = mm.im_token_id {
                *covered.entry(id).or_default() += length;
            }
        }
        // The adapter's last check of an extra batch, after the batch itself
        // translated: a modality placed once across the request.
        if placed.contains(&modality) {
            return Err(Status::invalid_argument(format!(
                "mock-worker: {what} is a second {modality} batch; one batch per modality"
            )));
        }
        placed.push(modality);
    }
    for (id, length) in covered {
        super::check_placeholder_tokens(prompt_ids, id, length)?;
    }
    Ok(())
}

/// Whether a batch takes the reference form: media URLs and no pixel tensor
/// (the adapter's own test of it; a batch carrying a tensor takes the tensor
/// path whatever references ride beside it).
fn names_references(mm: &sg::MultimodalInputs) -> bool {
    mm.pixel_values.is_none()
        && !(mm.image_urls.is_empty() && mm.video_urls.is_empty() && mm.audio_urls.is_empty())
}

/// A batch's tensor read as this wire's reader reads it (a dtype the wire
/// carries, bytes matching the shape at that width), so the mock refuses the
/// tensors the engine's adapter refuses; `name` is the field in the refusal.
fn check_tensor(what: &str, name: &str, tensor: &sg::TensorData) -> Result<(), Status> {
    SglangWireTensor::new(
        tensor.dtype.clone(),
        tensor.shape.iter().map(|&dim| u64::from(dim)).collect(),
        tensor.data.clone(),
    )
    .map_err(|error| Status::invalid_argument(format!("mock-worker: {what}'s {name}: {error}")))?;
    Ok(())
}

#[tonic::async_trait]
impl SglangScheduler for MockScheduler {
    type GenerateStream = GenStream;
    type SubscribeKvEventsStream = KvEventStream;
    type GetTokenizerStream = TokenizerStream;

    async fn generate(
        &self,
        request: Request<sg::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        // An encode worker on this wire takes its requests on the encoder
        // service: a `Generate` here went to the wrong pool.
        if self.cfg.role == Some(Role::Encode) {
            return Err(Status::failed_precondition(
                "mock-worker: an encode worker on this wire takes Encode, not Generate",
            ));
        }
        let traceparent = super::trace_context(request.metadata());
        let req = request.into_inner();
        // The control is read ahead of the media batches, as the engine
        // reads it: a request both refuse draws the refusal of its control.
        let prepared = prepared(self.cfg.role, &req)?;
        // The adapter is held ahead of the media batches too, as the engine
        // resolves it ahead of its submit.
        if !req.lora_id.is_empty() {
            adapter(self.server_args().as_ref(), &req.lora_id)?;
        }
        // A cap on hidden states is held ahead of the media batches too, as
        // the engine holds its own ahead of its submit.
        if req.return_hidden_states {
            hidden_states(self.server_args().as_ref())?;
        }
        check_mm_inputs(&req)?;
        let asked = script::recorded().then(|| asked(&req));
        // One identity keys all the spans of a batch ([`batch_identity`]).
        // Where the request states no hash it is a fold of the pixel tensor,
        // which waits until the cache reads the spans: a prefill-role
        // request, a request a hand-written script answers and the canned
        // engine never pay for it, but a gRPC prefill worker under
        // `--prefill-engine true` does. A worker that holds recorded lines
        // pays it once a request, above, for the key of the line; the
        // recorder pays it once as a call ends.
        let (batch, extra) = (req.mm_inputs, req.extra_mm_inputs);
        let media = move || -> Vec<MediaSpan> {
            let batches = batch.as_deref().into_iter().chain(&extra);
            batches
                .flat_map(|batch| {
                    let identity = batch_identity(batch);
                    batch.mm_placeholders.iter().map(move |span| MediaSpan {
                        identity,
                        offset: span.offset,
                        length: span.length,
                        slot: batch.im_token_id,
                    })
                })
                .collect()
        };
        let tokenized = req.tokenized.unwrap_or_default();
        let (prompt_ids, layout, encode_items) = match prepared {
            Prepared::None => (tokenized.input_ids, None, 0),
            Prepared::Export(layout, items) => (tokenized.input_ids, Some(layout), items),
            Prepared::Import(prompt_ids) => (prompt_ids, None, 0),
        };
        let params = req.sampling_params.unwrap_or_default();
        let rendezvous = req
            .disaggregated_params
            .as_ref()
            .map_or(Rendezvous::None, |info| Rendezvous::Named {
                host: info.bootstrap_host.clone(),
                port: info.bootstrap_port,
                room: i64::from(info.bootstrap_room),
            });
        let frames = self
            .generate_frames(GenerateInput {
                request_id: req.request_id.clone(),
                prompt_ids,
                rendered: tokenized.original_text,
                choices: usize::try_from(params.n).unwrap_or(usize::MAX),
                max_new: params.max_new_tokens,
                stream: req.stream,
                logprobs: req
                    .return_logprob
                    .then(|| usize::try_from(req.top_logprobs_num).unwrap_or(0)),
                score_ids: req.token_ids_logprob.clone(),
                named_logprobs: req.return_logprob.then(|| i64::from(req.top_logprobs_num)),
                named_score_ids: req.token_ids_logprob,
                pin: req.data_parallel_rank,
                rendezvous,
                encode_items,
                media: Box::new(media),
                asked,
                traceparent,
            })
            .await?;
        let request_id = req.request_id;
        // A prefill worker of the prepared-input road answers its layout
        // before any frame: the gateway hands those bytes to the decode side.
        let layout = layout.map(|prepared_input| {
            Ok(sg::GenerateResponse {
                request_id: request_id.clone(),
                prepared_input,
                ..Default::default()
            })
        });
        Ok(Response::new(Box::pin(
            futures::stream::iter(layout)
                .chain(frames.map(move |item| item.map(|frame| response(&request_id, frame)))),
        )))
    }

    /// One vector per request, deterministic from the input's ids
    /// ([`super::embedding_of`]); the prompt tokens are the ids' count.
    async fn embed(
        &self,
        request: Request<sg::EmbedRequest>,
    ) -> Result<Response<sg::EmbedResponse>, Status> {
        let request = request.into_inner();
        let input_ids = request
            .tokenized
            .as_ref()
            .map(|tokenized| tokenized.input_ids.as_slice())
            .unwrap_or(&[]);
        let embedding = super::embedding_of(input_ids);
        Ok(Response::new(sg::EmbedResponse {
            embedding_dim: embedding.len() as u32,
            embedding,
            prompt_tokens: input_ids.len() as u32,
        }))
    }

    async fn health_check(
        &self,
        _request: Request<sg::HealthCheckRequest>,
    ) -> Result<Response<sg::HealthCheckResponse>, Status> {
        self.ops.record_call(Call::Health);
        let (healthy, message) = self.health();
        Ok(Response::new(sg::HealthCheckResponse {
            healthy,
            message: message.to_string(),
        }))
    }

    async fn abort(
        &self,
        request: Request<sg::AbortRequest>,
    ) -> Result<Response<sg::AbortResponse>, Status> {
        self.abort_everywhere(&request.into_inner().request_id);
        Ok(Response::new(sg::AbortResponse {
            success: true,
            message: String::new(),
        }))
    }

    async fn get_model_info(
        &self,
        _request: Request<sg::GetModelInfoRequest>,
    ) -> Result<Response<sg::GetModelInfoResponse>, Status> {
        self.ops.record_call(Call::GetModelInfo);
        self.overrides.model_info().refusal("model info")?;
        // A replay of a record file made on this wire answers what the
        // recorded engine did; a tokenizer stated on the command line is the
        // one of this host, so its path goes in place of the engine's own.
        if let Some(recorded) = script::recorded_info(MODEL_INFO_CALL) {
            let mut info = sg::GetModelInfoResponse::decode(recorded)
                .map_err(|e| Status::internal(format!("the recorded model info: {e}")))?;
            if super::own_tokenizer(&self.cfg) {
                info.tokenizer_path.clone_from(&self.cfg.tokenizer_path);
            }
            return Ok(Response::new(info));
        }
        let context_length = self.cfg.context_length.min(i32::MAX as u32) as i32;
        let mut info = sg::GetModelInfoResponse {
            model_path: self.cfg.model_id.clone(),
            tokenizer_path: self.cfg.tokenizer_path.clone(),
            is_generation: true,
            preferred_sampling_params: String::new(),
            weight_version: "mock".to_string(),
            served_model_name: self.cfg.model_id.clone(),
            max_context_length: context_length,
            vocab_size: 32000,
            supports_vision: self.overrides.info_bool("supports_vision").unwrap_or(false),
            model_type: "mock".to_string(),
            eos_token_ids: vec![2],
            pad_token_id: 0,
            bos_token_id: 1,
            max_req_input_len: context_length,
            architectures: vec!["MockForCausalLM".to_string()],
            id2label_json: String::new(),
            num_labels: 0,
            default_sampling_params_json: self.cfg.default_sampling_params_json.clone(),
        };
        if let Some(model) = super::recorded_model() {
            info.max_context_length = model.max_context_length;
            info.max_req_input_len = model.max_req_input_len;
            info.vocab_size = model.vocab_size;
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
        _request: Request<sg::GetServerInfoRequest>,
    ) -> Result<Response<sg::GetServerInfoResponse>, Status> {
        self.ops.record_call(Call::GetServerInfo);
        self.overrides.server_info().refusal("server info")?;
        if let Some(recorded) = script::recorded_info(SERVER_INFO_CALL) {
            let mut info = sg::GetServerInfoResponse::decode(recorded)
                .map_err(|e| Status::internal(format!("the recorded server info: {e}")))?;
            // A gateway reads this entry over the tokenizer path of the
            // model info.
            super::state_tokenizer(&self.cfg, info.server_args.as_mut(), "tokenizer_path");
            return Ok(Response::new(info));
        }
        Ok(Response::new(sg::GetServerInfoResponse {
            server_args: self.server_args(),
            scheduler_info: None,
            active_requests: 0,
            is_paused: false,
            last_receive_timestamp: 0.0,
            uptime_seconds: 0.0,
            sglang_version: "mock".to_string(),
            server_type: "grpc".to_string(),
            start_time: None,
            max_total_num_tokens: 1_000_000,
        }))
    }

    async fn get_loads(
        &self,
        request: Request<sg::GetLoadsRequest>,
    ) -> Result<Response<sg::GetLoadsResponse>, Status> {
        self.ops.record_call(Call::GetLoads);
        let loads: Vec<sg::SchedulerLoad> = self
            .load_rows(request.into_inner().dp_rank)?
            .into_iter()
            .map(|(dp_rank, s, fields)| sg::SchedulerLoad {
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
                memory: None,
                speculative: None,
                lora: None,
                disaggregation: None,
                queues: None,
                values: fields.into_values(),
            })
            .collect();
        Ok(Response::new(sg::GetLoadsResponse {
            timestamp: String::new(),
            version: "mock".to_string(),
            dp_rank_count: i32::try_from(loads.len()).unwrap_or(i32::MAX),
            loads,
            aggregate: None,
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

    async fn load_lo_ra_adapter(
        &self,
        _request: Request<sg::LoadLoRaAdapterRequest>,
    ) -> Result<Response<sg::LoadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("mock-worker"))
    }

    async fn unload_lo_ra_adapter(
        &self,
        _request: Request<sg::UnloadLoRaAdapterRequest>,
    ) -> Result<Response<sg::UnloadLoRaAdapterResponse>, Status> {
        Err(Status::unimplemented("mock-worker"))
    }

    async fn list_loaded_lo_ra_adapters(
        &self,
        _request: Request<sg::ListLoadedLoRaAdaptersRequest>,
    ) -> Result<Response<sg::ListLoadedLoRaAdaptersResponse>, Status> {
        Err(Status::unimplemented("mock-worker"))
    }
}

/// Hold a request's adapter selector to the adapters this worker's server
/// args state, as the engine holds it to the ones its own server args
/// preload. The entries are the engine's: where the server args this worker
/// reports hold a boolean `enable_lora` (the admin API's info patch states
/// one), `false` refuses every selector and `true` passes the `lora_name`
/// or the `lora_id` of an entry of `lora_paths` and refuses every other,
/// with the engine's text behind the mock's prefix. A worker whose server
/// args hold no such boolean
/// serves every selector, where an engine with no adapters refuses them
/// all. The engine reads its entries once, at its start, and refuses a
/// start whose table it cannot read; the mock reads them at each request
/// that names a selector, reads no recorded server info, and an entry of
/// another kind names no adapter. No answer of the mock differs by its
/// adapter.
fn adapter(args: Option<&prost_types::Struct>, selector: &str) -> Result<(), Status> {
    use prost_types::value::Kind;

    fn kind<'a>(entry: &'a prost_types::Struct, key: &str) -> Option<&'a Kind> {
        entry.fields.get(key).and_then(|value| value.kind.as_ref())
    }

    let Some(args) = args else {
        return Ok(());
    };
    let Some(Kind::BoolValue(enabled)) = kind(args, "enable_lora") else {
        return Ok(());
    };
    if !enabled {
        return Err(Status::invalid_argument(
            "mock-worker: LoRA is not enabled; launch the worker with --enable-lora",
        ));
    }
    let names = |adapter: &prost_types::Value| match &adapter.kind {
        Some(Kind::StructValue(adapter)) => ["lora_name", "lora_id"].iter().any(
            |key| matches!(kind(adapter, key), Some(Kind::StringValue(name)) if name == selector),
        ),
        _ => false,
    };
    match kind(args, "lora_paths") {
        Some(Kind::ListValue(adapters)) if adapters.values.iter().any(names) => Ok(()),
        _ => Err(Status::invalid_argument(format!(
            "mock-worker: Unknown preloaded LoRA adapter: {selector}"
        ))),
    }
}

/// What a request of the prepared-input road asks of this worker's role.
enum Prepared {
    /// No prepared control: an ordinary request.
    None,
    /// A prefill worker's: the layout it answers before any frame, and the
    /// media items its control counts, whose embeddings its encoder sends.
    Export(Vec<u8>, usize),
    /// A decode worker's: the prompt ids its layout carries.
    Import(Vec<u32>),
}

/// Read a request's prepared control as `role` takes it, refusing what the
/// engine refuses of a gateway that slipped. A worker with no role takes no
/// prepared input, and a request of the road is one the client crate's
/// `validate_prepared_request` passes, as the engine holds it: its sampling
/// parameters with at most one sequence asked, and no raw media (its encode
/// worker took the references), input embeddings, media identity, LoRA name
/// or hidden states asked. A prefill worker's request is the one
/// its control's binding names as the prefill side, carries no layout, and
/// names the encoder's endpoint where its control counts media; it exports
/// a layout that carries the binding and its own prompt ids. A decode
/// worker's request comes with its input ids cleared and the layout its
/// prefill side exported: one with no layout, or with a layout that names
/// another decode request or carries another version or binding than its
/// control, is refused. A worker with a role refuses a layout that comes
/// with no control, and reads a control in its engine's order: a control or
/// a layout above the byte bound of the client crate's `Limits` is refused
/// first, then a binding that is missing or not whole (the client crate's
/// `validate_binding`), then another version than the wire's, then a request
/// the road does not carry, then a timeout of zero; a prefill worker then
/// holds the control's encode plan to the client crate's
/// `validate_encode_plan`, as the engine does.
/// Ahead of that rule it refuses a control that counts media and names no
/// single endpoint, also where the control lists its encoders: the engine
/// reads the single endpoint only where no list stands, so the mock refuses
/// that one split plan the engine serves.
/// The engine also holds the binding's contract names, the timeout's upper
/// bound and a bound on the media items to its own configuration: the mock
/// has none and reads none of them. A worker with no role reads no layout.
/// `Generate` reads all of this ahead of the request's media batches
/// (`check_mm_inputs`), as the engine does: a request both refuse draws the
/// refusal of its control.
fn prepared(role: Option<Role>, req: &sg::GenerateRequest) -> Result<Prepared, Status> {
    if req.prepared_control.is_empty() {
        if role.is_some() && !req.prepared_input.is_empty() {
            return Err(Status::failed_precondition(
                "mock-worker: a prepared layout comes with its control, got none",
            ));
        }
        return Ok(Prepared::None);
    }
    let Some(role) = role else {
        return Err(Status::failed_precondition(
            "mock-worker: a worker with no role takes no prepared input",
        ));
    };
    let limits = Limits::default();
    if req.prepared_control.len() > limits.manifest_bytes
        || req.prepared_input.len() > limits.manifest_bytes
    {
        return Err(Status::resource_exhausted(
            "mock-worker: a prepared control or layout is larger than the engine takes: prepared \
             metadata exceeds byte limit",
        ));
    }
    let control = epd::PrefillStart::decode(req.prepared_control.as_slice()).map_err(|e| {
        Status::invalid_argument(format!(
            "mock-worker: a prepared control that does not decode: {e}"
        ))
    })?;
    let binding = control.binding.as_ref().ok_or_else(|| {
        Status::invalid_argument("mock-worker: a prepared control carries its binding, got none")
    })?;
    validate_binding(binding).map_err(|refusal| {
        Status::new(
            refusal.code(),
            format!(
                "mock-worker: the binding of a prepared control is not whole: {}",
                refusal.message()
            ),
        )
    })?;
    if control.version != VERSION {
        return Err(Status::failed_precondition(format!(
            "mock-worker: a prepared control of version {}, the wire is of version {VERSION}",
            control.version
        )));
    }
    validate_prepared_request(req).map_err(|refusal| {
        Status::new(
            refusal.code(),
            format!(
                "mock-worker: a prepared request is not one the engine takes: {}",
                refusal.message()
            ),
        )
    })?;
    if control.timeout_ms == 0 {
        return Err(Status::invalid_argument(
            "mock-worker: a prepared control names its timeout, got zero",
        ));
    }
    match role {
        Role::Prefill => {
            if binding.prefill_rid != req.request_id {
                return Err(Status::invalid_argument(format!(
                    "mock-worker: the prepared control names the prefill request {:?}, this \
                     request is {:?}",
                    binding.prefill_rid, req.request_id
                )));
            }
            if !req.prepared_input.is_empty() {
                return Err(Status::invalid_argument(
                    "mock-worker: a prepared prefill request carries no layout, it answers one",
                ));
            }
            if control.image_count.saturating_add(control.video_count) > 0
                && control.encoder_receive_endpoint.is_empty()
            {
                return Err(Status::invalid_argument(
                    "mock-worker: a prepared control that counts media names the endpoint of \
                     its encoder, got none",
                ));
            }
            validate_encode_plan(&control).map_err(|refusal| {
                Status::new(
                    refusal.code(),
                    format!(
                        "mock-worker: the encode plan of a prepared control is not whole: {}",
                        refusal.message()
                    ),
                )
            })?;
            let unpadded_ids = req
                .tokenized
                .as_ref()
                .map(|tokenized| tokenized.input_ids.clone())
                .unwrap_or_default();
            let media = usize::try_from(control.image_count.saturating_add(control.video_count))
                .unwrap_or(usize::MAX);
            let layout = epd::PreparedDecodeInput {
                version: control.version,
                binding: control.binding,
                unpadded_ids,
                ..Default::default()
            };
            Ok(Prepared::Export(layout.encode_to_vec(), media))
        }
        Role::Decode => {
            if req.prepared_input.is_empty() {
                return Err(Status::invalid_argument(
                    "mock-worker: a prepared decode request carries the layout its prefill side \
                     exported, got none",
                ));
            }
            let layout =
                epd::PreparedDecodeInput::decode(req.prepared_input.as_slice()).map_err(|e| {
                    Status::invalid_argument(format!(
                        "mock-worker: a prepared layout that does not decode: {e}"
                    ))
                })?;
            let named = layout
                .binding
                .as_ref()
                .map_or("", |binding| binding.decode_rid.as_str());
            if named != req.request_id {
                return Err(Status::invalid_argument(format!(
                    "mock-worker: the prepared layout names the decode request {named:?}, this \
                     request is {:?}",
                    req.request_id
                )));
            }
            if layout.version != control.version || layout.binding != control.binding {
                return Err(Status::invalid_argument(
                    "mock-worker: the prepared layout carries another version or binding than \
                     its control",
                ));
            }
            Ok(Prepared::Import(layout.unpadded_ids))
        }
        // An encode worker's `Generate` is refused before this read.
        Role::Encode => Ok(Prepared::None),
    }
}

/// The prompt ids a recorded `Generate` request is filed under: the ones a
/// replaying worker looks it up under. A decode request of the
/// prepared-input path comes with its input ids cleared and its prompt in
/// the layout its prefill side exported: where the request has its
/// control and a layout bound to it, as a decode worker reads them
/// ([`prepared`]), they are the ids of that layout. Every other request
/// holds its own: one with no control (no worker reads a layout beside
/// it), a prefill worker's, and one [`prepared`] refuses.
pub(super) fn recorded_prompt(request: sg::GenerateRequest) -> Vec<u32> {
    match prepared(Some(Role::Decode), &request) {
        Ok(Prepared::Import(prompt_ids)) => prompt_ids,
        Ok(Prepared::None | Prepared::Export(..)) | Err(_) => request
            .tokenized
            .map(|tokenized| tokenized.input_ids)
            .unwrap_or_default(),
    }
}

/// The engine's encoder service, served by an encode worker on the
/// scheduler's port: the gateway hands it a request's media references of
/// one modality and reads its acceptance. The embedding would travel to the
/// prefill side out of band; the mock moves nothing and counts the request
/// in the admin API's `encodes`. The gateway calls `Encode` alone, so the
/// two other calls answer unimplemented.
#[tonic::async_trait]
impl SglangEncoder for MockScheduler {
    async fn encode(
        &self,
        request: Request<enc::EncodeRequest>,
    ) -> Result<Response<enc::EncodeResponse>, Status> {
        let req = request.into_inner();
        // The request's own checks come first, as on the TokenSpeed wire: a
        // malformed request spends no armed fault. The engine's encoder
        // takes the references of one modality as one part of the request's
        // parts, named by a request id.
        if req.req_id.is_empty() {
            return Err(Status::invalid_argument(
                "mock-worker: an encode request names its request id, got an empty one",
            ));
        }
        if req.mm_items.is_empty() {
            return Err(Status::invalid_argument(
                "mock-worker: an encode request carries the media references of one modality, \
                 got none",
            ));
        }
        // The modality as the engine's encoder parses it: a part that names
        // none is an image part, `image` and `video` are taken in any case.
        let modality = if req.modality.is_empty() || req.modality.eq_ignore_ascii_case("image") {
            "image"
        } else if req.modality.eq_ignore_ascii_case("video") {
            "video"
        } else {
            return Err(Status::invalid_argument(format!(
                "mock-worker: an encode request names the image or the video modality, got {:?}",
                req.modality
            )));
        };
        // The engine's encoder takes one part of a request's parts under an
        // index below their count (a gateway sends one part for each modality
        // an encoder holds media of), and the host of the prefill worker a
        // part is handed to. The engine also holds the count to its bound of
        // images, or to two where that is smaller: the mock holds no such
        // bound and takes a count above it.
        if req.part_idx >= req.num_parts {
            return Err(Status::invalid_argument(format!(
                "mock-worker: an encode request is one part of its request's parts, numbered \
                 below their count, got part {} of {}",
                req.part_idx, req.num_parts
            )));
        }
        if req.prefill_host.is_empty() {
            return Err(Status::invalid_argument(
                "mock-worker: an encode request names the host of its prefill worker",
            ));
        }
        // The realistic engine's fault and admission hooks apply as to the
        // prefill role, and the request counts in flight until its answer; an
        // armed `finish=error` is the engine refusing the request.
        let _in_flight = InFlight::enter_on(&self.in_flight);
        let (finish_error, rank) = self.admit_without_tokens(&req.req_id, None).await?;
        self.ops.record_encode();
        tracing::info!(
            "mock-worker {}: encode request {} of {} {} reference(s), part {} of {} {}",
            self.name,
            req.req_id,
            req.mm_items.len(),
            modality,
            req.part_idx,
            req.num_parts,
            if finish_error {
                "refused by the armed fault"
            } else {
                "accepted"
            }
        );
        if finish_error {
            return Err(Status::internal(
                "mock-worker: the armed fault refused the encode request",
            ));
        }
        let media = if modality == "video" {
            Media::Video
        } else {
            Media::Image
        };
        self.encode_media(rank, &[(media, req.mm_items.len())])
            .await;
        Ok(Response::new(enc::EncodeResponse::default()))
    }

    async fn send(
        &self,
        _request: Request<enc::SendRequest>,
    ) -> Result<Response<enc::SendResponse>, Status> {
        Err(Status::unimplemented(
            "mock-worker: the encoder service answers Encode alone",
        ))
    }

    async fn scheduler_receive_url(
        &self,
        _request: Request<enc::SchedulerReceiveUrlRequest>,
    ) -> Result<Response<enc::SchedulerReceiveUrlResponse>, Status> {
        Err(Status::unimplemented(
            "mock-worker: the encoder service answers Encode alone",
        ))
    }
}

/// A frame in this wire's shape, under the request's id.
fn response(request_id: &str, frame: Frame) -> sg::GenerateResponse {
    let response = match frame {
        Frame::Chunk(chunk) => GenResp::Chunk(sg::GenerateStreamChunk {
            token_ids: chunk.token_ids,
            prompt_tokens: chunk.prompt_tokens,
            completion_tokens: chunk.completion_tokens,
            cached_tokens: chunk.cached_tokens,
            output_logprobs: chunk.logprobs.map(logprobs),
            index: chunk.index,
            ..Default::default()
        }),
        Frame::Complete(complete) => GenResp::Complete(sg::GenerateComplete {
            output_ids: complete.output_ids,
            finish_reason: complete.finish_reason,
            prompt_tokens: complete.prompt_tokens,
            completion_tokens: complete.completion_tokens,
            cached_tokens: complete.cached_tokens,
            output_logprobs: complete.logprobs.map(logprobs),
            matched_stop: complete.matched_stop.map(|stop| match stop {
                MatchedStop::Token(id) => sg::generate_complete::MatchedStop::MatchedTokenId(id),
                MatchedStop::Text(text) => sg::generate_complete::MatchedStop::MatchedStopStr(text),
            }),
            index: complete.index,
            ..Default::default()
        }),
    };
    sg::GenerateResponse {
        request_id: request_id.to_string(),
        media_identity: None,
        prepared_input: Vec::new(),
        response: Some(response),
    }
}

/// The frame's logprobs in this wire's shape: one top entry per position, and
/// the scores of the token ids the request asked for as one row, the shape a
/// prefill-only scoring request reads off the completion.
fn logprobs(logprobs: LogProbs) -> sg::OutputLogProbs {
    sg::OutputLogProbs {
        token_logprobs: logprobs.token_logprobs,
        token_ids: logprobs.token_ids,
        top_logprobs: logprobs
            .top
            .into_iter()
            .map(|position| sg::TopLogProbs {
                values: position.values,
                token_ids: position.ids,
            })
            .collect(),
        token_ids_logprobs: if logprobs.scores.is_empty() {
            Vec::new()
        } else {
            let (token_ids, values) = logprobs.scores.into_iter().unzip();
            vec![sg::TopLogProbs { values, token_ids }]
        },
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;
    use sg::sglang_scheduler_client::SglangSchedulerClient;
    use smg_grpc_client::{sglang_managed::LAYOUT, tokenspeed_proto as ts};
    use tokio::sync::watch;
    use tonic::{transport::Channel, Code};
    use tonic_health::pb::{
        health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
    };

    use super::*;
    use crate::{
        config::{Config, Role, SchedulerWire},
        engine,
        script::{self, Answer},
    };

    /// The request with the rendezvous the gateway mints for a disaggregated
    /// pair on this wire: the prefill side's bootstrap server and a room.
    fn disaggregated(mut req: sg::GenerateRequest, port: i32) -> sg::GenerateRequest {
        req.disaggregated_params = Some(sg::DisaggregatedParams {
            bootstrap_host: "127.0.0.1".to_string(),
            bootstrap_port: port,
            bootstrap_room: 7,
        });
        req
    }

    fn request(id: &str, input_ids: &[u32], stream: bool) -> sg::GenerateRequest {
        sg::GenerateRequest {
            request_id: id.to_string(),
            tokenized: Some(sg::TokenizedInput {
                original_text: String::new(),
                input_ids: input_ids.to_vec(),
            }),
            sampling_params: Some(sg::SamplingParams::default()),
            stream,
            ..Default::default()
        }
    }

    async fn read_frames(
        service: &MockScheduler,
        req: sg::GenerateRequest,
    ) -> Vec<sg::GenerateResponse> {
        let mut stream = service
            .generate(Request::new(req))
            .await
            .expect("accepted")
            .into_inner();
        let mut frames = Vec::new();
        while let Some(item) = stream.next().await {
            frames.push(item.expect("a frame"));
        }
        frames
    }

    /// The server-args entry `key`, as a string.
    fn server_arg(info: &sg::GetServerInfoResponse, key: &str) -> Option<String> {
        let value = info.server_args.as_ref()?.fields.get(key)?;
        match value.kind.as_ref()? {
            prost_types::value::Kind::StringValue(text) => Some(text.clone()),
            prost_types::value::Kind::NumberValue(number) => Some(number.to_string()),
            other => Some(format!("{other:?}")),
        }
    }

    /// A scripted answer streams as this wire's chunks under the request's
    /// id, with the logprobs the request's own fields ask for, and ends with
    /// its completion; a request for two choices takes one answer per choice.
    #[tokio::test]
    async fn a_scripted_answer_takes_this_wires_shape() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_301);
        script::enqueue(
            &service.name,
            vec![
                Answer::parse(&json!({
                    "output_ids": [7, 8, 9], "logprobs": [-0.1, -0.2, -0.3], "matched_stop": 2
                }))
                .expect("an answer"),
                Answer::parse(&json!({"output_ids": [11]})).expect("an answer"),
                Answer::parse(&json!({"output_ids": [12, 13]})).expect("an answer"),
            ],
        )
        .expect("a registered worker");
        let mut req = request("sw-script", &[1, 2, 3, 4], true);
        req.return_logprob = true;
        req.top_logprobs_num = 2;
        let frames = read_frames(&service, req).await;
        assert_eq!(frames.len(), 4, "three chunks and the completion");
        assert!(frames.iter().all(|frame| frame.request_id == "sw-script"));
        match frames[1].response.as_ref() {
            Some(GenResp::Chunk(chunk)) => {
                assert_eq!(chunk.token_ids, vec![8]);
                assert_eq!((chunk.prompt_tokens, chunk.completion_tokens), (4, 2));
                let logprobs = chunk.output_logprobs.as_ref().expect("logprobs");
                assert_eq!(
                    logprobs.top_logprobs[0].token_ids.len(),
                    2,
                    "two alternatives"
                );
            }
            other => panic!("not a chunk: {other:?}"),
        }
        match frames[3].response.as_ref() {
            Some(GenResp::Complete(complete)) => {
                assert_eq!(complete.output_ids, vec![7, 8, 9]);
                assert_eq!((complete.prompt_tokens, complete.completion_tokens), (4, 3));
                assert_eq!(
                    complete.matched_stop,
                    Some(sg::generate_complete::MatchedStop::MatchedTokenId(2))
                );
            }
            other => panic!("not a completion: {other:?}"),
        }
        let mut two = request("sw-choices", &[5], false);
        two.sampling_params = Some(sg::SamplingParams {
            n: 2,
            ..Default::default()
        });
        let completions: Vec<(u32, Vec<u32>)> = read_frames(&service, two)
            .await
            .into_iter()
            .map(|frame| match frame.response {
                Some(GenResp::Complete(complete)) => (complete.index, complete.output_ids),
                other => panic!("a non-streaming request reads completions only: {other:?}"),
            })
            .collect();
        assert_eq!(completions, vec![(0, vec![11]), (1, vec![12, 13])]);
    }

    /// A call that takes a scripted answer leaves what it asked under its
    /// worker ([`script::asked`]): the request id, the prompt ids, the
    /// choices as the request names them (none here: 0), the token limit,
    /// the stream flag, the top logprobs as the request names them (-1
    /// here, where the worker serves no alternative) and the ids to score.
    #[tokio::test]
    async fn a_scripted_call_leaves_what_it_asked() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_473);
        assert_eq!(script::asked(&service.name), Some(Vec::new()));
        script::enqueue(
            &service.name,
            vec![
                Answer::parse(&json!({"output_text": "", "token_id_logprobs": [-0.1, -2.3]}))
                    .expect("an answer"),
            ],
        )
        .expect("a registered worker");
        let mut req = request("sw-asked", &[1, 2, 3, 4], false);
        req.sampling_params = Some(sg::SamplingParams {
            max_new_tokens: Some(0),
            ..Default::default()
        });
        req.return_logprob = true;
        req.top_logprobs_num = -1;
        req.token_ids_logprob = vec![42, 5];
        let frames = read_frames(&service, req).await;
        assert_eq!(frames.len(), 1, "{frames:?}");

        assert_eq!(
            script::asked(&service.name),
            Some(vec![json!({
                "request_id": "sw-asked",
                "prompt_ids": [1, 2, 3, 4],
                "n": 0,
                "max_new_tokens": 0,
                "stream": false,
                "logprobs": -1,
                "score_ids": [42, 5],
            })])
        );
    }

    /// A scripted call keeps the `traceparent` its metadata carries.
    #[tokio::test]
    async fn a_scripted_call_keeps_its_trace_context() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_482);
        script::enqueue(
            &service.name,
            vec![Answer::parse(&json!({"output_ids": [11]})).expect("an answer")],
        )
        .expect("a registered worker");
        let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
        let mut call = Request::new(request("sg-trace", &[7, 8], false));
        call.metadata_mut()
            .insert("traceparent", traceparent.parse().expect("an ASCII value"));
        let mut stream = service.generate(call).await.expect("accepted").into_inner();
        while let Some(item) = stream.next().await {
            item.expect("a frame");
        }
        let asked = script::asked(&service.name).expect("a registered worker");
        assert_eq!(asked.len(), 1, "one scripted call");
        assert_eq!(asked[0]["traceparent"], traceparent, "SGLang");
    }

    /// A prefill-only scoring request (no new tokens, `token_ids_logprob` set)
    /// reads a scripted answer's token-id logprobs as the one scores row of
    /// its completion, in the request's order; an answer that scores another
    /// count of ids is refused, so is one for a request that asks for no
    /// logprobs, and so is one that scores with no number.
    #[tokio::test]
    async fn a_scoring_answer_carries_the_requested_ids_logprobs() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_304);
        script::enqueue(
            &service.name,
            vec![
                Answer::parse(&json!({"output_text": "", "token_id_logprobs": [-0.1, -2.3]}))
                    .expect("an answer"),
                Answer::parse(&json!({"output_text": "", "token_id_logprobs": [-0.1, -2.3, -4.0]}))
                    .expect("an answer"),
                Answer::parse(&json!({"output_text": "", "token_id_logprobs": [-0.1, -2.3]}))
                    .expect("an answer"),
            ],
        )
        .expect("a registered worker");
        let score = |id: &str| {
            let mut req = request(id, &[1, 2, 3, 4], false);
            req.sampling_params = Some(sg::SamplingParams {
                max_new_tokens: Some(0),
                ..Default::default()
            });
            req.return_logprob = true;
            req.token_ids_logprob = vec![42, 5];
            req
        };
        let frames = read_frames(&service, score("sw-score")).await;
        let [frame] = frames.as_slice() else {
            panic!("one completion, got {frames:?}");
        };
        match frame.response.as_ref() {
            Some(GenResp::Complete(complete)) => {
                assert!(complete.output_ids.is_empty());
                assert_eq!((complete.prompt_tokens, complete.completion_tokens), (4, 0));
                assert_eq!(complete.finish_reason, "stop");
                let logprobs = complete.output_logprobs.as_ref().expect("logprobs");
                assert_eq!(
                    logprobs.token_ids_logprobs,
                    vec![sg::TopLogProbs {
                        values: vec![-0.1, -2.3],
                        token_ids: vec![42, 5],
                    }]
                );
                assert!(logprobs.token_logprobs.is_empty() && logprobs.top_logprobs.is_empty());
            }
            other => panic!("not a completion: {other:?}"),
        }
        let mut stream = service
            .generate(Request::new(score("sw-score-three")))
            .await
            .expect("accepted")
            .into_inner();
        let status = stream.next().await.expect("an item").expect_err("refused");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert!(status
            .message()
            .contains("scores 3 token ids, the request asks for 2"));
        let mut silent = score("sw-score-silent");
        silent.return_logprob = false;
        let mut stream = service
            .generate(Request::new(silent))
            .await
            .expect("accepted")
            .into_inner();
        let status = stream.next().await.expect("an item").expect_err("refused");
        assert_eq!(status.code(), Code::FailedPrecondition);
        assert!(status
            .message()
            .contains("scores 2 token ids, the request asks for no logprobs"));
        assert!(Answer::parse(&json!({"output_text": "", "token_id_logprobs": ["x"]})).is_err());
    }

    /// A pinned request runs on its rank's engine, a pin past the ranks is
    /// refused, the loads list the ranks and the server args carry the width.
    #[tokio::test]
    async fn a_pinned_request_runs_on_its_rank_and_the_server_args_carry_the_width() {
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
            65_302,
        );
        let mut req = request("sw-pin-1", &[1, 2, 3], true);
        req.data_parallel_rank = Some(1);
        req.sampling_params = Some(sg::SamplingParams {
            max_new_tokens: Some(2),
            ..Default::default()
        });
        let frames = read_frames(&service, req).await;
        assert!(matches!(
            frames.last().and_then(|frame| frame.response.as_ref()),
            Some(GenResp::Complete(_))
        ));
        let record = engine::records_since(0, usize::MAX)
            .into_iter()
            .find(|record| record.request_id == "sw-pin-1")
            .expect("the request was admitted");
        assert_eq!(record.worker, "grpc:65302:r1");
        let mut past = request("sw-pin-3", &[1], true);
        past.data_parallel_rank = Some(3);
        let refused = match service.generate(Request::new(past)).await {
            Err(status) => status,
            Ok(_) => panic!("a pin past the ranks was accepted"),
        };
        assert_eq!(refused.code(), Code::InvalidArgument);
        let loads = service
            .get_loads(Request::new(sg::GetLoadsRequest {
                dp_rank: Some(2),
                include: Vec::new(),
            }))
            .await
            .expect("loads")
            .into_inner();
        assert_eq!((loads.dp_rank_count, loads.loads[0].dp_rank), (1, 2));
        let info = service
            .get_server_info(Request::new(sg::GetServerInfoRequest {}))
            .await
            .expect("info")
            .into_inner();
        assert_eq!(server_arg(&info, "dp_size").as_deref(), Some("3"));
        assert_eq!(info.server_type, "grpc");
    }

    /// A prefill or decode worker on this wire refuses a request without its
    /// `disaggregated_params`, as the HTTP wire refuses a request without its
    /// `bootstrap_room`, and a prefill worker one naming a port other than the
    /// one it bound; with the rendezvous the gateway mints it answers.
    #[tokio::test]
    async fn a_disaggregated_worker_refuses_a_request_without_its_rendezvous() {
        let (prefill, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                grpc_wire: SchedulerWire::Sglang,
                bootstrap_base_port: Some(8998),
                ..Config::default()
            },
            65_315,
        );
        let refused = prefill
            .generate(Request::new(request("sw-r1", &[1, 2, 3], false)))
            .await
            .err()
            .expect("no rendezvous, not a stream");
        assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
        assert!(
            refused.message().contains("disaggregated_params"),
            "{refused:?}"
        );
        let elsewhere = prefill
            .generate(Request::new(disaggregated(
                request("sw-r2", &[1, 2, 3], false),
                8999,
            )))
            .await
            .err()
            .expect("another port, not a stream");
        assert_eq!(elsewhere.code(), Code::InvalidArgument, "{elsewhere:?}");
        let (decode, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Decode),
                grpc_wire: SchedulerWire::Sglang,
                ..Config::default()
            },
            65_316,
        );
        let refused = decode
            .generate(Request::new(request("sw-r3", &[1, 2, 3], false)))
            .await
            .err()
            .expect("no rendezvous, not a stream");
        assert_eq!(refused.code(), Code::InvalidArgument, "{refused:?}");
        let frames = read_frames(
            &decode,
            disaggregated(request("sw-r4", &[1, 2, 3], true), 8998),
        )
        .await;
        assert!(
            !frames.is_empty(),
            "the decode side generates with the rendezvous"
        );
    }

    /// A prefill worker answers the prompt side's completion alone and
    /// advertises its role and bootstrap port in its server args, as the
    /// TokenSpeed wire does.
    #[tokio::test]
    async fn a_prefill_worker_advertises_its_role_and_port_in_the_server_args() {
        let (prefill, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                bootstrap_base_port: Some(8998),
                ..Config::default()
            },
            65_303,
        );
        let frames = read_frames(
            &prefill,
            disaggregated(request("sw-prefill", &[1, 2, 3], false), 8998),
        )
        .await;
        match frames.as_slice() {
            [frame] => match frame.response.as_ref() {
                Some(GenResp::Complete(complete)) => {
                    assert!(complete.output_ids.is_empty());
                    assert_eq!((complete.prompt_tokens, complete.completion_tokens), (3, 0));
                }
                other => panic!("not a completion: {other:?}"),
            },
            other => panic!("not the prompt side's completion alone: {other:?}"),
        }
        let info = prefill
            .get_server_info(Request::new(sg::GetServerInfoRequest {}))
            .await
            .expect("info")
            .into_inner();
        assert_eq!(
            server_arg(&info, "disaggregation_mode").as_deref(),
            Some("prefill")
        );
        assert_eq!(
            server_arg(&info, "disaggregation_bootstrap_port").as_deref(),
            Some("8998")
        );
        assert_eq!(
            server_arg(&info, "disaggregation_transfer_backend").as_deref(),
            Some(super::super::KV_TRANSPORT),
            "the transport the gateway pairs this wire's workers on"
        );
    }

    /// A list and an object an info patch sets reach a client of this wire
    /// as a list and a struct in the server args, as an engine servicer's do.
    #[tokio::test]
    async fn a_patched_list_and_object_reach_the_server_args_in_their_kinds() {
        use prost_types::value::Kind;

        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_381);
        let patch = json!({
            "weight_version": ["a", "b"],
            "kv_cache_dtype": {"bits": 8},
        });
        service.overrides.patch_info(patch.as_object().unwrap());
        let info = service
            .get_server_info(Request::new(sg::GetServerInfoRequest {}))
            .await
            .expect("info")
            .into_inner();
        let args = info.server_args.expect("server args").fields;
        let kind = |key: &str| args.get(key).and_then(|value| value.kind.as_ref());
        assert!(
            matches!(kind("weight_version"), Some(Kind::ListValue(list)) if list.values.len() == 2),
            "a list of two members: {:?}",
            kind("weight_version")
        );
        assert!(
            matches!(
                kind("kv_cache_dtype"),
                Some(Kind::StructValue(entry)) if entry.fields.contains_key("bits")
            ),
            "a struct with its member: {:?}",
            kind("kv_cache_dtype")
        );
    }

    /// A worker whose server args state `enable_lora` holds a request's
    /// adapter selector as the engine does: `false` refuses every selector,
    /// `true` passes the name and the id of a stated adapter and refuses
    /// every other, and a request that names none is served either way. A
    /// worker that states no `enable_lora` serves every selector.
    #[tokio::test]
    async fn a_worker_whose_server_args_state_its_adapters_holds_a_selector_to_them() {
        let (service, _stop) = media_service(65_365);
        let outcome = |id: &str, selector: &str| {
            let mut req = request(id, &[1, 2, 3], false);
            req.lora_id = selector.to_string();
            let service = &service;
            async move { service.generate(Request::new(req)).await.err() }
        };
        assert!(outcome("unstated", "tuned").await.is_none(), "no entry");

        service
            .overrides
            .patch_info(json!({"enable_lora": false}).as_object().unwrap());
        let status = outcome("off", "tuned").await.expect("LoRA is off");
        assert_eq!(status.code(), Code::InvalidArgument);
        assert_eq!(
            status.message(),
            "mock-worker: LoRA is not enabled; launch the worker with --enable-lora"
        );
        assert!(outcome("off-base", "").await.is_none(), "no selector");

        let table = json!({
            "enable_lora": true,
            "lora_paths": [
                {"lora_id": "id-1", "lora_name": "tuned", "lora_path": "/adapters/tuned"},
            ],
        });
        service.overrides.patch_info(table.as_object().unwrap());
        for (id, selector) in [("name", "tuned"), ("id", "id-1"), ("base", "")] {
            assert!(outcome(id, selector).await.is_none(), "{selector:?}");
        }
        for (id, selector) in [("other", "other"), ("path", "/adapters/tuned")] {
            let status = outcome(id, selector).await.expect("an unknown adapter");
            assert_eq!(status.code(), Code::InvalidArgument, "{selector:?}");
            assert_eq!(
                status.message(),
                format!("mock-worker: Unknown preloaded LoRA adapter: {selector}")
            );
        }
    }

    /// A worker whose server args state the engine's cap on hidden states
    /// holds a request that asks them to it, as the engine does: `last` and
    /// any stated value but `full` refuse the ask, `full` and the earlier
    /// true flag pass it, and a request that asks none is served under
    /// every cap. A worker that states neither entry serves the ask. The
    /// flag is read as a boolean and as the string a launch entry is, and
    /// an entry of another kind as not stated.
    #[tokio::test]
    async fn a_worker_whose_server_args_state_a_hidden_states_cap_holds_an_ask_to_it() {
        const LAUNCH: &str = "Please launch with `--return-hidden-states-mode full` to allow \
                              return_hidden_states=True.";
        let (service, _stop) = media_service(65_368);
        let outcome = |id: &str, asked: bool| {
            let mut req = request(id, &[1, 2, 3], false);
            req.return_hidden_states = asked;
            let service = &service;
            async move { service.generate(Request::new(req)).await.err() }
        };
        assert!(outcome("unstated", true).await.is_none(), "no entry");

        let last = "The requested return_hidden_states mode exceeds the server maximum `last`.";
        let off = "The server is not configured to return hidden states.";
        // Each row states both entries anew (a `null` removes one) and names
        // the cause of the refusal, or none where the ask is served.
        let cap = |mode: Option<&str>, flag: Option<bool>| {
            json!({
                "return_hidden_states_mode": mode,
                "enable_return_hidden_states": flag,
            })
        };
        let rows = [
            ("last", cap(Some("last"), None), Some(last)),
            ("last-over-flag", cap(Some("last"), Some(true)), Some(last)),
            ("full", cap(Some("full"), None), None),
            ("other", cap(Some("null"), None), Some(off)),
            ("flag", cap(None, Some(true)), None),
            ("flag-off", cap(None, Some(false)), Some(off)),
            ("none", cap(None, None), None),
            (
                "kinds",
                json!({"return_hidden_states_mode": 1, "enable_return_hidden_states": 0}),
                None,
            ),
        ];
        for (id, patch, cause) in rows {
            service.overrides.patch_info(patch.as_object().unwrap());
            let plain = format!("{id}-plain");
            assert!(outcome(&plain, false).await.is_none(), "{id}: no ask");
            match (outcome(id, true).await, cause) {
                (None, None) => {}
                (Some(status), Some(cause)) => {
                    assert_eq!(status.code(), Code::InvalidArgument, "{id}");
                    assert_eq!(
                        status.message(),
                        format!("mock-worker: {cause} {LAUNCH}"),
                        "{id}"
                    );
                }
                (got, wanted) => panic!("{id}: {got:?} where {wanted:?} is wanted"),
            }
        }

        // A launch entry of the mock is a string, and the flag is read in
        // that form as well: `true` or `1` in any case is true and every
        // other string is false. Off, it refuses the ask a worker with no
        // entry serves; on, it passes the ask another stated mode refuses.
        let launches = [
            (65_369, None, "false", Some(off)),
            (65_370, None, "on", Some(off)),
            (65_371, Some("null"), "True", None),
            (65_372, Some("null"), "1", None),
        ];
        let mut wrong = Vec::new();
        for (port, mode, flag, cause) in launches {
            let entries = [
                ("return_hidden_states_mode", mode),
                ("enable_return_hidden_states", Some(flag)),
            ];
            let (launched, _stop) = MockScheduler::for_tests(
                Config {
                    grpc_wire: SchedulerWire::Sglang,
                    server_args: entries
                        .into_iter()
                        .filter_map(|(key, value)| Some((key.to_string(), value?.to_string())))
                        .collect(),
                    ..Config::default()
                },
                port,
            );
            let mut req = request("launched", &[1, 2, 3], false);
            req.return_hidden_states = true;
            let got = launched
                .generate(Request::new(req))
                .await
                .err()
                .map(|status| (status.code(), status.message().to_string()));
            let wanted = cause.map(|cause| {
                (
                    Code::InvalidArgument,
                    format!("mock-worker: {cause} {LAUNCH}"),
                )
            });
            if got != wanted {
                wrong.push((mode, flag, got));
            }
        }
        assert!(wrong.is_empty(), "launch entries read otherwise: {wrong:?}");
    }

    /// The admin fan-out's three RPCs on this wire call the core's answers:
    /// the flush succeeds, a profiling run starts and stops with one trace
    /// file in the requested directory, and a second stop is refused.
    #[tokio::test]
    async fn the_admin_fan_out_rpcs_answer_on_this_wire() {
        let (service, _stop) = MockScheduler::for_tests(Config::default(), 65_308);
        let flushed = SglangScheduler::flush_cache(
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
        let started = SglangScheduler::start_profile(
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
            SglangScheduler::stop_profile(&service, Request::new(common::StopProfileRequest {}))
                .await
                .expect("stop")
                .into_inner();
        assert!(stopped.success, "{}", stopped.message);
        let files = std::fs::read_dir(&traces)
            .expect("the output directory")
            .count();
        assert_eq!(files, 1, "{}", stopped.message);
        let again =
            SglangScheduler::stop_profile(&service, Request::new(common::StopProfileRequest {}))
                .await
                .expect("stop")
                .into_inner();
        assert!(!again.success, "a stop with no run in progress is refused");
    }

    /// The served worker answers this wire's health check and names its
    /// service on the standard health service; another wire's check is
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
                grpc_wire: SchedulerWire::Sglang,
                ..Config::default()
            }),
            listener,
        ));
        let channel = Channel::from_shared(format!("http://{addr}"))
            .expect("endpoint")
            .connect()
            .await
            .expect("connect");
        let answer = SglangSchedulerClient::new(channel.clone())
            .health_check(sg::HealthCheckRequest {})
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
        let served = health
            .check(HealthCheckRequest {
                service: super::super::service_name(SchedulerWire::Sglang).to_string(),
            })
            .await
            .expect("the served service")
            .into_inner();
        assert_eq!(served.status(), ServingStatus::Serving);
        let unknown = health
            .check(HealthCheckRequest {
                service: super::super::service_name(SchedulerWire::Vllm).to_string(),
            })
            .await
            .expect_err("a service the worker does not serve");
        assert_eq!(unknown.code(), Code::NotFound);
    }

    /// An image batch as the gateway builds it: one span over the placeholder
    /// token 9, a pixel tensor, the token id named.
    fn image_batch(offset: u32, length: u32) -> sg::MultimodalInputs {
        sg::MultimodalInputs {
            modalities: vec!["image".to_string()],
            pixel_values: Some(sg::TensorData {
                data: vec![0; 16].into(),
                shape: vec![1, 4],
                dtype: "float32".to_string(),
            }),
            im_token_id: Some(9),
            mm_placeholders: vec![sg::PlaceholderRange { offset, length }],
            ..Default::default()
        }
    }

    fn with_batch(
        mut req: sg::GenerateRequest,
        batch: sg::MultimodalInputs,
    ) -> sg::GenerateRequest {
        req.mm_inputs = Some(Box::new(batch));
        req
    }

    async fn refused_batch(service: &MockScheduler, req: sg::GenerateRequest) -> Status {
        match service.generate(Request::new(req)).await {
            Err(status) => status,
            Ok(_) => panic!("the malformed media batch was accepted"),
        }
    }

    fn media_service(port: u16) -> (MockScheduler, watch::Sender<bool>) {
        MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Sglang,
                ..Config::default()
            },
            port,
        )
    }

    #[tokio::test]
    async fn a_well_formed_media_batch_is_accepted() {
        let (service, _stop) = media_service(65_350);
        let frames = read_frames(
            &service,
            with_batch(request("sg-mm-ok", &[1, 9, 9, 2], true), image_batch(1, 2)),
        )
        .await;
        assert!(!frames.is_empty(), "the answer streams");
    }

    #[tokio::test]
    async fn a_reference_batch_is_accepted_as_the_worker_processed_form() {
        // The gateway's media references for a worker that processes media
        // itself: the URLs alone, no modality, no tensor, no feature hash
        // and no spans.
        let (service, _stop) = media_service(65_358);
        let image = sg::MultimodalInputs {
            image_urls: vec!["https://example.test/a.png".to_string()],
            ..Default::default()
        };
        let video = sg::MultimodalInputs {
            video_urls: vec!["https://example.test/a.mp4".to_string()],
            ..Default::default()
        };
        let audio = sg::MultimodalInputs {
            audio_urls: vec!["https://example.test/a.wav".to_string()],
            ..Default::default()
        };
        for (id, batch) in [
            ("sg-mm-ref-image", image),
            ("sg-mm-ref-video", video),
            ("sg-mm-ref-audio", audio),
        ] {
            let frames = read_frames(&service, with_batch(request(id, &[1, 2], true), batch)).await;
            assert!(!frames.is_empty(), "{id}: the answer streams");
        }
    }

    #[tokio::test]
    async fn overlapping_placeholders_across_batches_are_refused_on_this_wire() {
        let (service, _stop) = media_service(65_359);
        let mut req = with_batch(
            request("sg-mm-overlap", &[1, 9, 9, 2], true),
            image_batch(1, 1),
        );
        req.extra_mm_inputs.push(image_batch(1, 1));
        let status = refused_batch(&service, req).await;
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("media batch 1")
                && status
                    .message()
                    .contains("overlaps an earlier placeholder at token 1"),
            "{status:?}"
        );
    }

    #[tokio::test]
    async fn a_media_batch_without_pixels_or_a_feature_hash_is_refused() {
        let (service, _stop) = media_service(65_351);
        let mut batch = image_batch(1, 2);
        batch.pixel_values = None;
        let status = refused_batch(
            &service,
            with_batch(request("sg-mm-px", &[1, 9, 9, 2], true), batch),
        )
        .await;
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("media batch 0") && status.message().contains("pixel_values"),
            "{status:?}"
        );
        let mut identity = image_batch(1, 2);
        identity.pixel_values = None;
        identity.feature_hash = Some(42);
        service
            .generate(Request::new(with_batch(
                request("sg-mm-id", &[1, 9, 9, 2], true),
                identity,
            )))
            .await
            .expect("a feature hash stands in for the tensor");
    }

    #[tokio::test]
    async fn a_media_batch_with_an_unknown_modality_is_refused() {
        let (service, _stop) = media_service(65_352);
        let mut batch = image_batch(1, 2);
        batch.modalities = vec!["point_cloud".to_string()];
        let status = refused_batch(
            &service,
            with_batch(request("sg-mm-mod", &[1, 9, 9, 2], true), batch),
        )
        .await;
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert!(status.message().contains("image or video"), "{status:?}");
    }

    #[tokio::test]
    async fn a_video_batch_without_its_placeholder_token_id_is_refused() {
        let (service, _stop) = media_service(65_353);
        let mut batch = image_batch(1, 2);
        batch.modalities = vec!["video".to_string()];
        batch.im_token_id = None;
        let status = refused_batch(
            &service,
            with_batch(request("sg-mm-vid", &[1, 9, 9, 2], true), batch),
        )
        .await;
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("placeholder token id"),
            "{status:?}"
        );
    }

    #[tokio::test]
    async fn a_placeholder_outside_the_prompt_is_refused_on_this_wire() {
        let (service, _stop) = media_service(65_354);
        let status = refused_batch(
            &service,
            with_batch(request("sg-mm-out", &[1, 9, 9, 2], true), image_batch(3, 2)),
        )
        .await;
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("outside the prompt of 4 tokens"),
            "{status:?}"
        );
    }

    #[tokio::test]
    async fn a_placeholder_that_does_not_cover_its_token_is_refused_on_this_wire() {
        let (service, _stop) = media_service(65_355);
        let status = refused_batch(
            &service,
            with_batch(
                request("sg-mm-cover", &[1, 9, 9, 2], true),
                image_batch(0, 2),
            ),
        )
        .await;
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("not its placeholder token 9"),
            "{status:?}"
        );
        let status = refused_batch(
            &service,
            with_batch(
                request("sg-mm-stray", &[1, 9, 9, 9], true),
                image_batch(1, 2),
            ),
        )
        .await;
        assert!(
            status.message().contains("holds 3 placeholder token(s) 9")
                && status.message().contains("cover 2"),
            "{status:?}"
        );
    }

    /// The engine's adapter takes the extra batches beside a primary one.
    #[tokio::test]
    async fn extra_batches_without_a_primary_batch_are_refused() {
        let (service, _stop) = media_service(65_360);
        let mut req = request("sg-mm-extra", &[1, 9, 9, 2], true);
        req.extra_mm_inputs.push(image_batch(1, 2));
        let status = refused_batch(&service, req).await;
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert!(status.message().contains("without a primary"), "{status:?}");
    }

    /// One batch per modality: two image batches over disjoint spans pass
    /// the overlap rule and the engine still takes one of them; an image
    /// batch beside a video batch is the engine's shape.
    #[tokio::test]
    async fn a_second_batch_of_a_placed_modality_is_refused() {
        let (service, _stop) = media_service(65_361);
        let prompt = [1, 9, 9, 2, 9];
        let mut req = with_batch(request("sg-mm-twice", &prompt, true), image_batch(1, 2));
        req.extra_mm_inputs.push(image_batch(4, 1));
        let status = refused_batch(&service, req).await;
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("media batch 1")
                && status.message().contains("second image batch"),
            "{status:?}"
        );
        let mut video = image_batch(4, 1);
        video.modalities = vec!["video".to_string()];
        let mut req = with_batch(request("sg-mm-pair", &prompt, true), image_batch(1, 2));
        req.extra_mm_inputs.push(video);
        let frames = read_frames(&service, req).await;
        assert!(!frames.is_empty(), "the answer streams");
    }

    /// The adapter reads an empty `modalities` list as an image batch and
    /// takes image and video tensors alone, one modality per batch.
    #[tokio::test]
    async fn an_unnamed_tensor_batch_is_an_image_batch_and_other_modalities_are_refused() {
        let (service, _stop) = media_service(65_362);
        let mut unnamed = image_batch(1, 2);
        unnamed.modalities.clear();
        let frames = read_frames(
            &service,
            with_batch(request("sg-mm-unnamed", &[1, 9, 9, 2], true), unnamed),
        )
        .await;
        assert!(
            !frames.is_empty(),
            "an unnamed tensor batch is an image batch"
        );
        for (id, names) in [
            ("sg-mm-audio", &["audio"][..]),
            ("sg-mm-mixed", &["image", "video"]),
        ] {
            let mut batch = image_batch(1, 2);
            batch.modalities = names.iter().map(|name| (*name).to_string()).collect();
            let status = refused_batch(
                &service,
                with_batch(request(id, &[1, 9, 9, 2], true), batch),
            )
            .await;
            assert_eq!(status.code(), Code::InvalidArgument, "{id}: {status:?}");
            assert!(
                status.message().contains("image or video"),
                "{id}: {status:?}"
            );
        }
    }

    /// A tensor is read as the wire's reader reads it: the bytes match the
    /// shape at the dtype's width, the dtype is one the wire carries, the
    /// model-specific tensors the same.
    #[tokio::test]
    async fn a_tensor_is_read_as_the_wire_reads_it() {
        let (service, _stop) = media_service(65_363);
        let mut short = image_batch(1, 2);
        short.pixel_values.as_mut().expect("the tensor").data = vec![0; 15].into();
        let status = refused_batch(
            &service,
            with_batch(request("sg-mm-bytes", &[1, 9, 9, 2], true), short),
        )
        .await;
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("media batch 0's pixel_values")
                && status.message().contains("expected 16, got 15"),
            "{status:?}"
        );
        let mut wide = image_batch(1, 2);
        wide.pixel_values.as_mut().expect("the tensor").dtype = "float64".to_string();
        let status = refused_batch(
            &service,
            with_batch(request("sg-mm-dtype", &[1, 9, 9, 2], true), wide),
        )
        .await;
        assert!(
            status.message().contains("unsupported tensor dtype"),
            "{status:?}"
        );
        let mut grid = image_batch(1, 2);
        grid.model_specific_tensors.insert(
            "image_grid_thw".to_string(),
            sg::TensorData {
                data: vec![0; 8].into(),
                shape: vec![1, 3],
                dtype: "int64".to_string(),
            },
        );
        let status = refused_batch(
            &service,
            with_batch(request("sg-mm-grid", &[1, 9, 9, 2], true), grid),
        )
        .await;
        assert!(
            status.message().contains("image_grid_thw")
                && status.message().contains("expected 24, got 8"),
            "{status:?}"
        );
    }

    /// The reference form is the primary batch's alone, whichever of its
    /// three URL kinds names it: the adapter refuses extra batches beside it,
    /// and a reference batch on the tensor path.
    #[tokio::test]
    async fn the_reference_form_travels_alone_as_the_primary_batch() {
        let (service, _stop) = media_service(65_364);
        let reference = sg::MultimodalInputs {
            image_urls: vec!["https://example.test/a.png".to_string()],
            ..Default::default()
        };
        let video = sg::MultimodalInputs {
            video_urls: vec!["https://example.test/a.mp4".to_string()],
            ..Default::default()
        };
        let audio = sg::MultimodalInputs {
            audio_urls: vec!["https://example.test/a.wav".to_string()],
            ..Default::default()
        };
        for (id, primary) in [
            ("sg-mm-ref-extra", reference.clone()),
            ("sg-mm-ref-video-extra", video),
            ("sg-mm-ref-audio-extra", audio),
        ] {
            let mut req = with_batch(request(id, &[1, 9, 9, 2], true), primary);
            req.extra_mm_inputs.push(image_batch(1, 2));
            let status = refused_batch(&service, req).await;
            assert_eq!(status.code(), Code::InvalidArgument, "{id}: {status:?}");
            assert!(
                status.message().contains("media references")
                    && status.message().contains("1 extra tensor batch"),
                "{id}: {status:?}"
            );
        }
        let mut req = with_batch(
            request("sg-mm-extra-ref", &[1, 9, 9, 2], true),
            image_batch(1, 2),
        );
        req.extra_mm_inputs.push(reference);
        let status = refused_batch(&service, req).await;
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert!(
            status.message().contains("media batch 1")
                && status.message().contains("references but no pixel_values"),
            "{status:?}"
        );
    }

    /// The realistic engine keys a batch's tokens by the batch: with no
    /// feature hash on the request the fold of its pixel tensor stands in, so
    /// the same pixels are served from the cache and other pixels under the
    /// same placeholder id part the prompt at the batch's first token.
    #[tokio::test]
    async fn a_media_batchs_tokens_are_cached_by_the_batch() {
        let (service, _stop) = MockScheduler::for_tests(
            Config {
                grpc_wire: SchedulerWire::Sglang,
                realistic: true,
                engine: engine::EngineParams {
                    timing: engine::TimingModel::linear(),
                    ..Default::default()
                },
                ..Config::default()
            },
            65_263,
        );
        // A block of text, two blocks under the placeholder id, text again.
        let ids: Vec<u32> = (100..116).chain([9; 32]).chain(200..219).collect();
        let mut cached = Vec::new();
        for (id, pixel) in [("sw-media-a1", 1), ("sw-media-a2", 1), ("sw-media-b", 2)] {
            let mut batch = image_batch(16, 32);
            batch.pixel_values = Some(sg::TensorData {
                data: vec![pixel; 16].into(),
                shape: vec![1, 4],
                dtype: "float32".to_string(),
            });
            read_frames(&service, with_batch(request(id, &ids, false), batch)).await;
            cached.push(
                engine::records_since(0, usize::MAX)
                    .into_iter()
                    .find(|record| record.request_id == id)
                    .map(|record| record.cached_tokens),
            );
        }
        assert_eq!(cached, [Some(0), Some(64), Some(16)]);
    }

    #[test]
    fn a_batch_of_media_references_keys_on_each_url() {
        let asked_with = |images: &[&str], videos: &[&str]| {
            let mut req = request("r", &[1, 2, 3], false);
            req.mm_inputs = Some(Box::new(sg::MultimodalInputs {
                image_urls: images.iter().map(|url| (*url).to_string()).collect(),
                video_urls: videos.iter().map(|url| (*url).to_string()).collect(),
                ..Default::default()
            }));
            asked(&req)
        };
        let pair = asked_with(&["http://a/1.png", "http://a/2.png"], &[]);
        assert_eq!(pair, asked_with(&["http://a/1.png", "http://a/2.png"], &[]));
        // Another picture, the same pictures in another order and the same
        // URL under another modality each ask another answer.
        assert_ne!(pair, asked_with(&["http://a/1.png", "http://a/3.png"], &[]));
        assert_ne!(pair, asked_with(&["http://a/2.png", "http://a/1.png"], &[]));
        assert_ne!(
            asked_with(&["http://a/1"], &[]),
            asked_with(&[], &["http://a/1"])
        );
        // A record file keeps the fold of a reference, never its URL.
        assert!(!pair.to_string().contains("http://"), "{pair}");
        // A batch of pixels that states no hash keys on its bytes, the zero
        // bytes too: a payload under more leading zero bytes, and an
        // all-zero payload of another length, each ask another answer.
        let asked_pixels = |modalities: &[&str], bytes: &[u8]| {
            let mut req = request("r", &[1, 2, 3], false);
            req.mm_inputs = Some(Box::new(sg::MultimodalInputs {
                modalities: modalities.iter().map(|name| (*name).to_string()).collect(),
                pixel_values: Some(sg::TensorData {
                    data: bytes.to_vec().into(),
                    ..Default::default()
                }),
                ..Default::default()
            }));
            asked(&req)
        };
        let float = asked_pixels(&[], &[0, 0, 128, 63]);
        assert_eq!(float, asked_pixels(&[], &[0, 0, 128, 63]));
        assert_ne!(float, asked_pixels(&[], &[0, 0, 0, 0, 0, 0, 128, 63]));
        assert_ne!(asked_pixels(&[], &[0; 4]), asked_pixels(&[], &[0; 8]));
        // Such a batch keys under its modality too: one that names none is
        // an image batch, and the same pixels read as a video ask another
        // answer.
        assert_eq!(float, asked_pixels(&["image"], &[0, 0, 128, 63]));
        assert_ne!(float, asked_pixels(&["video"], &[0, 0, 128, 63]));
    }

    /// The reasoning switch is part of what a request asks beside a
    /// constraint: there it keys apart from the request that leaves it off,
    /// and that request does not state it, as a line recorded before it was
    /// read does not; with no constraint the switch leaves the key alone.
    #[test]
    fn the_reasoning_switch_keys_apart() {
        let reasoning = |mut req: sg::GenerateRequest| {
            req.require_reasoning = true;
            req
        };
        let mut plain = request("r", &[1, 2, 3], false);
        if let Some(params) = plain.sampling_params.as_mut() {
            params.constraint = Some(sg::sampling_params::Constraint::Regex("a+".into()));
        }
        assert_ne!(
            asked(&reasoning(plain.clone())),
            asked(&plain),
            "the reasoning switch keys apart"
        );
        let off = asked(&plain);
        assert!(off.get("require_reasoning").is_none(), "{off}");
        let free = request("r", &[1, 2, 3], false);
        assert_eq!(
            asked(&reasoning(free.clone())),
            asked(&free),
            "with no constraint the switch keys as one"
        );
    }

    /// A prepared control as a gateway writes it for the pair of `id`: one
    /// image, taken by the encoder that receives at `endpoint`.
    /// A control of the wire's version whose binding is whole: the engine
    /// holds a control to both before it reads the rest of the request.
    fn prepared_start(id: &str, endpoint: &str) -> epd::PrefillStart {
        epd::PrefillStart {
            version: VERSION,
            timeout_ms: 120_000,
            binding: Some(epd::InputBinding {
                prefill_rid: format!("{id}-p"),
                decode_rid: format!("{id}-d"),
                bootstrap: Some(epd::Bootstrap {
                    host: "127.0.0.1".to_string(),
                    port: 8998,
                    room: 7,
                }),
                layout_contract: LAYOUT.to_string(),
                processor_contract: "processor-1".to_string(),
                model_revision: "weights-1".to_string(),
            }),
            encoder_receive_endpoint: endpoint.to_string(),
            image_count: 1,
            ..Default::default()
        }
    }

    fn prepared_control(id: &str) -> Vec<u8> {
        prepared_start(id, "127.0.0.1:9000").encode_to_vec()
    }

    /// A prefill worker given `--encode-ms-per-item` holds a prepared request
    /// whose control counts an image that long before its layout, as the
    /// engine's prefill waits on the embedding its encoder sends; a request
    /// with no control answers at once.
    #[tokio::test]
    async fn a_prepared_prefill_answers_behind_the_encode_of_its_media() {
        use std::time::Duration;

        let (prefill, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                grpc_wire: SchedulerWire::Sglang,
                bootstrap_base_port: Some(8998),
                encode_ms_per_item: 60_000,
                ..Config::default()
            },
            65_478,
        );
        let mut start = disaggregated(request("sw-ew1-p", &[1, 2, 3], false), 8998);
        start.prepared_control = prepared_control("sw-ew1");
        assert!(
            tokio::time::timeout(Duration::from_millis(500), read_frames(&prefill, start))
                .await
                .is_err(),
            "the image of the control holds the layout one encode long"
        );
        let plain = disaggregated(request("sw-ew2-p", &[1, 2, 3], false), 8998);
        tokio::time::timeout(Duration::from_secs(10), read_frames(&prefill, plain))
            .await
            .expect("a request with no control is not held");
    }

    /// On the prepared-input road a prefill worker answers its layout before
    /// any frame and a decode worker takes its prompt from that layout (a
    /// gateway clears the decode request's input ids); a decode request with
    /// no layout, or with the layout of another request, is refused.
    #[tokio::test]
    async fn the_prefill_side_exports_the_layout_the_decode_side_takes() {
        let (prefill, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                grpc_wire: SchedulerWire::Sglang,
                bootstrap_base_port: Some(8998),
                ..Config::default()
            },
            65_391,
        );
        let mut start = disaggregated(request("sw-e1-p", &[1, 2, 3], false), 8998);
        start.prepared_control = prepared_control("sw-e1");
        let frames = read_frames(&prefill, start).await;
        let first = frames.first().expect("the layout");
        assert!(
            first.response.is_none(),
            "the layout comes alone: {first:?}"
        );
        let layout = epd::PreparedDecodeInput::decode(first.prepared_input.as_slice())
            .expect("the layout decodes");
        assert_eq!(layout.unpadded_ids, [1, 2, 3]);
        assert_eq!(
            layout.binding.as_ref().expect("the binding").decode_rid,
            "sw-e1-d"
        );
        assert!(
            frames.len() > 1
                && frames
                    .iter()
                    .skip(1)
                    .all(|frame| frame.response.is_some() && frame.prepared_input.is_empty()),
            "the frames follow the layout: {frames:?}"
        );
        let plain = disaggregated(request("sw-e2-p", &[1, 2, 3], false), 8998);
        let plain = read_frames(&prefill, plain).await;
        assert!(
            plain.iter().all(|frame| frame.response.is_some()),
            "no control, no layout: {plain:?}"
        );

        let (decode, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Decode),
                grpc_wire: SchedulerWire::Sglang,
                ..Config::default()
            },
            65_392,
        );
        let mut take = disaggregated(request("sw-e1-d", &[], false), 8998);
        take.prepared_control = prepared_control("sw-e1");
        let no_layout = decode
            .generate(Request::new(take.clone()))
            .await
            .err()
            .expect("no layout, not a stream");
        assert_eq!(no_layout.code(), Code::InvalidArgument, "{no_layout:?}");
        take.prepared_input.clone_from(&first.prepared_input);
        let mut crossed = take.clone();
        crossed.request_id = "sw-e9-d".to_string();
        let crossed = decode
            .generate(Request::new(crossed))
            .await
            .err()
            .expect("the layout of another request, not a stream");
        assert_eq!(crossed.code(), Code::InvalidArgument, "{crossed:?}");
        let taken = prepared(Some(Role::Decode), &take)
            .ok()
            .and_then(|taken| match taken {
                Prepared::Import(prompt_ids) => Some(prompt_ids),
                Prepared::None | Prepared::Export(..) => None,
            });
        assert_eq!(
            taken.as_deref(),
            Some(&[1, 2, 3][..]),
            "the prompt of the layout"
        );
        let answered = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            read_frames(&decode, take),
        )
        .await
        .expect("the decode side answers");
        assert!(
            !answered.is_empty() && answered.iter().all(|frame| frame.response.is_some()),
            "{answered:?}"
        );
    }

    /// A prefill worker refuses the prepared request its engine refuses: one
    /// its control does not name as the prefill side, one that carries a
    /// layout, one that still carries raw media, and one whose control
    /// counts media and names no endpoint of the encoder, has no binding or
    /// one that is not whole, names a timeout of zero, or is of another
    /// version than the wire's. A control of another version with no
    /// binding is refused for its binding: the engine reads that first.
    #[tokio::test]
    async fn a_prefill_worker_refuses_a_prepared_request_its_engine_refuses() {
        let (prefill, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                grpc_wire: SchedulerWire::Sglang,
                bootstrap_base_port: Some(8997),
                ..Config::default()
            },
            65_394,
        );
        let mut start = disaggregated(request("sw-e5-p", &[1, 9, 9, 2], false), 8997);
        start.prepared_control = prepared_control("sw-e5");
        let mut renamed = start.clone();
        renamed.request_id = "sw-e5".to_string();
        let mut with_layout = start.clone();
        with_layout.prepared_input = vec![1];
        let with_media = with_batch(start.clone(), image_batch(1, 2));
        let mut no_endpoint = start.clone();
        no_endpoint.prepared_control = prepared_start("sw-e5", "").encode_to_vec();
        let mut unbound = start.clone();
        unbound.prepared_control = epd::PrefillStart {
            binding: None,
            ..prepared_start("sw-e5", "127.0.0.1:9000")
        }
        .encode_to_vec();
        let unwhole = |spoil: fn(&mut epd::InputBinding)| {
            let mut control = prepared_start("sw-e5", "127.0.0.1:9000");
            spoil(control.binding.as_mut().expect("the fixture's binding"));
            let mut refused = start.clone();
            refused.prepared_control = control.encode_to_vec();
            refused
        };
        let mut untimed = start.clone();
        untimed.prepared_control = epd::PrefillStart {
            timeout_ms: 0,
            ..prepared_start("sw-e5", "127.0.0.1:9000")
        }
        .encode_to_vec();
        let mut renumbered_unbound = start.clone();
        renumbered_unbound.prepared_control = epd::PrefillStart {
            version: VERSION + 1,
            binding: None,
            ..prepared_start("sw-e5", "127.0.0.1:9000")
        }
        .encode_to_vec();
        let status = prefill
            .generate(Request::new(renamed.clone()))
            .await
            .err()
            .expect("another request id: refused, not a stream");
        assert!(
            status
                .message()
                .contains(r#"names the prefill request "sw-e5-p", this request is "sw-e5""#),
            "the refusal names both requests as they stand: {status:?}"
        );
        for (what, refused) in [
            ("another request id", renamed),
            ("a layout", with_layout),
            ("raw media", with_media),
            ("no encoder endpoint", no_endpoint),
            ("no binding", unbound),
            ("no bootstrap", unwhole(|binding| binding.bootstrap = None)),
            (
                "no decode request",
                unwhole(|binding| binding.decode_rid.clear()),
            ),
            (
                "another layout contract",
                unwhole(|binding| binding.layout_contract.push('2')),
            ),
            (
                "no processor contract",
                unwhole(|binding| binding.processor_contract.clear()),
            ),
            (
                "no model revision",
                unwhole(|binding| binding.model_revision.clear()),
            ),
            (
                "a bootstrap port of zero",
                unwhole(|binding| {
                    binding
                        .bootstrap
                        .as_mut()
                        .expect("the fixture's bootstrap")
                        .port = 0;
                }),
            ),
            ("a timeout of zero", untimed),
            ("another version and no binding", renumbered_unbound),
        ] {
            let status = prefill
                .generate(Request::new(refused))
                .await
                .err()
                .unwrap_or_else(|| panic!("{what}: refused, not a stream"));
            assert_eq!(status.code(), Code::InvalidArgument, "{what}: {status:?}");
        }
        let mut renumbered = start.clone();
        renumbered.prepared_control = epd::PrefillStart {
            version: VERSION + 1,
            ..prepared_start("sw-e5", "127.0.0.1:9000")
        }
        .encode_to_vec();
        let status = prefill
            .generate(Request::new(renumbered))
            .await
            .err()
            .expect("a control of another version: refused, not a stream");
        assert_eq!(status.code(), Code::FailedPrecondition, "{status:?}");
        let frames = read_frames(&prefill, start).await;
        assert!(
            frames
                .first()
                .is_some_and(|first| !first.prepared_input.is_empty()),
            "the request its control names is answered its layout: {frames:?}"
        );
    }

    /// A decode worker refuses the prepared request its engine refuses: one
    /// whose layout carries another binding or another version than its
    /// control, one whose control carries a binding that is not whole or a
    /// timeout of zero, though its layout agrees with it, one whose control
    /// is of another version than the wire's, alone, with a layout that
    /// agrees with it or with a timeout of zero, and a layout that comes
    /// with no control; a worker with no role reads no layout.
    #[tokio::test]
    async fn a_decode_worker_refuses_a_prepared_request_its_engine_refuses() {
        let (decode, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Decode),
                grpc_wire: SchedulerWire::Sglang,
                ..Config::default()
            },
            65_396,
        );
        let start = prepared_start("sw-e7", "127.0.0.1:9000");
        let layout = epd::PreparedDecodeInput {
            version: start.version,
            binding: start.binding.clone(),
            unpadded_ids: vec![1, 2, 3],
            ..Default::default()
        };
        let mut take = disaggregated(request("sw-e7-d", &[], false), 8996);
        take.prepared_control = start.encode_to_vec();
        take.prepared_input = layout.encode_to_vec();
        let mut foreign = take.clone();
        foreign.prepared_control = prepared_control("sw-e8");
        let mut aged = take.clone();
        aged.prepared_input = epd::PreparedDecodeInput {
            version: VERSION + 1,
            ..layout.clone()
        }
        .encode_to_vec();
        let mut unwhole = start.clone();
        unwhole
            .binding
            .as_mut()
            .expect("the fixture's binding")
            .bootstrap = None;
        let mut loose = take.clone();
        loose.prepared_control = unwhole.encode_to_vec();
        loose.prepared_input = epd::PreparedDecodeInput {
            binding: unwhole.binding,
            ..layout.clone()
        }
        .encode_to_vec();
        let mut untimed = take.clone();
        untimed.prepared_control = epd::PrefillStart {
            timeout_ms: 0,
            ..start.clone()
        }
        .encode_to_vec();
        for (what, refused) in [
            ("the control of another pair", foreign),
            ("a layout of another version", aged),
            ("a binding with no bootstrap, as its layout", loose),
            ("a timeout of zero", untimed),
        ] {
            let status = decode
                .generate(Request::new(refused))
                .await
                .err()
                .unwrap_or_else(|| panic!("{what}: refused, not a stream"));
            assert_eq!(status.code(), Code::InvalidArgument, "{what}: {status:?}");
        }
        let another = epd::PrefillStart {
            version: VERSION + 1,
            ..start
        };
        let mut renumbered = take.clone();
        renumbered.prepared_control = another.encode_to_vec();
        let mut agreed = renumbered.clone();
        agreed.prepared_input = epd::PreparedDecodeInput {
            version: another.version,
            ..layout
        }
        .encode_to_vec();
        let mut untimed_too = take.clone();
        untimed_too.prepared_control = epd::PrefillStart {
            timeout_ms: 0,
            ..another
        }
        .encode_to_vec();
        let mut drew = Vec::new();
        for (what, refused) in [
            ("a control of another version", renumbered),
            ("a pair that agrees on another version", agreed),
            ("another version and a timeout of zero", untimed_too),
        ] {
            let status = decode.generate(Request::new(refused)).await.err();
            drew.push((what, status.map(|status| status.code())));
        }
        assert_eq!(
            drew,
            [
                (
                    "a control of another version",
                    Some(Code::FailedPrecondition)
                ),
                (
                    "a pair that agrees on another version",
                    Some(Code::FailedPrecondition)
                ),
                (
                    "another version and a timeout of zero",
                    Some(Code::FailedPrecondition)
                ),
            ],
            "a control is held to the version of the wire before its layout or its timeout is read"
        );
        let mut bare = take.clone();
        bare.prepared_control.clear();
        assert!(
            matches!(prepared(None, &bare), Ok(Prepared::None)),
            "a worker with no role reads no layout, as its engine"
        );
        let status = decode
            .generate(Request::new(bare))
            .await
            .err()
            .expect("a layout with no control, not a stream");
        assert_eq!(status.code(), Code::FailedPrecondition, "{status:?}");
        let taken = prepared(Some(Role::Decode), &take);
        assert!(
            matches!(&taken, Ok(Prepared::Import(ids)) if ids[..] == [1, 2, 3]),
            "the request its control and its layout bind is taken"
        );
    }

    /// A prefill worker holds the encode plan of a prepared control to the
    /// client crate's `validate_encode_plan`, as its engine: a plan split
    /// over two encoders is served where its count list is whole, and
    /// refused where the list is missing, of another sum, or leaves an
    /// encoder with no item.
    #[tokio::test]
    async fn a_prefill_worker_refuses_a_split_encode_plan_that_is_not_whole() {
        let (prefill, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                grpc_wire: SchedulerWire::Sglang,
                bootstrap_base_port: Some(8994),
                ..Config::default()
            },
            65_399,
        );
        let start = disaggregated(request("sw-e11-p", &[1, 9, 9, 2], false), 8994);
        let split = |image_counts: &[u32]| {
            let mut req = start.clone();
            req.prepared_control = epd::PrefillStart {
                image_count: 2,
                encoder_receive_endpoints: vec![
                    "127.0.0.1:9000".to_string(),
                    "127.0.0.1:9001".to_string(),
                ],
                encoder_image_counts: image_counts.to_vec(),
                ..prepared_start("sw-e11", "127.0.0.1:9000")
            }
            .encode_to_vec();
            req
        };
        for (what, counts) in [
            ("no count list", &[][..]),
            ("a list of another sum", &[2, 1][..]),
            ("an encoder with no item", &[2, 0][..]),
        ] {
            let status = prefill
                .generate(Request::new(split(counts)))
                .await
                .err()
                .unwrap_or_else(|| panic!("{what}: refused, not a stream"));
            assert_eq!(status.code(), Code::InvalidArgument, "{what}: {status:?}");
            assert!(
                status.message().contains("invalid prepared encode plan"),
                "{what}: {status:?}"
            );
        }
        prefill
            .generate(Request::new(split(&[1, 1])))
            .await
            .expect("a whole split plan is served");
    }

    /// A worker with a role holds a prepared request to the client crate's
    /// `validate_prepared_request`, as its engine: on either side a request
    /// with no sampling parameters, with two sequences asked, with input
    /// embeddings, a media identity, a LoRA name, hidden states asked, raw
    /// media or extra media is refused in the engine's words behind the
    /// mock's prefix, and the request with none of them is taken.
    #[test]
    fn a_worker_with_a_role_refuses_a_prepared_request_the_road_does_not_carry() {
        let mut whole = request("sw-e12-p", &[1, 9, 9, 2], false);
        whole.prepared_control = prepared_control("sw-e12");
        let spoiled = |spoil: fn(&mut sg::GenerateRequest)| {
            let mut req = whole.clone();
            spoil(&mut req);
            req
        };
        for role in [Role::Prefill, Role::Decode] {
            for (what, req) in [
                (
                    "no sampling parameters",
                    spoiled(|req| req.sampling_params = None),
                ),
                (
                    "two sequences asked",
                    spoiled(|req| {
                        req.sampling_params = Some(sg::SamplingParams {
                            n: 2,
                            ..Default::default()
                        });
                    }),
                ),
                (
                    "input embeddings",
                    spoiled(|req| req.input_embeds = vec![0.5]),
                ),
                (
                    "a media identity",
                    spoiled(|req| req.media_identity = Some(Box::default())),
                ),
                (
                    "a LoRA name",
                    spoiled(|req| req.lora_id = "adapter".to_string()),
                ),
                (
                    "hidden states asked",
                    spoiled(|req| req.return_hidden_states = true),
                ),
                (
                    "raw media",
                    spoiled(|req| req.mm_inputs = Some(Box::default())),
                ),
                (
                    "extra media",
                    spoiled(|req| req.extra_mm_inputs = vec![Default::default()]),
                ),
            ] {
                let status = prepared(Some(role), &req)
                    .err()
                    .unwrap_or_else(|| panic!("{role:?}, {what}: refused, not taken"));
                assert_eq!(
                    status.code(),
                    Code::InvalidArgument,
                    "{role:?}, {what}: {status:?}"
                );
                assert_eq!(
                    status.message(),
                    "mock-worker: a prepared request is not one the engine takes: prepared \
                     inputs require n=1 without raw media, LoRA or hidden states",
                    "{role:?}, {what}"
                );
            }
        }
        assert!(
            matches!(
                prepared(Some(Role::Prefill), &whole),
                Ok(Prepared::Export(..))
            ),
            "the request with none of them is taken"
        );
    }

    /// A worker with a role holds a prepared control and a layout to the
    /// byte bound of the client crate's `Limits` ahead of any read of them,
    /// as its engine: on either side a control or a layout one byte above
    /// the bound is refused as exhausted in the engine's words behind the
    /// mock's prefix, and one at the bound draws the refusal that follows.
    #[test]
    fn a_worker_with_a_role_refuses_a_control_or_a_layout_above_the_byte_bound() {
        let bound = Limits::default().manifest_bytes;
        let mut whole = request("sw-e13-p", &[1, 9, 9, 2], false);
        whole.prepared_control = prepared_control("sw-e13");
        let sized = |control: Option<usize>, layout: Option<usize>| {
            let mut req = whole.clone();
            if let Some(bytes) = control {
                req.prepared_control = vec![0; bytes];
            }
            if let Some(bytes) = layout {
                req.prepared_input = vec![0; bytes];
            }
            req
        };
        let above = [
            ("a control above the bound", sized(Some(bound + 1), None)),
            ("a layout above the bound", sized(None, Some(bound + 1))),
        ];
        let at = [
            ("a control at the bound", sized(Some(bound), None)),
            ("a layout at the bound", sized(None, Some(bound))),
        ];
        for role in [Role::Prefill, Role::Decode] {
            for (what, req) in &above {
                let status = prepared(Some(role), req)
                    .err()
                    .unwrap_or_else(|| panic!("{role:?}, {what}: refused, not taken"));
                assert_eq!(
                    status.code(),
                    Code::ResourceExhausted,
                    "{role:?}, {what}: {status:?}"
                );
                assert_eq!(
                    status.message(),
                    "mock-worker: a prepared control or layout is larger than the engine takes: \
                     prepared metadata exceeds byte limit",
                    "{role:?}, {what}"
                );
            }
            for (what, req) in &at {
                let status = prepared(Some(role), req)
                    .err()
                    .unwrap_or_else(|| panic!("{role:?}, {what}: zero bytes are not taken"));
                assert_ne!(
                    status.code(),
                    Code::ResourceExhausted,
                    "{role:?}, {what}: {status:?}"
                );
            }
        }
    }

    /// A worker reads a prepared control ahead of the request's media
    /// batches, as its engine: where a request carries a control, or a
    /// layout with no control, beside a tensor batch the media check
    /// refuses, the refusal is the control's; with neither, the media check
    /// answers.
    #[tokio::test]
    async fn a_prepared_control_is_read_ahead_of_the_media_batches() {
        let (prefill, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Prefill),
                grpc_wire: SchedulerWire::Sglang,
                bootstrap_base_port: Some(8995),
                ..Config::default()
            },
            65_397,
        );
        let (plain, _stop_plain) = media_service(65_398);
        let mut start = disaggregated(request("sw-e10-p", &[1, 9, 9, 2], false), 8995);
        start.prepared_control = prepared_control("sw-e10");
        let mut bare = start.clone();
        bare.prepared_control.clear();
        let mut lone_layout = bare.clone();
        lone_layout.prepared_input = vec![1];
        let mut renumbered = start.clone();
        renumbered.prepared_control = epd::PrefillStart {
            version: VERSION + 1,
            ..prepared_start("sw-e10", "127.0.0.1:9000")
        }
        .encode_to_vec();
        let mut drew = Vec::new();
        for (what, service, mut req) in [
            ("no control", &prefill, bare),
            ("a whole control", &prefill, start.clone()),
            ("a control of another version", &prefill, renumbered),
            ("a layout with no control", &prefill, lone_layout),
            ("a control and no role", &plain, start),
        ] {
            // An extra batch with no primary one: the media check refuses it.
            req.extra_mm_inputs = vec![image_batch(1, 2)];
            let status = service
                .generate(Request::new(req))
                .await
                .err()
                .unwrap_or_else(|| panic!("{what}: refused, not a stream"));
            let by_the_media_check = status.message().contains("without a primary");
            drew.push((what, status.code(), by_the_media_check));
        }
        assert_eq!(
            drew,
            [
                ("no control", Code::InvalidArgument, true),
                ("a whole control", Code::InvalidArgument, false),
                (
                    "a control of another version",
                    Code::FailedPrecondition,
                    false
                ),
                ("a layout with no control", Code::FailedPrecondition, false),
                ("a control and no role", Code::FailedPrecondition, false),
            ],
            "a control answers ahead of the media check"
        );
    }

    /// A worker with no role takes no prepared input, as its engine: a
    /// request with a prepared control went to the wrong pool.
    #[tokio::test]
    async fn a_worker_with_no_role_refuses_a_prepared_control() {
        let (service, _stop) = media_service(65_395);
        let mut req = request("sw-e6-p", &[1, 2, 3], false);
        req.prepared_control = prepared_control("sw-e6");
        let status = service
            .generate(Request::new(req))
            .await
            .err()
            .expect("a prepared control, not a stream");
        assert_eq!(status.code(), Code::FailedPrecondition, "{status:?}");
    }

    /// The encode role's `Encode` takes one part of a request's media and
    /// counts it, under every index below the request's count of parts; a
    /// part with no request id, no media, another modality, no prefill host
    /// or an index at or above the count is refused and not counted;
    /// `Generate` belongs to the pair and the two other calls of the encoder
    /// service are not served.
    #[tokio::test]
    async fn an_encode_worker_takes_one_part_of_a_requests_media() {
        let (encode, _stop) = MockScheduler::for_tests(
            Config {
                role: Some(Role::Encode),
                grpc_wire: SchedulerWire::Sglang,
                ..Config::default()
            },
            65_393,
        );
        let part = enc::EncodeRequest {
            mm_items: vec!["https://example.com/a.png".to_string()],
            req_id: "sw-e3-p_local_part_0".to_string(),
            num_parts: 1,
            part_idx: 0,
            prefill_host: "127.0.0.1".to_string(),
            modality: "image".to_string(),
            ..Default::default()
        };
        // The engine's encoder reads a part that names no modality as an
        // image part, and takes `image` and `video` in any case.
        for modality in ["image", "", "Image", "VIDEO"] {
            SglangEncoder::encode(
                &encode,
                Request::new(enc::EncodeRequest {
                    modality: modality.to_string(),
                    ..part.clone()
                }),
            )
            .await
            .unwrap_or_else(|status| panic!("modality {modality:?} is accepted: {status:?}"));
        }
        assert_eq!(encode.ops.status()["encodes"], 4);
        // Media split over several encoders reaches each as one part of the
        // request's parts: every index below the count is taken, whatever
        // the count.
        for (part_idx, num_parts) in [(0, 2), (1, 2), (0, 3), (2, 3)] {
            SglangEncoder::encode(
                &encode,
                Request::new(enc::EncodeRequest {
                    part_idx,
                    num_parts,
                    ..part.clone()
                }),
            )
            .await
            .unwrap_or_else(|status| {
                panic!("part {part_idx} of {num_parts} is accepted: {status:?}")
            });
        }
        assert_eq!(encode.ops.status()["encodes"], 8);
        for refused in [
            enc::EncodeRequest {
                req_id: String::new(),
                ..part.clone()
            },
            enc::EncodeRequest {
                mm_items: Vec::new(),
                ..part.clone()
            },
            enc::EncodeRequest {
                modality: "audio".to_string(),
                ..part.clone()
            },
            enc::EncodeRequest {
                part_idx: 1,
                ..part.clone()
            },
            enc::EncodeRequest {
                prefill_host: String::new(),
                ..part.clone()
            },
            enc::EncodeRequest {
                num_parts: 0,
                ..part.clone()
            },
            enc::EncodeRequest {
                num_parts: 3,
                part_idx: 3,
                ..part.clone()
            },
        ] {
            let status = SglangEncoder::encode(&encode, Request::new(refused))
                .await
                .expect_err("refused");
            assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        }
        assert_eq!(
            encode.ops.status()["encodes"],
            8,
            "a refused part is not counted"
        );
        let generate = encode
            .generate(Request::new(request("sw-e4", &[1, 2, 3], false)))
            .await
            .err()
            .expect("an encode worker takes no Generate");
        assert_eq!(generate.code(), Code::FailedPrecondition, "{generate:?}");
        let send = SglangEncoder::send(&encode, Request::new(enc::SendRequest::default()))
            .await
            .expect_err("not served");
        assert_eq!(send.code(), Code::Unimplemented, "{send:?}");
    }

    /// The encode role's `Encode` counts the references of its part under
    /// its modality in the admin answer and, under `encode_ms_per_item`,
    /// waits for them before it answers: still pending at its first poll,
    /// the references counted, its wait the cost of each times the
    /// references counted, then answered. At the default 0 it answers at its
    /// first poll.
    #[tokio::test]
    async fn an_encode_worker_takes_its_references_at_the_cost_per_item() {
        use std::time::Duration;

        use futures::FutureExt;
        use serde_json::json;

        use crate::grpc::encode_wait;

        let part = |modality: &str, references: usize| {
            Request::new(enc::EncodeRequest {
                mm_items: vec!["https://example.com/a.png".to_string(); references],
                req_id: "sw-e3-p_local_part_0".to_string(),
                num_parts: 1,
                part_idx: 0,
                prefill_host: "127.0.0.1".to_string(),
                modality: modality.to_string(),
                ..Default::default()
            })
        };
        let worker = |encode_ms_per_item, port| {
            MockScheduler::for_tests(
                Config {
                    role: Some(Role::Encode),
                    grpc_wire: SchedulerWire::Sglang,
                    encode_ms_per_item,
                    ..Config::default()
                },
                port,
            )
        };
        let (free, _stop) = worker(0, 65_413);
        for (modality, references) in [("image", 1), ("", 3), ("video", 2)] {
            SglangEncoder::encode(&free, part(modality, references))
                .now_or_never()
                .expect("no cost per item: answered at the first poll")
                .expect("accepted");
        }
        let status = free.ops.status();
        assert_eq!(status["encodes"], 3);
        assert_eq!(
            status["encode_references"],
            json!({"image": 4, "video": 2, "audio": 0})
        );

        let (priced, _stop) = worker(20, 65_414);
        let call = SglangEncoder::encode(&priced, part("video", 3));
        tokio::pin!(call);
        assert!(
            call.as_mut().now_or_never().is_none(),
            "the answer waits for its references"
        );
        let status = priced.ops.status();
        assert_eq!(status["encodes"], 1);
        assert_eq!(status["encode_references"]["video"], 3);
        assert_eq!(
            encode_wait(20, 3),
            Duration::from_millis(60),
            "the wait: 20 ms for each of the three counted"
        );
        tokio::time::timeout(Duration::from_secs(60), call)
            .await
            .expect("the priced answer comes")
            .expect("accepted");
    }
}
