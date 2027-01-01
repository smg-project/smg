use std::time::Duration;

use openai_protocol::common::CachePartition;
use prost_types::{value::Kind, Struct, Value};
use smg_grand_central::engine::PeerSource;
use smg_grpc_client::{
    mlx_proto as mlx,
    sglang_managed::{proto::PrefillStart, Limits},
    sglang_proto as sglang, tokenspeed_proto as tokenspeed, trtllm_proto as trtllm,
    vllm_proto as vllm,
};
use smg_worker::identity::basic::RuntimeType;
use tokio::time::Instant;
use tonic::Status;

use super::{vllm_mm_hash_identity, vllm_mm_identity, EncodeItemBootstrapInfo, ProtoEmbedRequest};

#[derive(Clone)]
pub enum ProtoRequest {
    Generate(ProtoGenerateRequest),
    Embed(ProtoEmbedRequest),
}

impl ProtoRequest {
    pub(crate) fn counted_wire_len(&mut self) -> usize {
        match self {
            Self::Generate(request) => request.counted_wire_len(),
            Self::Embed(request) => request.counted_wire_len(),
        }
    }

    pub fn request_id(&self) -> &str {
        match self {
            Self::Generate(req) => req.request_id(),
            Self::Embed(req) => req.request_id(),
        }
    }

    /// The prompt's token ids from either variant (empty for a text input).
    pub fn token_ids(&self) -> &[u32] {
        match self {
            Self::Generate(req) => req.token_ids(),
            Self::Embed(req) => req.token_ids(),
        }
    }
}

#[derive(Clone)]
pub enum ProtoGenerateRequest {
    Sglang(Box<sglang::GenerateRequest>),
    Vllm(Box<vllm::GenerateRequest>),
    Trtllm(Box<trtllm::GenerateRequest>),
    Mlx(Box<mlx::GenerateRequest>),
    TokenSpeed(Box<tokenspeed::GenerateRequest>),
}

pub(crate) use smg_grpc_client::media_identity::GRID_KEYS as VLLM_MROPE_GRID_KEYS;

/// The constraint a JSON answer is held to: a structural tag or a JSON schema.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnswerConstraint {
    StructuralTag(String),
    JsonSchema(String),
}

impl ProtoGenerateRequest {
    /// Appends `ids` to the request's stop token ids; a request without sampling params is left as
    /// it is, except on TensorRT-LLM.
    pub fn extend_stop_token_ids(&mut self, ids: &[u32]) {
        match self {
            Self::Sglang(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    params.stop_token_ids.extend_from_slice(ids);
                }
            }
            Self::Vllm(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    params.stop_token_ids.extend_from_slice(ids);
                }
            }
            Self::Mlx(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    params.stop_token_ids.extend_from_slice(ids);
                }
            }
            Self::TokenSpeed(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    params.stop_token_ids.extend_from_slice(ids);
                }
            }
            Self::Trtllm(req) => req.stop_token_ids.extend_from_slice(ids),
        }
    }

    pub(crate) fn take_stop_strings(&mut self) -> Vec<String> {
        let stops = match self {
            Self::Sglang(req) => req.sampling_params.as_mut().map(|params| &mut params.stop),
            Self::Vllm(req) => req.sampling_params.as_mut().map(|params| &mut params.stop),
            Self::TokenSpeed(req) => req.sampling_params.as_mut().map(|params| &mut params.stop),
            Self::Trtllm(req) => Some(&mut req.stop),
            Self::Mlx(_) => None,
        };
        stops.map(std::mem::take).unwrap_or_default()
    }

    /// Panics unless this is an SGLang request, which it returns.
    #[expect(
        clippy::panic,
        reason = "typed accessor: the caller guarantees the variant"
    )]
    pub fn as_sglang(&self) -> &sglang::GenerateRequest {
        match self {
            Self::Sglang(req) => req,
            _ => panic!("Expected SGLang GenerateRequest"),
        }
    }

    pub fn is_vllm(&self) -> bool {
        matches!(self, Self::Vllm(_))
    }

    pub fn runtime_type(&self) -> RuntimeType {
        match self {
            Self::Sglang(_) => RuntimeType::Sglang,
            Self::Vllm(_) => RuntimeType::Vllm,
            Self::Trtllm(_) => RuntimeType::Trtllm,
            Self::Mlx(_) => RuntimeType::Mlx,
            Self::TokenSpeed(_) => RuntimeType::TokenSpeed,
        }
    }

    /// For vLLM PD prefill, `max_tokens = 1` computes KV without generation; `n = 1` yields one
    /// `kv_transfer_params` dict. vLLM below 0.20 returns the NIXL handoff only at the length cap.
    pub fn sanitize_sampling_for_prefill(&mut self, max_tokens: u32) {
        match self {
            Self::Vllm(req) => {
                let params = req.sampling_params.get_or_insert_with(Default::default);
                params.max_tokens = Some(max_tokens);
                params.min_tokens = 0;
                params.n = 1;
                params.stop.clear();
                params.stop_token_ids.clear();
                params.ignore_eos = true;
            }
            Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => {
                tracing::warn!(
                    "sanitize_sampling_for_prefill called on non-vLLM request, ignoring"
                );
            }
        }
    }

    pub fn set_stream(&mut self, stream: bool) {
        match self {
            Self::Vllm(req) => req.stream = stream,
            Self::Sglang(req) => req.stream = stream,
            Self::Trtllm(req) => req.streaming = stream,
            Self::Mlx(req) => req.stream = stream,
            Self::TokenSpeed(req) => req.stream = stream,
        }
    }

    /// Whether the engine streams its output; when false, it answers once at the end.
    pub fn stream(&self) -> bool {
        match self {
            Self::Vllm(req) => req.stream,
            Self::Sglang(req) => req.stream,
            Self::Trtllm(req) => req.streaming,
            Self::Mlx(req) => req.stream,
            Self::TokenSpeed(req) => req.stream,
        }
    }

    /// The request's serialized size in bytes, as prost computes it by reading every field.
    pub fn wire_len(&self) -> usize {
        use prost::Message;
        match self {
            Self::Sglang(req) => req.encoded_len(),
            Self::Vllm(req) => req.encoded_len(),
            Self::Trtllm(req) => req.encoded_len(),
            Self::Mlx(req) => req.encoded_len(),
            Self::TokenSpeed(req) => req.encoded_len(),
        }
    }

    /// In-memory storage a cloned request adds past its wire size: boxed struct, packed integer
    /// vectors, `String` headers in repeated fields, hash-map slots, and `custom_params` nodes.
    pub fn cloned_extra_bytes(&self) -> usize {
        let base = size_of_val(self.token_ids());
        base + match self {
            Self::Sglang(r) => {
                size_of::<sglang::GenerateRequest>()
                    + size_of_val(r.token_ids_logprob.as_slice())
                    + r.sampling_params.as_ref().map_or(0, |p| {
                        size_of_val(p.stop.as_slice())
                            + size_of_val(p.stop_token_ids.as_slice())
                            + p.logit_bias.len() * size_of::<(String, f32)>() * 2
                            + p.custom_params.as_ref().map_or(0, struct_overhead)
                    })
            }
            Self::TokenSpeed(r) => {
                size_of::<tokenspeed::GenerateRequest>()
                    + size_of_val(r.token_ids_logprob.as_slice())
                    + r.sampling_params.as_ref().map_or(0, |p| {
                        size_of_val(p.stop.as_slice())
                            + size_of_val(p.stop_token_ids.as_slice())
                            + p.logit_bias.len() * size_of::<(String, f32)>() * 2
                            + p.custom_params.as_ref().map_or(0, struct_overhead)
                    })
            }
            Self::Vllm(r) => {
                size_of::<vllm::GenerateRequest>()
                    + r.sampling_params.as_ref().map_or(0, |p| {
                        let choices = match p.constraint.as_ref() {
                            Some(vllm::sampling_params::Constraint::Choice(c)) => {
                                size_of_val(c.choices.as_slice())
                            }
                            _ => 0,
                        };
                        size_of_val(p.stop.as_slice())
                            + size_of_val(p.stop_token_ids.as_slice())
                            + p.logit_bias.len() * size_of::<(i32, f32)>() * 2
                            + choices
                    })
            }
            Self::Trtllm(r) => {
                size_of::<trtllm::GenerateRequest>()
                    + size_of_val(r.stop.as_slice())
                    + size_of_val(r.stop_token_ids.as_slice())
                    + size_of_val(r.bad.as_slice())
                    + size_of_val(r.bad_token_ids.as_slice())
                    + r.tokenized
                        .as_ref()
                        .map_or(0, |t| size_of_val(t.query_token_ids.as_slice()))
                    + r.sampling_config
                        .as_ref()
                        .map_or(0, |c| size_of_val(c.beam_width_array.as_slice()))
            }
            Self::Mlx(r) => {
                size_of::<mlx::GenerateRequest>()
                    + r.sampling_params.as_ref().map_or(0, |p| {
                        size_of_val(p.stop_token_ids.as_slice())
                            + p.logit_bias.len() * size_of::<(i32, f32)>() * 2
                    })
            }
        }
    }

    /// Must match [`Self::wire_len`] exactly. [`counted_len`] restores the prompt IDs on return.
    pub(crate) fn counted_wire_len(&mut self) -> usize {
        match self {
            Self::Sglang(req) => counted_len(
                &mut **req,
                |req| req.tokenized.as_mut(),
                |input| &mut input.input_ids,
            ),
            Self::Vllm(req) => counted_len(
                &mut **req,
                |req| match &mut req.input {
                    Some(vllm::generate_request::Input::Tokenized(input)) => Some(input),
                    _ => None,
                },
                |input| &mut input.input_ids,
            ),
            Self::Trtllm(req) => counted_len(
                &mut **req,
                |req| req.tokenized.as_mut(),
                |input| &mut input.input_token_ids,
            ),
            Self::Mlx(req) => counted_len(
                &mut **req,
                |req| match &mut req.input {
                    Some(mlx::generate_request::Input::Tokenized(input)) => Some(input),
                    _ => None,
                },
                |input| &mut input.input_ids,
            ),
            Self::TokenSpeed(req) => counted_len(
                &mut **req,
                |req| req.tokenized.as_mut(),
                |input| &mut input.input_ids,
            ),
        }
    }

    /// Like [`Self::clone_without_mm_pixels`], also omitting vLLM `media_refs`.
    pub fn clone_without_mm_pixels_or_media_refs(&mut self) -> Self {
        let refs = match self {
            Self::Vllm(req) => req.media_refs.take(),
            _ => None,
        };
        let clone = self.clone_without_mm_pixels();
        if let Self::Vllm(req) = self {
            req.media_refs = refs;
        }
        clone
    }

    /// Like [`Self::clone_without_mm_pixels`], but skip copying a prepared SGLang prompt.
    pub fn clone_without_mm_pixels_or_prepared_prompt(&mut self) -> Self {
        let prompt = match self {
            Self::Sglang(req) if !req.prepared_control.is_empty() => {
                req.tokenized.as_mut().map(|tokens| {
                    (
                        std::mem::take(&mut tokens.input_ids),
                        std::mem::take(&mut tokens.original_text),
                    )
                })
            }
            _ => None,
        };
        let clone = self.clone_without_mm_pixels();
        if let (Self::Sglang(req), Some((input_ids, original_text))) = (self, prompt) {
            if let Some(tokens) = req.tokenized.as_mut() {
                tokens.input_ids = input_ids;
                tokens.original_text = original_text;
            }
        }
        clone
    }

    /// For hashed vLLM batches, the servicer rebuilds features from hashes, placeholders and M-RoPE
    /// grids; treating the prompt as text breaks Qwen-VL positions and prefix caching.
    pub fn clone_without_mm_pixels(&mut self) -> Self {
        match self {
            Self::Sglang(req) => {
                // Decode must expand URL anchors with the same processor to match prefill's
                // prompt length and positions before receiving KV.
                if req.mm_inputs.as_ref().is_some_and(|mm| {
                    mm.pixel_values.is_none()
                        && (!mm.image_urls.is_empty() || !mm.video_urls.is_empty())
                }) {
                    return Self::Sglang(req.clone());
                }
                let mm = req.mm_inputs.take();
                let extras = std::mem::take(&mut req.extra_mm_inputs);
                let clone = Self::Sglang(req.clone());
                req.mm_inputs = mm;
                req.extra_mm_inputs = extras;
                clone
            }
            Self::Vllm(req) => {
                let mm = req.mm_inputs.take();
                let extra = std::mem::take(&mut req.extra_mm_inputs);
                let mut clone = Self::Vllm(req.clone());
                if let Self::Vllm(clone_req) = &mut clone {
                    clone_req.mm_inputs = mm.as_ref().and_then(vllm_mm_identity);
                    clone_req.extra_mm_inputs = extra.iter().filter_map(vllm_mm_identity).collect();
                }
                req.mm_inputs = mm;
                req.extra_mm_inputs = extra;
                clone
            }
            Self::TokenSpeed(req) => {
                let detached: Vec<_> = req
                    .mm_inputs
                    .as_mut()
                    .map(|mm| {
                        mm.items
                            .iter_mut()
                            .map(|item| item.encoder_input.take())
                            .collect()
                    })
                    .unwrap_or_default();
                let clone = Self::TokenSpeed(req.clone());
                if let Some(mm) = req.mm_inputs.as_mut() {
                    for (item, encoder_input) in mm.items.iter_mut().zip(detached) {
                        item.encoder_input = encoder_input;
                    }
                }
                clone
            }
            Self::Trtllm(req) => Self::Trtllm(req.clone()),
            Self::Mlx(req) => Self::Mlx(req.clone()),
        }
    }

    /// A copy for a decode worker without a vision encoder: a vLLM request's multimodal batches cut
    /// to their hashes, with no `media_refs`; others as [`Self::clone_without_mm_pixels`].
    pub fn clone_without_mm(&mut self) -> Self {
        match self {
            Self::Vllm(req) => {
                let mm = req.mm_inputs.take();
                let extra = std::mem::take(&mut req.extra_mm_inputs);
                let refs = req.media_refs.take();
                let mut clone = Self::Vllm(req.clone());
                if let Self::Vllm(clone_req) = &mut clone {
                    clone_req.mm_inputs = mm.as_ref().and_then(vllm_mm_hash_identity);
                    clone_req.extra_mm_inputs =
                        extra.iter().filter_map(vllm_mm_hash_identity).collect();
                }
                req.mm_inputs = mm;
                req.extra_mm_inputs = extra;
                req.media_refs = refs;
                clone
            }
            _ => self.clone_without_mm_pixels(),
        }
    }

    /// True if any vLLM batch has M-RoPE grids. When decode needs them for positions (Qwen-VL),
    /// stripping them for a language-model-only worker is invalid.
    pub fn has_vllm_mrope_grids(&self) -> bool {
        match self {
            Self::Vllm(req) => req.mm_inputs.iter().chain(&req.extra_mm_inputs).any(|mm| {
                mm.model_specific_tensors
                    .keys()
                    .any(|key| VLLM_MROPE_GRID_KEYS.contains(&key.as_str()))
            }),
            _ => false,
        }
    }

    /// Drops SGLang and vLLM multimodal inputs whole but only TokenSpeed's encoder inputs, keeping
    /// the placeholders that place the encode workers' embeddings.
    pub fn clear_mm_pixel_values(&mut self) {
        match self {
            Self::Sglang(req) => {
                req.mm_inputs = None;
                req.extra_mm_inputs.clear();
            }
            Self::Vllm(req) => {
                req.mm_inputs = None;
                req.extra_mm_inputs.clear();
            }
            Self::TokenSpeed(req) => {
                if let Some(mm) = req.mm_inputs.as_mut() {
                    for item in &mut mm.items {
                        item.encoder_input = None;
                    }
                }
            }
            Self::Trtllm(_) | Self::Mlx(_) => {}
        }
    }

    pub fn request_id(&self) -> &str {
        match self {
            Self::Sglang(req) => &req.request_id,
            Self::Vllm(req) => &req.request_id,
            Self::Trtllm(req) => &req.request_id,
            Self::Mlx(req) => &req.request_id,
            Self::TokenSpeed(req) => &req.request_id,
        }
    }

    /// Retries need a fresh engine ID per execution of the retained plan.
    pub fn set_request_id(&mut self, request_id: String) {
        match self {
            Self::Sglang(req) => req.request_id = request_id,
            Self::Vllm(req) => req.request_id = request_id,
            Self::Trtllm(req) => req.request_id = request_id,
            Self::Mlx(req) => req.request_id = request_id,
            Self::TokenSpeed(req) => req.request_id = request_id,
        }
    }

    /// Tells a vLLM decode request the host and port to fetch prefill's KV from; other backends
    /// ignore it with a warning.
    pub fn set_kv_transfer_params(&mut self, remote_host: String, remote_port: u32) {
        match self {
            Self::Vllm(req) => {
                req.kv_transfer_params = Some(vllm::KvTransferParams {
                    remote_host,
                    remote_port,
                });
            }
            Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => {
                tracing::warn!("set_kv_transfer_params called on non-vLLM request, ignoring");
            }
        }
    }

    /// Writes `partition` into the request: SGLang takes its salt and extra key, vLLM only the
    /// salt, other backends nothing.
    pub fn set_cache_partition(&mut self, partition: CachePartition<'_>) {
        match self {
            Self::Vllm(req) => req.cache_salt = partition.cache_salt.map(str::to_owned),
            Self::Sglang(req) => {
                req.cache_partition = Some(Box::new(sglang::CachePartition {
                    cache_salt: partition.cache_salt.map(str::to_owned),
                    extra_key: partition.extra_key.map(str::to_owned),
                }));
            }
            Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => {}
        }
    }

    /// Pin the request to a data-parallel rank (engines without the field ignore it).
    pub fn set_data_parallel_rank(&mut self, rank: i32) {
        match self {
            Self::Vllm(req) => req.data_parallel_rank = Some(rank),
            Self::Sglang(req) => req.data_parallel_rank = Some(rank),
            Self::TokenSpeed(req) => req.data_parallel_rank = Some(rank),
            Self::Trtllm(_) | Self::Mlx(_) => {}
        }
    }

    /// The peer to read a cached prefix from, which only a TokenSpeed engine reads. Answers whether
    /// the request names one now.
    pub fn set_peer_source(&mut self, source: Option<PeerSource>) -> bool {
        let Self::TokenSpeed(req) = self else {
            return false;
        };
        req.peer_prefix_hint = source.map(|source| tokenspeed::PeerPrefixHint {
            holder: source.endpoint.to_string(),
            expected_tokens: source.tokens.into(),
        });
        req.peer_prefix_hint.is_some()
    }

    /// Empty for text the engine tokenizes.
    pub fn token_ids(&self) -> &[u32] {
        match self {
            Self::Sglang(req) => req
                .tokenized
                .as_ref()
                .map_or(&[], |input| input.input_ids.as_slice()),
            Self::Vllm(req) => match &req.input {
                Some(vllm::generate_request::Input::Tokenized(input)) => &input.input_ids,
                _ => &[],
            },
            Self::Trtllm(req) => req
                .tokenized
                .as_ref()
                .map_or(&[], |input| input.input_token_ids.as_slice()),
            Self::Mlx(req) => match &req.input {
                Some(mlx::generate_request::Input::Tokenized(input)) => &input.input_ids,
                _ => &[],
            },
            Self::TokenSpeed(req) => req
                .tokenized
                .as_ref()
                .map_or(&[], |input| input.input_ids.as_slice()),
        }
    }

    /// Prompt length in tokens, zero for engine-tokenized text (see [`Self::token_ids`]).
    pub fn prompt_len(&self) -> usize {
        self.token_ids().len()
    }

    /// Sends `refs` for the worker to fetch and process; fails on a backend other than vLLM or
    /// SGLang, and on SGLang for per-item hints or a modality other than image or video.
    pub fn set_media_refs(&mut self, refs: vllm::MediaRefs) -> Result<(), String> {
        match self {
            Self::Vllm(req) => {
                req.media_refs = Some(refs);
                Ok(())
            }
            Self::Sglang(req) => {
                let mut mm = sglang::MultimodalInputs::default();
                for item in refs.items {
                    if item.has_item_hints() {
                        return Err("SGLang media references carry no per-item hints \
                                    (max_long_side_pixel, fps)"
                            .into());
                    }
                    match smg_grpc_client::common_proto::Modality::try_from(item.modality) {
                        Ok(smg_grpc_client::common_proto::Modality::Image) => {
                            mm.image_urls.push(item.url);
                        }
                        Ok(smg_grpc_client::common_proto::Modality::Video) => {
                            mm.video_urls.push(item.url);
                        }
                        _ => return Err("SGLang media references require images or videos".into()),
                    }
                }
                req.mm_inputs = Some(Box::new(mm));
                Ok(())
            }
            Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => {
                Err("media refs require a supported gRPC worker".to_string())
            }
        }
    }

    pub fn has_vllm_media_refs(&self) -> bool {
        matches!(self, Self::Vllm(req) if req.media_refs.is_some())
    }

    /// Apply [`Self::clone_without_mm`] in place for vLLM only.
    pub fn strip_mm_to_hashes(&mut self) {
        if let Self::Vllm(req) = self {
            req.media_refs = None;
            req.mm_inputs = req.mm_inputs.as_ref().and_then(vllm_mm_hash_identity);
            req.extra_mm_inputs = req
                .extra_mm_inputs
                .iter()
                .filter_map(vllm_mm_hash_identity)
                .collect();
        }
    }

    /// Returns `false` unchanged if the identity lacks IDs or the request lacks tokenized input, so
    /// decode can reprocess references.
    pub fn apply_media_identity(&mut self, identity: vllm::MediaIdentity) -> bool {
        let Self::Vllm(req) = self else {
            return false;
        };
        let Some(vllm::generate_request::Input::Tokenized(tokenized)) = req.input.as_mut() else {
            return false;
        };
        if identity.prompt_token_ids.is_empty() {
            return false;
        }
        tokenized.input_ids = identity.prompt_token_ids;
        req.mm_inputs = identity.mm_inputs;
        req.extra_mm_inputs = identity.extra_mm_inputs;
        req.media_refs = None;
        true
    }

    /// The number of parallel samples: one when it is zero, missing or not on the backend's wire.
    pub fn sampling_n(&self) -> u32 {
        let n = match self {
            Self::Vllm(req) => req.sampling_params.as_ref().map(|p| p.n),
            Self::Sglang(req) => req.sampling_params.as_ref().map(|p| p.n),
            Self::TokenSpeed(req) => req.sampling_params.as_ref().map(|p| p.n),
            Self::Trtllm(_) | Self::Mlx(_) => None,
        };
        n.filter(|&n| n > 0).unwrap_or(1)
    }

    /// Set the number of parallel samples (engines without the field ignore it).
    pub fn set_sampling_n(&mut self, n: u32) {
        match self {
            Self::Vllm(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    params.n = n;
                }
            }
            Self::Sglang(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    params.n = n;
                }
            }
            Self::TokenSpeed(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    params.n = n;
                }
            }
            Self::Trtllm(_) | Self::Mlx(_) => {}
        }
    }

    /// Returns `None` unless the constraint is a structural tag (see [`AnswerConstraint`]).
    pub fn structural_tag(&self) -> Option<&str> {
        match self {
            Self::Sglang(req) => match req.sampling_params.as_ref()?.constraint.as_ref()? {
                sglang::sampling_params::Constraint::StructuralTag(tag) => Some(tag),
                _ => None,
            },
            Self::Vllm(req) => match req.sampling_params.as_ref()?.constraint.as_ref()? {
                vllm::sampling_params::Constraint::StructuralTag(tag) => Some(tag),
                _ => None,
            },
            Self::TokenSpeed(req) => match req.sampling_params.as_ref()?.constraint.as_ref()? {
                tokenspeed::sampling_params::Constraint::StructuralTag(tag) => Some(tag),
                _ => None,
            },
            Self::Trtllm(req) => {
                let guided = req.guided_decoding.as_ref()?;
                (guided.guide_type
                    == trtllm::guided_decoding_params::GuideType::StructuralTag as i32)
                    .then_some(guided.guide.as_str())
            }
            Self::Mlx(_) => None,
        }
    }

    /// Returns `None` unless the constraint is a JSON schema (see [`AnswerConstraint`]).
    pub fn json_schema(&self) -> Option<&str> {
        match self {
            Self::Sglang(req) => match req.sampling_params.as_ref()?.constraint.as_ref()? {
                sglang::sampling_params::Constraint::JsonSchema(schema) => Some(schema),
                _ => None,
            },
            Self::Vllm(req) => match req.sampling_params.as_ref()?.constraint.as_ref()? {
                vllm::sampling_params::Constraint::JsonSchema(schema) => Some(schema),
                _ => None,
            },
            Self::TokenSpeed(req) => match req.sampling_params.as_ref()?.constraint.as_ref()? {
                tokenspeed::sampling_params::Constraint::JsonSchema(schema) => Some(schema),
                _ => None,
            },
            Self::Trtllm(req) => {
                let guided = req.guided_decoding.as_ref()?;
                (guided.guide_type == trtllm::guided_decoding_params::GuideType::JsonSchema as i32)
                    .then_some(guided.guide.as_str())
            }
            Self::Mlx(_) => None,
        }
    }

    /// Workers that start the grammar at the first generated token get the thought and closing
    /// marker first; on SGLang this bypasses the `ReasonerGrammarBackend` gate.
    pub(crate) fn set_grammar_from_first_token(
        &mut self,
        first_token: bool,
        require_reasoning: bool,
    ) {
        match self {
            Self::Vllm(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    params.grammar_from_first_token = first_token;
                }
            }
            Self::Sglang(req) => {
                req.require_reasoning = require_reasoning && !first_token;
            }
            _ => {}
        }
    }

    #[cfg(test)]
    pub(crate) fn grammar_from_first_token(&self) -> bool {
        match self {
            Self::Vllm(req) => req
                .sampling_params
                .as_ref()
                .is_some_and(|params| params.grammar_from_first_token),
            Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => false,
        }
    }

    /// Replace an existing structural tag only.
    pub fn set_structural_tag(&mut self, tag: String) {
        match self {
            Self::Sglang(req) => {
                if let Some(sglang::sampling_params::Constraint::StructuralTag(current)) = req
                    .sampling_params
                    .as_mut()
                    .and_then(|params| params.constraint.as_mut())
                {
                    *current = tag;
                }
            }
            Self::Vllm(req) => {
                if let Some(vllm::sampling_params::Constraint::StructuralTag(current)) = req
                    .sampling_params
                    .as_mut()
                    .and_then(|params| params.constraint.as_mut())
                {
                    *current = tag;
                }
            }
            Self::TokenSpeed(req) => {
                if let Some(tokenspeed::sampling_params::Constraint::StructuralTag(current)) = req
                    .sampling_params
                    .as_mut()
                    .and_then(|params| params.constraint.as_mut())
                {
                    *current = tag;
                }
            }
            Self::Trtllm(req) => {
                if let Some(guided) = req.guided_decoding.as_mut() {
                    if guided.guide_type
                        == trtllm::guided_decoding_params::GuideType::StructuralTag as i32
                    {
                        guided.guide = tag;
                    }
                }
            }
            Self::Mlx(_) => {}
        }
    }

    /// Set a tag only if the constraint is absent (e.g. after [`Self::clear_structural_tag`] on
    /// retry) or already a tag.
    pub fn restore_structural_tag(&mut self, tag: String) {
        match self {
            Self::Sglang(req) => {
                use sglang::sampling_params::Constraint;
                if let Some(params) = req.sampling_params.as_mut() {
                    if matches!(params.constraint, None | Some(Constraint::StructuralTag(_))) {
                        params.constraint = Some(Constraint::StructuralTag(tag));
                    }
                }
            }
            Self::Vllm(req) => {
                use vllm::sampling_params::Constraint;
                if let Some(params) = req.sampling_params.as_mut() {
                    if matches!(params.constraint, None | Some(Constraint::StructuralTag(_))) {
                        params.constraint = Some(Constraint::StructuralTag(tag));
                    }
                }
            }
            Self::TokenSpeed(req) => {
                use tokenspeed::sampling_params::Constraint;
                if let Some(params) = req.sampling_params.as_mut() {
                    if matches!(params.constraint, None | Some(Constraint::StructuralTag(_))) {
                        params.constraint = Some(Constraint::StructuralTag(tag));
                    }
                }
            }
            Self::Trtllm(req) => {
                let structural_tag =
                    trtllm::guided_decoding_params::GuideType::StructuralTag as i32;
                match req.guided_decoding.as_mut() {
                    None => {
                        req.guided_decoding = Some(trtllm::GuidedDecodingParams {
                            guide_type: structural_tag,
                            guide: tag,
                        });
                    }
                    Some(guided) if guided.guide_type == structural_tag => guided.guide = tag,
                    Some(_) => {}
                }
            }
            Self::Mlx(_) => {}
        }
    }

    /// Leave the request unconstrained if it had a structural tag.
    pub fn clear_structural_tag(&mut self) {
        match self {
            Self::Sglang(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    if let Some(sglang::sampling_params::Constraint::StructuralTag(_)) =
                        params.constraint
                    {
                        params.constraint = None;
                    }
                }
            }
            Self::Vllm(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    if let Some(vllm::sampling_params::Constraint::StructuralTag(_)) =
                        params.constraint
                    {
                        params.constraint = None;
                    }
                }
            }
            Self::TokenSpeed(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    if let Some(tokenspeed::sampling_params::Constraint::StructuralTag(_)) =
                        params.constraint
                    {
                        params.constraint = None;
                    }
                }
            }
            Self::Trtllm(req) => {
                if req.guided_decoding.as_ref().is_some_and(|guided| {
                    guided.guide_type
                        == trtllm::guided_decoding_params::GuideType::StructuralTag as i32
                }) {
                    req.guided_decoding = None;
                }
            }
            Self::Mlx(_) => {}
        }
    }

    /// Sets `constraint` when the request has none or already has a structural tag or JSON schema.
    pub fn restore_answer_constraint(&mut self, constraint: AnswerConstraint) {
        match self {
            Self::Sglang(req) => {
                use sglang::sampling_params::Constraint;
                if let Some(params) = req.sampling_params.as_mut() {
                    if matches!(
                        params.constraint,
                        None | Some(Constraint::StructuralTag(_) | Constraint::JsonSchema(_))
                    ) {
                        params.constraint = Some(match constraint {
                            AnswerConstraint::StructuralTag(tag) => Constraint::StructuralTag(tag),
                            AnswerConstraint::JsonSchema(schema) => Constraint::JsonSchema(schema),
                        });
                    }
                }
            }
            Self::Vllm(req) => {
                use vllm::sampling_params::Constraint;
                if let Some(params) = req.sampling_params.as_mut() {
                    if matches!(
                        params.constraint,
                        None | Some(Constraint::StructuralTag(_) | Constraint::JsonSchema(_))
                    ) {
                        params.constraint = Some(match constraint {
                            AnswerConstraint::StructuralTag(tag) => Constraint::StructuralTag(tag),
                            AnswerConstraint::JsonSchema(schema) => Constraint::JsonSchema(schema),
                        });
                    }
                }
            }
            Self::TokenSpeed(req) => {
                use tokenspeed::sampling_params::Constraint;
                if let Some(params) = req.sampling_params.as_mut() {
                    if matches!(
                        params.constraint,
                        None | Some(Constraint::StructuralTag(_) | Constraint::JsonSchema(_))
                    ) {
                        params.constraint = Some(match constraint {
                            AnswerConstraint::StructuralTag(tag) => Constraint::StructuralTag(tag),
                            AnswerConstraint::JsonSchema(schema) => Constraint::JsonSchema(schema),
                        });
                    }
                }
            }
            Self::Trtllm(req) => {
                use trtllm::guided_decoding_params::GuideType;
                let answers = |guided: &trtllm::GuidedDecodingParams| {
                    guided.guide_type == GuideType::StructuralTag as i32
                        || guided.guide_type == GuideType::JsonSchema as i32
                };
                if req.guided_decoding.as_ref().is_none_or(answers) {
                    let (guide_type, guide) = match constraint {
                        AnswerConstraint::StructuralTag(tag) => (GuideType::StructuralTag, tag),
                        AnswerConstraint::JsonSchema(schema) => (GuideType::JsonSchema, schema),
                    };
                    req.guided_decoding = Some(trtllm::GuidedDecodingParams {
                        guide_type: guide_type as i32,
                        guide,
                    });
                }
            }
            Self::Mlx(_) => {}
        }
    }

    /// Offset only explicit seeds so fan-out samples stay distinct and deterministic.
    pub fn offset_sampling_seed(&mut self, offset: u32) {
        match self {
            Self::Vllm(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    let offset = i32::try_from(offset).unwrap_or(i32::MAX);
                    params.seed = params.seed.map(|seed| seed.wrapping_add(offset));
                }
            }
            Self::TokenSpeed(req) => {
                if let Some(params) = req.sampling_params.as_mut() {
                    params.sampling_seed = params
                        .sampling_seed
                        .map(|seed| seed.wrapping_add(u64::from(offset)));
                }
            }
            Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) => {}
        }
    }

    pub fn has_mm_inputs(&self) -> bool {
        match self {
            Self::Sglang(req) => req.mm_inputs.is_some(),
            Self::Vllm(req) => req.mm_inputs.is_some() || !req.extra_mm_inputs.is_empty(),
            Self::TokenSpeed(req) => req.mm_inputs.is_some(),
            Self::Trtllm(_) | Self::Mlx(_) => false,
        }
    }

    /// Sends the KV connector's JSON verbatim to a vLLM engine; other backends ignore it with a
    /// warning.
    pub fn set_kv_transfer_params_json(&mut self, json: String) {
        match self {
            Self::Vllm(req) => req.kv_transfer_params_json = Some(json),
            Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => {
                tracing::warn!("set_kv_transfer_params_json called on non-vLLM request, ignoring");
            }
        }
    }

    /// Whether a vLLM request carries KV-transfer params, as JSON or as a host and port; always
    /// `false` for other backends.
    pub fn has_kv_transfer_params(&self) -> bool {
        match self {
            Self::Vllm(req) => {
                req.kv_transfer_params_json.is_some() || req.kv_transfer_params.is_some()
            }
            Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => false,
        }
    }

    pub(crate) fn set_encode_bootstrap_info(&mut self, items: Vec<EncodeItemBootstrapInfo>) {
        match self {
            Self::TokenSpeed(req) => {
                let items = items
                    .into_iter()
                    .map(|item| tokenspeed::EncodeItemBootstrapInfo {
                        item_index: item.item_index,
                        bootstrap_host: item.bootstrap_host,
                        bootstrap_port: item.bootstrap_port,
                        bootstrap_room: item.bootstrap_room,
                    })
                    .collect();
                req.encode_bootstrap_info = Some(tokenspeed::EncodeBootstrapInfo { items });
            }
            Self::Sglang(_) | Self::Vllm(_) | Self::Trtllm(_) | Self::Mlx(_) => {
                tracing::warn!(
                    "set_encode_bootstrap_info called on a backend without encode bootstrap info, ignoring"
                );
            }
        }
    }

    pub(crate) fn clear_encode_bootstrap_info(&mut self) {
        match self {
            Self::TokenSpeed(req) => req.encode_bootstrap_info = None,
            Self::Sglang(_) | Self::Vllm(_) | Self::Trtllm(_) | Self::Mlx(_) => {}
        }
    }

    pub(crate) fn awaits_encode(&self) -> bool {
        match self {
            Self::TokenSpeed(req) => req
                .encode_bootstrap_info
                .as_ref()
                .is_some_and(|info| !info.items.is_empty()),
            Self::Sglang(req) => !req.prepared_control.is_empty(),
            Self::Vllm(_) | Self::Trtllm(_) | Self::Mlx(_) => false,
        }
    }

    /// Rejects malformed control, missing binding or zero timeout before changing either request;
    /// returns `Ok(None)` unchanged for non-SGLang or no control.
    #[inline]
    pub(crate) fn split_prepared(
        prefill: &mut Self,
        decode: &mut Self,
    ) -> Result<Option<Duration>, Status> {
        let (Self::Sglang(p), Self::Sglang(d)) = (prefill, decode) else {
            return Ok(None);
        };
        split_prepared_control(p, d)
    }

    /// Before writing either field, rejects oversized layouts, deadlines with under one whole
    /// millisecond left and unparsable controls, in that order.
    #[inline]
    pub(crate) fn attach_prepared_layout(
        &mut self,
        layout: Vec<u8>,
        deadline: Instant,
    ) -> Result<(), Status> {
        let Self::Sglang(decode) = self else {
            return Ok(());
        };
        if layout.len() > Limits::default().manifest_bytes {
            return Err(Status::resource_exhausted("prepared input exceeds limit"));
        }
        refresh_prepared_timeout(decode, deadline)?;
        decode.prepared_input = layout;
        Ok(())
    }

    /// Sets a TokenSpeed request's KV bootstrap host, port and room, which its prefill and decode
    /// requests must share; other backends ignore it with a warning.
    pub fn set_kv_bootstrap_info(
        &mut self,
        bootstrap_host: String,
        bootstrap_port: i32,
        bootstrap_room: i64,
    ) {
        match self {
            Self::TokenSpeed(req) => {
                req.kv_bootstrap_info = Some(tokenspeed::KvBootstrapInfo {
                    bootstrap_host,
                    bootstrap_port,
                    bootstrap_room,
                });
            }
            Self::Sglang(_) | Self::Vllm(_) | Self::Trtllm(_) | Self::Mlx(_) => {
                tracing::warn!("set_kv_bootstrap_info called on non-TokenSpeed request, ignoring");
            }
        }
    }

    /// TokenSpeed schedules PD prefill on `bootstrap_room % ranks`. Returns `false` unchanged
    /// unless there is a TokenSpeed room and `rank < ranks < i64::MAX`.
    pub fn set_kv_bootstrap_room_residue(&mut self, rank: usize, ranks: usize) -> bool {
        let Self::TokenSpeed(req) = self else {
            return false;
        };
        let Some(info) = req.kv_bootstrap_info.as_mut() else {
            return false;
        };
        let (Ok(rank), Ok(ranks)) = (i64::try_from(rank), i64::try_from(ranks)) else {
            return false;
        };
        if rank >= ranks || ranks == i64::MAX {
            return false;
        }
        // Keep the base below `i64::MAX - ranks` so adding up to `ranks - 1` cannot overflow.
        let minted = info.bootstrap_room;
        let base = minted.rem_euclid(i64::MAX - ranks);
        info.bootstrap_room = base - base % ranks + rank;
        tracing::debug!(
            request_id = %req.request_id,
            minted_room = minted,
            room = info.bootstrap_room,
            rank,
            ranks,
            "PD bootstrap room moved into the sticky key's prefill rank"
        );
        true
    }
}

fn struct_overhead(s: &Struct) -> usize {
    s.fields
        .values()
        .fold(s.fields.len() * size_of::<(String, Value)>(), |acc, v| {
            acc + value_overhead(v)
        })
}

fn value_overhead(v: &Value) -> usize {
    match v.kind.as_ref() {
        Some(Kind::StructValue(s)) => struct_overhead(s),
        Some(Kind::ListValue(l)) => l
            .values
            .iter()
            .fold(size_of_val(l.values.as_slice()), |acc, item| {
                acc + value_overhead(item)
            }),
        _ => 0,
    }
}

/// Equals prost's `encoded_len`. Without a tokenized prompt it is prost's own; otherwise `prompt`
/// must find the same message with its IDs removed, and adding the packed field back can widen the
/// prompt's varint length prefix.
pub(super) fn counted_len<R: prost::Message, P: prost::Message>(
    request: &mut R,
    prompt: impl Fn(&mut R) -> Option<&mut P>,
    ids: impl Fn(&mut P) -> &mut Vec<u32>,
) -> usize {
    use prost::encoding::encoded_len_varint;
    let Some(input) = prompt(request) else {
        return request.encoded_len();
    };
    let taken = std::mem::take(ids(input));
    let bare_prompt = input.encoded_len();
    let bare = request.encoded_len();
    let field = packed_ids_field_len(&taken);
    if let Some(input) = prompt(request) {
        *ids(input) = taken;
    } else {
        debug_assert!(false, "the prompt message left its request");
    }
    bare + field + encoded_len_varint((bare_prompt + field) as u64)
        - encoded_len_varint(bare_prompt as u64)
}

/// Prost omits empty IDs. Every wire uses a tag below 16, so the packed field key is one byte.
fn packed_ids_field_len(ids: &[u32]) -> usize {
    if ids.is_empty() {
        return 0;
    }
    let packed = packed_ids_len(ids);
    1 + prost::encoding::encoded_len_varint(packed as u64) + packed
}

/// Below 2^21, varints need one byte plus one at each of 2^7 and 2^14. The compiler can
/// vectorize both counts. A wider ID sends the whole run through prost's per-ID sizing.
fn packed_ids_len(ids: &[u32]) -> usize {
    /// Ids a run: the counts of a run fit 32 bits.
    const RUN: usize = 1 << 16;
    ids.chunks(RUN)
        .map(|run| {
            let (mut any, mut second, mut third) = (0_u32, 0_u32, 0_u32);
            for &id in run {
                any |= id;
                second += u32::from(id >= 1 << 7);
                third += u32::from(id >= 1 << 14);
            }
            if any < 1 << 21 {
                run.len() + (second + third) as usize
            } else {
                run.iter()
                    .map(|&id| prost::encoding::encoded_len_varint(u64::from(id)))
                    .sum()
            }
        })
        .sum()
}

fn split_prepared_control(
    p: &mut sglang::GenerateRequest,
    d: &mut sglang::GenerateRequest,
) -> Result<Option<Duration>, Status> {
    use prost::Message;
    if p.prepared_control.is_empty() {
        return Ok(None);
    }
    let control = PrefillStart::decode(p.prepared_control.as_slice())
        .map_err(|_| Status::invalid_argument("invalid prepared control"))?;
    let binding = control
        .binding
        .ok_or_else(|| Status::invalid_argument("missing prepared binding"))?;
    if control.timeout_ms == 0 {
        return Err(Status::deadline_exceeded("prepared request expired"));
    }
    p.request_id.clone_from(&binding.prefill_rid);
    if let Some(params) = &mut p.sampling_params {
        params.max_new_tokens = Some(1);
        params.min_new_tokens = 0;
    }
    d.request_id.clone_from(&binding.decode_rid);
    if let Some(tokens) = &mut d.tokenized {
        tokens.input_ids.clear();
        tokens.original_text.clear();
    }
    Ok(Some(Duration::from_millis(control.timeout_ms)))
}

fn refresh_prepared_timeout(
    decode: &mut sglang::GenerateRequest,
    deadline: Instant,
) -> Result<(), Status> {
    use prost::Message;
    let remaining_ms = deadline
        .checked_duration_since(Instant::now())
        .map(|d| d.as_millis() as u64)
        .filter(|&ms| ms > 0)
        .ok_or_else(|| Status::deadline_exceeded("prepared request expired"))?;
    let mut control = PrefillStart::decode(decode.prepared_control.as_slice())
        .map_err(|_| Status::invalid_argument("invalid prepared control"))?;
    control.timeout_ms = remaining_ms;
    decode.prepared_control = control.encode_to_vec();
    Ok(())
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/proto_wrapper/request/tests.rs"]
mod tests;
