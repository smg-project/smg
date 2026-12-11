//! The request wrappers: one variant per wire for a request (`ProtoRequest`)
//! and for a generate request (`ProtoGenerateRequest`, with the per-wire
//! accessors and setters the routers shape it with), the answer constraint
//! and the vLLM M-RoPE grid keys. Moved out of `proto_wrapper.rs` as is;
//! the four names the code takes from sibling modules come through the
//! parent's imports.

use std::time::Duration;

use openai_protocol::common::CachePartition;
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

/// Unified ProtoRequest
#[derive(Clone)]
pub enum ProtoRequest {
    Generate(ProtoGenerateRequest),
    Embed(ProtoEmbedRequest),
}

impl ProtoRequest {
    /// Serialized wire size, for the release metric: the request's encoded
    /// length to the byte, at a count of the prompt ids in place of prost's
    /// walk of them (the wire's `counted_wire_len`).
    pub(crate) fn counted_wire_len(&mut self) -> usize {
        match self {
            Self::Generate(request) => request.counted_wire_len(),
            Self::Embed(request) => request.counted_wire_len(),
        }
    }

    /// Get request ID from either variant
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

/// Unified GenerateRequest that works with all backends
#[derive(Clone)]
pub enum ProtoGenerateRequest {
    Sglang(Box<sglang::GenerateRequest>),
    Vllm(Box<vllm::GenerateRequest>),
    Trtllm(Box<trtllm::GenerateRequest>),
    Mlx(Box<mlx::GenerateRequest>),
    TokenSpeed(Box<tokenspeed::GenerateRequest>),
}

pub(crate) use smg_grpc_client::media_identity::GRID_KEYS as VLLM_MROPE_GRID_KEYS;

/// A JSON answer's constraint as the worker of an attempt takes it: the table's
/// structural tag, or the request's own schema where the table gives that
/// worker none (`regular::symphony::worker_constraint`); across attempts the
/// one stands in for the other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnswerConstraint {
    StructuralTag(String),
    JsonSchema(String),
}

impl ProtoGenerateRequest {
    /// Append stop token ids to the request's sampling params (TRT-LLM keeps
    /// them on the request itself). Requests without sampling params are left
    /// unchanged, matching the per-engine injection this replaces.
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

    /// Takes the string `stop`s off the request, on every engine's message
    /// (MLX's carries none), and hands them back: the router alone matches
    /// them where they rest between two tokens of the output
    /// (`StopSequenceDecoder::rest_string_stops_between`). Stop token ids stay.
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

    /// Get SGLang variant (panics if not SGLang)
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

    /// Check if this is vLLM
    pub fn is_vllm(&self) -> bool {
        matches!(self, Self::Vllm(_))
    }

    /// The runtime whose message type this request is.
    pub fn runtime_type(&self) -> RuntimeType {
        match self {
            Self::Sglang(_) => RuntimeType::Sglang,
            Self::Vllm(_) => RuntimeType::Vllm,
            Self::Trtllm(_) => RuntimeType::Trtllm,
            Self::Mlx(_) => RuntimeType::Mlx,
            Self::TokenSpeed(_) => RuntimeType::TokenSpeed,
        }
    }

    /// Sanitize sampling params for the prefill-only side (vLLM PD mode).
    /// max_tokens=1 computes KV without generating; min_tokens is cleared so the
    /// engine accepts it; n=1 so the prefill returns a single kv_transfer_params dict.
    /// Stop criteria are cleared and EOS ignored so the side always finishes
    /// length-capped — vLLM < 0.20 returns the NIXL handoff only for that status.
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

    /// Set stream mode on the request.
    pub fn set_stream(&mut self, stream: bool) {
        match self {
            Self::Vllm(req) => req.stream = stream,
            Self::Sglang(req) => req.stream = stream,
            Self::Trtllm(req) => req.streaming = stream,
            Self::Mlx(req) => req.stream = stream,
            Self::TokenSpeed(req) => req.stream = stream,
        }
    }

    /// Whether the engine streams this request's responses as it produces
    /// them, or answers once at the end.
    pub fn stream(&self) -> bool {
        match self {
            Self::Vllm(req) => req.stream,
            Self::Sglang(req) => req.stream,
            Self::Trtllm(req) => req.streaming,
            Self::Mlx(req) => req.stream,
            Self::TokenSpeed(req) => req.stream,
        }
    }

    /// Serialized wire size, by prost's read of every field: the reference
    /// of [`Self::counted_wire_len`], which the release metric reads.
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

    /// [`Self::wire_len`] to the byte, for the release metric, at a count of
    /// the prompt ids in place of prost's walk of them ([`counted_len`]): the
    /// ids leave the request for the read of its other fields and are back
    /// in it on return.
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

    /// [`Self::clone_without_mm_pixels`] that also leaves the media
    /// references out: for a side that never sends them, whose references
    /// another side's answer replaces before it goes out. They are detached
    /// for the clone and reattached to `self`, so they are not copied (an
    /// inline `data:` URL's bytes included). A request of another engine
    /// carries no references; its clone is [`Self::clone_without_mm_pixels`].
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

    /// [`Self::clone_without_mm_pixels`] that also leaves out the prompt of
    /// a prepared SGLang request: its decode side never sends the ids or the
    /// text ([`Self::split_prepared`] clears both), so they are detached for
    /// the clone and reattached to `self`, not copied. Any other request's
    /// clone is [`Self::clone_without_mm_pixels`].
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

    /// Clone for a PD side that carries no multimodal pixels (see
    /// `clear_mm_pixel_values`), without ever duplicating them: detach,
    /// clone, reattach to `self`. vLLM keeps `mm_hashes`/placeholders and the
    /// M-RoPE grid tensors in the clone: the servicer rebuilds pixel-less
    /// mm features from them, so the decode worker computes grid-aware
    /// positions and per-image block hashes instead of treating the prompt
    /// as text (which mis-rotates every generated token on Qwen-VL models
    /// and lets different images alias in the decode prefix cache).
    pub fn clone_without_mm_pixels(&mut self) -> Self {
        match self {
            Self::Sglang(req) => {
                // A reference request still has unexpanded anchors. Decode
                // must run the same processor to obtain the same prompt
                // length and positions before receiving Prefill's KV.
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

    /// Clone for a PD decode side on a language-model-only decode worker (no
    /// vision encoder, encoder-cache budget 0 — the production vLLM P/D
    /// shape). The prefill-expanded `input_ids` and the KV handoff stay, but
    /// every multimodal payload beyond the content hashes goes: pixels,
    /// placeholders, grid tensors and media references. The decode engine
    /// then sees a pure-text TokensPrompt and never touches its (zero-budget)
    /// encoder cache, as the language-model-only P/D contract requires; the kept hashes ride
    /// into `cache_salt` servicer-side so different images cannot alias in
    /// the decode prefix cache. Non-vLLM backends have no language-model-only
    /// mode, so they take the pixel-stripping clone.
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

    /// Whether any vLLM multimodal batch carries M-RoPE grid tensors. The
    /// decode side of a grid-dependent model (Qwen-VL family) derives its
    /// positions from them, so they cannot be stripped for a
    /// language-model-only decode worker.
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

    /// Drop raw multimodal encoder tensors while keeping item metadata.
    ///
    /// Used by the EPD prefill side: multimodal embeddings arrive from encode workers,
    /// but prefill still needs placeholders/model-specific metadata to slot them.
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

    /// Get request ID
    pub fn request_id(&self) -> &str {
        match self {
            Self::Sglang(req) => &req.request_id,
            Self::Vllm(req) => &req.request_id,
            Self::Trtllm(req) => &req.request_id,
            Self::Mlx(req) => &req.request_id,
            Self::TokenSpeed(req) => &req.request_id,
        }
    }

    /// Set request ID (retry attempts re-mint per-execution engine ids on
    /// the retained plan).
    pub fn set_request_id(&mut self, request_id: String) {
        match self {
            Self::Sglang(req) => req.request_id = request_id,
            Self::Vllm(req) => req.request_id = request_id,
            Self::Trtllm(req) => req.request_id = request_id,
            Self::Mlx(req) => req.request_id = request_id,
            Self::TokenSpeed(req) => req.request_id = request_id,
        }
    }

    /// Set KV transfer parameters for Mooncake PD disaggregation (vLLM only).
    /// These parameters tell the decode worker where to fetch KV cache from the prefill worker.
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

    /// Set the request's cache salt and extra key. A wire without a field
    /// leaves it out. Worker selection sends a request with a field only to a
    /// worker whose label lists it and whose wire carries it
    /// ([`Self::cache_partition_fields`]). The LoRA adapter does not change here.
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

    /// The cache partition fields that [`Self::set_cache_partition`] writes on
    /// the wire of `runtime`. A runtime without a gRPC wire has none.
    pub fn cache_partition_fields(runtime: RuntimeType) -> &'static [&'static str] {
        match runtime {
            RuntimeType::Vllm => &["cache_salt"],
            RuntimeType::Sglang => &["cache_salt", "extra_key"],
            RuntimeType::Trtllm
            | RuntimeType::Mlx
            | RuntimeType::TokenSpeed
            | RuntimeType::Unspecified
            | RuntimeType::Generic
            | RuntimeType::External => &[],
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

    /// The prompt's token ids: the tokenized input's (empty for a text
    /// input, which the engine tokenizes itself). A retry's re-selection
    /// routes by them, so the routing snapshot keeps no copy.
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

    /// Prompt tokens the engine has to prefill for this request: the
    /// tokenized input's length (zero for a text input, which the engine
    /// tokenizes itself).
    pub fn prompt_len(&self) -> usize {
        self.token_ids().len()
    }

    /// Attach media references for worker-side multimodal processing. The
    /// vLLM wire carries a reference whole, its per-item hints included; the
    /// SGLang wire carries its URL alone, so a hinted reference is refused
    /// there instead of sent with the hints dropped.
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

    /// Whether this vLLM request carries media references.
    pub fn has_vllm_media_refs(&self) -> bool {
        matches!(self, Self::Vllm(req) if req.media_refs.is_some())
    }

    /// Strip this vLLM request in place to the media content hashes it
    /// carries: no references, and each batch cut to its hashes and modality
    /// (no pixels, grids or placeholders), the side a language-model-only
    /// decode worker takes. The same cut as [`Self::clone_without_mm`]'s, on
    /// the request itself. Another engine's request carries no media
    /// identity and is left as it is.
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

    /// Replace this vLLM request's media references with the identity the
    /// prefill side produced: the expanded prompt ids and the pixel-less
    /// per-modality inputs, in the shape a router-preprocessed decode side has.
    /// Applied whole or not at all: an identity without ids, or a side whose
    /// input is not tokenized, leaves the side as it is (`false`), so it
    /// reprocesses the references rather than run an empty prompt. The
    /// identity is moved in, not copied.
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

    /// Number of parallel samples requested (1 when unset). vLLM, SGLang
    /// and TokenSpeed carry it in their sampling params; the others have no
    /// per-request sample count.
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

    /// The structural tag the request's constraint carries, when that is its
    /// constraint (TRT-LLM: a structural-tag guide; MLX: never, its builder
    /// refuses constraints).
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

    /// The JSON schema the request's constraint carries, when that is its
    /// constraint (TRT-LLM: a JSON-schema guide; MLX: never, its builder
    /// refuses constraints).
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

    /// Say whether the request's grammar starts at the first generated token
    /// whatever reasoning parser the engine runs: the gateway led it with the
    /// model's thought and its close for a worker whose grammar starts there
    /// (`SamplingParams.grammar_from_first_token` for vLLM; setting SGLang's
    /// `require_reasoning` to `require_reasoning && !first_token` so
    /// `ReasonerGrammarBackend` does not defer a first-token grammar behind its
    /// reasoning gate, while restoring `require_reasoning` when a retry moves
    /// back onto an `after_reasoning` worker). Other dialects start every
    /// grammar where their engine does.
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

    /// Whether the request says its grammar starts at the first generated
    /// token ([`Self::set_grammar_from_first_token`]); what the tests read.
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

    /// Replace the structural tag the request's constraint carries; a request
    /// whose constraint is anything else, or none, is left as it is.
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

    /// Set `tag` as the request's constraint where the request carries a
    /// structural tag or none (the tag it was built with, which a retry
    /// cleared: [`Self::clear_structural_tag`]); a request whose constraint
    /// is anything else is left as it is, like one without sampling params.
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

    /// Drop the structural tag the request's constraint carries, leaving the
    /// request unconstrained; a request whose constraint is anything else, or
    /// none, is left as it is.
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

    /// Set `constraint` as the request's constraint where the request carries
    /// a structural tag, a JSON schema or none, the forms a JSON answer's
    /// constraint takes on the attempts before ([`AnswerConstraint`]); a
    /// request whose constraint is anything else (a regex, a grammar) is left
    /// as it is, like one without sampling params.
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

    /// Offset an explicit sampling seed so fanned-out samples stay distinct
    /// yet deterministic; an unset seed stays unset (the engine then seeds
    /// each request on its own). Engines without a seed field ignore it.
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

    /// Whether the request carries multimodal inputs.
    pub fn has_mm_inputs(&self) -> bool {
        match self {
            Self::Sglang(req) => req.mm_inputs.is_some(),
            Self::Vllm(req) => req.mm_inputs.is_some() || !req.extra_mm_inputs.is_empty(),
            Self::TokenSpeed(req) => req.mm_inputs.is_some(),
            Self::Trtllm(_) | Self::Mlx(_) => false,
        }
    }

    /// Set opaque connector KV-transfer params as JSON (vLLM only).
    /// Passed verbatim to the engine (NIXL handoff, etc.).
    pub fn set_kv_transfer_params_json(&mut self, json: String) {
        match self {
            Self::Vllm(req) => req.kv_transfer_params_json = Some(json),
            Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => {
                tracing::warn!("set_kv_transfer_params_json called on non-vLLM request, ignoring");
            }
        }
    }

    /// Whether the request carries a KV handoff from the prefill worker
    /// (either the modern JSON params or the legacy typed host/port).
    pub fn has_kv_transfer_params(&self) -> bool {
        match self {
            Self::Vllm(req) => {
                req.kv_transfer_params_json.is_some() || req.kv_transfer_params.is_some()
            }
            Self::Sglang(_) | Self::Trtllm(_) | Self::Mlx(_) | Self::TokenSpeed(_) => false,
        }
    }

    /// Set encode->prefill bootstrap info for backends that receive multimodal embeddings
    /// out-of-band from encode workers.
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

    /// Clear prefill-only encode bootstrap info from the decode-side request.
    pub(crate) fn clear_encode_bootstrap_info(&mut self) {
        match self {
            Self::TokenSpeed(req) => req.encode_bootstrap_info = None,
            Self::Sglang(_) | Self::Vllm(_) | Self::Trtllm(_) | Self::Mlx(_) => {}
        }
    }

    /// Whether the prefill side's embeddings come from an encode worker: the
    /// request carries the encode rendezvous rooms the prefill worker waits
    /// on before its own forward (see [`Self::set_encode_bootstrap_info`]).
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

    /// Split one frozen prepared control into the prefill and the decode
    /// request before either RPC starts (SGLang only): each side takes its
    /// request id from the binding, the prefill side is capped at one new
    /// token with no minimum, and the decode side's prompt tokens and text
    /// are cleared. Answers the time left the control names; `None`, with
    /// nothing changed, where the prefill request carries no control or the
    /// pair is of another wire. A control that does not parse, has no binding
    /// or names no time left is refused before either request changes.
    ///
    /// Every parallel prefill and decode pair of every wire passes here: the
    /// wire test is inlined at the call and a pair of another wire pays
    /// nothing else.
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

    /// Lay the layout the prefill side exported on the decode request of a
    /// prepared attempt, with the time left before `deadline` restamped in
    /// its control (SGLang only). A layout over the manifest bound, a
    /// deadline that leaves no whole millisecond and a control that does not
    /// parse are each refused before anything is written. A request of
    /// another wire carries no prepared control: nothing is laid.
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

    /// Set the PD prefill->decode KV rendezvous params (TokenSpeed only).
    ///
    /// The gateway sends identical params to both the prefill and decode worker:
    /// the prefill hosts the Mooncake bootstrap server at (`bootstrap_host`,
    /// `bootstrap_port`) and the decode worker discovers it there, keyed by
    /// `bootstrap_room`.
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

    /// Move the PD KV bootstrap room into the residue class of `rank` modulo
    /// `ranks`, its other bits kept as minted: a TokenSpeed prefill of
    /// `ranks` engines runs a disaggregated request on the rank its room's
    /// residue names, and its decode side reads the KV from there. The room
    /// stays in `[0, i64::MAX)`. False, and nothing changed, for a request
    /// without a room (not TokenSpeed, or not disaggregated) or a rank
    /// outside `0..ranks`.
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
        // Below `i64::MAX - ranks`, so adding back up to `ranks - 1` cannot
        // overflow.
        let minted = info.bootstrap_room;
        let base = minted.rem_euclid(i64::MAX - ranks);
        info.bootstrap_room = base - base % ranks + rank;
        // The minted room was logged when it was injected; name the room that
        // is dispatched, which engines report in their KV-transfer errors.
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

/// A request's `encoded_len` to the byte without prost's walk of the prompt
/// ids, which reads one length an id: the ids are taken out, prost reads the
/// request and its prompt message without them, the ids are put back, and
/// their field is added by a count ([`packed_ids_len`]) with what the prompt
/// message's length prefix grows by. A request with no tokenized prompt is
/// prost's read as it stands. `prompt` names the request's prompt message
/// and `ids` that message's ids.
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

/// The prompt ids' field as prost writes it: nothing where there are none,
/// else its key (one byte: the field's tag is under 16 on every wire), the
/// length of the packed ids and the packed ids.
fn packed_ids_field_len(ids: &[u32]) -> usize {
    if ids.is_empty() {
        return 0;
    }
    let packed = packed_ids_len(ids);
    1 + prost::encoding::encoded_len_varint(packed as u64) + packed
}

/// The bytes `ids` take as varints, by a count in place of a length an id.
/// An id under 2^21 (every id of a vocabulary of two million) is one byte,
/// one more from 2^7 and one more from 2^14: two compares an id, which the
/// compiler runs several ids at a time. A run with a wider id in it is read
/// an id at a time, as prost reads it.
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

/// Split the prepared control `p` carries into `p` and `d`, the prefill and
/// the decode request of one SGLang pair: the body of
/// [`ProtoGenerateRequest::split_prepared`] behind its wire test.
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

/// Restamp the time left of the prepared control `decode` carries from
/// `deadline`: the decode side's budget after the wait for the prefill side's
/// layout. A deadline that leaves no whole millisecond is refused, then a
/// control that does not parse.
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
