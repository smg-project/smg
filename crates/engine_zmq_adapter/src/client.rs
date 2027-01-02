//! `ZmqEngineClient`: one connection to an engine of any [`ZmqDialect`], plus the connect entry
//! points and metadata reads.

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    error::Error as StdError,
    hash::{BuildHasher, RandomState},
    num::NonZeroUsize,
    path::Path,
    sync::{Arc, LazyLock, OnceLock},
    time::Duration,
};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use engine_zmq_client::{
    check_engine_layouts,
    codec::{add_request_capacity, tensor::encode_with_aux_frames, OpaqueValue},
    connect_handshake,
    connector::{
        Client, EngineCoreClient, EngineLoadSample, IdleAging, SglangClient, TokenSpeedClient,
        TrtllmClient,
    },
    protocol::{
        cache_hits::CacheHits,
        handshake::{EngineCoreReadyResponse, REQUEST_KIND_ENCODE},
        kv_transfer::KvTransferStats,
        sglang::{
            request::{GenerateLayout, SglangRequest},
            takes_dispatch_notices, SglangProtocol,
        },
        tokenspeed::{
            request::TokenSpeedRequestType, wire_carries_control_calls, TokenSpeedProtocol,
        },
        trtllm::TrtllmProtocol,
        vllm::{request::EngineCoreRequest, sampling::EngineCoreSamplingParams, VllmProtocol},
        EngineLoad, EngineProtocol, StepMetrics, StepTelemetry,
    },
    ConnectedEngine, EngineCount, HandshakeConfig, LoadSignal, StartupBudget,
};
use futures::StreamExt;
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::worker::{
    LoadTelemetry, RuntimeType, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerType,
};
use smg_grpc_client::{
    constraint_refused_status, sglang_managed::proto as managed, sglang_proto, tokenspeed_proto,
    trtllm_proto, vllm_proto as vllm,
};
use tokio::{sync::watch, time::Instant};
use tonic::metadata::MetadataValue;

#[cfg(unix)]
use crate::sockets::{is_leftover_handshake_socket, unlink_stale_socket};
use crate::{
    eos::EosTokenIds,
    pin_yield::PinYieldNote,
    sglang::{
        aggregate_control, cache_partition_fields_arg, constraint_ref as sglang_constraint_ref,
        control_outcome, encode_media_refs, fan_out_sglang_requests, room_residue_rank,
        scheduler_abort_status, send_answer_tag_as_schema as sglang_send_answer_tag_as_schema,
        translate_embed_request_sglang, translate_request_sglang, RankPlacement, SglangConnection,
        SglangGenerateStream, SglangProfileStart,
    },
    sglang_encode::{EncodeDispatchRequest, EncodeNotice, SglangEncodeDispatcher},
    sglang_v41_items::PerImageItems,
    sockets::{ensure_ipc_socket_dir, zmq_socket_addresses, Handshake},
    stream::{RequestDeadline, ZmqGenerateStream},
    structured_outputs::{
        refuse_unenforceable_constraint_by, ConstraintRef, StructuredOutputsBackendConfig,
        StructuredOutputsSupport,
    },
    tokenspeed::{
        constraint_ref as tokenspeed_constraint_ref, fan_out_tokenspeed_requests, loads_by_rank,
        send_answer_tag_as_schema as tokenspeed_send_answer_tag_as_schema,
        session_cache::SessionCache, translate_encode_request, translate_request_tokenspeed_for,
        EncodeRendezvous, GridTensors, TokenSpeedCacheSession, TokenSpeedConnection,
        TokenSpeedGenerateStream, TokenSpeedHandshakes,
    },
    trtllm::{
        constraint_ref as trtllm_constraint_ref, fan_out_trtllm_requests,
        send_answer_tag_as_schema as trtllm_send_answer_tag_as_schema, translate_request_trtllm,
        TrtllmGenerateStream,
    },
    vllm::{
        constraint_ref as vllm_constraint_ref, fan_out_requests, has_media, kv_transfer_params,
        now_secs, pulls_on_do_remote_prefill, ranked_candidate_count, refuse_greedy_choices,
        refuse_too_many_stop_token_ids, release_of,
        send_answer_tag_as_schema as vllm_send_answer_tag_as_schema, translate_media,
        translate_request_with_media, translated_from_processed, validate_token_ids,
        ProcessedMedia, StopIdCaps, TranslatedMedia, VllmGenerateStream, VocabBounds,
    },
};

const SUPPORTED_TASKS_TIMEOUT: Duration = Duration::from_secs(30);

/// Reported load snapshot for one connected rank; prefill work stays un-rebased for the reader.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RankLoadSample {
    pub snapshot: SchedulerLoadSnapshot,
    /// The engine's queued-token count as this observation stated it; `None` if omitted, which
    /// `snapshot.num_waiting_uncached_tokens` reads as 0.
    pub waiting_uncached_tokens: Option<u64>,
    pub received_at: std::time::Instant,
    pub kv_measured_at: Option<std::time::Instant>,
    pub kv_fresh: bool,
    pub age: Duration,
    pub measured_at: Instant,
}

/// Reported load snapshot for one rank paired with its optional queued-token count.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ObservedRankLoad {
    pub snapshot: SchedulerLoadSnapshot,
    pub waiting_uncached_tokens: Option<u64>,
}

/// Bulk per-rank load read from one routing lock acquisition.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RankLoadsSnapshot {
    pub loads: Vec<ObservedRankLoad>,
    pub sampled_at: Option<std::time::Instant>,
    pub dp_rank_count: i32,
    pub dp_rank_count_unverified: bool,
}

impl RankLoadsSnapshot {
    /// Convert into [`WorkerLoadResponse`], dropping optional queued-token presence.
    pub fn into_worker_load_response(self) -> WorkerLoadResponse {
        WorkerLoadResponse {
            sampled_at: self.sampled_at,
            dp_rank_count: self.dp_rank_count,
            dp_rank_count_unverified: self.dp_rank_count_unverified,
            loads: self.loads.into_iter().map(|row| row.snapshot).collect(),
            ..Default::default()
        }
    }
}

/// An unconfigured vLLM wire keeps the engine's `auto` (xgrammar, every kind); the other wires
/// judged nothing ahead of their engine and keep that, refusing nothing it would enforce.
pub(crate) fn default_structured_outputs_support(dialect: ZmqDialect) -> StructuredOutputsSupport {
    match dialect {
        ZmqDialect::Vllm => StructuredOutputsSupport::default(),
        ZmqDialect::TokenSpeed | ZmqDialect::Sglang | ZmqDialect::Trtllm => {
            StructuredOutputsBackendConfig::Other.into()
        }
    }
}

/// Whether an engine may run an xgrammar before 0.2.7, by the versions its release allows; a
/// version that tells nothing (a source build's) counts as current.
fn xgrammar_before_0_2_7(dialect: ZmqDialect, engines: &[ConnectedEngine]) -> bool {
    engines.iter().any(|engine| {
        let ready = &engine.ready_response;
        match dialect {
            ZmqDialect::Vllm => release_of(&ready.vllm_version).is_some_and(|it| it < (0, 31, 0)),
            ZmqDialect::Sglang => {
                SglangProtocol::read_layout(ready).generate == GenerateLayout::Before0_5_21
            }
            // Its first candidates of 1.4.0 still pin 0.1.32.
            ZmqDialect::Trtllm => {
                let version = &ready.vllm_version;
                let version = version.strip_prefix("trtllm-").unwrap_or(version);
                version.starts_with("1.4.0rc")
                    || release_of(version).is_some_and(|it| it < (1, 4, 0))
            }
            // Its one supported commit pins 0.2.9.
            ZmqDialect::TokenSpeed => false,
        }
    })
}

/// What a refused request must still release: NIXL's `do_remote_prefill` marks a PD decode side
/// whose prefill side holds blocks for it until told otherwise; `None` for every other request.
pub fn kv_transfer_rejection_params(req: &vllm::GenerateRequest) -> Option<serde_json::Value> {
    let params = kv_transfer_params(req).ok().flatten()?;
    params
        .get("do_remote_prefill")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        .then_some(params)
}

/// The engine protocol a ZMQ backend speaks, one variant for each engine the ZMQ transport has an
/// adapter for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZmqDialect {
    Vllm,
    TokenSpeed,
    Sglang,
    Trtllm,
}

impl ZmqDialect {
    /// The dialect the ZMQ lane speaks to an engine of `runtime`, or none for a runtime with no ZMQ
    /// engine adapter.
    pub fn for_runtime(runtime: RuntimeType) -> Option<Self> {
        match runtime {
            // vLLM EngineCore is the default ZMQ wire; an unspecified runtime
            // maps to it for backward compatibility (see `detect_backend`).
            RuntimeType::Vllm | RuntimeType::Unspecified => Some(Self::Vllm),
            RuntimeType::TokenSpeed => Some(Self::TokenSpeed),
            RuntimeType::Sglang => Some(Self::Sglang),
            RuntimeType::Trtllm => Some(Self::Trtllm),
            _ => None,
        }
    }

    /// Comma-separated; `None` means no field.
    pub fn cache_partition_fields(self) -> Option<&'static str> {
        match self {
            Self::Vllm => Some("cache_salt"),
            Self::Sglang => Some("cache_salt,extra_key"),
            Self::TokenSpeed | Self::Trtllm => None,
        }
    }
}

#[derive(Clone)]
pub(crate) enum ZmqBackend {
    Vllm(Arc<EngineCoreClient>),
    TokenSpeed(Arc<TokenSpeedClient>),
    Sglang(Arc<SglangClient>),
    Trtllm(Arc<TrtllmClient>),
}

impl ZmqBackend {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Vllm(_) => "vLLM",
            Self::TokenSpeed(_) => "TokenSpeed",
            Self::Sglang(_) => "SGLang",
            Self::Trtllm(_) => "TensorRT-LLM",
        }
    }
}

const OWN_REPORT_METADATA_KEY: &str = "smg-zmq-own-report";

/// Random for each process, so that no worker can send it.
static OWN_REPORT_MARK: LazyLock<u64> = LazyLock::new(|| RandomState::new().hash_one(0));

/// Marks a status whose words are this side's, not an engine's, so a log may show them.
pub(crate) fn own_report(mut status: tonic::Status) -> tonic::Status {
    let mark = MetadataValue::from(*OWN_REPORT_MARK);
    status.metadata_mut().insert(OWN_REPORT_METADATA_KEY, mark);
    status
}

pub fn is_own_report(status: &tonic::Status) -> bool {
    status
        .metadata()
        .get(OWN_REPORT_METADATA_KEY)
        .is_some_and(|mark| *mark == MetadataValue::from(*OWN_REPORT_MARK))
}

pub(crate) fn no_engine() -> tonic::Status {
    own_report(tonic::Status::unavailable("no connected ZMQ engine"))
}

fn only_on(operation: &str, backend: &str) -> tonic::Status {
    tonic::Status::unimplemented(format!("{operation} is only available on {backend}"))
}

fn wrong_wire(backend: &ZmqBackend, wire: &str, request: &str) -> tonic::Status {
    let name = backend.name();
    tonic::Status::internal(format!(
        "{name} ZMQ backend cannot serve a {wire} {request} request"
    ))
}

pub(crate) struct ZmqConnectionMeta {
    model_id: String,
    eos: EosTokenIds,
    /// Lives here rather than on the client so every clone shares the one adoption.
    tokenizer_eos: OnceLock<EosTokenIds>,
    structured_outputs: OnceLock<StructuredOutputsSupport>,
    xgrammar_before_0_2_7: bool,
    vocab_bounds: OnceLock<VocabBounds>,
    remote_kv_local_tail: OnceLock<NonZeroUsize>,
    remote_kv_charge_tail: OnceLock<Option<u64>>,
    supported_tasks: tokio::sync::OnceCell<Arc<[String]>>,
    engine_truncates_long_prompts: OnceLock<()>,
    engine_places_by_rendezvous_room: OnceLock<()>,
    engine_ranks_are_replicas: OnceLock<()>,
    pin_yield: PinYieldNote,
    request_timeout: OnceLock<Duration>,
    per_image: PerImageItems,
    ranks_take_dispatch_notices: bool,
    ranks_support_compact_managed_layout: bool,
    ranks_support_b64_envelope: bool,
    tokenspeed: TokenSpeedHandshakes,
    tokenspeed_session_cache: OnceLock<SessionCache>,
    stop_id_caps: StopIdCaps,
    load_signal: OnceLock<LoadSignal>,
    #[cfg(test)]
    engines_compared: AtomicUsize,
}

pub async fn connect_for_worker(
    base_url: &str,
    model_id: String,
    runtime: RuntimeType,
    handshake_override: Option<&str>,
    engine_count: impl Into<EngineCount>,
    startup: Duration,
    request_timeout: Option<Duration>,
) -> Result<ZmqEngineClient, String> {
    // This dialect is served only through its gRPC servicer; the direct lane has no request
    // builder, so its worker is refused at registration rather than failing every request.
    if matches!(runtime, RuntimeType::Trtllm) {
        return Err(format!(
            "runtime {runtime} is served through its gRPC servicer, not the gateway's direct \
             ZMQ lane"
        ));
    }
    // The engine cannot stop at EOS on its own (no tokenizer or model config); resolve the EOS ids
    // from the local model dir so every request carries them.
    let model_dir = Path::new(&model_id);
    let is_model_dir = tokio::fs::metadata(model_dir)
        .await
        .is_ok_and(|meta| meta.is_dir());
    let eos = if is_model_dir {
        EosTokenIds::from_model_dir(model_dir).await
    } else {
        tracing::warn!(
            "ZMQ worker model id '{model_id}' is not a local model directory; connect-time \
             EOS ids unavailable — relying on the tokenizer's EOS set, folded into stop \
             tokens at request time"
        );
        EosTokenIds::default()
    };
    let client = connect_with_eos(
        base_url,
        model_id,
        runtime,
        Handshake::registered(handshake_override),
        engine_count,
        eos,
        startup,
    )
    .await?;
    if let Some(timeout) = request_timeout {
        client.set_request_timeout(timeout);
    }
    Ok(client)
}

/// [`connect_for_worker`] with the EOS set supplied by the caller: bind the data-plane sockets
/// under `base_url`, clear stale socket files, and complete the handshake.
pub async fn connect_with_eos(
    base_url: &str,
    model_id: String,
    runtime: RuntimeType,
    handshake: Handshake<'_>,
    handshake_config: impl Into<HandshakeConfig>,
    eos: EosTokenIds,
    startup: impl Into<StartupBudget>,
) -> Result<ZmqEngineClient, String> {
    let handshake_config = handshake_config.into();
    let (handshake, input, output) = zmq_socket_addresses(base_url, handshake)?;
    ensure_ipc_socket_dir(base_url).await?;
    // ZMQ refuses to bind over an existing ipc socket file; the dir is owner-only and a live
    // gateway leaves none behind, so any socket file here is stale.
    #[cfg(unix)]
    {
        unlink_stale_socket(&input).await?;
        unlink_stale_socket(&output).await?;
        // The handshake's directory is the caller's choice and unverified: its leftover is swept
        // only where the directory and socket are this user's own and no listener answers.
        if is_leftover_handshake_socket(&handshake).await {
            unlink_stale_socket(&handshake).await?;
        }
    }
    tracing::info!(
        "Binding ZMQ client for worker {base_url} (handshake={handshake}, engines={:?})",
        handshake_config.engine_count
    );
    ZmqEngineClient::connect(
        &handshake,
        &input,
        &output,
        handshake_config,
        model_id,
        eos,
        runtime,
        startup,
    )
    .await
    .map_err(|e| format!("Failed to connect ZMQ engine: {e}"))
}

/// Model metadata as the connected engine's native proto response.
pub enum ZmqModelInfo {
    Vllm(vllm::GetModelInfoResponse),
    TokenSpeed(Box<tokenspeed_proto::GetModelInfoResponse>),
    Sglang(Box<sglang_proto::GetModelInfoResponse>),
    Trtllm(Box<trtllm_proto::GetModelInfoResponse>),
}

/// Server metadata as the connected engine's native proto response.
pub enum ZmqServerInfo {
    Vllm(Box<vllm::GetServerInfoResponse>),
    TokenSpeed(Box<tokenspeed_proto::GetServerInfoResponse>),
    Sglang(Box<sglang_proto::GetServerInfoResponse>),
    Trtllm(Box<trtllm_proto::GetServerInfoResponse>),
}

pub use engine_zmq_client::AtSend;

/// A direct ZMQ connection to one worker's engines, speaking one [`ZmqDialect`].
#[derive(Clone)]
pub struct ZmqEngineClient {
    backend: ZmqBackend,
    meta: Arc<ZmqConnectionMeta>,
}

/// Hex-encode raw protobuf bytes for older managed plugins that do not advertise `"b64"`
/// envelope support in their handshake.
fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Encode raw protobuf bytes with a `b64:` prefix so SGLang's `SamplingParams.custom_params`
/// stays within its JSON-scalar `msgspec` schema (`bool | int | float | str | null`) while
/// shrinking the wire payload from 2x hex to 1.33x base64.
fn b64_encode_prefixed(bytes: &[u8]) -> String {
    let encoded_len = bytes.len().div_ceil(3).saturating_mul(4);
    let mut out = String::with_capacity(encoded_len.saturating_add(4));
    out.push_str("b64:");
    STANDARD.encode_string(bytes, &mut out);
    out
}

/// Validated decode layout forwarded to the native SGLang scheduler without re-encoding protobuf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedDecodeInput {
    /// Unpadded prompt token ids moved onto the engine's tokenized request.
    pub unpadded_ids: Vec<u32>,
    /// Validated wire-encoded [`managed::PreparedDecodeInput`] bytes forwarded verbatim.
    pub manifest_bytes: Vec<u8>,
}

impl ManagedDecodeInput {
    /// Construct a decode input from already-validated token ids and wire-encoded manifest bytes.
    pub fn new(unpadded_ids: Vec<u32>, manifest_bytes: Vec<u8>) -> Self {
        Self {
            unpadded_ids,
            manifest_bytes,
        }
    }
}

/// The counts index `encoder_urls` as SGLang's `num_items_assigned` indexes its `encoder_urls`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManagedExternalEncode {
    pub encoder_urls: Vec<String>,
    pub image_counts: Vec<u32>,
    pub video_counts: Vec<u32>,
}

impl ManagedExternalEncode {
    /// Single-encoder assignment for the fast path (`num_encoders == 1`).
    pub fn single(endpoint: impl Into<String>, images: u32, videos: u32) -> Self {
        Self {
            encoder_urls: vec![endpoint.into()],
            image_counts: if images > 0 { vec![images] } else { Vec::new() },
            video_counts: if videos > 0 { vec![videos] } else { Vec::new() },
        }
    }

    /// Return whether at least one image or video item is assigned to external encoders.
    pub fn has_media(&self) -> bool {
        self.image_counts.iter().any(|&n| n > 0) || self.video_counts.iter().any(|&n| n > 0)
    }
}

impl ZmqEngineClient {
    /// Submit one managed SGLang request through the native plugin.
    pub async fn generate_sglang_managed(
        &self,
        req: sglang_proto::GenerateRequest,
        binding: &managed::InputBinding,
        external: Option<&ManagedExternalEncode>,
        manifest: Option<ManagedDecodeInput>,
    ) -> Result<SglangGenerateStream, tonic::Status> {
        self.generate_sglang_managed_with_trace(req, binding, external, manifest, None)
            .await
    }

    /// [`Self::generate_sglang_managed`] with the caller's W3C trace context carried in the
    /// request's trailing ZMQ metadata frame.
    pub async fn generate_sglang_managed_with_trace(
        &self,
        mut req: sglang_proto::GenerateRequest,
        binding: &managed::InputBinding,
        external: Option<&ManagedExternalEncode>,
        manifest: Option<ManagedDecodeInput>,
        trace_headers: Option<BTreeMap<String, String>>,
    ) -> Result<SglangGenerateStream, tonic::Status> {
        use prost::Message;
        let client = self.sglang_client("managed Generate")?;
        let role = if external.is_some() {
            "prefill"
        } else {
            "decode"
        };
        if client.engines().iter().any(|engine| {
            engine
                .ready_response
                .sglang_managed
                .as_ref()
                .is_none_or(|cap| {
                    cap.version != 1
                        || cap.role != role
                        || !cap.supports_layout(&binding.layout_contract)
                })
        }) {
            return Err(tonic::Status::failed_precondition(
                "native scheduler lacks matching managed plugin capability",
            ));
        }
        let manifest_bytes = if let Some(input) = manifest {
            if input.manifest_bytes.is_empty() {
                return Err(tonic::Status::invalid_argument(
                    "empty managed decode manifest",
                ));
            }
            req.tokenized
                .as_mut()
                .ok_or_else(|| tonic::Status::invalid_argument("missing managed tokenized input"))?
                .input_ids = input.unpadded_ids;
            Some(input.manifest_bytes)
        } else {
            None
        };
        if let Some(sp) = req.sampling_params.as_mut() {
            let support = self.structured_outputs_support();
            sglang_send_answer_tag_as_schema(sp, support);
            self.refuse_unenforceable_constraint(sglang_constraint_ref(sp), support)?;
        }
        let original_text = req.tokenized.as_ref().map(|t| t.original_text.clone());
        let bootstrap = binding
            .bootstrap
            .as_ref()
            .ok_or_else(|| tonic::Status::invalid_argument("missing managed bootstrap"))?;
        let bootstrap_port = i32::try_from(bootstrap.port)
            .map_err(|_| tonic::Status::invalid_argument("managed bootstrap port out of range"))?;
        let pin = req.data_parallel_rank;
        let replica_dp = self.meta.engine_ranks_are_replicas.get().is_some();
        let placement = if role == "prefill" {
            // Prefill placement follows `binding.bootstrap.room`; clear any caller pin before
            // translation so `room_residue_rank` performs the single pin-yield check.
            req.data_parallel_rank = None;
            if replica_dp {
                RankPlacement::ReplicaRoomResidue
            } else {
                RankPlacement::RoomResidue
            }
        } else {
            RankPlacement::Pin
        };
        if let Ok(room_i32) = i32::try_from(bootstrap.room) {
            req.disaggregated_params = Some(sglang_proto::DisaggregatedParams {
                bootstrap_host: bootstrap.host.clone(),
                bootstrap_port,
                bootstrap_room: room_i32,
            });
        }
        let connection = SglangConnection {
            max_model_len: self.prompt_bound()?,
            ranks: client.engines().len(),
            placement,
            yields: &self.meta.pin_yield,
            per_image: self.meta.per_image,
        };
        let mut native =
            translate_request_sglang(req, &connection).map_err(tonic::Status::invalid_argument)?;
        native.trace_headers = trace_headers.filter(|headers| !headers.is_empty());
        native.bootstrap_host = Some(bootstrap.host.clone());
        native.bootstrap_port = Some(bootstrap_port);
        native.bootstrap_room = Some(bootstrap.room);
        if role == "prefill" {
            let rank = room_residue_rank(
                bootstrap.room,
                pin,
                client.engines().len(),
                &native.rid,
                &self.meta.pin_yield,
            );
            native.routed_dp_rank = rank;
            if replica_dp {
                native.disagg_prefill_dp_rank = rank;
            }
        }
        if let Some(ext) = external {
            if ext.has_media() {
                native.input_text = original_text.filter(|text| !text.is_empty());
                if native.input_text.is_none() {
                    return Err(tonic::Status::invalid_argument(
                        "managed P requires the rendered prompt",
                    ));
                }
                if ext.encoder_urls.is_empty()
                    || ext.encoder_urls.iter().any(String::is_empty)
                    || (!ext.image_counts.is_empty()
                        && ext.image_counts.len() != ext.encoder_urls.len())
                    || (!ext.video_counts.is_empty()
                        && ext.video_counts.len() != ext.encoder_urls.len())
                {
                    return Err(tonic::Status::invalid_argument(
                        "invalid managed external encode plan",
                    ));
                }
                native.need_wait_for_mm_inputs = Some(true);
                let mut assigned = BTreeMap::new();
                if ext.image_counts.iter().any(|&n| n > 0) {
                    assigned.insert(1, ext.image_counts.clone());
                }
                if ext.video_counts.iter().any(|&n| n > 0) {
                    assigned.insert(2, ext.video_counts.clone());
                }
                native.num_items_assigned = Some(assigned);
                native.encoder_urls = Some(ext.encoder_urls.clone());
            }
        }
        let use_b64 = self.meta.ranks_support_b64_envelope;
        let encode_envelope = |bytes: &[u8]| {
            if use_b64 {
                b64_encode_prefixed(bytes)
            } else {
                hex_encode(bytes)
            }
        };
        let mut envelope = vec![
            (OpaqueValue::from("role"), OpaqueValue::from(role)),
            (
                OpaqueValue::from("binding"),
                OpaqueValue::from(encode_envelope(&binding.encode_to_vec())),
            ),
            (
                OpaqueValue::from("text_only"),
                OpaqueValue::from(external.is_some_and(|ext| !ext.has_media())),
            ),
        ];
        if let Some(manifest_bytes) = manifest_bytes {
            envelope.push((
                OpaqueValue::from("manifest"),
                OpaqueValue::from(encode_envelope(&manifest_bytes)),
            ));
        }
        let mut custom = match native.sampling_params.custom_params.take() {
            None => Vec::new(),
            Some(OpaqueValue::Map(fields)) => fields,
            _ => {
                return Err(tonic::Status::invalid_argument(
                    "custom parameters must be a map",
                ))
            }
        };
        if custom
            .iter()
            .any(|(key, _)| key.as_str() == Some("__smg_managed_epd_v1"))
        {
            return Err(tonic::Status::invalid_argument(
                "client supplied a private managed envelope",
            ));
        }
        custom.push((
            OpaqueValue::from("__smg_managed_epd_v1"),
            OpaqueValue::Map(envelope),
        ));
        native.sampling_params.custom_params = Some(OpaqueValue::Map(custom));
        let stream = client
            .submit_owned(SglangRequest::Generate(native))
            .await
            .map_err(|error| {
                let mut status = zmq_status_of(&error);
                status.set_source(Arc::new(error));
                status
            })?;
        Ok(SglangGenerateStream::new(stream, 0))
    }

    /// Managed cancellation keeps the output registration until the engine's terminal response.
    pub fn abort_sglang_managed(&self, rank: u32, rid: &str) -> Result<(), tonic::Status> {
        let client = self.sglang_client("managed Abort")?;
        let engine = client
            .engines()
            .iter()
            .find(|e| {
                e.engine_id.engine_index() == Some(rank)
                    || (rank == 0
                        && client.engines().len() == 1
                        && e.engine_id.engine_index().is_none())
            })
            .ok_or_else(|| tonic::Status::failed_precondition("managed native rank disappeared"))?;
        client
            .abort_retaining_output(&engine.engine_id, rid)
            .map_err(zmq_status)
    }

    /// Bind the frontend sockets and complete the handshake with the engine(s), which must already
    /// be running and dialing `handshake_address`.
    #[expect(
        clippy::too_many_arguments,
        reason = "transport constructor: endpoints, engine count, and runtime are all irreducible connection inputs"
    )]
    pub async fn connect(
        handshake_address: &str,
        input_address: &str,
        output_address: &str,
        handshake_config: impl Into<HandshakeConfig>,
        model_id: String,
        eos: EosTokenIds,
        runtime: RuntimeType,
        startup: impl Into<StartupBudget>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        // Resolve the dialect before the handshake: no engine of an unsupported runtime ever dials
        // in, so the handshake would block for the full timeout.
        let Some(dialect) = ZmqDialect::for_runtime(runtime) else {
            return Err(format!(
                "ZMQ direct backend has no engine implementation for runtime \
                 {runtime}; only vllm, tokenspeed, sglang and trtllm are supported"
            )
            .into());
        };

        let transport = connect_handshake(
            handshake_address,
            handshake_config,
            input_address,
            output_address,
            startup,
        )
        .await?;
        // Positional request structs are checked against the field order each engine declared, so a
        // moved struct is named here instead of failing every request.
        match dialect {
            ZmqDialect::Vllm => check_engine_layouts::<VllmProtocol>(&transport)?,
            ZmqDialect::TokenSpeed => check_engine_layouts::<TokenSpeedProtocol>(&transport)?,
            ZmqDialect::Sglang => check_engine_layouts::<SglangProtocol>(&transport)?,
            ZmqDialect::Trtllm => check_engine_layouts::<TrtllmProtocol>(&transport)?,
        }
        let per_image = match dialect {
            ZmqDialect::Sglang => PerImageItems::declared(&transport.engines),
            ZmqDialect::Vllm | ZmqDialect::TokenSpeed | ZmqDialect::Trtllm => {
                PerImageItems::default()
            }
        };
        let ranks_take_dispatch_notices = transport
            .engines
            .iter()
            .all(|engine| takes_dispatch_notices(&engine.ready_response));
        let ranks_support_compact_managed_layout = !transport.engines.is_empty()
            && transport.engines.iter().all(|engine| {
                engine
                    .ready_response
                    .sglang_managed
                    .as_ref()
                    .is_some_and(|cap| {
                        cap.supports_layout(smg_grpc_client::sglang_managed::LAYOUT_COMPACT)
                    })
            });
        let ranks_support_b64_envelope = !transport.engines.is_empty()
            && transport.engines.iter().all(|engine| {
                engine
                    .ready_response
                    .sglang_managed
                    .as_ref()
                    .is_some_and(|cap| cap.envelope.as_deref() == Some("b64"))
            });
        let tokenspeed = match dialect {
            ZmqDialect::TokenSpeed => {
                let handshakes = TokenSpeedHandshakes::declared(&transport.engines);
                if handshakes.takes_generate {
                    if let Some(engine) = transport
                        .engines
                        .iter()
                        .find(|engine| engine.engine_id.engine_index().is_none())
                    {
                        return Err(format!(
                            "TokenSpeed engine connected with non-indexed ZMQ identity {:?}; \
                             every TokenSpeed peer must use a two-byte engine index",
                            engine.engine_id
                        )
                        .into());
                    }
                }
                handshakes
            }
            ZmqDialect::Vllm | ZmqDialect::Sglang | ZmqDialect::Trtllm => {
                TokenSpeedHandshakes::declared(&[])
            }
        };
        let stop_id_caps = match dialect {
            ZmqDialect::Vllm => StopIdCaps::declared(transport.engines.iter().map(|engine| {
                (
                    engine.engine_id.engine_index(),
                    engine.ready_response.vllm_version.as_str(),
                )
            })),
            ZmqDialect::TokenSpeed | ZmqDialect::Sglang | ZmqDialect::Trtllm => {
                StopIdCaps::default()
            }
        };
        let xgrammar_before_0_2_7 = xgrammar_before_0_2_7(dialect, &transport.engines);
        let backend = match dialect {
            ZmqDialect::Vllm => ZmqBackend::Vllm(Arc::new(EngineCoreClient::new(transport))),
            ZmqDialect::TokenSpeed => ZmqBackend::TokenSpeed(Arc::new(
                TokenSpeedClient::with_load_keys(transport, tokenspeed.ranks.load_keys()),
            )),
            ZmqDialect::Sglang => ZmqBackend::Sglang(Arc::new(SglangClient::new(transport))),
            ZmqDialect::Trtllm => ZmqBackend::Trtllm(Arc::new(TrtllmClient::new(transport))),
        };
        let client = Self {
            backend,
            meta: Arc::new(ZmqConnectionMeta {
                model_id,
                eos,
                tokenizer_eos: OnceLock::new(),
                structured_outputs: OnceLock::new(),
                xgrammar_before_0_2_7,
                vocab_bounds: OnceLock::new(),
                remote_kv_local_tail: OnceLock::new(),
                remote_kv_charge_tail: OnceLock::new(),
                supported_tasks: tokio::sync::OnceCell::new(),
                engine_truncates_long_prompts: OnceLock::new(),
                engine_places_by_rendezvous_room: OnceLock::new(),
                engine_ranks_are_replicas: OnceLock::new(),
                pin_yield: PinYieldNote::default(),
                request_timeout: OnceLock::new(),
                per_image,
                ranks_take_dispatch_notices,
                ranks_support_compact_managed_layout,
                ranks_support_b64_envelope,
                tokenspeed,
                tokenspeed_session_cache: OnceLock::new(),
                stop_id_caps,
                load_signal: OnceLock::new(),
                #[cfg(test)]
                engines_compared: AtomicUsize::new(0),
            }),
        };
        let takes_prompts = client
            .engines()
            .iter()
            .any(|engine| engine.ready_response.takes_generate());
        if takes_prompts && client.context_window().is_ok_and(|window| window == 0) {
            tracing::warn!(
                "the engine reported no context window at the handshake (max_model_len 0): \
                 prompt lengths are not bounded before the engine"
            );
        }
        Ok(client)
    }

    /// Without the tokenizer's EOS an EOS finish is reported as `matched_stop = <eos id>`, so
    /// answers would depend on whether the model files are local.
    pub fn adopt_tokenizer_eos(&self, tokenizer: Option<&Arc<dyn Tokenizer>>) {
        if !self.meta.eos.is_empty() || self.meta.tokenizer_eos.get().is_some() {
            return;
        }
        let Some(ids) = tokenizer
            .map(|t| t.eos_token_ids())
            .filter(|ids| !ids.is_empty())
        else {
            return;
        };
        let _ = self.meta.tokenizer_eos.set(EosTokenIds::from_ids(ids));
    }

    /// The vLLM wire stamps this backend on each structured request, as its engine keeps the
    /// backend of its first one for life; the first call wins.
    pub fn set_structured_outputs_support(&self, support: StructuredOutputsSupport) {
        let _ = self.meta.structured_outputs.set(support);
    }

    fn structured_outputs_support(&self) -> StructuredOutputsSupport {
        self.meta
            .structured_outputs
            .get()
            .copied()
            .unwrap_or_else(|| default_structured_outputs_support(self.dialect()))
    }

    fn refuse_unenforceable_constraint(
        &self,
        constraint: Option<ConstraintRef<'_>>,
        support: StructuredOutputsSupport,
    ) -> Result<(), tonic::Status> {
        refuse_unenforceable_constraint_by(constraint, support, self.meta.xgrammar_before_0_2_7)
            .map_err(constraint_refused_status)
    }

    /// Set once: a later call changes nothing.
    pub fn set_request_timeout(&self, timeout: Duration) {
        let _ = self.meta.request_timeout.set(timeout);
    }

    /// Whether every connected scheduler rank advertised the compact v2 managed EPD layout.
    pub fn ranks_support_compact_managed_layout(&self) -> bool {
        self.meta.ranks_support_compact_managed_layout
    }

    pub fn note_engine_truncates_long_prompts(&self) {
        let _ = self.meta.engine_truncates_long_prompts.set(());
    }

    /// Set once: a request with a room goes to the room's residue rank, since the engine's KV
    /// sender fails a request that runs elsewhere.
    pub fn note_engine_places_by_rendezvous_room(&self) {
        let _ = self.meta.engine_places_by_rendezvous_room.set(());
    }

    /// From now a room-placed request names its rank to the engine, whose KV sender fails an
    /// unnamed one on every replica but the first.
    pub fn note_engine_ranks_are_replicas(&self) {
        let _ = self.meta.engine_ranks_are_replicas.set(());
    }

    fn prompt_bound(&self) -> Result<u64, tonic::Status> {
        if self.meta.engine_truncates_long_prompts.get().is_some() {
            return Ok(0);
        }
        self.context_window()
    }

    fn request_deadline(&self) -> Option<RequestDeadline> {
        self.meta
            .request_timeout
            .get()
            .map(|timeout| RequestDeadline::after(*timeout))
    }

    /// An out-of-range id reaching the engine faults the GPU; a zero `model_vocab_size` leaves the
    /// checks off, and the first call wins.
    pub fn set_vocab_size(&self, model_vocab_size: u32, tokenizer_max_token_id: Option<u32>) {
        if model_vocab_size > 0 {
            let _ = self
                .meta
                .vocab_bounds
                .set(VocabBounds::new(model_vocab_size, tokenizer_max_token_id));
        }
    }

    pub(crate) fn vocab_bounds(&self) -> Option<VocabBounds> {
        self.meta.vocab_bounds.get().copied()
    }

    pub fn stop_token_ids_capped(&self) -> bool {
        self.meta.stop_id_caps.some_rank_held()
    }

    /// Ranks at or past `local_ranks` (none when `None`) were launched elsewhere and are presumed
    /// at vLLM's default of 128, so only a lower `max` holds there; the first call wins.
    pub fn set_max_stop_token_ids(&self, max: usize, local_ranks: Option<u32>) {
        self.meta.stop_id_caps.set_max(max, local_ranks);
    }

    /// Records KV-transfer pull capability and tail for prefill accounting (uncalled: 1-token
    /// pull on `do_remote_prefill`); a zero `local_tail` leaves prompt token-id bounds unloosened.
    pub fn note_kv_transfer_config(&self, kv_connector: &str, kv_role: &str, local_tail: u32) {
        let charge = crate::vllm::may_pull_remote_prefill(kv_connector, kv_role)
            .then_some(u64::from(local_tail.max(1)));
        let _ = self.meta.remote_kv_charge_tail.set(charge);
        let Some(tail) = NonZeroUsize::new(local_tail as usize) else {
            return;
        };
        if pulls_on_do_remote_prefill(kv_connector, kv_role) {
            let _ = self.meta.remote_kv_local_tail.set(tail);
        }
    }

    pub async fn supported_tasks(&self) -> Result<Arc<[String]>, tonic::Status> {
        let client = self.vllm_client("get_supported_tasks")?;
        let engine_id = client
            .engines()
            .first()
            .map(|engine| engine.engine_id.clone())
            .ok_or_else(no_engine)?;
        self.meta
            .supported_tasks
            .get_or_try_init(|| async {
                let value = client
                    .call_utility(
                        &engine_id,
                        "get_supported_tasks",
                        Vec::new(),
                        SUPPORTED_TASKS_TIMEOUT,
                    )
                    .await
                    .map_err(utility_status)?;
                let tasks = value
                    .as_array()
                    .and_then(|tasks| {
                        tasks
                            .iter()
                            .map(OpaqueValue::as_str)
                            .collect::<Option<Vec<_>>>()
                    })
                    .ok_or_else(|| {
                        tonic::Status::internal(format!(
                            "get_supported_tasks answered {value}, not a list of task names"
                        ))
                    })?;
                Ok(tasks.into_iter().map(str::to_string).collect())
            })
            .await
            .cloned()
    }

    fn effective_eos(&self) -> &EosTokenIds {
        self.meta.tokenizer_eos.get().unwrap_or(&self.meta.eos)
    }

    /// The wire protocol chosen at connect time.
    pub fn dialect(&self) -> ZmqDialect {
        match &self.backend {
            ZmqBackend::Vllm(_) => ZmqDialect::Vllm,
            ZmqBackend::TokenSpeed(_) => ZmqDialect::TokenSpeed,
            ZmqBackend::Sglang(_) => ZmqDialect::Sglang,
            ZmqBackend::Trtllm(_) => ZmqDialect::Trtllm,
        }
    }

    /// The engine runtime behind this connection, widened to the open [`RuntimeType`] for callers
    /// that report it alongside gRPC backends.
    pub fn runtime(&self) -> RuntimeType {
        match self.dialect() {
            ZmqDialect::Vllm => RuntimeType::Vllm,
            ZmqDialect::TokenSpeed => RuntimeType::TokenSpeed,
            ZmqDialect::Sglang => RuntimeType::Sglang,
            ZmqDialect::Trtllm => RuntimeType::Trtllm,
        }
    }

    /// The engines connected on this transport, each with the facts its handshake declared.
    pub fn engines(&self) -> &[ConnectedEngine] {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.engines(),
            ZmqBackend::TokenSpeed(client) => client.engines(),
            ZmqBackend::Sglang(client) => client.engines(),
            ZmqBackend::Trtllm(client) => client.engines(),
        }
    }

    pub(crate) fn vllm_client(&self, operation: &str) -> Result<&EngineCoreClient, tonic::Status> {
        match &self.backend {
            ZmqBackend::Vllm(client) => Ok(client),
            ZmqBackend::TokenSpeed(_) | ZmqBackend::Sglang(_) | ZmqBackend::Trtllm(_) => {
                Err(only_on(operation, "a vLLM ZMQ backend"))
            }
        }
    }

    /// The SGLang scheduler client behind this connection, for what only the
    /// SGLang wire defines; `operation` names it in the refusal any other
    /// backend answers.
    pub(crate) fn sglang_client(&self, operation: &str) -> Result<&SglangClient, tonic::Status> {
        match &self.backend {
            ZmqBackend::Sglang(client) => Ok(client),
            ZmqBackend::Vllm(_) | ZmqBackend::TokenSpeed(_) | ZmqBackend::Trtllm(_) => {
                Err(only_on(operation, "an SGLang ZMQ backend"))
            }
        }
    }

    /// The first connected engine's handshake `READY` response, with the engine facts that hold for
    /// the whole connection (context length, dtype, parallel sizes, KV capacity).
    pub fn ready_response(&self) -> Option<&EngineCoreReadyResponse> {
        self.engines().first().map(|engine| &engine.ready_response)
    }

    /// The handshake `READY` response of the engine serving `dp_rank`, found by the engine index
    /// TokenSpeed's handshake rank table gives (`dp_rank` itself on the other dialects), else a
    /// unique peer declaring `dp_rank` (opaque-only on non-TokenSpeed dialects).
    pub fn ready_response_for_rank(&self, dp_rank: u32) -> Option<&EngineCoreReadyResponse> {
        let index = self.engine_index_of_rank(dp_rank);
        self.engines()
            .iter()
            .find(|engine| index.is_some() && engine.engine_id.engine_index() == index)
            .or_else(|| {
                let ts = matches!(self.backend, ZmqBackend::TokenSpeed(_));
                if ts && usize::try_from(dp_rank).ok()? >= self.meta.tokenspeed.ranks.len() {
                    return None;
                }
                let mut matches = self.engines().iter().filter(|engine| {
                    (ts || engine.engine_id.engine_index().is_none())
                        && engine.ready_response.data_parallel_rank == dp_rank
                });
                matches.next().filter(|_| matches.next().is_none())
            })
            .map(|engine| &engine.ready_response)
    }

    /// The handshake's `data_parallel_size` is not this figure: ranks launched independently each
    /// report a size of one.
    pub fn engine_count(&self) -> usize {
        self.engines().len()
    }

    /// An error naming the mismatch when a connected engine's handshake does not fit `registered`,
    /// the role its worker is registered for ([`WorkerType::Regular`] for whole requests).
    pub fn check_declared_role(&self, registered: WorkerType) -> Result<(), String> {
        for engine in self.engines() {
            let ready = &engine.ready_response;
            if registered == WorkerType::Encode && !ready.lists_request_kind(REQUEST_KIND_ENCODE) {
                return Err(format!(
                    "engine {:?} lists no encode request on its wire (request_types {:?}) but \
                     its worker is registered as an encode worker: a newer engine, or the \
                     Python servicer (--servicer-impl python), serves this worker",
                    engine.engine_id, ready.request_types,
                ));
            }
            if !ready.request_types.is_empty() && declared_worker_type(ready) != Some(registered) {
                return Err(format!(
                    "engine {:?} declared disaggregation role {} but its worker is registered \
                     as {}",
                    engine.engine_id,
                    ready
                        .disaggregation_role()
                        .unwrap_or("none (whole requests)"),
                    registered_words(registered),
                ));
            }
            if matches!(registered, WorkerType::Prefill | WorkerType::Encode)
                && ready.bootstrap_address().is_none()
            {
                return Err(format!(
                    "engine {:?} declares no bootstrap address but its worker is registered as \
                     {registered}: a {registered} worker's requests name its engine's \
                     rendezvous (bootstrap_host and bootstrap_port in the handshake), which \
                     this lane cannot take from the worker's own address; an engine that \
                     declares it serves this worker",
                    engine.engine_id,
                ));
            }
        }
        Ok(())
    }

    fn context_window(&self) -> Result<u64, tonic::Status> {
        self.engines()
            .first()
            .map(|engine| engine.ready_response.max_model_len)
            .ok_or_else(no_engine)
    }

    /// The sorted, deduplicated cache-trace epochs of all connected engines; empty when any engine
    /// declared none.
    pub fn cache_trace_epochs(&self) -> Vec<String> {
        let engines = self.engines();
        if engines
            .iter()
            .any(|engine| engine.ready_response.cache_trace_epochs.is_empty())
        {
            return Vec::new();
        }
        let mut epochs: Vec<String> = engines
            .iter()
            .flat_map(|engine| engine.ready_response.cache_trace_epochs.iter().cloned())
            .collect();
        epochs.sort_unstable();
        epochs.dedup();
        epochs
    }

    /// The peer endpoint of each rank, in the order dispatch numbers the ranks, and the cache identity
    /// they share; `None` unless every engine declared an endpoint and all of them one identity.
    pub fn peer_prefix(&self) -> Option<(Vec<String>, String)> {
        let numbered = self.engines().iter().map(|engine| {
            let rank = self.rank_of_engine(engine.engine_id.engine_index()?)?;
            Some((rank, &engine.ready_response))
        });
        let mut ranks = numbered.collect::<Option<Vec<_>>>()?;
        ranks.sort_unstable_by_key(|&(rank, _)| rank);
        let identity = ranks
            .first()?
            .1
            .peer_prefix_identity
            .as_ref()
            .filter(|id| !id.is_empty())?;
        let endpoints = ranks
            .iter()
            .map(|(_, ready)| {
                (ready.peer_prefix_identity.as_ref() == Some(identity)).then(|| {
                    ready
                        .peer_prefix_endpoint
                        .as_ref()
                        .filter(|ep| !ep.is_empty())
                        .cloned()
                })?
            })
            .collect::<Option<_>>()?;
        Some((endpoints, identity.clone()))
    }

    /// [`Self::generate_vllm`] with one unmerged stream per choice of the `n > 1` fan-out, each
    /// tagged with its proto `index`, so a caller can end one choice without the others.
    pub async fn generate_vllm_streams(
        &self,
        req: vllm::GenerateRequest,
    ) -> Result<Vec<VllmGenerateStream>, tonic::Status> {
        self.generate_vllm_streams_with_media(req, None, None).await
    }

    /// [`Self::generate_vllm_streams`] with `trace_headers`, and with `processed` media attached in
    /// place of the request's own multimodal batches, which must then be empty.
    pub async fn generate_vllm_streams_with_media(
        &self,
        req: vllm::GenerateRequest,
        processed: Option<ProcessedMedia>,
        trace_headers: Option<BTreeMap<String, String>>,
    ) -> Result<Vec<VllmGenerateStream>, tonic::Status> {
        let at_send = &mut || ();
        self.vllm_streams(req, processed, trace_headers, at_send)
            .await
    }

    async fn vllm_streams(
        &self,
        mut req: vllm::GenerateRequest,
        processed: Option<ProcessedMedia>,
        trace_headers: Option<BTreeMap<String, String>>,
        at_send: AtSend<'_>,
    ) -> Result<Vec<VllmGenerateStream>, tonic::Status> {
        let ZmqBackend::Vllm(client) = &self.backend else {
            return Err(wrong_wire(&self.backend, "vLLM", "generate"));
        };
        // EngineCore needs a concrete `max_tokens`; vLLM's frontend, which this path bypasses,
        // defaults it to `max_model_len - prompt_len`.
        let (max_model_len, model_dtype) = client
            .engines()
            .first()
            .map(|e| (e.ready_response.max_model_len, e.ready_response.dtype))
            .ok_or_else(no_engine)?;
        // Media is translated once for all choices (an SHM payload is read and unlinked a single
        // time) and off the runtime, so large reads and casts do not hold a worker thread.
        let mut media = if let Some(processed) = processed {
            if processed.is_batches() {
                let (returned, media) = tokio::task::spawn_blocking(move || {
                    let media = translated_from_processed(&req, processed, model_dtype);
                    (req, media)
                })
                .await
                .map_err(|error| {
                    tonic::Status::internal(format!("multimodal translation failed: {error}"))
                })?;
                req = returned;
                media.map_err(tonic::Status::invalid_argument)?
            } else {
                translated_from_processed(&req, processed, model_dtype)
                    .map_err(tonic::Status::invalid_argument)?
            }
        } else if has_media(&req) {
            let (returned, media) = tokio::task::spawn_blocking(move || {
                let media = translate_media(&mut req, model_dtype);
                (req, media)
            })
            .await
            .map_err(|error| {
                tonic::Status::internal(format!("multimodal translation failed: {error}"))
            })?;
            req = returned;
            media.map_err(tonic::Status::invalid_argument)?
        } else {
            TranslatedMedia::default()
        };
        let support = self.structured_outputs_support();
        // On the request's own `n`: every sub below carries `n = 1`.
        if let Some(sp) = req.sampling_params.as_mut() {
            vllm_send_answer_tag_as_schema(sp, support);
            refuse_greedy_choices(sp).map_err(tonic::Status::invalid_argument)?;
            self.refuse_unenforceable_constraint(vllm_constraint_ref(sp), support)?;
        }
        // After the media translation: an SHM payload must be read (and so unlinked) even when the
        // request is then refused, and the translation says which positions the media fills.
        let embed_positions = std::mem::take(&mut media.embed_positions);
        let remote_prefill = crate::vllm::consumes_remote_prefill(&req);
        let handoff_tail = self.meta.remote_kv_local_tail.get().copied();
        let bounds = self.vocab_bounds();
        if let Some(bounds) = bounds {
            validate_token_ids(&req, &embed_positions, bounds, handoff_tail, remote_prefill)
                .map_err(tonic::Status::invalid_argument)?;
        }
        drop(embed_positions);
        // Past-vocabulary EOS ids are dropped: they ride `_all_stop_token_ids` even under
        // `ignore_eos`, where they would index the logits.
        let eos = match bounds {
            Some(bounds) => self.effective_eos().within_vocab(bounds.model),
            None => Cow::Borrowed(self.effective_eos()),
        };
        let tail = self.meta.remote_kv_charge_tail.get().copied();
        let pull_tail = tail.unwrap_or(Some(1)).filter(|_| remote_prefill);
        let share_prefix = req
            .sampling_params
            .as_ref()
            .is_none_or(|sp| sp.prompt_logprobs.is_none());
        let multi_engine = client.engines().len() > 1;
        let mut sibling_rank = None;
        let mut charged_engines = Vec::new();
        let subs = fan_out_requests(req);
        let last = subs.len().saturating_sub(1);
        let mut media = Some(media);
        let mut streams = Vec::new();
        for (index, sub) in subs.enumerate() {
            let sub_media = if index == last {
                media.take()
            } else {
                media.clone()
            }
            .unwrap_or_default();
            let aux_frames = sub_media.aux_frames.clone();
            let mut request =
                translate_request_with_media(sub, sub_media, max_model_len, &eos, support)
                    .map_err(tonic::Status::invalid_argument)?;
            // vLLM counts the stop ids as translated, the engine's extra EOS ids merged in; every
            // choice carries the same ids, so an over-cap request is refused on its first.
            let cap = self.meta.stop_id_caps.cap_for(request.data_parallel_rank);
            if let (Some(max), Some(sp)) = (cap, &request.sampling_params) {
                refuse_too_many_stop_token_ids(&sp.stop_token_ids, max)
                    .map_err(tonic::Status::invalid_argument)?;
            }
            request.data_parallel_rank = request.data_parallel_rank.or(sibling_rank);
            request.trace_headers.clone_from(&trace_headers);
            let sampling = request.sampling_params.as_ref();
            let top_logprobs = ranked_candidate_count(sampling.and_then(|sp| sp.logprobs));
            let prompt_top_logprobs =
                ranked_candidate_count(sampling.and_then(|sp| sp.prompt_logprobs));
            let prompt_token_ids = request.prompt_token_ids.as_deref().unwrap_or_default();
            let first_prompt_token = prompt_token_ids.first().copied();
            let prompt_tokens = u32::try_from(prompt_token_ids.len()).unwrap_or(u32::MAX);
            let len = prompt_token_ids.len() as u64;
            let prefill = |engine: &_| {
                Some(if let (0, Some(tail)) = (index, pull_tail) {
                    len.min(tail)
                } else if index > 0
                    && share_prefix
                    && (!multi_engine || charged_engines.contains(engine))
                {
                    0
                } else {
                    len
                })
            };
            // Sub-streams submitted before a mid-loop failure are dropped with
            // the error, which auto-aborts their engine-side requests.
            let stream = client
                .submit_with_prefill_tokens(request, aux_frames, prefill, &mut *at_send)
                .await
                .map_err(zmq_status)?;
            if index < last && multi_engine && share_prefix {
                sibling_rank = sibling_rank.or_else(|| stream.engine_index());
                if !charged_engines.contains(stream.engine_id()) {
                    charged_engines.push(stream.engine_id().clone());
                }
            }
            streams.push(VllmGenerateStream::new(
                stream,
                index as u32,
                top_logprobs,
                prompt_top_logprobs,
                first_prompt_token,
                prompt_tokens,
            ));
        }
        Ok(streams)
    }

    /// Failures are logged, not returned: the caller is already failing the request.
    pub async fn notify_kv_transfer_rejected(
        &self,
        request_id: &str,
        params: serde_json::Value,
        data_parallel_rank: Option<u32>,
    ) {
        let ZmqBackend::Vllm(client) = &self.backend else {
            return;
        };
        let request = EngineCoreRequest {
            request_id: request_id.to_string(),
            prompt_token_ids: Some(vec![0]),
            sampling_params: Some(EngineCoreSamplingParams {
                max_tokens: 1,
                extra_args: Some(HashMap::from([("kv_transfer_params".to_string(), params)])),
                ..EngineCoreSamplingParams::default()
            }),
            arrival_time: now_secs(),
            data_parallel_rank,
            abort_immediately: true,
            ..EngineCoreRequest::default()
        };
        if let Err(error) = client.submit(request).await {
            tracing::warn!(
                request_id,
                %error,
                "could not notify the engine of a rejected KV-transfer request"
            );
        }
    }

    /// Submit a vLLM-proto generate request to a vLLM backend and stream back vLLM-proto responses,
    /// the `n > 1` fan-out merged.
    pub async fn generate_vllm(
        &self,
        req: vllm::GenerateRequest,
    ) -> Result<ZmqGenerateStream, tonic::Status> {
        self.generate_vllm_at_send(req, &mut || ()).await
    }

    /// [`Self::generate_vllm`] for a caller told of its sends ([`AtSend`]).
    pub async fn generate_vllm_at_send(
        &self,
        req: vllm::GenerateRequest,
        at_send: AtSend<'_>,
    ) -> Result<ZmqGenerateStream, tonic::Status> {
        if !matches!(self.backend, ZmqBackend::Vllm(_)) {
            return Err(wrong_wire(&self.backend, "vLLM", "generate"));
        }
        // The deadline counts from the dispatch: before the submits.
        let deadline = self.request_deadline();
        let subs = self.vllm_streams(req, None, None, at_send).await?;
        Ok(ZmqGenerateStream::vllm(subs).with_deadline(deadline))
    }

    /// [`Self::generate_vllm`] for a TokenSpeed backend and request.
    pub async fn generate_tokenspeed(
        &self,
        req: tokenspeed_proto::GenerateRequest,
    ) -> Result<ZmqGenerateStream, tonic::Status> {
        self.generate_tokenspeed_with_session(req, None).await
    }

    /// Submit a regular TokenSpeed request with explicit session-cache ownership.
    pub async fn generate_tokenspeed_with_session(
        &self,
        req: tokenspeed_proto::GenerateRequest,
        session: Option<TokenSpeedCacheSession<'_>>,
    ) -> Result<ZmqGenerateStream, tonic::Status> {
        self.generate_tokenspeed_at_send(req, session, &mut || ())
            .await
    }

    /// [`Self::generate_tokenspeed_with_session`] for a caller told of its sends ([`AtSend`]).
    pub async fn generate_tokenspeed_at_send(
        &self,
        req: tokenspeed_proto::GenerateRequest,
        session: Option<TokenSpeedCacheSession<'_>>,
        at_send: AtSend<'_>,
    ) -> Result<ZmqGenerateStream, tonic::Status> {
        let deadline = self.request_deadline();
        let grid_tensors = self.meta.tokenspeed.grid_tensors;
        let subs = self
            .tokenspeed_streams(req, grid_tensors, session, at_send)
            .await?;
        Ok(ZmqGenerateStream::tokenspeed(subs).with_deadline(deadline))
    }

    /// [`Self::generate_vllm_streams`] for a TokenSpeed backend and request.
    pub async fn generate_tokenspeed_streams(
        &self,
        req: tokenspeed_proto::GenerateRequest,
    ) -> Result<Vec<TokenSpeedGenerateStream>, tonic::Status> {
        self.generate_tokenspeed_streams_for_model(req, self.meta.tokenspeed.grid_tensors)
            .await
    }

    /// [`Self::generate_tokenspeed_streams`] with `grid_tensors` saying how the served model reads
    /// a multimodal item's grid tensors.
    pub async fn generate_tokenspeed_streams_for_model(
        &self,
        req: tokenspeed_proto::GenerateRequest,
        grid_tensors: GridTensors,
    ) -> Result<Vec<TokenSpeedGenerateStream>, tonic::Status> {
        self.tokenspeed_streams(req, grid_tensors, None, &mut || ())
            .await
    }

    async fn tokenspeed_streams(
        &self,
        mut req: tokenspeed_proto::GenerateRequest,
        grid_tensors: GridTensors,
        session: Option<TokenSpeedCacheSession<'_>>,
        at_send: AtSend<'_>,
    ) -> Result<Vec<TokenSpeedGenerateStream>, tonic::Status> {
        let ZmqBackend::TokenSpeed(client) = &self.backend else {
            return Err(wrong_wire(&self.backend, "TokenSpeed", "generate"));
        };
        let declared = &self.meta.tokenspeed;
        if session.is_some() && !declared.can_tag_sessions {
            return Err(tonic::Status::failed_precondition(
                "TokenSpeed worker does not declare cache_session_id",
            ));
        }
        if matches!(
            session,
            Some(TokenSpeedCacheSession::DemoteIdleChildren { .. })
        ) && !self.tokenspeed_wire_carries_control_calls()
        {
            return Err(tonic::Status::failed_precondition(
                "TokenSpeed worker does not declare control calls",
            ));
        }
        if !declared.takes_generate {
            return Err(tonic::Status::failed_precondition(
                "Generate is unavailable on TokenSpeed encode workers",
            ));
        }
        // The hint is advice: unlike a cache session, one the engine does not read is left out.
        if !declared.takes_peer_holder {
            req.peer_prefix_hint = None;
        }
        if let Some(sp) = req.sampling_params.as_mut() {
            let support = self.structured_outputs_support();
            tokenspeed_send_answer_tag_as_schema(sp, support);
            self.refuse_unenforceable_constraint(tokenspeed_constraint_ref(sp), support)?;
        }
        let connection = TokenSpeedConnection {
            grid_tensors,
            max_model_len: self.prompt_bound()?,
            ranks: &declared.ranks,
            logprobs: declared.logprobs,
            yields: &self.meta.pin_yield,
        };
        let limit = req.top_logprobs_num;
        let mut streams = Vec::new();
        for (index, sub) in fan_out_tokenspeed_requests(req).enumerate() {
            let request = translate_request_tokenspeed_for(sub, &connection)
                .map_err(tonic::Status::invalid_argument)?;
            let usage = match session {
                Some(TokenSpeedCacheSession::DemoteIdleChildren { id, parent }) => {
                    let cache = self
                        .meta
                        .tokenspeed_session_cache
                        .get_or_init(Default::default);
                    Some(cache.begin(id, parent, |ids| queue_idle_children(client, ids)))
                }
                _ => None,
            };
            let stream = match session {
                Some(
                    TokenSpeedCacheSession::Tag(id)
                    | TokenSpeedCacheSession::DemoteIdleChildren { id, .. },
                ) => {
                    client
                        .submit_with_cache_session_at_send(request, id, &mut *at_send)
                        .await
                }
                None => {
                    client
                        .submit_with_aux_at_send(request, Vec::new(), &mut *at_send)
                        .await
                }
            }
            .map_err(zmq_status)?;
            streams.push(TokenSpeedGenerateStream::new(stream, index, limit, usage));
        }
        Ok(streams)
    }

    /// Send an `Encode` request to a TokenSpeed engine of this connection whose handshake lists
    /// `encode`, chosen by the room's residue when several do.
    pub async fn encode_tokenspeed(
        &self,
        req: smg_grpc_client::tokenspeed_encoder_proto::EncodeRequest,
        rendezvous: &EncodeRendezvous,
    ) -> Result<(), tonic::Status> {
        self.encode_tokenspeed_at_send(req, rendezvous, &mut || ())
            .await
    }

    /// [`Self::encode_tokenspeed`] for a caller told of its send ([`AtSend`]).
    pub async fn encode_tokenspeed_at_send(
        &self,
        req: smg_grpc_client::tokenspeed_encoder_proto::EncodeRequest,
        rendezvous: &EncodeRendezvous,
        at_send: AtSend<'_>,
    ) -> Result<(), tonic::Status> {
        let ZmqBackend::TokenSpeed(client) = &self.backend else {
            return Err(wrong_wire(&self.backend, "TokenSpeed", "encode"));
        };
        let encoders = &self.meta.tokenspeed.encoders;
        if encoders.is_empty() {
            return Err(tonic::Status::failed_precondition(
                "Encode is not served by this engine: its handshake lists no encode request on \
                 the msgpack wire (an engine before the encode role rode it); a newer engine, \
                 or the Python servicer (--servicer-impl python), serves this worker",
            ));
        }
        let request =
            translate_encode_request(req, rendezvous).map_err(tonic::Status::invalid_argument)?;
        let (payload, aux_frames) =
            encode_with_aux_frames(&request, add_request_capacity(0)).map_err(zmq_status)?;
        let residue = request.bootstrap_room.rem_euclid(encoders.len() as i64) as usize;
        client
            .send_typed_at_send(
                &encoders[residue],
                TokenSpeedRequestType::Encode.to_frame(),
                payload,
                aux_frames,
                at_send,
            )
            .await
            .map_err(zmq_status)
    }

    /// [`Self::generate_vllm`] for an SGLang backend and request.
    pub async fn generate_sglang(
        &self,
        req: sglang_proto::GenerateRequest,
    ) -> Result<ZmqGenerateStream, tonic::Status> {
        self.generate_sglang_at_send(req, &mut || ()).await
    }

    /// [`Self::generate_sglang`] for a caller told of its sends ([`AtSend`]).
    pub async fn generate_sglang_at_send(
        &self,
        req: sglang_proto::GenerateRequest,
        at_send: AtSend<'_>,
    ) -> Result<ZmqGenerateStream, tonic::Status> {
        if !req.token_ids_logprob.is_empty() {
            return Err(tonic::Status::unimplemented(
                "selected-token logprobs require the SGLang gRPC servicer",
            ));
        }
        let deadline = self.request_deadline();
        let subs = self.sglang_streams(req, None, None, None, at_send).await?;
        Ok(ZmqGenerateStream::sglang(subs).with_deadline(deadline))
    }

    /// [`Self::generate_vllm_streams`] for an SGLang backend and request.
    pub async fn generate_sglang_streams(
        &self,
        req: sglang_proto::GenerateRequest,
    ) -> Result<Vec<SglangGenerateStream>, tonic::Status> {
        self.generate_sglang_streams_with_trace(req, None).await
    }

    /// [`Self::generate_sglang_streams`] with the caller's W3C trace context `trace_headers` sent
    /// beside every choice's request, so the engine's spans join the caller's trace.
    pub async fn generate_sglang_streams_with_trace(
        &self,
        req: sglang_proto::GenerateRequest,
        trace_headers: Option<BTreeMap<String, String>>,
    ) -> Result<Vec<SglangGenerateStream>, tonic::Status> {
        self.generate_sglang_streams_dispatching(req, trace_headers, None)
            .await
    }

    /// [`Self::generate_sglang_streams_with_trace`] that first hands each choice naming media
    /// references and no preprocessed tensors to `dispatcher`, which sends it to the encoders.
    pub async fn generate_sglang_streams_dispatching(
        &self,
        req: sglang_proto::GenerateRequest,
        trace_headers: Option<BTreeMap<String, String>>,
        dispatcher: Option<&Arc<dyn SglangEncodeDispatcher>>,
    ) -> Result<Vec<SglangGenerateStream>, tonic::Status> {
        self.generate_sglang_streams_dispatching_with_mm_hasher(
            req,
            trace_headers,
            dispatcher,
            None,
        )
        .await
    }

    /// Pass `hasher` only for an engine using the SHA256 CPU identity algorithm, not its GPU hash
    /// buffer or skip-hash path.
    pub async fn generate_sglang_streams_dispatching_with_mm_hasher(
        &self,
        req: sglang_proto::GenerateRequest,
        trace_headers: Option<BTreeMap<String, String>>,
        dispatcher: Option<&Arc<dyn SglangEncodeDispatcher>>,
        hasher: Option<&crate::SglangCpuMmHasher>,
    ) -> Result<Vec<SglangGenerateStream>, tonic::Status> {
        let at_send = &mut || ();
        self.sglang_streams(req, trace_headers, dispatcher, hasher, at_send)
            .await
    }

    async fn sglang_streams(
        &self,
        mut req: sglang_proto::GenerateRequest,
        trace_headers: Option<BTreeMap<String, String>>,
        dispatcher: Option<&Arc<dyn SglangEncodeDispatcher>>,
        hasher: Option<&crate::SglangCpuMmHasher>,
        at_send: AtSend<'_>,
    ) -> Result<Vec<SglangGenerateStream>, tonic::Status> {
        let ZmqBackend::Sglang(client) = &self.backend else {
            return Err(tonic::Status::internal(
                "this ZMQ backend is not an SGLang scheduler",
            ));
        };
        // A constraint the engine's grammar backend cannot enforce is refused
        // here, before anything reaches the engine, as on every wire.
        if let Some(sp) = req.sampling_params.as_mut() {
            let support = self.structured_outputs_support();
            sglang_send_answer_tag_as_schema(sp, support);
            self.refuse_unenforceable_constraint(sglang_constraint_ref(sp), support)?;
        }
        let max_model_len = self.prompt_bound()?;
        let placement = if self.meta.engine_places_by_rendezvous_room.get().is_none() {
            RankPlacement::Pin
        } else if self.meta.engine_ranks_are_replicas.get().is_some() {
            RankPlacement::ReplicaRoomResidue
        } else {
            RankPlacement::RoomResidue
        };
        let connection = SglangConnection {
            max_model_len,
            ranks: client.engines().len(),
            placement,
            yields: &self.meta.pin_yield,
            per_image: self.meta.per_image,
        };
        let mut streams = Vec::new();
        // Fan-out clones share identical media; cache only within this request.
        let mut shared_hashes = None;
        for (index, sub) in fan_out_sglang_requests(req).enumerate() {
            let media_refs = sub.mm_inputs.as_deref().and_then(encode_media_refs);
            let mut request = translate_request_sglang(sub, &connection)
                .map_err(tonic::Status::invalid_argument)?;
            request.trace_headers.clone_from(&trace_headers);
            if let (Some(hasher), Some(mm)) = (hasher, request.mm_inputs.as_mut()) {
                hasher
                    .precompute_shared(mm, &request.rid, &mut shared_hashes)
                    .await?;
            }
            let dispatched = match (media_refs, dispatcher) {
                (None, _) => None,
                (Some(_), None) => {
                    return Err(tonic::Status::failed_precondition(
                        "multimodal payload carries media references but no preprocessed \
                         tensors, and this worker runs no encode dispatch (not a language-only \
                         worker of an encode/prefill-disaggregated deployment)",
                    ));
                }
                (Some(_), Some(_)) if !self.meta.ranks_take_dispatch_notices => {
                    return Err(tonic::Status::failed_precondition(
                        "a scheduler plugin of this worker does not declare the encode-dispatch \
                         failure notice (EncoderDispatchErrorReq): a request whose media is \
                         encoded on encoder workers needs SGLang 0.5.20 or later and a plugin \
                         that declares it",
                    ));
                }
                (Some(media), Some(dispatcher)) => {
                    if !dispatcher.transport().takes(&media) {
                        return Err(tonic::Status::invalid_argument(
                            "multimodal payload names video or audio references; the encoders' \
                             gRPC transport takes image references only (the engine's HTTP \
                             encoders take video and audio)",
                        ));
                    }
                    let notice = EncodeNotice::new(Arc::clone(client));
                    let outcome = dispatcher
                        .dispatch(EncodeDispatchRequest {
                            rid: request.rid.clone(),
                            media,
                            on_error: notice.sink(),
                        })
                        .await
                        .map_err(|error| {
                            tonic::Status::internal(format!("encode dispatch failed: {error}"))
                        })?;
                    if !outcome.need_wait_for_mm_inputs {
                        if let Some(sent) = outcome.sent {
                            sent.run().await;
                        }
                        return Err(tonic::Status::failed_precondition(
                            "no encoder is registered with this language-only worker: the \
                             request's media cannot be encoded",
                        ));
                    }
                    request.need_wait_for_mm_inputs = Some(true);
                    request.num_items_assigned = outcome.num_items_assigned;
                    request.encoder_urls = outcome.encoder_urls;
                    Some((notice, outcome.sent))
                }
            };
            let submitted = client
                .submit_with_aux_at_send(
                    SglangRequest::Generate(request),
                    Vec::new(),
                    &mut *at_send,
                )
                .await;
            if let Some((notice, sent)) = dispatched {
                // The rank first, then the dispatcher's release: a failure it reports from here on
                // finds the rank that holds the request.
                if let Ok(stream) = submitted.as_ref() {
                    if let Some(rank) = stream.engine_index() {
                        notice.sent_to(rank);
                    }
                }
                if let Some(sent) = sent {
                    sent.run().await;
                }
            }
            let stream = submitted.map_err(zmq_status)?;
            streams.push(SglangGenerateStream::new(stream, index as u32));
        }
        Ok(streams)
    }

    /// Submit an SGLang-proto embed request to an SGLang scheduler and await its pooled vector: the
    /// scheduler answers an embedding request with one finished output.
    pub async fn embed_sglang(
        &self,
        req: sglang_proto::EmbedRequest,
    ) -> Result<sglang_proto::EmbedResponse, tonic::Status> {
        let client = self.sglang_client("Embed")?;
        let request =
            translate_embed_request_sglang(req).map_err(tonic::Status::invalid_argument)?;
        let request_id = request.rid.clone();
        let mut stream = client
            .submit(SglangRequest::Embed(request))
            .await
            .map_err(zmq_status)?;
        while let Some(output) = stream.next().await {
            let output = output.map_err(zmq_status)?;
            let Some(reason) = output.finish_reason.as_deref() else {
                continue;
            };
            if reason == "abort" {
                let message = format!(
                    "the scheduler aborted the request: {}",
                    output
                        .finish_message
                        .as_deref()
                        .unwrap_or("no reason reported")
                );
                return Err(scheduler_abort_status(&output, message));
            }
            let embedding = output.embedding.unwrap_or_default();
            return Ok(sglang_proto::EmbedResponse {
                embedding_dim: u32::try_from(embedding.len()).unwrap_or(u32::MAX),
                embedding,
                prompt_tokens: output.prompt_tokens,
            });
        }
        Err(tonic::Status::internal(format!(
            "Embed request {request_id} did not produce a result"
        )))
    }

    /// Submit a `TrtllmService` generate request to the engine's shim and stream back vLLM-proto
    /// responses, the `n > 1` fan-out merged.
    pub async fn generate_trtllm(
        &self,
        req: trtllm_proto::GenerateRequest,
    ) -> Result<ZmqGenerateStream, tonic::Status> {
        let deadline = self.request_deadline();
        let subs = self.generate_trtllm_streams(req, None).await?;
        Ok(ZmqGenerateStream::trtllm(subs).with_deadline(deadline))
    }

    /// [`Self::generate_sglang_streams_with_trace`] for a TensorRT-LLM backend: one unmerged stream
    /// per choice of the `n > 1` fan-out, each tagged with its proto `sequence_index`.
    pub async fn generate_trtllm_streams(
        &self,
        mut req: trtllm_proto::GenerateRequest,
        trace_headers: Option<BTreeMap<String, String>>,
    ) -> Result<Vec<TrtllmGenerateStream>, tonic::Status> {
        let ZmqBackend::Trtllm(client) = &self.backend else {
            return Err(tonic::Status::internal(
                "this ZMQ backend is not a TensorRT-LLM engine",
            ));
        };
        let support = self.structured_outputs_support();
        trtllm_send_answer_tag_as_schema(&mut req, support);
        self.refuse_unenforceable_constraint(trtllm_constraint_ref(&req), support)?;
        let max_model_len = self.prompt_bound()?;
        let mut streams = Vec::new();
        for (index, sub) in fan_out_trtllm_requests(req).enumerate() {
            let mut request = translate_request_trtllm(sub, max_model_len)
                .map_err(tonic::Status::invalid_argument)?;
            request.trace_headers.clone_from(&trace_headers);
            let stream = client.submit(request).await.map_err(zmq_status)?;
            streams.push(TrtllmGenerateStream::new(stream, index as u32));
        }
        Ok(streams)
    }

    /// Whether the engine's wire carries control calls such as the cache flush and the profiler:
    /// always on SGLang, on TokenSpeed when every rank declared the control reply, else never.
    pub fn carries_control_calls(&self) -> bool {
        matches!(&self.backend, ZmqBackend::Sglang(_))
            || self.tokenspeed_wire_carries_control_calls()
    }

    /// Whether this is a TokenSpeed connection whose every rank declared the control reply at its
    /// handshake, so the scheduler's control calls can reach it.
    pub fn tokenspeed_wire_carries_control_calls(&self) -> bool {
        matches!(&self.backend, ZmqBackend::TokenSpeed(_))
            && self
                .engines()
                .iter()
                .all(|engine| wire_carries_control_calls(&engine.ready_response.positional_layouts))
    }

    /// Whether the shared TokenSpeed layout includes `request_timing` on a non-prefill connection.
    pub fn tokenspeed_carries_request_timing(&self) -> bool {
        self.meta.tokenspeed.carries_request_timing
    }

    async fn control_calls(
        &self,
        rpc: &str,
        method: &str,
        args: Vec<OpaqueValue>,
        wait: Duration,
        ok: &mut Option<Vec<Option<usize>>>,
    ) -> Result<Vec<(bool, String)>, tonic::Status> {
        let all = match &self.backend {
            ZmqBackend::Sglang(client) => control_on_every_rank(client, method, args, wait).await,
            ZmqBackend::TokenSpeed(client) => {
                if !self.tokenspeed_wire_carries_control_calls() {
                    return Err(tonic::Status::unimplemented(format!(
                        "{rpc} is not available through the Rust TokenSpeed servicer: the \
                         scheduler's msgpack wire carries generate and abort only (its \
                         handshake declares no control reply)"
                    )));
                }
                control_on_every_rank(client, method, args, wait).await
            }
            ZmqBackend::Vllm(_) | ZmqBackend::Trtllm(_) => {
                return Err(only_on(rpc, "an SGLang or TokenSpeed ZMQ backend"));
            }
        };
        let pairs = self.engines().iter().zip(&all);
        let hit = pairs.filter(|(_, o)| matches!(o, Ok((true, _))));
        *ok = Some(hit.map(|(e, _)| self.routing_rank_of(e)).collect());
        all.into_iter().collect()
    }

    /// Flush the scheduler's cache on every rank, at once when idle or after waiting up to a
    /// positive `timeout_s` for idle; `wait` bounds the reply.
    pub async fn flush_cache_control(
        &self,
        timeout_s: f32,
        wait: Duration,
    ) -> Result<(bool, String), tonic::Status> {
        self.flush_cache_ranks(timeout_s, wait, &mut None).await
    }

    /// [`Self::flush_cache_control`], recording confirmed DP ranks into `ok`.
    pub async fn flush_cache_ranks(
        &self,
        timeout_s: f32,
        wait: Duration,
        ok: &mut Option<Vec<Option<usize>>>,
    ) -> Result<(bool, String), tonic::Status> {
        let results = self
            .control_calls(
                "FlushCache",
                "flush_cache",
                vec![OpaqueValue::F64(f64::from(timeout_s))],
                wait,
                ok,
            )
            .await?;
        Ok(aggregate_control(&results, "Cache flushed successfully"))
    }

    /// Start the scheduler's profiler on every rank with the given options, or with `None` stop it
    /// and export the traces.
    pub async fn profile_control(
        &self,
        start: Option<SglangProfileStart>,
        wait: Duration,
    ) -> Result<(bool, String), tonic::Status> {
        let (rpc, method, args, ok_message) = match start {
            Some(start) => (
                "StartProfile",
                "start_profile",
                vec![start.into_opaque()],
                "Start profiling succeeded",
            ),
            None => (
                "StopProfile",
                "stop_profile",
                Vec::new(),
                "Stop profiling succeeded",
            ),
        };
        let mut no = None;
        let results = self.control_calls(rpc, method, args, wait, &mut no).await?;
        Ok(aggregate_control(&results, ok_message))
    }

    /// Run the TokenSpeed scheduler's control call `method` on every connected rank, with `body`,
    /// the JSON body of the engine's HTTP route of that name, as its argument.
    pub async fn rl_control_call(
        &self,
        method: &str,
        body: Option<serde_json::Value>,
        wait: Duration,
    ) -> Result<Vec<(bool, String)>, tonic::Status> {
        self.rl_control_ranks(method, body, wait, &mut None).await
    }

    /// [`Self::rl_control_call`], recording confirmed DP ranks into `ok`.
    pub async fn rl_control_ranks(
        &self,
        method: &str,
        body: Option<serde_json::Value>,
        wait: Duration,
        ok: &mut Option<Vec<Option<usize>>>,
    ) -> Result<Vec<(bool, String)>, tonic::Status> {
        if !matches!(&self.backend, ZmqBackend::TokenSpeed(_)) {
            return Err(tonic::Status::unimplemented(format!(
                "{method} is served over the engine connection by a TokenSpeed scheduler only"
            )));
        }
        if !self.tokenspeed_wire_carries_control_calls() {
            return Err(tonic::Status::unimplemented(format!(
                "{method} cannot ride this engine's connection: its handshake declares no \
                 control reply, so the msgpack wire carries generate and abort only"
            )));
        }
        let args = body.map(json_to_msgpack).into_iter().collect();
        self.control_calls(method, method, args, wait, ok).await
    }

    /// Local liveness: false once the connection observed `ENGINE_CORE_DEAD` or a transport
    /// failure.
    pub fn is_alive(&self) -> bool {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.is_alive(),
            ZmqBackend::TokenSpeed(client) => client.is_alive(),
            ZmqBackend::Sglang(client) => client.is_alive(),
            ZmqBackend::Trtllm(client) => client.is_alive(),
        }
    }

    /// Receiver that turns `true` once the underlying engine connection closes terminally.
    pub fn closed(&self) -> watch::Receiver<bool> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.closed(),
            ZmqBackend::TokenSpeed(client) => client.closed(),
            ZmqBackend::Sglang(client) => client.closed(),
            ZmqBackend::Trtllm(client) => client.closed(),
        }
    }

    /// Wait until queued stream-drop aborts are handed to the input socket or the client stops.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn flush_aborts(&self) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.flush_aborts().await,
            ZmqBackend::TokenSpeed(client) => client.flush_aborts().await,
            ZmqBackend::Sglang(client) => client.flush_aborts().await,
            ZmqBackend::Trtllm(client) => client.flush_aborts().await,
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub async fn hold_tokenspeed_input_credit(&self) -> Option<Arc<dyn Send + Sync>> {
        match &self.backend {
            ZmqBackend::TokenSpeed(c) => Some(c.hold_input_credit().await),
            _ => None,
        }
    }

    /// Health as an RPC-shaped response, derived from local liveness.
    pub fn health_check(&self) -> vllm::HealthCheckResponse {
        let alive = self.is_alive();
        vllm::HealthCheckResponse {
            healthy: alive,
            message: if alive {
                "ok".to_string()
            } else {
                "engine core dead".to_string()
            },
        }
    }

    /// `true` only when every rank reset; every rank is awaited to its answer or the shared
    /// `timeout` deadline even after a failure.
    pub async fn reset_prefix_cache(&self, timeout: Duration) -> Result<bool, tonic::Status> {
        self.reset_prefix_cache_with_hook(timeout, |_| {}).await
    }

    /// [`Self::reset_prefix_cache`] calling `on_rank_reset` with each rank's DP index once that
    /// rank confirms, even when another rank refuses or fails.
    pub async fn reset_prefix_cache_with_hook<F>(
        &self,
        timeout: Duration,
        mut on_rank_reset: F,
    ) -> Result<bool, tonic::Status>
    where
        F: FnMut(i32),
    {
        let ZmqBackend::Vllm(client) = &self.backend else {
            return Err(only_on("FlushCache", "a vLLM ZMQ backend"));
        };
        let args = vec![OpaqueValue::from(false), OpaqueValue::from(false)];
        // Unbounded callers (e.g. FlushCache) pass Duration::MAX; omit the outer
        // timer on overflow instead of panicking, matching tokio::time::timeout.
        let deadline = Instant::now().checked_add(timeout);
        let mut pending: futures::stream::FuturesUnordered<_> = client
            .engines()
            .iter()
            .map(|engine| {
                let rank_u32 = engine
                    .engine_id
                    .engine_index()
                    .unwrap_or(engine.ready_response.data_parallel_rank);
                let rank = i32::try_from(rank_u32).unwrap_or(i32::MAX);
                let call = client.call_utility(
                    &engine.engine_id,
                    "reset_prefix_cache",
                    args.clone(),
                    timeout,
                );
                async move {
                    let outcome = match deadline {
                        Some(deadline) => match tokio::time::timeout_at(deadline, call).await {
                            Ok(outcome) => outcome,
                            Err(_elapsed) => Err(engine_zmq_client::Error::UtilityTimeout {
                                method: "reset_prefix_cache".to_string(),
                                timeout,
                            }),
                        },
                        None => call.await,
                    };
                    (rank, outcome)
                }
            })
            .collect();
        let mut all_reset = true;
        let mut first_err: Option<tonic::Status> = None;
        while let Some((rank, outcome)) = pending.next().await {
            match outcome {
                Ok(result) => {
                    if result.as_bool() == Some(true) {
                        on_rank_reset(rank);
                    } else {
                        all_reset = false;
                    }
                }
                Err(error) => {
                    let status = utility_status(error);
                    tracing::warn!(
                        rank,
                        grpc_code = ?status.code(),
                        error = status.message(),
                        "vLLM rank reset_prefix_cache failed"
                    );
                    if first_err.is_none() {
                        first_err = Some(status);
                    }
                }
            }
        }
        if let Some(status) = first_err {
            return Err(status);
        }
        Ok(all_reset)
    }

    /// Start vLLM's own torch profiler on every connected rank, or when `is_start` is false stop
    /// it and export the traces.
    pub async fn profile_vllm(
        &self,
        is_start: bool,
        timeout: Duration,
    ) -> Result<(), tonic::Status> {
        let ZmqBackend::Vllm(client) = &self.backend else {
            let rpc = if is_start {
                "StartProfile"
            } else {
                "StopProfile"
            };
            return Err(only_on(rpc, "a vLLM ZMQ backend"));
        };
        let args = vec![OpaqueValue::from(is_start)];
        let calls = client
            .engines()
            .iter()
            .map(|engine| client.call_utility(&engine.engine_id, "profile", args.clone(), timeout));
        futures::future::try_join_all(calls)
            .await
            .map_err(utility_status)?;
        Ok(())
    }

    /// The latest load tail one rank sent (running, waiting, KV usage), `None` before its first
    /// batch: every dialect piggybacks it on its output batches.
    pub fn engine_load(&self, engine_index: u32) -> Option<EngineLoad> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.engine_load(engine_index),
            ZmqBackend::TokenSpeed(client) => client.engine_load(engine_index),
            ZmqBackend::Sglang(client) => client.engine_load(engine_index),
            ZmqBackend::Trtllm(client) => client.engine_load(engine_index),
        }
    }

    /// TokenSpeed resends unchanged load every second, even when idle; vLLM's idle records are
    /// synthesized in `zmq_loads::scan_vllm`, and SGLang and TRT-LLM rely on polling.
    pub fn has_load_heartbeat(&self) -> bool {
        matches!(self.backend, ZmqBackend::TokenSpeed(_))
    }

    /// Notification that native load reports changed or the connection stopped.
    pub fn load_updates(&self) -> watch::Receiver<()> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.load_updates(),
            ZmqBackend::TokenSpeed(client) => client.load_updates(),
            ZmqBackend::Sglang(client) => client.load_updates(),
            ZmqBackend::Trtllm(client) => client.load_updates(),
        }
    }

    /// The latest load engine `engine_index` reported and its receipt time, read together; `None`
    /// before its first report.
    pub fn engine_load_observation(
        &self,
        engine_index: u32,
    ) -> Option<(EngineLoad, std::time::Instant)> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.engine_load_observation(engine_index),
            ZmqBackend::TokenSpeed(client) => client.engine_load_observation(engine_index),
            ZmqBackend::Sglang(client) => client.engine_load_observation(engine_index),
            ZmqBackend::Trtllm(client) => client.engine_load_observation(engine_index),
        }
    }

    /// The (routing rank, engine index) pairs of the rank `dp_rank` pins, or of every rank when
    /// `None`.
    pub fn load_rank_indices(&self, dp_rank: Option<usize>) -> Vec<(i32, u32)> {
        if let ZmqBackend::TokenSpeed(_) = &self.backend {
            let ranks = &self.meta.tokenspeed.ranks;
            return (0..ranks.len())
                .filter(|&rank| dp_rank.is_none_or(|pin| pin == rank))
                .filter_map(|rank| {
                    Some((
                        i32::try_from(rank).ok()?,
                        ranks.index_of(u32::try_from(rank).ok()?)?,
                    ))
                })
                .collect();
        }
        self.engines()
            .iter()
            .filter_map(|engine| {
                let index = engine.engine_id.engine_index()?;
                Some((i32::try_from(index).ok()?, index))
            })
            .filter(|&(rank, _)| dp_rank.is_none_or(|pin| usize::try_from(rank) == Ok(pin)))
            .collect()
    }

    /// The engine's silence on the requests in flight on it (the ZMQ client's `output_silence`):
    /// the time since its last output of any kind, `None` while nothing is in flight.
    pub fn output_silence(&self) -> Option<Duration> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.output_silence(),
            ZmqBackend::TokenSpeed(client) => client.output_silence(),
            ZmqBackend::Sglang(client) => client.output_silence(),
            ZmqBackend::Trtllm(client) => client.output_silence(),
        }
    }

    /// When the engine last sent an output batch of any kind, `None` before the first; a dispatch
    /// never moves it.
    pub fn last_output_at(&self) -> Option<Instant> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.last_output_at(),
            ZmqBackend::TokenSpeed(client) => client.last_output_at(),
            ZmqBackend::Sglang(client) => client.last_output_at(),
            ZmqBackend::Trtllm(client) => client.last_output_at(),
        }
    }

    /// Output batches received from `dp_rank` (`0` if none or unknown).
    pub fn rank_output_generation(&self, dp_rank: u32) -> u64 {
        match (&self.backend, self.engine_index_of_rank(dp_rank)) {
            (ZmqBackend::Vllm(c), Some(i)) => c.rank_output_generation(i),
            (ZmqBackend::TokenSpeed(c), Some(i)) => c.rank_output_generation(i),
            (ZmqBackend::Sglang(c), Some(i)) => c.rank_output_generation(i),
            (ZmqBackend::Trtllm(c), Some(i)) => c.rank_output_generation(i),
            (_, None) => 0,
        }
    }

    /// When the engine last sent a scheduler output batch, `None` before the first; dispatches
    /// and control-only frames (utility replies, DP wave notices) never move it.
    pub fn last_scheduler_output_at(&self) -> Option<Instant> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.last_scheduler_output_at(),
            ZmqBackend::TokenSpeed(client) => client.last_scheduler_output_at(),
            ZmqBackend::Sglang(client) => client.last_scheduler_output_at(),
            ZmqBackend::Trtllm(client) => client.last_scheduler_output_at(),
        }
    }

    /// Whether the engine's wire has shown a scheduler step without any token, so its silence is
    /// the scheduler's own (the ZMQ client's `reports_steps`).
    pub fn reports_steps(&self) -> bool {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.reports_steps(),
            ZmqBackend::TokenSpeed(client) => client.reports_steps(),
            ZmqBackend::Sglang(client) => client.reports_steps(),
            ZmqBackend::Trtllm(client) => client.reports_steps(),
        }
    }

    /// Tell the client the engine's wire reports every scheduler step, so `reports_steps` holds
    /// from now rather than from the first stats-only step batch.
    pub fn note_reports_steps(&self) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.note_reports_steps(),
            ZmqBackend::TokenSpeed(client) => client.note_reports_steps(),
            ZmqBackend::Sglang(client) => client.note_reports_steps(),
            ZmqBackend::Trtllm(client) => client.note_reports_steps(),
        }
    }

    /// Tell the client the engine published a live KV-event batch, which ends its silence as an
    /// output of any kind does.
    pub fn note_progress(&self) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.note_progress(),
            ZmqBackend::TokenSpeed(client) => client.note_progress(),
            ZmqBackend::Sglang(client) => client.note_progress(),
            ZmqBackend::Trtllm(client) => client.note_progress(),
        }
    }

    /// Notify `signal` at every write that may move this client's load figures, so a reader can
    /// wait on it instead of polling.
    pub fn signal_loads(&self, signal: LoadSignal) {
        let signal = self.meta.load_signal.get_or_init(|| signal).clone();
        match &self.backend {
            ZmqBackend::Vllm(client) => client.signal_loads(signal),
            ZmqBackend::TokenSpeed(client) => client.signal_loads(signal),
            ZmqBackend::Sglang(client) => client.signal_loads(signal),
            ZmqBackend::Trtllm(client) => client.signal_loads(signal),
        }
    }

    /// The shared signal bumped at every write that may move this client's load figures.
    pub fn load_signal(&self) -> LoadSignal {
        self.signal_loads(LoadSignal::default());
        self.meta.load_signal.get().cloned().unwrap_or_default()
    }

    /// Prompt tokens of the in-flight requests without a first output yet (the ZMQ client's
    /// `prefill_pending_tokens`).
    pub fn prefill_pending_tokens(&self) -> u64 {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.prefill_pending_tokens(),
            ZmqBackend::TokenSpeed(client) => client.prefill_pending_tokens(),
            ZmqBackend::Sglang(client) => client.prefill_pending_tokens(),
            ZmqBackend::Trtllm(client) => client.prefill_pending_tokens(),
        }
    }

    /// Treat the engine as dead once it holds requests in flight, none pending prefill, for
    /// `timeout` since its last output.
    pub fn set_silence_death_timeout(&self, timeout: Duration) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.set_silence_death_timeout(timeout),
            ZmqBackend::TokenSpeed(client) => client.set_silence_death_timeout(timeout),
            ZmqBackend::Sglang(client) => client.set_silence_death_timeout(timeout),
            ZmqBackend::Trtllm(client) => client.set_silence_death_timeout(timeout),
        }
    }

    /// The prefill rate the silence bound allows the engine for the prompt tokens pending prefill;
    /// zero allows nothing (the ZMQ client's `set_prefill_tokens_per_sec`).
    pub fn set_prefill_tokens_per_sec(&self, tokens_per_sec: u64) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.set_prefill_tokens_per_sec(tokens_per_sec),
            ZmqBackend::TokenSpeed(client) => client.set_prefill_tokens_per_sec(tokens_per_sec),
            ZmqBackend::Sglang(client) => client.set_prefill_tokens_per_sec(tokens_per_sec),
            ZmqBackend::Trtllm(client) => client.set_prefill_tokens_per_sec(tokens_per_sec),
        }
    }

    /// Per-rank load from the scheduler stats piggybacked on output batches, numbered by engine
    /// index, in the shape of the gRPC `GetLoads` response.
    pub fn get_loads(&self) -> WorkerLoadResponse {
        self.rank_loads_by_index().into_worker_load_response()
    }

    fn rank_loads_by_index(&self) -> RankLoadsSnapshot {
        let engines = self.engines();
        let expected = self.engine_count();
        if let ZmqBackend::Vllm(c) = &self.backend {
            let row = |e: &ConnectedEngine| {
                let i = e.engine_id.engine_index()?;
                let x = c.engine_load_sample(i, IdleAging::FromLastBatch)?;
                let mut snapshot = Self::snapshot_of(i, x.load);
                Self::stamp_vllm(&mut snapshot, Some(&e.ready_response), Some(&x));
                let waiting_uncached_tokens = x.load.num_waiting_uncached_tokens;
                Some(ObservedRankLoad {
                    snapshot,
                    waiting_uncached_tokens,
                })
            };
            let loads: Vec<_> = engines.iter().filter_map(row).collect();
            let all = expected > 0 && loads.len() == expected;
            return Self::rank_loads_report(expected, all, loads);
        }
        let obs = match &self.backend {
            ZmqBackend::Vllm(c) => c.engine_load_observations(),
            ZmqBackend::TokenSpeed(c) => c.engine_load_observations(),
            ZmqBackend::Sglang(c) => c.engine_load_observations(),
            ZmqBackend::Trtllm(c) => c.engine_load_observations(),
        };
        let loads: Vec<_> = engines
            .iter()
            .filter_map(|e| self.observed_from(&obs, e.engine_id.engine_index()?))
            .collect();
        let all_covered = expected > 0 && loads.len() == expected;
        Self::rank_loads_report(expected, all_covered, loads)
    }

    /// A TokenSpeed rank is its engine's index only when the ranks dialled in at indices 0..n in
    /// rank order; the other dialects place a pin by index.
    pub fn get_loads_by_rank(&self) -> WorkerLoadResponse {
        self.rank_loads_by_rank().into_worker_load_response()
    }

    /// Per-rank load snapshots and optional queued-token counts read under one routing lock.
    pub fn rank_loads_by_rank(&self) -> RankLoadsSnapshot {
        let ZmqBackend::TokenSpeed(c) = &self.backend else {
            return self.rank_loads_by_index();
        };
        let expected = self.engine_count();
        let expected_ranks = self.meta.tokenspeed.ranks.len().max(expected);
        let observations = c.engine_load_observations();
        let loads = loads_by_rank(&self.meta.tokenspeed.ranks, |index| {
            self.observed_from(&observations, index)
        });
        let all_covered = expected > 0
            && self.meta.tokenspeed.ranks.len() == expected
            && loads.len() == expected
            && loads
                .iter()
                .enumerate()
                .all(|(rank, row)| i32::try_from(rank) == Ok(row.snapshot.dp_rank));
        Self::rank_loads_report(expected_ranks, all_covered, loads)
    }

    fn rank_loads_report(
        expected_ranks: usize,
        all_covered: bool,
        loads: Vec<ObservedRankLoad>,
    ) -> RankLoadsSnapshot {
        RankLoadsSnapshot {
            // A shared poll can only acknowledge dispatches through its oldest row.
            sampled_at: loads.iter().filter_map(|row| row.snapshot.sampled_at).min(),
            dp_rank_count: i32::try_from(expected_ranks.max(loads.len())).unwrap_or(i32::MAX),
            dp_rank_count_unverified: !all_covered,
            loads,
        }
    }

    /// The load of the connected engine at index `dp_rank`, its prefill work rebased to now; `None`
    /// when the connection is closed or no such engine has reported.
    pub fn rank_load(&self, dp_rank: u32) -> Option<SchedulerLoadSnapshot> {
        (self.is_alive() && self.has_engine(dp_rank))
            .then(|| self.relay_load(dp_rank))
            .flatten()
    }

    fn has_engine(&self, dp_rank: u32) -> bool {
        self.engines().iter().any(|engine| {
            #[cfg(test)]
            self.meta.engines_compared.fetch_add(1, Ordering::Relaxed);
            engine.engine_id.engine_index() == Some(dp_rank)
        })
    }

    fn vllm_engine(&self, dp_rank: u32) -> Option<&ConnectedEngine> {
        matches!(self.backend, ZmqBackend::Vllm(_)).then_some(())?;
        let is = |e: &&ConnectedEngine| {
            #[cfg(test)]
            self.meta.engines_compared.fetch_add(1, Ordering::Relaxed);
            e.engine_id.engine_index() == Some(dp_rank)
        };
        let (e, i) = (self.engines(), dp_rank as usize);
        e.get(i).filter(is).or_else(|| e.iter().find(is))
    }

    fn relay_load(&self, engine_index: u32) -> Option<SchedulerLoadSnapshot> {
        let (mut load, received_at) = self.observed_load(engine_index)?;
        load.rebase_prefill_work(received_at, std::time::Instant::now());
        Some(load)
    }

    /// Reported load of the engine at `dp_rank` (resolved through TokenSpeed's handshake rank table
    /// on TokenSpeed) paired with its receipt time, sample age, and measurement instant, its
    /// prefill work left as sampled for the reader to decay; `None` if closed, unknown, or cold.
    pub fn rank_load_sample_by_rank(&self, dp_rank: u32) -> Option<RankLoadSample> {
        if !self.is_alive() {
            return None;
        }
        let aging = if self.has_load_heartbeat() {
            IdleAging::FromLastBatch
        } else {
            IdleAging::ZeroWhileIdle
        };
        let vllm_ready = self.vllm_engine(dp_rank).map(|e| &e.ready_response);
        let sample = match &self.backend {
            ZmqBackend::TokenSpeed(client) => {
                client.engine_load_sample(self.engine_index_of_rank(dp_rank)?, aging)
            }
            ZmqBackend::Vllm(c) => c.engine_load_sample(vllm_ready.map(|_| dp_rank)?, aging),
            _ if !self.has_engine(dp_rank) => return None,
            ZmqBackend::Sglang(client) => client.engine_load_sample(dp_rank, aging),
            ZmqBackend::Trtllm(client) => client.engine_load_sample(dp_rank, aging),
        }?;
        let mut snapshot = Self::snapshot_of(dp_rank, sample.load);
        Self::stamp_vllm(&mut snapshot, vllm_ready, Some(&sample));
        Some(RankLoadSample {
            snapshot,
            waiting_uncached_tokens: sample.load.num_waiting_uncached_tokens,
            received_at: sample.received_at,
            kv_measured_at: sample.kv_measured_at,
            kv_fresh: sample.kv_fresh,
            age: sample.age,
            measured_at: sample.measured_at,
        })
    }

    fn engine_index_of_rank(&self, dp_rank: u32) -> Option<u32> {
        let ZmqBackend::TokenSpeed(_) = &self.backend else {
            return Some(dp_rank);
        };
        self.meta.tokenspeed.ranks.index_of(dp_rank)
    }

    /// [`Self::rank_load`] for the rank a pin reaches, resolved on TokenSpeed through the handshake
    /// rank table.
    pub fn rank_load_by_rank(&self, dp_rank: u32) -> Option<SchedulerLoadSnapshot> {
        if !self.is_alive() {
            return None;
        }
        let ZmqBackend::TokenSpeed(_) = &self.backend else {
            return self.rank_load(dp_rank);
        };
        let index = self.engine_index_of_rank(dp_rank)?;
        let mut load = self.relay_load(index)?;
        load.dp_rank = i32::try_from(dp_rank).ok()?;
        Some(load)
    }

    /// Raw engine load for `dp_rank`, resolved through TokenSpeed's handshake rank table when
    /// running on TokenSpeed and by engine index otherwise.
    pub fn engine_load_by_rank(&self, dp_rank: u32) -> Option<EngineLoad> {
        self.engine_load(self.engine_index_of_rank(dp_rank)?)
    }

    /// Handshake DP rank for `engine_index`: resolves TokenSpeed's handshake rank table when
    /// running on TokenSpeed and returns `Some(engine_index)` otherwise.
    pub fn rank_of_engine(&self, engine_index: u32) -> Option<u32> {
        let ZmqBackend::TokenSpeed(_) = &self.backend else {
            return Some(engine_index);
        };
        self.meta.tokenspeed.ranks.rank_of_index(engine_index)
    }

    /// The routing rank `e` serves: the handshake rank table's, else its declared rank when that
    /// rank resolves back to `e` itself, so a shared or shadowed declared rank stays unattributed.
    fn routing_rank_of(&self, e: &ConnectedEngine) -> Option<usize> {
        let declared = e.ready_response.data_parallel_rank;
        let idx = e.engine_id.engine_index();
        let by_index = idx.and_then(|i| self.rank_of_engine(i));
        let by_declared = || {
            let peer = self.ready_response_for_rank(declared)?;
            std::ptr::eq(peer, &e.ready_response).then_some(declared)
        };
        usize::try_from(by_index.or_else(by_declared)?).ok()
    }

    fn observed_from(
        &self,
        obs: &[(u32, EngineLoad, std::time::Instant)],
        index: u32,
    ) -> Option<ObservedRankLoad> {
        let (_, load, received_at) = obs[obs.binary_search_by_key(&index, |&(i, _, _)| i).ok()?];
        let mut snapshot = Self::snapshot_of(index, load);
        snapshot.sampled_at = self.has_load_heartbeat().then_some(received_at);
        Some(ObservedRankLoad {
            snapshot,
            waiting_uncached_tokens: load.num_waiting_uncached_tokens,
        })
    }

    /// Cold vLLM placeholder carrying the rank's READY running window and KV capacity.
    pub fn vllm_placeholder(&self, dp_rank: u32) -> SchedulerLoadSnapshot {
        let mut s = Default::default();
        Self::stamp_vllm(&mut s, self.ready_response_for_rank(dp_rank), None);
        s
    }

    fn stamp_vllm(
        s: &mut SchedulerLoadSnapshot,
        ready: Option<&EngineCoreReadyResponse>,
        sample: Option<&EngineLoadSample>,
    ) {
        let Some(r) = ready else { return };
        s.max_running_requests = i32::try_from(r.max_num_seqs).unwrap_or(i32::MAX);
        s.num_total_reqs = s.num_running_reqs.saturating_add(s.num_waiting_reqs);
        if sample.is_some_and(|x| x.kv_measured_at.is_none()) {
            (s.kv_unmeasured, s.token_usage, s.active_token_usage) = (true, 0.0, None);
            s.kept |= LoadTelemetry::USED_TOKENS;
            return;
        }
        s.token_usage = s.token_usage.clamp(0.0, 1.0);
        s.utilization = s.token_usage;
        s.max_total_num_tokens = r.kv_cache_size_tokens.unwrap_or(0).min(i32::MAX as u64) as i32;
        if s.max_total_num_tokens <= 0 {
            return;
        }
        s.num_used_tokens = (s.token_usage * f64::from(s.max_total_num_tokens)).round() as i32;
        if let Some(x) = sample.filter(|x| !x.kv_fresh) {
            if let Some(at) = x.kv_measured_at {
                let ns = x
                    .measured_at
                    .into_std()
                    .saturating_duration_since(at)
                    .as_nanos();
                s.kept |= LoadTelemetry::USED_TOKENS;
                s.kept_used_tokens_age_ms =
                    Some(u32::try_from(ns.div_ceil(1_000_000)).unwrap_or(u32::MAX));
            }
        }
    }

    fn snapshot_of(engine_index: u32, load: EngineLoad) -> SchedulerLoadSnapshot {
        SchedulerLoadSnapshot {
            dp_rank: i32::try_from(engine_index).unwrap_or(i32::MAX),
            num_running_reqs: i32::try_from(load.num_running).unwrap_or(i32::MAX),
            num_waiting_reqs: i32::try_from(load.num_waiting).unwrap_or(i32::MAX),
            token_usage: load.kv_cache_usage,
            active_token_usage: load.active_kv_usage,
            num_resident_tokens: load
                .num_resident_tokens
                .map(|n| i64::try_from(n).unwrap_or(i64::MAX)),
            num_waiting_uncached_tokens: load
                .num_waiting_uncached_tokens
                .map_or(0, |n| i32::try_from(n).unwrap_or(i32::MAX)),
            estimated_running_prefill_tokens: load.estimated_running_prefill_tokens,
            estimated_prefill_token_rate: load.estimated_prefill_token_rate,
            ..Default::default()
        }
    }

    /// The latest load engine `engine_index` reported, as a [`SchedulerLoadSnapshot`], and its
    /// receipt time; `None` before its first report.
    pub fn observed_load(
        &self,
        engine_index: u32,
    ) -> Option<(SchedulerLoadSnapshot, std::time::Instant)> {
        if matches!(self.backend, ZmqBackend::Vllm(_)) {
            return self
                .rank_load_sample_by_rank(engine_index)
                .map(|s| (s.snapshot, s.received_at));
        }
        self.engine_load_observation(engine_index)
            .map(|(load, received_at)| (Self::snapshot_of(engine_index, load), received_at))
    }

    /// Keep the KV-transfer samples the engines report from now on, for [`Self::take_kv_transfer`]
    /// ([`Client::keep_kv_transfer`]): the taker asks once; a client nobody drains keeps none.
    pub fn keep_kv_transfer(&self) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.keep_kv_transfer(),
            ZmqBackend::TokenSpeed(client) => client.keep_kv_transfer(),
            ZmqBackend::Sglang(client) => client.keep_kv_transfer(),
            ZmqBackend::Trtllm(client) => client.keep_kv_transfer(),
        }
    }

    /// The KV-transfer samples each engine's connector reported since the last call, by engine
    /// index; empty unless [`Self::keep_kv_transfer`] was called and the wire carries them.
    pub fn take_kv_transfer(&self) -> Vec<(u32, KvTransferStats)> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.take_kv_transfer(),
            ZmqBackend::TokenSpeed(client) => client.take_kv_transfer(),
            ZmqBackend::Sglang(client) => client.take_kv_transfer(),
            ZmqBackend::Trtllm(client) => client.take_kv_transfer(),
        }
    }

    /// [`Client::keep_cache_hits`].
    pub fn keep_cache_hits(&self) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.keep_cache_hits(),
            ZmqBackend::TokenSpeed(client) => client.keep_cache_hits(),
            ZmqBackend::Sglang(client) => client.keep_cache_hits(),
            ZmqBackend::Trtllm(client) => client.keep_cache_hits(),
        }
    }

    /// [`Client::take_cache_hits`]; empty on a wire that carries none.
    pub fn take_cache_hits(&self) -> Vec<(u32, CacheHits)> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.take_cache_hits(),
            ZmqBackend::TokenSpeed(client) => client.take_cache_hits(),
            ZmqBackend::Sglang(client) => client.take_cache_hits(),
            ZmqBackend::Trtllm(client) => client.take_cache_hits(),
        }
    }

    /// [`Client::take_step_metrics`]; empty unless [`Self::keep_cache_hits`] was called.
    pub fn take_step_metrics(&self) -> Vec<(u32, StepMetrics)> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.take_step_metrics(),
            _ => Vec::new(),
        }
    }

    /// [`Client::step_telemetry`].
    pub fn step_telemetry(&self, engine_index: u32) -> Option<StepTelemetry> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.step_telemetry(engine_index),
            _ => None,
        }
    }

    /// Model info derived from the handshake `EngineCoreReadyResponse` plus the
    /// configured model id (the engine does not report tokenizer/vocab metadata,
    /// so those come from worker config). Returned as the runtime's native
    /// metadata variant so the label mapping matches the gRPC path.
    pub fn model_info(&self) -> ZmqModelInfo {
        let max_context_length = self
            .engines()
            .first()
            .map(|e| e.ready_response.max_model_len)
            .unwrap_or(0);
        match &self.backend {
            ZmqBackend::Vllm(_) => ZmqModelInfo::Vllm(vllm::GetModelInfoResponse {
                model_path: self.meta.model_id.clone(),
                served_model_name: self.meta.model_id.clone(),
                tokenizer_path: self.meta.model_id.clone(),
                is_generation: true,
                max_context_length: u32::try_from(max_context_length).unwrap_or(u32::MAX),
                ..Default::default()
            }),
            ZmqBackend::TokenSpeed(_) => {
                ZmqModelInfo::TokenSpeed(Box::new(tokenspeed_proto::GetModelInfoResponse {
                    model_path: self.meta.model_id.clone(),
                    served_model_name: self.meta.model_id.clone(),
                    tokenizer_path: self.meta.model_id.clone(),
                    max_context_length: i32::try_from(max_context_length).unwrap_or(i32::MAX),
                    ..Default::default()
                }))
            }
            ZmqBackend::Sglang(_) => {
                ZmqModelInfo::Sglang(Box::new(sglang_proto::GetModelInfoResponse {
                    model_path: self.meta.model_id.clone(),
                    served_model_name: self.meta.model_id.clone(),
                    tokenizer_path: self.meta.model_id.clone(),
                    is_generation: true,
                    max_context_length: i32::try_from(max_context_length).unwrap_or(i32::MAX),
                    ..Default::default()
                }))
            }
            ZmqBackend::Trtllm(_) => {
                let max_seq_len = i32::try_from(max_context_length).unwrap_or(i32::MAX);
                ZmqModelInfo::Trtllm(Box::new(trtllm_proto::GetModelInfoResponse {
                    model_id: self.meta.model_id.clone(),
                    max_input_len: max_seq_len,
                    max_seq_len,
                    ..Default::default()
                }))
            }
        }
    }

    /// Server info derived from the handshake response, as the runtime's native
    /// metadata variant.
    pub fn server_info(&self) -> ZmqServerInfo {
        let data_parallel_size = self
            .engines()
            .first()
            .map(|e| e.ready_response.data_parallel_size)
            .unwrap_or(1);
        let ready = self.ready_response();
        let i = |n| i32::try_from(n).unwrap_or(i32::MAX);
        let dtype = || ready.map_or_else(String::new, |r| r.dtype.as_str().into());
        match &self.backend {
            ZmqBackend::Vllm(_) => ZmqServerInfo::Vllm(Box::new(vllm::GetServerInfoResponse {
                data_parallel_size: i32::try_from(data_parallel_size).unwrap_or(i32::MAX),
                server_type: "vllm".to_string(),
                block_size: ready.map_or(0, |r| i(r.block_size)),
                model_dtype: dtype(),
                multimodal_encoder_dtype: dtype(),
                max_num_seqs: ready.map_or(0, |r| i(r.max_num_seqs)),
                cache_partition_fields: ZmqDialect::Vllm
                    .cache_partition_fields()
                    .unwrap_or_default()
                    .to_string(),
                ..Default::default()
            })),
            ZmqBackend::TokenSpeed(_) => {
                ZmqServerInfo::TokenSpeed(Box::<tokenspeed_proto::GetServerInfoResponse>::default())
            }
            // The handshake carries the version (as `vllm_version`) and the KV
            // capacity. `server_args` holds only the adapter's own fact.
            ZmqBackend::Sglang(_) => {
                let ready = self.ready_response();
                ZmqServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
                    server_args: Some(prost_types::Struct {
                        fields: BTreeMap::from([cache_partition_fields_arg()]),
                    }),
                    // The plugin reports `sglang-<version>` in the shared
                    // field; the gRPC servicer reports the bare version.
                    sglang_version: ready
                        .map(|r| {
                            r.vllm_version
                                .strip_prefix("sglang-")
                                .unwrap_or(&r.vllm_version)
                                .to_string()
                        })
                        .unwrap_or_default(),
                    server_type: "zmq".to_string(),
                    max_total_num_tokens: ready
                        .and_then(|r| r.kv_cache_size_tokens)
                        .and_then(|n| i32::try_from(n).ok())
                        .unwrap_or(0),
                    ..Default::default()
                }))
            }
            ZmqBackend::Trtllm(_) => {
                let ready = self.ready_response();
                ZmqServerInfo::Trtllm(Box::new(trtllm_proto::GetServerInfoResponse {
                    version: ready
                        .map(|r| {
                            r.vllm_version
                                .strip_prefix("trtllm-")
                                .unwrap_or(&r.vllm_version)
                                .to_string()
                        })
                        .unwrap_or_default(),
                    backend: "tensorrt-llm".to_string(),
                    tensor_parallel_size: ready.map_or(1, |r| {
                        i32::try_from(r.tensor_parallel_size).unwrap_or(i32::MAX)
                    }),
                    pipeline_parallel_size: ready.map_or(1, |r| {
                        i32::try_from(r.pipeline_parallel_size).unwrap_or(i32::MAX)
                    }),
                    context_parallel_size: ready.map_or(1, |r| {
                        i32::try_from(r.decode_context_parallel_size).unwrap_or(i32::MAX)
                    }),
                    world_size: ready
                        .map_or(1, |r| i32::try_from(r.world_size).unwrap_or(i32::MAX)),
                    structural_tag_vocabulary: String::new(),
                    constrained_decoding_start: String::new(),
                }))
            }
        }
    }
}

/// Source attached to a `tonic::Status` when a ZMQ engine or its link is lost (not pushback).
#[derive(Debug, Default)]
pub struct EngineLost;

impl std::fmt::Display for EngineLost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ZMQ engine connection lost")
    }
}

impl StdError for EngineLost {}

/// Whether `status` carries a lost ZMQ engine or link error.
pub fn is_engine_lost_status(status: &tonic::Status) -> bool {
    std::iter::successors(status.source(), |&e| e.source()).any(|e| {
        e.is::<EngineLost>()
            || e.downcast_ref::<engine_zmq_client::Error>()
                .is_some_and(is_engine_lost)
    })
}

pub(crate) fn zmq_status(error: engine_zmq_client::Error) -> tonic::Status {
    zmq_status_of(&error)
}

fn zmq_status_of(error: &engine_zmq_client::Error) -> tonic::Status {
    if let engine_zmq_client::Error::Shared(inner) = error {
        return zmq_status_of(inner);
    }
    // A terminal `Shared(Decode)` is INTERNAL while a later submit on the same dead client is
    // UNAVAILABLE, on purpose: a protocol mismatch is not cured by replaying on another worker.
    if is_served_elsewhere(error) {
        let mut status = own_report(tonic::Status::unavailable(error.to_string()));
        if is_engine_lost(error) {
            status.set_source(Arc::new(EngineLost));
        }
        status
    } else {
        tonic::Status::internal(error.to_string())
    }
}

fn is_engine_lost(error: &engine_zmq_client::Error) -> bool {
    use engine_zmq_client::Error as E;
    match error {
        E::EngineCoreDead | E::Io(_) | E::Transport(_) | E::ClientClosed { .. } => true,
        E::Shared(inner) => is_engine_lost(inner),
        _ => false,
    }
}

/// A failure of the engine link says the same as a dead engine (a killed engine surfaces as `Broken
/// pipe`); INTERNAL would tell the router not to replay.
fn is_served_elsewhere(error: &engine_zmq_client::Error) -> bool {
    use engine_zmq_client::Error;
    match error {
        Error::EngineCoreDead
        | Error::Io(_)
        | Error::Transport(_)
        | Error::ClientClosed { .. }
        | Error::CancellationPending { .. }
        | Error::CancellationCapacity
        | Error::EngineInputBlocked { .. }
        | Error::EngineInputFull { .. }
        | Error::EngineInputBytesFull { .. }
        | Error::RequestStreamClosed { .. } => true,
        Error::Shared(inner) => is_served_elsewhere(inner),
        _ => false,
    }
}

async fn control_on_every_rank<P: EngineProtocol>(
    client: &Client<P>,
    method: &str,
    args: Vec<OpaqueValue>,
    wait: Duration,
) -> Vec<Result<(bool, String), tonic::Status>> {
    // Unbounded callers (e.g. FlushCache) pass Duration::MAX; omit the outer
    // timer on overflow instead of panicking, matching tokio::time::timeout.
    let deadline = Instant::now().checked_add(wait);
    let calls = client.engines().iter().map(|engine| {
        let call = client.call_utility(&engine.engine_id, method, args.clone(), wait);
        async move {
            let out = match deadline {
                Some(dl) => tokio::time::timeout_at(dl, call).await.unwrap_or_else(|_| {
                    Err(engine_zmq_client::Error::UtilityTimeout {
                        method: method.to_string(),
                        timeout: wait,
                    })
                }),
                None => call.await,
            };
            out.map(|v| control_outcome(&v)).map_err(utility_status)
        }
    });
    futures::future::join_all(calls).await
}

/// Enqueue hints on the worker's input FIFO before the parent's generation.
fn queue_idle_children(client: &TokenSpeedClient, ids: Vec<String>) {
    let count = ids.len();
    let args = [json_to_msgpack(
        serde_json::json!({ "session_ids": ids, "ended": false }),
    )];
    for engine in client.engines() {
        let reply = match client.queue_utility(
            &engine.engine_id,
            "demote_sessions",
            &args,
            Duration::from_secs(30),
        ) {
            Ok(reply) => reply,
            Err(error) => {
                tracing::warn!(count, %error, "TokenSpeed idle-child hint enqueue failed");
                continue;
            }
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "shutdown may discard the observation of an already queued cache hint"
        )]
        tokio::spawn(async move {
            match reply.await {
                Ok(value) => match control_outcome(&value) {
                    (true, message) => {
                        tracing::debug!(count, %message, "TokenSpeed idle-child hint applied");
                    }
                    (false, message) => {
                        tracing::warn!(count, %message, "TokenSpeed idle-child hint rejected");
                    }
                },
                Err(error) => {
                    tracing::warn!(count, %error, "TokenSpeed idle-child hint reply failed");
                }
            }
        });
    }
}

fn json_to_msgpack(value: serde_json::Value) -> OpaqueValue {
    match value {
        serde_json::Value::Null => OpaqueValue::Nil,
        serde_json::Value::Bool(value) => OpaqueValue::Boolean(value),
        serde_json::Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                OpaqueValue::from(value)
            } else if let Some(value) = number.as_u64() {
                OpaqueValue::from(value)
            } else {
                OpaqueValue::F64(number.as_f64().unwrap_or(f64::NAN))
            }
        }
        serde_json::Value::String(value) => OpaqueValue::from(value),
        serde_json::Value::Array(items) => {
            OpaqueValue::Array(items.into_iter().map(json_to_msgpack).collect())
        }
        serde_json::Value::Object(fields) => OpaqueValue::Map(
            fields
                .into_iter()
                .map(|(key, value)| (OpaqueValue::from(key), json_to_msgpack(value)))
                .collect(),
        ),
    }
}

fn utility_status(error: engine_zmq_client::Error) -> tonic::Status {
    match error {
        engine_zmq_client::Error::UtilityTimeout { .. } => {
            tonic::Status::deadline_exceeded(error.to_string())
        }
        engine_zmq_client::Error::UtilityUnsupported { .. } => {
            tonic::Status::unimplemented(error.to_string())
        }
        other => zmq_status(other),
    }
}

/// This is the one typed reading of the role string, and it is exact where `WorkerType`'s own
/// parser is lenient.
pub(crate) fn declared_worker_type(ready: &EngineCoreReadyResponse) -> Option<WorkerType> {
    match ready.disaggregation_role() {
        None => Some(WorkerType::Regular),
        Some("prefill") => Some(WorkerType::Prefill),
        Some("decode") => Some(WorkerType::Decode),
        Some("encode") => Some(WorkerType::Encode),
        Some(_) => None,
    }
}

fn registered_words(role: WorkerType) -> String {
    match role {
        WorkerType::Regular => "a regular worker".to_string(),
        role => role.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use std::{path::Path, sync::Arc, time::Duration};

    use engine_zmq_client::{
        mock_engine::{
            connect_to_frontend, default_ready_response, hello, EngineInbound, MockEngine,
        },
        protocol::vllm::request::UtilityCall,
        EngineId, EngineLiveness,
    };
    use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer};
    use openai_protocol::worker::RuntimeType;
    use tonic::Code;

    use super::*;
    use crate::{eos::EosTokenIds, test_support::connected_pair};

    async fn managed_decode_pair() -> (
        ZmqEngineClient,
        MockEngine,
        tempfile::TempDir,
        managed::InputBinding,
    ) {
        use engine_zmq_client::protocol::handshake::ManagedSglangHandshake;
        let mut ready = default_ready_response();
        ready.sglang_managed = Some(ManagedSglangHandshake {
            version: 1,
            role: "decode".into(),
            layout: smg_grpc_client::sglang_managed::LAYOUT.into(),
            layouts: vec![
                smg_grpc_client::sglang_managed::LAYOUT.into(),
                smg_grpc_client::sglang_managed::LAYOUT_COMPACT.into(),
            ],
            envelope: Some("b64".into()),
        });
        let (client, engine, directory) =
            crate::test_support::connected_pair_declaring(RuntimeType::Sglang, ready).await;
        let binding = managed::InputBinding {
            prefill_rid: "prefill-rid".into(),
            decode_rid: "managed-decode".into(),
            bootstrap: Some(managed::Bootstrap {
                host: "prefill".into(),
                port: 8998,
                room: 1,
            }),
            layout_contract: smg_grpc_client::sglang_managed::LAYOUT.into(),
            processor_contract: "qwen3".into(),
            model_revision: "weights".into(),
        };
        (client, engine, directory, binding)
    }

    fn managed_decode_request() -> sglang_proto::GenerateRequest {
        sglang_proto::GenerateRequest {
            request_id: "managed-decode".into(),
            tokenized: Some(sglang_proto::TokenizedInput {
                input_ids: vec![1, 2, 3],
                original_text: String::new(),
            }),
            sampling_params: Some(sglang_proto::SamplingParams {
                max_new_tokens: Some(8),
                ..Default::default()
            }),
            logprob_start_len: -1,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn managed_abort_bypasses_add_budget_and_preserves_submission_boundary() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::sglang::{output::BatchTokenIDSlimOutput, request::SglangRequestType},
        };
        use futures::StreamExt;
        let (client, mut engine, _directory, binding) = managed_decode_pair().await;
        let native = client.sglang_client("test").unwrap();
        native.set_input_byte_limit(1);
        assert!(client
            .generate_sglang_managed(managed_decode_request(), &binding, None, None)
            .await
            .is_err());
        assert!(
            tokio::time::timeout(Duration::from_millis(30), engine.recv_request())
                .await
                .is_err()
        );
        native.set_input_byte_limit(1 << 20);
        let mut stream = client
            .generate_sglang_managed(managed_decode_request(), &binding, None, None)
            .await
            .unwrap();
        let _ = engine.recv_request().await.unwrap();
        native.set_input_byte_limit(1);
        client
            .abort_sglang_managed(0, "managed-decode")
            .expect("Abort must bypass the Add byte budget");
        let abort = engine.recv_request().await.unwrap();
        assert_eq!(abort[0], SglangRequestType::Abort.to_frame());
        assert_eq!(
            decode_msgpack::<Vec<String>>(&abort[1]).unwrap(),
            vec!["managed-decode"]
        );
        let terminal = BatchTokenIDSlimOutput {
            rids: vec!["managed-decode".into()],
            output_ids: vec![vec![]],
            finished_reasons: vec!["abort".into()],
            finished_messages: vec![Some("cancelled".into())],
            finished_matched: vec![None],
            output_token_logprobs_val: vec![vec![]],
            output_token_logprobs_idx: vec![vec![]],
            prompt_tokens: vec![3],
            completion_tokens: vec![0],
            cached_tokens: vec![0],
            ..Default::default()
        };
        engine
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&terminal).unwrap())])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while stream.next().await.is_some() {}
        })
        .await
        .expect("native terminal must reach the retained observer");
        assert!(stream.native_terminal_received());
    }

    #[tokio::test]
    async fn managed_decode_forwards_raw_manifest_bytes_and_b64_envelope_without_reencoding() {
        use engine_zmq_client::{
            codec::{decode_msgpack, OpaqueValue},
            protocol::sglang::request::{SglangRequestType, TokenizedGenerateReqInput},
        };
        use prost::Message;

        let (client, mut engine, _directory, binding) = managed_decode_pair().await;
        let expected_binding_wire = binding.encode_to_vec();
        let mut seen_remainders = [false; 3];
        let mut streams = Vec::new();

        for (idx, extra_token_count) in [0usize, 1, 2, 3, 4].into_iter().enumerate() {
            let mut ids = vec![101u32, 151_655, 202];
            ids.extend((0..extra_token_count).map(|n| 1_000 + n as u32));
            let manifest = managed::PreparedDecodeInput {
                version: 1,
                binding: Some(binding.clone()),
                unpadded_ids: ids.clone(),
                padded_ids: ids.iter().map(|&id| i64::from(id)).collect(),
                image_token_id: 151_655,
                ..Default::default()
            };

            // Append a valid proto3 unknown varint field (field 120, wire type 0) so the raw
            // wire bytes differ from `manifest.encode_to_vec()`, proving zero re-encode.
            let mut raw_wire = manifest.encode_to_vec();
            raw_wire.extend_from_slice(&[0xc0, 0x07, (idx as u8) + 1]);
            assert_ne!(
                raw_wire,
                manifest.encode_to_vec(),
                "raw wire bytes must differ from canonical re-encoding"
            );
            seen_remainders[raw_wire.len() % 3] = true;

            let rid = format!("managed-decode-b64-{idx}");
            let mut req = managed_decode_request();
            req.request_id = rid;
            let stream = client
                .generate_sglang_managed(
                    req,
                    &binding,
                    None,
                    Some(ManagedDecodeInput::new(ids.clone(), raw_wire.clone())),
                )
                .await
                .expect("managed decode submission succeeds");
            streams.push(stream);

            let frame = engine.recv_request().await.unwrap();
            assert_eq!(frame[0], SglangRequestType::Add.to_frame());
            let wire: TokenizedGenerateReqInput = decode_msgpack(&frame[1]).unwrap();
            assert_eq!(
                wire.input_ids, ids,
                "unpadded_ids must replace placeholder tokenized.input_ids"
            );

            let Some(OpaqueValue::Map(custom)) = wire.sampling_params.custom_params else {
                panic!("expected custom_params map");
            };
            let Some((_, OpaqueValue::Map(envelope))) = custom
                .iter()
                .find(|(k, _)| k.as_str() == Some("__smg_managed_epd_v1"))
            else {
                panic!("expected __smg_managed_epd_v1 map");
            };

            let binding_encoded = envelope
                .iter()
                .find(|(k, _)| k.as_str() == Some("binding"))
                .and_then(|(_, v)| v.as_str())
                .expect("binding must be encoded as a b64: string");
            let binding_body = binding_encoded
                .strip_prefix("b64:")
                .expect("binding must carry b64: prefix");
            assert_eq!(
                STANDARD.decode(binding_body).expect("valid binding base64"),
                expected_binding_wire,
                "binding base64 payload must round-trip"
            );

            let manifest_encoded = envelope
                .iter()
                .find(|(k, _)| k.as_str() == Some("manifest"))
                .and_then(|(_, v)| v.as_str())
                .expect("manifest must be encoded as a b64: string");
            let manifest_body = manifest_encoded
                .strip_prefix("b64:")
                .expect("manifest must carry b64: prefix");
            match raw_wire.len() % 3 {
                0 => assert!(!manifest_body.ends_with('=')),
                1 => assert!(manifest_body.ends_with("==")),
                _ => assert!(manifest_body.ends_with('=') && !manifest_body.ends_with("==")),
            }
            let decoded_manifest_bytes = STANDARD
                .decode(manifest_body)
                .expect("valid manifest base64");
            assert_eq!(
                decoded_manifest_bytes, raw_wire,
                "manifest bytes must be forwarded verbatim without protobuf re-encoding"
            );
            assert_eq!(
                managed::PreparedDecodeInput::decode(decoded_manifest_bytes.as_slice())
                    .expect("forwarded manifest bytes decode to PreparedDecodeInput"),
                manifest
            );
        }
        assert_eq!(
            seen_remainders,
            [true, true, true],
            "test must cover all len % 3 == 0, 1, 2 Base64 padding branches"
        );
    }

    #[tokio::test]
    async fn managed_decode_rejects_empty_manifest_bytes() {
        let (client, mut engine, _directory, binding) = managed_decode_pair().await;
        let err = client
            .generate_sglang_managed(
                managed_decode_request(),
                &binding,
                None,
                Some(ManagedDecodeInput::new(vec![1, 2], Vec::new())),
            )
            .await
            .err()
            .expect("empty manifest bytes must be refused");
        assert_eq!(err.code(), Code::InvalidArgument);
        assert!(
            err.message().contains("empty managed decode manifest"),
            "unexpected error: {err}"
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(30), engine.recv_request())
                .await
                .is_err(),
            "refused decode request must not reach the engine"
        );
    }

    #[tokio::test]
    async fn managed_decode_accepts_v2_layout_and_legacy_plugin_refuses_v2() {
        use engine_zmq_client::{
            codec::{decode_msgpack, OpaqueValue},
            protocol::{
                handshake::ManagedSglangHandshake,
                sglang::request::{SglangRequestType, TokenizedGenerateReqInput},
            },
        };
        use prost::Message;

        let (client, mut engine, _directory, mut binding) = managed_decode_pair().await;
        assert!(client.ranks_support_compact_managed_layout());
        binding.layout_contract = smg_grpc_client::sglang_managed::LAYOUT_COMPACT.into();
        let expected_ids = vec![101u32, 151_655, 151_655, 202];
        let compact_manifest = managed::PreparedDecodeInput {
            version: 1,
            binding: Some(binding.clone()),
            unpadded_ids_le: expected_ids
                .iter()
                .flat_map(|id| id.to_le_bytes())
                .collect(),
            derive_padded_ids: true,
            image_token_id: 151_655,
            ..Default::default()
        };
        let compact_wire = compact_manifest.encode_to_vec();
        let mut req = managed_decode_request();
        req.tokenized.as_mut().unwrap().input_ids = vec![999];
        let _stream = client
            .generate_sglang_managed(
                req,
                &binding,
                None,
                Some(ManagedDecodeInput::new(
                    expected_ids.clone(),
                    compact_wire.clone(),
                )),
            )
            .await
            .expect("compact decode submission succeeds");
        let frame = engine.recv_request().await.unwrap();
        assert_eq!(frame[0], SglangRequestType::Add.to_frame());
        let wire: TokenizedGenerateReqInput = decode_msgpack(&frame[1]).unwrap();
        assert_eq!(
            wire.input_ids, expected_ids,
            "compact unpadded_ids must overwrite placeholder tokenized.input_ids"
        );
        let Some(OpaqueValue::Map(custom)) = wire.sampling_params.custom_params else {
            panic!("expected custom_params map");
        };
        let Some((_, OpaqueValue::Map(envelope))) = custom
            .iter()
            .find(|(k, _)| k.as_str() == Some("__smg_managed_epd_v1"))
        else {
            panic!("expected __smg_managed_epd_v1 map");
        };
        let manifest_encoded = envelope
            .iter()
            .find(|(k, _)| k.as_str() == Some("manifest"))
            .and_then(|(_, v)| v.as_str())
            .expect("manifest must be encoded as a b64: string");
        assert_eq!(
            STANDARD
                .decode(
                    manifest_encoded
                        .strip_prefix("b64:")
                        .expect("manifest must carry b64: prefix"),
                )
                .expect("valid manifest base64"),
            compact_wire
        );

        // Legacy plugin omitting layouts refuses v2 binding cleanly while accepting v1.
        let mut legacy_ready = default_ready_response();
        legacy_ready.sglang_managed = Some(ManagedSglangHandshake {
            version: 1,
            role: "decode".into(),
            layout: smg_grpc_client::sglang_managed::LAYOUT.into(),
            layouts: Vec::new(),
            envelope: Some("b64".into()),
        });
        let (legacy_client, _legacy_engine, _legacy_dir) =
            crate::test_support::connected_pair_declaring(RuntimeType::Sglang, legacy_ready).await;
        assert!(!legacy_client.ranks_support_compact_managed_layout());
        assert_eq!(
            legacy_client
                .generate_sglang_managed(
                    managed_decode_request(),
                    &binding,
                    None,
                    Some(ManagedDecodeInput::new(expected_ids, compact_wire)),
                )
                .await
                .err()
                .expect("legacy engine must reject v2 binding")
                .code(),
            Code::FailedPrecondition
        );
    }

    #[tokio::test]
    async fn managed_decode_falls_back_to_hex_when_engine_omits_b64_envelope() {
        use engine_zmq_client::{
            codec::{decode_msgpack, OpaqueValue},
            protocol::{
                handshake::ManagedSglangHandshake,
                sglang::request::{SglangRequestType, TokenizedGenerateReqInput},
            },
        };
        use prost::Message;

        let mut ready = default_ready_response();
        ready.sglang_managed = Some(ManagedSglangHandshake {
            version: 1,
            role: "decode".into(),
            layout: smg_grpc_client::sglang_managed::LAYOUT.into(),
            layouts: Vec::new(),
            envelope: None,
        });
        let (client, mut engine, _directory) =
            crate::test_support::connected_pair_declaring(RuntimeType::Sglang, ready).await;
        let binding = managed::InputBinding {
            prefill_rid: "prefill-legacy".into(),
            decode_rid: "managed-decode".into(),
            bootstrap: Some(managed::Bootstrap {
                host: "prefill".into(),
                port: 8998,
                room: 5,
            }),
            layout_contract: smg_grpc_client::sglang_managed::LAYOUT.into(),
            processor_contract: "qwen3".into(),
            model_revision: "weights".into(),
        };
        let ids = vec![10u32, 151_655, 20];
        let manifest = managed::PreparedDecodeInput {
            version: 1,
            binding: Some(binding.clone()),
            unpadded_ids: ids.clone(),
            padded_ids: vec![10, 1_000_001, 20],
            image_token_id: 151_655,
            ..Default::default()
        };
        let mut raw_wire = manifest.encode_to_vec();
        raw_wire.extend_from_slice(&[0xc0, 0x07, 0x09]);

        let _stream = client
            .generate_sglang_managed(
                managed_decode_request(),
                &binding,
                None,
                Some(ManagedDecodeInput::new(ids.clone(), raw_wire.clone())),
            )
            .await
            .expect("legacy-plugin decode submission succeeds");

        let frame = engine.recv_request().await.unwrap();
        assert_eq!(frame[0], SglangRequestType::Add.to_frame());
        let wire: TokenizedGenerateReqInput = decode_msgpack(&frame[1]).unwrap();
        assert_eq!(wire.input_ids, ids);

        let Some(OpaqueValue::Map(custom)) = wire.sampling_params.custom_params else {
            panic!("expected custom_params map");
        };
        let Some((_, OpaqueValue::Map(envelope))) = custom
            .iter()
            .find(|(k, _)| k.as_str() == Some("__smg_managed_epd_v1"))
        else {
            panic!("expected __smg_managed_epd_v1 map");
        };
        let binding_hex = envelope
            .iter()
            .find(|(k, _)| k.as_str() == Some("binding"))
            .and_then(|(_, v)| v.as_str())
            .expect("binding must be encoded as legacy hex");
        assert_eq!(binding_hex, hex_encode(&binding.encode_to_vec()));
        let manifest_hex = envelope
            .iter()
            .find(|(k, _)| k.as_str() == Some("manifest"))
            .and_then(|(_, v)| v.as_str())
            .expect("manifest must be encoded as legacy hex");
        assert_eq!(manifest_hex, hex_encode(&raw_wire));
    }

    #[tokio::test]
    async fn managed_decode_falls_back_to_hex_when_any_rank_omits_b64_envelope() {
        use engine_zmq_client::{
            codec::{decode_msgpack, OpaqueValue},
            mock_engine::connect_to_frontend,
            protocol::{
                handshake::ManagedSglangHandshake,
                sglang::request::{SglangRequestType, TokenizedGenerateReqInput},
            },
            EngineId,
        };
        use prost::Message;

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let mut ready_b64 = engine_zmq_client::mock_engine::sglang_ready_response();
        ready_b64.sglang_managed = Some(ManagedSglangHandshake {
            version: 1,
            role: "decode".into(),
            layout: smg_grpc_client::sglang_managed::LAYOUT.into(),
            layouts: Vec::new(),
            envelope: Some("b64".into()),
        });
        let mut ready_legacy = ready_b64.clone();
        ready_legacy.sglang_managed.as_mut().unwrap().envelope = None;

        let (client, rank0, rank1) = tokio::join!(
            ZmqEngineClient::connect(
                &handshake,
                &input,
                &output,
                2,
                "m".to_string(),
                crate::eos::EosTokenIds::default(),
                RuntimeType::Sglang,
                Duration::from_secs(10),
            ),
            connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready_b64),
            connect_to_frontend(&handshake, EngineId::from_engine_index(1), ready_legacy),
        );
        let client = client.unwrap();
        let mut rank0 = rank0.unwrap();
        let _rank1 = rank1.unwrap();

        let binding = managed::InputBinding {
            prefill_rid: "prefill-mixed".into(),
            decode_rid: "managed-decode".into(),
            bootstrap: Some(managed::Bootstrap {
                host: "prefill".into(),
                port: 8998,
                room: 6,
            }),
            layout_contract: smg_grpc_client::sglang_managed::LAYOUT.into(),
            processor_contract: "qwen3".into(),
            model_revision: "weights".into(),
        };
        let ids = vec![10u32, 151_655, 20];
        let manifest = managed::PreparedDecodeInput {
            version: 1,
            binding: Some(binding.clone()),
            unpadded_ids: ids.clone(),
            padded_ids: vec![10, 1_000_001, 20],
            image_token_id: 151_655,
            ..Default::default()
        };
        let raw_wire = manifest.encode_to_vec();

        let mut req = managed_decode_request();
        // Pin to rank 0 (which declares b64) while rank 1 omits it: hex fallback still applies.
        req.data_parallel_rank = Some(0);
        let _stream = client
            .generate_sglang_managed(
                req,
                &binding,
                None,
                Some(ManagedDecodeInput::new(ids, raw_wire.clone())),
            )
            .await
            .expect("mixed-rank decode submission succeeds");

        let frame = rank0.recv_request().await.unwrap();
        assert_eq!(frame[0], SglangRequestType::Add.to_frame());
        let wire: TokenizedGenerateReqInput = decode_msgpack(&frame[1]).unwrap();
        let Some(OpaqueValue::Map(custom)) = wire.sampling_params.custom_params else {
            panic!("expected custom_params map");
        };
        let Some((_, OpaqueValue::Map(envelope))) = custom
            .iter()
            .find(|(k, _)| k.as_str() == Some("__smg_managed_epd_v1"))
        else {
            panic!("expected __smg_managed_epd_v1 map");
        };
        let binding_hex = envelope
            .iter()
            .find(|(k, _)| k.as_str() == Some("binding"))
            .and_then(|(_, v)| v.as_str())
            .expect("binding must fall back to legacy hex on mixed ranks");
        assert_eq!(binding_hex, hex_encode(&binding.encode_to_vec()));
        let manifest_hex = envelope
            .iter()
            .find(|(k, _)| k.as_str() == Some("manifest"))
            .and_then(|(_, v)| v.as_str())
            .expect("manifest must fall back to legacy hex on mixed ranks");
        assert_eq!(manifest_hex, hex_encode(&raw_wire));
    }

    #[tokio::test]
    async fn managed_prefill_stamps_num_items_assigned_for_images_and_videos() {
        use engine_zmq_client::{
            codec::decode_msgpack,
            protocol::{
                handshake::ManagedSglangHandshake,
                sglang::request::{SglangRequestType, TokenizedGenerateReqInput},
            },
        };

        let mut ready = default_ready_response();
        ready.sglang_managed = Some(ManagedSglangHandshake {
            version: 1,
            role: "prefill".into(),
            layout: smg_grpc_client::sglang_managed::LAYOUT.into(),
            layouts: Vec::new(),
            envelope: Some("b64".into()),
        });
        let (client, mut engine, _directory) =
            crate::test_support::connected_pair_declaring(RuntimeType::Sglang, ready).await;
        let binding = managed::InputBinding {
            prefill_rid: "prefill-rid".into(),
            decode_rid: "decode-rid".into(),
            bootstrap: Some(managed::Bootstrap {
                host: "prefill".into(),
                port: 8998,
                room: 7,
            }),
            layout_contract: smg_grpc_client::sglang_managed::LAYOUT.into(),
            processor_contract: "qwen3".into(),
            model_revision: "weights".into(),
        };
        let mut req = managed_decode_request();
        req.request_id = "prefill-rid".into();
        req.tokenized.as_mut().unwrap().original_text = "media prompt".into();

        let mixed_ext = ManagedExternalEncode::single("http://enc:30000", 2, 1);
        let _stream_mixed = client
            .generate_sglang_managed(req.clone(), &binding, Some(&mixed_ext), None)
            .await
            .unwrap();
        let frame = engine.recv_request().await.unwrap();
        assert_eq!(frame[0], SglangRequestType::Add.to_frame());
        let wire: TokenizedGenerateReqInput = decode_msgpack(&frame[1]).unwrap();
        assert_eq!(wire.need_wait_for_mm_inputs, Some(true));
        assert_eq!(
            wire.num_items_assigned,
            Some(BTreeMap::from([(1, vec![2]), (2, vec![1])]))
        );
        assert_eq!(wire.encoder_urls, Some(vec!["http://enc:30000".into()]));

        let mut video_binding = binding.clone();
        video_binding.prefill_rid = "prefill-rid-video".into();
        req.request_id = "prefill-rid-video".into();
        let video_ext = ManagedExternalEncode::single("http://enc:30000", 0, 1);
        let _stream_video = client
            .generate_sglang_managed(req.clone(), &video_binding, Some(&video_ext), None)
            .await
            .unwrap();
        let frame = engine.recv_request().await.unwrap();
        let wire: TokenizedGenerateReqInput = decode_msgpack(&frame[1]).unwrap();
        assert_eq!(
            wire.num_items_assigned,
            Some(BTreeMap::from([(2, vec![1])]))
        );

        let mut fanout_binding = binding;
        fanout_binding.prefill_rid = "prefill-rid-fanout".into();
        req.request_id = "prefill-rid-fanout".into();
        let fanout_ext = ManagedExternalEncode {
            encoder_urls: vec!["http://enc0:30000".into(), "http://enc1:30000".into()],
            image_counts: vec![2, 2],
            video_counts: vec![1, 0],
        };
        let _stream_fanout = client
            .generate_sglang_managed(req, &fanout_binding, Some(&fanout_ext), None)
            .await
            .unwrap();
        let frame = engine.recv_request().await.unwrap();
        let wire: TokenizedGenerateReqInput = decode_msgpack(&frame[1]).unwrap();
        assert_eq!(wire.need_wait_for_mm_inputs, Some(true));
        assert_eq!(
            wire.encoder_urls,
            Some(vec!["http://enc0:30000".into(), "http://enc1:30000".into()])
        );
        assert_eq!(
            wire.num_items_assigned,
            Some(BTreeMap::from([(1, vec![2, 2]), (2, vec![1, 0])]))
        );
    }

    #[tokio::test]
    async fn sglang_managed_prefill_sets_disagg_prefill_dp_rank_on_replica_dp() {
        use engine_zmq_client::{
            codec::decode_msgpack,
            mock_engine::connect_to_frontend,
            protocol::{
                handshake::ManagedSglangHandshake,
                sglang::request::{SglangRequestType, TokenizedGenerateReqInput},
            },
            EngineId,
        };

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let mut ready = engine_zmq_client::mock_engine::sglang_ready_response();
        ready.sglang_managed = Some(ManagedSglangHandshake {
            version: 1,
            role: "prefill".into(),
            layout: smg_grpc_client::sglang_managed::LAYOUT.into(),
            layouts: Vec::new(),
            envelope: Some("b64".into()),
        });
        let (client, rank0, rank1) = tokio::join!(
            ZmqEngineClient::connect(
                &handshake,
                &input,
                &output,
                2,
                "m".to_string(),
                crate::eos::EosTokenIds::default(),
                RuntimeType::Sglang,
                Duration::from_secs(10),
            ),
            connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready.clone()),
            connect_to_frontend(&handshake, EngineId::from_engine_index(1), ready),
        );
        let client = client.unwrap();
        let _rank0 = rank0.unwrap();
        let mut rank1 = rank1.unwrap();
        client.note_engine_ranks_are_replicas();

        let binding = managed::InputBinding {
            prefill_rid: "prefill-dp-rid".into(),
            decode_rid: "decode-dp-rid".into(),
            bootstrap: Some(managed::Bootstrap {
                host: "prefill".into(),
                port: 8998,
                room: 7,
            }),
            layout_contract: smg_grpc_client::sglang_managed::LAYOUT.into(),
            processor_contract: "qwen3".into(),
            model_revision: "weights".into(),
        };
        let mut req = managed_decode_request();
        req.request_id = "prefill-dp-rid".into();
        // Disagreeing/out-of-range caller pin must yield to binding.bootstrap.room (7 % 2 == 1).
        req.data_parallel_rank = Some(0);
        req.tokenized.as_mut().unwrap().original_text = "media prompt".into();

        let ext = ManagedExternalEncode::single("http://enc:30000", 1, 0);
        let _stream = client
            .generate_sglang_managed(req, &binding, Some(&ext), None)
            .await
            .unwrap();
        let frame = rank1.recv_request().await.unwrap();
        assert_eq!(frame[0], SglangRequestType::Add.to_frame());
        let wire: TokenizedGenerateReqInput = decode_msgpack(&frame[1]).unwrap();
        assert_eq!(wire.routed_dp_rank, Some(1));
        assert_eq!(wire.disagg_prefill_dp_rank, Some(1));
    }

    #[tokio::test]
    async fn managed_generate_forwards_trace_headers_in_metadata_frame_and_omits_when_empty() {
        use engine_zmq_client::{
            codec::decode_msgpack,
            mock_engine::{connect_to_frontend, sglang_ready_response},
            protocol::{
                handshake::ManagedSglangHandshake,
                sglang::request::{RequestMeta, SglangRequestType},
            },
            EngineId,
        };

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let mut ready = sglang_ready_response();
        ready.sglang_managed = Some(ManagedSglangHandshake {
            version: 1,
            role: "prefill".into(),
            layout: smg_grpc_client::sglang_managed::LAYOUT.into(),
            layouts: Vec::new(),
            envelope: Some("b64".into()),
        });
        let (client, engine) = tokio::join!(
            ZmqEngineClient::connect(
                &handshake,
                &input,
                &output,
                1,
                "model".to_string(),
                crate::eos::EosTokenIds::default(),
                RuntimeType::Sglang,
                Duration::from_secs(10),
            ),
            connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready),
        );
        let client = client.unwrap();
        let mut engine = engine.unwrap();

        let binding = managed::InputBinding {
            prefill_rid: "prefill-trace".into(),
            decode_rid: "decode-trace".into(),
            bootstrap: Some(managed::Bootstrap {
                host: "prefill".into(),
                port: 8998,
                room: 11,
            }),
            layout_contract: smg_grpc_client::sglang_managed::LAYOUT.into(),
            processor_contract: "qwen3".into(),
            model_revision: "weights".into(),
        };
        let ext = ManagedExternalEncode::single("http://enc:30000", 1, 0);
        let headers = BTreeMap::from([
            (
                "traceparent".to_string(),
                "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_string(),
            ),
            ("tracestate".to_string(), "vendor=a".to_string()),
        ]);

        let mut req = managed_decode_request();
        req.request_id = "prefill-trace".into();
        req.tokenized.as_mut().unwrap().original_text = "media prompt".into();
        let _stream = client
            .generate_sglang_managed_with_trace(
                req.clone(),
                &binding,
                Some(&ext),
                None,
                Some(headers.clone()),
            )
            .await
            .unwrap();
        let frame = engine.recv_request().await.unwrap();
        assert_eq!(frame[0], SglangRequestType::Add.to_frame());
        assert_eq!(
            frame.len(),
            3,
            "trace headers ride in trailing metadata frame"
        );
        let meta: RequestMeta = decode_msgpack(&frame[2]).unwrap();
        assert_eq!(meta.trace_headers, Some(headers));

        for (rid, trace) in [
            ("prefill-empty-trace", Some(BTreeMap::new())),
            ("prefill-no-trace", None),
        ] {
            let mut empty_req = req.clone();
            empty_req.request_id = rid.into();
            let _stream = client
                .generate_sglang_managed_with_trace(empty_req, &binding, Some(&ext), None, trace)
                .await
                .unwrap();
            let frame = engine.recv_request().await.unwrap();
            assert_eq!(frame[0], SglangRequestType::Add.to_frame());
            assert_eq!(
                frame.len(),
                2,
                "absent or empty trace headers must omit metadata frame"
            );
        }
    }

    #[tokio::test]
    async fn a_closed_managed_sglang_client_keeps_direct_source_and_marks_engine_lost() {
        use engine_zmq_client::{
            mock_engine::{connect_to_frontend, sglang_ready_response},
            protocol::handshake::ManagedSglangHandshake,
            EngineId, Error,
        };

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let mut ready = sglang_ready_response();
        ready.sglang_managed = Some(ManagedSglangHandshake {
            version: 1,
            role: "prefill".into(),
            layout: smg_grpc_client::sglang_managed::LAYOUT.into(),
            layouts: Vec::new(),
            envelope: Some("b64".into()),
        });
        let (client, engine) = tokio::join!(
            ZmqEngineClient::connect(
                &handshake,
                &input,
                &output,
                1,
                "model".to_string(),
                crate::eos::EosTokenIds::default(),
                RuntimeType::Sglang,
                Duration::from_secs(10),
            ),
            connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready),
        );
        let client = client.unwrap();
        let engine = engine.unwrap();
        // Dropping the mock engine closes the IPC peer; wait on `closed()` so `submit_owned`
        // returns pre-enqueue `ClientClosed`.
        let mut closed = client.closed();
        drop(engine);
        tokio::time::timeout(Duration::from_secs(5), closed.wait_for(|&c| c))
            .await
            .expect("client closes when engine drops")
            .expect("closed watch stays live");

        let binding = managed::InputBinding {
            prefill_rid: "prefill-closed".into(),
            decode_rid: "decode-closed".into(),
            bootstrap: Some(managed::Bootstrap {
                host: "prefill".into(),
                port: 8998,
                room: 12,
            }),
            layout_contract: smg_grpc_client::sglang_managed::LAYOUT.into(),
            processor_contract: "qwen3".into(),
            model_revision: "weights".into(),
        };
        let ext = ManagedExternalEncode::single("http://enc:30000", 1, 0);
        let mut req = managed_decode_request();
        req.request_id = "closed-req".into();
        req.tokenized.as_mut().unwrap().original_text = "media prompt".into();
        let status = match client
            .generate_sglang_managed_with_trace(req, &binding, Some(&ext), None, None)
            .await
        {
            Ok(_) => panic!("closed managed client must fail"),
            Err(status) => status,
        };
        assert_eq!(status.code(), Code::Unavailable);
        let direct = StdError::source(&status).and_then(|s| s.downcast_ref::<Error>());
        assert!(
            matches!(direct, Some(Error::ClientClosed { .. })),
            "managed cleanup relies on direct ClientClosed source: {status:?}"
        );
        assert!(is_engine_lost_status(&status));
    }

    #[test]
    fn a_json_body_becomes_a_msgpack_argument_field_by_field() {
        let value = json_to_msgpack(serde_json::json!({
            "steps": 3,
            "big": u64::MAX,
            "neg": -2,
            "ratio": 0.25,
            "name": "w",
            "flag": false,
            "none": null,
            "list": [1, 2.5, "x"],
            "inner": {"k": [true]}
        }));
        let fields = value.as_map().expect("a map");
        let field = |key: &str| {
            fields
                .iter()
                .find(|(name, _)| name.as_str() == Some(key))
                .map(|(_, value)| value)
                .unwrap_or_else(|| panic!("{key}"))
        };
        assert_eq!(*field("steps"), OpaqueValue::from(3i64));
        assert_eq!(*field("big"), OpaqueValue::from(u64::MAX));
        assert_eq!(*field("neg"), OpaqueValue::from(-2i64));
        assert_eq!(*field("ratio"), OpaqueValue::F64(0.25));
        assert_eq!(*field("name"), OpaqueValue::from("w"));
        assert_eq!(*field("flag"), OpaqueValue::Boolean(false));
        assert_eq!(*field("none"), OpaqueValue::Nil);
        assert_eq!(
            *field("list"),
            OpaqueValue::Array(vec![
                OpaqueValue::from(1i64),
                OpaqueValue::F64(2.5),
                OpaqueValue::from("x"),
            ])
        );
        let inner = field("inner").as_map().expect("a nested map");
        assert_eq!(inner.len(), 1);
        assert_eq!(inner[0].0.as_str(), Some("k"));
        assert_eq!(
            inner[0].1,
            OpaqueValue::Array(vec![OpaqueValue::Boolean(true)])
        );
    }

    #[test]
    fn a_closing_connector_answers_unavailable_like_a_dead_engine_core() {
        let closed = zmq_status(engine_zmq_client::Error::ClientClosed {
            message: "client is shutting down".to_string(),
        });
        assert_eq!(closed.code(), Code::Unavailable, "{closed:?}");
        assert!(
            closed.message().contains("client is shutting down"),
            "{closed:?}"
        );
        assert!(
            is_own_report(&closed),
            "a log may show the client's own words"
        );
        assert_eq!(
            zmq_status(engine_zmq_client::Error::EngineCoreDead).code(),
            Code::Unavailable
        );
        let engine_failure = zmq_status(engine_zmq_client::Error::Decode {
            target_type: "EngineCoreOutputs",
            message: "bad frame".to_string(),
        });
        assert_eq!(engine_failure.code(), Code::Internal, "{engine_failure:?}");
        assert!(
            !is_own_report(&engine_failure),
            "its text may quote an output"
        );
    }

    #[test]
    fn retained_input_exhaustion_answers_unavailable() {
        let status = zmq_status(engine_zmq_client::Error::Shared(Arc::new(
            engine_zmq_client::Error::EngineInputBytesFull {
                retained_bytes: 10,
                request_bytes: 1,
                limit_bytes: 10,
            },
        )));
        assert_eq!(status.code(), Code::Unavailable);
        assert!(status.message().contains("10 bytes"));
    }

    #[test]
    fn a_fanned_out_failure_answers_as_the_bare_one_does() {
        let shared = |error: engine_zmq_client::Error| {
            zmq_status(engine_zmq_client::Error::Shared(Arc::new(error)))
        };
        assert_eq!(
            shared(engine_zmq_client::Error::EngineCoreDead).code(),
            Code::Unavailable
        );
        let ended = shared(engine_zmq_client::Error::ClientClosed {
            message: "engine output stream ended".to_string(),
        });
        assert_eq!(ended.code(), Code::Unavailable, "{ended:?}");
        assert!(
            ended.message().contains("engine output stream ended"),
            "{ended:?}"
        );
        let nested = zmq_status(engine_zmq_client::Error::Shared(Arc::new(
            engine_zmq_client::Error::Shared(Arc::new(engine_zmq_client::Error::Decode {
                target_type: "EngineCoreOutputs",
                message: "bad frame".to_string(),
            })),
        )));
        assert_eq!(nested.code(), Code::Internal, "{nested:?}");
    }

    #[test]
    fn a_lost_engine_link_is_unavailable_not_internal() {
        use engine_zmq_client::Error;

        let broken_pipe = Error::Io(std::io::Error::from(std::io::ErrorKind::BrokenPipe));
        assert_eq!(zmq_status(broken_pipe).code(), Code::Unavailable);
        let closed = || Error::ClientClosed {
            message: "engine output reader exited".to_string(),
        };
        assert_eq!(zmq_status(closed()).code(), Code::Unavailable);
        assert_eq!(zmq_status(Error::EngineCoreDead).code(), Code::Unavailable);
        let transport = Error::Transport(zeromq::ZmqError::NoMessage);
        assert_eq!(zmq_status(transport).code(), Code::Unavailable);
        // A stream closed without a terminal output is not served here,
        // though the engine behind it is healthy.
        let stream_closed = || Error::RequestStreamClosed {
            request_id: "r".to_string(),
        };
        assert_eq!(zmq_status(stream_closed()).code(), Code::Unavailable);
        let pending = Error::CancellationPending {
            request_id: "r".into(),
        };
        assert_eq!(zmq_status(pending).code(), Code::Unavailable);
        let shared_dead = Error::Shared(Arc::new(Error::EngineCoreDead));
        assert_eq!(zmq_status(shared_dead).code(), Code::Unavailable);
        let shared_closed = Error::Shared(Arc::new(closed()));
        assert_eq!(zmq_status(shared_closed).code(), Code::Unavailable);
        let decode = || Error::Decode {
            target_type: "EngineCoreOutputs",
            message: "bad frame".to_string(),
        };
        assert_eq!(zmq_status(decode()).code(), Code::Internal);
        let shared_decode = Error::Shared(Arc::new(decode()));
        assert_eq!(zmq_status(shared_decode).code(), Code::Internal);
    }

    #[test]
    fn only_dead_or_disconnected_zmq_errors_attach_engine_lost() {
        use engine_zmq_client::Error;

        let has_engine_lost = |status: &tonic::Status| {
            std::iter::successors(status.source(), |&e| e.source())
                .any(|e| e.downcast_ref::<EngineLost>().is_some())
        };
        type Case = (&'static str, fn() -> Error, bool);
        let cases: [Case; 11] = [
            ("dead", || Error::EngineCoreDead, true),
            (
                "io",
                || Error::Io(std::io::Error::from(std::io::ErrorKind::BrokenPipe)),
                true,
            ),
            (
                "transport",
                || Error::Transport(zeromq::ZmqError::NoMessage),
                true,
            ),
            (
                "closed",
                || Error::ClientClosed {
                    message: "reader exited".into(),
                },
                true,
            ),
            (
                "input full",
                || Error::EngineInputFull {
                    frames: 10,
                    bytes: 10,
                    request_bytes: 1,
                    limit_frames: 10,
                    limit_bytes: 10,
                },
                false,
            ),
            (
                "input bytes full",
                || Error::EngineInputBytesFull {
                    retained_bytes: 10,
                    request_bytes: 1,
                    limit_bytes: 10,
                },
                false,
            ),
            ("cancel capacity", || Error::CancellationCapacity, false),
            (
                "cancel pending",
                || Error::CancellationPending {
                    request_id: "r".into(),
                },
                false,
            ),
            (
                "input blocked",
                || Error::EngineInputBlocked {
                    timeout: Duration::from_secs(1),
                },
                false,
            ),
            (
                "stream closed",
                || Error::RequestStreamClosed {
                    request_id: "r".into(),
                },
                false,
            ),
            (
                "decode",
                || Error::Decode {
                    target_type: "EngineCoreOutputs",
                    message: "bad frame".into(),
                },
                false,
            ),
        ];
        for (name, make, lost) in cases {
            assert_eq!(has_engine_lost(&zmq_status(make())), lost, "bare {name}");
            let shared = Error::Shared(Arc::new(make()));
            assert_eq!(has_engine_lost(&zmq_status(shared)), lost, "shared {name}");
        }
    }

    async fn connected_client(dir: &Path, prefix: &str, eos: EosTokenIds) -> ZmqEngineClient {
        let ep = |name: &str| format!("ipc://{}", dir.join(format!("{prefix}-{name}")).display());
        let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (client, engine) = tokio::join!(
            ZmqEngineClient::connect(
                &handshake,
                &input,
                &output,
                1,
                "org/repo".to_string(),
                eos,
                RuntimeType::Vllm,
                Duration::from_secs(10)
            ),
            connect_to_frontend(
                &handshake,
                EngineId::from_engine_index(0),
                default_ready_response()
            ),
        );
        engine.expect("mock engine");
        client.expect("adapter connect")
    }

    #[tokio::test]
    async fn the_gateway_connect_path_refuses_the_servicer_only_dialect() {
        let started = std::time::Instant::now();
        let err = match connect_for_worker(
            "ipc:///tmp/no-such-worker",
            "m".to_string(),
            RuntimeType::Trtllm,
            None,
            1,
            Duration::from_secs(5),
            None,
        )
        .await
        {
            Ok(_) => panic!("the gateway's connect path accepted the servicer-only dialect"),
            Err(err) => err,
        };
        assert!(err.contains("direct ZMQ lane"), "{err}");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "refused before the handshake"
        );
    }

    #[tokio::test]
    async fn tokenizer_eos_is_adopted_when_the_model_dir_is_not_local() {
        let dir = tempfile::tempdir().unwrap();
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());

        let client = connected_client(dir.path(), "empty", EosTokenIds::default()).await;
        assert_eq!(client.effective_eos(), &EosTokenIds::default());
        client.adopt_tokenizer_eos(Some(&tokenizer));
        assert_eq!(client.effective_eos(), &EosTokenIds::new(Some(999), vec![]));

        let resolved = EosTokenIds::new(Some(5), vec![7]);
        let client = connected_client(dir.path(), "resolved", resolved.clone()).await;
        client.adopt_tokenizer_eos(Some(&tokenizer));
        assert_eq!(client.effective_eos(), &resolved);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_live_handshake_listener_is_not_swept() {
        use std::os::unix::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let base_url = format!("ipc://{}", dir.path().join("w").display());
        let path = dir.path().join("hs.sock");
        let handshake = format!("ipc://{}", path.display());
        let _listener = UnixListener::bind(&path).unwrap();

        let Err(reason) = connect_with_eos(
            &base_url,
            "m".to_string(),
            RuntimeType::Vllm,
            Handshake::TcpOrIpc(&handshake),
            1,
            EosTokenIds::default(),
            Duration::from_secs(1),
        )
        .await
        else {
            panic!("a bind over a live listener's socket must fail");
        };
        assert!(reason.contains("in use"), "{reason}");
        crate::sockets::knock_ipc_socket(&path)
            .await
            .expect("the listener still answers at its path");
    }

    #[tokio::test]
    async fn a_retried_connect_takes_the_engine_the_first_handshake_greeted() {
        let dir = tempfile::tempdir().unwrap();
        let base_url = format!("ipc://{}", dir.path().join("w").display());
        let handshake = format!("ipc://{}", dir.path().join("hs.sock").display());

        let alive = EngineLiveness::new();
        let first_startup = StartupBudget {
            silence: Duration::from_secs(1),
            ceiling: None,
            liveness: Some(alive.clone()),
        };
        let greeted = hello(&handshake, EngineId::from_engine_index(0));
        tokio::pin!(greeted);
        let (engine, gave_up) = tokio::join!(
            biased;
            std::future::poll_fn(|cx| {
                alive.touch();
                std::future::Future::poll(greeted.as_mut(), cx)
            }),
            connect_with_eos(
                &base_url,
                "m".to_string(),
                RuntimeType::Vllm,
                Handshake::TcpOrIpc(&handshake),
                1,
                EosTokenIds::default(),
                first_startup,
            ),
        );
        let Err(reason) = gave_up else {
            panic!("the first connect must give up its READY wait");
        };
        assert!(reason.contains("waiting for READY"), "{reason}");
        let engine = engine.expect("HELLO/INIT with the first connect");
        let (greeting, input, output) =
            zmq_socket_addresses(&base_url, Handshake::TcpOrIpc(&handshake)).unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            while [&greeting, &input, &output].into_iter().any(|endpoint| {
                endpoint
                    .strip_prefix("ipc://")
                    .is_some_and(|path| Path::new(path).exists())
            }) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the dropped listeners' socket files go");

        let (client, engine) = tokio::join!(
            connect_with_eos(
                &base_url,
                "m".to_string(),
                RuntimeType::Vllm,
                Handshake::TcpOrIpc(&handshake),
                1,
                EosTokenIds::default(),
                Duration::from_secs(10),
            ),
            async {
                engine
                    .redial(&handshake)
                    .await?
                    .ready(default_ready_response())
                    .await
            },
        );
        let client = client.expect("the retry connects the engine");
        engine.expect("mock engine connected");
        assert_eq!(client.dialect(), ZmqDialect::Vllm);
    }

    fn probed_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    enum First<W, E> {
        Worker(W),
        Engine(E),
    }

    async fn connect_tcp_worker(mut probe: impl FnMut() -> u16) -> (ZmqEngineClient, MockEngine) {
        const ATTEMPTS: usize = 8;
        let mut last_bind_error = String::new();
        for _ in 0..ATTEMPTS {
            let base_url = format!("tcp://127.0.0.1:{}", probe());
            let mut worker = std::pin::pin!(connect_with_eos(
                &base_url,
                "m".to_string(),
                RuntimeType::TokenSpeed,
                Handshake::Derived,
                1,
                EosTokenIds::default(),
                Duration::from_secs(10),
            ));
            let mut engine = std::pin::pin!(connect_to_frontend(
                &base_url,
                EngineId::from_engine_index(0),
                default_ready_response()
            ));
            let first = tokio::select! {
                worker = &mut worker => First::Worker(worker),
                engine = &mut engine => First::Engine(engine),
            };
            match first {
                First::Worker(Err(error)) if error.contains("Address already in use") => {
                    last_bind_error = format!("{base_url}: {error}");
                    continue;
                }
                First::Worker(worker) => {
                    let client = worker.expect("the tcp worker connects");
                    let engine = engine.await.expect("mock engine connected");
                    return (client, engine);
                }
                First::Engine(engine) => {
                    let engine = engine.expect("mock engine connected");
                    let client = worker.await.expect("the tcp worker connects");
                    return (client, engine);
                }
            }
        }
        panic!(
            "{ATTEMPTS} probed ports were taken before the worker could bind them; \
             the last bind: {last_bind_error}"
        );
    }

    #[tokio::test]
    async fn a_port_held_through_every_attempt_puts_the_bind_error_in_the_panic() {
        let holder = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let held = holder.local_addr().unwrap().port();
        let Err(panic) = futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(
            connect_tcp_worker(|| held),
        ))
        .await
        else {
            panic!("the worker bound the held port");
        };
        let message = *panic
            .downcast::<String>()
            .expect("the retry's panic is a formatted message");
        assert!(
            message.contains(&format!("the last bind: tcp://127.0.0.1:{held}")),
            "the panic names the address: {message}"
        );
        assert!(
            message.contains("Address already in use"),
            "the panic carries the bind's own error: {message}"
        );
    }

    #[tokio::test]
    async fn a_probed_port_a_neighbour_took_is_probed_again() {
        let neighbour = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let taken = neighbour.local_addr().unwrap().port();
        let probes = std::cell::Cell::new(0);
        let (client, _engine) = connect_tcp_worker(|| {
            probes.set(probes.get() + 1);
            if probes.get() == 1 {
                taken
            } else {
                probed_port()
            }
        })
        .await;
        drop(neighbour);
        assert_eq!(client.engine_count(), 1);
        assert!(
            probes.get() >= 2,
            "the worker bound the port the neighbour held"
        );
    }

    #[tokio::test]
    async fn a_tcp_worker_connects_its_engines_through_its_own_address() {
        let (client, engine) = connect_tcp_worker(probed_port).await;
        assert_eq!(client.engine_count(), 1);
        for address in engine
            .init
            .addresses
            .inputs
            .iter()
            .chain(&engine.init.addresses.outputs)
        {
            let bound = address
                .strip_prefix("tcp://127.0.0.1:")
                .unwrap_or_else(|| panic!("a data-plane address on the worker's host: {address}"));
            assert_ne!(bound.parse::<u16>().unwrap(), 0, "{address}");
        }
    }

    #[test]
    fn one_rank_that_may_run_an_older_xgrammar_is_enough() {
        let rank = |index, version: &str| ConnectedEngine {
            engine_id: EngineId::from_engine_index(index),
            ready_response: EngineCoreReadyResponse {
                vllm_version: version.to_string(),
                ..default_ready_response()
            },
        };
        let old = |versions: [&str; 2]| {
            let ranks = [rank(0, versions[0]), rank(1, versions[1])];
            xgrammar_before_0_2_7(ZmqDialect::Vllm, &ranks)
        };
        assert!(old(["0.31.0", "0.30.0"]));
        assert!(!old(["0.31.0", "0.31.0"]));
    }

    #[tokio::test]
    async fn an_engine_that_pins_an_older_xgrammar_is_sent_no_schema_it_would_drop() {
        use engine_zmq_client::protocol::vllm::structured_outputs::StructuredOutputBackend;
        use smg_grpc_client::trtllm_proto as trtllm;

        use crate::test_support::connected_pair_declaring;

        let record = r#"{"type":"object","propertyNames":{"type":"string"},"additionalProperties":{"type":"integer"}}"#;
        let tag = format!(
            r#"{{"format":{{"type":"tag","begin":"<tool_call>","content":{{"type":"json_schema","json_schema":{record}}},"end":"</tool_call>"}}}}"#
        );
        for (runtime, version, refused) in [
            (RuntimeType::Vllm, "0.30.0", true),
            (RuntimeType::Vllm, "0.31.0", false),
            (RuntimeType::Vllm, "0.1.dev1+g4cc0dd4", false),
            (RuntimeType::Sglang, "sglang-0.5.20", true),
            (RuntimeType::Sglang, "sglang-0.5.21", false),
            (RuntimeType::Trtllm, "trtllm-1.3.0", true),
            (RuntimeType::Trtllm, "1.3.0", true),
            (RuntimeType::Trtllm, "trtllm-1.4.0rc2", true),
            (RuntimeType::Trtllm, "trtllm-1.4.0", false),
        ] {
            let ready = EngineCoreReadyResponse {
                vllm_version: version.to_string(),
                ..default_ready_response()
            };
            let (client, _engine, _dir) = connected_pair_declaring(runtime, ready).await;
            client.set_structured_outputs_support(
                StructuredOutputsBackendConfig::Pinned(StructuredOutputBackend::Xgrammar).into(),
            );
            let outcome = match runtime {
                RuntimeType::Vllm => {
                    let request = vllm::GenerateRequest {
                        request_id: "r".to_string(),
                        input: Some(vllm::generate_request::Input::Tokenized(
                            vllm::TokenizedInput {
                                input_ids: vec![1, 2, 3],
                                ..Default::default()
                            },
                        )),
                        sampling_params: Some(vllm::SamplingParams {
                            constraint: Some(vllm::sampling_params::Constraint::StructuralTag(
                                tag.clone(),
                            )),
                            ..Default::default()
                        }),
                        ..Default::default()
                    };
                    client.generate_vllm_streams(request).await.err()
                }
                RuntimeType::Sglang => {
                    let request = sglang_proto::GenerateRequest {
                        request_id: "r".to_string(),
                        tokenized: Some(sglang_proto::TokenizedInput {
                            input_ids: vec![1, 2, 3],
                            ..Default::default()
                        }),
                        sampling_params: Some(sglang_proto::SamplingParams {
                            constraint: Some(
                                sglang_proto::sampling_params::Constraint::StructuralTag(
                                    tag.clone(),
                                ),
                            ),
                            ..Default::default()
                        }),
                        ..Default::default()
                    };
                    client.generate_sglang_streams(request).await.err()
                }
                _ => {
                    let request = trtllm::GenerateRequest {
                        request_id: "r".to_string(),
                        tokenized: Some(trtllm::TokenizedInput {
                            input_token_ids: vec![1, 2, 3],
                            ..Default::default()
                        }),
                        guided_decoding: Some(trtllm::GuidedDecodingParams {
                            guide_type: trtllm::guided_decoding_params::GuideType::StructuralTag
                                as i32,
                            guide: tag.clone(),
                        }),
                        max_tokens: 8,
                        ..Default::default()
                    };
                    client.generate_trtllm_streams(request, None).await.err()
                }
            };
            let named = outcome
                .as_ref()
                .map(|status| status.message().contains("enforced from xgrammar 0.2.7"));
            assert_eq!(named, refused.then_some(true), "{version}: {outcome:?}");
        }
    }

    #[tokio::test]
    async fn the_first_structured_request_never_strands_a_later_one() {
        use engine_zmq_client::protocol::vllm::structured_outputs::{
            StructuredOutputBackend, StructuredOutputConstraint,
        };
        use vllm::sampling_params::Constraint;

        let dir = tempfile::tempdir().unwrap();
        let base_url = format!("ipc://{}", dir.path().join("w").display());
        let handshake = format!("ipc://{}", dir.path().join("hs.sock").display());
        let (client, engine) = tokio::join!(
            connect_with_eos(
                &base_url,
                "m".to_string(),
                RuntimeType::Vllm,
                Handshake::TcpOrIpc(&handshake),
                1,
                EosTokenIds::default(),
                Duration::from_secs(10),
            ),
            connect_to_frontend(
                &handshake,
                EngineId::from_engine_index(0),
                default_ready_response()
            ),
        );
        let client = client.expect("adapter connect");
        let mut engine = engine.expect("mock engine");

        let mut engine_backend: Option<StructuredOutputBackend> = None;
        let call_tag = |tools: &[(&str, serde_json::Value)], at_least_one: bool| {
            let tags: Vec<serde_json::Value> = tools
                .iter()
                .map(|(name, parameters)| {
                    serde_json::json!({
                        "begin": format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": "),
                        "content": {"type": "json_schema", "json_schema": parameters},
                        "end": "}\n</tool_call>",
                    })
                })
                .collect();
            serde_json::json!({"format": {"type": "triggered_tags", "triggers": ["<tool_call>"],
                "tags": tags, "at_least_one": at_least_one}})
            .to_string()
        };
        let plain = (
            "plain",
            serde_json::json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        );
        let tagged = (
            "tagged",
            serde_json::json!({"type": "object", "properties": {"tags": {"type": "array",
                "items": {"type": "string"}, "uniqueItems": true}}, "required": ["tags"]}),
        );
        let bounded = (
            "bounded",
            serde_json::json!({"type": "object", "properties": {"code": {"type": "string",
                "pattern": "^[a-z]+$", "maxLength": 8}}}),
        );
        // Held open: dropping a stream aborts its request on the same socket.
        let mut streams = Vec::new();
        for (id, constraint) in [
            (
                "json-answer-first",
                Some(Constraint::JsonSchema(
                    r#"{"type":"object","properties":{"city":{"type":"string"}}}"#.to_string(),
                )),
            ),
            (
                "forced-call",
                Some(Constraint::StructuralTag(call_tag(
                    std::slice::from_ref(&plain),
                    true,
                ))),
            ),
            ("json-object", Some(Constraint::JsonObject(true))),
            ("regex", Some(Constraint::Regex("[0-9]+".to_string()))),
            (
                "grammar",
                Some(Constraint::Grammar("root ::= \"a\"".to_string())),
            ),
            (
                "choice",
                Some(Constraint::Choice(vllm::ChoiceConstraint {
                    choices: vec!["yes".to_string(), "no".to_string()],
                })),
            ),
            (
                "required-call-unenforceable",
                Some(Constraint::StructuralTag(call_tag(
                    &[plain.clone(), tagged.clone()],
                    true,
                ))),
            ),
            (
                "named-call-unenforceable",
                Some(Constraint::StructuralTag(call_tag(&[bounded], true))),
            ),
            ("auto-call", None),
            (
                "auto-tag-unenforceable",
                Some(Constraint::StructuralTag(call_tag(&[plain, tagged], false))),
            ),
            (
                "schema-xgrammar-lacks",
                Some(Constraint::JsonSchema(
                    r#"{"type":"integer","multipleOf":3}"#.to_string(),
                )),
            ),
        ] {
            let request = vllm::GenerateRequest {
                request_id: id.to_string(),
                input: Some(vllm::generate_request::Input::Tokenized(
                    vllm::TokenizedInput {
                        original_text: String::new(),
                        input_ids: vec![1, 2, 3],
                    },
                )),
                sampling_params: Some(vllm::SamplingParams {
                    max_tokens: Some(8),
                    constraint,
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            };
            let outcome = client.generate_vllm_streams(request).await;
            let refused_at = match id {
                "required-call-unenforceable" | "auto-tag-unenforceable" => Some((
                    "uniqueItems",
                    "`/format/tags/1/content/json_schema/properties/tags`",
                    Some("tagged"),
                )),
                "named-call-unenforceable" => Some((
                    "minLength/maxLength beside pattern or format",
                    "`/format/tags/0/content/json_schema/properties/code`",
                    Some("bounded"),
                )),
                "schema-xgrammar-lacks" => Some(("multipleOf", "its root", None)),
                _ => None,
            };
            if let Some((keyword, place, tool)) = refused_at {
                let status = outcome.err().expect("refused");
                assert_eq!(status.code(), Code::InvalidArgument, "{id}");
                let message = status.message();
                let call = tool.map_or(String::new(), |tool| {
                    format!(
                        " (inside the tag that begins `<tool_call>\\n{{\"name\": \"{tool}\", \
                         \"arguments\": `)"
                    )
                });
                assert!(
                    message.contains(&format!("`{keyword}` at {place}{call}")),
                    "{id}: {message}"
                );
                continue;
            }
            streams.push(outcome.expect("generate"));
            let EngineInbound::Add(engine_request) = engine.recv().await.expect("inbound") else {
                panic!("{id}: expected an add request");
            };
            assert_eq!(
                engine_request.request_id, id,
                "{id}: another request reached the engine"
            );
            if id == "auto-call" {
                assert!(
                    engine_request
                        .sampling_params
                        .and_then(|sp| sp.structured_outputs)
                        .is_none(),
                    "{id}: an auto call carries no constraint"
                );
                continue;
            }
            let structured = engine_request
                .sampling_params
                .and_then(|sp| sp.structured_outputs)
                .expect("structured outputs");
            let settled = *engine_backend.get_or_insert(structured.backend);
            assert_eq!(
                structured.backend, settled,
                "{id}: stamped for a backend the engine does not run"
            );
            if id == "choice" {
                assert!(
                    matches!(
                        structured.constraint,
                        StructuredOutputConstraint::Grammar(_)
                    ),
                    "{id}: {:?}",
                    structured.constraint
                );
            }
        }
        assert_eq!(engine_backend, Some(StructuredOutputBackend::Xgrammar));
        drop(streams);
    }

    #[tokio::test]
    async fn connect_rejects_a_runtime_without_a_zmq_adapter_before_the_handshake() {
        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let Err(error) = ZmqEngineClient::connect(
            &ep("hs.sock"),
            &ep("in.sock"),
            &ep("out.sock"),
            1,
            "m".to_string(),
            EosTokenIds::default(),
            RuntimeType::Mlx,
            Duration::from_secs(600),
        )
        .await
        else {
            panic!("MLX has no ZMQ engine adapter");
        };
        assert!(
            error.to_string().contains("no engine implementation"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn tokenspeed_connect_rejects_opaque_generation_identities() {
        use engine_zmq_client::{
            mock_engine::{connect_to_frontend, default_ready_response},
            EngineId,
        };

        let explicit = || {
            vec![
                "add".to_string(),
                "abort".to_string(),
                "control".to_string(),
            ]
        };
        for (specs, named) in [
            (
                vec![
                    (EngineId::from_engine_index(4), 0_u32, Vec::new()),
                    (EngineId::from(b"opaque-r1"), 1, Vec::new()),
                ],
                EngineId::from(b"opaque-r1"),
            ),
            (
                vec![
                    (EngineId::from_engine_index(1), 1_u32, Vec::new()),
                    (EngineId::from(b"opaque-r0"), 0, Vec::new()),
                ],
                EngineId::from(b"opaque-r0"),
            ),
            (
                vec![
                    (EngineId::from(b"opaque-a"), 0_u32, Vec::new()),
                    (EngineId::from(b"opaque-b"), 1, Vec::new()),
                ],
                EngineId::from(b"opaque-a"),
            ),
            (
                vec![(EngineId::from(b"opaque-solo"), 0_u32, explicit())],
                EngineId::from(b"opaque-solo"),
            ),
        ] {
            let count = specs.len();
            let dir = tempfile::tempdir().unwrap();
            let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let peers = futures::future::join_all(specs.into_iter().map(|(id, rank, kinds)| {
                connect_to_frontend(
                    &hs,
                    id,
                    EngineCoreReadyResponse {
                        data_parallel_size: count as u64,
                        data_parallel_rank: rank,
                        request_types: kinds,
                        ..default_ready_response()
                    },
                )
            }));
            tokio::pin!(peers);
            let connect = ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                count,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10),
            );
            tokio::pin!(connect);
            let result = tokio::select! {
                result = &mut connect => result,
                _ = &mut peers => connect.await,
            };
            let Err(err) = result else {
                panic!("opaque TokenSpeed generation peer must be rejected at connect");
            };
            let msg = err.to_string();
            assert!(msg.contains("non-indexed ZMQ identity"), "{msg}");
            assert!(
                !msg.contains("unexpected startup handshake message"),
                "{msg}"
            );
            assert!(
                msg.contains(&format!("{named:?}")),
                "{named:?} not named: {msg}"
            );
        }
    }

    #[tokio::test]
    async fn tokenspeed_connect_accepts_and_dispatches_to_opaque_encode_only_peer() {
        use engine_zmq_client::{
            mock_engine::{connect_to_frontend, default_ready_response},
            EngineId,
        };

        use crate::tokenspeed::tests::encode_proto;

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let ready = EngineCoreReadyResponse {
            num_gpu_blocks: 0,
            request_types: vec!["encode".to_string()],
            ..default_ready_response()
        };
        let (client, engine) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                1,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10),
            ),
            connect_to_frontend(&hs, EngineId::from(b"opaque-enc"), ready),
        );
        let client = client.expect("opaque encode-only TokenSpeed peer connects");
        let (mut engine_in, _engine_out) = engine.expect("mock encode peer").split();

        let rendezvous = EncodeRendezvous {
            bootstrap_host: "127.0.0.1".to_string(),
            bootstrap_port: 9000,
        };
        client
            .encode_tokenspeed(encode_proto(41), &rendezvous)
            .await
            .expect("encode dispatches to opaque peer");
        let frames = engine_in.recv_frames().await.expect("encode frame arrives");
        assert_eq!(
            TokenSpeedRequestType::from_frame(frames[0].as_ref()),
            Some(TokenSpeedRequestType::Encode)
        );
    }

    #[tokio::test]
    async fn tokenspeed_opaque_encoder_groups_report_each_ranks_own_load() {
        use engine_zmq_client::{
            codec::encode_msgpack, protocol::tokenspeed::output::BatchTokenIDOutSlim,
        };

        let cases = [
            (
                "mixed",
                [
                    (EngineId::from_engine_index(4), 1u32, 4u32, 11u64),
                    (EngineId::from(b"enc-b"), 0, 0, 3),
                ],
            ),
            (
                "all-opaque",
                [
                    (EngineId::from(b"enc-a"), 1, 1, 9),
                    (EngineId::from(b"enc-b"), 0, 0, 2),
                ],
            ),
        ];

        for (label, peers) in &cases {
            let dir = tempfile::tempdir().unwrap();
            let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let ready = |rank: u32| EngineCoreReadyResponse {
                num_gpu_blocks: 0,
                data_parallel_rank: rank,
                request_types: vec![REQUEST_KIND_ENCODE.to_string()],
                ..default_ready_response()
            };
            let (client, first, second) = tokio::join!(
                ZmqEngineClient::connect(
                    &hs,
                    &inp,
                    &out,
                    2,
                    "test-model".into(),
                    EosTokenIds::default(),
                    RuntimeType::TokenSpeed,
                    Duration::from_secs(10),
                ),
                connect_to_frontend(&hs, peers[0].0.clone(), ready(peers[0].1)),
                connect_to_frontend(&hs, peers[1].0.clone(), ready(peers[1].1)),
            );
            let client = client.expect("connect");
            let mut updates = client.load_updates();
            let mut engines = [first.expect("first peer"), second.expect("second peer")];
            for (engine, (_, _, wire_index, running)) in engines.iter_mut().zip(peers) {
                updates.borrow_and_update();
                let batch = BatchTokenIDOutSlim {
                    engine_index: *wire_index,
                    num_running: *running,
                    kv_total_pages: 1,
                    ..Default::default()
                };
                engine
                    .send_output(vec![bytes::Bytes::from(encode_msgpack(&batch).unwrap())])
                    .await
                    .unwrap();
                tokio::time::timeout(Duration::from_secs(2), updates.changed())
                    .await
                    .unwrap_or_else(|_| {
                        panic!(
                            "{label}: wire_index {wire_index} load report did not wake load_updates"
                        )
                    })
                    .expect("load_updates channel stays open");
            }
            tokio::time::timeout(Duration::from_secs(5), async {
                while !client.get_loads_by_rank().lists_every_rank() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .unwrap_or_else(|_| {
                panic!(
                    "{label}: expected all ranks to report load, got {:?}",
                    client.get_loads_by_rank()
                )
            });

            let loads: Vec<(i32, i32)> = client
                .get_loads_by_rank()
                .loads
                .iter()
                .map(|row| (row.dp_rank, row.num_running_reqs))
                .collect();
            let mut expected: Vec<(i32, i32)> = peers
                .iter()
                .map(|(_, rank, _, running)| (*rank as i32, *running as i32))
                .collect();
            expected.sort_unstable_by_key(|&(rank, _)| rank);
            assert_eq!(loads, expected, "{label}: get_loads_by_rank");
            for (rank, expected_running) in expected {
                let sample = client
                    .rank_load_sample_by_rank(rank as u32)
                    .unwrap_or_else(|| panic!("{label}: rank {rank} sample missing"));
                assert_eq!(
                    sample.snapshot.num_running_reqs, expected_running,
                    "{label}"
                );
                assert_eq!(
                    client
                        .ready_response_for_rank(rank as u32)
                        .map(|r| r.data_parallel_rank),
                    Some(rank as u32),
                    "{label}: ready_response_for_rank({rank})"
                );
            }
        }

        // Key collision (indexed 1 at rank 0, opaque enc-b at rank 1 -> both wire key 1):
        // READY responses stay addressable by declared rank while colliding load batches are dropped.
        {
            let dir = tempfile::tempdir().unwrap();
            let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let ready = |rank: u32, tokens: u64| EngineCoreReadyResponse {
                num_gpu_blocks: 0,
                data_parallel_rank: rank,
                kv_cache_size_tokens: Some(tokens),
                request_types: vec![REQUEST_KIND_ENCODE.to_string()],
                ..default_ready_response()
            };
            let (client, mut indexed, mut opaque) = tokio::join!(
                ZmqEngineClient::connect(
                    &hs,
                    &inp,
                    &out,
                    2,
                    "test-model".into(),
                    EosTokenIds::default(),
                    RuntimeType::TokenSpeed,
                    Duration::from_secs(10),
                ),
                connect_to_frontend(&hs, EngineId::from_engine_index(1), ready(0, 10_000)),
                connect_to_frontend(&hs, EngineId::from(b"enc-b"), ready(1, 20_000)),
            );
            let client = client.expect("connect colliding TokenSpeed group");
            assert_eq!(
                client
                    .ready_response_for_rank(0)
                    .and_then(|r| r.kv_cache_size_tokens),
                Some(10_000),
                "colliding TokenSpeed rank 0 keeps its READY response"
            );
            assert_eq!(
                client
                    .ready_response_for_rank(1)
                    .and_then(|r| r.kv_cache_size_tokens),
                Some(20_000),
                "colliding TokenSpeed rank 1 keeps its READY response"
            );
            let indexed = indexed.as_mut().expect("indexed peer");
            let opaque = opaque.as_mut().expect("opaque peer");
            for (peer, running) in [(indexed, 5u64), (opaque, 8)] {
                let batch = BatchTokenIDOutSlim {
                    engine_index: 1,
                    num_running: running,
                    kv_total_pages: 1,
                    ..Default::default()
                };
                let frame = bytes::Bytes::from(encode_msgpack(&batch).unwrap());
                send_output_past_dispatcher(&client, peer, frame).await;
            }
            assert!(client.get_loads_by_rank().loads.is_empty());
            assert!(client.rank_load_sample_by_rank(0).is_none());
            assert!(client.rank_load_sample_by_rank(1).is_none());
            assert!(client.engine_load(1).is_none());
        }
    }

    #[tokio::test]
    async fn tokenspeed_mixed_non_permutation_encoder_group_omits_misattributed_load() {
        use engine_zmq_client::{
            codec::{decode_value, encode_msgpack},
            protocol::tokenspeed::output::BatchTokenIDOutSlim,
        };

        use crate::tokenspeed::tests::encode_proto;

        for (label, opaque_rank, indexed_rank) in [
            ("duplicate-rank-0", 0u32, 0u32),
            ("out-of-range-rank-2", 2, 0),
            ("missing-rank-1", 0, 2),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let ready = |rank: u32, tokens: u64| EngineCoreReadyResponse {
                num_gpu_blocks: 0,
                data_parallel_rank: rank,
                kv_cache_size_tokens: Some(tokens),
                request_types: vec![REQUEST_KIND_ENCODE.to_string()],
                ..default_ready_response()
            };
            let (client, mut opaque, mut indexed) = tokio::join!(
                ZmqEngineClient::connect(
                    &hs,
                    &inp,
                    &out,
                    2,
                    "test-model".into(),
                    EosTokenIds::default(),
                    RuntimeType::TokenSpeed,
                    Duration::from_secs(10),
                ),
                connect_to_frontend(&hs, EngineId::from(b"enc-a"), ready(opaque_rank, 10_000)),
                connect_to_frontend(
                    &hs,
                    EngineId::from_engine_index(120),
                    ready(indexed_rank, 20_000),
                ),
            );
            let client = client.expect("connect mixed non-permutation TokenSpeed group");
            let opaque = opaque.as_mut().expect("opaque peer");
            let indexed = indexed.as_mut().expect("indexed peer");

            for (peer, wire_index, running) in [
                (&mut *indexed, 120u32, 9u64),
                (&mut *opaque, opaque_rank, 4),
            ] {
                let batch = BatchTokenIDOutSlim {
                    engine_index: wire_index,
                    num_running: running,
                    kv_total_pages: 1,
                    ..Default::default()
                };
                let frame = bytes::Bytes::from(encode_msgpack(&batch).unwrap());
                send_output_past_dispatcher(&client, peer, frame).await;
            }

            let loads = client.get_loads_by_rank();
            assert!(
                loads.loads.is_empty(),
                "{label}: non-permutation mixed group must omit rank loads, got {:?}",
                loads.loads
            );
            assert_eq!(loads.dp_rank_count, 2, "{label}: dp_rank_count");
            assert_eq!(loads.verified_dp_rank_count(), None, "{label}: unverified");
            assert!(client.rank_load_sample_by_rank(0).is_none(), "{label}");
            assert!(client.rank_load_sample_by_rank(1).is_none(), "{label}");
            assert!(client.load_rank_indices(None).is_empty(), "{label}");
            assert_eq!(client.rank_of_engine(120), None, "{label}");
            assert!(client.engine_load(120).is_none(), "{label}");
            assert!(client.engine_load(opaque_rank).is_none(), "{label}");
            assert!(client.ready_response_for_rank(0).is_none(), "{label}");
            assert!(client.ready_response_for_rank(1).is_none(), "{label}");

            let rendezvous = EncodeRendezvous {
                bootstrap_host: "127.0.0.1".to_string(),
                bootstrap_port: 9000,
            };
            client
                .encode_tokenspeed(encode_proto(40), &rendezvous)
                .await
                .expect("residue 0 dispatches to opaque peer");
            client
                .encode_tokenspeed(encode_proto(41), &rendezvous)
                .await
                .expect("residue 1 dispatches to indexed peer");
            let opaque_frames = tokio::time::timeout(Duration::from_secs(5), opaque.recv_request())
                .await
                .expect("opaque peer receives residue-0 encode")
                .expect("opaque frame ok");
            let indexed_frames =
                tokio::time::timeout(Duration::from_secs(5), indexed.recv_request())
                    .await
                    .expect("indexed peer receives residue-1 encode")
                    .expect("indexed frame ok");
            for (peer_label, frames, expected_room) in [
                ("opaque", &opaque_frames, 40i64),
                ("indexed", &indexed_frames, 41i64),
            ] {
                assert_eq!(
                    TokenSpeedRequestType::from_frame(frames[0].as_ref()),
                    Some(TokenSpeedRequestType::Encode),
                    "{label}: {peer_label} request type"
                );
                let payload = decode_value(&frames[1]).expect("decode encode request payload");
                assert_eq!(
                    payload[6].as_i64(),
                    Some(expected_room),
                    "{label}: {peer_label} bootstrap_room"
                );
            }
        }
    }

    async fn send_output_past_dispatcher(
        client: &ZmqEngineClient,
        peer: &mut MockEngine,
        frame: bytes::Bytes,
    ) {
        for _ in 0..2 {
            let before = client.last_output_at();
            peer.send_output(vec![frame.clone()]).await.unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                while client.last_output_at() <= before {
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            })
            .await
            .expect("dispatcher observed output batch");
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }

    #[tokio::test]
    async fn opaque_non_tokenspeed_peers_do_not_admit_loads_by_declared_rank() {
        use engine_zmq_client::{
            codec::encode_msgpack,
            protocol::vllm::{
                output::{EngineCoreOutputs, RequestBatchOutputs},
                stats::SchedulerStats,
            },
        };

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (client, mut a, mut b) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                2,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            connect_to_frontend(&hs, EngineId::from(b"vllm-a"), default_ready_response()),
            connect_to_frontend(&hs, EngineId::from(b"vllm-b"), default_ready_response()),
        );
        let client = client.expect("connect opaque vLLM pair");
        let a = a.as_mut().expect("vllm-a");
        let b = b.as_mut().expect("vllm-b");
        for (peer, running) in [(a, 4u64), (b, 7)] {
            let batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                scheduler_stats: Some(SchedulerStats {
                    num_running_reqs: running,
                    kv_cache_usage: 0.5,
                    ..Default::default()
                }),
                ..Default::default()
            });
            let frame = bytes::Bytes::from(encode_msgpack(&batch).unwrap());
            send_output_past_dispatcher(&client, peer, frame).await;
        }
        assert!(
            client.engine_load(0).is_none(),
            "opaque vLLM peers must not admit index-0 load by rank"
        );
        assert!(client.get_loads().loads.is_empty());
    }

    #[test]
    fn each_dialect_names_the_cache_partition_fields_it_forwards() {
        for (runtime, fields) in [
            (RuntimeType::Vllm, Some("cache_salt")),
            (RuntimeType::Unspecified, Some("cache_salt")),
            (RuntimeType::Sglang, Some("cache_salt,extra_key")),
            (RuntimeType::TokenSpeed, None),
            (RuntimeType::Trtllm, None),
            (RuntimeType::Mlx, None),
        ] {
            assert_eq!(
                ZmqDialect::for_runtime(runtime).and_then(ZmqDialect::cache_partition_fields),
                fields,
                "{runtime}"
            );
        }
    }

    #[tokio::test]
    async fn a_direct_zmq_vllm_worker_advertises_the_cache_partition_fields() {
        use smg_grpc_client::engine_labels::ServerInfo;

        let (client, _engine, _dir) = connected_pair(RuntimeType::Vllm).await;
        let ZmqServerInfo::Vllm(info) = client.server_info() else {
            panic!("expected vLLM server info");
        };
        let labels = ServerInfo::Vllm(info).to_labels();
        assert_eq!(
            labels.get("cache_partition_fields").map(String::as_str),
            Some("cache_salt")
        );
    }

    async fn connected_ranks(dir: &Path, count: usize) -> (ZmqEngineClient, Vec<MockEngine>) {
        connected_ranks_with_eos(dir, count, EosTokenIds::default()).await
    }

    async fn connected_ranks_with_eos(
        dir: &Path,
        count: usize,
        eos: EosTokenIds,
    ) -> (ZmqEngineClient, Vec<MockEngine>) {
        let ep = |name: &str| format!("ipc://{}", dir.join(name).display());
        let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let ranks = (0..count as u32).map(|rank| {
            connect_to_frontend(
                &handshake,
                EngineId::from_engine_index(rank),
                EngineCoreReadyResponse {
                    cache_trace_epochs: vec![format!("capture-{rank}")],
                    ..default_ready_response()
                },
            )
        });
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &handshake,
                &input,
                &output,
                count,
                "org/repo".to_string(),
                eos,
                RuntimeType::Vllm,
                Duration::from_secs(10)
            ),
            futures::future::join_all(ranks),
        );
        let engines = engines
            .into_iter()
            .map(|engine| engine.expect("mock engine"))
            .collect();
        (client.expect("adapter connect"), engines)
    }

    async fn tokenspeed_ranks(dir: &Path, ready: Vec<EngineCoreReadyResponse>) -> ZmqEngineClient {
        std::fs::create_dir_all(dir).unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.join(name).display());
        let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let count = ready.len();
        let ranks = ready.into_iter().enumerate().map(|(rank, ready)| {
            connect_to_frontend(&handshake, EngineId::from_engine_index(rank as u32), ready)
        });
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &handshake,
                &input,
                &output,
                count,
                "org/repo".to_string(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10)
            ),
            futures::future::join_all(ranks),
        );
        for engine in engines {
            engine.expect("mock engine");
        }
        client.expect("adapter connect")
    }

    #[tokio::test]
    async fn a_load_read_of_every_engine_searches_the_engine_list_for_none() {
        use engine_zmq_client::{
            codec::encode_msgpack, protocol::tokenspeed::output::BatchTokenIDOutSlim,
        };

        let mut compared_by_both_reads = Vec::new();
        for count in [2_u32, 8, 32] {
            let dir = tempfile::tempdir().unwrap();
            let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
            let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let ranks = (0..count).map(|index| {
                connect_to_frontend(
                    &handshake,
                    EngineId::from_engine_index(index),
                    EngineCoreReadyResponse {
                        data_parallel_rank: count - 1 - index,
                        ..default_ready_response()
                    },
                )
            });
            let (client, engines) = tokio::join!(
                ZmqEngineClient::connect(
                    &handshake,
                    &input,
                    &output,
                    count as usize,
                    "org/repo".to_string(),
                    EosTokenIds::default(),
                    RuntimeType::TokenSpeed,
                    Duration::from_secs(10)
                ),
                futures::future::join_all(ranks),
            );
            let client = client.expect("adapter connect");
            assert_eq!(
                client.get_loads().dp_rank_count,
                i32::try_from(count).unwrap()
            );
            assert_eq!(client.get_loads().verified_dp_rank_count(), None);
            assert_eq!(client.get_loads_by_rank().verified_dp_rank_count(), None);
            let mut engines: Vec<MockEngine> = engines
                .into_iter()
                .map(|engine| engine.expect("mock engine"))
                .collect();
            for (index, engine) in (0..count).zip(&mut engines) {
                let report = BatchTokenIDOutSlim {
                    engine_index: index,
                    num_running: u64::from(index) + 1,
                    kv_total_pages: 1,
                    ..Default::default()
                };
                engine
                    .send_output(vec![bytes::Bytes::from(encode_msgpack(&report).unwrap())])
                    .await
                    .unwrap();
            }
            tokio::time::timeout(Duration::from_secs(10), async {
                while (0..count).any(|index| client.engine_load(index).is_none()) {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .expect("every load report arrives");

            let running_of = |index: u32| i32::try_from(index).unwrap() + 1;
            let entries = |read: WorkerLoadResponse| -> Vec<(i32, i32)> {
                assert_eq!(read.dp_rank_count, i32::try_from(count).unwrap());
                assert_eq!(read.verified_dp_rank_count(), Some(count));
                read.loads
                    .iter()
                    .map(|load| (load.dp_rank, load.num_running_reqs))
                    .collect()
            };
            let compared = || client.meta.engines_compared.swap(0, Ordering::Relaxed);
            compared();
            let listed: Vec<u32> = client
                .engines()
                .iter()
                .filter_map(|engine| engine.engine_id.engine_index())
                .collect();
            assert_eq!(
                entries(client.get_loads()),
                listed
                    .iter()
                    .map(|&index| (i32::try_from(index).unwrap(), running_of(index)))
                    .collect::<Vec<_>>(),
                "{count} engines by the list"
            );
            assert_eq!(
                entries(client.get_loads_by_rank()),
                (0..count)
                    .map(|rank| (i32::try_from(rank).unwrap(), running_of(count - 1 - rank)))
                    .collect::<Vec<_>>(),
                "{count} engines by rank"
            );
            let by_rank = client.get_loads_by_rank();
            let indices = client.load_rank_indices(None);
            assert_eq!(indices.len(), count as usize);
            for (rank, index) in indices {
                let pin = usize::try_from(rank).unwrap();
                assert_eq!(client.load_rank_indices(Some(pin)), [(rank, index)]);
                let (_, received_at) = client.engine_load_observation(index).unwrap();
                assert_eq!(by_rank.loads[pin].sampled_at, Some(received_at));
            }
            let sample = client.rank_load_sample_by_rank(0).expect("reported rank 0");
            assert_eq!(
                (
                    sample.snapshot.dp_rank,
                    sample.snapshot.num_running_reqs,
                    Some(sample.received_at)
                ),
                (0, running_of(count - 1), by_rank.loads[0].sampled_at)
            );
            assert!(client.rank_load_sample_by_rank(count).is_none());
            compared_by_both_reads.push((count, compared()));

            let last = *listed.last().unwrap();
            assert_eq!(
                client.rank_load(last).map(|load| load.num_running_reqs),
                Some(running_of(last))
            );
            assert_eq!(compared(), listed.len(), "{count} engines, the last");
            assert!(client.rank_load(count).is_none());
            assert_eq!(compared(), listed.len(), "{count} engines, no engine");
        }
        assert_eq!(compared_by_both_reads, [(2, 0), (8, 0), (32, 0)]);
    }

    #[tokio::test]
    async fn partial_zmq_get_loads_reports_expected_connected_rank_count() {
        use engine_zmq_client::{
            codec::encode_msgpack, protocol::tokenspeed::output::BatchTokenIDOutSlim,
        };

        let count = 4_u32;
        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let ranks = (0..count).map(|i| {
            connect_to_frontend(
                &hs,
                EngineId::from_engine_index(i),
                EngineCoreReadyResponse {
                    data_parallel_rank: i,
                    ..default_ready_response()
                },
            )
        });
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                count as usize,
                "org/repo".into(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10),
            ),
            futures::future::join_all(ranks),
        );
        let client = client.expect("adapter connect");
        let mut engines: Vec<MockEngine> = engines.into_iter().map(Result::unwrap).collect();
        async fn send_idle(engine: &mut MockEngine, engine_index: u32) {
            let msg = BatchTokenIDOutSlim {
                engine_index,
                kv_total_pages: 1,
                ..Default::default()
            };
            let bytes = bytes::Bytes::from(encode_msgpack(&msg).unwrap());
            engine.send_output(vec![bytes]).await.unwrap();
        }

        send_idle(&mut engines[0], 0).await;
        tokio::time::timeout(Duration::from_secs(10), async {
            while client.engine_load(0).is_none() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("rank 0 load arrives");
        for read in [client.get_loads(), client.get_loads_by_rank()] {
            assert_eq!(
                (
                    read.loads.len(),
                    read.dp_rank_count,
                    read.lists_every_rank()
                ),
                (1, 4, false)
            );
        }

        for (i, engine) in (1..count).zip(&mut engines[1..]) {
            send_idle(engine, i).await;
        }
        tokio::time::timeout(Duration::from_secs(10), async {
            while (0..count).any(|i| client.engine_load(i).is_none()) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("all rank loads arrive");
        assert!(client.get_loads().lists_every_rank());
        assert!(client.get_loads_by_rank().lists_every_rank());
    }

    #[test]
    fn the_declared_role_is_read_as_a_worker_type() {
        let declaring = |role: Option<&str>| EngineCoreReadyResponse {
            disaggregation_mode: role.map(str::to_string),
            ..default_ready_response()
        };
        for whole in [None, Some("null"), Some("")] {
            assert_eq!(
                declared_worker_type(&declaring(whole)),
                Some(WorkerType::Regular),
                "{whole:?}"
            );
        }
        assert_eq!(
            declared_worker_type(&declaring(Some("prefill"))),
            Some(WorkerType::Prefill)
        );
        assert_eq!(
            declared_worker_type(&declaring(Some("decode"))),
            Some(WorkerType::Decode)
        );
        assert_eq!(
            declared_worker_type(&declaring(Some("encode"))),
            Some(WorkerType::Encode)
        );
        for unknown in ["verifier", "Decode", "PREFILL", "regular"] {
            assert_eq!(
                declared_worker_type(&declaring(Some(unknown))),
                None,
                "{unknown}"
            );
        }
    }

    #[tokio::test]
    async fn a_worker_connects_only_to_engines_of_its_registered_role() {
        let declaring = |role: Option<&str>| EngineCoreReadyResponse {
            request_types: vec!["add".into(), "abort".into(), "control".into()],
            disaggregation_mode: role.map(str::to_string),
            ..default_ready_response()
        };
        let rendezvous = |role: Option<&str>| EngineCoreReadyResponse {
            bootstrap_host: Some("10.0.0.7".to_string()),
            bootstrap_port: Some(8998),
            ..declaring(role)
        };
        let dir = tempfile::tempdir().unwrap();
        let prefill = tokenspeed_ranks(
            &dir.path().join("p"),
            vec![rendezvous(Some("prefill")), rendezvous(Some("prefill"))],
        )
        .await;
        prefill
            .check_declared_role(WorkerType::Prefill)
            .expect("prefill engines");
        let error = prefill.check_declared_role(WorkerType::Decode).unwrap_err();
        assert!(
            error.contains("declared disaggregation role prefill") && error.contains("as decode"),
            "{error}"
        );
        let error = prefill
            .check_declared_role(WorkerType::Regular)
            .unwrap_err();
        assert!(error.contains("as a regular worker"), "{error}");

        let mixed = tokenspeed_ranks(
            &dir.path().join("m"),
            vec![declaring(Some("decode")), declaring(Some("prefill"))],
        )
        .await;
        let error = mixed.check_declared_role(WorkerType::Decode).unwrap_err();
        assert!(
            error.contains("declared disaggregation role prefill"),
            "{error}"
        );

        let whole = tokenspeed_ranks(&dir.path().join("w"), vec![declaring(None)]).await;
        whole
            .check_declared_role(WorkerType::Regular)
            .expect("a whole-request engine");
        let error = whole.check_declared_role(WorkerType::Prefill).unwrap_err();
        assert!(error.contains("none (whole requests)"), "{error}");

        let unknown =
            tokenspeed_ranks(&dir.path().join("k"), vec![declaring(Some("verifier"))]).await;
        let error = unknown
            .check_declared_role(WorkerType::Regular)
            .unwrap_err();
        assert!(
            error.contains("declared disaggregation role verifier")
                && error.contains("as a regular worker"),
            "{error}"
        );
        assert!(unknown.check_declared_role(WorkerType::Prefill).is_err());

        let unplaced =
            tokenspeed_ranks(&dir.path().join("u"), vec![declaring(Some("prefill"))]).await;
        let error = unplaced
            .check_declared_role(WorkerType::Prefill)
            .unwrap_err();
        assert!(
            error.contains("declares no bootstrap address") && error.contains("as prefill"),
            "{error}"
        );
        let silent = tokenspeed_ranks(&dir.path().join("s"), vec![default_ready_response()]).await;
        let error = silent.check_declared_role(WorkerType::Prefill).unwrap_err();
        assert!(error.contains("declares no bootstrap address"), "{error}");
        silent
            .check_declared_role(WorkerType::Decode)
            .expect("an engine that declares nothing serves a decode worker");

        let error = silent.check_declared_role(WorkerType::Encode).unwrap_err();
        assert!(
            error.contains("lists no encode request") && error.contains("--servicer-impl python"),
            "{error}"
        );
        let scheduler =
            tokenspeed_ranks(&dir.path().join("e"), vec![declaring(Some("encode"))]).await;
        let error = scheduler
            .check_declared_role(WorkerType::Encode)
            .unwrap_err();
        assert!(error.contains("lists no encode request"), "{error}");
        let encoder = |bootstrap_host: Option<&str>| EngineCoreReadyResponse {
            request_types: vec!["encode".into()],
            disaggregation_mode: Some("encode".to_string()),
            bootstrap_host: bootstrap_host.map(str::to_string),
            bootstrap_port: Some(8998),
            ..default_ready_response()
        };
        let unplaced_encoder = tokenspeed_ranks(&dir.path().join("g"), vec![encoder(None)]).await;
        let error = unplaced_encoder
            .check_declared_role(WorkerType::Encode)
            .unwrap_err();
        assert!(
            error.contains("declares no bootstrap address") && error.contains("as encode"),
            "{error}"
        );
        let placed_encoder =
            tokenspeed_ranks(&dir.path().join("f"), vec![encoder(Some("10.0.0.9"))]).await;
        placed_encoder
            .check_declared_role(WorkerType::Encode)
            .expect("an encode worker that lists the encode request and declares its address");
    }

    #[tokio::test]
    async fn a_connection_keeps_what_its_ranks_declared() {
        let dir = tempfile::tempdir().unwrap();
        let encoder = tokenspeed_ranks(
            &dir.path().join("e"),
            vec![EngineCoreReadyResponse {
                request_types: vec!["encode".into()],
                ..default_ready_response()
            }],
        )
        .await;
        let Err(refused) = encoder
            .generate_tokenspeed_streams(tokenspeed_proto::GenerateRequest::default())
            .await
        else {
            panic!("an encode worker took a generate request");
        };
        assert_eq!(
            (refused.code(), refused.message()),
            (
                Code::FailedPrecondition,
                "Generate is unavailable on TokenSpeed encode workers"
            )
        );

        let numbered = |rank: u32| EngineCoreReadyResponse {
            data_parallel_rank: rank,
            ..default_ready_response()
        };
        let swapped = tokenspeed_ranks(&dir.path().join("s"), vec![numbered(1), numbered(0)]).await;
        assert_eq!(
            swapped.meta.tokenspeed.ranks,
            crate::tokenspeed::RankIndices::new(vec![1, 0]),
            "rank 0 is the engine that dialled in second"
        );
    }

    #[tokio::test]
    async fn an_rl_operation_rides_the_control_wire_with_its_routes_body() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::{control::ControlReplySlim, tokenspeed::request::TokenSpeedRequestType},
        };

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let ready = EngineCoreReadyResponse {
            positional_layouts: BTreeMap::from([(
                "ControlReplySlim".to_string(),
                ["call_id", "success", "message", "engine_index"]
                    .iter()
                    .map(ToString::to_string)
                    .collect(),
            )]),
            ..default_ready_response()
        };
        let (client, engine) = tokio::join!(
            ZmqEngineClient::connect(
                &handshake,
                &input,
                &output,
                1,
                "org/repo".to_string(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10)
            ),
            connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready),
        );
        let client = client.expect("adapter connect");
        let (mut engine_in, mut engine_out) = engine.expect("mock engine").split();
        let wait = Duration::from_secs(10);
        for (method, body, success) in [
            (
                "update_weights_from_mooncake",
                Some(serde_json::json!({"version": 7, "flush_cache": false})),
                true,
            ),
            ("continue_generation", None, false),
        ] {
            let (replies, ()) =
                tokio::join!(client.rl_control_call(method, body.clone(), wait), async {
                    let frames = engine_in.recv_frames().await.unwrap();
                    assert_eq!(
                        TokenSpeedRequestType::from_frame(frames[0].as_ref()),
                        Some(TokenSpeedRequestType::Control)
                    );
                    let (call_id, called, args): (i64, String, Vec<OpaqueValue>) =
                        decode_msgpack(frames[1].as_ref()).unwrap();
                    assert_eq!(called, method);
                    match &body {
                        Some(_) => {
                            let fields = args[0].as_map().expect("the body as a map");
                            assert!(fields.iter().any(|(key, value)| {
                                key.as_str() == Some("version") && *value == OpaqueValue::from(7i64)
                            }));
                            assert!(fields.iter().any(|(key, value)| {
                                key.as_str() == Some("flush_cache")
                                    && *value == OpaqueValue::Boolean(false)
                            }));
                        }
                        None => assert!(args.is_empty()),
                    }
                    let reply = ControlReplySlim {
                        call_id,
                        success,
                        message: (!success).then(|| "not paused".to_string()),
                        engine_index: 0,
                    };
                    engine_out
                        .send_frames(vec![bytes::Bytes::from(encode_msgpack(&reply).unwrap())])
                        .await
                        .unwrap();
                });
            let replies = replies.expect("one reply per rank");
            assert_eq!(replies.len(), 1);
            assert_eq!(replies[0].0, success);
            if !success {
                assert!(replies[0].1.contains("not paused"), "{replies:?}");
            }
        }
    }

    #[tokio::test]
    async fn an_rl_operation_on_a_wire_without_control_calls_is_refused_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let client = tokenspeed_ranks(&dir.path().join("n"), vec![default_ready_response()]).await;
        let mut ok = None;
        let error = client
            .rl_control_ranks("pause_generation", None, Duration::from_secs(1), &mut ok)
            .await
            .expect_err("refused");
        assert_eq!(error.code(), Code::Unimplemented);
        assert!(ok.is_none());
        assert!(
            error.message().contains("declares no control reply"),
            "{}",
            error.message()
        );
    }

    #[tokio::test]
    async fn tokenspeed_control_calls_ranks_reports_handshake_ranks_on_partial_failure_and_timeout()
    {
        async fn answer(engines: &mut [MockEngine], replies: [Option<(bool, Option<&str>)>; 2]) {
            use engine_zmq_client::{
                codec::{decode_msgpack, encode_msgpack},
                protocol::{control::ControlReplySlim, tokenspeed::request::TokenSpeedRequestType},
            };

            let ids: Vec<i64> = futures::future::join_all(engines.iter_mut().map(|e| async move {
                let frames = e.recv_request().await.unwrap();
                assert_eq!(
                    TokenSpeedRequestType::from_frame(frames[0].as_ref()),
                    Some(TokenSpeedRequestType::Control)
                );
                let (call_id, _, _): (i64, String, Vec<OpaqueValue>) =
                    decode_msgpack(frames[1].as_ref()).unwrap();
                call_id
            }))
            .await;
            for (idx, ((e, call_id), reply)) in engines.iter_mut().zip(ids).zip(replies).enumerate()
            {
                if let Some((success, message)) = reply {
                    let wire = ControlReplySlim {
                        call_id,
                        success,
                        message: message.map(str::to_string),
                        engine_index: idx as u32,
                    };
                    e.send_output(vec![bytes::Bytes::from(encode_msgpack(&wire).unwrap())])
                        .await
                        .unwrap();
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let ready = |dp_rank: u32| EngineCoreReadyResponse {
            data_parallel_rank: dp_rank,
            positional_layouts: BTreeMap::from([(
                "ControlReplySlim".to_string(),
                ["call_id", "success", "message", "engine_index"]
                    .iter()
                    .map(ToString::to_string)
                    .collect(),
            )]),
            ..default_ready_response()
        };
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &input,
                &output,
                2,
                "org/repo".to_string(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10),
            ),
            futures::future::join_all([
                connect_to_frontend(&hs, EngineId::from_engine_index(0), ready(1)),
                connect_to_frontend(&hs, EngineId::from_engine_index(1), ready(0)),
            ]),
        );
        let client = client.expect("adapter connect");
        let mut engines: Vec<MockEngine> = engines.into_iter().map(Result::unwrap).collect();

        let mut ok = None;
        let (res, ()) = tokio::join!(
            client.flush_cache_ranks(0.0, Duration::from_secs(5), &mut ok),
            answer(&mut engines, [Some((true, None)), Some((true, None))]),
        );
        assert!(res.unwrap().0);
        assert_eq!(ok, Some(vec![Some(1), Some(0)]));

        let mut ok = None;
        let (res, ()) = tokio::join!(
            client.flush_cache_ranks(0.0, Duration::from_secs(5), &mut ok),
            answer(
                &mut engines,
                [Some((true, None)), Some((false, Some("rank 0 busy")))]
            ),
        );
        let (success, msg) = res.unwrap();
        assert!(!success && msg.contains("rank 0 busy"));
        assert_eq!(ok, Some(vec![Some(1)]));

        let mut ok = None;
        let (res, ()) = tokio::join!(
            client.rl_control_ranks("flush_cache", None, Duration::from_secs(1), &mut ok),
            answer(&mut engines, [None, Some((true, None))]),
        );
        assert_eq!(res.unwrap_err().code(), Code::DeadlineExceeded);
        assert_eq!(ok, Some(vec![Some(0)]));

        let mut ok = None;
        let (res, ()) = tokio::join!(
            client.rl_control_ranks("flush_cache", None, Duration::from_secs(5), &mut ok),
            answer(
                &mut engines,
                [Some((false, Some("e1"))), Some((false, Some("e0")))]
            ),
        );
        assert_eq!(res.unwrap().iter().filter(|(ok, _)| *ok).count(), 0);
        assert_eq!(ok, Some(vec![]));

        let mut ok = None;
        let (res, ()) = tokio::join!(
            client.flush_cache_ranks(0.0, Duration::MAX, &mut ok),
            answer(&mut engines, [Some((true, None)), Some((true, None))]),
        );
        assert!(res.unwrap().0);
        assert_eq!(ok, Some(vec![Some(1), Some(0)]));

        // Non-contiguous / defaulted declared ranks: both peers declare dp_rank=0, so routing
        // rank must come from the handshake rank table (engine index 1 -> rank 1), not declared 0.
        let dir2 = tempfile::tempdir().unwrap();
        let ep2 = |name: &str| format!("ipc://{}", dir2.path().join(name).display());
        let (hs2, in2, out2) = (ep2("hs.sock"), ep2("in.sock"), ep2("out.sock"));
        let (client2, engines2) = tokio::join!(
            ZmqEngineClient::connect(
                &hs2,
                &in2,
                &out2,
                2,
                "org/repo".to_string(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10),
            ),
            futures::future::join_all([
                connect_to_frontend(&hs2, EngineId::from_engine_index(0), ready(0)),
                connect_to_frontend(&hs2, EngineId::from_engine_index(1), ready(0)),
            ]),
        );
        let client2 = client2.expect("adapter connect");
        let mut engines2: Vec<MockEngine> = engines2.into_iter().map(Result::unwrap).collect();
        let mut ok = None;
        let (res, ()) = tokio::join!(
            client2.flush_cache_ranks(0.0, Duration::from_secs(5), &mut ok),
            answer(
                &mut engines2,
                [Some((false, Some("busy 0"))), Some((true, None))]
            ),
        );
        assert!(!res.unwrap().0);
        assert_eq!(
            ok,
            Some(vec![Some(1)]),
            "defaulted declared rank 0 must resolve engine 1 via rank table to Some(1)"
        );
    }

    #[tokio::test]
    async fn tokenspeed_control_calls_ranks_bounds_queued_admission_and_drain_by_shared_deadline() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::{control::ControlReplySlim, tokenspeed::request::TokenSpeedRequestType},
        };

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let ready = |dp_rank: u32| EngineCoreReadyResponse {
            data_parallel_rank: dp_rank,
            positional_layouts: BTreeMap::from([(
                "ControlReplySlim".to_string(),
                ["call_id", "success", "message", "engine_index"]
                    .iter()
                    .map(ToString::to_string)
                    .collect(),
            )]),
            ..default_ready_response()
        };
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &input,
                &output,
                2,
                "org/repo".to_string(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10),
            ),
            futures::future::join_all([
                connect_to_frontend(&hs, EngineId::from_engine_index(0), ready(0)),
                connect_to_frontend(&hs, EngineId::from_engine_index(1), ready(1)),
            ]),
        );
        let client = client.expect("adapter connect");
        let mut engines: Vec<MockEngine> = engines.into_iter().map(Result::unwrap).collect();
        let ZmqBackend::TokenSpeed(ref inner) = client.backend else {
            panic!("expected TokenSpeed backend");
        };
        let rank0_id = inner.engines()[0].engine_id.clone();
        // Admission-only writes (no engine reply awaited) prove backpressure actually blocks the
        // input writer before `rl_control_ranks` starts.
        let stalls = futures::future::join_all((0..3).map(|_| {
            inner.send_typed(
                &rank0_id,
                TokenSpeedRequestType::Control.to_frame(),
                vec![0u8; 32 << 20],
                Vec::new(),
            )
        }));
        tokio::pin!(stalls);
        tokio::select! {
            biased;
            _ = &mut stalls => panic!("stall writes must block on backpressure while rank 0 is unread"),
            () = tokio::time::sleep(Duration::from_millis(20)) => {}
        }

        let budget = Duration::from_millis(1000);
        let queue_delay = Duration::from_millis(300);
        let mut ok = None;
        let ((result, elapsed), ()) = tokio::join!(
            async {
                let started = Instant::now();
                let res = tokio::time::timeout(
                    Duration::from_millis(1200),
                    client.rl_control_ranks("flush_cache", None, budget, &mut ok),
                )
                .await;
                (res, started.elapsed())
            },
            async {
                tokio::select! {
                    biased;
                    _ = &mut stalls => panic!("stall writes must stay blocked until rank 0 drains"),
                    () = tokio::time::sleep(queue_delay) => {}
                }
                for _ in 0..3 {
                    let frames = engines[0].recv_request().await.unwrap();
                    assert_eq!(
                        TokenSpeedRequestType::from_frame(frames[0].as_ref()),
                        Some(TokenSpeedRequestType::Control)
                    );
                }
                for res in tokio::time::timeout(Duration::from_secs(2), &mut stalls)
                    .await
                    .expect("stall writes must finish once rank 0 drains")
                {
                    res.expect("stall write ok");
                }
                let frames1 = engines[1].recv_request().await.unwrap();
                let (call_id1, _, _): (i64, String, Vec<OpaqueValue>) =
                    decode_msgpack(frames1[1].as_ref()).unwrap();
                let wire = ControlReplySlim {
                    call_id: call_id1,
                    success: true,
                    message: None,
                    engine_index: 1,
                };
                engines[1]
                    .send_output(vec![bytes::Bytes::from(encode_msgpack(&wire).unwrap())])
                    .await
                    .unwrap();
                let _frames0 = engines[0].recv_request().await.unwrap();
            }
        );
        let status = result
            .expect("control call must finish within the shared deadline")
            .expect_err("silent rank 0 must time out");
        assert_eq!(status.code(), Code::DeadlineExceeded);
        assert_eq!(
            ok,
            Some(vec![Some(1)]),
            "confirmed rank 1 must be retained across shared-deadline timeout"
        );
        assert!(
            elapsed >= budget && elapsed < Duration::from_millis(1200),
            "control call must bound write admission + drain to shared deadline ({budget:?}..1200ms): {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn cache_trace_epochs_include_all_connected_replicas() {
        let dir = tempfile::tempdir().unwrap();
        let (client, _engines) = connected_ranks(dir.path(), 2).await;
        assert_eq!(client.cache_trace_epochs(), vec!["capture-0", "capture-1"]);
    }

    #[tokio::test]
    async fn a_client_names_its_ranks_peer_endpoints_only_where_all_share_an_identity() {
        let stated = |said: [(u32, Option<&'static str>, Option<&'static str>); 2]| async move {
            let dir = tempfile::tempdir().unwrap();
            let ready = said.map(|(rank, endpoint, identity)| EngineCoreReadyResponse {
                data_parallel_rank: rank,
                peer_prefix_endpoint: endpoint.map(str::to_string),
                peer_prefix_identity: identity.map(str::to_string),
                ..default_ready_response()
            });
            let client = tokenspeed_ranks(dir.path(), ready.to_vec()).await;
            client.peer_prefix()
        };
        let shared = |endpoints: [&str; 2]| {
            let endpoints = endpoints.map(str::to_string).to_vec();
            Some((endpoints, "aa".to_string()))
        };
        let in_order = stated([(0, Some("a:1"), Some("aa")), (1, Some("a:1/1"), Some("aa"))]).await;
        assert_eq!(in_order, shared(["a:1", "a:1/1"]));
        let swapped = stated([(1, Some("a:1/1"), Some("aa")), (0, Some("a:1"), Some("aa"))]).await;
        assert_eq!(swapped, shared(["a:1", "a:1/1"]));
        let unusable_ranks =
            stated([(2, Some("a:1"), Some("aa")), (1, Some("a:2"), Some("aa"))]).await;
        assert_eq!(unusable_ranks, shared(["a:1", "a:2"]), "engine order");
        assert_eq!(
            stated([(0, Some("a:1"), Some("aa")), (1, Some("a:2"), Some("bb"))]).await,
            None
        );
        assert_eq!(
            stated([(0, Some("a:1"), Some("aa")), (1, None, Some("aa"))]).await,
            None
        );
        assert_eq!(
            stated([(0, Some("a:1"), Some("aa")), (1, Some(""), Some("aa"))]).await,
            None
        );
        assert_eq!(
            stated([(0, Some("a:1"), None), (1, Some("a:2"), None)]).await,
            None
        );
        assert_eq!(
            stated([(0, Some("a:1"), Some("")), (1, Some("a:2"), Some(""))]).await,
            None
        );
    }

    fn vllm_request(
        id: &str,
        constraint: Option<vllm::sampling_params::Constraint>,
        led: bool,
    ) -> vllm::GenerateRequest {
        vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![1, 2, 3],
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                constraint,
                grammar_from_first_token: led,
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        }
    }

    async fn next_add(engine: &mut MockEngine) -> EngineCoreRequest {
        let EngineInbound::Add(request) = engine.recv().await.expect("inbound") else {
            panic!("expected an add-request");
        };
        *request
    }

    #[tokio::test]
    async fn a_grammar_led_for_the_first_token_reaches_the_engine_with_its_gate_passed() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 1).await;
        let schema = || {
            Some(vllm::sampling_params::Constraint::JsonSchema(
                r#"{"type":"object"}"#.to_string(),
            ))
        };
        // The streams stay alive until the end: a dropped stream aborts its
        // engine-side request, and the abort would be the next inbound.
        let _led = client
            .generate_vllm(vllm_request("r1", schema(), true))
            .await
            .expect("submitted");
        assert_eq!(next_add(&mut engines[0]).await.reasoning_ended, Some(true));
        let _unshaped = client
            .generate_vllm(vllm_request("r2", schema(), false))
            .await
            .expect("submitted");
        assert_eq!(next_add(&mut engines[0]).await.reasoning_ended, None);
        let _free = client
            .generate_vllm(vllm_request("r3", None, true))
            .await
            .expect("submitted");
        assert_eq!(
            next_add(&mut engines[0]).await.reasoning_ended,
            None,
            "a request without a grammar carries nothing"
        );
    }

    #[tokio::test]
    async fn out_of_vocab_ids_never_reach_the_engine() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 1).await;
        let request = || vllm::GenerateRequest {
            request_id: "oov".to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![1, 2, 3],
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                logit_bias: [(999_999_999, 5.0)].into_iter().collect(),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };

        client.set_vocab_size(1000, None);
        let Err(status) = client.generate_vllm_streams(request()).await else {
            panic!("an out-of-vocab logit_bias key was accepted");
        };
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(status.message().contains("[999999999] in logit_bias"));
        let quiet = tokio::time::timeout(Duration::from_millis(200), engines[0].recv()).await;
        assert!(
            quiet.is_err(),
            "a refused request reached the engine: {quiet:?}"
        );

        client.set_vocab_size(0, None);
        assert!(client.generate_vllm_streams(request()).await.is_err());

        let dir = tempfile::tempdir().unwrap();
        let (unsized_client, mut engines) = connected_ranks(dir.path(), 1).await;
        unsized_client.set_vocab_size(0, None);
        let _streams = unsized_client
            .generate_vllm_streams(request())
            .await
            .expect("an unknown vocabulary skips the check");
        assert!(matches!(
            engines[0].recv().await.expect("inbound"),
            EngineInbound::Add(_)
        ));
    }

    #[tokio::test]
    async fn an_out_of_vocab_placeholder_id_passes_only_where_the_image_is() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 1).await;
        client.set_vocab_size(1000, Some(1000));
        let image = || vllm::MultimodalInputs {
            pixel_values: Some(vllm::TensorData {
                shape: vec![1, 4],
                dtype: "float32".to_string(),
                payload: Some(vllm::tensor_data::Payload::Inline(
                    [0.0f32, 1.0, 2.0, 3.0]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>()
                        .into(),
                )),
            }),
            im_token_id: Some(1000),
            mm_placeholders: vec![vllm::PlaceholderRange {
                offset: 1,
                length: 2,
            }],
            mm_hashes: vec!["h0".to_string()],
            batched_keys: vec!["pixel_values".to_string()],
            ..Default::default()
        };
        let scored = |input_ids: Vec<u32>, mm: vllm::MultimodalInputs, prompt_logprobs| {
            vllm::GenerateRequest {
                request_id: "mm".to_string(),
                input: Some(vllm::generate_request::Input::Tokenized(
                    vllm::TokenizedInput {
                        original_text: String::new(),
                        input_ids,
                    },
                )),
                mm_inputs: Some(mm),
                sampling_params: Some(vllm::SamplingParams {
                    max_tokens: Some(4),
                    prompt_logprobs,
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            }
        };
        let request = |input_ids, mm| scored(input_ids, mm, None);
        let identity = vllm::MultimodalInputs {
            pixel_values: None,
            batched_keys: Vec::new(),
            ..image()
        };

        let spoofed = vllm::MultimodalInputs {
            im_token_id: Some(999_999_999),
            ..image()
        };
        for (req, refusal) in [
            (
                request(vec![1000, 1000, 1000, 6], image()),
                "Token id 1000 is out of vocabulary",
            ),
            (
                request(vec![5, 1000, 1000, 6], identity),
                "Token id 1000 is out of vocabulary",
            ),
            (
                request(vec![5, 999_999_999, 999_999_999, 6], spoofed),
                "Token id 999999999 is out of vocabulary",
            ),
            (
                scored(vec![5, 1000, 1000, 6], image(), Some(0)),
                "prompt_logprobs cannot score token id 1000",
            ),
        ] {
            let Err(status) = client.generate_vllm_streams(req).await else {
                panic!("an out-of-vocab id was accepted ({refusal})");
            };
            assert_eq!(status.code(), Code::InvalidArgument);
            assert!(
                status.message().starts_with(refusal),
                "{}",
                status.message()
            );
        }
        let quiet = tokio::time::timeout(Duration::from_millis(200), engines[0].recv()).await;
        assert!(
            quiet.is_err(),
            "a refused request reached the engine: {quiet:?}"
        );

        let _streams = client
            .generate_vllm_streams(request(vec![5, 1000, 1000, 6], image()))
            .await
            .expect("the image's positions are not bounded by the vocabulary");
        let EngineInbound::Add(add) = engines[0].recv().await.expect("inbound") else {
            panic!("expected the add");
        };
        assert_eq!(add.prompt_token_ids, Some(vec![5, 1000, 1000, 6]));
        assert!(add.mm_features.is_some(), "the image rides along");
    }

    #[tokio::test]
    async fn eos_ids_past_the_vocabulary_never_reach_the_engine() {
        // Each request its own id: a dropped stream's abort is asynchronous.
        let request = |id: &str, ignore_eos: bool| vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![1, 2, 3],
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                min_tokens: 1,
                stop_token_ids: vec![9],
                ignore_eos,
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        async fn sent(
            client: &ZmqEngineClient,
            engine: &mut MockEngine,
            req: vllm::GenerateRequest,
        ) -> EngineCoreSamplingParams {
            let _streams = client.generate_vllm_streams(req).await.expect("accepted");
            loop {
                if let EngineInbound::Add(add) = engine.recv().await.expect("inbound") {
                    return add.sampling_params.expect("sampling params");
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) =
            connected_ranks_with_eos(dir.path(), 1, EosTokenIds::new(Some(1500), vec![7, 1600]))
                .await;
        client.set_vocab_size(1000, None);
        let sp = sent(&client, &mut engines[0], request("a", false)).await;
        assert_eq!(sp.eos_token_id, None);
        assert_eq!(sp.stop_token_ids, vec![9, 7]);
        assert_eq!(sp.all_stop_token_ids, [7, 9].into_iter().collect());
        let sp = sent(&client, &mut engines[0], request("b", true)).await;
        assert_eq!(sp.eos_token_id, None);
        assert_eq!(sp.stop_token_ids, vec![9]);
        assert_eq!(sp.all_stop_token_ids, [7, 9].into_iter().collect());

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) =
            connected_ranks_with_eos(dir.path(), 1, EosTokenIds::new(Some(2), vec![1500, 7])).await;
        client.set_vocab_size(1000, None);
        let sp = sent(&client, &mut engines[0], request("c", false)).await;
        assert_eq!(sp.eos_token_id, Some(2));
        assert_eq!(sp.stop_token_ids, vec![9, 7]);
        assert_eq!(sp.all_stop_token_ids, [2, 7, 9].into_iter().collect());

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 1).await;
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
        client.adopt_tokenizer_eos(Some(&tokenizer));
        client.set_vocab_size(500, None);
        for (id, ignore_eos) in [("d", false), ("e", true)] {
            let sp = sent(&client, &mut engines[0], request(id, ignore_eos)).await;
            assert_eq!(sp.eos_token_id, None);
            assert_eq!(sp.stop_token_ids, vec![9]);
            assert_eq!(sp.all_stop_token_ids, [9].into_iter().collect());
        }

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) =
            connected_ranks_with_eos(dir.path(), 1, EosTokenIds::new(Some(1500), vec![1600])).await;
        let sp = sent(&client, &mut engines[0], request("f", false)).await;
        assert_eq!(sp.eos_token_id, Some(1500));
        assert_eq!(sp.all_stop_token_ids, [9, 1500, 1600].into_iter().collect());
    }

    #[tokio::test]
    async fn a_pd_decode_leg_is_held_to_the_tokenizers_bound() {
        let request = |input_ids: Vec<u32>,
                       kv_transfer_params_json: Option<&str>,
                       logit_bias: Option<i32>| vllm::GenerateRequest {
            request_id: "decode".to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids,
                },
            )),
            mm_inputs: Some(vllm::MultimodalInputs {
                mm_hashes: vec!["h0".to_string()],
                ..Default::default()
            }),
            kv_transfer_params_json: kv_transfer_params_json.map(str::to_string),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                logit_bias: logit_bias.map(|id| (id, 1.0)).into_iter().collect(),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        const DECODE: Option<&str> = Some(r#"{"do_remote_prefill":true}"#);
        let leg = || vec![5, 1000, 1000, 6];

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 1).await;
        client.set_vocab_size(1000, Some(1000));
        client.note_kv_transfer_config("NixlConnector", "kv_both", 1);
        for (req, refusal) in [
            (
                request(leg(), None, None),
                "Token id 1000 is out of vocabulary",
            ),
            (
                request(vec![5, 999_999_999, 6], DECODE, None),
                "Token id 999999999 is out of vocabulary",
            ),
            (
                request(leg(), DECODE, Some(999_999_999)),
                "[999999999] in logit_bias",
            ),
            (
                request(vec![5, 1000, 1000], DECODE, None),
                "Token id 1000 is out of vocabulary",
            ),
        ] {
            let Err(status) = client.generate_vllm_streams(req).await else {
                panic!("an out-of-vocab id was accepted ({refusal})");
            };
            assert_eq!(status.code(), Code::InvalidArgument);
            assert!(status.message().contains(refusal), "{}", status.message());
        }
        let quiet = tokio::time::timeout(Duration::from_millis(200), engines[0].recv()).await;
        assert!(
            quiet.is_err(),
            "a refused request reached the engine: {quiet:?}"
        );

        let _streams = client
            .generate_vllm_streams(request(leg(), DECODE, None))
            .await
            .expect("a decode side's placeholder is within the tokenizer's bound");
        let EngineInbound::Add(add) = engines[0].recv().await.expect("inbound") else {
            panic!("expected the add");
        };
        assert_eq!(add.prompt_token_ids, Some(vec![5, 1000, 1000, 6]));

        let mut legacy = request(leg(), None, None);
        legacy.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: "10.0.0.1".to_string(),
            remote_port: 8998,
        });
        let Err(status) = client.generate_vllm_streams(legacy).await else {
            panic!("a legacy host/port pair lifted the bound on a NIXL consumer");
        };
        assert_eq!(status.message(), "Token id 1000 is out of vocabulary");

        for config in [
            None,
            Some(("NixlConnector", "kv_producer", 1)),
            Some(("MultiConnector", "kv_both", 1)),
            Some(("NixlConnector", "kv_both", 0)),
            Some(("NixlConnector", "kv_both", 3)),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let (other, mut engines) = connected_ranks(dir.path(), 1).await;
            other.set_vocab_size(1000, Some(1000));
            if let Some((connector, role, tail)) = config {
                other.note_kv_transfer_config(connector, role, tail);
            }
            let Err(status) = other
                .generate_vllm_streams(request(leg(), DECODE, None))
                .await
            else {
                panic!("a forged handoff claim lifted the bound ({config:?})");
            };
            assert_eq!(status.code(), Code::InvalidArgument);
            assert_eq!(status.message(), "Token id 1000 is out of vocabulary");
            let quiet = tokio::time::timeout(Duration::from_millis(200), engines[0].recv()).await;
            assert!(
                quiet.is_err(),
                "a refused request reached the engine: {quiet:?}"
            );
        }
    }

    async fn answer_reset(
        engines: &mut [MockEngine],
        answers: &[Result<bool, &str>],
    ) -> Vec<UtilityCall> {
        let mut calls = Vec::new();
        for (index, (engine, answer)) in engines.iter_mut().zip(answers).enumerate() {
            let EngineInbound::Utility(call) = engine.recv().await.expect("inbound") else {
                panic!("expected a utility call");
            };
            let outcome = answer.map(OpaqueValue::from).map_err(str::to_string);
            engine
                .send_utility_reply(index as u32, call.call_id, outcome)
                .await
                .expect("reply");
            calls.push(call);
        }
        calls
    }

    #[tokio::test]
    async fn reset_prefix_cache_needs_every_rank_to_agree() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 2).await;
        let (result, calls) = tokio::join!(
            client.reset_prefix_cache(Duration::from_secs(5)),
            answer_reset(&mut engines, &[Ok(true), Ok(false)])
        );
        assert!(!result.unwrap());
        assert_eq!(calls.len(), 2);
        for call in &calls {
            assert_eq!(call.method, "reset_prefix_cache");
            assert_eq!(
                call.args,
                vec![OpaqueValue::from(false), OpaqueValue::from(false)]
            );
        }
        let (result, _) = tokio::join!(
            client.reset_prefix_cache(Duration::from_secs(5)),
            answer_reset(&mut engines, &[Ok(true), Ok(true)])
        );
        assert!(result.unwrap());
    }

    #[tokio::test]
    async fn reset_prefix_cache_with_hook_reports_each_rank_as_it_confirms() {
        use tokio::sync::mpsc;

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 2).await;
        let (tx, mut rx) = mpsc::unbounded_channel();

        let (result, ()) = tokio::join!(
            client.reset_prefix_cache_with_hook(Duration::from_secs(5), |rank| {
                tx.send(rank).unwrap();
            }),
            async {
                let EngineInbound::Utility(call0) = engines[0].recv().await.unwrap() else {
                    panic!("expected utility call on rank 0");
                };
                let EngineInbound::Utility(call1) = engines[1].recv().await.unwrap() else {
                    panic!("expected utility call on rank 1");
                };
                engines[1]
                    .send_utility_reply(1, call1.call_id, Ok(OpaqueValue::from(true)))
                    .await
                    .unwrap();
                assert_eq!(
                    tokio::time::timeout(Duration::from_secs(2), rx.recv())
                        .await
                        .expect("rank 1 hook fires before rank 0 replies"),
                    Some(1)
                );
                engines[0]
                    .send_utility_reply(0, call0.call_id, Ok(OpaqueValue::from(true)))
                    .await
                    .unwrap();
            }
        );
        assert!(result.unwrap());
        assert_eq!(rx.try_recv().ok(), Some(0));
        assert!(rx.try_recv().is_err());

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 3).await;
        let (tx, mut rx) = mpsc::unbounded_channel();

        let (result, ()) = tokio::join!(
            client.reset_prefix_cache_with_hook(Duration::from_secs(5), |rank| {
                tx.send(rank).unwrap();
            }),
            async {
                let EngineInbound::Utility(call0) = engines[0].recv().await.unwrap() else {
                    panic!("expected utility call on rank 0");
                };
                let EngineInbound::Utility(call1) = engines[1].recv().await.unwrap() else {
                    panic!("expected utility call on rank 1");
                };
                let EngineInbound::Utility(call2) = engines[2].recv().await.unwrap() else {
                    panic!("expected utility call on rank 2");
                };
                engines[1]
                    .send_utility_reply(1, call1.call_id, Ok(OpaqueValue::from(false)))
                    .await
                    .unwrap();
                engines[0]
                    .send_utility_reply(0, call0.call_id, Ok(OpaqueValue::from(true)))
                    .await
                    .unwrap();
                assert_eq!(
                    tokio::time::timeout(Duration::from_secs(2), rx.recv())
                        .await
                        .expect("rank 0 hook fires after refusal and before rank 2 replies"),
                    Some(0)
                );
                engines[2]
                    .send_utility_reply(2, call2.call_id, Ok(OpaqueValue::from(true)))
                    .await
                    .unwrap();
            }
        );
        assert!(!result.unwrap());
        assert_eq!(rx.try_recv().ok(), Some(2));
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn reset_prefix_cache_with_hook_logs_all_rank_errors_while_draining() {
        use tokio::sync::mpsc;
        use tracing::{
            field::{Field, Visit},
            instrument::WithSubscriber,
            span, Event, Metadata, Subscriber,
        };

        struct Fields(String);
        impl Visit for Fields {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                use std::fmt::Write;
                let _ = write!(self.0, "{}={value:?} ", field.name());
            }
        }
        struct Capture {
            tx: mpsc::UnboundedSender<String>,
        }
        impl Subscriber for Capture {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                metadata.target() == "engine_zmq_adapter::client"
            }
            fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
                span::Id::from_u64(1)
            }
            fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
            fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
            fn event(&self, event: &Event<'_>) {
                let mut fields = Fields(String::new());
                event.record(&mut fields);
                let _ = self.tx.send(fields.0);
            }
            fn enter(&self, _: &span::Id) {}
            fn exit(&self, _: &span::Id) {}
        }

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 3).await;
        let (tx, mut rx) = mpsc::unbounded_channel();
        let (log_tx, mut log_rx) = mpsc::unbounded_channel();
        // Keep a second live dispatcher so tracing-core cannot cache the warn!
        // callsite as disabled on another parallel test thread.
        let _second = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::new());

        let (result, ()) = tokio::join!(
            client
                .reset_prefix_cache_with_hook(Duration::from_secs(5), |rank| {
                    tx.send(rank).unwrap();
                })
                .with_subscriber(Capture { tx: log_tx }),
            async {
                let EngineInbound::Utility(call0) = engines[0].recv().await.unwrap() else {
                    panic!("expected utility call on rank 0");
                };
                let EngineInbound::Utility(call1) = engines[1].recv().await.unwrap() else {
                    panic!("expected utility call on rank 1");
                };
                let EngineInbound::Utility(call2) = engines[2].recv().await.unwrap() else {
                    panic!("expected utility call on rank 2");
                };
                engines[0]
                    .send_utility_reply(0, call0.call_id, Err("rank 0 boom".to_string()))
                    .await
                    .unwrap();
                let first_log = log_rx.recv().await.expect("rank 0 warning logged");
                assert!(
                    first_log.contains("rank=0")
                        && first_log.contains("grpc_code=Internal")
                        && first_log.contains("rank 0 boom"),
                    "expected rank 0 warning first: {first_log}"
                );
                engines[2]
                    .send_utility_reply(2, call2.call_id, Err("rank 2 boom".to_string()))
                    .await
                    .unwrap();
                let second_log = log_rx.recv().await.expect("rank 2 warning logged");
                assert!(
                    second_log.contains("rank=2")
                        && second_log.contains("grpc_code=Internal")
                        && second_log.contains("rank 2 boom"),
                    "expected rank 2 warning second: {second_log}"
                );
                engines[1]
                    .send_utility_reply(1, call1.call_id, Ok(OpaqueValue::from(true)))
                    .await
                    .unwrap();
            }
        );
        let status = result.unwrap_err();
        assert_eq!(status.code(), Code::Internal);
        assert!(status.message().contains("rank 0 boom"));
        assert_eq!(rx.try_recv().ok(), Some(1));
    }

    #[tokio::test]
    async fn reset_prefix_cache_maps_timeouts_and_failures_to_statuses() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 1).await;
        let status = client
            .reset_prefix_cache(Duration::from_millis(200))
            .await
            .expect_err("no answer");
        assert_eq!(status.code(), Code::DeadlineExceeded);
        assert!(matches!(
            engines[0].recv().await.unwrap(),
            EngineInbound::Utility(_)
        ));

        let (status, _) = tokio::join!(
            client.reset_prefix_cache(Duration::from_secs(5)),
            answer_reset(
                &mut engines,
                &[Err("Call to reset_prefix_cache method failed: boom")]
            )
        );
        let status = status.expect_err("engine failure");
        assert_eq!(status.code(), Code::Internal);
        assert!(status.message().contains("boom"), "{status:?}");
    }

    #[tokio::test]
    async fn reset_prefix_cache_with_hook_bounds_queued_admission_and_drain_by_shared_deadline() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 2).await;
        let ZmqBackend::Vllm(ref inner) = client.backend else {
            panic!("expected vLLM backend");
        };
        let stall = vec![OpaqueValue::Binary(vec![0u8; 32 << 20])];
        let rank1_id = inner.engines()[1].engine_id.clone();
        let stalls = futures::future::join_all((0..3).map(|_| {
            inner.call_utility(&rank1_id, "stall", stall.clone(), Duration::from_secs(5))
        }));
        tokio::pin!(stalls);
        tokio::select! {
            biased;
            _ = &mut stalls => panic!("stall calls returned while rank 1 was unread"),
            () = tokio::time::sleep(Duration::from_millis(20)) => {}
        }

        let budget = Duration::from_millis(1000);
        let queue_delay = Duration::from_millis(300);
        let ((result, reset_elapsed), ()) = tokio::join!(
            async {
                let started = Instant::now();
                let res = tokio::time::timeout(
                    Duration::from_millis(1200),
                    client.reset_prefix_cache_with_hook(budget, |_| {}),
                )
                .await;
                (res, started.elapsed())
            },
            async {
                tokio::select! {
                    biased;
                    _ = &mut stalls => panic!("stall calls returned before rank 1 drained"),
                    () = tokio::time::sleep(queue_delay) => {}
                }
                for _ in 0..3 {
                    let EngineInbound::Utility(call) = engines[1].recv().await.unwrap() else {
                        panic!("expected queued stall call on rank 1");
                    };
                    assert_eq!(call.method, "stall");
                }
                let EngineInbound::Utility(call0) = engines[0].recv().await.unwrap() else {
                    panic!("expected reset call on rank 0");
                };
                engines[0]
                    .send_utility_reply(0, call0.call_id, Err("rank 0 boom".to_string()))
                    .await
                    .unwrap();
                let EngineInbound::Utility(_) = engines[1].recv().await.unwrap() else {
                    panic!("expected reset call on rank 1");
                };
            }
        );
        let status = result
            .expect("reset should finish within the shared deadline")
            .expect_err("rank 0 failure should surface");
        assert_eq!(status.code(), Code::Internal);
        assert!(status.message().contains("rank 0 boom"), "{status:?}");
        assert!(
            reset_elapsed >= budget && reset_elapsed < Duration::from_millis(1200),
            "reset should drain until the shared deadline ({budget:?}..1200ms): {reset_elapsed:?}"
        );
    }

    #[tokio::test]
    async fn reset_prefix_cache_accepts_unbounded_duration_max_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 2).await;
        let (result, _) = tokio::join!(
            client.reset_prefix_cache(Duration::MAX),
            answer_reset(&mut engines, &[Ok(true), Ok(true)])
        );
        assert!(result.unwrap());
    }

    #[tokio::test]
    async fn reset_prefix_cache_is_unimplemented_for_tokenspeed() {
        let (client, _engine, _dir) = connected_pair(RuntimeType::TokenSpeed).await;
        let status = client
            .reset_prefix_cache(Duration::from_secs(1))
            .await
            .expect_err("tokenspeed");
        assert_eq!(status.code(), Code::Unimplemented);
    }

    async fn answer_profile(
        engines: &mut [MockEngine],
        answers: &[Result<(), &str>],
    ) -> Vec<UtilityCall> {
        let mut calls = Vec::new();
        for (index, (engine, answer)) in engines.iter_mut().zip(answers).enumerate() {
            let EngineInbound::Utility(call) = engine.recv().await.expect("inbound") else {
                panic!("expected a utility call");
            };
            let outcome = answer.map(|()| OpaqueValue::Nil).map_err(str::to_string);
            engine
                .send_utility_reply(index as u32, call.call_id, outcome)
                .await
                .expect("reply");
            calls.push(call);
        }
        calls
    }

    #[tokio::test]
    async fn profile_vllm_reaches_every_rank() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 2).await;
        for is_start in [true, false] {
            let (result, calls) = tokio::join!(
                client.profile_vllm(is_start, Duration::from_secs(5)),
                answer_profile(&mut engines, &[Ok(()), Ok(())])
            );
            result.unwrap();
            assert_eq!(calls.len(), 2);
            for call in &calls {
                assert_eq!(call.method, "profile");
                assert_eq!(call.args, vec![OpaqueValue::from(is_start)]);
            }
        }
        let (status, calls) = tokio::join!(
            client.profile_vllm(true, Duration::from_secs(5)),
            answer_profile(&mut engines, &[Ok(()), Err("Profiler is not enabled.")])
        );
        let status = status.expect_err("one rank failed");
        assert_eq!(status.code(), Code::Internal);
        assert!(
            status.message().contains("Profiler is not enabled."),
            "{status:?}"
        );
        assert_eq!(calls.len(), 2);
    }

    #[tokio::test]
    async fn profile_vllm_maps_timeouts_and_failures_to_statuses() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 1).await;
        let status = client
            .profile_vllm(true, Duration::from_millis(200))
            .await
            .expect_err("no answer");
        assert_eq!(status.code(), Code::DeadlineExceeded);
        assert!(matches!(
            engines[0].recv().await.unwrap(),
            EngineInbound::Utility(_)
        ));

        let (status, _) = tokio::join!(
            client.profile_vllm(false, Duration::from_secs(5)),
            answer_profile(&mut engines, &[Err("Call to profile method failed: boom")])
        );
        let status = status.expect_err("engine failure");
        assert_eq!(status.code(), Code::Internal);
        assert!(status.message().contains("boom"), "{status:?}");
    }

    #[tokio::test]
    async fn profile_vllm_is_unimplemented_for_tokenspeed() {
        let (client, _engine, _dir) = connected_pair(RuntimeType::TokenSpeed).await;
        let status = client
            .profile_vllm(true, Duration::from_secs(1))
            .await
            .expect_err("tokenspeed");
        assert_eq!(status.code(), Code::Unimplemented);
    }

    #[test]
    fn refusals_carry_their_code_and_their_words() {
        let status = no_engine();
        assert_eq!(status.code(), Code::Unavailable);
        assert_eq!(status.message(), "no connected ZMQ engine");

        for (operation, backend) in [
            ("Embed", "a vLLM ZMQ backend"),
            ("get_supported_tasks", "a vLLM ZMQ backend"),
            ("FlushCache", "a vLLM ZMQ backend"),
            ("StartProfile", "a vLLM ZMQ backend"),
            ("StopProfile", "a vLLM ZMQ backend"),
            ("Embed", "an SGLang ZMQ backend"),
            ("FlushCache", "an SGLang or TokenSpeed ZMQ backend"),
            ("StartProfile", "an SGLang or TokenSpeed ZMQ backend"),
            ("StopProfile", "an SGLang or TokenSpeed ZMQ backend"),
        ] {
            let status = only_on(operation, backend);
            assert_eq!(status.code(), Code::Unimplemented, "{operation}");
            assert_eq!(
                status.message(),
                format!("{operation} is only available on {backend}")
            );
        }
    }

    #[tokio::test]
    async fn a_wrong_wire_refusal_names_the_connected_backend() {
        let wires = [
            (RuntimeType::Vllm, "vLLM"),
            (RuntimeType::TokenSpeed, "TokenSpeed"),
            (RuntimeType::Trtllm, "TensorRT-LLM"),
            (RuntimeType::Sglang, "SGLang"),
        ];
        for (runtime, name) in wires {
            let (client, _engine, _dir) = connected_pair(runtime).await;
            assert_eq!(client.backend.name(), name);
            let mut refusals = Vec::new();
            if name != "vLLM" {
                let Err(status) = client.generate_vllm(vllm::GenerateRequest::default()).await
                else {
                    panic!("a vLLM generate request on the {name} wire was not refused");
                };
                refusals.push(("vLLM", "generate", status));
                let Err(status) = client
                    .generate_vllm_streams(vllm::GenerateRequest::default())
                    .await
                else {
                    panic!("a per-choice vLLM generate on the {name} wire was not refused");
                };
                refusals.push(("vLLM", "generate", status));
            }
            if name != "TokenSpeed" {
                let Err(status) = client
                    .generate_tokenspeed_streams_for_model(
                        tokenspeed_proto::GenerateRequest::default(),
                        GridTensors::Positions,
                    )
                    .await
                else {
                    panic!("a TokenSpeed generate request on the {name} wire was not refused");
                };
                refusals.push(("TokenSpeed", "generate", status));
                let rendezvous = EncodeRendezvous {
                    bootstrap_host: String::new(),
                    bootstrap_port: 0,
                };
                let Err(status) = client
                    .encode_tokenspeed(
                        smg_grpc_client::tokenspeed_encoder_proto::EncodeRequest::default(),
                        &rendezvous,
                    )
                    .await
                else {
                    panic!("a TokenSpeed encode request on the {name} wire was not refused");
                };
                refusals.push(("TokenSpeed", "encode", status));
            }
            for (wire, request, status) in refusals {
                assert_eq!(status.code(), Code::Internal, "{name} {wire} {request}");
                assert_eq!(
                    status.message(),
                    format!("{name} ZMQ backend cannot serve a {wire} {request} request")
                );
            }
        }
    }

    #[tokio::test]
    async fn drained_vllm_rank_forwards_zero_active_token_usage() {
        use engine_zmq_client::{
            codec::encode_msgpack,
            protocol::vllm::{
                output::{
                    EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs,
                    RequestBatchOutputs,
                },
                stats::SchedulerStats,
            },
        };

        let (client, mut engine, _dir) = connected_pair(RuntimeType::Vllm).await;
        let request = vllm::GenerateRequest {
            request_id: "idle-kv-req".to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![1, 2, 3],
                },
            )),
            ..Default::default()
        };
        let mut stream = client
            .generate_vllm(request)
            .await
            .expect("submit vllm request");
        engine.recv_request().await.expect("engine receives add");

        let done = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "idle-kv-req".into(),
                new_token_ids: vec![4],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..Default::default()
            }],
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 1,
                num_waiting_reqs: 0,
                kv_cache_usage: 0.42,
                ..Default::default()
            }),
            ..Default::default()
        });
        engine
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&done).unwrap())])
            .await
            .expect("engine sends terminal batch");
        while let Some(item) = stream.next().await {
            item.expect("stream chunk");
        }

        let loads = client.get_loads();
        assert_eq!(loads.loads.len(), 1);
        client.meta.engines_compared.store(0, Ordering::Relaxed);
        let bulk = client.rank_loads_by_rank();
        assert_eq!(client.meta.engines_compared.load(Ordering::Relaxed), 0);
        assert!(!bulk.dp_rank_count_unverified);
        assert_eq!(bulk.loads.len(), 1);
        assert_eq!(bulk.loads[0].waiting_uncached_tokens, None);
        assert_eq!(bulk.loads[0].snapshot.active_token_usage, Some(0.0));
        let sample = client
            .rank_load_sample_by_rank(0)
            .expect("rank 0 load sample");
        assert_eq!(client.meta.engines_compared.load(Ordering::Relaxed), 1);
        assert_eq!(sample.age, Duration::ZERO);
        assert_eq!(sample.waiting_uncached_tokens, None);
        for snapshot in [
            &loads.loads[0],
            &bulk.loads[0].snapshot,
            &sample.snapshot,
            &client.rank_load(0).expect("rank 0 load"),
        ] {
            assert_eq!(
                (snapshot.num_running_reqs, snapshot.num_waiting_reqs),
                (0, 0)
            );
            assert!((snapshot.token_usage - 0.42).abs() < 1e-9);
            assert_eq!(
                snapshot.active_token_usage,
                Some(0.0),
                "drained rank should forward zero active KV usage"
            );
        }
    }

    #[tokio::test]
    async fn vllm_rank_forwards_measured_active_token_usage_and_rejects_invalid() {
        use engine_zmq_client::{
            codec::encode_msgpack,
            protocol::vllm::{
                output::{EngineCoreOutputs, RequestBatchOutputs},
                stats::SchedulerStats,
            },
        };

        let (client, mut engine, _dir) = connected_pair(RuntimeType::Vllm).await;
        for (step, (running, waiting, kv, expected_kv, expected_active)) in [
            (2_u64, 1_u64, 0.25_f64, 0.25_f64, Some(0.25)),
            (0, 1, 0.15, 0.15, Some(0.15)),
            (1, 0, 0.0, 0.0, Some(0.0)),
            (1, 0, 1.0, 1.0, Some(1.0)),
            (2, 0, f64::NAN, 1.0, None),
            (3, 0, 1.5, 1.0, None),
            (4, 0, -0.1, 0.0, None),
        ]
        .into_iter()
        .enumerate()
        {
            let msg = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                scheduler_stats: Some(SchedulerStats {
                    num_running_reqs: running,
                    num_waiting_reqs: waiting,
                    kv_cache_usage: kv,
                    ..Default::default()
                }),
                ..Default::default()
            });
            engine
                .send_output(vec![bytes::Bytes::from(encode_msgpack(&msg).unwrap())])
                .await
                .expect("send stats");
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(snap) = client.rank_load(0) {
                    if snap.num_running_reqs == running as i32
                        && snap.num_waiting_reqs == waiting as i32
                        && (snap.token_usage - expected_kv).abs() < 1e-9
                    {
                        break;
                    }
                }
                assert!(Instant::now() < deadline, "step {step} stats recorded");
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            let loads = client.get_loads();
            let bulk = client.rank_loads_by_rank();
            let sample = client.rank_load_sample_by_rank(0).expect("rank 0 sample");
            let (observed, _) = client.observed_load(0).expect("observed load");
            for snapshot in [
                &loads.loads[0],
                &bulk.loads[0].snapshot,
                &sample.snapshot,
                &observed,
            ] {
                assert_eq!(
                    snapshot.active_token_usage, expected_active,
                    "step {step} (running={running}, kv={kv})"
                );
            }
        }
    }

    #[tokio::test]
    async fn rank_loads_clear_after_terminal_engine_disconnect() {
        use engine_zmq_client::{
            codec::encode_msgpack,
            protocol::vllm::{
                output::{EngineCoreOutputs, RequestBatchOutputs},
                stats::SchedulerStats,
            },
            ENGINE_CORE_DEAD_SENTINEL,
        };

        let (client, mut engine, _dir) = connected_pair(RuntimeType::Vllm).await;
        let stats = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 4,
                num_waiting_reqs: 2,
                kv_cache_usage: 0.5,
                ..Default::default()
            }),
            ..Default::default()
        });
        engine
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&stats).unwrap())])
            .await
            .expect("send stats");
        let deadline = Instant::now() + Duration::from_secs(5);
        while client.rank_load(0).is_none() {
            assert!(Instant::now() < deadline, "stats recorded");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(client.rank_load_by_rank(0).is_some());
        assert!(client.rank_load_sample_by_rank(0).is_some());
        assert_eq!(client.get_loads().loads.len(), 1);

        engine
            .send_output(vec![bytes::Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
            .await
            .expect("send dead sentinel");
        let deadline = Instant::now() + Duration::from_secs(5);
        while client.is_alive() {
            assert!(Instant::now() < deadline, "client closes");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        assert!(client.rank_load(0).is_none());
        assert!(client.rank_load_by_rank(0).is_none());
        assert!(client.rank_load_sample_by_rank(0).is_none());
        assert!(client.get_loads().loads.is_empty());
        assert!(client.rank_loads_by_rank().loads.is_empty());
    }

    #[tokio::test]
    async fn rank_loads_by_rank_preserves_waiting_uncached_tokens_and_rank_order() {
        use engine_zmq_client::{
            codec::encode_msgpack,
            mock_engine::{connect_to_frontend, default_ready_response},
            protocol::{
                handshake::EngineCoreReadyResponse,
                tokenspeed::output::{
                    BatchTokenIDOutSlim, BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG,
                    FINISHED_MESSAGES, FINISHED_STATUS_CODES, NUM_RESIDENT_TOKENS,
                    NUM_WAITING_UNCACHED_TOKENS,
                },
            },
            EngineId,
        };

        let dir = tempfile::tempdir().unwrap();
        let handshake = format!("ipc://{}/handshake.sock", dir.path().display());
        let input = format!("ipc://{}/input.sock", dir.path().display());
        let output = format!("ipc://{}/output.sock", dir.path().display());
        let mut base_ready = default_ready_response();
        base_ready.positional_layouts.insert(
            BATCH_TOKEN_ID_OUT_SLIM_TAG.into(),
            BASE_COLUMN_NAMES
                .into_iter()
                .chain([
                    FINISHED_STATUS_CODES,
                    FINISHED_MESSAGES,
                    NUM_RESIDENT_TOKENS,
                    NUM_WAITING_UNCACHED_TOKENS,
                ])
                .map(str::to_string)
                .collect(),
        );
        let declared = [(0u32, 2u32), (1, 0), (2, 1)];
        let ranks = declared.iter().map(|&(index, rank)| {
            let handshake = handshake.clone();
            let ready = EngineCoreReadyResponse {
                data_parallel_size: 3,
                data_parallel_rank: rank,
                ..base_ready.clone()
            };
            async move {
                connect_to_frontend(&handshake, EngineId::from_engine_index(index), ready).await
            }
        });
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &handshake,
                &input,
                &output,
                3,
                "org/repo".to_string(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10),
            ),
            futures::future::join_all(ranks),
        );
        let client = client.expect("adapter connect");
        let mut engines: Vec<_> = engines.into_iter().map(|e| e.expect("engine")).collect();

        let send_load = |index: u32, waiting: u64, uncached: Option<u64>| BatchTokenIDOutSlim {
            engine_index: index,
            num_running: u64::from(index) + 1,
            num_waiting: waiting,
            kv_total_pages: 10,
            num_waiting_uncached_tokens: uncached,
            ..Default::default()
        };
        engines[1]
            .send_output(vec![bytes::Bytes::from(
                encode_msgpack(&send_load(1, 1, Some(0))).unwrap(),
            )])
            .await
            .unwrap();
        engines[2]
            .send_output(vec![bytes::Bytes::from(
                encode_msgpack(&send_load(2, 1, None)).unwrap(),
            )])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while client.engine_load(1).is_none() || client.engine_load(2).is_none() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("partial reports arrive");

        client.meta.engines_compared.store(0, Ordering::Relaxed);
        let partial = client.rank_loads_by_rank();
        assert_eq!(client.meta.engines_compared.load(Ordering::Relaxed), 0);
        assert!(partial.dp_rank_count_unverified);
        assert_eq!(partial.dp_rank_count, 3);
        assert_eq!(
            partial
                .loads
                .iter()
                .map(|r| (
                    r.snapshot.dp_rank,
                    r.snapshot.num_running_reqs,
                    r.waiting_uncached_tokens,
                ))
                .collect::<Vec<_>>(),
            vec![(0, 2, Some(0)), (1, 3, None)]
        );

        engines[0]
            .send_output(vec![bytes::Bytes::from(
                encode_msgpack(&send_load(0, 2, Some(512))).unwrap(),
            )])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while client.engine_load(0).is_none() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("final report arrives");

        let full = client.rank_loads_by_rank();
        assert!(!full.dp_rank_count_unverified);
        assert_eq!(full.dp_rank_count, 3);
        assert_eq!(
            full.sampled_at,
            full.loads
                .iter()
                .filter_map(|r| r.snapshot.sampled_at)
                .min()
        );
        assert_eq!(
            full.loads
                .iter()
                .map(|r| (
                    r.snapshot.dp_rank,
                    r.snapshot.num_running_reqs,
                    r.snapshot.num_waiting_reqs,
                    r.snapshot.num_waiting_uncached_tokens,
                    r.waiting_uncached_tokens,
                ))
                .collect::<Vec<_>>(),
            vec![
                (0, 2, 1, 0, Some(0)),
                (1, 3, 1, 0, None),
                (2, 1, 2, 512, Some(512)),
            ]
        );
        let expected_sampled_at = full.sampled_at;
        let expected_rows: Vec<_> = full
            .loads
            .iter()
            .map(|r| {
                (
                    r.snapshot.dp_rank,
                    r.snapshot.num_running_reqs,
                    r.snapshot.num_waiting_reqs,
                    r.snapshot.num_waiting_uncached_tokens,
                    r.snapshot.sampled_at,
                )
            })
            .collect();
        let projected = full.into_worker_load_response();
        assert_eq!(projected.dp_rank_count, 3);
        assert!(!projected.dp_rank_count_unverified);
        assert_eq!(projected.sampled_at, expected_sampled_at);
        assert_eq!(
            projected
                .loads
                .iter()
                .map(|r| (
                    r.dp_rank,
                    r.num_running_reqs,
                    r.num_waiting_reqs,
                    r.num_waiting_uncached_tokens,
                    r.sampled_at,
                ))
                .collect::<Vec<_>>(),
            expected_rows
        );
    }

    #[tokio::test]
    async fn flush_aborts_delivers_dropped_vllm_stream_abort_before_client_drop() {
        for iteration in 0..10 {
            let id = format!("flush-vllm-{iteration}");
            let (client, mut engine, _dir) = connected_pair(RuntimeType::Vllm).await;
            let streams = client
                .generate_vllm_streams(vllm_request(&id, None, false))
                .await
                .expect("submit vllm request");
            let add = next_add(&mut engine).await;
            assert_eq!(add.request_id, id);

            drop(streams);
            client.flush_aborts().await;
            drop(client);

            match tokio::time::timeout(Duration::from_secs(2), engine.recv()).await {
                Ok(Ok(EngineInbound::Abort(ids))) => assert_eq!(ids, vec![id]),
                other => panic!("iteration {iteration}: expected Abort, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn direct_zmq_vllm_server_info_populates_window_block_size_and_dtype() {
        use engine_zmq_client::codec::dtype::ModelDtype;
        use smg_grpc_client::engine_labels::ServerInfo;

        use crate::test_support::connected_pair_declaring;

        let (client, _engine, _dir) = connected_pair_declaring(
            RuntimeType::Vllm,
            EngineCoreReadyResponse {
                data_parallel_size: 2,
                max_num_seqs: 128,
                block_size: 32,
                dtype: ModelDtype::BFloat16,
                ..default_ready_response()
            },
        )
        .await;
        let ZmqServerInfo::Vllm(info) = client.server_info() else {
            panic!("expected vLLM server info");
        };
        assert_eq!(info.data_parallel_size, 2);
        assert_eq!(info.max_num_seqs, 128);
        assert_eq!(info.block_size, 32);
        assert_eq!(info.model_dtype, "bfloat16");
        assert_eq!(info.multimodal_encoder_dtype, "bfloat16");
        let labels = ServerInfo::Vllm(info).to_labels();
        assert_eq!(labels.get("max_num_seqs").map(String::as_str), Some("128"));
        assert_eq!(labels.get("block_size").map(String::as_str), Some("32"));
        assert_eq!(
            labels.get("model_dtype").map(String::as_str),
            Some("bfloat16")
        );
        assert_eq!(
            labels.get("multimodal_encoder_dtype").map(String::as_str),
            Some("bfloat16")
        );
        assert_eq!(
            labels.get("cache_partition_fields").map(String::as_str),
            Some("cache_salt")
        );

        let (zero_client, _zero_engine, _zero_dir) = connected_pair_declaring(
            RuntimeType::Vllm,
            EngineCoreReadyResponse {
                max_num_seqs: 0,
                block_size: 0,
                dtype: ModelDtype::Float16,
                ..default_ready_response()
            },
        )
        .await;
        let ZmqServerInfo::Vllm(zero_info) = zero_client.server_info() else {
            panic!("expected vLLM server info");
        };
        assert_eq!(
            (
                zero_info.max_num_seqs,
                zero_info.block_size,
                zero_info.model_dtype.as_str(),
                zero_info.multimodal_encoder_dtype.as_str(),
            ),
            (0, 0, "float16", "float16")
        );
        let zero_labels = ServerInfo::Vllm(zero_info).to_labels();
        assert!(!zero_labels.contains_key("max_num_seqs"));
        assert!(!zero_labels.contains_key("block_size"));
        assert_eq!(
            zero_labels.get("model_dtype").map(String::as_str),
            Some("float16")
        );

        let (sg, _sg_engine, _sg_dir) = connected_pair_declaring(
            RuntimeType::Sglang,
            EngineCoreReadyResponse {
                max_num_seqs: 64,
                kv_cache_size_tokens: Some(40_960),
                ..default_ready_response()
            },
        )
        .await;
        let ZmqServerInfo::Sglang(sg_info) = sg.server_info() else {
            panic!("expected SGLang server info");
        };
        assert_eq!(sg_info.server_type, "zmq");
        assert_eq!(sg_info.max_total_num_tokens, 40_960);

        let (ts, _ts_engine, _ts_dir) = connected_pair(RuntimeType::TokenSpeed).await;
        let ZmqServerInfo::TokenSpeed(ts_info) = ts.server_info() else {
            panic!("expected TokenSpeed server info");
        };
        assert_eq!(ts_info.max_total_num_tokens, 0);
    }

    #[tokio::test]
    async fn direct_zmq_vllm_loads_populate_capacity_and_window_per_rank() {
        use engine_zmq_client::{
            codec::encode_msgpack,
            protocol::{
                sglang::output::BatchTokenIDSlimOutput,
                tokenspeed::output::BatchTokenIDOutSlim,
                vllm::{
                    output::{EngineCoreOutputs, RequestBatchOutputs},
                    stats::SchedulerStats,
                },
            },
        };

        use crate::test_support::connected_pair_declaring;

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let specs = [
            (0_u32, 64_u64, Some(100_000_u64)),
            (1, 128, Some(200_000)),
            (2, 32, None),
        ];
        let ranks = specs.iter().map(|&(rank, max_num_seqs, kv)| {
            connect_to_frontend(
                &hs,
                EngineId::from_engine_index(rank),
                EngineCoreReadyResponse {
                    data_parallel_size: 3,
                    data_parallel_rank: rank,
                    max_num_seqs,
                    kv_cache_size_tokens: kv,
                    ..default_ready_response()
                },
            )
        });
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                specs.len(),
                "org/repo".to_string(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            futures::future::join_all(ranks),
        );
        let client = client.expect("vllm connect");
        let mut engines: Vec<_> = engines.into_iter().map(Result::unwrap).collect();
        let mut updates = client.load_updates();
        for (rank, engine) in (0_u32..).zip(&mut engines) {
            let batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: rank,
                scheduler_stats: Some(SchedulerStats {
                    num_running_reqs: 4,
                    num_waiting_reqs: 2,
                    kv_cache_usage: 0.25,
                    ..Default::default()
                }),
                ..Default::default()
            });
            engine
                .send_output(vec![bytes::Bytes::from(encode_msgpack(&batch).unwrap())])
                .await
                .unwrap();
        }
        tokio::time::timeout(Duration::from_secs(10), async {
            while (0_u32..3).any(|rank| client.engine_load(rank).is_none()) {
                updates.changed().await.unwrap();
            }
        })
        .await
        .expect("all vLLM rank loads arrive");

        let expected = [
            (0, 64, 100_000, 25_000),
            (1, 128, 200_000, 50_000),
            (2, 32, 0, 0),
        ];
        for read in [client.get_loads(), client.get_loads_by_rank()] {
            assert!(read.sampled_at.is_none());
            let mut rows = read.loads;
            rows.sort_by_key(|row| row.dp_rank);
            assert_eq!(rows.len(), expected.len());
            for (row, (rank, win, cap, used)) in rows.iter().zip(expected) {
                assert_eq!(
                    (
                        row.dp_rank,
                        row.max_running_requests,
                        row.max_total_num_tokens,
                        row.num_used_tokens,
                        row.num_total_reqs,
                        row.sampled_at,
                    ),
                    (rank, win, cap, used, 6, None)
                );
                assert!((row.utilization - 0.25).abs() < 1e-9);
            }
        }
        for (rank, win, cap, used) in expected {
            let rank_u32 = u32::try_from(rank).unwrap();
            let sample = client.rank_load_sample_by_rank(rank_u32).expect("sample");
            assert_eq!(
                (
                    sample.snapshot.max_running_requests,
                    sample.snapshot.max_total_num_tokens,
                    sample.snapshot.num_used_tokens,
                ),
                (win, cap, used)
            );
            let (obs, _) = client.observed_load(rank_u32).expect("observed");
            assert_eq!(
                (
                    obs.max_running_requests,
                    obs.max_total_num_tokens,
                    obs.num_used_tokens,
                ),
                (win, cap, used)
            );
        }

        let (ts, mut ts_engine, _ts_dir) = connected_pair_declaring(
            RuntimeType::TokenSpeed,
            EngineCoreReadyResponse {
                max_num_seqs: 96,
                kv_cache_size_tokens: Some(80_000),
                ..default_ready_response()
            },
        )
        .await;
        let mut ts_updates = ts.load_updates();
        let ts_batch = BatchTokenIDOutSlim {
            engine_index: 0,
            num_running: 2,
            kv_total_pages: 10,
            ..Default::default()
        };
        ts_engine
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&ts_batch).unwrap())])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            while ts.engine_load(0).is_none() {
                ts_updates.changed().await.unwrap();
            }
        })
        .await
        .expect("tokenspeed load");
        let ts_row = &ts.get_loads_by_rank().loads[0];
        assert_eq!(
            (
                ts_row.max_running_requests,
                ts_row.max_total_num_tokens,
                ts_row.num_used_tokens,
            ),
            (0, 0, 0)
        );

        let (sg, mut sg_engine, _sg_dir) = connected_pair_declaring(
            RuntimeType::Sglang,
            EngineCoreReadyResponse {
                max_num_seqs: 96,
                kv_cache_size_tokens: Some(80_000),
                ..default_ready_response()
            },
        )
        .await;
        let mut sg_updates = sg.load_updates();
        let sg_batch = BatchTokenIDSlimOutput {
            engine_index: 0,
            num_running: 3,
            num_waiting: 1,
            kv_used_tokens: 400,
            kv_total_tokens: 1_000,
            ..Default::default()
        };
        sg_engine
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&sg_batch).unwrap())])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(10), async {
            while sg.engine_load(0).is_none() {
                sg_updates.changed().await.unwrap();
            }
        })
        .await
        .expect("sglang load");
        let sg_row = &sg.get_loads().loads[0];
        assert_eq!(
            (
                sg_row.max_running_requests,
                sg_row.max_total_num_tokens,
                sg_row.num_used_tokens,
            ),
            (0, 0, 0)
        );
    }

    #[tokio::test]
    async fn direct_zmq_vllm_clamps_overflow_usage_and_avoids_opaque_fallback() {
        use engine_zmq_client::{
            codec::encode_msgpack,
            protocol::vllm::{
                output::{EngineCoreOutputs, RequestBatchOutputs},
                stats::SchedulerStats,
            },
        };

        use crate::test_support::connected_pair_declaring;

        let (client, mut engine, _dir) = connected_pair_declaring(
            RuntimeType::Vllm,
            EngineCoreReadyResponse {
                max_num_seqs: 64,
                kv_cache_size_tokens: Some(100_000),
                ..default_ready_response()
            },
        )
        .await;
        let mut updates = client.load_updates();
        let make_frame = |running: u64, usage: f64| {
            let batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                scheduler_stats: Some(SchedulerStats {
                    num_running_reqs: running,
                    kv_cache_usage: usage,
                    ..Default::default()
                }),
                ..Default::default()
            });
            bytes::Bytes::from(encode_msgpack(&batch).unwrap())
        };

        let before = client.rank_output_generation(0);
        engine
            .send_output(vec![make_frame(1, f64::NAN)])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while client.rank_output_generation(0) == before {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("initial NaN batch processed");
        let cold = client.get_loads();
        assert_eq!(cold.loads.len(), 1);
        assert_eq!(cold.loads[0].num_running_reqs, 1);
        assert!(cold.loads[0].kv_unmeasured);
        assert_eq!(cold.loads[0].token_usage, 0.0);
        assert_eq!(cold.loads[0].max_total_num_tokens, 0);
        assert_eq!(cold.loads[0].num_used_tokens, 0);
        let cold_sample = client
            .rank_load_sample_by_rank(0)
            .expect("cold NaN preserves queue counts");
        assert_eq!(cold_sample.snapshot.num_running_reqs, 1);
        assert!(cold_sample.snapshot.kv_unmeasured);
        assert_eq!(cold_sample.snapshot.token_usage, 0.0);
        assert!(cold_sample.kv_measured_at.is_none());
        assert!(!cold_sample.kv_fresh);

        for (running, usage, expected_usage, expected_used, expected_overloaded) in [
            (2_u64, 0.95_f64, 0.95_f64, 95_000_i32, true),
            (3, f64::NAN, 0.95, 95_000, true),
            (4, f64::INFINITY, 0.95, 95_000, true),
            (5, 1.5, 1.0, 100_000, true),
            (6, -0.25, 0.0, 0, false),
        ] {
            engine
                .send_output(vec![make_frame(running, usage)])
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                while client
                    .engine_load(0)
                    .is_none_or(|load| load.num_running != running)
                {
                    updates.changed().await.unwrap();
                }
            })
            .await
            .expect("stats arrived");
            client.meta.engines_compared.store(0, Ordering::Relaxed);
            let sample = client.rank_load_sample_by_rank(0).expect("rank 0 sample");
            assert_eq!(
                client.meta.engines_compared.load(Ordering::Relaxed),
                1,
                "indexed vLLM rank lookup must do a single O(1) comparison"
            );
            assert_eq!(sample.snapshot.max_total_num_tokens, 100_000);
            assert_eq!(sample.snapshot.num_used_tokens, expected_used);
            assert!((sample.snapshot.token_usage - expected_usage).abs() < 1e-9);
            let polled = client.get_loads();
            assert_eq!(polled.loads[0].num_used_tokens, expected_used);
            assert!((polled.loads[0].token_usage - expected_usage).abs() < 1e-9);
            assert_eq!(polled.loads[0].token_usage >= 0.90, expected_overloaded);
            let (obs, _) = client.observed_load(0).expect("observed");
            assert_eq!(obs.num_used_tokens, expected_used);
        }

        let mix_dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", mix_dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (mix, indexed, opaque) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                2,
                "org/repo".to_string(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            connect_to_frontend(
                &hs,
                EngineId::from_engine_index(0),
                EngineCoreReadyResponse {
                    data_parallel_size: 2,
                    data_parallel_rank: 0,
                    max_num_seqs: 64,
                    kv_cache_size_tokens: Some(100_000),
                    ..default_ready_response()
                },
            ),
            connect_to_frontend(
                &hs,
                EngineId::from(b"opaque-r1"),
                EngineCoreReadyResponse {
                    data_parallel_size: 2,
                    data_parallel_rank: 1,
                    max_num_seqs: 77,
                    kv_cache_size_tokens: Some(99_999),
                    ..default_ready_response()
                },
            ),
        );
        let mix = mix.expect("mixed connect");
        let _indexed = indexed.expect("indexed");
        let mut opaque = opaque.expect("opaque");
        assert!(mix.vllm_engine(0).is_some());
        assert!(
            mix.vllm_engine(1).is_none(),
            "opaque peer declaring data_parallel_rank=1 must not match indexed lookup"
        );
        let bad = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 1,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: 5,
                kv_cache_usage: 0.5,
                ..Default::default()
            }),
            ..Default::default()
        });
        send_output_past_dispatcher(
            &mix,
            &mut opaque,
            bytes::Bytes::from(encode_msgpack(&bad).unwrap()),
        )
        .await;
        assert!(mix.observed_load(1).is_none());
        assert!(mix.rank_load_sample_by_rank(1).is_none());
    }

    #[tokio::test]
    async fn vllm_mixed_rank_cold_non_finite_json_round_trip_and_fallback_poll_token_age() {
        use engine_zmq_client::{
            codec::encode_msgpack,
            protocol::vllm::{
                output::{EngineCoreOutputs, RequestBatchOutputs},
                stats::SchedulerStats,
            },
        };
        use openai_protocol::worker::{
            EngineAggregateMetricsSnapshot, WorkerLoadResponse, KV_TOKENS_USED,
        };

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let ready = |rank: u32| EngineCoreReadyResponse {
            data_parallel_size: 2,
            data_parallel_rank: rank,
            max_num_seqs: 64,
            kv_cache_size_tokens: Some(100_000),
            ..default_ready_response()
        };
        let (client, r0, r1) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                2,
                "org/repo".to_string(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            connect_to_frontend(&hs, EngineId::from_engine_index(0), ready(0)),
            connect_to_frontend(&hs, EngineId::from_engine_index(1), ready(1)),
        );
        let client = client.expect("connect");
        let (mut eng0, mut eng1) = (r0.expect("r0"), r1.expect("r1"));
        let send_stats = |engine_index: u32, running: u64, waiting: u64, kv: f64| {
            let batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index,
                scheduler_stats: Some(SchedulerStats {
                    num_running_reqs: running,
                    num_waiting_reqs: waiting,
                    kv_cache_usage: kv,
                    ..Default::default()
                }),
                ..Default::default()
            });
            bytes::Bytes::from(encode_msgpack(&batch).unwrap())
        };

        let g0 = client.rank_output_generation(0);
        let g1 = client.rank_output_generation(1);
        eng0.send_output(vec![send_stats(0, 2, 0, 0.95)])
            .await
            .unwrap();
        eng1.send_output(vec![send_stats(1, 1, 100, f64::NAN)])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while client.rank_output_generation(0) == g0 || client.rank_output_generation(1) == g1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("mixed rank stats processed");

        let mut resp = client.get_loads_by_rank();
        resp.aggregate = EngineAggregateMetricsSnapshot::from_ranks(&resp.loads);
        let bytes = serde_json::to_vec(&resp).expect("serialize /loads");
        let rt: WorkerLoadResponse =
            serde_json::from_slice(&bytes).expect("cold non-finite /loads JSON must deserialize");
        assert_eq!(rt.loads.len(), 2);
        assert_eq!(rt.loads[1].num_running_reqs, 1);
        assert_eq!(rt.loads[1].num_waiting_reqs, 100);
        assert_eq!(rt.total_waiting_reqs(), 100);
        let agg = rt.aggregate.as_ref().expect("aggregate");
        assert_eq!(agg.total_running_reqs, 3);
        assert_eq!(agg.total_waiting_reqs, 100);
        assert!((agg.avg_token_usage - 0.95).abs() < 1e-4);
        assert!((rt.effective_kv_pressure() - 0.95).abs() < 1e-9);

        tokio::time::sleep(Duration::from_millis(25)).await;
        let g0_nan = client.rank_output_generation(0);
        eng0.send_output(vec![send_stats(0, 3, 0, f64::NAN)])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while client.rank_output_generation(0) == g0_nan {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("nan processed");
        tokio::time::sleep(Duration::from_millis(10)).await;
        let polled = client.get_loads_by_rank();
        let row0 = &polled.loads[0];
        assert_eq!(row0.num_used_tokens, 95_000);
        assert!(
            row0.kept_used_tokens_age_ms.is_some_and(|ms| ms >= 25),
            "fallback poll must age substituted token counts, got {:?}",
            row0.kept_used_tokens_age_ms
        );
        let kv_used = row0
            .named_values()
            .find(|v| v.name.as_ref() == KV_TOKENS_USED)
            .expect("kv_tokens_used offered");
        assert_eq!(kv_used.value, 95_000.0);
        assert!(kv_used.age_ms.is_some_and(|ms| ms >= 25));
    }

    #[tokio::test]
    async fn vllm_pd_decode_charges_local_tail_and_keeps_true_prompt_tokens() {
        use std::collections::BTreeSet;

        use engine_zmq_client::{
            codec::encode_msgpack,
            protocol::vllm::output::{
                EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
            },
        };
        use futures::StreamExt;

        let make_req =
            |id: &str, len: usize, kv_json: Option<&str>, prompt_logprobs: Option<i32>| {
                vllm::GenerateRequest {
                    request_id: id.to_string(),
                    input: Some(vllm::generate_request::Input::Tokenized(
                        vllm::TokenizedInput {
                            original_text: String::new(),
                            input_ids: vec![5; len],
                        },
                    )),
                    kv_transfer_params_json: kv_json.map(str::to_string),
                    sampling_params: Some(vllm::SamplingParams {
                        max_tokens: Some(4),
                        prompt_logprobs,
                        ..Default::default()
                    }),
                    stream: true,
                    ..Default::default()
                }
            };
        let finish_id = |id: &str| {
            let out = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                outputs: vec![EngineCoreOutput {
                    request_id: id.to_string().into(),
                    new_token_ids: vec![7],
                    finish_reason: Some(EngineCoreFinishReason::Stop),
                    ..Default::default()
                }],
                finished_requests: Some(BTreeSet::from([id.to_string()])),
                ..Default::default()
            });
            vec![bytes::Bytes::from(encode_msgpack(&out).unwrap())]
        };

        let (client, mut engine, _dir) = connected_pair(RuntimeType::Vllm).await;
        let mut regular = client
            .generate_vllm_streams(make_req("plain", 500, None, None))
            .await
            .expect("plain");
        assert_eq!(next_add(&mut engine).await.request_id, "plain");
        assert_eq!(client.prefill_pending_tokens(), 500);
        engine.send_output(finish_id("plain")).await.unwrap();
        while let Some(item) = regular[0].next().await {
            item.expect("plain item");
        }
        assert_eq!(client.prefill_pending_tokens(), 0);

        const DECODE: Option<&str> = Some(r#"{"do_remote_prefill":true}"#);
        let mut dec = client
            .generate_vllm_streams(make_req("dec-default", 500, DECODE, None))
            .await
            .expect("decode");
        assert_eq!(next_add(&mut engine).await.request_id, "dec-default");
        assert_eq!(client.prefill_pending_tokens(), 1);
        engine.send_output(finish_id("dec-default")).await.unwrap();
        let mut reported = Vec::new();
        while let Some(item) = dec[0].next().await {
            let resp = item.expect("decode item");
            match resp.response {
                Some(vllm::generate_response::Response::Chunk(c)) => {
                    reported.push(c.prompt_tokens);
                }
                Some(vllm::generate_response::Response::Complete(c)) => {
                    reported.push(c.prompt_tokens);
                }
                _ => {}
            }
        }
        assert!(!reported.is_empty());
        assert!(
            reported.iter().all(|&tokens| tokens == 500),
            "true prompt_tokens must be preserved on stream responses: {reported:?}"
        );
        assert_eq!(client.prefill_pending_tokens(), 0);

        client.note_kv_transfer_config("NixlConnector", "kv_consumer", 3);
        let dec_tail = client
            .generate_vllm_streams(make_req("dec-tail3", 500, DECODE, None))
            .await
            .expect("decode tail 3");
        assert_eq!(next_add(&mut engine).await.request_id, "dec-tail3");
        assert_eq!(client.prefill_pending_tokens(), 3);
        drop(dec_tail);
        client.flush_aborts().await;
        assert!(matches!(
            engine.recv().await.unwrap(),
            EngineInbound::Abort(ids) if ids == ["dec-tail3"]
        ));
        assert_eq!(client.prefill_pending_tokens(), 0);

        let dec_short = client
            .generate_vllm_streams(make_req("dec-short", 2, DECODE, None))
            .await
            .expect("decode short");
        assert_eq!(next_add(&mut engine).await.request_id, "dec-short");
        assert_eq!(client.prefill_pending_tokens(), 2);
        drop(dec_short);
        client.flush_aborts().await;
        assert!(matches!(
            engine.recv().await.unwrap(),
            EngineInbound::Abort(ids) if ids == ["dec-short"]
        ));
        assert_eq!(client.prefill_pending_tokens(), 0);

        let scored = client
            .generate_vllm_streams(make_req("dec-scored", 500, DECODE, Some(0)))
            .await
            .expect("scored decode");
        assert_eq!(next_add(&mut engine).await.request_id, "dec-scored");
        assert_eq!(client.prefill_pending_tokens(), 500);
        drop(scored);
        client.flush_aborts().await;
        assert!(matches!(
            engine.recv().await.unwrap(),
            EngineInbound::Abort(ids) if ids == ["dec-scored"]
        ));
        assert_eq!(client.prefill_pending_tokens(), 0);
    }

    #[tokio::test]
    async fn vllm_fan_out_charges_prompt_once_and_clears_on_output_and_cancel() {
        use std::collections::BTreeSet;

        use engine_zmq_client::{
            codec::encode_msgpack,
            protocol::vllm::output::{
                EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
            },
        };
        use futures::StreamExt;

        let fan_req = |id: &str, n: u32, kv_json: Option<&str>| vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![5; 400],
                },
            )),
            kv_transfer_params_json: kv_json.map(str::to_string),
            sampling_params: Some(vllm::SamplingParams {
                n,
                max_tokens: Some(4),
                temperature: Some(0.8),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        let step_id = |id: &str, finish: Option<EngineCoreFinishReason>| {
            let out = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
                engine_index: 0,
                outputs: vec![EngineCoreOutput {
                    request_id: id.to_string().into(),
                    new_token_ids: vec![9],
                    finish_reason: finish,
                    ..Default::default()
                }],
                finished_requests: finish.map(|_| BTreeSet::from([id.to_string()])),
                ..Default::default()
            });
            vec![bytes::Bytes::from(encode_msgpack(&out).unwrap())]
        };

        let (client, mut engine, _dir) = connected_pair(RuntimeType::Vllm).await;
        let mut streams = client
            .generate_vllm_streams(fan_req("fan-a", 4, None))
            .await
            .expect("fan-out");
        let mut ids = Vec::new();
        for _ in 0..4 {
            ids.push(next_add(&mut engine).await.request_id);
        }
        assert_eq!(ids, ["fan-a-0", "fan-a-1", "fan-a-2", "fan-a-3"]);
        assert_eq!(client.prefill_pending_tokens(), 400);

        engine.send_output(step_id("fan-a-2", None)).await.unwrap();
        streams[2].next().await.expect("sub 2 chunk").unwrap();
        assert_eq!(client.prefill_pending_tokens(), 400);

        engine
            .send_output(step_id("fan-a-0", Some(EngineCoreFinishReason::Stop)))
            .await
            .unwrap();
        while let Some(item) = streams[0].next().await {
            item.expect("sub 0");
        }
        assert_eq!(client.prefill_pending_tokens(), 0);

        for (i, id) in [(1, "fan-a-1"), (2, "fan-a-2"), (3, "fan-a-3")] {
            engine
                .send_output(step_id(id, Some(EngineCoreFinishReason::Stop)))
                .await
                .unwrap();
            while let Some(item) = streams[i].next().await {
                item.expect("sibling");
            }
        }
        assert_eq!(client.prefill_pending_tokens(), 0);

        let cancelled = client
            .generate_vllm_streams(fan_req("fan-b", 4, None))
            .await
            .expect("fan-out cancel");
        for _ in 0..4 {
            next_add(&mut engine).await;
        }
        assert_eq!(client.prefill_pending_tokens(), 400);
        drop(cancelled);
        client.flush_aborts().await;
        let mut aborted = Vec::new();
        while aborted.len() < 4 {
            match engine.recv().await.unwrap() {
                EngineInbound::Abort(ids) => aborted.extend(ids),
                other => panic!("expected abort, got {other:?}"),
            }
        }
        aborted.sort();
        assert_eq!(aborted, ["fan-b-0", "fan-b-1", "fan-b-2", "fan-b-3"]);
        assert_eq!(client.prefill_pending_tokens(), 0);

        let pd_fan = client
            .generate_vllm_streams(fan_req("fan-pd", 2, Some(r#"{"do_remote_prefill":true}"#)))
            .await
            .expect("fan-out with do_remote_prefill");
        for _ in 0..2 {
            next_add(&mut engine).await;
        }
        assert_eq!(client.prefill_pending_tokens(), 400);
        drop(pd_fan);
        client.flush_aborts().await;
        let mut aborted = Vec::new();
        while aborted.len() < 2 {
            match engine.recv().await.unwrap() {
                EngineInbound::Abort(ids) => aborted.extend(ids),
                other => panic!("expected abort, got {other:?}"),
            }
        }
        assert_eq!(client.prefill_pending_tokens(), 0);

        let mut scored_req = fan_req("fan-scored", 4, None);
        scored_req.sampling_params.as_mut().unwrap().prompt_logprobs = Some(0);
        let scored_fan = client
            .generate_vllm_streams(scored_req)
            .await
            .expect("scored fan-out");
        for _ in 0..4 {
            next_add(&mut engine).await;
        }
        assert_eq!(client.prefill_pending_tokens(), 1_600);
        drop(scored_fan);
        client.flush_aborts().await;
        assert_eq!(client.prefill_pending_tokens(), 0);
    }

    #[tokio::test]
    async fn vllm_non_pulling_engine_charges_full_prompt_on_remote_prefill_claim() {
        let decode_req = |id: &str| vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![5; 500],
                },
            )),
            kv_transfer_params_json: Some(r#"{"do_remote_prefill":true}"#.to_string()),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };

        for (connector, role, tail, expected) in [
            ("", "", 0, 500),
            ("NixlConnector", "kv_producer", 1, 500),
            ("OffloadingConnector", "kv_both", 1, 500),
            ("MultiConnector", "kv_consumer", 0, 1),
            ("MultiConnector", "kv_consumer", 3, 3),
            ("NixlConnector", "kv_consumer", 0, 1),
        ] {
            let (client, mut engine, _dir) = connected_pair(RuntimeType::Vllm).await;
            client.note_kv_transfer_config(connector, role, tail);
            let streams = client
                .generate_vllm_streams(decode_req("dec"))
                .await
                .expect("submit");
            assert_eq!(next_add(&mut engine).await.request_id, "dec");
            assert_eq!(
                client.prefill_pending_tokens(),
                expected,
                "connector={connector:?} role={role:?} tail={tail}"
            );
            drop(streams);
            client.flush_aborts().await;
            assert_eq!(client.prefill_pending_tokens(), 0);
        }
    }

    #[tokio::test]
    async fn vllm_dp_fan_out_pins_siblings_to_child_zero_rank_and_handles_opaque_ranks() {
        let fan_req = |id: &str, n: u32| vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![5; 400],
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                n,
                max_tokens: Some(4),
                temperature: Some(0.8),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 2).await;
        let streams = client
            .generate_vllm_streams(fan_req("dp-fan", 4))
            .await
            .expect("indexed dp fan-out");
        let target = streams[0].engine_id().engine_index().expect("indexed rank") as usize;
        let other = 1 - target;
        assert!(
            streams
                .iter()
                .all(|s| s.engine_id() == streams[0].engine_id()),
            "all fan-out siblings must pin to child 0's rank"
        );
        for i in 0..4 {
            assert_eq!(
                next_add(&mut engines[target]).await.request_id,
                format!("dp-fan-{i}")
            );
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(100), engines[other].recv())
                .await
                .is_err(),
            "other DP rank must receive no fan-out sibling"
        );
        assert_eq!(client.prefill_pending_tokens(), 400);
        drop(streams);
        client.flush_aborts().await;
        assert_eq!(client.prefill_pending_tokens(), 0);

        // Opaque (unindexed) ranks cannot be pinned via `data_parallel_rank`: siblings that
        // spread across distinct engines each charge their own prompt.
        let dir2 = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir2.path().join(name).display());
        let (hs, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (client_res, e0_res, e1_res) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &input,
                &output,
                2,
                "org/repo".to_string(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            connect_to_frontend(&hs, EngineId::from(b"opaque-0"), default_ready_response()),
            connect_to_frontend(&hs, EngineId::from(b"opaque-1"), default_ready_response()),
        );
        let client = client_res.expect("opaque dp client");
        let (mut e0, mut e1) = (e0_res.expect("e0"), e1_res.expect("e1"));
        let streams = client
            .generate_vllm_streams(fan_req("opaque-fan", 4))
            .await
            .expect("opaque dp fan-out");
        let ((), ()) = tokio::join!(
            async {
                next_add(&mut e0).await;
                next_add(&mut e0).await;
            },
            async {
                next_add(&mut e1).await;
                next_add(&mut e1).await;
            },
        );
        assert_eq!(client.prefill_pending_tokens(), 800);
        drop(streams);
        client.flush_aborts().await;
        assert_eq!(client.prefill_pending_tokens(), 0);
    }

    #[tokio::test]
    async fn vllm_scored_dp_fan_out_spreads_unpinned_preserves_pin_and_charges_each_choice() {
        let scored_req = |id: &str, n: u32, pin: Option<i32>| vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: vec![5; 400],
                },
            )),
            data_parallel_rank: pin,
            sampling_params: Some(vllm::SamplingParams {
                n,
                max_tokens: Some(4),
                temperature: Some(0.8),
                prompt_logprobs: Some(0),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 2).await;
        let [e0, e1] = engines.as_mut_slice() else {
            panic!("expected 2 ranks");
        };

        let unpinned = client
            .generate_vllm_streams(scored_req("scored-spread", 2, None))
            .await
            .expect("unpinned scored fan-out");
        assert_ne!(
            unpinned[0].engine_id(),
            unpinned[1].engine_id(),
            "unpinned scored fan-out must spread across idle DP ranks"
        );
        let (a0, a1) = tokio::join!(next_add(e0), next_add(e1));
        assert_eq!(a0.data_parallel_rank, None);
        assert_eq!(a1.data_parallel_rank, None);
        assert_eq!(client.prefill_pending_tokens(), 800);
        drop(unpinned);
        client.flush_aborts().await;
        let _ = tokio::join!(e0.recv(), e1.recv());
        assert_eq!(client.prefill_pending_tokens(), 0);

        let pinned = client
            .generate_vllm_streams(scored_req("scored-pin", 2, Some(1)))
            .await
            .expect("pinned scored fan-out");
        assert!(
            pinned
                .iter()
                .all(|s| s.engine_id().engine_index() == Some(1)),
            "explicit caller DP pin must be preserved on scored fan-out"
        );
        for i in 0..2 {
            let add = next_add(e1).await;
            assert_eq!(add.request_id, format!("scored-pin-{i}"));
            assert_eq!(add.data_parallel_rank, Some(1));
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(100), e0.recv())
                .await
                .is_err(),
            "unselected DP rank must receive no pinned sibling"
        );
        assert_eq!(client.prefill_pending_tokens(), 800);
        drop(pinned);
        client.flush_aborts().await;
        assert_eq!(client.prefill_pending_tokens(), 0);
    }
}
