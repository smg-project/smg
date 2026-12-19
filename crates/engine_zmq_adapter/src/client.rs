//! [`ZmqEngineClient`]: the connected engine behind each engine's gRPC client
//! surface, one connection for any of the four dialects of [`ZmqDialect`],
//! plus the connect entry points and metadata reads.

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    num::NonZeroUsize,
    path::Path,
    sync::{Arc, OnceLock},
    time::Duration,
};

use engine_zmq_client::{
    check_engine_layouts,
    codec::{add_request_capacity, tensor::encode_with_aux_frames, OpaqueValue},
    connect_handshake,
    connector::{Client, EngineCoreClient, SglangClient, TokenSpeedClient, TrtllmClient},
    protocol::{
        handshake::{EngineCoreReadyResponse, REQUEST_KIND_ENCODE},
        kv_transfer::KvTransferStats,
        sglang::{request::SglangRequest, takes_dispatch_notices, SglangProtocol},
        tokenspeed::{
            request::TokenSpeedRequestType, wire_carries_control_calls, TokenSpeedProtocol,
        },
        trtllm::TrtllmProtocol,
        vllm::{request::EngineCoreRequest, sampling::EngineCoreSamplingParams, VllmProtocol},
        EngineLoad, EngineProtocol,
    },
    ConnectedEngine, EngineCount, HandshakeConfig, LoadSignal, StartupBudget,
};
use futures::StreamExt;
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::worker::{RuntimeType, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerType};
use smg_grpc_client::{
    constraint_refused_status, sglang_managed::proto as managed, sglang_proto, tokenspeed_proto,
    trtllm_proto, vllm_proto as vllm,
};
use tokio::{sync::watch, time::Instant};

#[cfg(unix)]
use crate::sockets::{is_leftover_handshake_socket, unlink_stale_socket};
use crate::{
    abort_status::engine_abort_status,
    eos::EosTokenIds,
    pin_yield::PinYieldNote,
    sglang::{
        aggregate_control, cache_partition_fields_arg, constraint_ref as sglang_constraint_ref,
        control_outcome, encode_media_refs, fan_out_sglang_requests, room_residue_rank,
        send_answer_tag_as_schema as sglang_send_answer_tag_as_schema,
        translate_embed_request_sglang, translate_request_sglang, RankPlacement, SglangConnection,
        SglangGenerateStream, SglangProfileStart,
    },
    sglang_encode::{EncodeDispatchRequest, EncodeNotice, SglangEncodeDispatcher},
    sglang_v41_items::PerImageItems,
    sockets::{ensure_ipc_socket_dir, zmq_socket_addresses, Handshake},
    stream::{RequestDeadline, ZmqGenerateStream},
    structured_outputs::{
        refuse_unenforceable_constraint, StructuredOutputsBackendConfig, StructuredOutputsSupport,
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
        refuse_too_many_stop_token_ids,
        send_answer_tag_as_schema as vllm_send_answer_tag_as_schema, translate_media,
        translate_request_with_media, translated_from_processed, validate_token_ids,
        ProcessedMedia, StopIdCaps, TranslatedMedia, VllmGenerateStream, VocabBounds,
    },
};

/// How long the one-time `get_supported_tasks` utility call may take; the
/// engine answers it between scheduler steps.
const SUPPORTED_TASKS_TIMEOUT: Duration = Duration::from_secs(30);

/// What a connection nobody configured enforces of a structured request, by
/// dialect: the wire that stamps a backend on each structured request ran
/// the engine's `auto` (xgrammar, every kind) before this support existed
/// and keeps it, refusing what it refused; the wires that stamp none judged
/// nothing ahead of their engine and keep that too, so a gateway's direct
/// link to an engine on another backend refuses nothing the engine would
/// enforce. The servicer that launched the engine sets the real support.
pub(crate) fn default_structured_outputs_support(dialect: ZmqDialect) -> StructuredOutputsSupport {
    match dialect {
        ZmqDialect::Vllm => StructuredOutputsSupport::default(),
        ZmqDialect::TokenSpeed | ZmqDialect::Sglang | ZmqDialect::Trtllm => {
            StructuredOutputsBackendConfig::Other.into()
        }
    }
}

/// The connector params a refused request must still release: NIXL's
/// `do_remote_prefill` marks a PD decode side whose prefill side holds blocks
/// for it until told otherwise. `None` for every other request.
pub fn kv_transfer_rejection_params(req: &vllm::GenerateRequest) -> Option<serde_json::Value> {
    let params = kv_transfer_params(req).ok().flatten()?;
    params
        .get("do_remote_prefill")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
        .then_some(params)
}

/// The engine protocol a ZMQ backend speaks — a closed set: the transport has
/// an adapter for exactly these engines. Resolved once at connect time and
/// exposed by [`ZmqEngineClient::dialect`] so every per-engine dispatch on the
/// ZMQ lane (request building, multimodal, EOS) matches on the same variants
/// with no unreachable arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZmqDialect {
    /// vLLM EngineCore.
    Vllm,
    /// TokenSpeed.
    TokenSpeed,
    /// SGLang's scheduler, behind the SMG plugin that performs the handshake.
    Sglang,
    /// TensorRT-LLM's LLM API, behind the shim that performs the handshake.
    Trtllm,
}

impl ZmqDialect {
    /// The dialect the ZMQ lane speaks to an engine of `runtime`, or none
    /// for a runtime with no ZMQ engine adapter.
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

    /// The prefix-cache partition fields that this dialect's translation gives
    /// to the engine, comma-separated. `None` means no field.
    pub fn cache_partition_fields(self) -> Option<&'static str> {
        match self {
            Self::Vllm => Some("cache_salt"),
            Self::Sglang => Some("cache_salt,extra_key"),
            Self::TokenSpeed | Self::Trtllm => None,
        }
    }
}

/// The connected client for a [`ZmqDialect`]. All share the transport and
/// handshake; only the request/output struct shapes and the translation to/from
/// SMG proto differ.
#[derive(Clone)]
pub(crate) enum ZmqBackend {
    Vllm(Arc<EngineCoreClient>),
    TokenSpeed(Arc<TokenSpeedClient>),
    Sglang(Arc<SglangClient>),
    Trtllm(Arc<TrtllmClient>),
}

impl ZmqBackend {
    /// The engine's name as the adapter's refusals say it.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Vllm(_) => "vLLM",
            Self::TokenSpeed(_) => "TokenSpeed",
            Self::Sglang(_) => "SGLang",
            Self::Trtllm(_) => "TensorRT-LLM",
        }
    }
}

/// The refusal of a call made before an engine is connected.
pub(crate) fn no_engine() -> tonic::Status {
    tonic::Status::unavailable("no connected ZMQ engine")
}

/// The refusal of an operation asked of a backend that does not serve it;
/// `backend` names the backends that do, article included.
fn only_on(operation: &str, backend: &str) -> tonic::Status {
    tonic::Status::unimplemented(format!("{operation} is only available on {backend}"))
}

/// The refusal of a request whose wire is another engine's: the connected
/// backend's name and the wire the request came on.
fn wrong_wire(backend: &ZmqBackend, wire: &str, request: &str) -> tonic::Status {
    let name = backend.name();
    tonic::Status::internal(format!(
        "{name} ZMQ backend cannot serve a {wire} {request} request"
    ))
}

/// Per-connection constants of a [`ZmqEngineClient`], fixed at connect time.
pub(crate) struct ZmqConnectionMeta {
    /// Model id advertised for metadata (the engine does not report it on the
    /// wire; it is configured at worker registration).
    model_id: String,
    /// EOS ids attached to every vLLM request (the engine can't stop at EOS
    /// without them).
    eos: EosTokenIds,
    /// Tokenizer-derived EOS ids, adopted once when `eos` came back empty
    /// (the model id is a repo id, not a local directory). Lives here rather
    /// than on the client so every clone shares the one adoption.
    tokenizer_eos: OnceLock<EosTokenIds>,
    /// What the engine enforces of a structured request, set once by the
    /// caller that knows it (the servicer that launched the engine); unset
    /// is the engine's `auto`, every kind taken
    /// ([`StructuredOutputsSupport::default`]).
    structured_outputs: OnceLock<StructuredOutputsSupport>,
    /// The model's and the tokenizer's vocabulary bounds, set once by the
    /// caller that knows them (the servicer); unset skips the out-of-vocab
    /// token-id checks.
    vocab_bounds: OnceLock<VocabBounds>,
    /// Set once by the caller that knows it (the servicer that launched the
    /// engine) when the engine's KV connector pulls a PD decode side's prompt
    /// KV on `do_remote_prefill`: how many trailing prompt tokens the engine
    /// still computes itself after the pull. Only then does a request's
    /// handoff claim loosen its prompt bound, and only ahead of that tail
    /// (see [`ZmqEngineClient::note_kv_transfer_config`]).
    remote_kv_local_tail: OnceLock<NonZeroUsize>,
    /// The engine's supported tasks (`get_supported_tasks`), fetched on first
    /// use and kept for the connection, as vLLM's frontend keeps them.
    supported_tasks: tokio::sync::OnceCell<Arc<[String]>>,
    /// Set once by the caller that knows it (the servicer that launched the
    /// engine) when the engine was started to cut a long prompt down to its
    /// own bound instead of refusing it: the prompt admission then applies
    /// no upper bound on this connection
    /// (see [`ZmqEngineClient::note_engine_truncates_long_prompts`]).
    engine_truncates_long_prompts: OnceLock<()>,
    /// Set once by the caller that knows it (the servicer that launched the
    /// engine) when the engine places a disaggregated request, one carrying
    /// a rendezvous room, on the data-parallel rank of the room's residue:
    /// such a request is placed there on this connection, a pin that
    /// disagrees yielding to it
    /// (see [`ZmqEngineClient::note_engine_places_by_rendezvous_room`]).
    engine_places_by_rendezvous_room: OnceLock<()>,
    /// See [`ZmqEngineClient::note_engine_ranks_are_replicas`].
    engine_ranks_are_replicas: OnceLock<()>,
    /// A pin's yield to the room on this connection: the first is logged at
    /// WARN, the rest at DEBUG (`PinYieldNote`).
    pin_yield: PinYieldNote,
    /// The bound on every generate request this connection opens, from its
    /// dispatch to its last message, set once by the caller that knows it
    /// (see [`ZmqEngineClient::set_request_timeout`]); unset leaves the
    /// streams unbounded.
    request_timeout: OnceLock<Duration>,
    /// What the ranks declared at their handshakes of a batch that goes on
    /// as one item an image, read once here for every request of the
    /// connection ([`PerImageItems::declared`]): on the SGLang wire, whose
    /// translation alone asks it.
    per_image: PerImageItems,
    /// Whether every rank's scheduler takes the encode dispatch's failure
    /// notice ([`takes_dispatch_notices`]), read once at the handshake: a
    /// request whose media goes to the encoders is refused before its
    /// dispatch on a connection where one does not. Only the SGLang wire's
    /// generate path asks it.
    ranks_take_dispatch_notices: bool,
    /// What the ranks declared at their handshakes of where a request is
    /// placed, of the logprob columns and of an item's grid tensors, read
    /// once here for every request of the connection
    /// ([`TokenSpeedHandshakes::declared`]): on the TokenSpeed wire, whose
    /// generate path and load report alone ask it.
    tokenspeed: TokenSpeedHandshakes,
    /// Shared by all requests on this connection when idle-child demotion is enabled.
    tokenspeed_session_cache: OnceLock<SessionCache>,
    /// The caps on distinct stop ids the ranks' releases hold vLLM requests
    /// to, and the engine's own where the servicer set it
    /// ([`ZmqEngineClient::set_max_stop_token_ids`]).
    stop_id_caps: StopIdCaps,
    /// Engines the search of [`ZmqEngineClient::rank_load`] compared: read
    /// by the tests alone.
    #[cfg(test)]
    engines_compared: AtomicUsize,
}

/// Bind the SMG-side ZMQ sockets and complete the handshake with the
/// engine(s): the single connect path for a worker's `ipc://` or `tcp://` URL
/// (see `zmq_socket_addresses`), driven only by the worker's background
/// handshake driver. `model_id` is
/// the config-resolved served model (EngineCore reports none). `engine_count`
/// is the number of DP engines that will dial this worker's sockets (1 for an
/// ungrouped worker), or [`EngineCount::Declared`] for as many as the engines
/// declare. `startup` is the longest any one stage of the handshake
/// (an engine's HELLO, its READY, its registration on the input socket) may
/// stay silent: the gateway did not launch the engine and sees no sign of
/// life from it beside the wire, so this bound alone must cover the engine's
/// init between its HELLO and its READY. `request_timeout` is the gateway's
/// bound on a request to a worker (`--request-timeout-secs`), which every
/// generate stream this connection opens ends at, counted from its dispatch
/// (see [`ZmqEngineClient::set_request_timeout`]); `None` leaves the
/// streams unbounded. Errors are plain reasons; the worker layer wraps them
/// in its own error type.
pub async fn connect_for_worker(
    base_url: &str,
    model_id: String,
    runtime: RuntimeType,
    handshake_override: Option<&str>,
    engine_count: impl Into<EngineCount>,
    startup: Duration,
    request_timeout: Option<Duration>,
) -> Result<ZmqEngineClient, String> {
    // This dialect is served through its gRPC servicer: the gateway's direct
    // lane has no request builder for it, so a worker registered on it is
    // refused here, at registration, instead of handshaken, counted healthy
    // and failed on every request.
    if matches!(runtime, RuntimeType::Trtllm) {
        return Err(format!(
            "runtime {runtime} is served through its gRPC servicer, not the gateway's direct \
             ZMQ lane"
        ));
    }
    // The engine can't stop at EOS on its own (it has no tokenizer or model
    // config); resolve the EOS ids from the local model dir so every request
    // carries them.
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

/// [`connect_for_worker`] with the EOS set supplied by the caller: bind the
/// data-plane sockets under `base_url`, clear stale socket files, and complete
/// the handshake. For a frontend that already knows the model's EOS ids from
/// the engine's own config (the Rust gRPC servicer) and has no model dir to
/// read them from. `startup` bounds the handshake: the gateway's connector
/// passes its configured per-stage bound as a plain [`Duration`]; a servicer
/// that launches its own engine passes a [`StartupBudget`] shaped by what
/// that engine's start may take and by the signs of life it sees from the
/// engine process. `handshake` is
/// the endpoint the engine dials: a registered worker's is tcp-only
/// ([`Handshake::registered`]); a servicer's own link may bind an `ipc://`
/// socket ([`Handshake::TcpOrIpc`]).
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
    // ZMQ refuses to bind over an existing ipc socket file, so leftovers from
    // a dead gateway would fail every reconnect with a bare transport error.
    // The dir is verified owner-only above, and a live gateway can't leave
    // these behind (each worker URL is bound by at most one process), so any
    // existing socket file here is stale by construction.
    #[cfg(unix)]
    {
        unlink_stale_socket(&input).await?;
        unlink_stale_socket(&output).await?;
        // The handshake's directory is the caller's choice and is not
        // verified above, and nothing keeps its address to one process: its
        // leftover is swept only where the directory and the socket are this
        // user's own and no listener answers.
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

/// Run for a request's caller as each of its frames is queued for the
/// engine's input writer: a request refused before that never runs it.
pub use engine_zmq_client::AtSend;

/// Direct ZMQ connection to a same-host engine (vLLM EngineCore or TokenSpeed),
/// presented behind the vLLM gRPC client surface.
#[derive(Clone)]
pub struct ZmqEngineClient {
    backend: ZmqBackend,
    /// Connection-constant metadata, shared so cloning the client (once per
    /// request, via `BackendClient`) stays a pointer bump.
    meta: Arc<ZmqConnectionMeta>,
}

/// Lowercase hex-encode raw protobuf bytes for the managed plugin control envelope.
fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// External encoder assignment for a managed Prefill request.
///
/// `encoder_urls` holds the ordered receive endpoints indexed by `image_counts`
/// and `video_counts`, matching SGLang's `encoder_urls` + `num_items_assigned`.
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
    /// `external` is `Some(...)` on Prefill with the ordered encoder receive endpoints
    /// and per-encoder modality counts.
    pub async fn generate_sglang_managed(
        &self,
        mut req: sglang_proto::GenerateRequest,
        binding: &managed::InputBinding,
        external: Option<&ManagedExternalEncode>,
        manifest: Option<&managed::PreparedDecodeInput>,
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
                    cap.version != 1 || cap.role != role || cap.layout != binding.layout_contract
                })
        }) {
            return Err(tonic::Status::failed_precondition(
                "native scheduler lacks matching managed plugin capability",
            ));
        }
        self.check_sglang_thinking_budget(&req)?;
        if let Some(input) = manifest {
            req.tokenized
                .as_mut()
                .ok_or_else(|| tonic::Status::invalid_argument("missing managed tokenized input"))?
                .input_ids
                .clone_from(&input.unpadded_ids);
        }
        if let Some(sp) = req.sampling_params.as_mut() {
            let support = self.structured_outputs_support();
            sglang_send_answer_tag_as_schema(sp, support);
            refuse_unenforceable_constraint(sglang_constraint_ref(sp), support)
                .map_err(constraint_refused_status)?;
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
            // Prefill placement follows `binding.bootstrap.room` authoritatively;
            // clear any caller pin before translation so `room_residue_rank`
            // below performs the single pin-yield check without pre-rejecting it.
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
        let mut envelope = vec![
            (OpaqueValue::from("role"), OpaqueValue::from(role)),
            (
                OpaqueValue::from("binding"),
                OpaqueValue::from(hex_encode(&binding.encode_to_vec())),
            ),
            (
                OpaqueValue::from("text_only"),
                OpaqueValue::from(external.is_some_and(|ext| !ext.has_media())),
            ),
        ];
        if let Some(manifest) = manifest {
            envelope.push((
                OpaqueValue::from("manifest"),
                OpaqueValue::from(hex_encode(&manifest.encode_to_vec())),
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

    /// Bind the frontend sockets and complete the handshake with the engine(s),
    /// which must already be running and dialing `handshake_address`.
    ///
    /// `input_address`/`output_address` are the data-plane endpoints SMG binds
    /// and the engines connect to (`ipc://` for a same-host engine, `tcp://`
    /// for engines on other hosts). `handshake_config` carries the number of DP
    /// ranks to await ([`EngineCount`]; a plain count is exact) and optional
    /// leader `parallel_config` values for `INIT`. `runtime` selects the wire
    /// protocol spoken over the shared transport (vLLM EngineCore vs
    /// TokenSpeed). `startup` bounds the handshake (see [`StartupBudget`]; a
    /// plain [`Duration`] is a per-message timeout).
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
        // Resolve the dialect before the handshake: no silent fallback for a
        // runtime with no ZMQ engine adapter, and no such engine ever dials in,
        // so the handshake would just block for the full timeout.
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
        // Once per engine, before its first request: an engine whose request
        // structs are positional declares their field order at the handshake,
        // and the protocol compares the prefixes its encoders fill against
        // it, so a struct that moved under this client is named here instead
        // of failing every request.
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
        let tokenspeed = match dialect {
            ZmqDialect::TokenSpeed => TokenSpeedHandshakes::declared(&transport.engines),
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
        let backend = match dialect {
            ZmqDialect::Vllm => ZmqBackend::Vllm(Arc::new(EngineCoreClient::new(transport))),
            ZmqDialect::TokenSpeed => {
                ZmqBackend::TokenSpeed(Arc::new(TokenSpeedClient::new(transport)))
            }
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
                vocab_bounds: OnceLock::new(),
                remote_kv_local_tail: OnceLock::new(),
                supported_tasks: tokio::sync::OnceCell::new(),
                engine_truncates_long_prompts: OnceLock::new(),
                engine_places_by_rendezvous_room: OnceLock::new(),
                engine_ranks_are_replicas: OnceLock::new(),
                pin_yield: PinYieldNote::default(),
                request_timeout: OnceLock::new(),
                per_image,
                ranks_take_dispatch_notices,
                tokenspeed,
                tokenspeed_session_cache: OnceLock::new(),
                stop_id_caps,
                #[cfg(test)]
                engines_compared: AtomicUsize::new(0),
            }),
        };
        // Every wire bounds a prompt by the window the engine reported
        // (`crate::context_window`); an engine that reported none leaves
        // prompts unbounded before it, said once here. An encode server runs
        // no language model, takes no prompt and reports no window.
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

    /// Adopt the tokenizer's EOS ids when the connect-time model-dir lookup
    /// found none (the worker's model id is a repo id, not a local path).
    ///
    /// Without this the primary EOS id would only ride `stop_token_ids`, and
    /// an EOS finish would be reported as `matched_stop = <eos id>` — so the
    /// same model would answer differently depending on whether its files
    /// happen to be local.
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

    /// Set what the engine enforces of a structured request: its grammar
    /// backend and the constraint kinds that backend compiles, as the
    /// servicer that launched the engine read them off its configuration.
    /// Every wire refuses a constraint outside it before the engine
    /// ([`refuse_unenforceable_constraint`]); the wire that stamps a backend
    /// on each structured request stamps this one, since such an engine keeps
    /// the backend of its first structured request for its life. A connection
    /// nobody configures (the gateway's own worker link) keeps what its wire
    /// ran before this support existed
    /// (`default_structured_outputs_support`). The first call wins.
    pub fn set_structured_outputs_support(&self, support: StructuredOutputsSupport) {
        let _ = self.meta.structured_outputs.set(support);
    }

    /// What the engine enforces of a structured request
    /// ([`Self::set_structured_outputs_support`]); until set, the wire's own
    /// default ([`default_structured_outputs_support`]).
    fn structured_outputs_support(&self) -> StructuredOutputsSupport {
        self.meta
            .structured_outputs
            .get()
            .copied()
            .unwrap_or_else(|| default_structured_outputs_support(self.dialect()))
    }

    /// Bound every generate request this connection opens from here on by
    /// `timeout`, counted from the request's dispatch over the call that
    /// opens its stream and over every message on it: a merged stream
    /// ([`ZmqGenerateStream`]) still waiting on the engine at the deadline
    /// ends there with a `DEADLINE_EXCEEDED` and its engine-side requests
    /// are aborted, as a dropped stream's are.
    /// The gateway's worker link sets its `--request-timeout-secs` here, the
    /// bound its HTTP worker client carries; a connection nobody bounds
    /// (a servicer's own link, whose caller bounds the gRPC call) leaves its
    /// streams open for as long as the caller reads them. Set once: a later
    /// call changes nothing.
    pub fn set_request_timeout(&self, timeout: Duration) {
        let _ = self.meta.request_timeout.set(timeout);
    }

    /// The engine was started to cut a long prompt down to its own bound
    /// instead of refusing it, as the launcher that started it knows: the
    /// prompt admission applies no upper bound on this connection from now
    /// (an empty prompt is still refused; see the `context_window` module).
    /// Set once: a later call changes nothing.
    pub fn note_engine_truncates_long_prompts(&self) {
        let _ = self.meta.engine_truncates_long_prompts.set(());
    }

    /// The engine places a disaggregated request (one carrying a rendezvous
    /// room) on the data-parallel rank of the room's residue, as the
    /// launcher that started it knows: the prefill side of a disaggregated
    /// pair whose engine follows the room, where the engine's KV sender
    /// fails a request that runs elsewhere and the decode side looks for the
    /// KV. A request with a room goes to that rank on this connection from
    /// now, a pin that disagrees yielding to it (logged at WARN once per
    /// connection, at DEBUG after); a request without a room, and every
    /// request on a connection nobody notes this on (an aggregated engine, a
    /// decode side), is placed by its pin. Set once: a later call changes
    /// nothing.
    pub fn note_engine_places_by_rendezvous_room(&self) {
        let _ = self.meta.engine_places_by_rendezvous_room.set(());
    }

    /// The ranks of an engine that places by the room
    /// ([`Self::note_engine_places_by_rendezvous_room`]) are plain
    /// data-parallel replicas, as the launcher that started it knows: from
    /// now a room-placed request names its rank to the engine, whose KV
    /// sender fails an unnamed one on every replica but the first.
    pub fn note_engine_ranks_are_replicas(&self) {
        let _ = self.meta.engine_ranks_are_replicas.set(());
    }

    /// The window the prompt admission applies on this connection: the
    /// engine's context window, or none (`0`) for an engine that cuts long
    /// prompts down itself ([`Self::note_engine_truncates_long_prompts`]).
    fn prompt_bound(&self) -> Result<u64, tonic::Status> {
        if self.meta.engine_truncates_long_prompts.get().is_some() {
            return Ok(0);
        }
        self.context_window()
    }

    /// The deadline of a generate request dispatched now, when the
    /// connection bounds its requests (see [`Self::set_request_timeout`]).
    fn request_deadline(&self) -> Option<RequestDeadline> {
        self.meta
            .request_timeout
            .get()
            .map(|timeout| RequestDeadline::after(*timeout))
    }

    /// Bound client-supplied token ids (prompt, `stop_token_ids`,
    /// `logit_bias`) by the model's vocabulary, as vLLM's frontend does: an
    /// out-of-range id reaching the engine faults the GPU. The tokenizer's
    /// largest id (added tokens included) widens the bound where vLLM's does,
    /// at the prompt positions whose embedding comes from elsewhere; unknown,
    /// those positions get the model's. A zero `model_vocab_size` leaves the
    /// checks off. The first call wins.
    pub fn set_vocab_size(&self, model_vocab_size: u32, tokenizer_max_token_id: Option<u32>) {
        if model_vocab_size > 0 {
            let _ = self
                .meta
                .vocab_bounds
                .set(VocabBounds::new(model_vocab_size, tokenizer_max_token_id));
        }
    }

    /// The vocabulary bounds, once [`Self::set_vocab_size`] set them.
    pub(crate) fn vocab_bounds(&self) -> Option<VocabBounds> {
        self.meta.vocab_bounds.get().copied()
    }

    /// Whether a vLLM request of this connection may be held to a cap on
    /// distinct stop ids: some rank names no release before the cap.
    pub fn stop_token_ids_capped(&self) -> bool {
        self.meta.stop_id_caps.some_rank_held()
    }

    /// Hold the vLLM requests of this connection to the engine's own cap on
    /// distinct stop ids, `max`, in place of vLLM's default of 128. The
    /// engine reports none, so only the servicer calls this: it launched the
    /// engine and reads its `VLLM_MAX_STOP_TOKEN_IDS` as vLLM's own frontend
    /// does, for the ranks it launched: those below `local_ranks`, or every
    /// rank where `None`. A rank launched elsewhere is presumed at the
    /// default, so only a lower `max` holds there. It applies only to a rank
    /// whose release has the cap. The first call wins.
    pub fn set_max_stop_token_ids(&self, max: usize, local_ranks: Option<u32>) {
        self.meta.stop_id_caps.set_max(max, local_ranks);
    }

    /// Note the engine's KV connector and role, as the servicer reports
    /// them for PD (`kv_connector` projects a `MultiConnector` onto its one
    /// P2P child), and `local_tail`: how many trailing prompt tokens a decode
    /// side still computes itself after the pull (at least the last, which
    /// is recomputed to sample the next; more where the connector pulls short
    /// of a speculative drafter's prefill lookahead). When that connector
    /// pulls a decode side's prompt KV on `do_remote_prefill: true` (NIXL,
    /// Mooncake, MoRIIO, as a consumer), a request claiming that handoff has
    /// its prompt ahead of the tail held to vLLM's own bound rather than the
    /// model's (see `validate_token_ids`). Any other configuration leaves the
    /// claim changing nothing: such an engine computes the prompt itself. So
    /// does a zero `local_tail` (unknown): the tail is never assumed to be
    /// one token. The first matching call wins.
    pub fn note_kv_transfer_config(&self, kv_connector: &str, kv_role: &str, local_tail: u32) {
        let Some(tail) = NonZeroUsize::new(local_tail as usize) else {
            return;
        };
        if pulls_on_do_remote_prefill(kv_connector, kv_role) {
            let _ = self.meta.remote_kv_local_tail.set(tail);
        }
    }

    /// The tasks the engine's model runner serves (vLLM's
    /// `get_supported_tasks` utility call, which its frontend makes once and
    /// validates every request against), fetched on first use.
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

    /// The EOS set attached to requests: the connect-time set, or the adopted
    /// tokenizer set when that one was empty.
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

    /// The engine runtime behind this connection, widened to the open
    /// [`RuntimeType`] for callers that report it alongside gRPC backends.
    pub fn runtime(&self) -> RuntimeType {
        match self.dialect() {
            ZmqDialect::Vllm => RuntimeType::Vllm,
            ZmqDialect::TokenSpeed => RuntimeType::TokenSpeed,
            ZmqDialect::Sglang => RuntimeType::Sglang,
            ZmqDialect::Trtllm => RuntimeType::Trtllm,
        }
    }

    /// The engines connected on the shared transport (same handshake for both
    /// protocols), each with the facts its handshake declared.
    pub fn engines(&self) -> &[ConnectedEngine] {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.engines(),
            ZmqBackend::TokenSpeed(client) => client.engines(),
            ZmqBackend::Sglang(client) => client.engines(),
            ZmqBackend::Trtllm(client) => client.engines(),
        }
    }

    /// The vLLM EngineCore client behind this connection, for RPCs only the
    /// vLLM wire defines; `operation` names the RPC in the refusal any other
    /// backend answers.
    pub(crate) fn vllm_client(&self, operation: &str) -> Result<&EngineCoreClient, tonic::Status> {
        match &self.backend {
            ZmqBackend::Vllm(client) => Ok(client),
            ZmqBackend::TokenSpeed(_) | ZmqBackend::Sglang(_) | ZmqBackend::Trtllm(_) => {
                Err(only_on(operation, "a vLLM ZMQ backend"))
            }
        }
    }

    /// Any connected SGLang rank can receive a generation request.
    pub fn sglang_supports_thinking_budget(&self) -> bool {
        let ranks = self.engines();
        !ranks.is_empty()
            && ranks
                .iter()
                .all(|rank| rank.ready_response.supports_thinking_token_budget)
    }

    /// Check an explicit budget against the capabilities from the scheduler handshakes.
    pub fn check_sglang_thinking_budget(
        &self,
        req: &sglang_proto::GenerateRequest,
    ) -> Result<(), tonic::Status> {
        if req
            .sampling_params
            .as_ref()
            .is_some_and(|params| params.thinking_token_budget.is_some())
            && !self.sglang_supports_thinking_budget()
        {
            return Err(tonic::Status::invalid_argument(
                "thinking_token_budget requires an active SGLang reasoning token filter",
            ));
        }
        Ok(())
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

    /// The first connected engine's handshake `READY` response: the
    /// connection-constant engine facts (context length, dtype, parallel
    /// sizes, KV capacity) a frontend re-exposes as metadata.
    pub fn ready_response(&self) -> Option<&EngineCoreReadyResponse> {
        self.engines().first().map(|engine| &engine.ready_response)
    }

    /// The data-parallel ranks this connection serves: one connected engine
    /// per rank (a pinned request is placed on the engine of its index and
    /// refused past this count, `get_loads` names an entry per engine). The
    /// handshake's `data_parallel_size` is not this figure: ranks launched
    /// independently each report a size of one.
    pub fn engine_count(&self) -> usize {
        self.engines().len()
    }

    /// Check the disaggregation role every connected engine declared against
    /// `registered`, the role its worker is registered for
    /// ([`WorkerType::Regular`] for one that serves whole requests): a prefill
    /// engine registered as a decode worker, or a whole-request engine as
    /// either, fails its connection with both roles named instead of failing
    /// every request it takes. An encode worker needs the wire's encode
    /// request, so an engine that does not list it (one before the request,
    /// or a scheduler) fails the connection of an encode registration whatever
    /// else it declares, as the servicer refuses the same engine at its link.
    /// A prefill or encode worker's requests name its engine's bootstrap
    /// rendezvous, which on this lane only the handshake supplies (the
    /// worker's URL names the frontend's own bind, not the engine's host), so
    /// an engine that declares no bootstrap address fails the connection of
    /// either registration, whatever else it declares, instead of sending
    /// every disaggregated request out with an empty host. An engine that
    /// predates the declaration (it lists no request types) is otherwise not
    /// checked.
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

    /// The engine's context window as the ready handshake reported it (`0`
    /// from an engine that reported none), the bound every wire's prompt
    /// admission applies ([`crate::context_window`]); a connected engine is
    /// required.
    fn context_window(&self) -> Result<u64, tonic::Status> {
        self.engines()
            .first()
            .map(|engine| engine.ready_response.max_model_len)
            .ok_or_else(no_engine)
    }

    /// Capture identities from every connected replica, or none if any replica
    /// has no identity. The first engine alone cannot identify a grouped worker.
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

    /// The unmerged half of [`Self::generate_vllm`], one stream per choice: the
    /// `n > 1` fan-out submitted to the engine, each sub tagged with its proto
    /// `index`, left unmerged so a caller can end one choice without the
    /// others (the gRPC servicer matches string stops per choice). vLLM
    /// dialect only.
    pub async fn generate_vllm_streams(
        &self,
        req: vllm::GenerateRequest,
    ) -> Result<Vec<VllmGenerateStream>, tonic::Status> {
        self.generate_vllm_streams_with_media(req, None, None).await
    }

    /// [`generate_vllm_streams`](Self::generate_vllm_streams) for a request
    /// whose `media_refs` a worker-side processor already turned into engine
    /// features: `processed` is attached in place of the request's own
    /// multimodal batches (it must carry none). `trace_headers` is the
    /// caller's W3C trace context, set on every choice's engine request as
    /// vLLM's own frontend does for its tracer.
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
        // EngineCore needs a concrete `max_tokens`; vLLM's OpenAI frontend
        // (which the ZMQ path bypasses) defaults an unset value to
        // `max_model_len - prompt_len`. The context length comes from the
        // engine's ready handshake, so a connected engine is required.
        let (max_model_len, model_dtype) = client
            .engines()
            .first()
            .map(|e| (e.ready_response.max_model_len, e.ready_response.dtype))
            .ok_or_else(no_engine)?;
        // Media is translated once for all choices (an SHM payload is read,
        // and unlinked, a single time) and off the runtime: `/dev/shm` reads
        // and the dtype casts of multi-megabyte tensors would otherwise hold a
        // worker thread per request, starving token forwarding and health.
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
            // A constraint the engine's grammar backend cannot enforce is
            // refused here, before anything reaches the engine, as on every
            // wire.
            refuse_unenforceable_constraint(vllm_constraint_ref(sp), support)
                .map_err(constraint_refused_status)?;
        }
        // After the media translation, not before: an SHM payload must be read
        // (and so unlinked) even when the request is then refused, and the
        // translation says which prompt positions the media fills. Taken out
        // of the media: nothing past this check reads them, and the fan-out
        // below copies the media per choice.
        let embed_positions = std::mem::take(&mut media.embed_positions);
        let bounds = self.vocab_bounds();
        if let Some(bounds) = bounds {
            let handoff_tail = self.meta.remote_kv_local_tail.get().copied();
            validate_token_ids(&req, &embed_positions, bounds, handoff_tail)
                .map_err(tonic::Status::invalid_argument)?;
        }
        drop(embed_positions);
        // The EOS ids every sub carries, past-vocabulary ones dropped: they
        // ride `_all_stop_token_ids` even under `ignore_eos`, where they would
        // index the logits as surely as a caller's id the check refused.
        let eos = match bounds {
            Some(bounds) => self.effective_eos().within_vocab(bounds.model),
            None => Cow::Borrowed(self.effective_eos()),
        };
        let subs = fan_out_requests(req);
        let last = subs.len().saturating_sub(1);
        let mut media = Some(media);
        let mut streams = Vec::new();
        for (index, sub) in subs.enumerate() {
            // The last choice takes the translated media; the others share it.
            let sub_media = if index == last {
                media.take()
            } else {
                media.clone()
            }
            .unwrap_or_default();
            // Worker-processed tensors ride as aux frames; each choice's
            // message carries them (shared bytes, not copies).
            let aux_frames = sub_media.aux_frames.clone();
            let mut request =
                translate_request_with_media(sub, sub_media, max_model_len, &eos, support)
                    .map_err(tonic::Status::invalid_argument)?;
            // vLLM counts the stop ids it decodes, so they are counted here
            // as translated, the engine's extra EOS ids merged in, unlike
            // `validate_token_ids`, which judges the caller's ids before the
            // translation. Every choice carries the same stop ids: a request
            // over the cap is refused on its first, before any is sent.
            let cap = self.meta.stop_id_caps.cap_for(request.data_parallel_rank);
            if let (Some(max), Some(sp)) = (cap, &request.sampling_params) {
                refuse_too_many_stop_token_ids(&sp.stop_token_ids, max)
                    .map_err(tonic::Status::invalid_argument)?;
            }
            request.trace_headers.clone_from(&trace_headers);
            // The engine returns the sampled/prompt token's logprob
            // plus the requested ranked candidates per position; carry
            // the counts so the stream can shape both `top_logprobs`
            // lists. The first prompt token is reported with a `null`
            // logprob (nothing precedes it to condition on).
            let sampling = request.sampling_params.as_ref();
            let top_logprobs = ranked_candidate_count(sampling.and_then(|sp| sp.logprobs));
            let prompt_top_logprobs =
                ranked_candidate_count(sampling.and_then(|sp| sp.prompt_logprobs));
            let prompt_token_ids = request.prompt_token_ids.as_deref().unwrap_or_default();
            let first_prompt_token = prompt_token_ids.first().copied();
            // The usage's prompt count until the engine's prefill stats
            // report their own.
            let prompt_tokens = u32::try_from(prompt_token_ids.len()).unwrap_or(u32::MAX);
            // Sub-streams submitted before a mid-loop failure are dropped with
            // the error, which auto-aborts their engine-side requests.
            let stream = client
                .submit_with_aux_at_send(request, aux_frames, &mut *at_send)
                .await
                .map_err(zmq_status)?;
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

    /// vLLM's pre-admission rejection notice
    /// (`AsyncLLM.notify_kv_transfer_request_rejected`): an immediately
    /// aborted one-token request carrying the refused request's connector
    /// params, so the connector's `request_finished` hook runs and the
    /// prefill side frees the blocks it pinned for this decode. Failures are
    /// logged, not returned: the caller is already failing the request.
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
        // The engine finishes the request by itself; its stream is dropped.
        if let Err(error) = client.submit(request).await {
            tracing::warn!(
                request_id,
                %error,
                "could not notify the engine of a rejected KV-transfer request"
            );
        }
    }

    /// Submit a vLLM-proto generate request to a vLLM backend and return a
    /// stream of vLLM-proto responses; the request is translated into the
    /// EngineCore wire protocol here.
    ///
    /// Over gRPC the engine-side frontend (e.g. vLLM's AsyncLLM) fans `n` out
    /// itself and multiplexes the choices onto one stream. The raw ZMQ wire has
    /// no such frontend, so `n > 1` is fanned out HERE into `n` independent
    /// single-sample engine requests (see `fan_out_requests`); their outputs
    /// are merged back into one stream with each sub tagged via the proto
    /// `index` field, exactly like the gRPC contract.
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

    /// [`Self::generate_tokenspeed_with_session`] for a caller told of its
    /// sends ([`AtSend`]).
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

    /// [`Self::generate_vllm_streams`] for a TokenSpeed backend: the `n > 1`
    /// fan-out submitted to the engine, each sub tagged with its proto
    /// `index`, left unmerged so a caller can end one choice without the
    /// others (the gRPC servicer matches string stops per choice).
    /// A multimodal item's grid tensors are read with the model facts the
    /// engine declared at its handshake ([`GridTensors::declared`]); an
    /// engine that declares none keeps the conservative reading, which
    /// refuses an item with a vision grid. The Rust servicer, which has the
    /// launcher's facts, calls [`Self::generate_tokenspeed_streams_for_model`].
    pub async fn generate_tokenspeed_streams(
        &self,
        req: tokenspeed_proto::GenerateRequest,
    ) -> Result<Vec<TokenSpeedGenerateStream>, tonic::Status> {
        self.generate_tokenspeed_streams_for_model(req, self.meta.tokenspeed.grid_tensors)
            .await
    }

    /// [`Self::generate_tokenspeed_streams`] for the model served:
    /// `grid_tensors` says what a multimodal item's grid tensors are (MRoPE
    /// positions, refused on this wire, or a patch layout that passes; see
    /// [`GridTensors`]).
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
        // A disaggregated encode worker lists `encode` alone: it runs no
        // language model, so the gRPC servicer's words for its Generate.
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
        // A constraint the engine's grammar backend cannot enforce is refused
        // here, before anything reaches the engine, as on every wire.
        if let Some(sp) = req.sampling_params.as_mut() {
            let support = self.structured_outputs_support();
            tokenspeed_send_answer_tag_as_schema(sp, support);
            refuse_unenforceable_constraint(tokenspeed_constraint_ref(sp), support)
                .map_err(constraint_refused_status)?;
        }
        let connection = TokenSpeedConnection {
            grid_tensors,
            max_model_len: self.prompt_bound()?,
            // The ranks as the engine numbers them: a disaggregated request is
            // placed on a prefill engine by its room's residue, a pinned one
            // elsewhere by its pin.
            ranks: &declared.ranks,
            logprobs: declared.logprobs,
            yields: &self.meta.pin_yield,
        };
        let limit = req.top_logprobs_num;
        // A mid-loop error drops earlier streams and auto-aborts their engine requests.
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

    /// Hand an `Encode` RPC to a TokenSpeed encode worker: the request
    /// translated with the gRPC servicer's rules
    /// ([`translate_encode_request`]), sent under the wire's encode request
    /// type to an engine whose handshake lists `encode` (by the room's
    /// residue when several do: the embedding's rendezvous is per room, any
    /// encode worker serves it), with its large tensors as auxiliary frames.
    /// Nothing answers it: the worker ships the embedding to the prefill
    /// peer over the transfer engine, as the gRPC servicer's `Encode` acks
    /// after its send. An engine that lists no encode request (one before
    /// the wire carried it) is refused by name, nothing sent.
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
        // This merged direct-ZMQ surface returns vLLM-proto items, which do
        // not carry selected-token scores. The Rust SGLang servicer uses the
        // unmerged streams and their native SGLang response conversion.
        if !req.token_ids_logprob.is_empty() {
            return Err(tonic::Status::unimplemented(
                "selected-token logprobs require the SGLang gRPC servicer",
            ));
        }
        let deadline = self.request_deadline();
        let subs = self.sglang_streams(req, None, None, None, at_send).await?;
        Ok(ZmqGenerateStream::sglang(subs).with_deadline(deadline))
    }

    /// [`Self::generate_tokenspeed_streams`] for an SGLang backend: the
    /// `n > 1` fan-out submitted to the scheduler, each sub tagged with its
    /// proto `index`, left unmerged.
    pub async fn generate_sglang_streams(
        &self,
        req: sglang_proto::GenerateRequest,
    ) -> Result<Vec<SglangGenerateStream>, tonic::Status> {
        self.generate_sglang_streams_with_trace(req, None).await
    }

    /// [`generate_sglang_streams`](Self::generate_sglang_streams) with the
    /// caller's W3C trace context: `trace_headers` ride beside every choice's
    /// request (the scheduler's struct has no slot for them; the plugin in
    /// the scheduler starts the request's trace from them), so the engine's
    /// spans join the caller's trace as they do behind SGLang's own frontend.
    pub async fn generate_sglang_streams_with_trace(
        &self,
        req: sglang_proto::GenerateRequest,
        trace_headers: Option<BTreeMap<String, String>>,
    ) -> Result<Vec<SglangGenerateStream>, tonic::Status> {
        self.generate_sglang_streams_dispatching(req, trace_headers, None)
            .await
    }

    /// [`generate_sglang_streams_with_trace`](Self::generate_sglang_streams_with_trace)
    /// on a language-side worker of an encode/prefill-disaggregated
    /// deployment: a choice naming media references (and carrying no
    /// preprocessed tensors) is handed to `dispatcher` before its submit, as
    /// the engine's own frontend hands the media to the encoders, and the
    /// scheduler's request carries what the dispatch set
    /// ([`crate::sglang_encode`]). Without a dispatcher such a request is
    /// refused: this worker runs no encode dispatch. A dispatch that finds no
    /// encoder registered leaves the request without embeddings, which this
    /// worker cannot make itself: refused as well, rather than answered as
    /// text. Video and audio references on a dispatcher whose transport takes
    /// images only (the encoders' gRPC service) are refused by name before
    /// the dispatch: the engine's own receiver would fail them on its
    /// dispatch thread, after the request went out.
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

    /// As above, with bounded off-runtime CPU feature hashing. The caller must
    /// opt in only for an engine using the SHA256 CPU identity algorithm, not
    /// its GPU hash buffer or skip-hash path. This is a local option, never an
    /// identity supplied by an untrusted RPC caller.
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
        self.check_sglang_thinking_budget(&req)?;
        // A constraint the engine's grammar backend cannot enforce is refused
        // here, before anything reaches the engine, as on every wire.
        if let Some(sp) = req.sampling_params.as_mut() {
            let support = self.structured_outputs_support();
            sglang_send_answer_tag_as_schema(sp, support);
            refuse_unenforceable_constraint(sglang_constraint_ref(sp), support)
                .map_err(constraint_refused_status)?;
        }
        let max_model_len = self.prompt_bound()?;
        // The connected scheduler ranks: a request is placed among them as
        // the engine's own dispatcher would place it, by its data-parallel
        // pin, or on a prefill side that follows the room by its room's
        // residue ([`Self::note_engine_places_by_rendezvous_room`]).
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
                        // The engine's frontend would process the media
                        // locally; a language-side worker has no encoder of
                        // its own and this servicer never pretends to.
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
                // The rank first, then the dispatcher's release: a failure it
                // reports from here on finds the rank that holds the request.
                // A submit that failed releases the dispatcher the same way;
                // its failures are dropped (nothing holds the request).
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

    /// Submit an SGLang-proto embed request to an SGLang scheduler and await
    /// its pooled vector: the scheduler answers an embedding request with one
    /// finished output. A scheduler abort is the caller's error when it
    /// carries SGLang's 400, as a generate abort is.
    pub async fn embed_sglang(
        &self,
        req: sglang_proto::EmbedRequest,
    ) -> Result<sglang_proto::EmbedResponse, tonic::Status> {
        let client = self.sglang_client("Embed")?;
        let request =
            translate_embed_request_sglang(req).map_err(tonic::Status::invalid_argument)?;
        let request_id = request.rid.clone();
        // Dropped before the finishing output (an error below, or the caller
        // giving up), the stream aborts the scheduler-side request.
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
                return Err(engine_abort_status(output.finish_status, message));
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

    /// Submit a `TrtllmService` generate request to the engine's shim and
    /// stream back vLLM-proto responses, the `n > 1` fan-out merged.
    pub async fn generate_trtllm(
        &self,
        req: trtllm_proto::GenerateRequest,
    ) -> Result<ZmqGenerateStream, tonic::Status> {
        let deadline = self.request_deadline();
        let subs = self.generate_trtllm_streams(req, None).await?;
        Ok(ZmqGenerateStream::trtllm(subs).with_deadline(deadline))
    }

    /// [`Self::generate_sglang_streams_with_trace`] for a TensorRT-LLM
    /// backend: the `n > 1` fan-out submitted to the shim, each sub tagged
    /// with its proto `sequence_index`, left unmerged. `trace_headers` is the
    /// caller's W3C trace context, carried on each sub's request for the
    /// engine's own spans.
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
        // A constraint the engine's grammar backend cannot enforce is refused
        // here, before anything reaches the engine, as on every wire.
        let support = self.structured_outputs_support();
        trtllm_send_answer_tag_as_schema(&mut req, support);
        refuse_unenforceable_constraint(trtllm_constraint_ref(&req), support)
            .map_err(constraint_refused_status)?;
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

    /// Whether the engine's wire carries control calls (the cache flush and
    /// the profiler): an SGLang scheduler's always does, a TokenSpeed one's
    /// when every rank declared the control reply, a vLLM engine's never.
    pub fn carries_control_calls(&self) -> bool {
        matches!(&self.backend, ZmqBackend::Sglang(_))
            || self.tokenspeed_wire_carries_control_calls()
    }

    /// Whether every connected TokenSpeed rank declared the control reply at
    /// its handshake (the control-wire revision), so the scheduler's control
    /// RPCs can be carried to it; false on a scheduler that declares none and
    /// on the other backends.
    pub fn tokenspeed_wire_carries_control_calls(&self) -> bool {
        matches!(&self.backend, ZmqBackend::TokenSpeed(_))
            && self
                .engines()
                .iter()
                .all(|engine| wire_carries_control_calls(&engine.ready_response.positional_layouts))
    }

    /// One control call (`rpc`, as `method(*args)` on the wire) on every
    /// connected scheduler rank, each rank's `(success, message)` in engine
    /// order: the SGLang plugin, or a TokenSpeed scheduler of the control-wire
    /// revision, dispatches it to the scheduler's own handler. The wait is per
    /// rank (DEADLINE_EXCEEDED); a dead engine is UNAVAILABLE. A TokenSpeed
    /// scheduler whose handshake declares no control reply answers
    /// UNIMPLEMENTED naming the gap, as does a vLLM engine, whose own RPCs
    /// serve its admin.
    async fn control_calls(
        &self,
        rpc: &str,
        method: &str,
        args: Vec<OpaqueValue>,
        wait: Duration,
    ) -> Result<Vec<(bool, String)>, tonic::Status> {
        match &self.backend {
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
                Err(only_on(rpc, "an SGLang or TokenSpeed ZMQ backend"))
            }
        }
    }

    /// The scheduler's cache flush (`FlushCacheReqInput(timeout_s)` on
    /// SGLang; the control-wire revision's `flush_cache` on TokenSpeed) on
    /// every rank: the scheduler flushes at once when idle, or waits up to
    /// `timeout_s` for idle when positive; `wait` bounds the reply.
    /// Aggregated as the Python servicer aggregates its per-rank communicator
    /// results.
    pub async fn flush_cache_control(
        &self,
        timeout_s: f32,
        wait: Duration,
    ) -> Result<(bool, String), tonic::Status> {
        let results = self
            .control_calls(
                "FlushCache",
                "flush_cache",
                vec![OpaqueValue::F64(f64::from(timeout_s))],
                wait,
            )
            .await?;
        Ok(aggregate_control(&results, "Cache flushed successfully"))
    }

    /// The scheduler's profiler on every rank (`ProfileReq` on SGLang; the
    /// control-wire revision's `start_profile` / `stop_profile` on
    /// TokenSpeed): start with the given options, or stop (`None`) and export
    /// the traces.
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
        let results = self.control_calls(rpc, method, args, wait).await?;
        Ok(aggregate_control(&results, ok_message))
    }

    /// One RL or weight operation on every connected rank: the TokenSpeed
    /// scheduler's control call `method` (`pause_generation`,
    /// `update_weights_from_distributed`, ...), its argument `body`, the JSON
    /// body of the engine's HTTP route of the same name (none when `None`).
    /// Each rank's `(success, message)`, in engine order; `wait` bounds each
    /// rank's reply (DEADLINE_EXCEEDED). Only a TokenSpeed scheduler of the
    /// control-wire revision serves these calls; any other engine answers
    /// UNIMPLEMENTED naming the gap.
    pub async fn rl_control_call(
        &self,
        method: &str,
        body: Option<serde_json::Value>,
        wait: Duration,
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
        self.control_calls(method, method, args, wait).await
    }

    /// Local liveness: false once the connection observed `ENGINE_CORE_DEAD` or
    /// a transport failure. No RPC (the raw ZMQ wire has no health RPC).
    pub fn is_alive(&self) -> bool {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.is_alive(),
            ZmqBackend::TokenSpeed(client) => client.is_alive(),
            ZmqBackend::Sglang(client) => client.is_alive(),
            ZmqBackend::Trtllm(client) => client.is_alive(),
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

    /// vLLM's `reset_prefix_cache(reset_running_requests=False,
    /// reset_connector=False)` on every connected rank, as the Python
    /// servicer's `admin.py` issues it per rank: `true` only when every rank
    /// reset. Every rank is awaited to its answer or the shared `timeout`
    /// deadline (DEADLINE_EXCEEDED) even after a failure; an engine failure is
    /// INTERNAL, a dead engine UNAVAILABLE. TokenSpeed has no such RPC on the
    /// ZMQ wire. See [`Self::reset_prefix_cache_with_hook`].
    pub async fn reset_prefix_cache(&self, timeout: Duration) -> Result<bool, tonic::Status> {
        self.reset_prefix_cache_with_hook(timeout, |_| {}).await
    }

    /// Like [`Self::reset_prefix_cache`], invoking `on_rank_reset` with each
    /// rank's DP index as soon as that rank confirms `true`, before waiting for
    /// slower ranks and even when another rank refuses or fails. Every rank is
    /// awaited to its answer or the shared `timeout` deadline (including send
    /// admission) even after a failure; each failure is logged, and the error
    /// returned is the first failure to complete.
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

    /// vLLM's `profile(is_start)` on every connected rank, as the Python
    /// servicer's `AsyncLLM.start_profile` / `stop_profile` issue it: the
    /// engine's own torch profiler, configured at its launch, starts, or
    /// stops and exports its traces. `Ok` once every rank answered; the wait
    /// is bounded by `timeout` (DEADLINE_EXCEEDED); an engine failure (a
    /// profiler the engine was launched without) is INTERNAL with the
    /// engine's words, a dead engine UNAVAILABLE. TokenSpeed and SGLang have
    /// control calls of their own ([`Self::profile_control`]).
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

    /// The latest load tail one rank sent (running, waiting, KV usage),
    /// `None` before its first batch: every dialect piggybacks it on its
    /// output batches. What [`Self::get_loads`] lists per rank, for a caller
    /// that wants one rank's without the whole report.
    pub fn engine_load(&self, engine_index: u32) -> Option<EngineLoad> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.engine_load(engine_index),
            ZmqBackend::TokenSpeed(client) => client.engine_load(engine_index),
            ZmqBackend::Sglang(client) => client.engine_load(engine_index),
            ZmqBackend::Trtllm(client) => client.engine_load(engine_index),
        }
    }

    /// TokenSpeed resends unchanged load every second, even when idle.
    /// This keeps samples within the cache-aware policy's 6 s freshness
    /// limit and contact within the default 15 s liveness timeout.
    /// Engines without idle heartbeats rely on polling.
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

    /// The latest load and its receipt time, read together.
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

    /// Routing rank and engine index for a pinned worker or the whole connection.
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

    /// The engine's silence on the requests in flight on it (the ZMQ client's
    /// `output_silence`): the time since its last output of any kind, `None`
    /// while nothing is in flight.
    pub fn output_silence(&self) -> Option<Duration> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.output_silence(),
            ZmqBackend::TokenSpeed(client) => client.output_silence(),
            ZmqBackend::Sglang(client) => client.output_silence(),
            ZmqBackend::Trtllm(client) => client.output_silence(),
        }
    }

    /// When the engine last sent an output batch of any kind, `None` before
    /// the first (the ZMQ client's `last_output_at`): read whether or not
    /// anything is in flight, and never moved by a dispatch.
    pub fn last_output_at(&self) -> Option<Instant> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.last_output_at(),
            ZmqBackend::TokenSpeed(client) => client.last_output_at(),
            ZmqBackend::Sglang(client) => client.last_output_at(),
            ZmqBackend::Trtllm(client) => client.last_output_at(),
        }
    }

    /// Whether the engine's wire has shown a scheduler step without any
    /// token, so its silence is the scheduler's own (the ZMQ client's
    /// `reports_steps`).
    pub fn reports_steps(&self) -> bool {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.reports_steps(),
            ZmqBackend::TokenSpeed(client) => client.reports_steps(),
            ZmqBackend::Sglang(client) => client.reports_steps(),
            ZmqBackend::Trtllm(client) => client.reports_steps(),
        }
    }

    /// The engine's wire reports every scheduler step, as the launcher that
    /// started the engine knows: `reports_steps` holds from now rather than
    /// from the first stats-only step batch (see the client's own
    /// `note_reports_steps`).
    pub fn note_reports_steps(&self) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.note_reports_steps(),
            ZmqBackend::TokenSpeed(client) => client.note_reports_steps(),
            ZmqBackend::Sglang(client) => client.note_reports_steps(),
            ZmqBackend::Trtllm(client) => client.note_reports_steps(),
        }
    }

    /// A sign of the engine's progress from outside its output wire, a live
    /// KV-event batch it published: the engine's silence ends now, as on an
    /// output of any kind (the ZMQ client's `note_progress`).
    pub fn note_progress(&self) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.note_progress(),
            ZmqBackend::TokenSpeed(client) => client.note_progress(),
            ZmqBackend::Sglang(client) => client.note_progress(),
            ZmqBackend::Trtllm(client) => client.note_progress(),
        }
    }

    /// Tell `signal` at every write that may move this client's load figures
    /// (the ZMQ client's `signal_loads`): a reader that pushes them waits on
    /// it instead of polling.
    pub fn signal_loads(&self, signal: LoadSignal) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.signal_loads(signal),
            ZmqBackend::TokenSpeed(client) => client.signal_loads(signal),
            ZmqBackend::Sglang(client) => client.signal_loads(signal),
            ZmqBackend::Trtllm(client) => client.signal_loads(signal),
        }
    }

    /// Prompt tokens of the in-flight requests without a first output yet
    /// (the ZMQ client's `prefill_pending_tokens`).
    pub fn prefill_pending_tokens(&self) -> u64 {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.prefill_pending_tokens(),
            ZmqBackend::TokenSpeed(client) => client.prefill_pending_tokens(),
            ZmqBackend::Sglang(client) => client.prefill_pending_tokens(),
            ZmqBackend::Trtllm(client) => client.prefill_pending_tokens(),
        }
    }

    /// Bound how long the engine may hold requests in flight, in total since
    /// its last output, with nothing pending prefill, before it is treated as
    /// dead (the ZMQ client's `set_silence_death_timeout`).
    pub fn set_silence_death_timeout(&self, timeout: Duration) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.set_silence_death_timeout(timeout),
            ZmqBackend::TokenSpeed(client) => client.set_silence_death_timeout(timeout),
            ZmqBackend::Sglang(client) => client.set_silence_death_timeout(timeout),
            ZmqBackend::Trtllm(client) => client.set_silence_death_timeout(timeout),
        }
    }

    /// The prefill rate the silence bound allows the engine for the prompt
    /// tokens pending prefill; zero allows nothing (the ZMQ client's
    /// `set_prefill_tokens_per_sec`).
    pub fn set_prefill_tokens_per_sec(&self, tokens_per_sec: u64) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.set_prefill_tokens_per_sec(tokens_per_sec),
            ZmqBackend::TokenSpeed(client) => client.set_prefill_tokens_per_sec(tokens_per_sec),
            ZmqBackend::Sglang(client) => client.set_prefill_tokens_per_sec(tokens_per_sec),
            ZmqBackend::Trtllm(client) => client.set_prefill_tokens_per_sec(tokens_per_sec),
        }
    }

    /// Per-rank load from the piggybacked scheduler stats (SMG's DP routing
    /// signal), in the same shape as the gRPC `GetLoads` response. A rank that
    /// has not reported yet has no entry. An entry is numbered by its
    /// engine's index.
    pub fn get_loads(&self) -> WorkerLoadResponse {
        let engines = self.engines();
        let expected = self.engine_count();
        let loads: Vec<SchedulerLoadSnapshot> = engines
            .iter()
            .filter_map(|engine| self.reported_load(engine.engine_id.engine_index()?))
            .collect();
        let all_covered = expected > 0 && loads.len() == expected;
        Self::load_report(expected, all_covered, loads)
    }

    /// [`get_loads`](Self::get_loads) with each entry numbered by the rank a
    /// pin reaches, for a reader that scopes the answer to rank workers. A
    /// TokenSpeed rank is its engine's index only when the ranks dialled in
    /// at indices 0..n in rank order; the other dialects place a pin by
    /// index.
    pub fn get_loads_by_rank(&self) -> WorkerLoadResponse {
        let ZmqBackend::TokenSpeed(_) = &self.backend else {
            return self.get_loads();
        };
        // The rank table was read off the engines of this connection: every
        // index it holds is a connected engine's.
        let expected = self.engine_count();
        let expected_ranks = self.meta.tokenspeed.ranks.len().max(expected);
        let loads = loads_by_rank(&self.meta.tokenspeed.ranks, |index| {
            self.reported_load(index)
        });
        let all_covered = expected > 0
            && self.meta.tokenspeed.ranks.len() == expected
            && loads.len() == expected
            && loads
                .iter()
                .enumerate()
                .all(|(rank, row)| i32::try_from(rank) == Ok(row.dp_rank));
        Self::load_report(expected_ranks, all_covered, loads)
    }

    fn load_report(
        expected_ranks: usize,
        all_covered: bool,
        loads: Vec<SchedulerLoadSnapshot>,
    ) -> WorkerLoadResponse {
        WorkerLoadResponse {
            // A shared poll can only acknowledge dispatches through its oldest row.
            sampled_at: loads.iter().filter_map(|row| row.sampled_at).min(),
            dp_rank_count: i32::try_from(expected_ranks.max(loads.len())).unwrap_or(i32::MAX),
            dp_rank_count_unverified: !all_covered,
            loads,
            ..Default::default()
        }
    }

    /// One connected rank's entry of [`get_loads`](Self::get_loads), read
    /// alone: what a per-rank reader (the relay's load record) wants, without
    /// the vector of the other ranks. `None` for a rank not connected or not
    /// reported yet.
    pub fn rank_load(&self, dp_rank: u32) -> Option<SchedulerLoadSnapshot> {
        self.engines()
            .iter()
            .any(|engine| {
                #[cfg(test)]
                self.meta.engines_compared.fetch_add(1, Ordering::Relaxed);
                engine.engine_id.engine_index() == Some(dp_rank)
            })
            .then(|| self.relay_load(dp_rank))
            .flatten()
    }

    /// The gRPC relay sends a current estimate without a local timestamp.
    fn relay_load(&self, engine_index: u32) -> Option<SchedulerLoadSnapshot> {
        let (mut load, received_at) = self.observed_load(engine_index)?;
        load.rebase_prefill_work(received_at, std::time::Instant::now());
        Some(load)
    }

    /// Resolve a handshake DP rank to its connected engine index (through
    /// TokenSpeed's handshake rank table when running on TokenSpeed).
    fn engine_index_of_rank(&self, dp_rank: u32) -> Option<u32> {
        let ZmqBackend::TokenSpeed(_) = &self.backend else {
            return Some(dp_rank);
        };
        self.meta.tokenspeed.ranks.index_of(dp_rank)
    }

    /// One connected rank's entry of [`get_loads_by_rank`](Self::get_loads_by_rank),
    /// numbered by the rank a pin reaches (for TokenSpeed, resolved through the
    /// handshake rank table rather than raw engine index).
    pub fn rank_load_by_rank(&self, dp_rank: u32) -> Option<SchedulerLoadSnapshot> {
        let ZmqBackend::TokenSpeed(_) = &self.backend else {
            return self.rank_load(dp_rank);
        };
        let index = self.engine_index_of_rank(dp_rank)?;
        let mut load = self.relay_load(index)?;
        load.dp_rank = i32::try_from(dp_rank).ok()?;
        Some(load)
    }

    /// Raw engine load for `dp_rank`, resolved through TokenSpeed's handshake
    /// rank table when running on TokenSpeed and by engine index otherwise.
    pub fn engine_load_by_rank(&self, dp_rank: u32) -> Option<EngineLoad> {
        self.engine_load(self.engine_index_of_rank(dp_rank)?)
    }

    /// Handshake DP rank for `engine_index`: resolves TokenSpeed's handshake
    /// rank table when running on TokenSpeed and returns `Some(engine_index)`
    /// otherwise.
    pub fn rank_of_engine(&self, engine_index: u32) -> Option<u32> {
        let ZmqBackend::TokenSpeed(_) = &self.backend else {
            return Some(engine_index);
        };
        (0..self.meta.tokenspeed.ranks.len()).find_map(|rank| {
            let rank = u32::try_from(rank).ok()?;
            (self.meta.tokenspeed.ranks.index_of(rank) == Some(engine_index)).then_some(rank)
        })
    }

    /// The entry of the engine at `engine_index`, `None` until it has
    /// reported: for a caller that holds the index of a connected engine,
    /// which [`rank_load`](Self::rank_load) finds out by a search of the
    /// engines.
    fn reported_load(&self, engine_index: u32) -> Option<SchedulerLoadSnapshot> {
        self.observed_load(engine_index)
            .map(|(mut load, received_at)| {
                load.sampled_at = self.has_load_heartbeat().then_some(received_at);
                load
            })
    }

    /// One connected engine's report and its original receipt time.
    pub fn observed_load(
        &self,
        engine_index: u32,
    ) -> Option<(SchedulerLoadSnapshot, std::time::Instant)> {
        self.engine_load_observation(engine_index)
            .map(|(load, received_at)| {
                (
                    SchedulerLoadSnapshot {
                        dp_rank: i32::try_from(engine_index).unwrap_or(i32::MAX),
                        num_running_reqs: i32::try_from(load.num_running).unwrap_or(i32::MAX),
                        num_waiting_reqs: i32::try_from(load.num_waiting).unwrap_or(i32::MAX),
                        token_usage: load.kv_cache_usage,
                        active_token_usage: load.active_kv_usage,
                        num_resident_tokens: load
                            .num_resident_tokens
                            .map(|tokens| i64::try_from(tokens).unwrap_or(i64::MAX)),
                        num_waiting_uncached_tokens: load
                            .num_waiting_uncached_tokens
                            .map_or(0, |tokens| i32::try_from(tokens).unwrap_or(i32::MAX)),
                        estimated_running_prefill_tokens: load.estimated_running_prefill_tokens,
                        estimated_prefill_token_rate: load.estimated_prefill_token_rate,
                        ..Default::default()
                    },
                    received_at,
                )
            })
    }

    /// Keep the KV-transfer samples the engines report from now on, for
    /// [`Self::take_kv_transfer`] ([`Client::keep_kv_transfer`]): the taker
    /// asks once; a client nobody drains keeps none.
    pub fn keep_kv_transfer(&self) {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.keep_kv_transfer(),
            ZmqBackend::TokenSpeed(client) => client.keep_kv_transfer(),
            ZmqBackend::Sglang(client) => client.keep_kv_transfer(),
            ZmqBackend::Trtllm(client) => client.keep_kv_transfer(),
        }
    }

    /// The KV-transfer samples every rank's connector reported since the last
    /// call ([`Client::take_kv_transfer`]), by engine index; empty for an
    /// engine family whose wire carries none or a client that never asked.
    pub fn take_kv_transfer(&self) -> Vec<(u32, KvTransferStats)> {
        match &self.backend {
            ZmqBackend::Vllm(client) => client.take_kv_transfer(),
            ZmqBackend::TokenSpeed(client) => client.take_kv_transfer(),
            ZmqBackend::Sglang(client) => client.take_kv_transfer(),
            ZmqBackend::Trtllm(client) => client.take_kv_transfer(),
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
            // The handshake's window bounds the sequence; the proto's input
            // bound follows it here (the servicer's facts refine both).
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
        match &self.backend {
            ZmqBackend::Vllm(_) => ZmqServerInfo::Vllm(Box::new(vllm::GetServerInfoResponse {
                data_parallel_size: i32::try_from(data_parallel_size).unwrap_or(i32::MAX),
                server_type: "vllm".to_string(),
                cache_partition_fields: ZmqDialect::Vllm
                    .cache_partition_fields()
                    .unwrap_or_default()
                    .to_string(),
                ..Default::default()
            })),
            // TokenSpeed's server-info proto carries no data-parallel size or
            // server-type field; the ZMQ handshake supplies no `server_args`
            // either, so only the fields it does expose are surfaced.
            ZmqBackend::TokenSpeed(_) => {
                ZmqServerInfo::TokenSpeed(Box::<tokenspeed_proto::GetServerInfoResponse>::default())
            }
            // The handshake carries the version (as `vllm_version`) and KV capacity.
            ZmqBackend::Sglang(_) => {
                let ready = self.ready_response();
                let mut fields = BTreeMap::from([cache_partition_fields_arg()]);
                if self.sglang_supports_thinking_budget() {
                    fields.insert("supports_thinking_token_budget".into(), true.into());
                }
                ZmqServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
                    server_args: Some(prost_types::Struct { fields }),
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
            // The handshake carries the version (as `vllm_version`, prefixed
            // by the shim) and the parallel sizes.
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
                    // The handshake does not say which structural-tag
                    // vocabulary the engine's grammar compiler takes, nor
                    // where the engine starts a grammar.
                    structural_tag_vocabulary: String::new(),
                    constrained_decoding_start: String::new(),
                }))
            }
        }
    }
}

pub(crate) fn zmq_status(error: engine_zmq_client::Error) -> tonic::Status {
    zmq_status_of(&error)
}

/// The status of a connector error, by reference: the connector fans the
/// failure of its engine out to every request in flight as the one error
/// shared (`Error::Shared`), and a shared error answers as the bare one.
fn zmq_status_of(error: &engine_zmq_client::Error) -> tonic::Status {
    if let engine_zmq_client::Error::Shared(inner) = error {
        return zmq_status_of(inner);
    }
    // Everything not better served elsewhere is INTERNAL, including the
    // dispatcher's terminal `Shared(Decode)` after a run of undecodable
    // output frames. A later submit on that same dead client reads as
    // `ClientClosed` and so UNAVAILABLE; the asymmetry is intentional. The
    // requests in flight when decoding failed saw the protocol mismatch
    // itself, which replaying on another worker of the same build will not
    // cure, while the later submit only finds a closed link.
    if is_served_elsewhere(error) {
        tonic::Status::unavailable(error.to_string())
    } else {
        tonic::Status::internal(error.to_string())
    }
}

/// Whether `error` says the engine, or the link to it, is gone or not
/// taking input, rather than anything about the request: such a request is
/// better served elsewhere.
///
/// A failure of the engine link itself (its socket's I/O, the ZMQ
/// transport, a client closed under the call) says the same as a dead
/// engine: an engine killed under the servicer surfaces as `Broken pipe` on
/// the next send. Reporting it as INTERNAL would tell the router the worker
/// failed on this payload, a definitive answer it does not replay. In-flight
/// requests see the dispatcher's terminal error wrapped in `Shared`, so the
/// check looks through it.
///
/// A request stream closed without a terminal output is also not served
/// here, though the engine behind it is healthy: the dispatcher always
/// delivers a terminal error before it drops the senders on an engine
/// death, so a bare close only arises when it retires a request vLLM listed
/// as finished out of band, or when the client itself is dropped.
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

/// `method(*args)` on every rank of `client`, each rank's `(success,
/// message)` in engine order; the wait is per rank.
async fn control_on_every_rank<P: EngineProtocol>(
    client: &Client<P>,
    method: &str,
    args: Vec<OpaqueValue>,
    wait: Duration,
) -> Result<Vec<(bool, String)>, tonic::Status> {
    let calls = client
        .engines()
        .iter()
        .map(|engine| client.call_utility(&engine.engine_id, method, args.clone(), wait));
    let replies = futures::future::try_join_all(calls)
        .await
        .map_err(utility_status)?;
    Ok(replies.iter().map(control_outcome).collect())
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

/// A JSON value as the msgpack value the engine's control call reads: maps
/// keep their string keys, an integer stays an integer.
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

/// A utility call's error as a status: the wait expiring is the caller's
/// deadline, everything else is the engine failing.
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

/// The disaggregation role an engine declared at its handshake, as the
/// registry types a worker's role: [`WorkerType::Regular`] for an engine that
/// serves whole requests (it declares no role), the role for the wire's three
/// exact names, `None` for anything else (another spelling included), which
/// no registration matches. The wire keeps the string the engine sent
/// ([`EngineCoreReadyResponse::disaggregation_role`]); this is its one typed
/// reading, and it is exact where [`WorkerType`]'s own parser is lenient.
pub(crate) fn declared_worker_type(ready: &EngineCoreReadyResponse) -> Option<WorkerType> {
    match ready.disaggregation_role() {
        None => Some(WorkerType::Regular),
        Some("prefill") => Some(WorkerType::Prefill),
        Some("decode") => Some(WorkerType::Decode),
        Some("encode") => Some(WorkerType::Encode),
        Some(_) => None,
    }
}

/// A registered role as the connection refusals name it.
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

    /// Managed Abort bypasses the Add byte budget and keeps the terminal output observer alive.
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

    async fn managed_prefill_ranks(
        budget_support: [bool; 2],
    ) -> (
        ZmqEngineClient,
        [MockEngine; 2],
        tempfile::TempDir,
        managed::InputBinding,
    ) {
        use engine_zmq_client::protocol::handshake::ManagedSglangHandshake;

        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let mut ready = engine_zmq_client::mock_engine::sglang_ready_response();
        ready.sglang_managed = Some(ManagedSglangHandshake {
            version: 1,
            role: "prefill".into(),
            layout: smg_grpc_client::sglang_managed::LAYOUT.into(),
        });
        let ready_for = |supports_thinking_token_budget| EngineCoreReadyResponse {
            supports_thinking_token_budget,
            ..ready.clone()
        };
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
            connect_to_frontend(
                &handshake,
                EngineId::from_engine_index(0),
                ready_for(budget_support[0])
            ),
            connect_to_frontend(
                &handshake,
                EngineId::from_engine_index(1),
                ready_for(budget_support[1])
            ),
        );
        let client = client.unwrap();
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
        (client, [rank0.unwrap(), rank1.unwrap()], dir, binding)
    }

    #[tokio::test]
    async fn sglang_direct_and_managed_budgets_require_every_rank() {
        use engine_zmq_client::protocol::sglang::request::TokenizedGenerateReqInput;
        use smg_grpc_client::engine_labels::ServerInfo;

        for supported in [false, true] {
            let (client, [mut rank0, mut rank1], _dir, binding) =
                managed_prefill_ranks([true, supported]).await;
            let ZmqServerInfo::Sglang(info) = client.server_info() else {
                panic!("expected SGLang server info");
            };
            let labels = ServerInfo::Sglang(info).to_labels();
            assert_eq!(
                labels
                    .get("supports_thinking_token_budget")
                    .map(String::as_str),
                supported.then_some("true")
            );

            let mut req = managed_decode_request();
            req.tokenized.as_mut().unwrap().original_text = "test prompt".into();
            req.data_parallel_rank = Some(1);
            req.sampling_params.as_mut().unwrap().thinking_token_budget = Some(0);
            let direct = client.generate_sglang(req.clone()).await;
            req.request_id.clone_from(&binding.prefill_rid);
            let ext = ManagedExternalEncode::single("http://enc:30000", 1, 0);
            let managed = client
                .generate_sglang_managed(req, &binding, Some(&ext), None)
                .await;
            if supported {
                let _direct = direct.expect("all ranks support the budget");
                let _managed = managed.expect("all ranks support the budget");
                for rid in ["managed-decode", binding.prefill_rid.as_str()] {
                    let frames = tokio::time::timeout(Duration::from_secs(2), rank1.recv_request())
                        .await
                        .expect("budgeted request must reach rank 1")
                        .unwrap();
                    let wire: TokenizedGenerateReqInput =
                        engine_zmq_client::codec::decode_msgpack(&frames[1]).unwrap();
                    assert_eq!(wire.rid, rid);
                    let custom = wire
                        .sampling_params
                        .custom_params
                        .expect("custom parameters");
                    assert!(custom
                        .as_map()
                        .unwrap()
                        .contains(&("thinking_budget".into(), 0_u32.into())));
                }
            } else {
                for error in [direct.err(), managed.err()] {
                    let status = error.expect("one rank did not declare support");
                    assert_eq!(status.code(), Code::InvalidArgument);
                    assert!(status.message().contains("thinking_token_budget"));
                }
                let received = tokio::time::timeout(Duration::from_millis(50), async {
                    tokio::select! {
                        frame = rank0.recv_request() => frame,
                        frame = rank1.recv_request() => frame,
                    }
                })
                .await;
                assert!(received.is_err(), "a refused request reached the scheduler");
            }
        }
    }

    #[tokio::test]
    async fn sglang_managed_prefill_sets_disagg_prefill_dp_rank_on_replica_dp() {
        use engine_zmq_client::{
            codec::decode_msgpack,
            protocol::sglang::request::{SglangRequestType, TokenizedGenerateReqInput},
        };

        let (client, [_rank0, mut rank1], _dir, binding) = managed_prefill_ranks([false; 2]).await;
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

    /// A route's JSON body becomes the control call's msgpack argument field
    /// by field: integers stay integers (one above `i64` included), floats
    /// floats, strings, booleans and nulls their own kind; arrays and nested
    /// objects recurse.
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

    /// A request that reaches the connector once it is shutting down (its
    /// engine died and the servicer is on its way out) is answered the way a
    /// dead engine core answers it, UNAVAILABLE, so the gateway retries it on
    /// another worker instead of returning the engine's INTERNAL to the
    /// client; the engine's own failures keep their INTERNAL.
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
        assert_eq!(
            zmq_status(engine_zmq_client::Error::EngineCoreDead).code(),
            Code::Unavailable
        );
        let engine_failure = zmq_status(engine_zmq_client::Error::Decode {
            target_type: "EngineCoreOutputs",
            message: "bad frame".to_string(),
        });
        assert_eq!(engine_failure.code(), Code::Internal, "{engine_failure:?}");
    }

    /// Byte-budget rejection remains retryable, including shared errors.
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

    /// The failure the connector fans out to the requests in flight when its
    /// engine dies (`RequestRegistry::fail_all`) reaches them shared; a
    /// request that had streamed nothing is as well served elsewhere as one
    /// that arrived after the close.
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

    /// A lost engine link is "not served now", as a dead engine is, never
    /// the worker's own failure on the payload: the router does not replay
    /// an INTERNAL on the worker, so a killed engine must not read as one.
    /// In-flight requests receive the dispatcher's error wrapped in `Shared`.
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
        // but the engine behind it is healthy: see `is_served_elsewhere`.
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
        // The dispatcher's terminal decode failure stays INTERNAL even though
        // a later submit on the same dead client is UNAVAILABLE: the requests
        // in flight saw a protocol mismatch, which a replay elsewhere will
        // not cure (see `zmq_status`).
        let shared_decode = Error::Shared(Arc::new(decode()));
        assert_eq!(zmq_status(shared_decode).code(), Code::Internal);
    }

    /// A connected client over a throwaway ipc endpoint. The mock engine is
    /// dropped on return: these tests only inspect request-side EOS state.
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

    /// The dialect only its servicer speaks is refused on the gateway's
    /// connect path before any handshake: a worker registered on it would
    /// otherwise connect, count healthy and fail every request. The
    /// servicer's own connect path keeps taking it.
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
        // MockTokenizer's EOS set is {999}. With no local model dir the
        // connect-time set is empty, so the primary id must come from the
        // tokenizer — otherwise EOS rides `stop_token_ids` alone and an EOS
        // finish is reported as `matched_stop = 999`.
        let dir = tempfile::tempdir().unwrap();
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());

        let client = connected_client(dir.path(), "empty", EosTokenIds::default()).await;
        assert_eq!(client.effective_eos(), &EosTokenIds::default());
        client.adopt_tokenizer_eos(Some(&tokenizer));
        assert_eq!(client.effective_eos(), &EosTokenIds::new(Some(999), vec![]));

        // A connect-time set resolved from a local model dir wins: adoption is
        // a backstop, not an override.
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

    /// The gateway's connect path across a retry: the first handshake greets
    /// the engine and gives up its READY wait while the engine is still
    /// loading (the startup bound is shorter than the engine's init); the
    /// retry binds the same addresses again, and the engine's one READY and
    /// one registration reach it. The retry takes the engine as its own: an
    /// engine says HELLO once, so a wait for another would strand it.
    #[tokio::test]
    async fn a_retried_connect_takes_the_engine_the_first_handshake_greeted() {
        let dir = tempfile::tempdir().unwrap();
        let base_url = format!("ipc://{}", dir.path().join("w").display());
        let handshake = format!("ipc://{}", dir.path().join("hs.sock").display());

        // The first connect gives up after one second of silence. Until its
        // HELLO is answered the engine counts as alive, with a sign of life on
        // every poll and the engine polled first, so a starved host cannot
        // spend that second on the greeting: it runs out in the READY wait.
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
        // The dropped listeners' socket files go on their own tasks; the
        // gateway retries a health probe later, the test once they are gone.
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

    /// A loopback port nothing listens on at the moment of asking (bound and
    /// released): free only until a neighbour binds it, another test's probe
    /// or a connection's ephemeral port, so a worker told this port can
    /// still lose it. [`connect_tcp_worker`] probes again when that happens.
    fn probed_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    /// Which side of a `tcp://` worker's start finished first.
    enum First<W, E> {
        Worker(W),
        Engine(E),
    }

    /// A `tcp://` worker on a port `probe` names, with one mock engine dialing
    /// it. The worker's handshake address is the one the engine dials, so the
    /// test has to name the port before the worker binds it, and a port a
    /// probe named is free only until a neighbour takes it. The worker's
    /// connect is raced against the engine's dial: a bind that finds the port
    /// taken ends that attempt at once, its engine dial abandoned with it,
    /// and the next attempt starts on a fresh probe. The panic after the last
    /// attempt carries the last bind error and the address it failed on, the
    /// bind's own words rather than the neighbour sentence alone.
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

    /// A port held through every attempt exhausts them, and the panic names
    /// the address the last bind failed on with the bind's own error, not
    /// the neighbours alone.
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

    /// A probed port a neighbour took before the worker bound it is probed
    /// again: the worker connects on a later probe, the engine with it.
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

    /// A `tcp://` worker serves engines on other hosts: they dial its own
    /// address, and the INIT hands them data-plane addresses on the same
    /// host with the ports the gateway bound.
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

    /// The gateway's own connection (nothing configures the backend, as
    /// behind `--worker-urls ipc://...`) against an engine that keeps the
    /// backend of its first structured request for its life: whichever
    /// constraint comes first, every later one carries the backend the engine
    /// settled on, and that backend is the one a structural tag compiles on,
    /// so the kind of the first request never decides whether a forced tool
    /// call compiles later; a schema that backend cannot enforce is refused
    /// before the engine instead of being answered off the schema, whether it
    /// comes as a JSON-schema constraint or inside the structural tag of a
    /// forced call (`tool_choice` required or a named function; the tag an
    /// always-constrained worker takes for `auto` alike), and nothing refused
    /// reaches the engine; an `auto` call carries no constraint and passes.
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

        // The engine's rule: the first structured request creates its one
        // backend; a later request stamped for another would fail at grammar
        // build (or, for a tag, compile on a backend that has no such format).
        let mut engine_backend: Option<StructuredOutputBackend> = None;
        // A forced call's structural tag as a parser with structural tags
        // sends one: a `tag` per tool, its parameters the `json_schema`
        // content; `at_least_one` for a forced call, off for the tag an
        // always-constrained worker takes under `auto`.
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
        // An array parameter under `uniqueItems`, the shape tool corpora
        // carry; a string with a length bound beside a pattern.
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
            // Refused before the engine, as vLLM's frontend refuses a schema
            // under `backend=xgrammar`: xgrammar would compile it with the
            // keyword dropped and answer off the schema. The message names
            // the keyword, where it stands and, in a tag, the call's tag by
            // its `begin`, which carries the tool's name.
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
            // Nothing refused reached the engine: its next request is this one.
            assert_eq!(
                engine_request.request_id, id,
                "{id}: another request reached the engine"
            );
            if id == "auto-call" {
                // `auto` carries no constraint, so nothing to refuse.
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
                // xgrammar compiles no choice: it goes as the grammar vLLM's
                // frontend substitutes.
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
        // The backend the engine settled on is the one the triggered-tags
        // format compiles on.
        assert_eq!(engine_backend, Some(StructuredOutputBackend::Xgrammar));
        drop(streams);
    }

    /// The dialect is resolved before the handshake, so a runtime with no ZMQ
    /// adapter fails immediately instead of blocking for the connect timeout
    /// (this test would hang on the generous timeout otherwise).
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

    /// Each runtime's dialect names the cache partition fields that its
    /// translation gives to the engine. A runtime with no dialect names none.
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

    /// The vLLM lane gives `cache_salt` to the engine, so its server info
    /// gives the worker the `cache_partition_fields` label.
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

    /// `count` mock ranks behind one vLLM-dialect client, kept alive so they
    /// can answer utility calls.
    async fn connected_ranks(dir: &Path, count: usize) -> (ZmqEngineClient, Vec<MockEngine>) {
        connected_ranks_with_eos(dir, count, EosTokenIds::default()).await
    }

    /// [`connected_ranks`] with a connect-time EOS set.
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

    /// A TokenSpeed connection whose ranks declared `ready` at their
    /// handshake, one rank per response.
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

    /// A load read of every engine takes each load by its engine's index and
    /// searches the engine list for none of them, by the list and by rank
    /// alike; the read of one rank alone still searches it. The entries and
    /// their order are those of the list and of the rank table.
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
            // The ranks dial in against their indices, so the two reads
            // differ in their order.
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
            // Every engine reports a load that names it.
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
            // By the list: an entry an engine, numbered by its index.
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
            // By rank: a rank's entry is the load of the engine that declared it.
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
            compared_by_both_reads.push((count, compared()));

            // One rank alone: the last engine of the list is found behind
            // every other, and an index no engine holds behind all of them.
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

        // Rank 0 alone: both getters advertise dp_rank_count == 4 so lists_every_rank() is false.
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

        // Remaining ranks arrive: both getters report complete.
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

    /// The handshake's role string, typed once: no role, `null` and an empty
    /// string read as a whole-request engine; the wire's three names read as
    /// their roles, exactly; anything else, another spelling or `regular`
    /// included, matches no registration (as the string compare before it).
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

    /// A worker registered for a disaggregated role connects only to engines
    /// that declared that role: a prefill rank among a decode worker's, or a
    /// whole-request engine behind a prefill worker, fails the check with both
    /// roles named. An engine that declares no request types predates the
    /// declaration and is taken as registered, except for an encode worker,
    /// which needs the encode request listed and is refused by such an engine.
    /// A prefill or encode worker also needs the engine's bootstrap address:
    /// an engine that declares the role without it, or nothing at all, is
    /// refused with the missing rendezvous named; a decode worker needs none.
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

        // A role this lane does not know matches no registration and is
        // named as the engine sent it.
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

        // A prefill worker's requests name the engine's rendezvous: an engine
        // that declares the role without a bootstrap address, or declares
        // nothing, is refused with the missing address named; a decode worker
        // needs none, so an engine that declares nothing serves it.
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

        // An encode worker needs the wire's encode request: an engine that
        // lists none fails the connection whether it declares nothing (one
        // before the request) or a scheduler's request types, as the servicer
        // refuses the same engine at its link; one that lists it connects
        // when it also declares its bootstrap address.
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

    /// What the ranks declared at their handshakes is read when the
    /// connection is made and kept for its requests: a connection of an
    /// encode worker alone refuses a generate request in the gRPC servicer's
    /// words, and two ranks that dialled in against their own numbering are
    /// reached by that numbering.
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

    /// An RL operation rides the TokenSpeed control wire as a control call
    /// named after its route, with the route's JSON body as its one argument
    /// (a map, integers kept integers), answered on every rank under the call
    /// id; a call without a body carries no argument.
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

    /// An RL operation on a TokenSpeed connection whose ranks declared no
    /// control reply is refused by name before anything is sent: the wire
    /// carries generate and abort only.
    #[tokio::test]
    async fn an_rl_operation_on_a_wire_without_control_calls_is_refused_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let client = tokenspeed_ranks(&dir.path().join("n"), vec![default_ready_response()]).await;
        let error = client
            .rl_control_call("pause_generation", None, Duration::from_secs(1))
            .await
            .expect_err("refused");
        assert_eq!(error.code(), Code::Unimplemented);
        assert!(
            error.message().contains("declares no control reply"),
            "{}",
            error.message()
        );
    }

    #[tokio::test]
    async fn cache_trace_epochs_include_all_connected_replicas() {
        let dir = tempfile::tempdir().unwrap();
        let (client, _engines) = connected_ranks(dir.path(), 2).await;
        assert_eq!(client.cache_trace_epochs(), vec!["capture-0", "capture-1"]);
    }

    /// A streamed vLLM request over a tokenized prompt, with `constraint` as
    /// its grammar when given and `led` saying the gateway led the grammar for
    /// a first-token start.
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

    /// The next add-request a mock rank receives.
    async fn next_add(engine: &mut MockEngine) -> EngineCoreRequest {
        let EngineInbound::Add(request) = engine.recv().await.expect("inbound") else {
            panic!("expected an add-request");
        };
        *request
    }

    /// A grammar the gateway led for a first-token start reaches the engine
    /// with the gate behind its reasoning parser taken as passed
    /// (`reasoning_ended = true`); a grammar the gateway did not shape, and a
    /// request without one, carry nothing, and the engine starts where it does.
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

    /// Once the vocabulary is known, an out-of-vocab id is refused as
    /// INVALID_ARGUMENT before any frame reaches the engine (where it would
    /// fault the GPU); unset, the request goes through as before.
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

        // The size is set once: a later zero (an unknown size) cannot clear it.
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

    /// The vocabulary bound reads the positions the engine's features fill: a
    /// placeholder id past the model's vocabulary but within the tokenizer's
    /// reaches the engine where an image is attached, the same id at a text
    /// position is refused before it does, and so is one under a tensor-less
    /// identity batch, which attaches nothing. An image position still has a
    /// bound, the tokenizer's, and `prompt_logprobs`, which scores every
    /// prompt id against the model's logits, refuses the placeholder.
    #[tokio::test]
    async fn an_out_of_vocab_placeholder_id_passes_only_where_the_image_is() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 1).await;
        // The model's 1000 rows; the tokenizer's placeholder token is 1000.
        client.set_vocab_size(1000, Some(1000));
        // One image, its token 1000 at 1..3, its pixels inline.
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

    /// EOS ids past the vocabulary never reach the engine: not the primary
    /// (`_eos_token_id`), not the extras folded into `stop_token_ids`, and not
    /// `_all_stop_token_ids`, which carries them even under `ignore_eos` and
    /// which the engine's `min_tokens` mask indexes the logits with. That
    /// holds for a connect-time set and for one adopted from the tokenizer;
    /// in-range ids keep their places.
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
            // Skip the abort a previous request's dropped streams sent.
            loop {
                if let EngineInbound::Add(add) = engine.recv().await.expect("inbound") {
                    return add.sampling_params.expect("sampling params");
                }
            }
        }

        // Connect-time set: primary 1500 and extra 1600 lie past the vocabulary.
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

        // An in-range primary stays; only the out-of-range extra goes.
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) =
            connected_ranks_with_eos(dir.path(), 1, EosTokenIds::new(Some(2), vec![1500, 7])).await;
        client.set_vocab_size(1000, None);
        let sp = sent(&client, &mut engines[0], request("c", false)).await;
        assert_eq!(sp.eos_token_id, Some(2));
        assert_eq!(sp.stop_token_ids, vec![9, 7]);
        assert_eq!(sp.all_stop_token_ids, [2, 7, 9].into_iter().collect());

        // Adopted from the tokenizer: MockTokenizer's EOS is 999, past a
        // vocabulary of 500.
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

        // An unknown vocabulary leaves the set as configured.
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) =
            connected_ranks_with_eos(dir.path(), 1, EosTokenIds::new(Some(1500), vec![1600])).await;
        let sp = sent(&client, &mut engines[0], request("f", false)).await;
        assert_eq!(sp.eos_token_id, Some(1500));
        assert_eq!(sp.all_stop_token_ids, [9, 1500, 1600].into_iter().collect());
    }

    /// A request shaped like the gateway's language-model-only PD decode
    /// leg (the prefill side's expanded prompt, image-token run past the
    /// model's vocabulary included, the per-image hashes, `do_remote_prefill`)
    /// reaches a NIXL consumer engine, held to the tokenizer's
    /// bound; the same prompt without the handoff, with an id past the
    /// tokenizer's too, ending in an id past the model's vocabulary (that
    /// token is computed locally), with such an id in a longer local tail
    /// (an MTP drafter's prefill lookahead), or with an out-of-vocab
    /// `logit_bias` key, does not.
    /// On an engine that would not pull on the claim (no connector, a
    /// producer, an unprojected wrapper) or whose local tail is unknown the
    /// claim changes nothing, nor does the legacy host/port pair on a
    /// consumer: the engine would compute the prompt itself, so these are
    /// refused.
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
            // The last prompt token is computed locally even on a full KV
            // hit, so it keeps the model's bound.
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

        // On the same consumer, the legacy host/port pair alone: the
        // connector pulls only on `do_remote_prefill`, so the engine would
        // compute this prompt itself.
        let mut legacy = request(leg(), None, None);
        legacy.kv_transfer_params = Some(vllm::KvTransferParams {
            remote_host: "10.0.0.1".to_string(),
            remote_port: 8998,
        });
        let Err(status) = client.generate_vllm_streams(legacy).await else {
            panic!("a legacy host/port pair lifted the bound on a NIXL consumer");
        };
        assert_eq!(status.message(), "Token id 1000 is out of vocabulary");

        // The forged claim on engines that would not pull on it (no KV
        // connector, a producer, an unprojected wrapper) or whose local tail
        // is unknown, and the real claim on a consumer that computes the
        // last three prompt tokens itself (an MTP drafter's lookahead).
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

    /// Answer each rank's next utility call with its entry in `answers`,
    /// returning the calls received.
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

    /// FlushCache's engine half: `reset_prefix_cache(False, False)` goes to
    /// every rank and succeeds only when every rank reset.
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

    /// Per-rank reset hooks fire as each rank confirms, both across multiple
    /// confirmations and after an earlier rank refuses.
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

    /// Every rank failure during the error drain is logged with its rank index
    /// while remaining ranks still invoke `on_rank_reset` and the first error
    /// is returned.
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

    /// The wait expiring is the caller's deadline; an engine failure is the
    /// engine's, with its message.
    #[tokio::test]
    async fn reset_prefix_cache_maps_timeouts_and_failures_to_statuses() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 1).await;
        let status = client
            .reset_prefix_cache(Duration::from_millis(200))
            .await
            .expect_err("no answer");
        assert_eq!(status.code(), Code::DeadlineExceeded);
        // The unanswered call did reach the engine; drain it.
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

    /// A queued utility admission plus draining a silent peer stays within the
    /// caller's shared reset deadline and still surfaces the first failure.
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

    /// `FlushCache` passes `Duration::MAX` when no deadline applies; an
    /// unrepresentable deadline omits the outer timer instead of panicking.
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

    /// TokenSpeed has no prefix-cache reset on the ZMQ wire.
    #[tokio::test]
    async fn reset_prefix_cache_is_unimplemented_for_tokenspeed() {
        let (client, _engine, _dir) = connected_pair(RuntimeType::TokenSpeed).await;
        let status = client
            .reset_prefix_cache(Duration::from_secs(1))
            .await
            .expect_err("tokenspeed");
        assert_eq!(status.code(), Code::Unimplemented);
    }

    /// Answer each rank's next utility call with its entry in `answers` (the
    /// engine's `profile` returns nothing), returning the calls received.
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

    /// StartProfile's and StopProfile's engine half: `profile(is_start)` goes
    /// to every rank, with the start's and the stop's flag; one rank's failure
    /// fails the whole call, in the engine's words.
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

    /// The wait expiring is the caller's deadline; an engine failure is the
    /// engine's, with its message.
    #[tokio::test]
    async fn profile_vllm_maps_timeouts_and_failures_to_statuses() {
        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connected_ranks(dir.path(), 1).await;
        let status = client
            .profile_vllm(true, Duration::from_millis(200))
            .await
            .expect_err("no answer");
        assert_eq!(status.code(), Code::DeadlineExceeded);
        // The unanswered call did reach the engine; drain it.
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

    /// TokenSpeed has no profiler call on the ZMQ wire.
    #[tokio::test]
    async fn profile_vllm_is_unimplemented_for_tokenspeed() {
        let (client, _engine, _dir) = connected_pair(RuntimeType::TokenSpeed).await;
        let status = client
            .profile_vllm(true, Duration::from_secs(1))
            .await
            .expect_err("tokenspeed");
        assert_eq!(status.code(), Code::Unimplemented);
    }

    /// The three refusal families carry their status code and their words:
    /// a call before any engine is connected is UNAVAILABLE; an operation
    /// another backend serves is UNIMPLEMENTED and names the backends that
    /// serve it, for every operation string this file passes.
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

    /// A request on another engine's wire is refused through the methods
    /// that carry it, naming the connected backend and the wire the request
    /// came on, whichever of the four engines is connected: a vLLM generate
    /// request, whole and per-choice, on each of the other three backends;
    /// a TokenSpeed generate or encode request on each of its other three.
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

    /// A drained rank's load snapshot forwards the connector's zero active KV
    /// usage while preserving the reported resident KV-cache ratio.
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
        for snapshot in [&loads.loads[0], &client.rank_load(0).expect("rank 0 load")] {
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
}
