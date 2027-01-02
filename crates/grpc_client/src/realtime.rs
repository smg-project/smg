//! Typed client and contract helpers for `smg.grpc.realtime.v1.RealtimeService`.
//!
//! Only [`proto::PartialKind::StableDelta`] and [`proto::TranscriptFinal`] are public transcript
//! outputs; `Provisional*` partials are internal telemetry only. See `proto/realtime.proto` for
//! the full ordering, fencing, and half-close contract.

use std::{
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use bytes::Bytes;
use futures::Stream;
pub use smg_worker::realtime::{
    NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
    RealtimeSessionLimits, RealtimeTransportKind, RealtimeTurnDetection,
    REALTIME_NATIVE_CAPABILITIES_LABEL, REALTIME_PROTOCOL_VERSION,
};
use smg_worker::worker::EngineDial;
use tokio::sync::mpsc;
use tonic::{Code, Request, Status, Streaming};
use tracing::{debug, warn};

use crate::{
    channel::{
        connect_channel_with, connect_channel_with_tls, Channel, GrpcTlsConfig,
        DEFAULT_CONNECT_TIMEOUT,
    },
    BoxedTraceInjector, NoopTraceInjector,
};

#[expect(
    clippy::allow_attributes,
    reason = "the generator decides which lints fire, so these allows cannot be expects"
)]
pub mod proto {
    #![allow(
        clippy::all,
        clippy::absolute_paths,
        clippy::trivially_copy_pass_by_ref,
        unused_qualifications
    )]
    tonic::include_proto!("smg.grpc.realtime.v1");
}

/// Fully qualified gRPC service name of the optional v1 Realtime contract.
pub const SERVICE_NAME: &str = "smg.grpc.realtime.v1.RealtimeService";

/// HTTP/2 `:path` of the bidirectional session RPC.
pub const SESSION_PATH: &str = "/smg.grpc.realtime.v1.RealtimeService/Session";

/// Current protocol version spoken by [`RealtimeClient`].
pub const PROTOCOL_VERSION: u32 = REALTIME_PROTOCOL_VERSION;

/// Maximum UTF-8 byte length for `OpenSession.session_id`.
pub const MAX_SESSION_ID_BYTES: usize = 128;

/// Maximum UTF-8 byte length for `CommitUtterance.item_id`.
pub const MAX_ITEM_ID_BYTES: usize = 128;

/// Default bounded outbound channel depth for [`RealtimeClient::open_session`].
pub const DEFAULT_OUTBOUND_CAPACITY: usize = 64;

/// Maximum decoded gRPC message size for realtime frames (4 MiB).
pub const MAX_DECODING_MESSAGE_BYTES: usize = 4 * 1024 * 1024;

/// Validate a client-supplied `session_id`: 1..=128 printable ASCII bytes, no whitespace.
pub fn validate_session_id(id: &str) -> Result<(), &'static str> {
    if id.is_empty() || id.len() > MAX_SESSION_ID_BYTES {
        return Err("session_id must be 1..=128 bytes");
    }
    if !id.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("session_id must contain printable ASCII without whitespace");
    }
    Ok(())
}

/// Validate an optional gateway-supplied `item_id`: empty or 1..=128 printable ASCII bytes.
pub fn validate_item_id(id: &str) -> Result<(), &'static str> {
    if id.len() > MAX_ITEM_ID_BYTES {
        return Err("item_id must be at most 128 bytes");
    }
    if !id.bytes().all(|b| b.is_ascii_graphic()) {
        return Err("item_id must contain printable ASCII without whitespace");
    }
    Ok(())
}

/// Compute the byte size of one audio sample frame for `format`.
pub fn pcm_frame_bytes(format: &proto::AudioFormat) -> Result<usize, &'static str> {
    let encoding =
        proto::AudioEncoding::try_from(format.encoding).map_err(|_| "unknown audio encoding")?;
    let bytes_per_sample = match encoding {
        proto::AudioEncoding::PcmS16le => 2usize,
        proto::AudioEncoding::Unspecified => return Err("audio encoding must be specified"),
    };
    if format.sample_rate_hz == 0 {
        return Err("sample_rate_hz must be non-zero");
    }
    if format.channels != 1 {
        return Err("realtime v1 supports mono (channels = 1) audio only");
    }
    Ok(bytes_per_sample * format.channels as usize)
}

/// Validate one raw PCM chunk against `format` and `max_audio_chunk_bytes`, returning its sample
/// frame count.
pub fn validate_pcm_chunk(
    pcm: &[u8],
    format: &proto::AudioFormat,
    max_audio_chunk_bytes: u32,
) -> Result<u64, &'static str> {
    if pcm.is_empty() {
        return Err("audio chunk must be non-empty");
    }
    if pcm.len() > max_audio_chunk_bytes as usize {
        return Err("audio chunk exceeds max_audio_chunk_bytes");
    }
    let frame_bytes = pcm_frame_bytes(format)?;
    if !pcm.len().is_multiple_of(frame_bytes) {
        return Err("audio chunk length is not aligned to sample frame size");
    }
    Ok((pcm.len() / frame_bytes) as u64)
}

/// Convert `samples` at `sample_rate_hz` to rounded-down milliseconds, saturating at `u32::MAX`.
#[must_use]
pub fn samples_to_ms(samples: u64, sample_rate_hz: u32) -> u32 {
    if sample_rate_hz == 0 {
        return 0;
    }
    let ms = u128::from(samples) * 1_000 / u128::from(sample_rate_hz);
    u32::try_from(ms).unwrap_or(u32::MAX)
}

/// Canonical `GetCapabilitiesResponse` returned by a servicer that does not offer native realtime.
#[must_use]
pub fn unsupported_capabilities(
    engine: impl Into<String>,
    reason: impl Into<String>,
) -> proto::GetCapabilitiesResponse {
    proto::GetCapabilitiesResponse {
        supported: false,
        protocol_version: PROTOCOL_VERSION,
        min_protocol_version: PROTOCOL_VERSION,
        max_protocol_version: PROTOCOL_VERSION,
        unsupported_reason: reason.into(),
        backend_kind: proto::RealtimeBackendKind::Unspecified as i32,
        engine: engine.into(),
        ..Default::default()
    }
}

fn try_format_to_worker(
    format: &proto::AudioFormat,
) -> Result<Option<RealtimeAudioFormat>, String> {
    let encoding = match proto::AudioEncoding::try_from(format.encoding) {
        Ok(proto::AudioEncoding::PcmS16le) => RealtimeAudioEncoding::PcmS16le,
        Ok(proto::AudioEncoding::Unspecified) => {
            return Err("unsupported audio encoding 0".to_string());
        }
        Err(_) => {
            debug!(
                encoding = format.encoding,
                "Ignoring unknown audio encoding in realtime capabilities"
            );
            return Ok(None);
        }
    };
    let out = RealtimeAudioFormat {
        encoding,
        sample_rate_hz: format.sample_rate_hz,
        channels: format.channels,
    };
    out.validate().map_err(str::to_string)?;
    Ok(Some(out))
}

fn format_to_worker(format: &proto::AudioFormat) -> Result<RealtimeAudioFormat, String> {
    try_format_to_worker(format)?
        .ok_or_else(|| format!("unsupported audio encoding {}", format.encoding))
}

fn limits_to_worker(limits: &proto::SessionLimits) -> RealtimeSessionLimits {
    RealtimeSessionLimits {
        max_frame_bytes: limits.max_frame_bytes,
        max_audio_chunk_bytes: limits.max_audio_chunk_bytes,
        max_buffered_bytes: limits.max_buffered_bytes,
        max_buffered_audio_ms: limits.max_buffered_audio_ms,
        max_utterance_duration_ms: limits.max_utterance_duration_ms,
        setup_timeout_ms: limits.setup_timeout_ms,
        idle_timeout_ms: limits.idle_timeout_ms,
        max_context_tokens: limits.max_context_tokens,
    }
}

fn format_from_worker(format: RealtimeAudioFormat) -> proto::AudioFormat {
    proto::AudioFormat {
        encoding: match format.encoding {
            RealtimeAudioEncoding::PcmS16le => proto::AudioEncoding::PcmS16le as i32,
        },
        sample_rate_hz: format.sample_rate_hz,
        channels: format.channels,
    }
}

const MAX_CAPABILITY_ENTRIES: usize = 64;
const MAX_CAPABILITY_DP_RANKS: usize = 1024;
const MAX_CAPABILITY_TEXT_BYTES: usize = 1024;

fn check_capability_len(field: &str, len: usize, max: usize) -> Result<(), String> {
    if len > max {
        return Err(format!("{field} exceeds maximum of {max}"));
    }
    Ok(())
}

/// Convert and validate a `GetCapabilitiesResponse` into static worker capabilities.
///
/// Filters unknown future enum values in `operations`, `supported_input_formats`, and
/// `supported_turn_detection`, rejecting only when none remain; omits volatile `ready` and
/// returns `Ok(None)` when `resp.supported` is `false`.
pub fn capabilities_to_worker(
    resp: &proto::GetCapabilitiesResponse,
) -> Result<Option<NativeRealtimeCapabilities>, String> {
    if !resp.supported {
        return Ok(None);
    }
    if proto::RealtimeBackendKind::try_from(resp.backend_kind)
        != Ok(proto::RealtimeBackendKind::NativeGrpc)
    {
        return Err(format!(
            "supported worker must declare NATIVE_GRPC backend_kind, got {}",
            resp.backend_kind
        ));
    }
    check_capability_len("engine", resp.engine.len(), MAX_CAPABILITY_TEXT_BYTES)?;
    check_capability_len("model_id", resp.model_id.len(), MAX_CAPABILITY_TEXT_BYTES)?;
    check_capability_len(
        "model_revision",
        resp.model_revision.len(),
        MAX_CAPABILITY_TEXT_BYTES,
    )?;
    check_capability_len("operations", resp.operations.len(), MAX_CAPABILITY_ENTRIES)?;
    check_capability_len(
        "supported_input_formats",
        resp.supported_input_formats.len(),
        MAX_CAPABILITY_ENTRIES,
    )?;
    check_capability_len(
        "supported_turn_detection",
        resp.supported_turn_detection.len(),
        MAX_CAPABILITY_ENTRIES,
    )?;
    check_capability_len(
        "available_dp_ranks",
        resp.available_dp_ranks.len(),
        MAX_CAPABILITY_DP_RANKS,
    )?;
    let mut operations = Vec::with_capacity(resp.operations.len());
    for &op in &resp.operations {
        match proto::RealtimeOperation::try_from(op) {
            Ok(proto::RealtimeOperation::Transcription) => {
                operations.push(RealtimeOperation::Transcription);
            }
            Ok(proto::RealtimeOperation::Unspecified) => {
                return Err("unsupported realtime operation 0".to_string());
            }
            Err(_) => debug!(op, "Ignoring unknown realtime operation in capabilities"),
        }
    }
    let mut supported_input_formats = Vec::with_capacity(resp.supported_input_formats.len());
    for format in &resp.supported_input_formats {
        if let Some(known) = try_format_to_worker(format)? {
            supported_input_formats.push(known);
        }
    }
    let native_input_format = resp
        .native_input_format
        .as_ref()
        .ok_or_else(|| "missing native_input_format".to_string())
        .and_then(format_to_worker)?;
    let mut supported_turn_detection = Vec::with_capacity(resp.supported_turn_detection.len());
    for &mode in &resp.supported_turn_detection {
        match proto::TurnDetectionMode::try_from(mode) {
            Ok(proto::TurnDetectionMode::Manual) => {
                supported_turn_detection.push(RealtimeTurnDetection::Manual);
            }
            Ok(proto::TurnDetectionMode::Unspecified) => {
                return Err("unsupported turn detection mode 0".to_string());
            }
            Err(_) => debug!(mode, "Ignoring unknown turn detection mode in capabilities"),
        }
    }
    let limits = resp
        .limits
        .as_ref()
        .ok_or_else(|| "missing session limits".to_string())
        .map(limits_to_worker)?;
    let caps = NativeRealtimeCapabilities {
        protocol_version: resp.protocol_version,
        min_protocol_version: resp.min_protocol_version,
        max_protocol_version: resp.max_protocol_version,
        engine: resp.engine.clone(),
        model_id: resp.model_id.clone(),
        model_revision: resp.model_revision.clone(),
        operations,
        supported_input_formats,
        native_input_format,
        supported_turn_detection,
        max_sessions: resp.max_sessions,
        data_parallel_size: resp.data_parallel_size,
        available_dp_ranks: resp.available_dp_ranks.clone(),
        limits,
        emits_provisional_partials: resp.emits_provisional_partials,
        supports_language_hint: resp.supports_language_hint,
        supports_prompt_hint: resp.supports_prompt_hint,
        emits_pre_commit_partials: resp.emits_pre_commit_partials,
        segment_duration_ms: resp.segment_duration_ms,
    };
    caps.validate().map_err(str::to_string)?;
    Ok(Some(caps))
}

/// Convert a validated worker capability descriptor into a supported `GetCapabilitiesResponse`.
///
/// Sets `ready = true`; callers reporting warmup or drain overwrite `ready` on the response.
#[must_use]
pub fn capabilities_from_worker(
    caps: &NativeRealtimeCapabilities,
) -> proto::GetCapabilitiesResponse {
    proto::GetCapabilitiesResponse {
        supported: true,
        protocol_version: caps.protocol_version,
        min_protocol_version: caps.min_protocol_version,
        max_protocol_version: caps.max_protocol_version,
        unsupported_reason: String::new(),
        backend_kind: proto::RealtimeBackendKind::NativeGrpc as i32,
        engine: caps.engine.clone(),
        model_id: caps.model_id.clone(),
        model_revision: caps.model_revision.clone(),
        operations: caps
            .operations
            .iter()
            .map(|op| match op {
                RealtimeOperation::Transcription => proto::RealtimeOperation::Transcription as i32,
            })
            .collect(),
        supported_input_formats: caps
            .supported_input_formats
            .iter()
            .copied()
            .map(format_from_worker)
            .collect(),
        native_input_format: Some(format_from_worker(caps.native_input_format)),
        supported_turn_detection: caps
            .supported_turn_detection
            .iter()
            .map(|mode| match mode {
                RealtimeTurnDetection::Manual => proto::TurnDetectionMode::Manual as i32,
            })
            .collect(),
        max_sessions: caps.max_sessions,
        data_parallel_size: caps.data_parallel_size,
        available_dp_ranks: caps.available_dp_ranks.clone(),
        limits: Some(proto::SessionLimits {
            max_frame_bytes: caps.limits.max_frame_bytes,
            max_audio_chunk_bytes: caps.limits.max_audio_chunk_bytes,
            max_buffered_bytes: caps.limits.max_buffered_bytes,
            max_buffered_audio_ms: caps.limits.max_buffered_audio_ms,
            max_utterance_duration_ms: caps.limits.max_utterance_duration_ms,
            setup_timeout_ms: caps.limits.setup_timeout_ms,
            idle_timeout_ms: caps.limits.idle_timeout_ms,
            max_context_tokens: caps.limits.max_context_tokens,
        }),
        ready: true,
        emits_provisional_partials: caps.emits_provisional_partials,
        supports_language_hint: caps.supports_language_hint,
        supports_prompt_hint: caps.supports_prompt_hint,
        emits_pre_commit_partials: caps.emits_pre_commit_partials,
        segment_duration_ms: caps.segment_duration_ms,
    }
}

/// Minimal `Stream` adapter over `tokio::sync::mpsc::Receiver` so `smg-grpc-client` keeps no
/// non-dev `tokio-stream` dependency.
struct MpscStream<T>(mpsc::Receiver<T>);

impl<T> Stream for MpscStream<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

/// Typed gRPC client for the optional `smg.grpc.realtime.v1.RealtimeService`.
#[derive(Clone)]
pub struct RealtimeClient {
    client: proto::realtime_service_client::RealtimeServiceClient<Channel>,
    channel: Channel,
    trace_injector: BoxedTraceInjector,
}

impl RealtimeClient {
    pub async fn connect(endpoint: &str) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Self::connect_with(
            endpoint,
            Arc::new(NoopTraceInjector),
            &EngineDial::default(),
        )
        .await
    }

    pub async fn connect_with(
        endpoint: &str,
        trace_injector: BoxedTraceInjector,
        dial: &EngineDial,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let channel = connect_channel_with(endpoint, DEFAULT_CONNECT_TIMEOUT, dial).await?;
        debug!("Connected to Realtime gRPC service at {}", channel.peer());
        Ok(Self::from_channel(channel, trace_injector))
    }

    pub async fn connect_with_tls(
        endpoint: &str,
        trace_injector: BoxedTraceInjector,
        dial: &EngineDial,
        tls: Option<GrpcTlsConfig>,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let channel =
            connect_channel_with_tls(endpoint, DEFAULT_CONNECT_TIMEOUT, dial, tls).await?;
        debug!("Connected to Realtime gRPC service at {}", channel.peer());
        Ok(Self::from_channel(channel, trace_injector))
    }

    #[must_use]
    pub fn from_channel(channel: Channel, trace_injector: BoxedTraceInjector) -> Self {
        let client = proto::realtime_service_client::RealtimeServiceClient::new(channel.clone())
            .max_decoding_message_size(MAX_DECODING_MESSAGE_BYTES);
        Self {
            client,
            channel,
            trace_injector,
        }
    }

    #[must_use]
    pub fn with_trace_injector(mut self, trace_injector: BoxedTraceInjector) -> Self {
        self.trace_injector = trace_injector;
        self
    }

    #[must_use]
    pub fn channel(&self) -> &Channel {
        &self.channel
    }

    /// Raw `GetCapabilities` RPC.
    pub async fn get_capabilities(&self) -> Result<proto::GetCapabilitiesResponse, Status> {
        let mut request = Request::new(proto::GetCapabilitiesRequest {});
        if let Err(error) = self.trace_injector.inject(request.metadata_mut()) {
            warn!(%error, "Failed to inject trace context");
        }
        let mut client = self.client.clone();
        Ok(client.get_capabilities(request).await?.into_inner())
    }

    /// Probe native realtime capabilities once. Maps `UNIMPLEMENTED` (older worker) and
    /// `supported == false` to `Ok(None)`; propagates transport, auth, and malformed-response
    /// failures.
    pub async fn probe_capabilities(&self) -> Result<Option<NativeRealtimeCapabilities>, Status> {
        match self.get_capabilities().await {
            Ok(resp) => {
                if !resp.supported {
                    debug!(
                        engine = %resp.engine,
                        reason = %resp.unsupported_reason,
                        "Worker reported native realtime unsupported"
                    );
                }
                capabilities_to_worker(&resp).map_err(|reason| {
                    Status::internal(format!("invalid realtime capabilities: {reason}"))
                })
            }
            Err(status) if status.code() == Code::Unimplemented => Ok(None),
            Err(status) => Err(status),
        }
    }

    /// Open the bidirectional `Session` RPC without sending `OpenSession`, returning raw sender
    /// and receiver handles for callers testing wire-level framing and sequence violations.
    pub async fn open_raw_session(
        &self,
        outbound_capacity: usize,
    ) -> Result<
        (
            mpsc::Sender<proto::ClientFrame>,
            Streaming<proto::ServerFrame>,
        ),
        Status,
    > {
        let capacity = outbound_capacity.max(1);
        let (tx, rx) = mpsc::channel(capacity);
        let mut request = Request::new(MpscStream(rx));
        if let Err(error) = self.trace_injector.inject(request.metadata_mut()) {
            warn!(%error, "Failed to inject trace context");
        }
        let mut client = self.client.clone();
        let response = client.session(request).await?.into_inner();
        Ok((tx, response))
    }

    /// Open a session stream, send `OpenSession` as `seq = 1`, and wait for the server's opening
    /// response (`OpenAck`, `SessionError`, or `SessionClosed`).
    pub async fn open_session(
        &self,
        open: proto::OpenSession,
        outbound_capacity: usize,
    ) -> Result<OpenOutcome, Status> {
        let expected_open = ExpectedOpen::from_request(&open);
        let capacity = outbound_capacity.max(1);
        let (tx, rx) = mpsc::channel(capacity);
        let open_frame = proto::ClientFrame {
            seq: 1,
            payload: Some(proto::client_frame::Payload::Open(open)),
        };
        tx.send(open_frame)
            .await
            .map_err(|_| Status::internal("realtime outbound channel closed before open"))?;
        let mut request = Request::new(MpscStream(rx));
        if let Err(error) = self.trace_injector.inject(request.metadata_mut()) {
            warn!(%error, "Failed to inject trace context");
        }
        let mut client = self.client.clone();
        let stream = client.session(request).await?.into_inner();
        let mut receiver = RealtimeSessionReceiver {
            stream,
            expected_seq: 1,
            terminal_error: None,
        };
        let Some(frame) = receiver.next_frame().await? else {
            return Err(Status::aborted("realtime stream closed before OpenAck"));
        };
        match frame.payload {
            Some(proto::server_frame::Payload::OpenAck(ack)) => {
                expected_open
                    .validate_ack(&ack)
                    .map_err(|reason| Status::internal(format!("invalid OpenAck: {reason}")))?;
                Ok(OpenOutcome::Opened {
                    ack,
                    session: RealtimeSession {
                        sender: RealtimeSessionSender { tx, next_seq: 2 },
                        receiver,
                    },
                })
            }
            Some(proto::server_frame::Payload::Error(error)) => Ok(OpenOutcome::Rejected(error)),
            Some(proto::server_frame::Payload::Closed(closed)) => Ok(OpenOutcome::Closed(closed)),
            other => Err(Status::data_loss(format!(
                "unexpected initial realtime server frame: {other:?}"
            ))),
        }
    }
}

struct ExpectedOpen {
    session_id: String,
    protocol_version: u32,
    model_id: String,
    dp_rank: Option<u32>,
    input_format: Option<proto::AudioFormat>,
}

impl ExpectedOpen {
    fn from_request(open: &proto::OpenSession) -> Self {
        Self {
            session_id: open.session_id.clone(),
            protocol_version: open.protocol_version,
            model_id: open.model_id.clone(),
            dp_rank: open.dp_rank,
            input_format: open.input_format,
        }
    }

    fn validate_ack(&self, ack: &proto::OpenAck) -> Result<(), String> {
        validate_session_id(&ack.session_id).map_err(str::to_string)?;
        if ack.session_id != self.session_id {
            return Err(format!(
                "session_id mismatch: expected {:?}, got {:?}",
                self.session_id, ack.session_id
            ));
        }
        if ack.protocol_version == 0 || ack.protocol_version != self.protocol_version {
            return Err(format!(
                "protocol_version mismatch: expected {}, got {}",
                self.protocol_version, ack.protocol_version
            ));
        }
        if ack.model_id.trim().is_empty()
            || (!self.model_id.is_empty() && ack.model_id != self.model_id)
        {
            return Err(format!(
                "model_id mismatch: expected {:?}, got {:?}",
                self.model_id, ack.model_id
            ));
        }
        if ack.engine.trim().is_empty() {
            return Err("engine must be non-empty".to_string());
        }
        if let Some(requested_rank) = self.dp_rank {
            if ack.dp_rank != requested_rank {
                return Err(format!(
                    "dp_rank mismatch: expected {requested_rank}, got {}",
                    ack.dp_rank
                ));
            }
        }
        let accepted = ack
            .accepted_input_format
            .as_ref()
            .ok_or_else(|| "missing accepted_input_format".to_string())
            .and_then(format_to_worker)?;
        if let Some(requested_fmt) = &self.input_format {
            if format_to_worker(requested_fmt).ok() != Some(accepted) {
                return Err("accepted_input_format does not match requested format".to_string());
            }
        }
        if ack.initial_generation != 1 {
            return Err(format!(
                "initial_generation must be 1, got {}",
                ack.initial_generation
            ));
        }
        let limits = ack
            .limits
            .as_ref()
            .ok_or_else(|| "missing limits".to_string())
            .map(limits_to_worker)?;
        limits.validate().map_err(str::to_string)?;
        if ack.max_sessions == 0
            || ack.active_sessions == 0
            || ack.active_sessions > ack.max_sessions
        {
            return Err(format!(
                "invalid session counts: active_sessions={}, max_sessions={}",
                ack.active_sessions, ack.max_sessions
            ));
        }
        Ok(())
    }
}

/// Result of [`RealtimeClient::open_session`].
#[derive(Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "Opened is the common returned outcome and is immediately unpacked into ack and session"
)]
pub enum OpenOutcome {
    Opened {
        ack: proto::OpenAck,
        session: RealtimeSession,
    },
    Rejected(proto::SessionError),
    Closed(proto::SessionClosed),
}

/// Sequence-checked bidirectional realtime session after `OpenAck`.
#[derive(Debug)]
pub struct RealtimeSession {
    pub sender: RealtimeSessionSender,
    pub receiver: RealtimeSessionReceiver,
}

impl RealtimeSession {
    #[must_use]
    pub fn split(self) -> (RealtimeSessionSender, RealtimeSessionReceiver) {
        (self.sender, self.receiver)
    }
}

/// Outbound half of a realtime session; stamps contiguous `seq` values starting at 1 (+1/frame).
#[derive(Debug)]
pub struct RealtimeSessionSender {
    tx: mpsc::Sender<proto::ClientFrame>,
    next_seq: u64,
}

impl RealtimeSessionSender {
    async fn send(&mut self, payload: proto::client_frame::Payload) -> Result<u64, Status> {
        let seq = self.next_seq;
        self.tx
            .send(proto::ClientFrame {
                seq,
                payload: Some(payload),
            })
            .await
            .map_err(|_| Status::cancelled("realtime outbound stream is closed"))?;
        self.next_seq = self
            .next_seq
            .checked_add(1)
            .ok_or_else(|| Status::out_of_range("client sequence counter overflow"))?;
        Ok(seq)
    }

    pub async fn append(
        &mut self,
        utterance_generation: u64,
        pcm: Bytes,
        sample_offset: u64,
    ) -> Result<u64, Status> {
        self.send(proto::client_frame::Payload::Append(proto::AudioAppend {
            utterance_generation,
            pcm,
            sample_offset,
        }))
        .await
    }

    pub async fn commit(
        &mut self,
        utterance_generation: u64,
        item_id: impl Into<String>,
        total_samples: u64,
    ) -> Result<u64, Status> {
        self.send(proto::client_frame::Payload::Commit(
            proto::CommitUtterance {
                utterance_generation,
                item_id: item_id.into(),
                total_samples,
            },
        ))
        .await
    }

    pub async fn clear(&mut self, utterance_generation: u64) -> Result<u64, Status> {
        self.send(proto::client_frame::Payload::Clear(proto::ClearUtterance {
            utterance_generation,
        }))
        .await
    }

    pub async fn cancel(
        &mut self,
        utterance_generation: u64,
        reason: impl Into<String>,
    ) -> Result<u64, Status> {
        self.send(proto::client_frame::Payload::Cancel(
            proto::CancelUtterance {
                utterance_generation,
                reason: reason.into(),
            },
        ))
        .await
    }

    pub async fn close(
        &mut self,
        reason: proto::CloseReason,
        message: impl Into<String>,
    ) -> Result<u64, Status> {
        self.send(proto::client_frame::Payload::Close(proto::CloseSession {
            reason: reason as i32,
            message: message.into(),
        }))
        .await
    }

    /// Close the outbound stream (client half-close) while letting the receiver drain remaining
    /// server frames.
    pub fn half_close(self) {
        drop(self.tx);
    }
}

/// Inbound half of a realtime session; enforces contiguous server `seq` values starting at 1
/// (+1 per frame) and stays failed after the first stream or sequence error.
#[derive(Debug)]
pub struct RealtimeSessionReceiver {
    stream: Streaming<proto::ServerFrame>,
    expected_seq: u64,
    terminal_error: Option<Status>,
}

impl RealtimeSessionReceiver {
    pub async fn next_frame(&mut self) -> Result<Option<proto::ServerFrame>, Status> {
        if let Some(error) = &self.terminal_error {
            return Err(error.clone());
        }
        let frame = match self.stream.message().await {
            Ok(Some(frame)) => frame,
            Ok(None) => return Ok(None),
            Err(error) => {
                self.terminal_error = Some(error.clone());
                return Err(error);
            }
        };
        if frame.seq != self.expected_seq {
            let error = Status::data_loss(format!(
                "realtime server sequence mismatch: expected {}, got {}",
                self.expected_seq, frame.seq
            ));
            self.terminal_error = Some(error.clone());
            return Err(error);
        }
        match self.expected_seq.checked_add(1) {
            Some(next) => self.expected_seq = next,
            None => {
                let error = Status::out_of_range("server sequence counter overflow");
                self.terminal_error = Some(error.clone());
                return Err(error);
            }
        }
        Ok(Some(frame))
    }

    /// Read the next frame, silently dropping late `Partial`/`Final`/`Committed` events whose
    /// `utterance_generation` is strictly below `min_generation` (for example after `Clear`).
    pub async fn next_active_frame(
        &mut self,
        min_generation: u64,
    ) -> Result<Option<proto::ServerFrame>, Status> {
        while let Some(frame) = self.next_frame().await? {
            if frame_generation(&frame).is_some_and(|gen| gen < min_generation) {
                continue;
            }
            return Ok(Some(frame));
        }
        Ok(None)
    }
}

fn frame_generation(frame: &proto::ServerFrame) -> Option<u64> {
    match frame.payload.as_ref()? {
        proto::server_frame::Payload::Partial(p) => Some(p.utterance_generation),
        proto::server_frame::Payload::Final(f) => Some(f.utterance_generation),
        proto::server_frame::Payload::Committed(c) => Some(c.utterance_generation),
        proto::server_frame::Payload::OpenAck(_)
        | proto::server_frame::Payload::Cleared(_)
        | proto::server_frame::Payload::Error(_)
        | proto::server_frame::Payload::Closed(_) => None,
    }
}

#[cfg(test)]
mod latch_and_cap_tests;

#[cfg(test)]
mod tests {
    use smg_worker::realtime::RealtimeSessionLimits;

    use super::*;

    #[test]
    fn session_id_and_pcm_chunk_validation_enforce_bounds() {
        assert!(validate_session_id("sess-1_ok").is_ok());
        assert!(validate_session_id("").is_err());
        assert!(validate_session_id("bad space").is_err());
        assert!(validate_session_id(&"a".repeat(MAX_SESSION_ID_BYTES + 1)).is_err());

        let fmt = proto::AudioFormat {
            encoding: proto::AudioEncoding::PcmS16le as i32,
            sample_rate_hz: 16_000,
            channels: 1,
        };
        assert_eq!(validate_pcm_chunk(&[0u8; 640], &fmt, 64 * 1024), Ok(320));
        assert!(validate_pcm_chunk(&[], &fmt, 64 * 1024).is_err());
        assert!(validate_pcm_chunk(&[0u8; 3], &fmt, 64 * 1024).is_err());
        assert!(validate_pcm_chunk(&[0u8; 642], &fmt, 640).is_err());
        assert_eq!(samples_to_ms(320, 16_000), 20);
        assert_eq!(samples_to_ms(227_600, 16_000), 14_225);
    }

    #[test]
    fn unsupported_capabilities_map_to_none_and_supported_round_trips() {
        let unsupported = unsupported_capabilities("vllm", "disabled");
        assert_eq!(capabilities_to_worker(&unsupported), Ok(None));

        let pcm16k = RealtimeAudioFormat {
            encoding: RealtimeAudioEncoding::PcmS16le,
            sample_rate_hz: 16_000,
            channels: 1,
        };
        let caps = NativeRealtimeCapabilities {
            protocol_version: PROTOCOL_VERSION,
            min_protocol_version: 1,
            max_protocol_version: 1,
            engine: "sglang".to_string(),
            model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
            model_revision: String::new(),
            operations: vec![RealtimeOperation::Transcription],
            supported_input_formats: vec![pcm16k],
            native_input_format: pcm16k,
            supported_turn_detection: vec![RealtimeTurnDetection::Manual],
            max_sessions: 8,
            data_parallel_size: 2,
            available_dp_ranks: vec![0, 1],
            limits: RealtimeSessionLimits::default(),
            emits_provisional_partials: true,
            supports_language_hint: false,
            supports_prompt_hint: false,
            emits_pre_commit_partials: true,
            segment_duration_ms: Some(2_000),
        };
        let wire = capabilities_from_worker(&caps);
        assert_eq!(capabilities_to_worker(&wire), Ok(Some(caps.clone())));

        // Unknown future enum values are filtered when a known usable entry remains.
        let mut extended = wire.clone();
        extended.operations.push(99);
        extended.supported_input_formats.push(proto::AudioFormat {
            encoding: 99,
            sample_rate_hz: 48_000,
            channels: 1,
        });
        extended.supported_turn_detection.push(99);
        assert_eq!(capabilities_to_worker(&extended), Ok(Some(caps)));

        // Reject when only unknown entries remain.
        let mut no_ops = wire.clone();
        no_ops.operations = vec![99];
        assert!(capabilities_to_worker(&no_ops).is_err());

        let mut no_fmts = wire.clone();
        no_fmts.supported_input_formats = vec![proto::AudioFormat {
            encoding: 99,
            sample_rate_hz: 16_000,
            channels: 1,
        }];
        assert!(capabilities_to_worker(&no_fmts).is_err());

        let mut no_td = wire.clone();
        no_td.supported_turn_detection = vec![99];
        assert!(capabilities_to_worker(&no_td).is_err());

        // Reject explicit UNSPECIFIED (0) entries.
        let mut unspec_op = wire.clone();
        unspec_op.operations.push(0);
        assert!(capabilities_to_worker(&unspec_op).is_err());

        let mut bad = wire;
        bad.backend_kind = proto::RealtimeBackendKind::Unspecified as i32;
        assert!(capabilities_to_worker(&bad).is_err());
    }

    #[test]
    fn open_ack_validation_rejects_default_and_mismatched_fields() {
        let fmt = proto::AudioFormat {
            encoding: proto::AudioEncoding::PcmS16le as i32,
            sample_rate_hz: 16_000,
            channels: 1,
        };
        let open = proto::OpenSession {
            session_id: "sess-1".to_string(),
            protocol_version: PROTOCOL_VERSION,
            model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
            operation: proto::RealtimeOperation::Transcription as i32,
            input_format: Some(fmt),
            turn_detection: proto::TurnDetectionMode::Manual as i32,
            dp_rank: Some(1),
            language: None,
            prompt: None,
            include_provisional_partials: false,
        };
        let expected = ExpectedOpen::from_request(&open);
        assert!(expected.validate_ack(&proto::OpenAck::default()).is_err());

        let valid = proto::OpenAck {
            session_id: "sess-1".to_string(),
            protocol_version: PROTOCOL_VERSION,
            model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
            model_revision: "rev".to_string(),
            engine: "vllm".to_string(),
            dp_rank: 1,
            accepted_input_format: Some(fmt),
            initial_generation: 1,
            limits: Some(proto::SessionLimits {
                max_frame_bytes: 64 * 1024,
                max_audio_chunk_bytes: 16 * 1024,
                max_buffered_bytes: 1024 * 1024,
                max_buffered_audio_ms: 10_000,
                max_utterance_duration_ms: 0,
                setup_timeout_ms: 5_000,
                idle_timeout_ms: 30_000,
                max_context_tokens: 0,
            }),
            active_sessions: 1,
            max_sessions: 4,
        };
        assert!(expected.validate_ack(&valid).is_ok());

        let mut bad = valid.clone();
        bad.session_id = "other".to_string();
        assert!(expected.validate_ack(&bad).is_err());

        let mut bad = valid.clone();
        bad.protocol_version = 2;
        assert!(expected.validate_ack(&bad).is_err());

        let mut bad = valid.clone();
        bad.dp_rank = 0;
        assert!(expected.validate_ack(&bad).is_err());

        let mut bad = valid.clone();
        bad.accepted_input_format = Some(proto::AudioFormat {
            sample_rate_hz: 24_000,
            ..fmt
        });
        assert!(expected.validate_ack(&bad).is_err());

        let mut bad = valid.clone();
        bad.initial_generation = 2;
        assert!(expected.validate_ack(&bad).is_err());

        let mut bad = valid.clone();
        bad.limits = None;
        assert!(expected.validate_ack(&bad).is_err());

        let mut bad = valid;
        bad.active_sessions = 5;
        assert!(expected.validate_ack(&bad).is_err());
    }
}
