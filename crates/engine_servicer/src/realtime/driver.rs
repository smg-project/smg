//! Engine-neutral bounded session driver for `smg.grpc.realtime.v1.RealtimeService`.
//!
//! Inbound `ClientFrame`s run strictly in wire order: `append_audio` and `commit_utterance` are
//! synchronous non-blocking handoffs, while `clear_utterance`, `cancel_utterance`, and `close` are
//! bounded by `backend_close_timeout`. When outbound is full, backend event reads pause while
//! disconnect, shutdown, sideband `audio_credits`, and inbound controls stay responsive.

use std::{
    collections::{BTreeMap, VecDeque},
    future::Future,
    sync::Arc,
    time::Duration,
};

use engine_zmq_client::LoadSignal;
use futures::{Stream, StreamExt};
use prost::Message as _;
use smg_grpc_client::{
    realtime::{
        capabilities_from_worker, pcm_frame_bytes, samples_to_ms, validate_item_id,
        validate_pcm_chunk, validate_session_id, NativeRealtimeCapabilities, RealtimeAudioEncoding,
        RealtimeAudioFormat, RealtimeOperation, RealtimeSessionLimits, RealtimeTurnDetection,
        MAX_DECODING_MESSAGE_BYTES,
    },
    realtime_proto::{
        client_frame,
        realtime_service_server::{RealtimeService, RealtimeServiceServer},
        server_frame, AudioAppend, AudioEncoding, AudioFormat as ProtoAudioFormat, ClientFrame,
        CloseReason, CommitUtterance, ErrorCode, GetCapabilitiesRequest, GetCapabilitiesResponse,
        OpenAck, OpenSession, PartialKind, RealtimeOperation as ProtoOperation, SessionClosed,
        SessionError, SessionLimits, TranscriptFinal, TranscriptPartial, TurnDetectionMode,
        UtteranceCleared, UtteranceCommitted,
    },
};
use tokio::{
    sync::{
        mpsc::{self, error::TryRecvError},
        oneshot, watch,
    },
    time::Instant,
};
use tonic::{Request, Response, Status, Streaming};
use tracing::{debug, warn};

use crate::{
    metrics::{
        Identity, RealtimeCloseLabel, RealtimeRejectReason, RealtimeUtteranceOutcome,
        ServicerMetrics,
    },
    realtime::{
        accounting::{AudioReservation, ProcessingGuard, RealtimeAccounting, SlotGuard},
        backend::{
            RealtimeAudioChunk, RealtimeAudioCredits, RealtimeBackendError, RealtimeBackendEvent,
            RealtimeCommitRequest, RealtimeEventSender, RealtimeFinalEvent, RealtimeOffload,
            RealtimeOpenRequest, RealtimePartialEvent, RealtimeSessionBackend,
            RealtimeSessionHandle,
        },
        outbound::{OutboundQueue, PushOutcome, RealtimeSessionStream},
    },
    requests::{CancelReason, RequestRegistry, SessionRegisterError, SessionRegistration},
    servicer::WireState,
    trace_context, ServicerError,
};

const DEFAULT_OUTBOUND_CAPACITY: usize = 32;
const DEFAULT_OUTBOUND_CONTROL_CAPACITY: usize = 16;
const DEFAULT_BACKEND_EVENT_CAPACITY: usize = 64;
const DEFAULT_MAX_PENDING_COMMITS: usize = 8;
const DEFAULT_RETRY_AFTER_MS: u32 = 500;
const DEFAULT_CLOSE_FLUSH_TIMEOUT: Duration = Duration::from_millis(50);
const DEFAULT_BACKEND_CLOSE_TIMEOUT: Duration = Duration::from_millis(100);
const DECODING_HEADROOM_BYTES: usize = 64 * 1024;

pub(crate) type ReadinessCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// Runtime bounds for [`RealtimeDriver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RealtimeDriverConfig {
    /// Bounded per-session outbound gRPC response queue depth (`>= 1`).
    pub outbound_capacity: usize,
    /// Bounded overflow depth for control frames while `outbound_capacity` is full (`>= 2`).
    pub outbound_control_capacity: usize,
    /// Bounded channel depth for backend-to-driver asynchronous events (`>= 1`).
    pub backend_event_capacity: usize,
    /// Maximum committed utterances queued behind the single in-flight commit (`>= 1`).
    pub max_pending_commits: usize,
    /// Worker-wide aggregate cap on queued PCM bytes (`None` = `max_buffered_bytes * max_sessions`).
    pub max_aggregate_buffered_bytes: Option<u64>,
    /// Maximum concurrent blocking preprocessing tasks via [`RealtimeOffload`] (`0` = uncapped).
    pub max_concurrent_preprocess: usize,
    /// `retry_after_ms` returned on retryable pre-open admission refusals.
    pub retry_after_ms: u32,
    /// Maximum wait to flush terminal frames (`SessionClosed`) when outbound is full.
    pub close_flush_timeout: Duration,
    /// Hard timeout for `clear_utterance`, `cancel_utterance` (including half-close), and `close`.
    pub backend_close_timeout: Duration,
}

impl Default for RealtimeDriverConfig {
    fn default() -> Self {
        Self {
            outbound_capacity: DEFAULT_OUTBOUND_CAPACITY,
            outbound_control_capacity: DEFAULT_OUTBOUND_CONTROL_CAPACITY,
            backend_event_capacity: DEFAULT_BACKEND_EVENT_CAPACITY,
            max_pending_commits: DEFAULT_MAX_PENDING_COMMITS,
            max_aggregate_buffered_bytes: None,
            max_concurrent_preprocess: 0,
            retry_after_ms: DEFAULT_RETRY_AFTER_MS,
            close_flush_timeout: DEFAULT_CLOSE_FLUSH_TIMEOUT,
            backend_close_timeout: DEFAULT_BACKEND_CLOSE_TIMEOUT,
        }
    }
}

impl RealtimeDriverConfig {
    fn validate(&self) -> Result<(), ServicerError> {
        let invalid = |msg: &str| ServicerError::InvalidConfig(msg.to_string());
        if self.outbound_capacity == 0 {
            return Err(invalid("realtime outbound_capacity must be positive"));
        }
        if self.outbound_control_capacity < 2 {
            return Err(invalid(
                "realtime outbound_control_capacity must be at least 2",
            ));
        }
        if self.backend_event_capacity == 0 {
            return Err(invalid("realtime backend_event_capacity must be positive"));
        }
        if self.max_pending_commits == 0 {
            return Err(invalid("realtime max_pending_commits must be positive"));
        }
        if self.max_aggregate_buffered_bytes == Some(0) {
            return Err(invalid(
                "realtime max_aggregate_buffered_bytes must be positive",
            ));
        }
        Ok(())
    }
}

/// Bundle pairing a [`RealtimeSessionBackend`] with its [`RealtimeDriverConfig`].
#[derive(Clone)]
pub struct RealtimeMount {
    pub backend: Arc<dyn RealtimeSessionBackend>,
    pub config: RealtimeDriverConfig,
}

impl std::fmt::Debug for RealtimeMount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealtimeMount")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl RealtimeMount {
    #[must_use]
    pub fn new(backend: Arc<dyn RealtimeSessionBackend>) -> Self {
        Self {
            backend,
            config: RealtimeDriverConfig::default(),
        }
    }

    #[must_use]
    pub fn with_config(mut self, config: RealtimeDriverConfig) -> Self {
        self.config = config;
        self
    }
}

struct DriverInner {
    backend: Arc<dyn RealtimeSessionBackend>,
    capabilities: NativeRealtimeCapabilities,
    config: RealtimeDriverConfig,
    accounting: RealtimeAccounting,
    registry: Arc<RequestRegistry>,
    metrics: Arc<ServicerMetrics>,
    readiness: ReadinessCheck,
    offload: RealtimeOffload,
}

/// Bounded, engine-neutral `RealtimeService` gRPC server backed by [`RealtimeSessionBackend`].
#[derive(Clone)]
pub struct RealtimeDriver {
    inner: Arc<DriverInner>,
}

impl std::fmt::Debug for RealtimeDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealtimeDriver")
            .field("engine", &self.inner.capabilities.engine)
            .field("model_id", &self.inner.capabilities.model_id)
            .field("config", &self.inner.config)
            .finish()
    }
}

impl RealtimeDriver {
    /// Build a standalone driver with its own registry, load signal, and no Prometheus listener.
    pub fn new(
        backend: Arc<dyn RealtimeSessionBackend>,
        config: RealtimeDriverConfig,
    ) -> Result<Self, ServicerError> {
        let capabilities = backend.capabilities();
        capabilities.validate().map_err(|reason| {
            ServicerError::InvalidConfig(format!("invalid realtime capabilities: {reason}"))
        })?;
        let metrics = ServicerMetrics::new(
            &Identity {
                model: capabilities.model_id.clone(),
                wire: "realtime",
                ranks: usize::try_from(capabilities.data_parallel_size)
                    .unwrap_or(1)
                    .max(1),
                max_model_len: capabilities.limits.max_context_tokens,
                matches_string_stops: false,
                processes_media: false,
                reports_cache_hits: false,
                serves_realtime: false,
            },
            false,
        )?;
        Self::with_parts(
            backend,
            config,
            Arc::new(RequestRegistry::default()),
            metrics,
            LoadSignal::default(),
            Arc::new(|| true),
        )
    }

    pub(crate) fn for_state<S: WireState>(
        state: &Arc<S>,
        mount: Option<RealtimeMount>,
    ) -> Result<Option<Self>, ServicerError> {
        let Some(mount) = mount else {
            return Ok(None);
        };
        let weak = Arc::downgrade(state);
        let readiness: ReadinessCheck = Arc::new(move || {
            weak.upgrade()
                .is_some_and(|state| state.shared().is_serving())
        });
        let shared = state.shared();
        let driver = Self::with_parts(
            mount.backend,
            mount.config,
            Arc::clone(&shared.registry),
            Arc::clone(&shared.metrics),
            shared.engine.load_signal.clone(),
            readiness,
        )?;
        shared.set_realtime(driver.accounting().clone());
        Ok(Some(driver))
    }

    pub(crate) fn with_parts(
        backend: Arc<dyn RealtimeSessionBackend>,
        config: RealtimeDriverConfig,
        registry: Arc<RequestRegistry>,
        metrics: Arc<ServicerMetrics>,
        load_signal: LoadSignal,
        readiness: ReadinessCheck,
    ) -> Result<Self, ServicerError> {
        config.validate()?;
        let capabilities = backend.capabilities();
        capabilities.validate().map_err(|reason| {
            ServicerError::InvalidConfig(format!("invalid realtime capabilities: {reason}"))
        })?;
        let max_aggregate = config.max_aggregate_buffered_bytes.unwrap_or_else(|| {
            capabilities
                .limits
                .max_buffered_bytes
                .saturating_mul(u64::from(capabilities.max_sessions))
        });
        let accounting =
            RealtimeAccounting::new(capabilities.max_sessions, max_aggregate, load_signal);
        let offload = RealtimeOffload::new(config.max_concurrent_preprocess, Arc::clone(&metrics));
        Ok(Self {
            inner: Arc::new(DriverInner {
                backend,
                capabilities,
                config,
                accounting,
                registry,
                metrics,
                readiness,
                offload,
            }),
        })
    }

    /// Lock-free accounting view for this driver.
    #[must_use]
    pub fn accounting(&self) -> &RealtimeAccounting {
        &self.inner.accounting
    }

    /// Wrap this driver in a tonic [`RealtimeServiceServer`] with headroom above `max_frame_bytes`
    /// so oversized frames return a structured `FRAME_TOO_LARGE` error instead of a transport reset.
    #[must_use]
    pub fn into_server(self) -> RealtimeServiceServer<Self> {
        let max_frame = usize::try_from(self.inner.capabilities.limits.max_frame_bytes)
            .unwrap_or(MAX_DECODING_MESSAGE_BYTES);
        let decode_limit = max_frame
            .saturating_add(DECODING_HEADROOM_BYTES)
            .max(MAX_DECODING_MESSAGE_BYTES);
        RealtimeServiceServer::new(self)
            .max_decoding_message_size(decode_limit)
            .max_encoding_message_size(decode_limit)
    }

    pub(crate) fn is_ready_now(&self) -> bool {
        self.inner.registry.is_accepting()
            && !self.inner.registry.is_warming()
            && (self.inner.readiness)()
            && self.inner.backend.is_ready()
    }

    pub(crate) fn start_session_stream<S>(
        &self,
        inbound: S,
        trace_headers: Option<BTreeMap<String, String>>,
    ) -> RealtimeSessionStream
    where
        S: Stream<Item = Result<ClientFrame, Status>> + Send + Unpin + 'static,
    {
        self.spawn_session(inbound, trace_headers, 1)
    }

    #[cfg(test)]
    pub(crate) fn start_session_stream_at_gen<S>(
        &self,
        inbound: S,
        initial_generation: u64,
    ) -> RealtimeSessionStream
    where
        S: Stream<Item = Result<ClientFrame, Status>> + Send + Unpin + 'static,
    {
        self.spawn_session(inbound, None, initial_generation)
    }

    fn spawn_session<S>(
        &self,
        inbound: S,
        trace_headers: Option<BTreeMap<String, String>>,
        initial_generation: u64,
    ) -> RealtimeSessionStream
    where
        S: Stream<Item = Result<ClientFrame, Status>> + Send + Unpin + 'static,
    {
        let (out, stream, disconnect_rx) = OutboundQueue::pair(
            self.inner.config.outbound_capacity,
            self.inner.config.outbound_control_capacity,
            failed_error_cap(&self.inner.config).saturating_add(1),
        );
        // Subscribe before spawning so a `cancel_all()` before the first poll is not missed.
        let shutdown_watch = self.inner.registry.shutdown_receiver();
        let inner = Arc::clone(&self.inner);
        #[expect(
            clippy::disallowed_methods,
            reason = "session task exits on RequestRegistry shutdown, disconnect_rx drop, timeout, or stream end; RAII guards release every slot and byte on drop"
        )]
        tokio::spawn(run_session(
            inner,
            inbound,
            out,
            disconnect_rx,
            shutdown_watch,
            trace_headers,
            initial_generation,
        ));
        stream
    }
}

#[tonic::async_trait]
impl RealtimeService for RealtimeDriver {
    type SessionStream = RealtimeSessionStream;

    async fn get_capabilities(
        &self,
        _request: Request<GetCapabilitiesRequest>,
    ) -> Result<Response<GetCapabilitiesResponse>, Status> {
        let mut response = capabilities_from_worker(&self.inner.capabilities);
        response.ready = self.is_ready_now();
        Ok(Response::new(response))
    }

    async fn session(
        &self,
        request: Request<Streaming<ClientFrame>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        let trace_headers = trace_context::trace_headers(request.metadata());
        Ok(Response::new(
            self.start_session_stream(request.into_inner(), trace_headers),
        ))
    }
}

struct UncommittedAudio {
    samples: u64,
    partial_seq: u64,
    has_appended: bool,
    buffered: AudioReservation,
}

impl UncommittedAudio {
    fn new(accounting: &RealtimeAccounting) -> Self {
        Self {
            samples: 0,
            partial_seq: 0,
            has_appended: false,
            buffered: accounting.empty_audio_reservation(),
        }
    }

    fn reset(&mut self) -> u64 {
        let discarded = self.samples;
        self.samples = 0;
        self.partial_seq = 0;
        self.has_appended = false;
        self.buffered.release_all();
        discarded
    }
}

struct PendingCommit {
    generation: u64,
    item_id: String,
    samples: u64,
    duration_ms: u32,
    committed_at: Instant,
    partial_seq: u64,
    buffered: AudioReservation,
}

enum StashedEvent {
    Partial(RealtimePartialEvent),
    Final(RealtimeFinalEvent),
    /// Non-fatal notification received for uncommitted `active_gen` or with no generation.
    AdvisoryError(RealtimeBackendError),
    /// Non-fatal failure received for the currently `in_flight` utterance.
    InFlightError(RealtimeBackendError),
}

struct InFlightUtterance {
    generation: u64,
    item_id: String,
    samples: u64,
    duration_ms: u32,
    committed_at: Instant,
    partial_seq: u64,
    buffered: AudioReservation,
    _processing: ProcessingGuard,
}

struct SeqTracker {
    expected: Option<u64>,
}

impl SeqTracker {
    fn new() -> Self {
        Self { expected: Some(1) }
    }

    fn check_and_advance(&mut self, seq: u64) -> Result<(), String> {
        let Some(expected) = self.expected else {
            return Err("client sequence counter overflow".to_string());
        };
        if seq != expected {
            return Err(format!("expected seq {expected}, got {seq}"));
        }
        self.expected = expected.checked_add(1);
        Ok(())
    }
}

struct PreOpen {
    inner: Arc<DriverInner>,
    out: OutboundQueue,
    disconnect_rx: oneshot::Receiver<()>,
}

impl PreOpen {
    async fn reject(
        &mut self,
        code: ErrorCode,
        message: impl Into<String>,
        retryable: bool,
        retry_after_ms: Option<u32>,
    ) {
        let message = message.into();
        let reason = close_reason_for_error(code);
        self.inner
            .metrics
            .realtime_session_rejected(reject_reason(code));
        self.out.queue_terminal_payloads(
            &[
                server_frame::Payload::Error(SessionError {
                    code: code as i32,
                    message: message.clone(),
                    fatal: true,
                    retryable,
                    retry_after_ms: retryable
                        .then_some(retry_after_ms.unwrap_or(self.inner.config.retry_after_ms)),
                    utterance_generation: None,
                    engine_request_id: String::new(),
                }),
                server_frame::Payload::Closed(SessionClosed {
                    reason: reason as i32,
                    message,
                    last_completed_generation: None,
                }),
            ],
            true,
        );
        self.out
            .flush_terminal(
                &mut self.disconnect_rx,
                None,
                self.inner.config.close_flush_timeout,
            )
            .await;
    }

    async fn close(&mut self, reason: CloseReason, message: impl Into<String>) {
        self.out.queue_terminal_payloads(
            &[server_frame::Payload::Closed(SessionClosed {
                reason: reason as i32,
                message: message.into(),
                last_completed_generation: None,
            })],
            true,
        );
        self.out
            .flush_terminal(
                &mut self.disconnect_rx,
                None,
                self.inner.config.close_flush_timeout,
            )
            .await;
        self.inner
            .metrics
            .realtime_session_closed(close_label(reason), None);
    }

    fn record_disconnect(&self) {
        self.inner
            .metrics
            .realtime_session_closed(RealtimeCloseLabel::ClientDisconnected, None);
    }
}

async fn run_session<S>(
    inner: Arc<DriverInner>,
    mut inbound: S,
    out: OutboundQueue,
    disconnect_rx: oneshot::Receiver<()>,
    mut shutdown_watch: watch::Receiver<u64>,
    trace_headers: Option<BTreeMap<String, String>>,
    initial_generation: u64,
) where
    S: Stream<Item = Result<ClientFrame, Status>> + Send + Unpin + 'static,
{
    let pending_guard = inner.accounting.enter_pending_open();
    let limits = inner.capabilities.limits;
    let max_frame_bytes = usize::try_from(limits.max_frame_bytes).unwrap_or(usize::MAX);
    let setup_deadline = (limits.setup_timeout_ms > 0)
        .then(|| Instant::now() + Duration::from_millis(u64::from(limits.setup_timeout_ms)));
    let mut seq = SeqTracker::new();
    let mut pre = PreOpen {
        inner,
        out,
        disconnect_rx,
    };

    if pre.inner.registry.is_shutting_down() || shutdown_watch.has_changed().unwrap_or(false) {
        pre.close(CloseReason::ServerShutdown, "servicer shutting down")
            .await;
        return;
    }

    let open = loop {
        tokio::select! {
            biased;
            _ = &mut pre.disconnect_rx => {
                pre.record_disconnect();
                return;
            }
            changed = shutdown_watch.changed() => if changed.is_ok() {
                pre.close(CloseReason::ServerShutdown, "servicer shutting down").await;
                return;
            },
            () = sleep_until_opt(setup_deadline) => {
                pre.close(CloseReason::SetupTimeout, "setup timeout waiting for OpenSession").await;
                return;
            }
            item = inbound.next() => match item {
                Some(Ok(frame)) => {
                    if frame.encoded_len() > max_frame_bytes {
                        pre.reject(
                            ErrorCode::FrameTooLarge,
                            format!("frame encoded size exceeds max_frame_bytes ({max_frame_bytes})"),
                            false,
                            None,
                        ).await;
                        return;
                    }
                    if let Err(msg) = seq.check_and_advance(frame.seq) {
                        pre.reject(ErrorCode::ProtocolViolation, msg, false, None).await;
                        return;
                    }
                    match frame.payload {
                        Some(client_frame::Payload::Open(open)) => break open,
                        Some(client_frame::Payload::Close(close)) => {
                            pre.close(CloseReason::ClientRequested, close.message).await;
                            return;
                        }
                        Some(_) => {
                            pre.reject(ErrorCode::NotOpen, "first frame must be OpenSession", false, None).await;
                            return;
                        }
                        None => {
                            pre.reject(ErrorCode::InvalidFrame, "missing ClientFrame payload", false, None).await;
                            return;
                        }
                    }
                }
                Some(Err(status)) => {
                    debug!(code = ?status.code(), "realtime inbound stream failed before OpenSession");
                    pre.out.queue_terminal_status(status);
                    pre.out.flush_terminal(&mut pre.disconnect_rx, None, pre.inner.config.close_flush_timeout).await;
                    pre.record_disconnect();
                    return;
                }
                None => {
                    pre.close(CloseReason::ClientHalfClose, "client half-closed before OpenSession").await;
                    return;
                }
            }
        }
    };

    let (validated, proto_fmt, frame_bytes) = match validate_open(&pre.inner.capabilities, open) {
        Ok(ok) => ok,
        Err((code, msg)) => {
            pre.reject(code, msg, false, None).await;
            return;
        }
    };

    let retry_after = Some(pre.inner.config.retry_after_ms);
    if !pre.inner.registry.is_accepting() {
        pre.reject(
            ErrorCode::Draining,
            "servicer is draining",
            true,
            retry_after,
        )
        .await;
        return;
    }
    if pre.inner.registry.is_warming() {
        pre.reject(
            ErrorCode::WarmingUp,
            "servicer is warming up",
            true,
            retry_after,
        )
        .await;
        return;
    }
    if !(pre.inner.readiness)() || !pre.inner.backend.is_ready() {
        pre.reject(
            ErrorCode::NotReady,
            "worker realtime service is not ready",
            true,
            retry_after,
        )
        .await;
        return;
    }

    let (registration, mut cancel_rx): (SessionRegistration, oneshot::Receiver<CancelReason>) =
        match pre.inner.registry.register_session(&validated.session_id) {
            Ok(pair) => pair,
            Err(err) => {
                let (code, msg, retryable) = match err {
                    SessionRegisterError::Draining => {
                        (ErrorCode::Draining, "servicer is draining", true)
                    }
                    SessionRegisterError::WarmingUp => {
                        (ErrorCode::WarmingUp, "servicer is warming up", true)
                    }
                    SessionRegisterError::Duplicate => (
                        ErrorCode::DuplicateOpen,
                        "session_id is already active",
                        false,
                    ),
                    SessionRegisterError::Poisoned => {
                        (ErrorCode::Internal, "request registry is poisoned", false)
                    }
                };
                pre.reject(
                    code,
                    msg,
                    retryable,
                    retryable.then_some(pre.inner.config.retry_after_ms),
                )
                .await;
                return;
            }
        };

    if pre.inner.registry.is_shutting_down() || shutdown_watch.has_changed().unwrap_or(false) {
        pre.close(CloseReason::ServerShutdown, "servicer shutting down")
            .await;
        return;
    }

    let Some(slot_guard) = pre.inner.accounting.try_acquire_slot() else {
        pre.reject(
            ErrorCode::CapacityExhausted,
            "realtime session slot capacity exhausted",
            true,
            retry_after,
        )
        .await;
        return;
    };

    let (event_tx, event_rx, events_alive_rx) =
        RealtimeEventSender::channel(pre.inner.config.backend_event_capacity);
    let audio_credits =
        RealtimeAudioCredits::new(pre.inner.config.max_pending_commits.saturating_add(4));
    let open_request = RealtimeOpenRequest {
        session_id: validated.session_id.clone(),
        protocol_version: validated.protocol_version,
        model_id: validated.model_id.clone(),
        operation: validated.operation,
        input_format: validated.input_format,
        turn_detection: validated.turn_detection,
        dp_rank: validated.dp_rank,
        language: validated.language,
        prompt: validated.prompt,
        include_provisional_partials: validated.include_provisional_partials,
        trace_headers,
        limits,
        offload: pre.inner.offload.clone(),
        audio_credits: audio_credits.clone(),
    };

    enum OpenWait {
        Disconnect,
        Shutdown,
        Timeout,
        Opened(Arc<dyn RealtimeSessionHandle>),
        Rejected(RealtimeBackendError),
    }
    let open_wait = {
        let backend = Arc::clone(&pre.inner.backend);
        let open_fut = backend.open_session(open_request, event_tx);
        tokio::pin!(open_fut);
        tokio::select! {
            biased;
            _ = &mut pre.disconnect_rx => OpenWait::Disconnect,
            _ = &mut cancel_rx => OpenWait::Shutdown,
            () = sleep_until_opt(setup_deadline) => OpenWait::Timeout,
            result = &mut open_fut => match result {
                Ok(handle) => OpenWait::Opened(handle),
                Err(error) => OpenWait::Rejected(error),
            }
        }
    };
    let handle = match open_wait {
        OpenWait::Disconnect => {
            pre.record_disconnect();
            return;
        }
        OpenWait::Shutdown => {
            pre.close(CloseReason::ServerShutdown, "servicer shutting down")
                .await;
            return;
        }
        OpenWait::Timeout => {
            pre.close(
                CloseReason::SetupTimeout,
                "setup timeout opening realtime backend session",
            )
            .await;
            return;
        }
        OpenWait::Rejected(error) => {
            let after = error
                .retry_after_ms
                .or_else(|| error.retryable.then_some(pre.inner.config.retry_after_ms));
            pre.reject(error.code, error.message, error.retryable, after)
                .await;
            return;
        }
        OpenWait::Opened(handle) => handle,
    };

    if pre.disconnect_rx.try_recv().is_ok() || pre.out.is_tx_closed() {
        close_backend(
            &handle,
            CloseReason::Cancelled,
            pre.inner.config.backend_close_timeout,
        )
        .await;
        pre.record_disconnect();
        return;
    }

    if cancel_rx.try_recv().is_ok() {
        close_backend(
            &handle,
            CloseReason::ServerShutdown,
            pre.inner.config.backend_close_timeout,
        )
        .await;
        pre.close(CloseReason::ServerShutdown, "servicer shutting down")
            .await;
        return;
    }

    drop(pending_guard);
    let opened_at = Instant::now();
    pre.inner.metrics.realtime_session_opened();
    let active_sessions = pre.inner.accounting.snapshot().open_slots.max(1);
    let ack = server_frame::Payload::OpenAck(OpenAck {
        session_id: validated.session_id,
        protocol_version: validated.protocol_version,
        model_id: pre.inner.capabilities.model_id.clone(),
        model_revision: pre.inner.capabilities.model_revision.clone(),
        engine: pre.inner.capabilities.engine.clone(),
        dp_rank: validated.dp_rank,
        accepted_input_format: Some(proto_fmt),
        initial_generation,
        limits: Some(proto_limits(limits)),
        active_sessions,
        max_sessions: pre.inner.capabilities.max_sessions,
    });
    if !matches!(pre.out.push_control(ack), PushOutcome::Ok) {
        close_backend(
            &handle,
            CloseReason::Cancelled,
            pre.inner.config.backend_close_timeout,
        )
        .await;
        pre.inner.metrics.realtime_session_closed(
            RealtimeCloseLabel::ClientDisconnected,
            Some(opened_at.elapsed()),
        );
        return;
    }

    let control_poll_cap = pre.inner.config.backend_event_capacity.max(4);
    let max_stashed_events =
        control_poll_cap.saturating_add(pre.inner.config.backend_event_capacity);
    let uncommitted = UncommittedAudio::new(&pre.inner.accounting);
    let mut active = ActiveSession {
        handle,
        out: pre.out,
        uncommitted,
        in_flight: None,
        pending_commits: VecDeque::new(),
        _slot: slot_guard,
        _registration: registration,
        inner: pre.inner,
        inbound,
        seq,
        disconnect_rx: pre.disconnect_rx,
        cancel_rx,
        proto_fmt,
        frame_bytes,
        limits,
        max_frame_bytes,
        include_provisional: validated.include_provisional_partials,
        opened_at,
        active_gen: initial_generation,
        last_completed: None,
        client_eof: false,
        event_rx,
        events_alive_rx,
        event_rx_closed: false,
        audio_credits,
        stashed_events: VecDeque::new(),
        failed_commit_errors: VecDeque::new(),
        fatal_error: None,
        max_stashed_events,
    };
    active.drive().await;
}

struct ActiveSession<S> {
    // Field order guarantees backend, outbound queue, audio/processing guards drop before slot/id.
    handle: Arc<dyn RealtimeSessionHandle>,
    out: OutboundQueue,
    uncommitted: UncommittedAudio,
    in_flight: Option<InFlightUtterance>,
    pending_commits: VecDeque<PendingCommit>,
    _slot: SlotGuard,
    _registration: SessionRegistration,
    inner: Arc<DriverInner>,
    inbound: S,
    seq: SeqTracker,
    disconnect_rx: oneshot::Receiver<()>,
    cancel_rx: oneshot::Receiver<CancelReason>,
    proto_fmt: ProtoAudioFormat,
    frame_bytes: u64,
    limits: RealtimeSessionLimits,
    max_frame_bytes: usize,
    include_provisional: bool,
    opened_at: Instant,
    active_gen: u64,
    last_completed: Option<u64>,
    client_eof: bool,
    event_rx: mpsc::Receiver<RealtimeBackendEvent>,
    events_alive_rx: mpsc::Receiver<()>,
    event_rx_closed: bool,
    audio_credits: RealtimeAudioCredits,
    stashed_events: VecDeque<StashedEvent>,
    failed_commit_errors: VecDeque<RealtimeBackendError>,
    fatal_error: Option<RealtimeBackendError>,
    max_stashed_events: usize,
}

enum Step {
    Continue,
    Exit,
}

enum AppendReject {
    Fatal {
        code: ErrorCode,
        reason: Option<CloseReason>,
        message: String,
        generation: u64,
    },
    Backend(RealtimeBackendError),
    FatalStashed,
    EventStreamClosed,
    PeerClosed,
}

impl AppendReject {
    fn fatal(code: ErrorCode, message: impl Into<String>, generation: u64) -> Self {
        Self::Fatal {
            code,
            reason: None,
            message: message.into(),
            generation,
        }
    }
}

enum WaitSlot {
    Ready,
    Timeout,
    Exited,
}

enum ControlResult {
    Done(Result<(), RealtimeBackendError>),
    Timeout,
    Exited,
}

impl<S> ActiveSession<S>
where
    S: Stream<Item = Result<ClientFrame, Status>> + Send + Unpin + 'static,
{
    fn has_committed_work(&self) -> bool {
        self.in_flight.is_some() || !self.pending_commits.is_empty()
    }

    fn oldest_live_gen(&self) -> u64 {
        self.in_flight
            .as_ref()
            .map(|flight| flight.generation)
            .or_else(|| self.pending_commits.front().map(|commit| commit.generation))
            .unwrap_or(self.active_gen)
    }

    fn total_session_buffered_bytes(&self, extra_bytes: u64) -> Option<u64> {
        let mut total = self
            .in_flight
            .as_ref()
            .map_or(0, |flight| flight.buffered.bytes());
        for commit in &self.pending_commits {
            total = total.checked_add(commit.buffered.bytes())?;
        }
        total
            .checked_add(self.uncommitted.buffered.bytes())?
            .checked_add(extra_bytes)
    }

    fn next_idle_deadline(&self) -> Option<Instant> {
        (!self.has_committed_work() && !self.client_eof && self.limits.idle_timeout_ms > 0)
            .then(|| Instant::now() + Duration::from_millis(u64::from(self.limits.idle_timeout_ms)))
    }

    async fn handle_push(&mut self, outcome: PushOutcome) -> Step {
        match outcome {
            PushOutcome::Ok => Step::Continue,
            PushOutcome::PeerClosed => {
                self.abort_for_disconnect().await;
                Step::Exit
            }
            PushOutcome::Overflow | PushOutcome::SeqOverflow => {
                self.abort_for_protocol_limit().await;
                Step::Exit
            }
        }
    }

    async fn drive(&mut self) {
        let mut idle_deadline = self.next_idle_deadline();
        loop {
            self.drain_audio_credits();
            let flush = self.out.try_flush_pending();
            if matches!(self.handle_push(flush).await, Step::Exit) {
                return;
            }
            if !self.event_rx_closed && self.event_rx.is_closed() {
                self.drain_ready_backend_events();
            }
            if self.out.is_peer_closed() {
                self.abort_for_disconnect().await;
                return;
            }
            if matches!(self.finish_if_fatal_stashed().await, Step::Exit) {
                return;
            }
            self.try_flush_stashed_to_outbound();
            if self.out.is_peer_closed() {
                self.abort_for_disconnect().await;
                return;
            }
            if matches!(self.finish_if_fatal_stashed().await, Step::Exit) {
                return;
            }
            if self.event_rx_closed {
                self.finish_event_stream_closed().await;
                return;
            }
            if matches!(self.flush_failed_commit_errors(0).await, Step::Exit) {
                return;
            }
            if !self.event_rx_closed && self.event_rx.is_closed() {
                self.drain_ready_backend_events();
                if matches!(self.finish_if_stream_dead().await, Step::Exit) {
                    return;
                }
            }
            if self.in_flight.is_none() && (!self.pending_commits.is_empty() || self.client_eof) {
                if matches!(
                    self.dispatch_next_commit(&mut idle_deadline).await,
                    Step::Exit
                ) {
                    return;
                }
                continue;
            }
            if idle_deadline.is_none() {
                idle_deadline = self.next_idle_deadline();
            }
            let tx_capacity = self.out.tx_capacity();
            let can_accept =
                !self.out.has_pending() && self.out.can_accept_backend_event(tx_capacity);
            let (await_capacity, poll_events) = drive_select_flags(
                self.out.is_peer_closed(),
                self.out.has_pending(),
                !self.stashed_events.is_empty(),
                self.event_rx_closed,
                can_accept,
                tx_capacity,
            );
            let poll_inbound = !self.client_eof;

            tokio::select! {
                biased;
                _ = &mut self.disconnect_rx => {
                    self.abort_for_disconnect().await;
                    return;
                }
                _ = &mut self.cancel_rx => {
                    self.abort_for_shutdown().await;
                    return;
                }
                () = self.audio_credits.notified() => self.drain_audio_credits(),
                _ = self.events_alive_rx.recv(), if !self.event_rx_closed => {
                    self.drain_ready_backend_events();
                    if matches!(self.finish_if_stream_dead().await, Step::Exit) {
                        return;
                    }
                }
                permit = self.out.reserve_owned(), if await_capacity => {
                    if self.out.has_pending() {
                        let outcome = self.out.flush_one_owned(permit);
                        if matches!(self.handle_push(outcome).await, Step::Exit) {
                            return;
                        }
                    } else if permit.is_err() {
                        self.abort_for_disconnect().await;
                        return;
                    }
                }
                item = self.inbound.next(), if poll_inbound => match item {
                    Some(Ok(frame)) => {
                        if matches!(self.handle_client_frame(frame, &mut idle_deadline).await, Step::Exit) {
                            return;
                        }
                    }
                    Some(Err(status)) => {
                        self.abort_for_inbound_status(status).await;
                        return;
                    }
                    None => {
                        if matches!(self.handle_client_eof(&mut idle_deadline).await, Step::Exit) {
                            return;
                        }
                    }
                },
                event = self.event_rx.recv(), if poll_events => match event {
                    Some(event) => {
                        self.ingest_backend_event(event, true);
                        if self.out.is_peer_closed() {
                            self.abort_for_disconnect().await;
                            return;
                        }
                        if matches!(self.finish_if_fatal_stashed().await, Step::Exit) {
                            return;
                        }
                    }
                    None => self.event_rx_closed = true,
                },
                () = sleep_until_opt(idle_deadline), if idle_deadline.is_some() => {
                    self.close_and_finish(CloseReason::IdleTimeout, "session idle timeout", true).await;
                    return;
                }
            }
        }
    }

    async fn handle_client_frame(
        &mut self,
        frame: ClientFrame,
        idle_deadline: &mut Option<Instant>,
    ) -> Step {
        if frame.encoded_len() > self.max_frame_bytes {
            return self
                .fatal(
                    ErrorCode::FrameTooLarge,
                    format!(
                        "frame encoded size exceeds max_frame_bytes ({})",
                        self.max_frame_bytes
                    ),
                    None,
                )
                .await;
        }
        if let Err(msg) = self.seq.check_and_advance(frame.seq) {
            return self.fatal(ErrorCode::ProtocolViolation, msg, None).await;
        }
        let Some(payload) = frame.payload else {
            return self
                .fatal(ErrorCode::InvalidFrame, "missing ClientFrame payload", None)
                .await;
        };
        if !self.has_committed_work() {
            *idle_deadline = self.next_idle_deadline();
        }
        match payload {
            client_frame::Payload::Open(_) => {
                self.fatal(
                    ErrorCode::DuplicateOpen,
                    "duplicate OpenSession on already-open stream",
                    None,
                )
                .await
            }
            client_frame::Payload::Append(append) => self.handle_append(append).await,
            client_frame::Payload::Commit(commit) => {
                self.handle_commit(commit, idle_deadline).await
            }
            client_frame::Payload::Clear(clear) => {
                self.handle_clear(clear.utterance_generation, idle_deadline)
                    .await
            }
            client_frame::Payload::Cancel(cancel) => {
                self.handle_cancel(cancel.utterance_generation, cancel.reason, idle_deadline)
                    .await
            }
            client_frame::Payload::Close(close) => {
                self.close_and_finish(CloseReason::ClientRequested, close.message, true)
                    .await;
                Step::Exit
            }
        }
    }

    async fn handle_append(&mut self, append: AudioAppend) -> Step {
        // Validate and hand off synchronously so unreserved PCM drops before any teardown `.await`.
        match self.try_accept_append(append) {
            Ok(()) => Step::Continue,
            Err(AppendReject::Fatal {
                code,
                reason: Some(reason),
                message,
                generation,
            }) => {
                self.finish_fatal_with_reason(
                    code,
                    reason,
                    message,
                    Some(generation),
                    String::new(),
                )
                .await;
                Step::Exit
            }
            Err(AppendReject::Fatal {
                code,
                reason: None,
                message,
                generation,
            }) => self.fatal(code, message, Some(generation)).await,
            Err(AppendReject::Backend(mut error)) => {
                if error.fatal {
                    return self.handle_post_open_backend_error(error).await;
                }
                let generation = self.active_gen;
                error.utterance_generation = Some(generation);
                self.fail_active_generation(generation, error);
                if matches!(self.finish_if_fatal_stashed().await, Step::Exit) {
                    return Step::Exit;
                }
                self.flush_failed_commit_errors(0).await
            }
            Err(AppendReject::FatalStashed) => self.finish_if_fatal_stashed().await,
            Err(AppendReject::EventStreamClosed) => self.finish_event_stream_closed().await,
            Err(AppendReject::PeerClosed) => {
                self.abort_for_disconnect().await;
                Step::Exit
            }
        }
    }

    fn try_accept_append(&mut self, append: AudioAppend) -> Result<(), AppendReject> {
        let generation = append.utterance_generation;
        if generation != self.active_gen {
            return Err(AppendReject::fatal(
                ErrorCode::StaleGeneration,
                format!("expected generation {}, got {generation}", self.active_gen),
                generation,
            ));
        }
        let samples = match validate_pcm_chunk(
            &append.pcm,
            &self.proto_fmt,
            self.limits.max_audio_chunk_bytes,
        ) {
            Ok(samples) => samples,
            Err(msg) => {
                let code = if append.pcm.len() > self.limits.max_audio_chunk_bytes as usize {
                    ErrorCode::FrameTooLarge
                } else {
                    ErrorCode::InvalidAudioData
                };
                return Err(AppendReject::fatal(code, msg, generation));
            }
        };
        let current_samples = self.uncommitted.samples;
        if append.sample_offset != current_samples {
            return Err(AppendReject::fatal(
                ErrorCode::InvalidAudioData,
                format!(
                    "sample_offset mismatch: expected {current_samples}, got {}",
                    append.sample_offset
                ),
                generation,
            ));
        }
        let Some(new_samples) = current_samples.checked_add(samples) else {
            return Err(AppendReject::fatal(
                ErrorCode::UtteranceTooLong,
                "utterance sample count overflow",
                generation,
            ));
        };
        if self.limits.max_utterance_duration_ms > 0
            && exceeds_duration_ms(
                new_samples,
                self.proto_fmt.sample_rate_hz,
                self.limits.max_utterance_duration_ms,
            )
        {
            return Err(AppendReject::fatal(
                ErrorCode::UtteranceTooLong,
                "utterance exceeds max_utterance_duration_ms",
                generation,
            ));
        }

        // Apply ready AudioConsumed credits and surface backend death before enforcing buffer limits.
        self.drain_ready_backend_events();
        if self.out.is_peer_closed() {
            return Err(AppendReject::PeerClosed);
        }
        if self.fatal_error.is_some() {
            return Err(AppendReject::FatalStashed);
        }
        if self.event_rx_closed {
            return Err(AppendReject::EventStreamClosed);
        }
        if generation != self.active_gen {
            return Err(AppendReject::fatal(
                ErrorCode::StaleGeneration,
                format!("expected generation {}, got {generation}", self.active_gen),
                generation,
            ));
        }

        let chunk_bytes = append.pcm.len() as u64;
        let session_exceeded = self
            .total_session_buffered_bytes(chunk_bytes)
            .is_none_or(|bytes| {
                bytes > self.limits.max_buffered_bytes
                    || exceeds_duration_ms(
                        bytes / self.frame_bytes,
                        self.proto_fmt.sample_rate_hz,
                        self.limits.max_buffered_audio_ms,
                    )
            });
        if session_exceeded {
            return Err(AppendReject::fatal(
                ErrorCode::BufferExceeded,
                "session audio buffer limit exceeded",
                generation,
            ));
        }

        let delta_ms = samples_to_ms(new_samples, self.proto_fmt.sample_rate_hz).saturating_sub(
            samples_to_ms(current_samples, self.proto_fmt.sample_rate_hz),
        );
        if !self.uncommitted.buffered.try_reserve(chunk_bytes, delta_ms) {
            return Err(AppendReject::Fatal {
                code: ErrorCode::BufferExceeded,
                reason: Some(CloseReason::SessionLimitExceeded),
                message: "worker aggregate realtime audio buffer budget exceeded".to_string(),
                generation,
            });
        }

        let chunk = RealtimeAudioChunk {
            utterance_generation: generation,
            pcm: append.pcm,
            sample_offset: append.sample_offset,
            sample_count: samples,
        };
        match self.handle.append_audio(chunk) {
            Ok(()) => {
                self.uncommitted.samples = new_samples;
                self.uncommitted.has_appended = true;
                self.inner.metrics.realtime_audio_bytes(chunk_bytes);
                Ok(())
            }
            Err(error) => {
                self.uncommitted.buffered.release(chunk_bytes, delta_ms);
                Err(AppendReject::Backend(error))
            }
        }
    }

    async fn handle_commit(
        &mut self,
        commit: CommitUtterance,
        idle_deadline: &mut Option<Instant>,
    ) -> Step {
        let generation = commit.utterance_generation;
        if let Err(msg) = validate_item_id(&commit.item_id) {
            return self
                .fatal(ErrorCode::InvalidFrame, msg, Some(generation))
                .await;
        }
        if generation != self.active_gen {
            return self
                .fatal(
                    ErrorCode::StaleGeneration,
                    format!("expected generation {}, got {generation}", self.active_gen),
                    Some(generation),
                )
                .await;
        }
        let samples = self.uncommitted.samples;
        if samples == 0 && commit.total_samples == 0 {
            self.inner
                .metrics
                .realtime_utterance(RealtimeUtteranceOutcome::EmptyCommit, None);
            return self
                .emit_non_fatal(
                    ErrorCode::EmptyCommit,
                    "cannot commit an empty audio buffer",
                    Some(generation),
                    String::new(),
                )
                .await;
        }
        if commit.total_samples != samples {
            return self
                .fatal(
                    ErrorCode::InvalidAudioData,
                    format!(
                        "total_samples mismatch: expected {samples}, got {}",
                        commit.total_samples
                    ),
                    Some(generation),
                )
                .await;
        }
        // Drain prior backend events and flush ready terminals so pre-commit warnings stay
        // advisory and completed/failed turns free their slots before enforcing limits.
        self.drain_ready_backend_events();
        self.try_flush_stashed_to_outbound();
        if matches!(self.finish_if_stream_dead().await, Step::Exit) {
            return Step::Exit;
        }
        if matches!(self.flush_failed_commit_errors(1).await, Step::Exit) {
            return Step::Exit;
        }
        if !self.event_rx_closed && self.event_rx.is_closed() {
            self.drain_ready_backend_events();
            if matches!(self.finish_if_stream_dead().await, Step::Exit) {
                return Step::Exit;
            }
        }
        if generation != self.active_gen {
            return self
                .fatal(
                    ErrorCode::StaleGeneration,
                    format!("expected generation {}, got {generation}", self.active_gen),
                    Some(generation),
                )
                .await;
        }
        if (self.in_flight.is_some()
            && self.pending_commits.len() >= self.inner.config.max_pending_commits)
            || self.failed_commit_errors.len() >= self.inner.config.outbound_control_capacity
        {
            return self
                .emit_non_fatal(
                    ErrorCode::InvalidState,
                    "queued committed utterances limit reached",
                    Some(generation),
                    String::new(),
                )
                .await;
        }
        let Some(next_gen) = generation.checked_add(1) else {
            return self
                .fatal(
                    ErrorCode::ProtocolViolation,
                    "utterance_generation counter overflow",
                    Some(generation),
                )
                .await;
        };

        let duration_ms = samples_to_ms(samples, self.proto_fmt.sample_rate_hz);
        let moved = std::mem::replace(
            &mut self.uncommitted,
            UncommittedAudio::new(&self.inner.accounting),
        );
        self.pending_commits.push_back(PendingCommit {
            generation,
            item_id: commit.item_id.clone(),
            samples,
            duration_ms,
            committed_at: Instant::now(),
            partial_seq: moved.partial_seq,
            buffered: moved.buffered,
        });
        self.active_gen = next_gen;
        *idle_deadline = None;

        // Queue `UtteranceCommitted` before dispatching so it always precedes `Partial`/`Final`.
        let committed = server_frame::Payload::Committed(UtteranceCommitted {
            utterance_generation: generation,
            item_id: commit.item_id,
            total_samples: samples,
            audio_duration_ms: duration_ms,
        });
        if matches!(self.push_control(committed).await, Step::Exit) {
            return Step::Exit;
        }
        if self.in_flight.is_none() {
            return self.dispatch_next_commit(idle_deadline).await;
        }
        Step::Continue
    }

    async fn dispatch_next_commit(&mut self, idle_deadline: &mut Option<Instant>) -> Step {
        while self.in_flight.is_none() {
            self.drain_ready_backend_events();
            if matches!(self.finish_if_stream_dead().await, Step::Exit) {
                return Step::Exit;
            }
            if matches!(self.flush_failed_commit_errors(0).await, Step::Exit) {
                return Step::Exit;
            }
            let Some(next) = self.pending_commits.pop_front() else {
                break;
            };
            let processing = self.inner.accounting.enter_processing();
            let generation = next.generation;
            let request = RealtimeCommitRequest {
                utterance_generation: generation,
                item_id: next.item_id.clone(),
                total_samples: next.samples,
                audio_duration_ms: next.duration_ms,
            };
            self.in_flight = Some(InFlightUtterance {
                generation,
                item_id: next.item_id,
                samples: next.samples,
                duration_ms: next.duration_ms,
                committed_at: next.committed_at,
                partial_seq: next.partial_seq,
                buffered: next.buffered,
                _processing: processing,
            });
            *idle_deadline = None;

            match self.handle.commit_utterance(request) {
                Ok(()) => break,
                Err(mut error) => {
                    let elapsed = self
                        .in_flight
                        .take()
                        .map(|flight| flight.committed_at.elapsed());
                    self.out.discard_generation(generation);
                    self.drain_fenced_backend_events();
                    self.inner
                        .metrics
                        .realtime_utterance(RealtimeUtteranceOutcome::Error, elapsed);
                    if error.utterance_generation.is_none() {
                        error.utterance_generation = Some(generation);
                    }
                    if error.fatal {
                        self.fatal_error.get_or_insert(error);
                        return self.finish_if_fatal_stashed().await;
                    }
                    self.push_failed_commit_error(error);
                    if matches!(self.finish_if_stream_dead().await, Step::Exit) {
                        return Step::Exit;
                    }
                    if matches!(self.flush_failed_commit_errors(0).await, Step::Exit) {
                        return Step::Exit;
                    }
                }
            }
        }
        if !self.has_committed_work() && self.client_eof {
            self.drain_ready_backend_events();
            if matches!(self.finish_if_stream_dead().await, Step::Exit) {
                return Step::Exit;
            }
            if matches!(self.flush_failed_commit_errors_terminal().await, Step::Exit) {
                return Step::Exit;
            }
            close_backend(
                &self.handle,
                CloseReason::ClientHalfClose,
                self.inner.config.backend_close_timeout,
            )
            .await;
            self.finish_closed(
                CloseReason::ClientHalfClose,
                "client half-closed after commit",
                false,
            )
            .await;
            return Step::Exit;
        }
        if self.has_committed_work() {
            *idle_deadline = None;
        } else if idle_deadline.is_none() {
            *idle_deadline = self.next_idle_deadline();
        }
        Step::Continue
    }

    async fn handle_clear(&mut self, target_gen: u64, idle_deadline: &mut Option<Instant>) -> Step {
        if target_gen < self.oldest_live_gen() || target_gen > self.active_gen {
            return self
                .emit_non_fatal(
                    ErrorCode::StaleGeneration,
                    "stale or future clear generation",
                    Some(target_gen),
                    String::new(),
                )
                .await;
        }
        let matches_active = target_gen == self.active_gen;
        let next_active = if matches_active {
            let Some(next_gen) = target_gen.checked_add(1) else {
                return self
                    .fatal(
                        ErrorCode::ProtocolViolation,
                        "utterance_generation counter overflow",
                        Some(target_gen),
                    )
                    .await;
            };
            next_gen
        } else {
            self.active_gen
        };

        // Capture targeted samples before awaiting the hook so concurrent queued failures
        // whose errors are suppressed by this clear still count toward `discarded_samples`.
        let mut discarded = self
            .in_flight
            .as_ref()
            .filter(|flight| flight.generation <= target_gen)
            .map_or(0, |flight| flight.samples);
        for commit in &self.pending_commits {
            if commit.generation <= target_gen {
                discarded = discarded.saturating_add(commit.samples);
            }
        }
        if matches_active {
            discarded = discarded.saturating_add(self.uncommitted.samples);
        }

        // Confirm with the backend before releasing reservations or advancing `active_gen`.
        let handle = Arc::clone(&self.handle);
        if matches!(
            self.run_control(
                handle.clear_utterance(target_gen),
                target_gen,
                true,
                "backend clear_utterance timed out",
            )
            .await,
            Step::Exit
        ) {
            return Step::Exit;
        }

        if let Some(flight) = self
            .in_flight
            .take_if(|flight| flight.generation <= target_gen)
        {
            self.out.discard_generation(flight.generation);
            self.inner.metrics.realtime_utterance(
                RealtimeUtteranceOutcome::Cleared,
                Some(flight.committed_at.elapsed()),
            );
        }
        while self
            .pending_commits
            .front()
            .is_some_and(|commit| commit.generation <= target_gen)
        {
            if let Some(commit) = self.pending_commits.pop_front() {
                self.out.discard_generation(commit.generation);
                self.inner.metrics.realtime_utterance(
                    RealtimeUtteranceOutcome::Cleared,
                    Some(commit.committed_at.elapsed()),
                );
            }
        }
        self.failed_commit_errors.retain(|err| {
            !err.utterance_generation
                .is_some_and(|gen| gen <= target_gen)
        });
        if matches_active {
            let _ = self.uncommitted.reset();
            self.out.discard_generation(target_gen);
            self.active_gen = next_active;
        }
        self.drain_fenced_backend_events();
        if self.out.is_peer_closed() {
            self.abort_for_disconnect().await;
            return Step::Exit;
        }
        if matches!(self.finish_if_fatal_stashed().await, Step::Exit) {
            return Step::Exit;
        }
        if self.event_rx_closed && self.stashed_events.is_empty() && !self.has_failed_pending() {
            return self.finish_event_stream_closed().await;
        }

        let cleared = server_frame::Payload::Cleared(UtteranceCleared {
            utterance_generation: target_gen,
            next_generation: self.active_gen,
            discarded_samples: discarded,
        });
        if matches!(self.push_control(cleared).await, Step::Exit) {
            return Step::Exit;
        }
        if self.event_rx_closed {
            return self.finish_event_stream_closed().await;
        }
        if self.in_flight.is_none() {
            return self.dispatch_next_commit(idle_deadline).await;
        }
        *idle_deadline = self.next_idle_deadline();
        Step::Continue
    }

    async fn handle_cancel(
        &mut self,
        target_gen: u64,
        reason: String,
        idle_deadline: &mut Option<Instant>,
    ) -> Step {
        if !self.is_live_generation(target_gen) {
            return self
                .emit_non_fatal(
                    ErrorCode::StaleGeneration,
                    "stale or future cancel generation",
                    Some(target_gen),
                    String::new(),
                )
                .await;
        }
        let matches_active = target_gen == self.active_gen;
        let next_active = if matches_active {
            let Some(next_gen) = target_gen.checked_add(1) else {
                return self
                    .fatal(
                        ErrorCode::ProtocolViolation,
                        "utterance_generation counter overflow",
                        Some(target_gen),
                    )
                    .await;
            };
            next_gen
        } else {
            self.active_gen
        };

        let handle = Arc::clone(&self.handle);
        if matches!(
            self.run_control(
                handle.cancel_utterance(target_gen),
                target_gen,
                false,
                "backend cancel_utterance timed out",
            )
            .await,
            Step::Exit
        ) {
            return Step::Exit;
        }

        if matches_active {
            self.uncommitted.reset();
            self.active_gen = next_active;
            self.inner
                .metrics
                .realtime_utterance(RealtimeUtteranceOutcome::Cancelled, None);
        } else if let Some(flight) = self
            .in_flight
            .take_if(|flight| flight.generation == target_gen)
        {
            self.inner.metrics.realtime_utterance(
                RealtimeUtteranceOutcome::Cancelled,
                Some(flight.committed_at.elapsed()),
            );
        } else if let Some(pos) = self
            .pending_commits
            .iter()
            .position(|commit| commit.generation == target_gen)
        {
            if let Some(commit) = self.pending_commits.remove(pos) {
                self.inner.metrics.realtime_utterance(
                    RealtimeUtteranceOutcome::Cancelled,
                    Some(commit.committed_at.elapsed()),
                );
            }
        }
        self.failed_commit_errors
            .retain(|err| err.utterance_generation != Some(target_gen));
        self.out.discard_generation(target_gen);
        self.drain_fenced_backend_events();
        if self.out.is_peer_closed() {
            self.abort_for_disconnect().await;
            return Step::Exit;
        }
        if matches!(self.finish_if_fatal_stashed().await, Step::Exit) {
            return Step::Exit;
        }
        if self.event_rx_closed && self.stashed_events.is_empty() && !self.has_failed_pending() {
            return self.finish_event_stream_closed().await;
        }

        if matches!(
            self.emit_non_fatal(
                ErrorCode::Cancelled,
                reason,
                Some(target_gen),
                String::new()
            )
            .await,
            Step::Exit
        ) {
            return Step::Exit;
        }
        if self.event_rx_closed {
            return self.finish_event_stream_closed().await;
        }
        if self.in_flight.is_none() {
            return self.dispatch_next_commit(idle_deadline).await;
        }
        *idle_deadline = self.next_idle_deadline();
        Step::Continue
    }

    async fn handle_client_eof(&mut self, idle_deadline: &mut Option<Instant>) -> Step {
        self.client_eof = true;
        *idle_deadline = None;
        self.drop_stashed_for_generation(self.active_gen);
        self.drain_ready_backend_events();
        if self.out.is_peer_closed() {
            self.abort_for_disconnect().await;
            return Step::Exit;
        }
        if matches!(self.finish_if_fatal_stashed().await, Step::Exit) {
            return Step::Exit;
        }
        if self.uncommitted.has_appended {
            let uncommitted_gen = self.active_gen;
            let handle = Arc::clone(&self.handle);
            let outcome = self
                .call_backend_control(
                    handle.cancel_utterance(uncommitted_gen),
                    uncommitted_gen,
                    false,
                )
                .await;
            match outcome {
                ControlResult::Done(Ok(())) => {
                    self.uncommitted.reset();
                    self.failed_commit_errors
                        .retain(|err| err.utterance_generation != Some(uncommitted_gen));
                    self.out.discard_generation(uncommitted_gen);
                    if let Some(next_gen) = uncommitted_gen.checked_add(1) {
                        self.active_gen = next_gen;
                    }
                    self.drain_fenced_backend_events();
                }
                ControlResult::Done(Err(error)) => {
                    self.uncommitted.has_appended = false;
                    self.drop_fenced_control_outputs(uncommitted_gen, false);
                    self.finish_fatal(
                        error.code,
                        error.message,
                        error.utterance_generation.or(Some(uncommitted_gen)),
                        error.engine_request_id,
                    )
                    .await;
                    return Step::Exit;
                }
                ControlResult::Timeout => {
                    self.uncommitted.has_appended = false;
                    self.drop_fenced_control_outputs(uncommitted_gen, false);
                    return self
                        .fatal(
                            ErrorCode::EngineFailure,
                            "backend cancel_utterance timed out on half-close",
                            Some(uncommitted_gen),
                        )
                        .await;
                }
                ControlResult::Exited => return Step::Exit,
            }
        }
        if !self.has_committed_work() {
            self.drain_ready_backend_events();
            if matches!(self.finish_if_stream_dead().await, Step::Exit) {
                return Step::Exit;
            }
            if matches!(self.flush_failed_commit_errors_terminal().await, Step::Exit) {
                return Step::Exit;
            }
            close_backend(
                &self.handle,
                CloseReason::ClientHalfClose,
                self.inner.config.backend_close_timeout,
            )
            .await;
            self.finish_closed(CloseReason::ClientHalfClose, "client half-closed", false)
                .await;
            return Step::Exit;
        }
        Step::Continue
    }

    async fn run_control<F>(
        &mut self,
        fut: F,
        target_gen: u64,
        include_prior: bool,
        timeout_msg: &'static str,
    ) -> Step
    where
        F: Future<Output = Result<(), RealtimeBackendError>>,
    {
        match self
            .call_backend_control(fut, target_gen, include_prior)
            .await
        {
            ControlResult::Done(Ok(())) => Step::Continue,
            ControlResult::Done(Err(error)) => {
                self.drop_fenced_control_outputs(target_gen, include_prior);
                self.finish_fatal(
                    error.code,
                    error.message,
                    error.utterance_generation.or(Some(target_gen)),
                    error.engine_request_id,
                )
                .await;
                Step::Exit
            }
            ControlResult::Timeout => {
                self.drop_fenced_control_outputs(target_gen, include_prior);
                self.fatal(ErrorCode::EngineFailure, timeout_msg, Some(target_gen))
                    .await
            }
            ControlResult::Exited => Step::Exit,
        }
    }

    fn drop_fenced_control_outputs(&mut self, target_gen: u64, include_prior: bool) {
        let targeted = |gen: u64| {
            if include_prior {
                gen <= target_gen
            } else {
                gen == target_gen
            }
        };
        let before_stashed = self.stashed_events.len();
        self.stashed_events.retain(|ev| match ev {
            StashedEvent::Final(final_ev) => !targeted(final_ev.utterance_generation),
            StashedEvent::InFlightError(err) => !err.utterance_generation.is_some_and(targeted),
            StashedEvent::Partial(_) | StashedEvent::AdvisoryError(_) => true,
        });
        let before_failed = self.failed_commit_errors.len();
        self.failed_commit_errors
            .retain(|err| !err.utterance_generation.is_some_and(targeted));
        let dropped = before_stashed.saturating_sub(self.stashed_events.len())
            + before_failed.saturating_sub(self.failed_commit_errors.len());
        for _ in 0..dropped {
            self.inner.metrics.realtime_stale_event_dropped();
        }
    }

    async fn call_backend_control<F>(
        &mut self,
        fut: F,
        target_gen: u64,
        include_prior: bool,
    ) -> ControlResult
    where
        F: Future<Output = Result<(), RealtimeBackendError>>,
    {
        enum Outcome {
            Disconnect,
            Shutdown,
            Timeout,
            Done(Result<(), RealtimeBackendError>),
        }
        let deadline = Instant::now() + self.inner.config.backend_close_timeout;
        // Drop `fut` before teardown calls `cancel_utterance` / `close`.
        let outcome = {
            tokio::pin!(fut);
            let sleep = tokio::time::sleep_until(deadline);
            tokio::pin!(sleep);
            loop {
                let poll_events = !self.event_rx_closed
                    && self.fatal_error.is_none()
                    && self.stashed_events.len() < self.inner.config.backend_event_capacity.max(4);
                tokio::select! {
                    biased;
                    _ = &mut self.disconnect_rx => break Outcome::Disconnect,
                    _ = &mut self.cancel_rx => break Outcome::Shutdown,
                    res = &mut fut => break Outcome::Done(res),
                    () = &mut sleep => break Outcome::Timeout,
                    () = self.audio_credits.notified() => self.drain_audio_credits(),
                    event = self.event_rx.recv(), if poll_events => match event {
                        Some(event) => self.ingest_backend_event(event, false),
                        None => self.event_rx_closed = true,
                    },
                }
            }
        };
        match outcome {
            Outcome::Disconnect => {
                self.abort_for_disconnect().await;
                ControlResult::Exited
            }
            Outcome::Shutdown => {
                self.drop_fenced_control_outputs(target_gen, include_prior);
                self.abort_for_shutdown().await;
                ControlResult::Exited
            }
            Outcome::Timeout => ControlResult::Timeout,
            Outcome::Done(res) => ControlResult::Done(res),
        }
    }

    fn apply_audio_consumed(&mut self, utterance_generation: u64, bytes: u64, audio_ms: u32) {
        if let Some(flight) = self
            .in_flight
            .as_mut()
            .filter(|flight| flight.generation == utterance_generation)
        {
            flight.buffered.release(bytes, audio_ms);
        } else if let Some(commit) = self
            .pending_commits
            .iter_mut()
            .find(|commit| commit.generation == utterance_generation)
        {
            commit.buffered.release(bytes, audio_ms);
        } else if utterance_generation == self.active_gen {
            self.uncommitted.buffered.release(bytes, audio_ms);
        }
    }

    fn apply_stashed_event_sync(
        &mut self,
        event: StashedEvent,
        recovered_terminal: bool,
    ) -> PushOutcome {
        match event {
            StashedEvent::Partial(partial) => {
                let generation = partial.utterance_generation;
                let partial_seq = match self.next_partial_seq(generation) {
                    Some(Ok(seq)) => seq,
                    Some(Err(())) => {
                        if self.fatal_error.is_none() {
                            let mut err = RealtimeBackendError::fatal(
                                ErrorCode::ProtocolViolation,
                                "partial_seq counter overflow",
                            );
                            err.utterance_generation = Some(generation);
                            err.engine_request_id = partial.engine_request_id;
                            self.fatal_error = Some(err);
                        }
                        return PushOutcome::Ok;
                    }
                    None => {
                        self.inner.metrics.realtime_stale_event_dropped();
                        return PushOutcome::Ok;
                    }
                };
                let payload = server_frame::Payload::Partial(TranscriptPartial {
                    utterance_generation: generation,
                    partial_seq,
                    kind: partial.kind as i32,
                    text: partial.text,
                    engine_request_id: partial.engine_request_id,
                    submission_ordinal: partial.submission_ordinal,
                    audio_end_ms: partial.audio_end_ms,
                    token_count: partial.token_count,
                });
                self.out.push_data(payload, generation)
            }
            StashedEvent::Final(mut final_ev) => {
                let Some(flight) = self
                    .in_flight
                    .take_if(|flight| flight.generation == final_ev.utterance_generation)
                else {
                    self.inner.metrics.realtime_stale_event_dropped();
                    return PushOutcome::Ok;
                };
                let elapsed = flight.committed_at.elapsed();
                let item_id = if final_ev.item_id.is_empty() {
                    flight.item_id.clone()
                } else {
                    final_ev.item_id
                };
                if final_ev.usage.input_audio_ms == 0 {
                    final_ev.usage.input_audio_ms = flight.duration_ms;
                }
                let generation = flight.generation;
                drop(flight);
                self.last_completed = Some(generation);
                self.inner
                    .metrics
                    .realtime_utterance(RealtimeUtteranceOutcome::Completed, Some(elapsed));
                let payload = server_frame::Payload::Final(TranscriptFinal {
                    utterance_generation: generation,
                    item_id,
                    text: final_ev.text,
                    engine_request_id: final_ev.engine_request_id,
                    submission_ordinal: final_ev.submission_ordinal,
                    usage: Some(final_ev.usage),
                    detected_language: final_ev.detected_language,
                });
                // Use the control/slack slot so a completed final survives terminal discard_all_data().
                if recovered_terminal {
                    self.out.push_terminal_slack(payload)
                } else {
                    self.out.push_control(payload)
                }
            }
            StashedEvent::AdvisoryError(error) => {
                // Omit `utterance_generation` on the wire so clients never kill a committed turn.
                self.out
                    .push_control(server_frame::Payload::Error(SessionError {
                        code: error.code as i32,
                        message: error.message,
                        fatal: false,
                        retryable: false,
                        utterance_generation: None,
                        retry_after_ms: None,
                        engine_request_id: error.engine_request_id,
                    }))
            }
            StashedEvent::InFlightError(error) => {
                let Some(flight) = error
                    .utterance_generation
                    .and_then(|gen| self.in_flight.take_if(|flight| flight.generation == gen))
                else {
                    self.inner.metrics.realtime_stale_event_dropped();
                    return PushOutcome::Ok;
                };
                self.inner.metrics.realtime_utterance(
                    RealtimeUtteranceOutcome::Error,
                    Some(flight.committed_at.elapsed()),
                );
                drop(flight);
                let payload = server_frame::Payload::Error(SessionError {
                    code: error.code as i32,
                    message: error.message,
                    fatal: false,
                    retryable: false,
                    utterance_generation: error.utterance_generation,
                    retry_after_ms: None,
                    engine_request_id: error.engine_request_id,
                });
                if recovered_terminal {
                    self.out.push_terminal_slack(payload)
                } else {
                    self.out.push_control(payload)
                }
            }
        }
    }

    fn next_partial_seq(&mut self, generation: u64) -> Option<Result<u64, ()>> {
        let slot = if let Some(flight) = self
            .in_flight
            .as_mut()
            .filter(|flight| flight.generation == generation)
        {
            &mut flight.partial_seq
        } else if let Some(commit) = self
            .pending_commits
            .iter_mut()
            .find(|commit| commit.generation == generation)
        {
            &mut commit.partial_seq
        } else if generation == self.active_gen {
            &mut self.uncommitted.partial_seq
        } else {
            return None;
        };
        let Some(next) = slot.checked_add(1) else {
            return Some(Err(()));
        };
        *slot = next;
        Some(Ok(next))
    }

    fn is_live_generation(&self, generation: u64) -> bool {
        generation == self.active_gen
            || self
                .in_flight
                .as_ref()
                .is_some_and(|flight| flight.generation == generation)
            || self
                .pending_commits
                .iter()
                .any(|commit| commit.generation == generation)
    }

    fn is_fenced_stashed(&self, event: &StashedEvent) -> bool {
        match event {
            StashedEvent::Partial(partial) => {
                !self.is_live_generation(partial.utterance_generation)
            }
            StashedEvent::Final(final_ev) => !self
                .in_flight
                .as_ref()
                .is_some_and(|flight| flight.generation == final_ev.utterance_generation),
            StashedEvent::InFlightError(error) => !error.utterance_generation.is_some_and(|gen| {
                self.in_flight
                    .as_ref()
                    .is_some_and(|flight| flight.generation == gen)
            }),
            StashedEvent::AdvisoryError(error) => error
                .utterance_generation
                .is_some_and(|gen| !self.is_live_generation(gen)),
        }
    }

    fn has_failed_pending(&self) -> bool {
        !self.failed_commit_errors.is_empty()
    }

    fn has_stashed_in_flight_terminal(&self) -> bool {
        self.stashed_events.iter().any(|event| {
            matches!(
                event,
                StashedEvent::Final(_) | StashedEvent::InFlightError(_)
            )
        })
    }

    fn stashed_bounded_count(&self) -> usize {
        self.stashed_events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    StashedEvent::Partial(_) | StashedEvent::AdvisoryError(_)
                )
            })
            .count()
    }

    fn record_stash_overflow(&mut self) {
        self.fatal_error.get_or_insert_with(|| {
            RealtimeBackendError::fatal(
                ErrorCode::EngineFailure,
                "backend event stash overflow while outbound stream is full",
            )
        });
    }

    fn handle_sync_push(&mut self, outcome: PushOutcome) -> bool {
        match outcome {
            PushOutcome::Ok => true,
            PushOutcome::PeerClosed => false,
            PushOutcome::SeqOverflow => {
                self.out.mark_peer_closed();
                false
            }
            PushOutcome::Overflow => {
                self.record_stash_overflow();
                false
            }
        }
    }

    fn try_flush_stashed_to_outbound(&mut self) {
        while !self.stashed_events.is_empty() && self.fatal_error.is_none() {
            let flush = self.out.try_flush_pending();
            if !self.handle_sync_push(flush) {
                break;
            }
            let tx_capacity = self.out.tx_capacity();
            if self.out.has_pending() || !self.out.can_accept_backend_event(tx_capacity) {
                break;
            }
            let Some(event) = self.stashed_events.pop_front() else {
                break;
            };
            let outcome = self.apply_stashed_event_sync(event, false);
            if !self.handle_sync_push(outcome) {
                break;
            }
        }
    }

    fn push_stashed_bounded(&mut self, event: StashedEvent, allow_flush: bool) {
        if self.stashed_bounded_count() >= self.max_stashed_events {
            if allow_flush {
                self.try_flush_stashed_to_outbound();
                if self.out.is_peer_closed() || self.fatal_error.is_some() {
                    return;
                }
            }
            if self.stashed_bounded_count() >= self.max_stashed_events {
                self.record_stash_overflow();
                return;
            }
        }
        self.stashed_events.push_back(event);
    }

    fn ingest_backend_event(&mut self, event: RealtimeBackendEvent, allow_flush: bool) {
        match event {
            RealtimeBackendEvent::AudioConsumed {
                utterance_generation,
                bytes,
                audio_ms,
            } => self.apply_audio_consumed(utterance_generation, bytes, audio_ms),
            RealtimeBackendEvent::Warning(mut error) => {
                error.fatal = false;
                if error.utterance_generation.is_some_and(|gen| {
                    !self.is_live_generation(gen) || (self.client_eof && gen == self.active_gen)
                }) {
                    self.inner.metrics.realtime_stale_event_dropped();
                    return;
                }
                self.push_stashed_bounded(StashedEvent::AdvisoryError(error), allow_flush);
            }
            RealtimeBackendEvent::Error(error) if error.fatal => {
                self.fatal_error.get_or_insert(error);
            }
            RealtimeBackendEvent::Partial(partial) => {
                if !self.is_live_generation(partial.utterance_generation)
                    || (self.client_eof && partial.utterance_generation == self.active_gen)
                {
                    self.inner.metrics.realtime_stale_event_dropped();
                    return;
                }
                if partial.kind == PartialKind::Unspecified
                    || (!self.include_provisional && partial.kind != PartialKind::StableDelta)
                {
                    return;
                }
                self.push_stashed_bounded(StashedEvent::Partial(partial), allow_flush);
            }
            RealtimeBackendEvent::Final(final_ev) => {
                let matches_flight = self
                    .in_flight
                    .as_ref()
                    .is_some_and(|flight| flight.generation == final_ev.utterance_generation);
                if !matches_flight || self.has_stashed_in_flight_terminal() {
                    self.inner.metrics.realtime_stale_event_dropped();
                    return;
                }
                self.stashed_events.push_back(StashedEvent::Final(final_ev));
            }
            RealtimeBackendEvent::Error(error) => {
                let Some(gen) = error.utterance_generation else {
                    self.push_stashed_bounded(StashedEvent::AdvisoryError(error), allow_flush);
                    return;
                };
                if self
                    .in_flight
                    .as_ref()
                    .is_some_and(|flight| flight.generation == gen)
                {
                    if self.has_stashed_in_flight_terminal() {
                        self.inner.metrics.realtime_stale_event_dropped();
                    } else {
                        self.stashed_events
                            .push_back(StashedEvent::InFlightError(error));
                    }
                } else if let Some(pos) = self
                    .pending_commits
                    .iter()
                    .position(|commit| commit.generation == gen)
                {
                    if let Some(commit) = self.pending_commits.remove(pos) {
                        self.inner.metrics.realtime_utterance(
                            RealtimeUtteranceOutcome::Error,
                            Some(commit.committed_at.elapsed()),
                        );
                    }
                    self.out.discard_generation(gen);
                    self.drop_stashed_for_generation(gen);
                    self.push_failed_commit_error(error);
                } else if gen == self.active_gen && self.uncommitted.has_appended {
                    self.fail_active_generation(gen, error);
                } else {
                    self.inner.metrics.realtime_stale_event_dropped();
                }
            }
        }
    }

    fn fail_active_generation(&mut self, gen: u64, error: RealtimeBackendError) {
        let _ = self.uncommitted.reset();
        self.inner
            .metrics
            .realtime_utterance(RealtimeUtteranceOutcome::Error, None);
        self.out.discard_generation(gen);
        self.drop_stashed_for_generation(gen);
        match gen.checked_add(1) {
            Some(next) => self.active_gen = next,
            None => {
                self.fatal_error.get_or_insert_with(|| {
                    RealtimeBackendError::fatal(
                        ErrorCode::ProtocolViolation,
                        "utterance_generation counter overflow",
                    )
                });
                return;
            }
        }
        self.push_failed_commit_error(error);
    }

    fn drop_stashed_for_generation(&mut self, gen: u64) {
        let before = self.stashed_events.len();
        self.stashed_events.retain(|ev| {
            !matches!(ev, StashedEvent::Partial(p) if p.utterance_generation == gen)
                && !matches!(
                    ev,
                    StashedEvent::AdvisoryError(a) if a.utterance_generation == Some(gen)
                )
        });
        for _ in 0..before.saturating_sub(self.stashed_events.len()) {
            self.inner.metrics.realtime_stale_event_dropped();
        }
    }

    fn push_failed_commit_error(&mut self, error: RealtimeBackendError) {
        if self.failed_commit_errors.len() >= failed_error_cap(&self.inner.config) {
            self.record_stash_overflow();
            return;
        }
        self.failed_commit_errors.push_back(error);
    }

    fn drain_audio_credits(&mut self) {
        for (generation, bytes, audio_ms) in self.audio_credits.drain() {
            self.apply_audio_consumed(generation, bytes, audio_ms);
        }
    }

    fn drain_ready_backend_events(&mut self) {
        self.drain_audio_credits();
        while !self.event_rx_closed && self.fatal_error.is_none() && !self.out.is_peer_closed() {
            match self.event_rx.try_recv() {
                Ok(event) => self.ingest_backend_event(event, true),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.event_rx_closed = true;
                    break;
                }
            }
        }
    }

    fn drain_fenced_backend_events(&mut self) {
        let mut kept = VecDeque::with_capacity(self.stashed_events.len());
        while let Some(event) = self.stashed_events.pop_front() {
            if self.is_fenced_stashed(&event) {
                self.inner.metrics.realtime_stale_event_dropped();
            } else {
                kept.push_back(event);
            }
        }
        self.stashed_events = kept;
        self.drain_ready_backend_events();
    }

    async fn recover_in_flight_terminal(&mut self) -> Step {
        if let Some(pos) = self.stashed_events.iter().position(|event| {
            matches!(
                event,
                StashedEvent::Final(_) | StashedEvent::InFlightError(_)
            )
        }) {
            let flush = self.out.try_flush_pending();
            if matches!(self.handle_push(flush).await, Step::Exit) {
                return Step::Exit;
            }
            if let Some(event) = self.stashed_events.remove(pos) {
                let outcome = self.apply_stashed_event_sync(event, true);
                return self.handle_push(outcome).await;
            }
        }
        Step::Continue
    }

    async fn finish_if_fatal_stashed(&mut self) -> Step {
        let Some(error) = self.fatal_error.take() else {
            return Step::Continue;
        };
        self.finish_fatal(
            error.code,
            error.message,
            error.utterance_generation,
            error.engine_request_id,
        )
        .await;
        Step::Exit
    }

    async fn finish_if_stream_dead(&mut self) -> Step {
        if self.out.is_peer_closed() {
            self.abort_for_disconnect().await;
            return Step::Exit;
        }
        if matches!(self.finish_if_fatal_stashed().await, Step::Exit) {
            return Step::Exit;
        }
        if self.event_rx_closed {
            return self.finish_event_stream_closed().await;
        }
        Step::Continue
    }

    async fn wait_outbound_slot(&mut self, deadline: Instant) -> WaitSlot {
        let reserve = self.out.reserve_owned();
        tokio::select! {
            biased;
            _ = &mut self.disconnect_rx => {
                self.abort_for_disconnect().await;
                WaitSlot::Exited
            }
            _ = &mut self.cancel_rx => {
                self.abort_for_shutdown().await;
                WaitSlot::Exited
            }
            () = tokio::time::sleep_until(deadline) => WaitSlot::Timeout,
            permit = reserve => {
                if self.out.has_pending() {
                    let outcome = self.out.flush_one_owned(permit);
                    if matches!(self.handle_push(outcome).await, Step::Exit) {
                        return WaitSlot::Exited;
                    }
                } else if permit.is_err() {
                    self.abort_for_disconnect().await;
                    return WaitSlot::Exited;
                }
                WaitSlot::Ready
            }
        }
    }

    fn non_fatal_payload(error: RealtimeBackendError) -> server_frame::Payload {
        server_frame::Payload::Error(SessionError {
            code: error.code as i32,
            message: error.message,
            fatal: false,
            retryable: false,
            retry_after_ms: None,
            utterance_generation: error.utterance_generation,
            engine_request_id: error.engine_request_id,
        })
    }

    async fn flush_failed_commit_errors(&mut self, reserve_slots: usize) -> Step {
        if self.has_stashed_in_flight_terminal() {
            return Step::Continue;
        }
        while !self.failed_commit_errors.is_empty() {
            let flush = self.out.try_flush_pending();
            if matches!(self.handle_push(flush).await, Step::Exit) {
                return Step::Exit;
            }
            if self.out.control_room() <= reserve_slots {
                break;
            }
            let Some(error) = self.failed_commit_errors.pop_front() else {
                break;
            };
            let outcome = self.out.push_control(Self::non_fatal_payload(error));
            if matches!(self.handle_push(outcome).await, Step::Exit) {
                return Step::Exit;
            }
        }
        Step::Continue
    }

    async fn flush_failed_commit_errors_terminal(&mut self) -> Step {
        while let Some(error) = self.failed_commit_errors.pop_front() {
            let outcome = self.out.push_terminal_slack(Self::non_fatal_payload(error));
            if matches!(self.handle_push(outcome).await, Step::Exit) {
                return Step::Exit;
            }
        }
        Step::Continue
    }

    async fn finish_event_stream_closed(&mut self) -> Step {
        if self.out.is_peer_closed() {
            self.abort_for_disconnect().await;
            return Step::Exit;
        }
        if matches!(self.finish_if_fatal_stashed().await, Step::Exit) {
            return Step::Exit;
        }
        let deadline = Instant::now() + self.inner.config.close_flush_timeout;
        while !self.stashed_events.is_empty() {
            self.try_flush_stashed_to_outbound();
            if self.out.is_peer_closed() {
                self.abort_for_disconnect().await;
                return Step::Exit;
            }
            if matches!(self.finish_if_fatal_stashed().await, Step::Exit) {
                return Step::Exit;
            }
            if self.stashed_events.is_empty() {
                break;
            }
            match self.wait_outbound_slot(deadline).await {
                WaitSlot::Ready => {}
                WaitSlot::Timeout => break,
                WaitSlot::Exited => return Step::Exit,
            }
        }
        // Clear `in_flight` before `fatal_event_stream_closed` reads it; failed errors flush inside `finish_fatal_with_reason`.
        if matches!(self.recover_in_flight_terminal().await, Step::Exit) {
            return Step::Exit;
        }
        self.fatal_event_stream_closed().await;
        Step::Exit
    }

    async fn fatal_event_stream_closed(&mut self) {
        self.finish_fatal(
            ErrorCode::EngineFailure,
            "backend closed realtime event stream",
            self.in_flight.as_ref().map(|flight| flight.generation),
            String::new(),
        )
        .await;
    }

    async fn handle_post_open_backend_error(&mut self, error: RealtimeBackendError) -> Step {
        if error.fatal {
            self.finish_fatal(
                error.code,
                error.message,
                error.utterance_generation,
                error.engine_request_id,
            )
            .await;
            Step::Exit
        } else {
            self.emit_non_fatal(
                error.code,
                error.message,
                error.utterance_generation,
                error.engine_request_id,
            )
            .await
        }
    }

    async fn emit_non_fatal(
        &mut self,
        code: ErrorCode,
        message: impl Into<String>,
        utterance_generation: Option<u64>,
        engine_request_id: String,
    ) -> Step {
        self.push_control(server_frame::Payload::Error(SessionError {
            code: code as i32,
            message: message.into(),
            fatal: false,
            retryable: false,
            retry_after_ms: None,
            utterance_generation,
            engine_request_id,
        }))
        .await
    }

    async fn push_control(&mut self, payload: server_frame::Payload) -> Step {
        let outcome = self.out.push_control(payload);
        self.handle_push(outcome).await
    }

    async fn fatal(
        &mut self,
        code: ErrorCode,
        message: impl Into<String>,
        utterance_generation: Option<u64>,
    ) -> Step {
        self.finish_fatal(code, message, utterance_generation, String::new())
            .await;
        Step::Exit
    }

    async fn finish_fatal(
        &mut self,
        code: ErrorCode,
        message: impl Into<String>,
        utterance_generation: Option<u64>,
        engine_request_id: String,
    ) {
        self.finish_fatal_with_reason(
            code,
            close_reason_for_error(code),
            message,
            utterance_generation,
            engine_request_id,
        )
        .await;
    }

    async fn finish_fatal_with_reason(
        &mut self,
        code: ErrorCode,
        close_reason: CloseReason,
        message: impl Into<String>,
        utterance_generation: Option<u64>,
        engine_request_id: String,
    ) {
        let message = message.into();
        if matches!(self.recover_in_flight_terminal().await, Step::Exit) {
            return;
        }
        if matches!(self.flush_failed_commit_errors_terminal().await, Step::Exit) {
            return;
        }
        self.cancel_all_work(RealtimeUtteranceOutcome::Error).await;
        close_backend(
            &self.handle,
            close_reason,
            self.inner.config.backend_close_timeout,
        )
        .await;
        self.out.queue_terminal_payloads(
            &[
                server_frame::Payload::Error(SessionError {
                    code: code as i32,
                    message: message.clone(),
                    fatal: true,
                    retryable: false,
                    retry_after_ms: None,
                    utterance_generation,
                    engine_request_id,
                }),
                server_frame::Payload::Closed(SessionClosed {
                    reason: close_reason as i32,
                    message,
                    last_completed_generation: self.last_completed,
                }),
            ],
            true,
        );
        self.flush_terminal(false).await;
        self.record_close(close_label(close_reason));
    }

    async fn cancel_all_work(&mut self, outcome: RealtimeUtteranceOutcome) {
        let mut generations = Vec::new();
        let in_flight = self.in_flight.take();
        if let Some(flight) = &in_flight {
            generations.push(flight.generation);
            self.inner
                .metrics
                .realtime_utterance(outcome, Some(flight.committed_at.elapsed()));
        }
        let pending: Vec<PendingCommit> = self.pending_commits.drain(..).collect();
        for commit in &pending {
            generations.push(commit.generation);
            self.inner
                .metrics
                .realtime_utterance(outcome, Some(commit.committed_at.elapsed()));
        }
        if self.uncommitted.has_appended {
            self.uncommitted.has_appended = false;
            generations.push(self.active_gen);
        }
        let deadline = Instant::now() + self.inner.config.backend_close_timeout;
        for generation in generations {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, self.handle.cancel_utterance(generation)).await {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    warn!(generation, code = ?error.code, "realtime cancel failed during teardown");
                }
                Err(_) => {
                    warn!(generation, "realtime cancel timed out during teardown");
                    break;
                }
            }
        }
        drop(in_flight);
        drop(pending);
        self.uncommitted.reset();
    }

    async fn close_and_finish(
        &mut self,
        reason: CloseReason,
        message: impl Into<String>,
        discard_data: bool,
    ) {
        if matches!(self.flush_failed_commit_errors_terminal().await, Step::Exit) {
            return;
        }
        self.cancel_all_work(RealtimeUtteranceOutcome::Aborted)
            .await;
        close_backend(
            &self.handle,
            reason,
            self.inner.config.backend_close_timeout,
        )
        .await;
        self.finish_closed(reason, message, discard_data).await;
    }

    async fn finish_closed(
        &mut self,
        reason: CloseReason,
        message: impl Into<String>,
        discard_data: bool,
    ) {
        self.out.queue_terminal_payloads(
            &[server_frame::Payload::Closed(SessionClosed {
                reason: reason as i32,
                message: message.into(),
                last_completed_generation: self.last_completed,
            })],
            discard_data,
        );
        self.flush_terminal(false).await;
        self.record_close(close_label(reason));
    }

    async fn abort_for_disconnect(&mut self) {
        self.out.mark_peer_closed();
        self.cancel_all_work(RealtimeUtteranceOutcome::Aborted)
            .await;
        close_backend(
            &self.handle,
            CloseReason::Cancelled,
            self.inner.config.backend_close_timeout,
        )
        .await;
        self.record_close(RealtimeCloseLabel::ClientDisconnected);
    }

    async fn abort_for_inbound_status(&mut self, status: Status) {
        debug!(code = ?status.code(), "realtime inbound stream failed");
        self.cancel_all_work(RealtimeUtteranceOutcome::Aborted)
            .await;
        close_backend(
            &self.handle,
            CloseReason::Cancelled,
            self.inner.config.backend_close_timeout,
        )
        .await;
        self.out.queue_terminal_status(status);
        self.flush_terminal(true).await;
        self.record_close(RealtimeCloseLabel::ClientDisconnected);
    }

    async fn abort_for_shutdown(&mut self) {
        if matches!(self.flush_failed_commit_errors_terminal().await, Step::Exit) {
            return;
        }
        self.cancel_all_work(RealtimeUtteranceOutcome::Aborted)
            .await;
        close_backend(
            &self.handle,
            CloseReason::ServerShutdown,
            self.inner.config.backend_close_timeout,
        )
        .await;
        self.out.queue_terminal_payloads(
            &[server_frame::Payload::Closed(SessionClosed {
                reason: CloseReason::ServerShutdown as i32,
                message: "servicer shutting down".to_string(),
                last_completed_generation: self.last_completed,
            })],
            true,
        );
        self.flush_terminal(true).await;
        self.record_close(RealtimeCloseLabel::ServerShutdown);
    }

    async fn abort_for_protocol_limit(&mut self) {
        self.cancel_all_work(RealtimeUtteranceOutcome::Aborted)
            .await;
        close_backend(
            &self.handle,
            CloseReason::SessionLimitExceeded,
            self.inner.config.backend_close_timeout,
        )
        .await;
        self.out.queue_terminal_status(Status::resource_exhausted(
            "realtime outbound queue stalled beyond limit",
        ));
        self.flush_terminal(true).await;
        self.record_close(RealtimeCloseLabel::SessionLimitExceeded);
    }

    async fn flush_terminal(&mut self, already_shutting_down: bool) {
        let cancel_rx = (!already_shutting_down).then_some(&mut self.cancel_rx);
        self.out
            .flush_terminal(
                &mut self.disconnect_rx,
                cancel_rx,
                self.inner.config.close_flush_timeout,
            )
            .await;
    }

    fn record_close(&self, label: RealtimeCloseLabel) {
        self.inner
            .metrics
            .realtime_session_closed(label, Some(self.opened_at.elapsed()));
    }
}

const fn failed_error_cap(config: &RealtimeDriverConfig) -> usize {
    config
        .max_pending_commits
        .saturating_add(config.outbound_control_capacity)
        .saturating_add(1)
}

pub(super) fn drive_select_flags(
    peer_closed: bool,
    has_pending: bool,
    has_stashed: bool,
    event_rx_closed: bool,
    can_accept: bool,
    tx_capacity: usize,
) -> (bool, bool) {
    let await_capacity = !peer_closed && (has_pending || tx_capacity == 0 || has_stashed);
    let poll_events = !event_rx_closed && !has_stashed && can_accept;
    (await_capacity, poll_events)
}

struct ValidatedOpen {
    session_id: String,
    protocol_version: u32,
    model_id: String,
    operation: RealtimeOperation,
    input_format: RealtimeAudioFormat,
    turn_detection: RealtimeTurnDetection,
    dp_rank: u32,
    language: Option<String>,
    prompt: Option<String>,
    include_provisional_partials: bool,
}

fn validate_open(
    caps: &NativeRealtimeCapabilities,
    open: OpenSession,
) -> Result<(ValidatedOpen, ProtoAudioFormat, u64), (ErrorCode, String)> {
    validate_session_id(&open.session_id).map_err(|m| (ErrorCode::InvalidFrame, m.to_string()))?;
    if !caps.supports_version(open.protocol_version) {
        return Err((
            ErrorCode::UnsupportedVersion,
            format!("unsupported protocol_version {}", open.protocol_version),
        ));
    }
    if open.model_id != caps.model_id {
        return Err((
            ErrorCode::UnsupportedModel,
            format!("model {:?} is not served by this worker", open.model_id),
        ));
    }
    let operation = match ProtoOperation::try_from(open.operation) {
        Ok(ProtoOperation::Transcription)
            if caps.operations.contains(&RealtimeOperation::Transcription) =>
        {
            RealtimeOperation::Transcription
        }
        _ => {
            return Err((
                ErrorCode::UnsupportedOperation,
                "unsupported realtime operation".to_string(),
            ));
        }
    };
    let turn_detection = match TurnDetectionMode::try_from(open.turn_detection) {
        Ok(TurnDetectionMode::Manual)
            if caps
                .supported_turn_detection
                .contains(&RealtimeTurnDetection::Manual) =>
        {
            RealtimeTurnDetection::Manual
        }
        _ => {
            return Err((
                ErrorCode::UnsupportedOperation,
                "unsupported turn_detection mode".to_string(),
            ));
        }
    };
    let Some(proto_fmt) = open.input_format else {
        return Err((
            ErrorCode::UnsupportedAudioFormat,
            "missing input_format".to_string(),
        ));
    };
    let encoding = match AudioEncoding::try_from(proto_fmt.encoding) {
        Ok(AudioEncoding::PcmS16le) => RealtimeAudioEncoding::PcmS16le,
        _ => {
            return Err((
                ErrorCode::UnsupportedAudioFormat,
                "unsupported audio encoding".to_string(),
            ));
        }
    };
    let input_format = RealtimeAudioFormat {
        encoding,
        sample_rate_hz: proto_fmt.sample_rate_hz,
        channels: proto_fmt.channels,
    };
    input_format
        .validate()
        .map_err(|m| (ErrorCode::UnsupportedAudioFormat, m.to_string()))?;
    if !caps.supported_input_formats.contains(&input_format) {
        return Err((
            ErrorCode::UnsupportedAudioFormat,
            "requested input_format is not supported".to_string(),
        ));
    }
    let frame_bytes = pcm_frame_bytes(&proto_fmt)
        .map_err(|m| (ErrorCode::UnsupportedAudioFormat, m.to_string()))?
        as u64;
    let default_ranks = [0u32];
    let valid_ranks: &[u32] = if caps.available_dp_ranks.is_empty() {
        &default_ranks
    } else {
        &caps.available_dp_ranks
    };
    let dp_rank = match open.dp_rank {
        Some(rank) if valid_ranks.contains(&rank) => rank,
        Some(rank) => {
            return Err((
                ErrorCode::RankUnavailable,
                format!("dp_rank {rank} is unavailable"),
            ));
        }
        None => valid_ranks[0],
    };
    Ok((
        ValidatedOpen {
            session_id: open.session_id,
            protocol_version: open.protocol_version,
            model_id: open.model_id,
            operation,
            input_format,
            turn_detection,
            dp_rank,
            language: open.language,
            prompt: open.prompt,
            include_provisional_partials: open.include_provisional_partials,
        },
        proto_fmt,
        frame_bytes,
    ))
}

async fn close_backend(
    handle: &Arc<dyn RealtimeSessionHandle>,
    reason: CloseReason,
    timeout: Duration,
) {
    if tokio::time::timeout(timeout, handle.close(reason))
        .await
        .is_err()
    {
        warn!(?reason, "realtime backend close timed out; dropping handle");
    }
}

async fn sleep_until_opt(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

fn exceeds_duration_ms(samples: u64, sample_rate_hz: u32, max_ms: u32) -> bool {
    u128::from(samples) * 1_000 > u128::from(max_ms) * u128::from(sample_rate_hz)
}

fn proto_limits(limits: RealtimeSessionLimits) -> SessionLimits {
    SessionLimits {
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

fn close_reason_for_error(code: ErrorCode) -> CloseReason {
    match code {
        ErrorCode::Draining
        | ErrorCode::WarmingUp
        | ErrorCode::NotReady
        | ErrorCode::EnginePaused => CloseReason::Draining,
        ErrorCode::CapacityExhausted => CloseReason::SessionLimitExceeded,
        ErrorCode::EngineFailure | ErrorCode::Internal | ErrorCode::ContextLengthExceeded => {
            CloseReason::EngineError
        }
        ErrorCode::Cancelled => CloseReason::Cancelled,
        ErrorCode::Unspecified
        | ErrorCode::Unsupported
        | ErrorCode::InvalidFrame
        | ErrorCode::ProtocolViolation
        | ErrorCode::DuplicateOpen
        | ErrorCode::NotOpen
        | ErrorCode::UnsupportedVersion
        | ErrorCode::UnsupportedModel
        | ErrorCode::UnsupportedOperation
        | ErrorCode::UnsupportedAudioFormat
        | ErrorCode::InvalidAudioData
        | ErrorCode::FrameTooLarge
        | ErrorCode::BufferExceeded
        | ErrorCode::UtteranceTooLong
        | ErrorCode::EmptyCommit
        | ErrorCode::StaleGeneration
        | ErrorCode::RankUnavailable
        | ErrorCode::InvalidState => CloseReason::ProtocolError,
    }
}

fn reject_reason(code: ErrorCode) -> RealtimeRejectReason {
    match code {
        ErrorCode::CapacityExhausted => RealtimeRejectReason::CapacityExhausted,
        ErrorCode::Draining => RealtimeRejectReason::Draining,
        ErrorCode::WarmingUp => RealtimeRejectReason::WarmingUp,
        ErrorCode::NotReady => RealtimeRejectReason::NotReady,
        ErrorCode::UnsupportedVersion => RealtimeRejectReason::UnsupportedVersion,
        ErrorCode::UnsupportedModel => RealtimeRejectReason::UnsupportedModel,
        ErrorCode::UnsupportedOperation => RealtimeRejectReason::UnsupportedOperation,
        ErrorCode::UnsupportedAudioFormat => RealtimeRejectReason::UnsupportedAudioFormat,
        ErrorCode::RankUnavailable => RealtimeRejectReason::RankUnavailable,
        ErrorCode::DuplicateOpen => RealtimeRejectReason::DuplicateOpen,
        ErrorCode::EnginePaused => RealtimeRejectReason::EnginePaused,
        ErrorCode::EngineFailure | ErrorCode::ContextLengthExceeded => {
            RealtimeRejectReason::EngineFailure
        }
        ErrorCode::Internal => RealtimeRejectReason::Internal,
        ErrorCode::Unspecified
        | ErrorCode::Unsupported
        | ErrorCode::InvalidFrame
        | ErrorCode::ProtocolViolation
        | ErrorCode::NotOpen
        | ErrorCode::InvalidAudioData
        | ErrorCode::FrameTooLarge
        | ErrorCode::BufferExceeded
        | ErrorCode::UtteranceTooLong
        | ErrorCode::EmptyCommit
        | ErrorCode::StaleGeneration
        | ErrorCode::Cancelled
        | ErrorCode::InvalidState => RealtimeRejectReason::InvalidFrame,
    }
}

fn close_label(reason: CloseReason) -> RealtimeCloseLabel {
    match reason {
        CloseReason::Unspecified => RealtimeCloseLabel::Unspecified,
        CloseReason::ClientRequested => RealtimeCloseLabel::ClientRequested,
        CloseReason::ClientHalfClose => RealtimeCloseLabel::ClientHalfClose,
        CloseReason::ServerShutdown => RealtimeCloseLabel::ServerShutdown,
        CloseReason::Draining => RealtimeCloseLabel::Draining,
        CloseReason::IdleTimeout => RealtimeCloseLabel::IdleTimeout,
        CloseReason::SetupTimeout => RealtimeCloseLabel::SetupTimeout,
        CloseReason::ProtocolError => RealtimeCloseLabel::ProtocolError,
        CloseReason::SessionLimitExceeded => RealtimeCloseLabel::SessionLimitExceeded,
        CloseReason::EngineError => RealtimeCloseLabel::EngineError,
        CloseReason::Cancelled => RealtimeCloseLabel::Cancelled,
    }
}
