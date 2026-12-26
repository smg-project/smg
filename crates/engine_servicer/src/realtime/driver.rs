//! Engine-neutral bounded session driver for `smg.grpc.realtime.v1.RealtimeService`.
//!
//! Outbound `ServerFrame` values pass through a bounded `mpsc` channel and receive `seq` only
//! when handed to a reserved slot, so discarding unsent data for a cancelled utterance never
//! creates a sequence gap. When outbound is full, the driver pauses backend event reads while
//! still polling disconnect, shutdown, and inbound `Clear`/`Cancel`/`Close` frames so
//! cancellation completes immediately without waiting on a stalled consumer.

use std::{
    collections::{BTreeMap, VecDeque},
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use engine_zmq_client::LoadSignal;
use futures::{Stream, StreamExt};
use parking_lot::Mutex;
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
        OpenAck, OpenSession, PartialKind, RealtimeOperation as ProtoOperation, ServerFrame,
        SessionClosed, SessionError, SessionLimits, TranscriptFinal, TranscriptPartial,
        TurnDetectionMode, UtteranceCleared, UtteranceCommitted,
    },
};
use tokio::{
    sync::{
        mpsc::{
            self,
            error::{TryRecvError, TrySendError},
        },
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
            RealtimeCommitRequest, RealtimeFinalEvent, RealtimeOffload, RealtimeOpenRequest,
            RealtimePartialEvent, RealtimeSessionBackend, RealtimeSessionHandle,
        },
    },
    requests::{CancelReason, RequestRegistry, SessionRegisterError, SessionRegistration},
    servicer::{Shared, WireState},
    trace_context, ServicerError,
};

const DEFAULT_OUTBOUND_CAPACITY: usize = 32;
const DEFAULT_OUTBOUND_CONTROL_CAPACITY: usize = 16;
const DEFAULT_BACKEND_EVENT_CAPACITY: usize = 64;
const DEFAULT_MAX_PENDING_COMMITS: usize = 8;
const DEFAULT_RETRY_AFTER_MS: u32 = 500;
const DEFAULT_CLOSE_FLUSH_TIMEOUT: Duration = Duration::from_millis(50);
const DEFAULT_BACKEND_CLOSE_TIMEOUT: Duration = Duration::from_millis(100);
const DEFAULT_BACKEND_IO_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_PEEKED_INBOUND_FRAMES: usize = 16;
const DECODING_HEADROOM_BYTES: usize = 64 * 1024;

type TerminalTail = Arc<Mutex<VecDeque<Result<ServerFrame, Status>>>>;

/// Runtime bounds for [`RealtimeDriver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RealtimeDriverConfig {
    /// Bounded per-session outbound gRPC response queue depth (`>= 1`).
    pub outbound_capacity: usize,
    /// Bounded overflow depth for control frames emitted while `outbound_capacity` is full
    /// (`>= 2`, so fatal `SessionError` and `SessionClosed` fit together).
    pub outbound_control_capacity: usize,
    /// Bounded channel depth for backend-to-driver asynchronous events (`>= 1`).
    pub backend_event_capacity: usize,
    /// Maximum committed utterances queued behind the single in-flight backend commit (`>= 1`);
    /// exceeding this returns non-fatal `INVALID_STATE` without advancing `utterance_generation`.
    pub max_pending_commits: usize,
    /// Worker-wide aggregate cap on queued PCM bytes across all open sessions. `None` defaults to
    /// `limits.max_buffered_bytes * max_sessions` (saturating).
    pub max_aggregate_buffered_bytes: Option<u64>,
    /// Maximum concurrent blocking preprocessing tasks via [`RealtimeOffload`]; `0` imposes no
    /// extra semaphore cap beyond Tokio's blocking thread pool.
    pub max_concurrent_preprocess: usize,
    /// `retry_after_ms` returned on retryable pre-open admission refusals.
    pub retry_after_ms: u32,
    /// Maximum wait to flush terminal frames (`SessionClosed`) when the consumer's outbound queue
    /// is full.
    pub close_flush_timeout: Duration,
    /// Hard timeout for `clear_utterance`, `cancel_utterance` (including half-close), and `close`.
    ///
    /// Expiring during `Clear`, `Cancel`, or half-close ends the session fatally with
    /// `ENGINE_FAILURE`, so adapters should dispatch the abort without awaiting a long prefill.
    pub backend_close_timeout: Duration,
    /// Maximum wait for one `append_audio` or `commit_utterance` hook call (must be non-zero).
    /// Expiring drops the hook future and ends the session fatally with `ENGINE_FAILURE`.
    pub backend_io_timeout: Duration,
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
            backend_io_timeout: DEFAULT_BACKEND_IO_TIMEOUT,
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
        if self.backend_io_timeout.is_zero() {
            return Err(invalid("realtime backend_io_timeout must be positive"));
        }
        Ok(())
    }
}

/// Bundle pairing a [`RealtimeSessionBackend`] with its [`RealtimeDriverConfig`] when mounting
/// realtime support on a servicer.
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

/// Outbound response stream returned by `RealtimeService::session`.
///
/// Dropping this stream signals the session driver task immediately so client cancellation
/// (`RST_STREAM`) cancels active backend work and releases the session slot even if the outbound
/// queue is full.
pub struct RealtimeSessionStream {
    rx: mpsc::Receiver<Result<ServerFrame, Status>>,
    terminal_tail: TerminalTail,
    rx_closed: bool,
    disconnect_tx: Option<oneshot::Sender<()>>,
}

impl Drop for RealtimeSessionStream {
    fn drop(&mut self) {
        if let Some(tx) = self.disconnect_tx.take() {
            let _ = tx.send(());
        }
    }
}

impl Stream for RealtimeSessionStream {
    type Item = Result<ServerFrame, Status>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if !self.rx_closed {
            match self.rx.poll_recv(cx) {
                Poll::Ready(Some(item)) => return Poll::Ready(Some(item)),
                Poll::Ready(None) => self.rx_closed = true,
                Poll::Pending => return Poll::Pending,
            }
        }
        Poll::Ready(self.terminal_tail.lock().pop_front())
    }
}

pub(crate) type ReadinessCheck = Arc<dyn Fn() -> bool + Send + Sync>;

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
        Self::for_shared(state.shared(), readiness, mount).map(Some)
    }

    pub(crate) fn for_shared(
        shared: &Shared,
        readiness: ReadinessCheck,
        mount: RealtimeMount,
    ) -> Result<Self, ServicerError> {
        let driver = Self::with_parts(
            mount.backend,
            mount.config,
            Arc::clone(&shared.registry),
            Arc::clone(&shared.metrics),
            shared.engine.load_signal.clone(),
            readiness,
        )?;
        shared.set_realtime(driver.accounting().clone());
        Ok(driver)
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

    /// Wrap this driver in a tonic [`RealtimeServiceServer`] sized to allow one oversized frame
    /// past `max_frame_bytes` through to produce a structured `FRAME_TOO_LARGE` error while still
    /// capping decoded message allocations.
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

    pub(crate) fn capabilities_response(&self) -> GetCapabilitiesResponse {
        let mut response = capabilities_from_worker(&self.inner.capabilities);
        response.ready = self.is_ready_now();
        response
    }

    /// Drive one session over an arbitrary frame stream (used both by `RealtimeService::session`
    /// and deterministic in-process tests without HTTP/2 buffering).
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
        let (tx, rx) = mpsc::channel(self.inner.config.outbound_capacity);
        let (disconnect_tx, disconnect_rx) = oneshot::channel();
        let terminal_tail = Arc::new(Mutex::new(VecDeque::new()));
        // Subscribe before spawning so a `cancel_all()` before the first poll is not missed.
        let shutdown_watch = self.inner.registry.shutdown_receiver();
        let inner = Arc::clone(&self.inner);
        let tail_for_task = Arc::clone(&terminal_tail);
        let out = OutboundQueue::new(
            tx,
            tail_for_task,
            self.inner.config.outbound_control_capacity,
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "session task terminates on RequestRegistry shutdown, disconnect_tx drop when the response stream drops, timeout, or stream end; RAII guards release every slot and byte on drop"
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
        RealtimeSessionStream {
            rx,
            terminal_tail,
            rx_closed: false,
            disconnect_tx: Some(disconnect_tx),
        }
    }
}

#[tonic::async_trait]
impl RealtimeService for RealtimeDriver {
    type SessionStream = RealtimeSessionStream;

    async fn get_capabilities(
        &self,
        _request: Request<GetCapabilitiesRequest>,
    ) -> Result<Response<GetCapabilitiesResponse>, Status> {
        Ok(Response::new(self.capabilities_response()))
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

enum QueuedItem {
    Payload {
        payload: server_frame::Payload,
        /// `Some(gen)` for droppable utterance output (`Partial` / `Final`); `None` for control
        /// frames (`OpenAck`, `Committed`, `Cleared`, `Error`, `Closed`).
        data_generation: Option<u64>,
    },
    Status(Status),
}

enum PushOutcome {
    Ok,
    PeerClosed,
    Overflow,
    SeqOverflow,
}

struct OutboundQueue {
    tx: mpsc::Sender<Result<ServerFrame, Status>>,
    terminal_tail: TerminalTail,
    pending: VecDeque<QueuedItem>,
    max_pending: usize,
    next_seq: Option<u64>,
    peer_closed: bool,
}

impl Drop for OutboundQueue {
    fn drop(&mut self) {
        // Safety net before `tx` drops so buffered terminal frames are never masked as clean EOF.
        self.move_pending_to_tail();
    }
}

impl OutboundQueue {
    fn new(
        tx: mpsc::Sender<Result<ServerFrame, Status>>,
        terminal_tail: TerminalTail,
        control_capacity: usize,
    ) -> Self {
        Self {
            tx,
            terminal_tail,
            pending: VecDeque::new(),
            max_pending: control_capacity.saturating_add(1),
            next_seq: Some(1),
            peer_closed: false,
        }
    }

    fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    fn has_pending_data(&self) -> bool {
        self.pending.iter().any(|item| {
            matches!(
                item,
                QueuedItem::Payload {
                    data_generation: Some(_),
                    ..
                }
            )
        })
    }

    fn can_accept_backend_event_with_capacity(&self, tx_capacity: usize) -> bool {
        !self.peer_closed
            && !self.has_pending_data()
            && self.pending.len().saturating_add(2) < self.max_pending
            && tx_capacity > 0
    }

    fn push_control(&mut self, payload: server_frame::Payload) -> PushOutcome {
        self.push_payload(payload, None)
    }

    fn push_data(&mut self, payload: server_frame::Payload, generation: u64) -> PushOutcome {
        self.push_payload(payload, Some(generation))
    }

    fn push_payload(
        &mut self,
        payload: server_frame::Payload,
        data_generation: Option<u64>,
    ) -> PushOutcome {
        if self.peer_closed {
            return PushOutcome::PeerClosed;
        }
        if self.pending.is_empty() {
            match self.tx.try_reserve() {
                Ok(permit) => {
                    let (outcome, item) = encode_payload(&mut self.next_seq, payload);
                    permit.send(item);
                    return outcome;
                }
                Err(TrySendError::Closed(())) => {
                    self.peer_closed = true;
                    return PushOutcome::PeerClosed;
                }
                Err(TrySendError::Full(())) => {}
            }
        }
        if self.pending.len() >= self.max_pending {
            return PushOutcome::Overflow;
        }
        self.pending.push_back(QueuedItem::Payload {
            payload,
            data_generation,
        });
        PushOutcome::Ok
    }

    fn discard_generation(&mut self, generation: u64) {
        self.pending.retain(|item| {
            !matches!(
                item,
                QueuedItem::Payload {
                    data_generation: Some(gen),
                    ..
                } if *gen == generation
            )
        });
    }

    fn discard_all_data(&mut self) {
        self.pending.retain(|item| {
            !matches!(
                item,
                QueuedItem::Payload {
                    data_generation: Some(_),
                    ..
                }
            )
        });
    }

    fn try_flush_pending(&mut self) -> PushOutcome {
        if self.peer_closed {
            return PushOutcome::PeerClosed;
        }
        while !self.pending.is_empty() {
            match self.tx.try_reserve() {
                Ok(permit) => {
                    let Some(item) = self.pending.pop_front() else {
                        break;
                    };
                    match item {
                        QueuedItem::Payload { payload, .. } => {
                            let (outcome, encoded) = encode_payload(&mut self.next_seq, payload);
                            permit.send(encoded);
                            if !matches!(outcome, PushOutcome::Ok) {
                                return outcome;
                            }
                        }
                        QueuedItem::Status(status) => {
                            permit.send(Err(status));
                        }
                    }
                }
                Err(TrySendError::Closed(())) => {
                    self.peer_closed = true;
                    return PushOutcome::PeerClosed;
                }
                Err(TrySendError::Full(())) => break,
            }
        }
        PushOutcome::Ok
    }

    fn move_pending_to_tail(&mut self) {
        if self.peer_closed || self.pending.is_empty() {
            return;
        }
        let mut tail = self.terminal_tail.lock();
        while let Some(item) = self.pending.pop_front() {
            match item {
                QueuedItem::Payload { payload, .. } => {
                    let (outcome, encoded) = encode_payload(&mut self.next_seq, payload);
                    tail.push_back(encoded);
                    if !matches!(outcome, PushOutcome::Ok) {
                        self.pending.clear();
                        break;
                    }
                }
                QueuedItem::Status(status) => {
                    tail.push_back(Err(status));
                    self.pending.clear();
                    break;
                }
            }
        }
    }

    fn make_room(&mut self, needed: usize) {
        self.discard_all_data();
        while self.pending.len().saturating_add(needed) > self.max_pending {
            if self.pending.pop_front().is_none() {
                break;
            }
        }
    }

    fn queue_terminal_payloads(&mut self, payloads: &[server_frame::Payload], discard_data: bool) {
        if self.peer_closed {
            return;
        }
        if !matches!(self.try_flush_pending(), PushOutcome::Ok) {
            return;
        }
        if discard_data {
            self.make_room(payloads.len());
        }
        for payload in payloads {
            if self.pending.is_empty() {
                match self.tx.try_reserve() {
                    Ok(permit) => {
                        let (outcome, item) = encode_payload(&mut self.next_seq, payload.clone());
                        permit.send(item);
                        if !matches!(outcome, PushOutcome::Ok) {
                            break;
                        }
                        continue;
                    }
                    Err(TrySendError::Closed(())) => {
                        self.peer_closed = true;
                        break;
                    }
                    Err(TrySendError::Full(())) => {}
                }
            }
            if discard_data && self.pending.len() >= self.max_pending {
                break;
            }
            self.pending.push_back(QueuedItem::Payload {
                payload: payload.clone(),
                data_generation: None,
            });
        }
    }

    fn queue_terminal_status(&mut self, status: Status) {
        if self.peer_closed {
            return;
        }
        self.make_room(1);
        if self.pending.is_empty() {
            match self.tx.try_reserve() {
                Ok(permit) => {
                    permit.send(Err(status));
                    return;
                }
                Err(TrySendError::Closed(())) => {
                    self.peer_closed = true;
                    return;
                }
                Err(TrySendError::Full(())) => {}
            }
        }
        if self.pending.len() < self.max_pending {
            self.pending.push_back(QueuedItem::Status(status));
        }
    }

    fn flush_one_owned(
        &mut self,
        permit: Result<mpsc::OwnedPermit<Result<ServerFrame, Status>>, mpsc::error::SendError<()>>,
    ) -> PushOutcome {
        let Ok(permit) = permit else {
            self.peer_closed = true;
            return PushOutcome::PeerClosed;
        };
        let Some(item) = self.pending.pop_front() else {
            return PushOutcome::Ok;
        };
        match item {
            QueuedItem::Payload { payload, .. } => {
                let (outcome, encoded) = encode_payload(&mut self.next_seq, payload);
                permit.send(encoded);
                outcome
            }
            QueuedItem::Status(status) => {
                permit.send(Err(status));
                PushOutcome::Ok
            }
        }
    }

    async fn flush_terminal(
        &mut self,
        disconnect_rx: &mut oneshot::Receiver<()>,
        mut cancel_rx: Option<&mut oneshot::Receiver<CancelReason>>,
        timeout: Duration,
    ) {
        if self.peer_closed || self.pending.is_empty() {
            return;
        }
        if !matches!(self.try_flush_pending(), PushOutcome::Ok) || self.pending.is_empty() {
            return;
        }
        if timeout.is_zero() {
            self.move_pending_to_tail();
            return;
        }
        let deadline = tokio::time::sleep(timeout);
        tokio::pin!(deadline);
        while !self.pending.is_empty() {
            let reserve = self.tx.clone().reserve_owned();
            tokio::select! {
                biased;
                _ = &mut *disconnect_rx => {
                    self.peer_closed = true;
                    self.pending.clear();
                    return;
                }
                () = async {
                    match cancel_rx.as_deref_mut() {
                        Some(rx) => {
                            let _ = rx.await;
                        }
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    self.move_pending_to_tail();
                    return;
                }
                () = &mut deadline => {
                    self.move_pending_to_tail();
                    return;
                }
                permit = reserve => {
                    if !matches!(self.flush_one_owned(permit), PushOutcome::Ok) {
                        self.move_pending_to_tail();
                        return;
                    }
                }
            }
        }
    }
}

fn encode_payload(
    next_seq: &mut Option<u64>,
    payload: server_frame::Payload,
) -> (PushOutcome, Result<ServerFrame, Status>) {
    let Some(seq) = *next_seq else {
        return (
            PushOutcome::SeqOverflow,
            Err(Status::out_of_range("server sequence counter overflow")),
        );
    };
    *next_seq = seq.checked_add(1);
    (
        PushOutcome::Ok,
        Ok(ServerFrame {
            seq,
            payload: Some(payload),
        }),
    )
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

struct SupersededGeneration {
    generation: u64,
    has_appended: bool,
    buffered: AudioReservation,
}

enum PeekedInbound {
    Frame {
        frame: ClientFrame,
        reservation: Option<AudioReservation>,
    },
    /// Replaces a superseded buffered `Commit(generation)` in place so wire order and sequence
    /// numbers stay intact while `active_gen` advances and the reservation waits for the queued
    /// `Cancel`/`Clear` to be confirmed by the backend.
    SupersededCommitAdvance {
        generation: u64,
    },
    ConsumedFrameSeq,
    Status(Status),
    Eof,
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

    fn expected_after(&self, offset: u64) -> Option<u64> {
        self.expected?.checked_add(offset)
    }

    fn advance_one(&mut self) {
        self.expected = self.expected.and_then(|seq| seq.checked_add(1));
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

#[expect(
    clippy::too_many_lines,
    reason = "single-task session state machine keeps lifecycle transitions, RAII guard order, and backpressure invariants in one place"
)]
async fn run_session<S>(
    inner: Arc<DriverInner>,
    mut inbound: S,
    mut out: OutboundQueue,
    mut disconnect_rx: oneshot::Receiver<()>,
    mut shutdown_watch: watch::Receiver<u64>,
    trace_headers: Option<BTreeMap<String, String>>,
    initial_generation: u64,
) where
    S: Stream<Item = Result<ClientFrame, Status>> + Send + Unpin + 'static,
{
    let pending_guard = inner.accounting.enter_pending_open();
    let mut seq = SeqTracker::new();
    let limits = inner.capabilities.limits;
    let max_frame_bytes = usize::try_from(limits.max_frame_bytes).unwrap_or(usize::MAX);
    let setup_deadline = (limits.setup_timeout_ms > 0)
        .then(|| Instant::now() + Duration::from_millis(u64::from(limits.setup_timeout_ms)));

    if inner.registry.is_shutting_down() || shutdown_watch.has_changed().unwrap_or(false) {
        finish_closed_pre_open(
            &inner,
            &mut out,
            &mut disconnect_rx,
            None,
            CloseReason::ServerShutdown,
            "servicer shutting down",
        )
        .await;
        return;
    }

    let open = loop {
        tokio::select! {
            biased;
            _ = &mut disconnect_rx => {
                inner.metrics.realtime_session_closed(RealtimeCloseLabel::ClientDisconnected, None);
                return;
            }
            changed = shutdown_watch.changed() => {
                if changed.is_ok() {
                    finish_closed_pre_open(
                        &inner,
                        &mut out,
                        &mut disconnect_rx,
                        None,
                        CloseReason::ServerShutdown,
                        "servicer shutting down",
                    ).await;
                    return;
                }
            }
            () = sleep_until_opt(setup_deadline) => {
                finish_closed_pre_open(
                    &inner,
                    &mut out,
                    &mut disconnect_rx,
                    None,
                    CloseReason::SetupTimeout,
                    "setup timeout waiting for OpenSession",
                ).await;
                return;
            }
            item = inbound.next() => {
                match item {
                    Some(Ok(frame)) => {
                        if frame.encoded_len() > max_frame_bytes {
                            finish_pre_open_reject(
                                &inner,
                                &mut out,
                                &mut disconnect_rx,
                                ErrorCode::FrameTooLarge,
                                format!("frame encoded size exceeds max_frame_bytes ({max_frame_bytes})"),
                                false,
                                None,
                            ).await;
                            return;
                        }
                        if let Err(message) = seq.check_and_advance(frame.seq) {
                            finish_pre_open_reject(
                                &inner,
                                &mut out,
                                &mut disconnect_rx,
                                ErrorCode::ProtocolViolation,
                                message,
                                false,
                                None,
                            ).await;
                            return;
                        }
                        let Some(payload) = frame.payload else {
                            finish_pre_open_reject(
                                &inner,
                                &mut out,
                                &mut disconnect_rx,
                                ErrorCode::InvalidFrame,
                                "missing ClientFrame payload",
                                false,
                                None,
                            ).await;
                            return;
                        };
                        match payload {
                            client_frame::Payload::Open(open) => break open,
                            client_frame::Payload::Close(close) => {
                                finish_closed_pre_open(
                                    &inner,
                                    &mut out,
                                    &mut disconnect_rx,
                                    None,
                                    CloseReason::ClientRequested,
                                    close.message,
                                ).await;
                                return;
                            }
                            client_frame::Payload::Append(_)
                            | client_frame::Payload::Commit(_)
                            | client_frame::Payload::Clear(_)
                            | client_frame::Payload::Cancel(_) => {
                                finish_pre_open_reject(
                                    &inner,
                                    &mut out,
                                    &mut disconnect_rx,
                                    ErrorCode::NotOpen,
                                    "first frame must be OpenSession",
                                    false,
                                    None,
                                ).await;
                                return;
                            }
                        }
                    }
                    Some(Err(status)) => {
                        debug!(code = ?status.code(), "realtime inbound stream failed before OpenSession");
                        out.queue_terminal_status(status);
                        out.flush_terminal(&mut disconnect_rx, None, inner.config.close_flush_timeout).await;
                        inner.metrics.realtime_session_closed(RealtimeCloseLabel::ClientDisconnected, None);
                        return;
                    }
                    None => {
                        finish_closed_pre_open(
                            &inner,
                            &mut out,
                            &mut disconnect_rx,
                            None,
                            CloseReason::ClientHalfClose,
                            "client half-closed before OpenSession",
                        ).await;
                        return;
                    }
                }
            }
        }
    };

    let (validated, proto_fmt, frame_bytes) = match validate_open(&inner.capabilities, open) {
        Ok(ok) => ok,
        Err((code, message)) => {
            finish_pre_open_reject(
                &inner,
                &mut out,
                &mut disconnect_rx,
                code,
                message,
                false,
                None,
            )
            .await;
            return;
        }
    };

    let retry_after = Some(inner.config.retry_after_ms);
    if !inner.registry.is_accepting() {
        finish_pre_open_reject(
            &inner,
            &mut out,
            &mut disconnect_rx,
            ErrorCode::Draining,
            "servicer is draining",
            true,
            retry_after,
        )
        .await;
        return;
    }
    if inner.registry.is_warming() {
        finish_pre_open_reject(
            &inner,
            &mut out,
            &mut disconnect_rx,
            ErrorCode::WarmingUp,
            "servicer is warming up",
            true,
            retry_after,
        )
        .await;
        return;
    }
    if !(inner.readiness)() || !inner.backend.is_ready() {
        finish_pre_open_reject(
            &inner,
            &mut out,
            &mut disconnect_rx,
            ErrorCode::NotReady,
            "worker realtime service is not ready",
            true,
            retry_after,
        )
        .await;
        return;
    }

    let (registration, mut cancel_rx): (SessionRegistration, oneshot::Receiver<CancelReason>) =
        match inner.registry.register_session(&validated.session_id) {
            Ok(pair) => pair,
            Err(SessionRegisterError::Draining) => {
                finish_pre_open_reject(
                    &inner,
                    &mut out,
                    &mut disconnect_rx,
                    ErrorCode::Draining,
                    "servicer is draining",
                    true,
                    retry_after,
                )
                .await;
                return;
            }
            Err(SessionRegisterError::WarmingUp) => {
                finish_pre_open_reject(
                    &inner,
                    &mut out,
                    &mut disconnect_rx,
                    ErrorCode::WarmingUp,
                    "servicer is warming up",
                    true,
                    retry_after,
                )
                .await;
                return;
            }
            Err(SessionRegisterError::Duplicate) => {
                finish_pre_open_reject(
                    &inner,
                    &mut out,
                    &mut disconnect_rx,
                    ErrorCode::DuplicateOpen,
                    "session_id is already active",
                    false,
                    None,
                )
                .await;
                return;
            }
            Err(SessionRegisterError::Poisoned) => {
                finish_pre_open_reject(
                    &inner,
                    &mut out,
                    &mut disconnect_rx,
                    ErrorCode::Internal,
                    "request registry is poisoned",
                    false,
                    None,
                )
                .await;
                return;
            }
        };

    if inner.registry.is_shutting_down() || shutdown_watch.has_changed().unwrap_or(false) {
        finish_closed_pre_open(
            &inner,
            &mut out,
            &mut disconnect_rx,
            None,
            CloseReason::ServerShutdown,
            "servicer shutting down",
        )
        .await;
        return;
    }

    let Some(slot_guard): Option<SlotGuard> = inner.accounting.try_acquire_slot() else {
        finish_pre_open_reject(
            &inner,
            &mut out,
            &mut disconnect_rx,
            ErrorCode::CapacityExhausted,
            "realtime session slot capacity exhausted",
            true,
            retry_after,
        )
        .await;
        return;
    };

    let (event_tx, event_rx) = mpsc::channel(inner.config.backend_event_capacity);
    let audio_credits =
        RealtimeAudioCredits::new(inner.config.max_pending_commits.saturating_add(4));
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
        offload: inner.offload.clone(),
        audio_credits: audio_credits.clone(),
    };

    let handle = {
        let open_fut = inner.backend.open_session(open_request, event_tx);
        tokio::pin!(open_fut);
        tokio::select! {
            biased;
            _ = &mut disconnect_rx => {
                inner.metrics.realtime_session_closed(RealtimeCloseLabel::ClientDisconnected, None);
                return;
            }
            _ = &mut cancel_rx => {
                finish_closed_pre_open(
                    &inner,
                    &mut out,
                    &mut disconnect_rx,
                    None,
                    CloseReason::ServerShutdown,
                    "servicer shutting down",
                ).await;
                return;
            }
            () = sleep_until_opt(setup_deadline) => {
                finish_closed_pre_open(
                    &inner,
                    &mut out,
                    &mut disconnect_rx,
                    None,
                    CloseReason::SetupTimeout,
                    "setup timeout opening realtime backend session",
                ).await;
                return;
            }
            result = &mut open_fut => match result {
                Ok(handle) => handle,
                Err(error) => {
                    finish_pre_open_reject(
                        &inner,
                        &mut out,
                        &mut disconnect_rx,
                        error.code,
                        error.message,
                        error.retryable,
                        error.retry_after_ms.or_else(|| error.retryable.then_some(inner.config.retry_after_ms)),
                    ).await;
                    return;
                }
            }
        }
    };

    if disconnect_rx.try_recv().is_ok() || out.tx.is_closed() {
        close_backend(
            &handle,
            CloseReason::Cancelled,
            inner.config.backend_close_timeout,
        )
        .await;
        inner
            .metrics
            .realtime_session_closed(RealtimeCloseLabel::ClientDisconnected, None);
        return;
    }

    pending_guard.release();
    let opened_at = Instant::now();
    inner.metrics.realtime_session_opened();
    let active_sessions = inner.accounting.snapshot().open_slots.max(1);

    let ack = server_frame::Payload::OpenAck(OpenAck {
        session_id: validated.session_id,
        protocol_version: validated.protocol_version,
        model_id: inner.capabilities.model_id.clone(),
        model_revision: inner.capabilities.model_revision.clone(),
        engine: inner.capabilities.engine.clone(),
        dp_rank: validated.dp_rank,
        accepted_input_format: Some(proto_fmt),
        initial_generation,
        limits: Some(proto_limits(limits)),
        active_sessions,
        max_sessions: inner.capabilities.max_sessions,
    });
    if !matches!(out.push_control(ack), PushOutcome::Ok) {
        close_backend(
            &handle,
            CloseReason::Cancelled,
            inner.config.backend_close_timeout,
        )
        .await;
        inner.metrics.realtime_session_closed(
            RealtimeCloseLabel::ClientDisconnected,
            Some(opened_at.elapsed()),
        );
        return;
    }

    let max_stashed_events = inner.config.backend_event_capacity.saturating_mul(2).max(4);
    let uncommitted = UncommittedAudio::new(&inner.accounting);
    let mut active = ActiveSession {
        inner,
        inbound,
        peeked_inbound: VecDeque::new(),
        handle,
        out,
        seq,
        disconnect_rx,
        cancel_rx,
        _registration: registration,
        _slot: slot_guard,
        proto_fmt,
        frame_bytes,
        limits,
        max_frame_bytes,
        include_provisional: validated.include_provisional_partials,
        opened_at,
        active_gen: initial_generation,
        uncommitted,
        in_flight: None,
        pending_commits: VecDeque::new(),
        superseded_generations: Vec::new(),
        last_completed: None,
        client_eof: false,
        event_rx,
        event_rx_closed: false,
        audio_credits,
        stashed_events: VecDeque::new(),
        max_stashed_events,
    };
    active.drive().await;
}

struct ActiveSession<S> {
    inner: Arc<DriverInner>,
    inbound: S,
    peeked_inbound: VecDeque<PeekedInbound>,
    handle: Arc<dyn RealtimeSessionHandle>,
    out: OutboundQueue,
    seq: SeqTracker,
    disconnect_rx: oneshot::Receiver<()>,
    cancel_rx: oneshot::Receiver<CancelReason>,
    _registration: SessionRegistration,
    _slot: SlotGuard,
    proto_fmt: ProtoAudioFormat,
    frame_bytes: u64,
    limits: RealtimeSessionLimits,
    max_frame_bytes: usize,
    include_provisional: bool,
    opened_at: Instant,
    active_gen: u64,
    uncommitted: UncommittedAudio,
    in_flight: Option<InFlightUtterance>,
    pending_commits: VecDeque<PendingCommit>,
    superseded_generations: Vec<SupersededGeneration>,
    last_completed: Option<u64>,
    client_eof: bool,
    event_rx: mpsc::Receiver<RealtimeBackendEvent>,
    event_rx_closed: bool,
    audio_credits: RealtimeAudioCredits,
    stashed_events: VecDeque<RealtimeBackendEvent>,
    max_stashed_events: usize,
}

enum Step {
    Continue,
    Exit,
}

impl<S> ActiveSession<S>
where
    S: Stream<Item = Result<ClientFrame, Status>> + Send + Unpin + 'static,
{
    fn has_committed_work(&self) -> bool {
        self.in_flight.is_some() || !self.pending_commits.is_empty()
    }

    fn oldest_live_gen(&self) -> u64 {
        [
            self.in_flight.as_ref().map(|flight| flight.generation),
            self.pending_commits.front().map(|commit| commit.generation),
            self.superseded_generations
                .first()
                .map(|entry| entry.generation),
            Some(self.active_gen),
        ]
        .into_iter()
        .flatten()
        .min()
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
        for entry in &self.superseded_generations {
            total = total.checked_add(entry.buffered.bytes())?;
        }
        total = total.checked_add(self.uncommitted.buffered.bytes())?;
        for item in &self.peeked_inbound {
            if let PeekedInbound::Frame {
                reservation: Some(reservation),
                ..
            } = item
            {
                total = total.checked_add(reservation.bytes())?;
            }
        }
        total.checked_add(extra_bytes)
    }

    fn next_idle_deadline(&self) -> Option<Instant> {
        if !self.has_committed_work() && !self.client_eof && self.limits.idle_timeout_ms > 0 {
            Some(Instant::now() + Duration::from_millis(u64::from(self.limits.idle_timeout_ms)))
        } else {
            None
        }
    }

    async fn drive(&mut self) {
        let mut idle_deadline = self.next_idle_deadline();
        loop {
            self.drain_audio_credits();
            match self.out.try_flush_pending() {
                PushOutcome::Ok => {}
                PushOutcome::PeerClosed => {
                    self.abort_for_disconnect().await;
                    return;
                }
                PushOutcome::Overflow | PushOutcome::SeqOverflow => {
                    self.abort_for_protocol_limit().await;
                    return;
                }
            }
            if let Some(peeked) = self.peeked_inbound.pop_front() {
                if matches!(
                    self.handle_inbound_item(peeked, &mut idle_deadline).await,
                    Step::Exit
                ) {
                    return;
                }
                continue;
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
            // Snapshot `tx.capacity()` once so stashed-event handling and `select!` cannot disagree.
            let tx_capacity = self.out.tx.capacity();
            let can_accept = !self.out.has_pending()
                && self.out.can_accept_backend_event_with_capacity(tx_capacity);
            if can_accept {
                if let Some(event) = self.stashed_events.pop_front() {
                    if matches!(
                        self.handle_backend_event(event, &mut idle_deadline).await,
                        Step::Exit
                    ) {
                        return;
                    }
                    continue;
                }
            }
            if self.event_rx_closed && self.stashed_events.is_empty() {
                self.finish_fatal(
                    ErrorCode::EngineFailure,
                    "backend closed realtime event stream",
                    self.in_flight.as_ref().map(|flight| flight.generation),
                    String::new(),
                )
                .await;
                return;
            }
            if !self.has_committed_work()
                && !self.client_eof
                && idle_deadline.is_none()
                && self.limits.idle_timeout_ms > 0
            {
                idle_deadline = self.next_idle_deadline();
            }
            let (await_capacity, poll_events) = drive_select_flags(
                self.out.peer_closed,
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
                () = self.audio_credits.notified() => {
                    self.drain_audio_credits();
                }
                permit = self.out.tx.clone().reserve_owned(), if await_capacity => {
                    if self.out.has_pending() {
                        match self.out.flush_one_owned(permit) {
                            PushOutcome::Ok => {}
                            PushOutcome::PeerClosed => {
                                self.abort_for_disconnect().await;
                                return;
                            }
                            PushOutcome::Overflow | PushOutcome::SeqOverflow => {
                                self.abort_for_protocol_limit().await;
                                return;
                            }
                        }
                    } else if permit.is_err() {
                        self.out.peer_closed = true;
                        self.abort_for_disconnect().await;
                        return;
                    }
                }
                item = self.inbound.next(), if poll_inbound => {
                    let peeked = match item {
                        Some(Ok(frame)) => PeekedInbound::Frame {
                            frame,
                            reservation: None,
                        },
                        Some(Err(status)) => PeekedInbound::Status(status),
                        None => PeekedInbound::Eof,
                    };
                    if matches!(self.handle_inbound_item(peeked, &mut idle_deadline).await, Step::Exit) {
                        return;
                    }
                }
                event = self.event_rx.recv(), if poll_events => {
                    match event {
                        Some(event) => {
                            if matches!(self.handle_backend_event(event, &mut idle_deadline).await, Step::Exit) {
                                return;
                            }
                        }
                        None => {
                            self.event_rx_closed = true;
                        }
                    }
                }
                () = sleep_until_opt(idle_deadline), if idle_deadline.is_some() => {
                    self.cancel_all_work(RealtimeUtteranceOutcome::Aborted).await;
                    close_backend(&self.handle, CloseReason::IdleTimeout, self.inner.config.backend_close_timeout).await;
                    self.finish_closed(CloseReason::IdleTimeout, "session idle timeout").await;
                    return;
                }
            }
        }
    }

    async fn handle_inbound_item(
        &mut self,
        item: PeekedInbound,
        idle_deadline: &mut Option<Instant>,
    ) -> Step {
        match item {
            PeekedInbound::Frame { frame, reservation } => {
                self.handle_client_frame(frame, reservation, idle_deadline)
                    .await
            }
            PeekedInbound::SupersededCommitAdvance { generation } => {
                self.seq.advance_one();
                if self.active_gen == generation {
                    let Some(next_gen) = generation.checked_add(1) else {
                        self.finish_fatal(
                            ErrorCode::ProtocolViolation,
                            "utterance_generation counter overflow",
                            Some(generation),
                            String::new(),
                        )
                        .await;
                        return Step::Exit;
                    };
                    let moved = std::mem::replace(
                        &mut self.uncommitted,
                        UncommittedAudio::new(&self.inner.accounting),
                    );
                    self.superseded_generations.push(SupersededGeneration {
                        generation,
                        has_appended: moved.has_appended,
                        buffered: moved.buffered,
                    });
                    self.active_gen = next_gen;
                }
                Step::Continue
            }
            PeekedInbound::ConsumedFrameSeq => {
                self.seq.advance_one();
                Step::Continue
            }
            PeekedInbound::Status(status) => {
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
                Step::Exit
            }
            PeekedInbound::Eof => self.handle_client_eof(idle_deadline).await,
        }
    }

    async fn handle_client_frame(
        &mut self,
        frame: ClientFrame,
        reservation: Option<AudioReservation>,
        idle_deadline: &mut Option<Instant>,
    ) -> Step {
        if frame.encoded_len() > self.max_frame_bytes {
            self.finish_fatal(
                ErrorCode::FrameTooLarge,
                format!(
                    "frame encoded size exceeds max_frame_bytes ({})",
                    self.max_frame_bytes
                ),
                None,
                String::new(),
            )
            .await;
            return Step::Exit;
        }
        if let Err(message) = self.seq.check_and_advance(frame.seq) {
            self.finish_fatal(ErrorCode::ProtocolViolation, message, None, String::new())
                .await;
            return Step::Exit;
        }
        let Some(payload) = frame.payload else {
            self.finish_fatal(
                ErrorCode::InvalidFrame,
                "missing ClientFrame payload",
                None,
                String::new(),
            )
            .await;
            return Step::Exit;
        };
        if !self.has_committed_work() {
            *idle_deadline = self.next_idle_deadline();
        }
        match payload {
            client_frame::Payload::Open(_) => {
                self.finish_fatal(
                    ErrorCode::DuplicateOpen,
                    "duplicate OpenSession on already-open stream",
                    None,
                    String::new(),
                )
                .await;
                Step::Exit
            }
            client_frame::Payload::Append(append) => self.handle_append(append, reservation).await,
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
                let reason = CloseReason::try_from(close.reason)
                    .ok()
                    .filter(|&r| r != CloseReason::Unspecified)
                    .unwrap_or(CloseReason::ClientRequested);
                self.cancel_all_work(RealtimeUtteranceOutcome::Aborted)
                    .await;
                close_backend(
                    &self.handle,
                    reason,
                    self.inner.config.backend_close_timeout,
                )
                .await;
                self.finish_closed(reason, close.message).await;
                Step::Exit
            }
        }
    }

    async fn handle_append(
        &mut self,
        append: AudioAppend,
        reservation: Option<AudioReservation>,
    ) -> Step {
        if append.utterance_generation != self.active_gen {
            self.finish_fatal(
                ErrorCode::StaleGeneration,
                format!(
                    "expected generation {}, got {}",
                    self.active_gen, append.utterance_generation
                ),
                Some(append.utterance_generation),
                String::new(),
            )
            .await;
            return Step::Exit;
        }
        let samples = match validate_pcm_chunk(
            &append.pcm,
            &self.proto_fmt,
            self.limits.max_audio_chunk_bytes,
        ) {
            Ok(samples) => samples,
            Err(message) => {
                let code = if append.pcm.len() > self.limits.max_audio_chunk_bytes as usize {
                    ErrorCode::FrameTooLarge
                } else {
                    ErrorCode::InvalidAudioData
                };
                self.finish_fatal(
                    code,
                    message,
                    Some(append.utterance_generation),
                    String::new(),
                )
                .await;
                return Step::Exit;
            }
        };
        let current_samples = self.uncommitted.samples;
        if append.sample_offset != current_samples {
            self.finish_fatal(
                ErrorCode::InvalidAudioData,
                format!(
                    "sample_offset mismatch: expected {current_samples}, got {}",
                    append.sample_offset
                ),
                Some(append.utterance_generation),
                String::new(),
            )
            .await;
            return Step::Exit;
        }
        let Some(new_samples) = current_samples.checked_add(samples) else {
            self.finish_fatal(
                ErrorCode::UtteranceTooLong,
                "utterance sample count overflow",
                Some(append.utterance_generation),
                String::new(),
            )
            .await;
            return Step::Exit;
        };
        if self.limits.max_utterance_duration_ms > 0
            && exceeds_duration_ms(
                new_samples,
                self.proto_fmt.sample_rate_hz,
                self.limits.max_utterance_duration_ms,
            )
        {
            self.finish_fatal(
                ErrorCode::UtteranceTooLong,
                "utterance exceeds max_utterance_duration_ms",
                Some(append.utterance_generation),
                String::new(),
            )
            .await;
            return Step::Exit;
        }

        // Apply ready AudioConsumed credits before checking buffer limits, regardless of backpressure.
        self.drain_ready_backend_events();

        let chunk_bytes = append.pcm.len() as u64;
        let Some(session_bytes) = self.total_session_buffered_bytes(chunk_bytes) else {
            self.finish_fatal(
                ErrorCode::BufferExceeded,
                "session audio buffer limit exceeded",
                Some(append.utterance_generation),
                String::new(),
            )
            .await;
            return Step::Exit;
        };
        let session_buffered_samples = session_bytes / self.frame_bytes;
        if session_bytes > self.limits.max_buffered_bytes
            || exceeds_duration_ms(
                session_buffered_samples,
                self.proto_fmt.sample_rate_hz,
                self.limits.max_buffered_audio_ms,
            )
        {
            self.finish_fatal(
                ErrorCode::BufferExceeded,
                "session audio buffer limit exceeded",
                Some(append.utterance_generation),
                String::new(),
            )
            .await;
            return Step::Exit;
        }

        let prev_ms = samples_to_ms(current_samples, self.proto_fmt.sample_rate_hz);
        let next_ms = samples_to_ms(new_samples, self.proto_fmt.sample_rate_hz);
        let delta_ms = next_ms.saturating_sub(prev_ms);
        if let Some(reserved) = reservation {
            self.uncommitted.buffered.absorb(reserved);
        } else if !self.uncommitted.buffered.try_reserve(chunk_bytes, delta_ms) {
            self.finish_fatal_with_reason(
                ErrorCode::BufferExceeded,
                CloseReason::SessionLimitExceeded,
                "worker aggregate realtime audio buffer budget exceeded",
                Some(append.utterance_generation),
                String::new(),
            )
            .await;
            return Step::Exit;
        }

        let generation = append.utterance_generation;
        let prev_has_appended = self.uncommitted.has_appended;
        self.uncommitted.has_appended = true;
        let chunk = RealtimeAudioChunk {
            utterance_generation: generation,
            pcm: append.pcm,
            sample_offset: append.sample_offset,
            sample_count: samples,
        };
        let handle = Arc::clone(&self.handle);
        match self
            .call_backend_io(generation, false, samples, handle.append_audio(chunk))
            .await
        {
            IoCall::Done(Ok(())) => {
                self.uncommitted.samples = new_samples;
                self.inner.metrics.realtime_audio_bytes(chunk_bytes);
                Step::Continue
            }
            IoCall::Done(Err(error)) => {
                self.uncommitted.buffered.release(chunk_bytes, delta_ms);
                self.uncommitted.has_appended = prev_has_appended;
                self.handle_post_open_backend_error(error).await
            }
            IoCall::Interrupted => Step::Continue,
            IoCall::Exited => Step::Exit,
        }
    }

    async fn handle_commit(
        &mut self,
        commit: CommitUtterance,
        idle_deadline: &mut Option<Instant>,
    ) -> Step {
        if let Err(message) = validate_item_id(&commit.item_id) {
            self.finish_fatal(
                ErrorCode::InvalidFrame,
                message,
                Some(commit.utterance_generation),
                String::new(),
            )
            .await;
            return Step::Exit;
        }
        if commit.utterance_generation != self.active_gen {
            self.finish_fatal(
                ErrorCode::StaleGeneration,
                format!(
                    "expected generation {}, got {}",
                    self.active_gen, commit.utterance_generation
                ),
                Some(commit.utterance_generation),
                String::new(),
            )
            .await;
            return Step::Exit;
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
                    Some(commit.utterance_generation),
                    String::new(),
                )
                .await;
        }
        if commit.total_samples != samples {
            self.finish_fatal(
                ErrorCode::InvalidAudioData,
                format!(
                    "total_samples mismatch: expected {samples}, got {}",
                    commit.total_samples
                ),
                Some(commit.utterance_generation),
                String::new(),
            )
            .await;
            return Step::Exit;
        }
        if self.in_flight.is_some()
            && self.pending_commits.len() >= self.inner.config.max_pending_commits
        {
            return self
                .emit_non_fatal(
                    ErrorCode::InvalidState,
                    "queued committed utterances limit reached",
                    Some(commit.utterance_generation),
                    String::new(),
                )
                .await;
        }
        let Some(next_gen) = self.active_gen.checked_add(1) else {
            self.finish_fatal(
                ErrorCode::ProtocolViolation,
                "utterance_generation counter overflow",
                Some(self.active_gen),
                String::new(),
            )
            .await;
            return Step::Exit;
        };

        let generation = self.active_gen;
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
        if matches!(self.push_control_or_exit(committed).await, Step::Exit) {
            return Step::Exit;
        }
        if self.in_flight.is_none() {
            return self.dispatch_next_commit(idle_deadline).await;
        }
        Step::Continue
    }

    async fn dispatch_next_commit(&mut self, idle_deadline: &mut Option<Instant>) -> Step {
        while self.in_flight.is_none() {
            if matches!(
                self.finish_if_backend_failed(self.stashed_events.is_empty())
                    .await,
                Step::Exit
            ) {
                return Step::Exit;
            }
            let Some(next) = self.pending_commits.pop_front() else {
                break;
            };
            if let Some(error) = self.take_stashed_error_for(next.generation) {
                self.inner.metrics.realtime_utterance(
                    RealtimeUtteranceOutcome::Error,
                    Some(next.committed_at.elapsed()),
                );
                self.out.discard_generation(next.generation);
                self.drain_fenced_backend_events();
                if matches!(self.handle_post_open_backend_error(error).await, Step::Exit) {
                    return Step::Exit;
                }
                continue;
            }
            let processing = self.inner.accounting.enter_processing();
            let request = RealtimeCommitRequest {
                utterance_generation: next.generation,
                item_id: next.item_id.clone(),
                total_samples: next.samples,
                audio_duration_ms: next.duration_ms,
            };
            let generation = next.generation;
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

            let handle = Arc::clone(&self.handle);
            match self
                .call_backend_io(generation, true, 0, handle.commit_utterance(request))
                .await
            {
                IoCall::Done(Ok(())) | IoCall::Interrupted => break,
                IoCall::Exited => return Step::Exit,
                IoCall::Done(Err(mut error)) => {
                    let elapsed = self
                        .in_flight
                        .take()
                        .map(|flight| flight.committed_at.elapsed());
                    self.inner
                        .metrics
                        .realtime_utterance(RealtimeUtteranceOutcome::Error, elapsed);
                    if error.utterance_generation.is_none() {
                        error.utterance_generation = Some(generation);
                    }
                    if matches!(self.handle_post_open_backend_error(error).await, Step::Exit) {
                        return Step::Exit;
                    }
                }
            }
        }
        if !self.has_committed_work() && self.client_eof {
            if matches!(self.finish_if_backend_failed(true).await, Step::Exit) {
                return Step::Exit;
            }
            close_backend(
                &self.handle,
                CloseReason::ClientHalfClose,
                self.inner.config.backend_close_timeout,
            )
            .await;
            self.finish_closed_graceful(
                CloseReason::ClientHalfClose,
                "client half-closed after commit",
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
        let oldest_live = self.oldest_live_gen();
        if target_gen < oldest_live || target_gen > self.active_gen {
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
            let Some(next_gen) = self.active_gen.checked_add(1) else {
                self.finish_fatal(
                    ErrorCode::ProtocolViolation,
                    "utterance_generation counter overflow",
                    Some(target_gen),
                    String::new(),
                )
                .await;
                return Step::Exit;
            };
            next_gen
        } else {
            self.active_gen
        };

        // Confirm with the backend before releasing reservations or advancing `active_gen`.
        let handle = Arc::clone(&self.handle);
        match self
            .call_backend_control(handle.clear_utterance(target_gen))
            .await
        {
            ControlResult::Done(Ok(())) => {}
            ControlResult::Done(Err(error)) => {
                self.finish_fatal(
                    error.code,
                    error.message,
                    error.utterance_generation.or(Some(target_gen)),
                    error.engine_request_id,
                )
                .await;
                return Step::Exit;
            }
            ControlResult::Timeout => {
                self.finish_fatal(
                    ErrorCode::EngineFailure,
                    "backend clear_utterance timed out",
                    Some(target_gen),
                    String::new(),
                )
                .await;
                return Step::Exit;
            }
            ControlResult::Exited => return Step::Exit,
        }

        let mut discarded = 0u64;
        if let Some(flight) = self
            .in_flight
            .take_if(|flight| flight.generation <= target_gen)
        {
            discarded = discarded.saturating_add(flight.samples);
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
                discarded = discarded.saturating_add(commit.samples);
                self.out.discard_generation(commit.generation);
                self.inner.metrics.realtime_utterance(
                    RealtimeUtteranceOutcome::Cleared,
                    Some(commit.committed_at.elapsed()),
                );
            }
        }
        self.superseded_generations.retain(|entry| {
            if entry.generation <= target_gen {
                self.out.discard_generation(entry.generation);
                self.inner
                    .metrics
                    .realtime_utterance(RealtimeUtteranceOutcome::Cleared, None);
                false
            } else {
                true
            }
        });
        if matches_active {
            discarded = discarded.saturating_add(self.uncommitted.reset());
            self.out.discard_generation(target_gen);
            self.active_gen = next_active;
        }
        self.drain_fenced_backend_events();

        let cleared = server_frame::Payload::Cleared(UtteranceCleared {
            utterance_generation: target_gen,
            next_generation: self.active_gen,
            discarded_samples: discarded,
        });
        if matches!(self.push_control_or_exit(cleared).await, Step::Exit) {
            return Step::Exit;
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
        let matches_in_flight = self
            .in_flight
            .as_ref()
            .is_some_and(|flight| flight.generation == target_gen);
        let matches_pending = self
            .pending_commits
            .iter()
            .any(|commit| commit.generation == target_gen);
        let matches_superseded = self
            .superseded_generations
            .iter()
            .any(|entry| entry.generation == target_gen);
        let matches_active = target_gen == self.active_gen;
        if !matches_in_flight && !matches_pending && !matches_superseded && !matches_active {
            return self
                .emit_non_fatal(
                    ErrorCode::StaleGeneration,
                    "stale or future cancel generation",
                    Some(target_gen),
                    String::new(),
                )
                .await;
        }
        let next_active = if matches_active {
            let Some(next_gen) = self.active_gen.checked_add(1) else {
                self.finish_fatal(
                    ErrorCode::ProtocolViolation,
                    "utterance_generation counter overflow",
                    Some(target_gen),
                    String::new(),
                )
                .await;
                return Step::Exit;
            };
            next_gen
        } else {
            self.active_gen
        };

        // Confirm with the backend before releasing reservations or advancing `active_gen`.
        let handle = Arc::clone(&self.handle);
        match self
            .call_backend_control(handle.cancel_utterance(target_gen))
            .await
        {
            ControlResult::Done(Ok(())) => {}
            ControlResult::Done(Err(error)) => {
                self.finish_fatal(
                    error.code,
                    error.message,
                    error.utterance_generation.or(Some(target_gen)),
                    error.engine_request_id,
                )
                .await;
                return Step::Exit;
            }
            ControlResult::Timeout => {
                self.finish_fatal(
                    ErrorCode::EngineFailure,
                    "backend cancel_utterance timed out",
                    Some(target_gen),
                    String::new(),
                )
                .await;
                return Step::Exit;
            }
            ControlResult::Exited => return Step::Exit,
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
        } else if let Some(pos) = self
            .superseded_generations
            .iter()
            .position(|entry| entry.generation == target_gen)
        {
            self.superseded_generations.remove(pos);
            self.inner
                .metrics
                .realtime_utterance(RealtimeUtteranceOutcome::Cancelled, None);
        }
        self.out.discard_generation(target_gen);
        self.drain_fenced_backend_events();

        if matches!(
            self.emit_non_fatal(
                ErrorCode::Cancelled,
                reason,
                Some(target_gen),
                String::new(),
            )
            .await,
            Step::Exit
        ) {
            return Step::Exit;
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
        if self.uncommitted.has_appended {
            let uncommitted_gen = self.active_gen;
            let handle = Arc::clone(&self.handle);
            match self
                .call_backend_control(handle.cancel_utterance(uncommitted_gen))
                .await
            {
                ControlResult::Done(Ok(())) => {
                    self.uncommitted.reset();
                    self.out.discard_generation(uncommitted_gen);
                    if let Some(next_gen) = uncommitted_gen.checked_add(1) {
                        self.active_gen = next_gen;
                    }
                    self.drain_fenced_backend_events();
                }
                ControlResult::Done(Err(error)) => {
                    self.uncommitted.has_appended = false;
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
                    self.finish_fatal(
                        ErrorCode::EngineFailure,
                        "backend cancel_utterance timed out on half-close",
                        Some(uncommitted_gen),
                        String::new(),
                    )
                    .await;
                    return Step::Exit;
                }
                ControlResult::Exited => return Step::Exit,
            }
        }
        while let Some(entry) = self.superseded_generations.first() {
            let generation = entry.generation;
            let has_appended = entry.has_appended;
            if has_appended {
                let handle = Arc::clone(&self.handle);
                match self
                    .call_backend_control(handle.cancel_utterance(generation))
                    .await
                {
                    ControlResult::Done(Ok(())) => {}
                    ControlResult::Done(Err(error)) => {
                        self.superseded_generations[0].has_appended = false;
                        self.finish_fatal(
                            error.code,
                            error.message,
                            error.utterance_generation.or(Some(generation)),
                            error.engine_request_id,
                        )
                        .await;
                        return Step::Exit;
                    }
                    ControlResult::Timeout => {
                        self.superseded_generations[0].has_appended = false;
                        self.finish_fatal(
                            ErrorCode::EngineFailure,
                            "backend cancel_utterance timed out on half-close",
                            Some(generation),
                            String::new(),
                        )
                        .await;
                        return Step::Exit;
                    }
                    ControlResult::Exited => return Step::Exit,
                }
            }
            self.superseded_generations.remove(0);
            self.out.discard_generation(generation);
            self.drain_fenced_backend_events();
        }
        if !self.has_committed_work() {
            if matches!(self.finish_if_backend_failed(true).await, Step::Exit) {
                return Step::Exit;
            }
            close_backend(
                &self.handle,
                CloseReason::ClientHalfClose,
                self.inner.config.backend_close_timeout,
            )
            .await;
            self.finish_closed_graceful(CloseReason::ClientHalfClose, "client half-closed")
                .await;
            return Step::Exit;
        }
        Step::Continue
    }

    fn build_partial_payload(
        &mut self,
        partial: RealtimePartialEvent,
    ) -> Result<PartialPayload, FatalEventError> {
        if partial.kind == PartialKind::Unspecified
            || (!self.include_provisional && partial.kind != PartialKind::StableDelta)
        {
            return Ok(None);
        }
        let generation = partial.utterance_generation;
        let partial_seq = if let Some(flight) = self
            .in_flight
            .as_mut()
            .filter(|flight| flight.generation == generation)
        {
            flight.partial_seq.checked_add(1).inspect(|&next| {
                flight.partial_seq = next;
            })
        } else if let Some(commit) = self
            .pending_commits
            .iter_mut()
            .find(|commit| commit.generation == generation)
        {
            commit.partial_seq.checked_add(1).inspect(|&next| {
                commit.partial_seq = next;
            })
        } else if generation == self.active_gen {
            self.uncommitted
                .partial_seq
                .checked_add(1)
                .inspect(|&next| {
                    self.uncommitted.partial_seq = next;
                })
        } else {
            self.inner.metrics.realtime_stale_event_dropped();
            return Ok(None);
        };
        let Some(partial_seq) = partial_seq else {
            return Err((
                ErrorCode::ProtocolViolation,
                "partial_seq counter overflow",
                generation,
                partial.engine_request_id,
            ));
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
        Ok(Some((payload, generation)))
    }

    fn build_final_payload(
        &mut self,
        mut final_ev: RealtimeFinalEvent,
    ) -> Option<(server_frame::Payload, u64)> {
        let Some(flight) = self
            .in_flight
            .take_if(|flight| flight.generation == final_ev.utterance_generation)
        else {
            self.inner.metrics.realtime_stale_event_dropped();
            return None;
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
        Some((payload, generation))
    }

    fn apply_non_fatal_backend_error(
        &mut self,
        error: RealtimeBackendError,
    ) -> Option<server_frame::Payload> {
        if let Some(generation) = error.utterance_generation {
            if let Some(flight) = self
                .in_flight
                .take_if(|flight| flight.generation == generation)
            {
                self.inner.metrics.realtime_utterance(
                    RealtimeUtteranceOutcome::Error,
                    Some(flight.committed_at.elapsed()),
                );
            } else if let Some(pos) = self
                .pending_commits
                .iter()
                .position(|commit| commit.generation == generation)
            {
                if let Some(commit) = self.pending_commits.remove(pos) {
                    self.inner.metrics.realtime_utterance(
                        RealtimeUtteranceOutcome::Error,
                        Some(commit.committed_at.elapsed()),
                    );
                }
            } else if generation != self.active_gen {
                self.inner.metrics.realtime_stale_event_dropped();
                return None;
            }
        }
        Some(server_frame::Payload::Error(SessionError {
            code: error.code as i32,
            message: error.message,
            fatal: false,
            retryable: false,
            retry_after_ms: None,
            utterance_generation: error.utterance_generation,
            engine_request_id: error.engine_request_id,
        }))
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
        } else if let Some(entry) = self
            .superseded_generations
            .iter_mut()
            .find(|entry| entry.generation == utterance_generation)
        {
            entry.buffered.release(bytes, audio_ms);
        } else if utterance_generation == self.active_gen {
            self.uncommitted.buffered.release(bytes, audio_ms);
        }
    }

    async fn handle_backend_event(
        &mut self,
        event: RealtimeBackendEvent,
        idle_deadline: &mut Option<Instant>,
    ) -> Step {
        match event {
            RealtimeBackendEvent::Partial(partial) => match self.build_partial_payload(partial) {
                Ok(Some((payload, generation))) => {
                    self.push_data_or_exit(payload, generation).await
                }
                Ok(None) => Step::Continue,
                Err((code, message, generation, req_id)) => {
                    self.finish_fatal(code, message, Some(generation), req_id)
                        .await;
                    Step::Exit
                }
            },
            RealtimeBackendEvent::Final(final_ev) => {
                let Some((payload, generation)) = self.build_final_payload(final_ev) else {
                    return Step::Continue;
                };
                if matches!(
                    self.push_data_or_exit(payload, generation).await,
                    Step::Exit
                ) {
                    return Step::Exit;
                }
                if !self.has_committed_work() && idle_deadline.is_none() {
                    *idle_deadline = self.next_idle_deadline();
                }
                Step::Continue
            }
            RealtimeBackendEvent::AudioConsumed {
                utterance_generation,
                bytes,
                audio_ms,
            } => {
                self.apply_audio_consumed(utterance_generation, bytes, audio_ms);
                Step::Continue
            }
            RealtimeBackendEvent::Error(error) => {
                if !error.fatal {
                    if let Some(payload) = self.apply_non_fatal_backend_error(error) {
                        if matches!(self.push_control_or_exit(payload).await, Step::Exit) {
                            return Step::Exit;
                        }
                        // Only set when none is active so backend errors cannot extend idle time.
                        if !self.has_committed_work() && idle_deadline.is_none() {
                            *idle_deadline = self.next_idle_deadline();
                        }
                    }
                    return Step::Continue;
                }
                self.handle_post_open_backend_error(error).await
            }
        }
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

    fn ingest_backend_event(&mut self, event: RealtimeBackendEvent) {
        if let RealtimeBackendEvent::AudioConsumed {
            utterance_generation,
            bytes,
            audio_ms,
        } = event
        {
            self.apply_audio_consumed(utterance_generation, bytes, audio_ms);
            return;
        }
        if self.is_fenced_event(&event) {
            self.inner.metrics.realtime_stale_event_dropped();
            return;
        }
        self.stashed_events.push_back(event);
    }

    fn drain_audio_credits(&mut self) {
        for (generation, bytes, audio_ms) in self.audio_credits.drain() {
            self.apply_audio_consumed(generation, bytes, audio_ms);
        }
    }

    fn drain_ready_backend_events(&mut self) {
        self.drain_audio_credits();
        while !self.event_rx_closed && self.stashed_events.len() < self.max_stashed_events {
            match self.event_rx.try_recv() {
                Ok(event) => self.ingest_backend_event(event),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.event_rx_closed = true;
                    break;
                }
            }
        }
    }

    fn take_fatal_stashed(&mut self) -> Option<RealtimeBackendError> {
        let pos = self
            .stashed_events
            .iter()
            .position(|event| matches!(event, RealtimeBackendEvent::Error(error) if error.fatal))?;
        match self.stashed_events.remove(pos) {
            Some(RealtimeBackendEvent::Error(error)) => Some(error),
            _ => None,
        }
    }

    fn take_stashed_error_for(&mut self, generation: u64) -> Option<RealtimeBackendError> {
        let pos = self.stashed_events.iter().position(|event| {
            matches!(
                event,
                RealtimeBackendEvent::Error(error)
                    if !error.fatal && error.utterance_generation == Some(generation)
            )
        })?;
        match self.stashed_events.remove(pos) {
            Some(RealtimeBackendEvent::Error(error)) => Some(error),
            _ => None,
        }
    }

    async fn finish_if_backend_failed(&mut self, treat_closed_as_fatal: bool) -> Step {
        self.drain_ready_backend_events();
        if let Some(error) = self.take_fatal_stashed() {
            self.finish_fatal(
                error.code,
                error.message,
                error.utterance_generation,
                error.engine_request_id,
            )
            .await;
            return Step::Exit;
        }
        if treat_closed_as_fatal && self.event_rx_closed {
            self.finish_fatal(
                ErrorCode::EngineFailure,
                "backend closed realtime event stream",
                self.in_flight.as_ref().map(|flight| flight.generation),
                String::new(),
            )
            .await;
            return Step::Exit;
        }
        Step::Continue
    }

    fn drain_fenced_backend_events(&mut self) {
        let mut kept = VecDeque::with_capacity(self.stashed_events.len());
        while let Some(event) = self.stashed_events.pop_front() {
            if self.is_fenced_event(&event) {
                if !matches!(event, RealtimeBackendEvent::AudioConsumed { .. }) {
                    self.inner.metrics.realtime_stale_event_dropped();
                }
            } else {
                kept.push_back(event);
            }
        }
        self.stashed_events = kept;
        self.drain_ready_backend_events();
    }

    fn is_fenced_event(&self, event: &RealtimeBackendEvent) -> bool {
        match event {
            RealtimeBackendEvent::Partial(partial) => {
                !self.is_live_generation(partial.utterance_generation)
            }
            RealtimeBackendEvent::Final(final_ev) => !self
                .in_flight
                .as_ref()
                .is_some_and(|flight| flight.generation == final_ev.utterance_generation),
            RealtimeBackendEvent::AudioConsumed {
                utterance_generation,
                ..
            } => !self.is_live_generation(*utterance_generation),
            RealtimeBackendEvent::Error(error) => {
                !error.fatal
                    && error
                        .utterance_generation
                        .is_some_and(|gen| !self.is_live_generation(gen))
            }
        }
    }

    fn is_fenced_by_peeked_inbound(
        &self,
        generation: u64,
        op_gen: u64,
        is_commit: bool,
        op_samples: u64,
    ) -> bool {
        let mut proj = self.initial_projected_state(is_commit, op_samples);
        if !proj.is_live_generation(generation) {
            return false;
        }
        let max_pending = self.inner.config.max_pending_commits;
        for (idx, item) in self.peeked_inbound.iter().enumerate() {
            let closes = matches!(
                item,
                PeekedInbound::Status(_)
                    | PeekedInbound::Frame {
                        frame: ClientFrame {
                            payload: Some(client_frame::Payload::Close(_)),
                            ..
                        },
                        ..
                    }
            );
            if closes {
                return true;
            }
            proj.step_item(idx, item, op_gen, self.frame_bytes, max_pending);
            if !proj.is_live_generation(generation) {
                return true;
            }
            if proj.commit_queue_uncertain {
                break;
            }
        }
        false
    }

    fn initial_projected_state(&self, is_commit: bool, op_samples: u64) -> ProjectedState {
        ProjectedState {
            active_gen: Some(self.active_gen),
            samples: if is_commit {
                self.uncommitted.samples
            } else {
                self.uncommitted.samples.saturating_add(op_samples)
            },
            in_flight_gen: self.in_flight.as_ref().map(|flight| flight.generation),
            pending_gens: self
                .pending_commits
                .iter()
                .map(|commit| commit.generation)
                .collect(),
            superseded_gens: self
                .superseded_generations
                .iter()
                .map(|entry| entry.generation)
                .collect(),
            frame_offset: 0,
            has_live_op_commit: false,
            commit_queue_uncertain: false,
            advancing_commit_indices: Vec::new(),
        }
    }

    fn project_peeked_prefix(
        &self,
        op_gen: u64,
        is_commit: bool,
        op_samples: u64,
    ) -> ProjectedState {
        let mut proj = self.initial_projected_state(is_commit, op_samples);
        let max_pending = self.inner.config.max_pending_commits;
        for (idx, item) in self.peeked_inbound.iter().enumerate() {
            proj.step_item(idx, item, op_gen, self.frame_bytes, max_pending);
        }
        proj
    }

    fn item_interrupts_io(
        item: &PeekedInbound,
        op_gen: u64,
        is_commit: bool,
        proj: &ProjectedState,
    ) -> bool {
        match item {
            PeekedInbound::Status(_) => true,
            PeekedInbound::Eof => !is_commit && !proj.has_live_op_commit,
            PeekedInbound::ConsumedFrameSeq | PeekedInbound::SupersededCommitAdvance { .. } => {
                false
            }
            PeekedInbound::Frame { frame, .. } => match frame.payload.as_ref() {
                Some(client_frame::Payload::Close(_)) => true,
                Some(client_frame::Payload::Cancel(cancel)) => {
                    cancel.utterance_generation == op_gen
                }
                Some(client_frame::Payload::Clear(clear)) => {
                    proj.active_gen.is_some_and(|active| {
                        op_gen <= clear.utterance_generation && clear.utterance_generation <= active
                    })
                }
                _ => false,
            },
        }
    }

    fn supersede_peeked_prefix(
        &mut self,
        idx: usize,
        op_gen: u64,
        is_commit: bool,
        advancing_commit_indices: &[usize],
    ) {
        let mut tail = self.peeked_inbound.split_off(idx);
        let Some(interrupting) = tail.pop_front() else {
            self.peeked_inbound.extend(tail);
            return;
        };
        let drop_all = matches!(
            &interrupting,
            PeekedInbound::Status(_)
                | PeekedInbound::Frame {
                    frame: ClientFrame {
                        payload: Some(client_frame::Payload::Close(_)),
                        ..
                    },
                    ..
                }
        );
        if drop_all {
            for item in &mut self.peeked_inbound {
                if matches!(
                    item,
                    PeekedInbound::Frame { .. } | PeekedInbound::SupersededCommitAdvance { .. }
                ) {
                    *item = PeekedInbound::ConsumedFrameSeq;
                }
            }
        } else if !is_commit {
            let max_gen = match &interrupting {
                PeekedInbound::Eof => Some(op_gen),
                PeekedInbound::Frame { frame, .. } => match frame.payload.as_ref() {
                    Some(client_frame::Payload::Cancel(_)) => Some(op_gen),
                    Some(client_frame::Payload::Clear(clear)) => Some(clear.utterance_generation),
                    _ => None,
                },
                PeekedInbound::ConsumedFrameSeq
                | PeekedInbound::SupersededCommitAdvance { .. }
                | PeekedInbound::Status(_) => None,
            };
            if let Some(max_gen) = max_gen {
                // Keep every control frame in its original wire position; only replace covered
                // `Append`/`Commit` frames in place so intervening controls keep wire validity.
                for (i, item) in self.peeked_inbound.iter_mut().enumerate() {
                    let replacement = match item {
                        PeekedInbound::Frame { frame, .. } => match frame.payload.as_ref() {
                            Some(client_frame::Payload::Append(append))
                                if op_gen <= append.utterance_generation
                                    && append.utterance_generation <= max_gen =>
                            {
                                Some(PeekedInbound::ConsumedFrameSeq)
                            }
                            Some(client_frame::Payload::Commit(commit))
                                if op_gen <= commit.utterance_generation
                                    && commit.utterance_generation <= max_gen =>
                            {
                                if advancing_commit_indices.contains(&i) {
                                    Some(PeekedInbound::SupersededCommitAdvance {
                                        generation: commit.utterance_generation,
                                    })
                                } else if commit.total_samples > 0 {
                                    Some(PeekedInbound::ConsumedFrameSeq)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(next) = replacement {
                        *item = next;
                    }
                }
            }
        }
        self.peeked_inbound.push_back(interrupting);
        self.peeked_inbound.extend(tail);
    }

    fn scan_peeked_for_interrupt(&mut self, op_gen: u64, is_commit: bool, op_samples: u64) -> bool {
        let mut proj = self.initial_projected_state(is_commit, op_samples);
        let max_pending = self.inner.config.max_pending_commits;
        let found = self
            .peeked_inbound
            .iter()
            .enumerate()
            .find_map(|(idx, item)| {
                if Self::item_interrupts_io(item, op_gen, is_commit, &proj) {
                    return Some(idx);
                }
                proj.step_item(idx, item, op_gen, self.frame_bytes, max_pending);
                None
            });
        if let Some(idx) = found {
            self.supersede_peeked_prefix(idx, op_gen, is_commit, &proj.advancing_commit_indices);
            return true;
        }
        false
    }

    fn validate_and_reserve_parked_frame(
        &mut self,
        frame: &ClientFrame,
        proj: &ProjectedState,
    ) -> Result<Option<AudioReservation>, IoOutcome> {
        let fatal = |code, reason, message: String, generation| {
            Err(IoOutcome::FatalWithReason(
                code, reason, message, generation,
            ))
        };
        if frame.encoded_len() > self.max_frame_bytes {
            return fatal(
                ErrorCode::FrameTooLarge,
                CloseReason::ProtocolError,
                format!(
                    "frame encoded size exceeds max_frame_bytes ({})",
                    self.max_frame_bytes
                ),
                None,
            );
        }
        let expected_seq = self.seq.expected_after(proj.frame_offset);
        if Some(frame.seq) != expected_seq {
            let message = expected_seq.map_or_else(
                || "client sequence counter overflow".to_string(),
                |expected| format!("expected seq {expected}, got {}", frame.seq),
            );
            return fatal(
                ErrorCode::ProtocolViolation,
                CloseReason::ProtocolError,
                message,
                None,
            );
        }
        let Some(payload) = &frame.payload else {
            return fatal(
                ErrorCode::InvalidFrame,
                CloseReason::ProtocolError,
                "missing ClientFrame payload".to_string(),
                None,
            );
        };
        match payload {
            client_frame::Payload::Open(_) => fatal(
                ErrorCode::DuplicateOpen,
                CloseReason::ProtocolError,
                "duplicate OpenSession on already-open stream".to_string(),
                None,
            ),
            client_frame::Payload::Append(append) => self.reserve_for_parked_append(append, proj),
            client_frame::Payload::Commit(commit) => {
                if let Err(message) = validate_item_id(&commit.item_id) {
                    return fatal(
                        ErrorCode::InvalidFrame,
                        CloseReason::ProtocolError,
                        message.to_string(),
                        Some(commit.utterance_generation),
                    );
                }
                if proj.active_gen != Some(commit.utterance_generation) {
                    let expected = proj.active_gen.unwrap_or(self.active_gen);
                    return fatal(
                        ErrorCode::StaleGeneration,
                        CloseReason::ProtocolError,
                        format!(
                            "expected generation {expected}, got {}",
                            commit.utterance_generation
                        ),
                        Some(commit.utterance_generation),
                    );
                }
                if proj.samples == 0 && commit.total_samples == 0 {
                    return Ok(None);
                }
                if commit.total_samples != proj.samples {
                    return fatal(
                        ErrorCode::InvalidAudioData,
                        CloseReason::ProtocolError,
                        format!(
                            "total_samples mismatch: expected {}, got {}",
                            proj.samples, commit.total_samples
                        ),
                        Some(commit.utterance_generation),
                    );
                }
                if proj.can_queue_commit(self.inner.config.max_pending_commits)
                    && commit.utterance_generation.checked_add(1).is_none()
                {
                    return fatal(
                        ErrorCode::ProtocolViolation,
                        CloseReason::ProtocolError,
                        "utterance_generation counter overflow".to_string(),
                        Some(commit.utterance_generation),
                    );
                }
                Ok(None)
            }
            client_frame::Payload::Clear(clear) => {
                if proj.active_gen == Some(clear.utterance_generation)
                    && clear.utterance_generation.checked_add(1).is_none()
                {
                    return fatal(
                        ErrorCode::ProtocolViolation,
                        CloseReason::ProtocolError,
                        "utterance_generation counter overflow".to_string(),
                        Some(clear.utterance_generation),
                    );
                }
                Ok(None)
            }
            client_frame::Payload::Cancel(cancel) => {
                if proj.active_gen == Some(cancel.utterance_generation)
                    && cancel.utterance_generation.checked_add(1).is_none()
                {
                    return fatal(
                        ErrorCode::ProtocolViolation,
                        CloseReason::ProtocolError,
                        "utterance_generation counter overflow".to_string(),
                        Some(cancel.utterance_generation),
                    );
                }
                Ok(None)
            }
            client_frame::Payload::Close(_) => Ok(None),
        }
    }

    fn reserve_for_parked_append(
        &mut self,
        append: &AudioAppend,
        proj: &ProjectedState,
    ) -> Result<Option<AudioReservation>, IoOutcome> {
        let generation = Some(append.utterance_generation);
        let fatal = |code, reason, message: String| {
            Err(IoOutcome::FatalWithReason(
                code, reason, message, generation,
            ))
        };
        if proj.active_gen != Some(append.utterance_generation) {
            let expected = proj.active_gen.unwrap_or(self.active_gen);
            return fatal(
                ErrorCode::StaleGeneration,
                CloseReason::ProtocolError,
                format!(
                    "expected generation {expected}, got {}",
                    append.utterance_generation
                ),
            );
        }
        let samples = match validate_pcm_chunk(
            &append.pcm,
            &self.proto_fmt,
            self.limits.max_audio_chunk_bytes,
        ) {
            Ok(samples) => samples,
            Err(message) => {
                let code = if append.pcm.len() > self.limits.max_audio_chunk_bytes as usize {
                    ErrorCode::FrameTooLarge
                } else {
                    ErrorCode::InvalidAudioData
                };
                return fatal(code, CloseReason::ProtocolError, message.to_string());
            }
        };
        if append.sample_offset != proj.samples {
            return fatal(
                ErrorCode::InvalidAudioData,
                CloseReason::ProtocolError,
                format!(
                    "sample_offset mismatch: expected {}, got {}",
                    proj.samples, append.sample_offset
                ),
            );
        }
        let Some(new_samples) = proj.samples.checked_add(samples) else {
            return fatal(
                ErrorCode::UtteranceTooLong,
                CloseReason::ProtocolError,
                "utterance sample count overflow".to_string(),
            );
        };
        if self.limits.max_utterance_duration_ms > 0
            && exceeds_duration_ms(
                new_samples,
                self.proto_fmt.sample_rate_hz,
                self.limits.max_utterance_duration_ms,
            )
        {
            return fatal(
                ErrorCode::UtteranceTooLong,
                CloseReason::ProtocolError,
                "utterance exceeds max_utterance_duration_ms".to_string(),
            );
        }

        // Drain sideband credits and ready AudioConsumed events before checking budgets.
        self.drain_ready_backend_events();
        if let Some(error) = self.take_fatal_stashed() {
            return Err(IoOutcome::FatalBackend(Box::new(error)));
        }
        if self.event_rx_closed {
            return Err(IoOutcome::EventStreamClosed);
        }

        let chunk_bytes = append.pcm.len() as u64;
        let Some(session_bytes) = self.total_session_buffered_bytes(chunk_bytes) else {
            return fatal(
                ErrorCode::BufferExceeded,
                CloseReason::ProtocolError,
                "session audio buffer limit exceeded".to_string(),
            );
        };
        if session_bytes > self.limits.max_buffered_bytes
            || exceeds_duration_ms(
                session_bytes / self.frame_bytes,
                self.proto_fmt.sample_rate_hz,
                self.limits.max_buffered_audio_ms,
            )
        {
            return fatal(
                ErrorCode::BufferExceeded,
                CloseReason::ProtocolError,
                "session audio buffer limit exceeded".to_string(),
            );
        }

        let prev_ms = samples_to_ms(proj.samples, self.proto_fmt.sample_rate_hz);
        let next_ms = samples_to_ms(new_samples, self.proto_fmt.sample_rate_hz);
        let delta_ms = next_ms.saturating_sub(prev_ms);
        let mut reservation = self.inner.accounting.empty_audio_reservation();
        if !reservation.try_reserve(chunk_bytes, delta_ms) {
            return fatal(
                ErrorCode::BufferExceeded,
                CloseReason::SessionLimitExceeded,
                "worker aggregate realtime audio buffer budget exceeded".to_string(),
            );
        }
        Ok(Some(reservation))
    }

    fn flush_stashed_in_io(
        &mut self,
        op_gen: u64,
        is_commit: bool,
        op_samples: u64,
    ) -> Result<usize, IoOutcome> {
        loop {
            let tx_capacity = self.out.tx.capacity();
            if self.out.has_pending()
                || !self.out.can_accept_backend_event_with_capacity(tx_capacity)
            {
                return Ok(tx_capacity);
            }
            let push_result = match self.stashed_events.front() {
                Some(RealtimeBackendEvent::Partial(partial))
                    if !self.is_fenced_by_peeked_inbound(
                        partial.utterance_generation,
                        op_gen,
                        is_commit,
                        op_samples,
                    ) =>
                {
                    let Some(RealtimeBackendEvent::Partial(partial)) =
                        self.stashed_events.pop_front()
                    else {
                        return Ok(tx_capacity);
                    };
                    match self.build_partial_payload(partial) {
                        Ok(Some((payload, generation))) => self.out.push_data(payload, generation),
                        Ok(None) => continue,
                        Err((code, message, generation, req_id)) => {
                            return Err(IoOutcome::Fatal(code, message, generation, req_id));
                        }
                    }
                }
                Some(RealtimeBackendEvent::Final(final_ev))
                    if !is_commit
                        && final_ev.utterance_generation != op_gen
                        && !self.is_fenced_by_peeked_inbound(
                            final_ev.utterance_generation,
                            op_gen,
                            is_commit,
                            op_samples,
                        ) =>
                {
                    let Some(RealtimeBackendEvent::Final(final_ev)) =
                        self.stashed_events.pop_front()
                    else {
                        return Ok(tx_capacity);
                    };
                    match self.build_final_payload(final_ev) {
                        Some((payload, generation)) => self.out.push_data(payload, generation),
                        None => continue,
                    }
                }
                Some(RealtimeBackendEvent::Error(error))
                    if !is_commit
                        && !error.fatal
                        && error.utterance_generation.is_some_and(|gen| {
                            gen != op_gen
                                && !self
                                    .is_fenced_by_peeked_inbound(gen, op_gen, is_commit, op_samples)
                        }) =>
                {
                    let Some(RealtimeBackendEvent::Error(error)) = self.stashed_events.pop_front()
                    else {
                        return Ok(tx_capacity);
                    };
                    match self.apply_non_fatal_backend_error(error) {
                        Some(payload) => self.out.push_control(payload),
                        None => continue,
                    }
                }
                _ => return Ok(tx_capacity),
            };
            match push_result {
                PushOutcome::Ok => {}
                PushOutcome::PeerClosed => return Err(IoOutcome::Disconnect),
                PushOutcome::Overflow | PushOutcome::SeqOverflow => {
                    return Err(IoOutcome::ProtocolLimit);
                }
            }
        }
    }

    async fn call_backend_io<F>(
        &mut self,
        op_gen: u64,
        is_commit: bool,
        op_samples: u64,
        fut: F,
    ) -> IoCall
    where
        F: Future<Output = Result<(), RealtimeBackendError>>,
    {
        let io_deadline = Instant::now() + self.inner.config.backend_io_timeout;
        // Always drop `fut` before teardown releases its PCM reservation or closes the backend.
        let outcome = {
            self.drain_audio_credits();
            if let Some(error) = self.take_fatal_stashed() {
                drop(fut);
                IoOutcome::FatalBackend(Box::new(error))
            } else if self.event_rx_closed {
                drop(fut);
                IoOutcome::EventStreamClosed
            } else if self.scan_peeked_for_interrupt(op_gen, is_commit, op_samples) {
                drop(fut);
                IoOutcome::Interrupted
            } else {
                tokio::pin!(fut);
                let io_sleep = tokio::time::sleep_until(io_deadline);
                tokio::pin!(io_sleep);
                loop {
                    self.drain_audio_credits();
                    if let Some(error) = self.take_fatal_stashed() {
                        break IoOutcome::FatalBackend(Box::new(error));
                    }
                    if self.event_rx_closed {
                        break IoOutcome::EventStreamClosed;
                    }
                    match self.out.try_flush_pending() {
                        PushOutcome::Ok => {}
                        PushOutcome::PeerClosed => break IoOutcome::Disconnect,
                        PushOutcome::Overflow | PushOutcome::SeqOverflow => {
                            break IoOutcome::ProtocolLimit;
                        }
                    }
                    let tx_capacity = match self.flush_stashed_in_io(op_gen, is_commit, op_samples)
                    {
                        Ok(capacity) => capacity,
                        Err(exit) => break exit,
                    };
                    let await_capacity =
                        !self.out.peer_closed && (self.out.has_pending() || tx_capacity == 0);
                    let poll_events = !self.event_rx_closed
                        && self.stashed_events.len() < self.max_stashed_events;
                    let inbound_ended = self.peeked_inbound.back().is_some_and(|item| {
                        matches!(item, PeekedInbound::Eof | PeekedInbound::Status(_))
                    });
                    let proj = self.project_peeked_prefix(op_gen, is_commit, op_samples);
                    let poll_inbound = !self.client_eof
                        && !inbound_ended
                        && !proj.commit_queue_uncertain
                        && self.peeked_inbound.len() < MAX_PEEKED_INBOUND_FRAMES;
                    tokio::select! {
                        biased;
                        _ = &mut self.disconnect_rx => break IoOutcome::Disconnect,
                        _ = &mut self.cancel_rx => break IoOutcome::Shutdown,
                        res = &mut fut => break IoOutcome::Done(res),
                        () = &mut io_sleep => break IoOutcome::Timeout,
                        () = self.audio_credits.notified() => {
                            self.drain_audio_credits();
                        }
                        permit = self.out.tx.clone().reserve_owned(), if await_capacity => {
                            if self.out.has_pending() {
                                match self.out.flush_one_owned(permit) {
                                    PushOutcome::Ok => {}
                                    PushOutcome::PeerClosed => break IoOutcome::Disconnect,
                                    PushOutcome::Overflow | PushOutcome::SeqOverflow => {
                                        break IoOutcome::ProtocolLimit;
                                    }
                                }
                            } else if permit.is_err() {
                                self.out.peer_closed = true;
                                break IoOutcome::Disconnect;
                            }
                        }
                        event = self.event_rx.recv(), if poll_events => match event {
                            Some(RealtimeBackendEvent::Error(error)) if error.fatal => {
                                break IoOutcome::FatalBackend(Box::new(error));
                            }
                            Some(event) => self.ingest_backend_event(event),
                            None => {
                                self.event_rx_closed = true;
                                break IoOutcome::EventStreamClosed;
                            }
                        },
                        item = self.inbound.next(), if poll_inbound => {
                            let peeked = match item {
                                Some(Ok(frame)) => {
                                    match self.validate_and_reserve_parked_frame(&frame, &proj) {
                                        Ok(reservation) => {
                                            PeekedInbound::Frame { frame, reservation }
                                        }
                                        Err(outcome) => break outcome,
                                    }
                                }
                                Some(Err(status)) => PeekedInbound::Status(status),
                                None => PeekedInbound::Eof,
                            };
                            let interrupts =
                                Self::item_interrupts_io(&peeked, op_gen, is_commit, &proj);
                            let idx = self.peeked_inbound.len();
                            self.peeked_inbound.push_back(peeked);
                            if interrupts {
                                self.supersede_peeked_prefix(
                                    idx,
                                    op_gen,
                                    is_commit,
                                    &proj.advancing_commit_indices,
                                );
                                break IoOutcome::Interrupted;
                            }
                        }
                    }
                }
            }
        };
        match outcome {
            IoOutcome::Disconnect => {
                self.abort_for_disconnect().await;
                IoCall::Exited
            }
            IoOutcome::Shutdown => {
                self.abort_for_shutdown().await;
                IoCall::Exited
            }
            IoOutcome::ProtocolLimit => {
                self.abort_for_protocol_limit().await;
                IoCall::Exited
            }
            IoOutcome::Fatal(code, message, generation, req_id) => {
                self.finish_fatal(code, message, Some(generation), req_id)
                    .await;
                IoCall::Exited
            }
            IoOutcome::FatalWithReason(code, close_reason, message, generation) => {
                self.finish_fatal_with_reason(
                    code,
                    close_reason,
                    message,
                    generation,
                    String::new(),
                )
                .await;
                IoCall::Exited
            }
            IoOutcome::FatalBackend(error) => {
                self.finish_fatal(
                    error.code,
                    error.message,
                    error.utterance_generation.or(Some(op_gen)),
                    error.engine_request_id,
                )
                .await;
                IoCall::Exited
            }
            IoOutcome::EventStreamClosed => {
                self.finish_fatal(
                    ErrorCode::EngineFailure,
                    "backend closed realtime event stream",
                    Some(op_gen),
                    String::new(),
                )
                .await;
                IoCall::Exited
            }
            IoOutcome::Timeout => {
                let message = if is_commit {
                    "backend commit_utterance timed out"
                } else {
                    "backend append_audio timed out"
                };
                self.finish_fatal(
                    ErrorCode::EngineFailure,
                    message,
                    Some(op_gen),
                    String::new(),
                )
                .await;
                IoCall::Exited
            }
            IoOutcome::Interrupted => IoCall::Interrupted,
            IoOutcome::Done(res) => IoCall::Done(res),
        }
    }

    async fn call_backend_control<F>(&mut self, fut: F) -> ControlResult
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
        // Drop `fut` at the end of the inner block before calling `cancel_utterance` / `close`.
        let outcome = {
            tokio::pin!(fut);
            let sleep = tokio::time::sleep_until(deadline);
            tokio::pin!(sleep);
            loop {
                let poll_events =
                    !self.event_rx_closed && self.stashed_events.len() < self.max_stashed_events;
                tokio::select! {
                    biased;
                    _ = &mut self.disconnect_rx => break Outcome::Disconnect,
                    _ = &mut self.cancel_rx => break Outcome::Shutdown,
                    res = &mut fut => break Outcome::Done(res),
                    () = &mut sleep => break Outcome::Timeout,
                    () = self.audio_credits.notified() => {
                        self.drain_audio_credits();
                    }
                    event = self.event_rx.recv(), if poll_events => match event {
                        Some(event) => self.ingest_backend_event(event),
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
                self.abort_for_shutdown().await;
                ControlResult::Exited
            }
            Outcome::Timeout => ControlResult::Timeout,
            Outcome::Done(res) => ControlResult::Done(res),
        }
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
        let payload = server_frame::Payload::Error(SessionError {
            code: code as i32,
            message: message.into(),
            fatal: false,
            retryable: false,
            retry_after_ms: None,
            utterance_generation,
            engine_request_id,
        });
        self.push_control_or_exit(payload).await
    }

    async fn push_control_or_exit(&mut self, payload: server_frame::Payload) -> Step {
        match self.out.push_control(payload) {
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

    async fn push_data_or_exit(&mut self, payload: server_frame::Payload, generation: u64) -> Step {
        match self.out.push_data(payload, generation) {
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

    async fn cancel_all_work(&mut self, outcome: RealtimeUtteranceOutcome) {
        self.peeked_inbound.clear();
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
        let superseded = std::mem::take(&mut self.superseded_generations);
        for entry in &superseded {
            if entry.has_appended {
                generations.push(entry.generation);
            }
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
                    warn!(
                        generation,
                        code = ?error.code,
                        "realtime backend cancel failed during teardown"
                    );
                }
                Err(_) => {
                    warn!(
                        generation,
                        "realtime backend cancel timed out during teardown"
                    );
                    break;
                }
            }
        }
        drop(in_flight);
        drop(pending);
        drop(superseded);
        self.uncommitted.reset();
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

    async fn finish_closed(&mut self, reason: CloseReason, message: impl Into<String>) {
        self.finish_closed_inner(reason, message, true).await;
    }

    async fn finish_closed_graceful(&mut self, reason: CloseReason, message: impl Into<String>) {
        self.finish_closed_inner(reason, message, false).await;
    }

    async fn finish_closed_inner(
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
        self.out.peer_closed = true;
        self.out.pending.clear();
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

    async fn abort_for_shutdown(&mut self) {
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

struct ProjectedState {
    active_gen: Option<u64>,
    samples: u64,
    in_flight_gen: Option<u64>,
    pending_gens: Vec<u64>,
    superseded_gens: Vec<u64>,
    frame_offset: u64,
    has_live_op_commit: bool,
    commit_queue_uncertain: bool,
    advancing_commit_indices: Vec<usize>,
}

impl ProjectedState {
    fn can_queue_commit(&self, max_pending_commits: usize) -> bool {
        self.in_flight_gen.is_none() || self.pending_gens.len() < max_pending_commits
    }

    fn is_live_generation(&self, generation: u64) -> bool {
        self.active_gen == Some(generation)
            || self.in_flight_gen == Some(generation)
            || self.pending_gens.contains(&generation)
    }

    fn oldest_live_gen(&self) -> Option<u64> {
        [
            self.in_flight_gen,
            self.pending_gens.first().copied(),
            self.superseded_gens.first().copied(),
            self.active_gen,
        ]
        .into_iter()
        .flatten()
        .min()
    }

    fn promote_pending(&mut self) {
        if self.in_flight_gen.is_none() && !self.pending_gens.is_empty() {
            self.in_flight_gen = Some(self.pending_gens.remove(0));
        }
    }

    fn step_item(
        &mut self,
        idx: usize,
        item: &PeekedInbound,
        op_gen: u64,
        frame_bytes: u64,
        max_pending_commits: usize,
    ) {
        match item {
            PeekedInbound::ConsumedFrameSeq => {
                self.frame_offset = self.frame_offset.saturating_add(1);
            }
            PeekedInbound::SupersededCommitAdvance { generation } => {
                self.frame_offset = self.frame_offset.saturating_add(1);
                if self.active_gen == Some(*generation) {
                    self.superseded_gens.push(*generation);
                    self.active_gen = generation.checked_add(1);
                    self.samples = 0;
                }
            }
            PeekedInbound::Frame { frame, .. } => {
                self.frame_offset = self.frame_offset.saturating_add(1);
                match frame.payload.as_ref() {
                    Some(client_frame::Payload::Append(append))
                        if self.active_gen == Some(append.utterance_generation) =>
                    {
                        let samples = append.pcm.len() as u64 / frame_bytes;
                        self.samples = self.samples.saturating_add(samples);
                    }
                    Some(client_frame::Payload::Commit(commit))
                        if self.active_gen == Some(commit.utterance_generation)
                            && !(self.samples == 0 && commit.total_samples == 0) =>
                    {
                        // Defer EOF behind any explicit non-empty commit even if queue-full.
                        if commit.utterance_generation == op_gen {
                            self.has_live_op_commit = true;
                        }
                        if self.can_queue_commit(max_pending_commits) {
                            self.pending_gens.push(commit.utterance_generation);
                            self.promote_pending();
                            self.advancing_commit_indices.push(idx);
                            self.active_gen = commit.utterance_generation.checked_add(1);
                            self.samples = 0;
                        } else {
                            self.commit_queue_uncertain = true;
                        }
                    }
                    Some(client_frame::Payload::Cancel(cancel)) => {
                        self.apply_cancel(cancel.utterance_generation, op_gen);
                    }
                    Some(client_frame::Payload::Clear(clear)) => {
                        self.apply_clear(clear.utterance_generation, op_gen);
                    }
                    _ => {}
                }
            }
            PeekedInbound::Status(_) | PeekedInbound::Eof => {}
        }
    }

    fn apply_cancel(&mut self, generation: u64, op_gen: u64) {
        if self.active_gen == Some(generation) {
            self.active_gen = generation.checked_add(1);
            self.samples = 0;
        } else if self.in_flight_gen == Some(generation) {
            self.in_flight_gen = None;
            self.promote_pending();
        } else if let Some(pos) = self.pending_gens.iter().position(|&gen| gen == generation) {
            self.pending_gens.remove(pos);
        } else if let Some(pos) = self
            .superseded_gens
            .iter()
            .position(|&gen| gen == generation)
        {
            self.superseded_gens.remove(pos);
        }
        if generation == op_gen {
            self.has_live_op_commit = false;
        }
    }

    fn apply_clear(&mut self, target_gen: u64, op_gen: u64) {
        let valid = self.oldest_live_gen().is_some_and(|old| target_gen >= old)
            && self.active_gen.is_some_and(|active| target_gen <= active);
        if !valid {
            return;
        }
        if self.in_flight_gen.is_some_and(|gen| gen <= target_gen) {
            self.in_flight_gen = None;
        }
        self.pending_gens.retain(|&gen| gen > target_gen);
        self.superseded_gens.retain(|&gen| gen > target_gen);
        self.promote_pending();
        if self.active_gen == Some(target_gen) {
            self.active_gen = target_gen.checked_add(1);
            self.samples = 0;
        }
        if op_gen <= target_gen {
            self.has_live_op_commit = false;
        }
    }
}

type PartialPayload = Option<(server_frame::Payload, u64)>;
type FatalEventError = (ErrorCode, &'static str, u64, String);

enum IoOutcome {
    Disconnect,
    Shutdown,
    ProtocolLimit,
    Fatal(ErrorCode, &'static str, u64, String),
    FatalWithReason(ErrorCode, CloseReason, String, Option<u64>),
    FatalBackend(Box<RealtimeBackendError>),
    EventStreamClosed,
    Timeout,
    Interrupted,
    Done(Result<(), RealtimeBackendError>),
}

enum IoCall {
    Done(Result<(), RealtimeBackendError>),
    Interrupted,
    Exited,
}

enum ControlResult {
    Done(Result<(), RealtimeBackendError>),
    Timeout,
    Exited,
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
    if let Err(message) = validate_session_id(&open.session_id) {
        return Err((ErrorCode::InvalidFrame, message.to_string()));
    }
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
        Ok(ProtoOperation::Transcription) => RealtimeOperation::Transcription,
        _ => {
            return Err((
                ErrorCode::UnsupportedOperation,
                "unsupported realtime operation".to_string(),
            ));
        }
    };
    if !caps.operations.contains(&operation) {
        return Err((
            ErrorCode::UnsupportedOperation,
            "requested realtime operation is not enabled".to_string(),
        ));
    }
    let turn_detection = match TurnDetectionMode::try_from(open.turn_detection) {
        Ok(TurnDetectionMode::Manual) => RealtimeTurnDetection::Manual,
        _ => {
            return Err((
                ErrorCode::UnsupportedOperation,
                "unsupported turn_detection mode".to_string(),
            ));
        }
    };
    if !caps.supported_turn_detection.contains(&turn_detection) {
        return Err((
            ErrorCode::UnsupportedOperation,
            "requested turn_detection mode is not enabled".to_string(),
        ));
    }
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
    if let Err(message) = input_format.validate() {
        return Err((ErrorCode::UnsupportedAudioFormat, message.to_string()));
    }
    if !caps.supported_input_formats.contains(&input_format) {
        return Err((
            ErrorCode::UnsupportedAudioFormat,
            "requested input_format is not supported".to_string(),
        ));
    }
    let frame_bytes = pcm_frame_bytes(&proto_fmt)
        .map_err(|message| (ErrorCode::UnsupportedAudioFormat, message.to_string()))?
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

async fn finish_pre_open_reject(
    inner: &DriverInner,
    out: &mut OutboundQueue,
    disconnect_rx: &mut oneshot::Receiver<()>,
    code: ErrorCode,
    message: impl Into<String>,
    retryable: bool,
    retry_after_ms: Option<u32>,
) {
    let message = message.into();
    let close_reason = close_reason_for_error(code);
    inner.metrics.realtime_session_rejected(reject_reason(code));
    out.queue_terminal_payloads(
        &[
            server_frame::Payload::Error(SessionError {
                code: code as i32,
                message: message.clone(),
                fatal: true,
                retryable,
                retry_after_ms: retryable
                    .then_some(retry_after_ms.unwrap_or(inner.config.retry_after_ms)),
                utterance_generation: None,
                engine_request_id: String::new(),
            }),
            server_frame::Payload::Closed(SessionClosed {
                reason: close_reason as i32,
                message,
                last_completed_generation: None,
            }),
        ],
        true,
    );
    out.flush_terminal(disconnect_rx, None, inner.config.close_flush_timeout)
        .await;
}

async fn finish_closed_pre_open(
    inner: &DriverInner,
    out: &mut OutboundQueue,
    disconnect_rx: &mut oneshot::Receiver<()>,
    cancel_rx: Option<&mut oneshot::Receiver<CancelReason>>,
    reason: CloseReason,
    message: impl Into<String>,
) {
    out.queue_terminal_payloads(
        &[server_frame::Payload::Closed(SessionClosed {
            reason: reason as i32,
            message: message.into(),
            last_completed_generation: None,
        })],
        true,
    );
    out.flush_terminal(disconnect_rx, cancel_rx, inner.config.close_flush_timeout)
        .await;
    inner
        .metrics
        .realtime_session_closed(close_label(reason), None);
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
