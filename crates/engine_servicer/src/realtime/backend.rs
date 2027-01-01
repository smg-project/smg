//! Engine-neutral trait boundary between the bounded realtime session driver and per-engine
//! adapters (vLLM, SGLang).
//!
//! `Debug` implementations on [`RealtimeOpenRequest`], [`RealtimeAudioChunk`],
//! [`RealtimePartialEvent`], and [`RealtimeFinalEvent`] redact prompt text, transcript text, and
//! raw PCM bytes so caller-side structured logging cannot expose user audio or text.

use std::{collections::BTreeMap, fmt, sync::Arc};

use bytes::Bytes;
use futures::future::BoxFuture;
use parking_lot::Mutex;
use smg_grpc_client::{
    realtime::{
        NativeRealtimeCapabilities, RealtimeAudioFormat, RealtimeOperation, RealtimeSessionLimits,
        RealtimeTurnDetection,
    },
    realtime_proto::{CloseReason, ErrorCode, PartialKind, TranscriptUsage},
};
use tokio::sync::{futures::Notified, mpsc, Notify, Semaphore};

use crate::metrics::ServicerMetrics;

/// Handle for offloading CPU-bound PCM preprocessing (resampling, STFT/mel extraction) onto
/// Tokio's blocking thread pool so it never stalls the gRPC runtime worker threads.
#[derive(Clone)]
pub struct RealtimeOffload {
    semaphore: Option<Arc<Semaphore>>,
    metrics: Arc<ServicerMetrics>,
}

impl fmt::Debug for RealtimeOffload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimeOffload")
            .field("bounded", &self.semaphore.is_some())
            .finish()
    }
}

impl RealtimeOffload {
    pub(crate) fn new(max_concurrent: usize, metrics: Arc<ServicerMetrics>) -> Self {
        Self {
            semaphore: (max_concurrent > 0).then(|| Arc::new(Semaphore::new(max_concurrent))),
            metrics,
        }
    }

    /// Execute `work` on Tokio's blocking thread pool, honouring `max_concurrent_preprocess` when
    /// configured and recording execution duration on the servicer's metrics recorder.
    pub async fn run<F, T, E>(&self, work: F) -> Result<T, RealtimeBackendError>
    where
        F: FnOnce() -> Result<T, E> + Send + 'static,
        T: Send + 'static,
        E: Into<RealtimeBackendError> + Send + 'static,
    {
        let permit = match &self.semaphore {
            Some(semaphore) => Some(Arc::clone(semaphore).acquire_owned().await.map_err(|_| {
                RealtimeBackendError::fatal(
                    ErrorCode::Internal,
                    "realtime preprocessing pool closed",
                )
            })?),
            None => None,
        };
        let started = self.metrics.enabled().then(tokio::time::Instant::now);
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            work()
        })
        .await
        .map_err(|error| {
            let message = if error.is_panic() {
                "realtime preprocessing task panicked"
            } else {
                "realtime preprocessing task was cancelled"
            };
            RealtimeBackendError::fatal(ErrorCode::Internal, message)
        })?;
        if let Some(started) = started {
            self.metrics.realtime_preprocess(started.elapsed());
        }
        result.map_err(Into::into)
    }
}

#[derive(Default)]
struct CreditsInner {
    entries: Mutex<Vec<(u64, u64, u32)>>,
    notify: Notify,
}

/// Matches `RealtimeDriverConfig::default().max_pending_commits + 4`.
const DEFAULT_MAX_CREDIT_ENTRIES: usize = 12;

/// Bounded, non-blocking sideband for reporting consumed PCM independently of `events`.
///
/// Aggregates `(bytes, audio_ms)` per `utterance_generation` so credits stay bounded to active and
/// queued generations even when transcript backpressure fills `events`.
#[derive(Clone)]
pub struct RealtimeAudioCredits {
    inner: Arc<CreditsInner>,
    max_entries: usize,
}

impl Default for RealtimeAudioCredits {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_CREDIT_ENTRIES)
    }
}

impl fmt::Debug for RealtimeAudioCredits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimeAudioCredits")
            .field("max_entries", &self.max_entries)
            .field("pending_generations", &self.inner.entries.lock().len())
            .finish()
    }
}

impl RealtimeAudioCredits {
    pub(crate) fn new(max_entries: usize) -> Self {
        Self {
            inner: Arc::new(CreditsInner::default()),
            max_entries: max_entries.max(1),
        }
    }

    /// Record consumed `bytes` and `audio_ms` for `utterance_generation` without awaiting, waking
    /// the session driver when an update is recorded.
    ///
    /// Returns `false` only if distinct un-drained generations already hit the entry cap.
    pub fn record(&self, utterance_generation: u64, bytes: u64, audio_ms: u32) -> bool {
        if bytes == 0 && audio_ms == 0 {
            return true;
        }
        let recorded = {
            let mut entries = self.inner.entries.lock();
            if let Some(entry) = entries
                .iter_mut()
                .find(|entry| entry.0 == utterance_generation)
            {
                entry.1 = entry.1.saturating_add(bytes);
                entry.2 = entry.2.saturating_add(audio_ms);
                true
            } else if entries.len() < self.max_entries {
                entries.push((utterance_generation, bytes, audio_ms));
                true
            } else {
                false
            }
        };
        if recorded {
            self.inner.notify.notify_one();
        }
        recorded
    }

    pub(crate) fn notified(&self) -> Notified<'_> {
        self.inner.notify.notified()
    }

    pub(crate) fn drain(&self) -> Vec<(u64, u64, u32)> {
        let mut entries = self.inner.entries.lock();
        if entries.is_empty() {
            Vec::new()
        } else {
            std::mem::take(&mut *entries)
        }
    }
}

/// Validated session opening request handed to [`RealtimeSessionBackend::open_session`] after
/// admission checks, duplicate-ID registration, and atomic slot reservation succeed.
#[derive(Clone)]
pub struct RealtimeOpenRequest {
    pub session_id: String,
    pub protocol_version: u32,
    pub model_id: String,
    pub operation: RealtimeOperation,
    pub input_format: RealtimeAudioFormat,
    pub turn_detection: RealtimeTurnDetection,
    pub dp_rank: u32,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub include_provisional_partials: bool,
    pub trace_headers: Option<BTreeMap<String, String>>,
    pub limits: RealtimeSessionLimits,
    /// Offload handle for executing CPU-heavy PCM preprocessing off the gRPC runtime.
    pub offload: RealtimeOffload,
    /// Non-blocking credit handle for releasing consumed PCM when `events` is backpressured.
    pub audio_credits: RealtimeAudioCredits,
}

impl fmt::Debug for RealtimeOpenRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimeOpenRequest")
            .field("session_id", &self.session_id)
            .field("protocol_version", &self.protocol_version)
            .field("model_id", &self.model_id)
            .field("operation", &self.operation)
            .field("input_format", &self.input_format)
            .field("turn_detection", &self.turn_detection)
            .field("dp_rank", &self.dp_rank)
            .field("has_language", &self.language.is_some())
            .field("has_prompt", &self.prompt.is_some())
            .field(
                "include_provisional_partials",
                &self.include_provisional_partials,
            )
            .field("limits", &self.limits)
            .finish()
    }
}

/// One validated inbound raw PCM chunk passed to [`RealtimeSessionHandle::append_audio`].
///
/// The driver has already verified `utterance_generation`, sample-frame alignment,
/// `sample_offset`, `max_audio_chunk_bytes`, per-session buffer caps, `max_utterance_duration_ms`,
/// and the worker-wide aggregate audio byte budget.
#[derive(Clone)]
pub struct RealtimeAudioChunk {
    pub utterance_generation: u64,
    pub pcm: Bytes,
    pub sample_offset: u64,
    pub sample_count: u64,
}

impl fmt::Debug for RealtimeAudioChunk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimeAudioChunk")
            .field("utterance_generation", &self.utterance_generation)
            .field("pcm_bytes", &self.pcm.len())
            .field("sample_offset", &self.sample_offset)
            .field("sample_count", &self.sample_count)
            .finish()
    }
}

/// Validated finalization request passed to [`RealtimeSessionHandle::commit_utterance`].
#[derive(Debug, Clone)]
pub struct RealtimeCommitRequest {
    pub utterance_generation: u64,
    pub item_id: String,
    pub total_samples: u64,
    pub audio_duration_ms: u32,
}

/// Incremental transcript update emitted by a backend for one utterance generation.
///
/// The driver filters `PROVISIONAL_*` partials when the client did not opt in, drops stale
/// generations, and assigns strictly consecutive 1-based `partial_seq` numbers per generation.
#[derive(Clone)]
pub struct RealtimePartialEvent {
    pub utterance_generation: u64,
    pub kind: PartialKind,
    pub text: String,
    pub engine_request_id: String,
    pub submission_ordinal: u64,
    pub audio_end_ms: u32,
    pub token_count: u32,
}

impl fmt::Debug for RealtimePartialEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimePartialEvent")
            .field("utterance_generation", &self.utterance_generation)
            .field("kind", &self.kind)
            .field("text_bytes", &self.text.len())
            .field("engine_request_id", &self.engine_request_id)
            .field("submission_ordinal", &self.submission_ordinal)
            .field("audio_end_ms", &self.audio_end_ms)
            .field("token_count", &self.token_count)
            .finish()
    }
}

/// Terminal transcript emitted at most once for a committed utterance generation.
#[derive(Clone)]
pub struct RealtimeFinalEvent {
    pub utterance_generation: u64,
    /// When empty, the driver echoes `CommitUtterance.item_id`.
    pub item_id: String,
    pub text: String,
    pub engine_request_id: String,
    pub submission_ordinal: u64,
    /// When `usage.input_audio_ms` is `0`, the driver populates it from the committed duration.
    pub usage: TranscriptUsage,
    pub detected_language: Option<String>,
}

impl fmt::Debug for RealtimeFinalEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimeFinalEvent")
            .field("utterance_generation", &self.utterance_generation)
            .field("item_id", &self.item_id)
            .field("text_bytes", &self.text.len())
            .field("engine_request_id", &self.engine_request_id)
            .field("submission_ordinal", &self.submission_ordinal)
            .field("has_detected_language", &self.detected_language.is_some())
            .finish()
    }
}

/// Structured backend error mapped onto `SessionError`.
///
/// Per `realtime.proto`, the driver forces `retryable = false` after `OpenAck` is sent.
#[derive(Debug, Clone)]
pub struct RealtimeBackendError {
    pub code: ErrorCode,
    pub message: String,
    pub fatal: bool,
    pub retryable: bool,
    pub retry_after_ms: Option<u32>,
    pub utterance_generation: Option<u64>,
    pub engine_request_id: String,
}

impl RealtimeBackendError {
    #[must_use]
    pub fn fatal(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            fatal: true,
            retryable: false,
            retry_after_ms: None,
            utterance_generation: None,
            engine_request_id: String::new(),
        }
    }

    #[must_use]
    pub fn non_fatal(
        code: ErrorCode,
        message: impl Into<String>,
        utterance_generation: Option<u64>,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            fatal: false,
            retryable: false,
            retry_after_ms: None,
            utterance_generation,
            engine_request_id: String::new(),
        }
    }

    #[must_use]
    pub fn pre_open_retryable(
        code: ErrorCode,
        message: impl Into<String>,
        retry_after_ms: u32,
    ) -> Self {
        Self {
            code,
            message: message.into(),
            fatal: true,
            retryable: true,
            retry_after_ms: Some(retry_after_ms),
            utterance_generation: None,
            engine_request_id: String::new(),
        }
    }

    #[must_use]
    pub fn with_engine_request_id(mut self, engine_request_id: impl Into<String>) -> Self {
        self.engine_request_id = engine_request_id.into();
        self
    }

    #[must_use]
    pub fn with_utterance_generation(mut self, utterance_generation: u64) -> Self {
        self.utterance_generation = Some(utterance_generation);
        self
    }
}

/// Asynchronous event emitted by a [`RealtimeSessionHandle`] back to the session driver.
#[derive(Debug, Clone)]
pub enum RealtimeBackendEvent {
    Partial(RealtimePartialEvent),
    Final(RealtimeFinalEvent),
    /// Report that the backend dropped or submitted `bytes` and `audio_ms` of previously queued
    /// PCM for `utterance_generation`. Clamped to the driver's active reservation for that
    /// generation.
    AudioConsumed {
        utterance_generation: u64,
        bytes: u64,
        audio_ms: u32,
    },
    /// Advisory non-fatal notification (emitted on the wire with `utterance_generation = None` so
    /// clients never mistake it for a terminal utterance failure). Optional `utterance_generation`
    /// fences stale warnings on clear/cancel; leaves the utterance and its PCM reservation intact.
    Warning(RealtimeBackendError),
    /// Terminal session error (`fatal = true`) or terminal utterance failure (`fatal = false` with
    /// `utterance_generation = Some(gen)`), guaranteeing the backend has already discarded `gen`'s
    /// buffered PCM. Use [`Self::Warning`] when buffered PCM remains owned by the backend.
    Error(RealtimeBackendError),
}

/// Bounded backend-to-driver event sender that wakes the driver as soon as all clones drop,
/// even while event polling is paused under outbound backpressure.
#[derive(Clone, Debug)]
pub struct RealtimeEventSender {
    tx: mpsc::Sender<RealtimeBackendEvent>,
    _alive: mpsc::Sender<()>,
}

impl RealtimeEventSender {
    pub(crate) fn channel(
        capacity: usize,
    ) -> (
        Self,
        mpsc::Receiver<RealtimeBackendEvent>,
        mpsc::Receiver<()>,
    ) {
        let (tx, rx) = mpsc::channel(capacity);
        let (alive_tx, alive_rx) = mpsc::channel(1);
        (
            Self {
                tx,
                _alive: alive_tx,
            },
            rx,
            alive_rx,
        )
    }

    pub fn try_send(
        &self,
        event: RealtimeBackendEvent,
    ) -> Result<(), Box<mpsc::error::TrySendError<RealtimeBackendEvent>>> {
        self.tx.try_send(event).map_err(Box::new)
    }

    pub async fn send(
        &self,
        event: RealtimeBackendEvent,
    ) -> Result<(), Box<mpsc::error::SendError<RealtimeBackendEvent>>> {
        self.tx.send(event).await.map_err(Box::new)
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.tx.is_closed()
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.tx.capacity()
    }
}

/// Per-session backend handle driven by one `RealtimeDriver` (at most one commit in flight).
///
/// `append_audio` and `commit_utterance` are synchronous, non-blocking handoffs into bounded state.
/// Run CPU work via [`RealtimeOpenRequest::offload`] and engine RPCs on an adapter task, never
/// await `events.send`, keep `events` alive while healthy, and never log PCM or transcript text.
pub trait RealtimeSessionHandle: Send + Sync + 'static {
    /// Accept one validated raw PCM chunk for `chunk.utterance_generation` without blocking.
    ///
    /// Returning a non-fatal `Err` fails `chunk.utterance_generation` (the backend must already
    /// have discarded prior buffered PCM for it, matching [`RealtimeBackendEvent::Error`]); the
    /// driver releases its reservation, advances `active_gen`, and emits `Some(generation)`.
    fn append_audio(&self, chunk: RealtimeAudioChunk) -> Result<(), RealtimeBackendError>;

    /// Schedule finalization for `request.utterance_generation` without blocking (at most one
    /// commit in flight; later commits stay queued in the driver until this one settles).
    ///
    /// `UtteranceCommitted` is already queued before this call; emit zero or more `Partial`s,
    /// then at most one `Final` or `Error`.
    fn commit_utterance(&self, request: RealtimeCommitRequest) -> Result<(), RealtimeBackendError>;

    /// Discard uncommitted audio and abort pending or in-flight work for `<= utterance_generation`.
    ///
    /// Bounded by `backend_close_timeout`; expiry ends the session fatally with `ENGINE_FAILURE`,
    /// so send the abort and return promptly without awaiting a long prefill step.
    fn clear_utterance(
        &self,
        utterance_generation: u64,
    ) -> BoxFuture<'_, Result<(), RealtimeBackendError>>;

    /// Abort active or committed work for `utterance_generation` without closing the session.
    ///
    /// Bounded by `backend_close_timeout`; expiry ends the session fatally with `ENGINE_FAILURE`,
    /// so send the abort and return promptly without awaiting a long prefill step.
    fn cancel_utterance(
        &self,
        utterance_generation: u64,
    ) -> BoxFuture<'_, Result<(), RealtimeBackendError>>;

    /// Best-effort hook before drop; abort all remaining engine work (including pre-commit work).
    fn close(&self, reason: CloseReason) -> BoxFuture<'_, ()>;
}

/// Engine-neutral factory for bounded native gRPC realtime sessions.
pub trait RealtimeSessionBackend: Send + Sync + 'static {
    /// Static capabilities and negotiated limits; validated once when building the driver.
    fn capabilities(&self) -> NativeRealtimeCapabilities;

    /// Dynamic readiness check consulted on `GetCapabilities` and pre-open admission in addition
    /// to the servicer's drain, warm-up, and engine-liveness gates.
    fn is_ready(&self) -> bool {
        true
    }

    /// Open one backend session after admission, duplicate-ID registration, and slot reservation.
    ///
    /// If the peer disconnects, `setup_timeout_ms` expires, or the servicer stops while pending,
    /// the driver drops the future and releases the slot and registration automatically.
    fn open_session(
        &self,
        request: RealtimeOpenRequest,
        events: RealtimeEventSender,
    ) -> BoxFuture<'_, Result<Arc<dyn RealtimeSessionHandle>, RealtimeBackendError>>;
}

#[cfg(test)]
#[path = "../../tests/unit/realtime/backend/tests.rs"]
mod tests;
