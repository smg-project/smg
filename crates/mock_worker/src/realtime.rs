//! Deterministic mock implementation of `smg.grpc.realtime.v1.RealtimeService` for gateway and
//! contract tests (no GPU required).

use std::{
    collections::{HashMap, VecDeque},
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc, Mutex, MutexGuard, PoisonError,
    },
    time::Duration,
};

use prost::Message as _;
use smg_grpc_client::{
    realtime::{
        capabilities_from_worker, samples_to_ms, unsupported_capabilities, validate_item_id,
        validate_pcm_chunk, validate_session_id, NativeRealtimeCapabilities, RealtimeAudioEncoding,
        RealtimeAudioFormat, RealtimeOperation, RealtimeSessionLimits, RealtimeTurnDetection,
        PROTOCOL_VERSION,
    },
    realtime_proto::{
        client_frame,
        realtime_service_server::{RealtimeService, RealtimeServiceServer},
        server_frame, AudioEncoding, AudioFormat as ProtoAudioFormat, ClientFrame, CloseReason,
        ErrorCode, GetCapabilitiesRequest, GetCapabilitiesResponse, OpenAck, PartialKind,
        RealtimeOperation as ProtoOperation, ServerFrame, SessionClosed, SessionError,
        SessionLimits, TranscriptFinal, TranscriptPartial, TranscriptUsage, TurnDetectionMode,
        UtteranceCleared, UtteranceCommitted,
    },
};
use tokio::sync::{mpsc, watch, Notify};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};

/// One scripted partial emitted during a committed utterance.
#[derive(Debug, Clone)]
pub struct ScriptedPartial {
    pub kind: PartialKind,
    pub text: String,
    pub engine_request_id: String,
    pub submission_ordinal: u64,
    pub audio_end_ms: u32,
    pub token_count: u32,
}

/// Scripted behavior for one committed utterance (indexed by `utterance_generation`, 1-based).
#[derive(Debug, Clone)]
pub struct UtteranceScript {
    pub partials: Vec<ScriptedPartial>,
    pub final_text: String,
    pub engine_request_id: String,
    pub submission_ordinal: u64,
    pub detected_language: Option<String>,
    /// Optional barrier awaited after `UtteranceCommitted` and before emitting `partials`/`final`.
    pub release_gate: Option<Arc<Notify>>,
    /// Optional non-fatal or fatal error emitted instead of `TranscriptFinal`.
    pub error: Option<(ErrorCode, String, bool)>,
    /// When true and a `Clear` fires while waiting on `release_gate`, emit a stale partial stamped
    /// with the cleared `utterance_generation` before `UtteranceCleared` to test client fencing.
    pub inject_stale_on_clear: bool,
}

impl Default for UtteranceScript {
    fn default() -> Self {
        Self {
            partials: Vec::new(),
            final_text: "ok".to_string(),
            engine_request_id: "mock-eng-1".to_string(),
            submission_ordinal: 1,
            detected_language: None,
            release_gate: None,
            error: None,
            inject_stale_on_clear: false,
        }
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Mode served by [`MockRealtimeService`].
#[derive(Clone)]
#[expect(
    clippy::large_enum_variant,
    reason = "Supported is the primary test mode; this enum is only constructed once per mock server"
)]
pub enum RealtimeMockMode {
    Supported {
        capabilities: NativeRealtimeCapabilities,
        ready: Arc<AtomicBool>,
        /// Optional queued scripts popped per committed utterance; falls back to `default_script`.
        scripts: Arc<Mutex<HashMap<u64, UtteranceScript>>>,
        queued_scripts: Arc<Mutex<VecDeque<UtteranceScript>>>,
        default_script: UtteranceScript,
        outbound_capacity: usize,
        /// Optional barrier notified whenever a session acquires a slot or receives a client frame.
        frame_notify: Arc<Notify>,
    },
    Unsupported {
        engine: String,
        reason: String,
    },
}

/// Deterministic `RealtimeService` test double with atomic slot tracking and frame recording.
#[derive(Clone)]
pub struct MockRealtimeService {
    mode: RealtimeMockMode,
    active_sessions: Arc<AtomicU32>,
    recorded_frames: Arc<Mutex<Vec<ClientFrame>>>,
    stopped: Option<watch::Receiver<bool>>,
}

impl MockRealtimeService {
    /// Default 16 kHz mono PCM16 transcription capabilities for `engine` and `model_id`.
    #[must_use]
    pub fn default_capabilities(
        engine: impl Into<String>,
        model_id: impl Into<String>,
        max_sessions: u32,
    ) -> NativeRealtimeCapabilities {
        let pcm16k = RealtimeAudioFormat {
            encoding: RealtimeAudioEncoding::PcmS16le,
            sample_rate_hz: 16_000,
            channels: 1,
        };
        NativeRealtimeCapabilities {
            protocol_version: PROTOCOL_VERSION,
            min_protocol_version: 1,
            max_protocol_version: 1,
            engine: engine.into(),
            model_id: model_id.into(),
            model_revision: "mock-rev".to_string(),
            operations: vec![RealtimeOperation::Transcription],
            supported_input_formats: vec![pcm16k],
            native_input_format: pcm16k,
            supported_turn_detection: vec![RealtimeTurnDetection::Manual],
            max_sessions,
            data_parallel_size: 1,
            available_dp_ranks: vec![0],
            limits: RealtimeSessionLimits::default(),
            emits_provisional_partials: true,
            supports_language_hint: true,
            supports_prompt_hint: true,
            emits_pre_commit_partials: false,
            segment_duration_ms: None,
        }
    }

    #[must_use]
    pub fn supported(capabilities: NativeRealtimeCapabilities) -> Self {
        Self {
            mode: RealtimeMockMode::Supported {
                capabilities,
                ready: Arc::new(AtomicBool::new(true)),
                scripts: Arc::new(Mutex::new(HashMap::new())),
                queued_scripts: Arc::new(Mutex::new(VecDeque::new())),
                default_script: UtteranceScript::default(),
                outbound_capacity: 16,
                frame_notify: Arc::new(Notify::new()),
            },
            active_sessions: Arc::new(AtomicU32::new(0)),
            recorded_frames: Arc::new(Mutex::new(Vec::new())),
            stopped: None,
        }
    }

    #[must_use]
    pub fn unsupported(engine: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            mode: RealtimeMockMode::Unsupported {
                engine: engine.into(),
                reason: reason.into(),
            },
            active_sessions: Arc::new(AtomicU32::new(0)),
            recorded_frames: Arc::new(Mutex::new(Vec::new())),
            stopped: None,
        }
    }

    #[must_use]
    pub fn with_ready(self, ready: bool) -> Self {
        self.set_ready(ready);
        self
    }

    pub fn set_ready(&self, ready: bool) {
        if let RealtimeMockMode::Supported { ready: flag, .. } = &self.mode {
            flag.store(ready, Ordering::SeqCst);
        }
    }

    #[must_use]
    pub fn with_shutdown(mut self, stopped: watch::Receiver<bool>) -> Self {
        self.stopped = Some(stopped);
        self
    }

    #[must_use]
    pub fn with_outbound_capacity(mut self, capacity: usize) -> Self {
        if let RealtimeMockMode::Supported {
            outbound_capacity, ..
        } = &mut self.mode
        {
            *outbound_capacity = capacity.max(1);
        }
        self
    }

    #[must_use]
    pub fn with_script_for_generation(self, generation: u64, script: UtteranceScript) -> Self {
        if let RealtimeMockMode::Supported { scripts, .. } = &self.mode {
            lock_unpoisoned(scripts).insert(generation, script);
        }
        self
    }

    #[must_use]
    pub fn push_script(self, script: UtteranceScript) -> Self {
        if let RealtimeMockMode::Supported { queued_scripts, .. } = &self.mode {
            lock_unpoisoned(queued_scripts).push_back(script);
        }
        self
    }

    #[must_use]
    pub fn into_server(self) -> RealtimeServiceServer<Self> {
        RealtimeServiceServer::new(self)
    }

    #[must_use]
    pub fn active_sessions(&self) -> u32 {
        self.active_sessions.load(Ordering::SeqCst)
    }

    #[must_use]
    pub fn recorded_frames(&self) -> Vec<ClientFrame> {
        lock_unpoisoned(&self.recorded_frames).clone()
    }

    pub fn frame_notify(&self) -> Option<Arc<Notify>> {
        match &self.mode {
            RealtimeMockMode::Supported { frame_notify, .. } => Some(Arc::clone(frame_notify)),
            RealtimeMockMode::Unsupported { .. } => None,
        }
    }
}

struct SlotGuard {
    counter: Arc<AtomicU32>,
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

fn try_acquire_slot(counter: &Arc<AtomicU32>, max_sessions: u32) -> Option<(SlotGuard, u32)> {
    let mut current = counter.load(Ordering::SeqCst);
    loop {
        if current >= max_sessions {
            return None;
        }
        let next = current + 1;
        match counter.compare_exchange_weak(current, next, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => {
                return Some((
                    SlotGuard {
                        counter: Arc::clone(counter),
                    },
                    next,
                ));
            }
            Err(observed) => current = observed,
        }
    }
}

struct Outbound {
    tx: mpsc::Sender<Result<ServerFrame, Status>>,
    next_seq: u64,
}

impl Outbound {
    async fn send(&mut self, payload: server_frame::Payload) -> bool {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.tx
            .send(Ok(ServerFrame {
                seq,
                payload: Some(payload),
            }))
            .await
            .is_ok()
    }

    async fn send_fatal(
        &mut self,
        code: ErrorCode,
        message: impl Into<String>,
        retryable: bool,
        close_reason: CloseReason,
        generation: Option<u64>,
        last_completed: Option<u64>,
    ) {
        let message = message.into();
        let _ = self
            .send(server_frame::Payload::Error(SessionError {
                code: code as i32,
                message: message.clone(),
                fatal: true,
                retryable,
                retry_after_ms: retryable.then_some(500),
                utterance_generation: generation,
                engine_request_id: String::new(),
            }))
            .await;
        let _ = self
            .send(server_frame::Payload::Closed(SessionClosed {
                reason: close_reason as i32,
                message,
                last_completed_generation: last_completed,
            }))
            .await;
    }

    async fn send_shutdown(&mut self, last_completed: Option<u64>) {
        let _ = tokio::time::timeout(
            Duration::from_millis(100),
            self.send(server_frame::Payload::Closed(SessionClosed {
                reason: CloseReason::ServerShutdown as i32,
                message: "server shutting down".to_string(),
                last_completed_generation: last_completed,
            })),
        )
        .await;
    }
}

async fn wait_stopped(stopped: &mut Option<watch::Receiver<bool>>) {
    match stopped {
        Some(rx) => {
            let _ = rx.wait_for(|stop| *stop).await;
        }
        None => std::future::pending().await,
    }
}

async fn wait_gate(gate: Option<&Arc<Notify>>) {
    match gate {
        Some(gate) => gate.notified().await,
        None => std::future::pending().await,
    }
}

async fn wait_timeout(timeout_ms: Option<u32>) {
    match timeout_ms {
        Some(ms) => tokio::time::sleep(Duration::from_millis(u64::from(ms))).await,
        None => std::future::pending().await,
    }
}

struct PendingCommit {
    generation: u64,
    item_id: String,
    samples: u64,
    duration_ms: u32,
    script: UtteranceScript,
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

fn proto_format_to_worker(fmt: &ProtoAudioFormat) -> Option<RealtimeAudioFormat> {
    let encoding = match AudioEncoding::try_from(fmt.encoding).ok()? {
        AudioEncoding::PcmS16le => RealtimeAudioEncoding::PcmS16le,
        AudioEncoding::Unspecified => return None,
    };
    let out = RealtimeAudioFormat {
        encoding,
        sample_rate_hz: fmt.sample_rate_hz,
        channels: fmt.channels,
    };
    out.validate().ok()?;
    Some(out)
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single-loop mock session state machine keeps ordering and cleanup invariants in one place"
)]
async fn run_session(
    mut inbound: Streaming<ClientFrame>,
    mut out: Outbound,
    caps: NativeRealtimeCapabilities,
    ready: Arc<AtomicBool>,
    scripts: Arc<Mutex<HashMap<u64, UtteranceScript>>>,
    queued_scripts: Arc<Mutex<VecDeque<UtteranceScript>>>,
    default_script: UtteranceScript,
    active_sessions: Arc<AtomicU32>,
    recorded_frames: Arc<Mutex<Vec<ClientFrame>>>,
    frame_notify: Arc<Notify>,
    mut stopped: Option<watch::Receiver<bool>>,
) {
    let mut expected_seq = 1u64;
    let mut opened = false;
    let mut _slot: Option<SlotGuard> = None;
    let mut accepted_format = None;
    let mut include_provisional = false;
    let mut active_gen = 1u64;
    let mut buffered_samples = 0u64;
    let mut buffered_bytes = 0u64;
    let mut last_completed: Option<u64> = None;
    let mut pending: VecDeque<PendingCommit> = VecDeque::new();
    let mut client_eof = false;

    loop {
        while pending
            .front()
            .is_some_and(|commit| commit.script.release_gate.is_none())
        {
            let Some(commit) = pending.pop_front() else {
                break;
            };
            if !emit_commit(&mut out, commit, include_provisional, &mut last_completed).await {
                return;
            }
        }

        if client_eof {
            if let Some(commit) = pending.pop_front() {
                if let Some(gate) = commit.script.release_gate.clone() {
                    tokio::select! {
                        biased;
                        () = wait_stopped(&mut stopped) => {
                            out.send_shutdown(last_completed).await;
                            return;
                        }
                        () = out.tx.closed() => return,
                        () = gate.notified() => {}
                    }
                }
                if !emit_commit(&mut out, commit, include_provisional, &mut last_completed).await {
                    return;
                }
                continue;
            }
            // Half-close discards uncommitted audio and closes cleanly once commits finish.
            let _ = out
                .send(server_frame::Payload::Closed(SessionClosed {
                    reason: CloseReason::ClientHalfClose as i32,
                    message: "client half-closed".to_string(),
                    last_completed_generation: last_completed,
                }))
                .await;
            return;
        }

        let front_gate = pending
            .front()
            .and_then(|commit| commit.script.release_gate.clone());
        let deadline_ms = if !opened {
            (caps.limits.setup_timeout_ms > 0).then_some(caps.limits.setup_timeout_ms)
        } else if pending.is_empty() {
            // Only committed utterances suspend idle timeout; uncommitted audio still expires.
            (caps.limits.idle_timeout_ms > 0).then_some(caps.limits.idle_timeout_ms)
        } else {
            None
        };

        let frame = tokio::select! {
            biased;
            () = wait_stopped(&mut stopped) => {
                out.send_shutdown(last_completed).await;
                return;
            }
            () = out.tx.closed() => return,
            () = wait_gate(front_gate.as_ref()), if front_gate.is_some() => {
                if let Some(commit) = pending.pop_front() {
                    if !emit_commit(&mut out, commit, include_provisional, &mut last_completed).await {
                        return;
                    }
                }
                continue;
            }
            () = wait_timeout(deadline_ms), if deadline_ms.is_some() => {
                let (reason, message) = if opened {
                    (CloseReason::IdleTimeout, "session idle timeout expired")
                } else {
                    (CloseReason::SetupTimeout, "session setup timeout expired")
                };
                let _ = out
                    .send(server_frame::Payload::Closed(SessionClosed {
                        reason: reason as i32,
                        message: message.to_string(),
                        last_completed_generation: last_completed,
                    }))
                    .await;
                return;
            }
            frame = inbound.message() => match frame {
                Ok(Some(frame)) => frame,
                Ok(None) => {
                    client_eof = true;
                    continue;
                }
                Err(status) => {
                    let _ = out.tx.send(Err(status)).await;
                    return;
                }
            },
        };
        lock_unpoisoned(&recorded_frames).push(frame.clone());
        frame_notify.notify_waiters();

        let encoded_len = frame.encoded_len();
        if encoded_len > caps.limits.max_frame_bytes as usize {
            out.send_fatal(
                ErrorCode::FrameTooLarge,
                format!(
                    "encoded ClientFrame size {encoded_len} exceeds max_frame_bytes {}",
                    caps.limits.max_frame_bytes
                ),
                false,
                CloseReason::ProtocolError,
                None,
                last_completed,
            )
            .await;
            return;
        }

        if frame.seq != expected_seq {
            out.send_fatal(
                ErrorCode::ProtocolViolation,
                format!("expected seq {expected_seq}, got {}", frame.seq),
                false,
                CloseReason::ProtocolError,
                None,
                last_completed,
            )
            .await;
            return;
        }
        let Some(next_seq) = expected_seq.checked_add(1) else {
            out.send_fatal(
                ErrorCode::ProtocolViolation,
                "client sequence counter overflow",
                false,
                CloseReason::ProtocolError,
                None,
                last_completed,
            )
            .await;
            return;
        };
        expected_seq = next_seq;

        let Some(payload) = frame.payload else {
            out.send_fatal(
                ErrorCode::InvalidFrame,
                "missing ClientFrame payload",
                false,
                CloseReason::ProtocolError,
                None,
                last_completed,
            )
            .await;
            return;
        };

        if !opened {
            match payload {
                client_frame::Payload::Open(open) => {
                    if let Err(msg) = validate_session_id(&open.session_id) {
                        out.send_fatal(
                            ErrorCode::InvalidFrame,
                            msg,
                            false,
                            CloseReason::ProtocolError,
                            None,
                            None,
                        )
                        .await;
                        return;
                    }
                    if !caps.supports_version(open.protocol_version) {
                        out.send_fatal(
                            ErrorCode::UnsupportedVersion,
                            format!("unsupported protocol_version {}", open.protocol_version),
                            false,
                            CloseReason::ProtocolError,
                            None,
                            None,
                        )
                        .await;
                        return;
                    }
                    if open.model_id != caps.model_id {
                        out.send_fatal(
                            ErrorCode::UnsupportedModel,
                            format!("model {:?} is not loaded", open.model_id),
                            false,
                            CloseReason::ProtocolError,
                            None,
                            None,
                        )
                        .await;
                        return;
                    }
                    if ProtoOperation::try_from(open.operation) != Ok(ProtoOperation::Transcription)
                    {
                        out.send_fatal(
                            ErrorCode::UnsupportedOperation,
                            "only TRANSCRIPTION is supported",
                            false,
                            CloseReason::ProtocolError,
                            None,
                            None,
                        )
                        .await;
                        return;
                    }
                    if TurnDetectionMode::try_from(open.turn_detection)
                        != Ok(TurnDetectionMode::Manual)
                    {
                        out.send_fatal(
                            ErrorCode::UnsupportedOperation,
                            "only MANUAL turn detection is supported",
                            false,
                            CloseReason::ProtocolError,
                            None,
                            None,
                        )
                        .await;
                        return;
                    }
                    let Some(proto_fmt) = open.input_format else {
                        out.send_fatal(
                            ErrorCode::UnsupportedAudioFormat,
                            "missing input_format",
                            false,
                            CloseReason::ProtocolError,
                            None,
                            None,
                        )
                        .await;
                        return;
                    };
                    let Some(worker_fmt) = proto_format_to_worker(&proto_fmt) else {
                        out.send_fatal(
                            ErrorCode::UnsupportedAudioFormat,
                            "invalid input_format",
                            false,
                            CloseReason::ProtocolError,
                            None,
                            None,
                        )
                        .await;
                        return;
                    };
                    if !caps.supported_input_formats.contains(&worker_fmt) {
                        out.send_fatal(
                            ErrorCode::UnsupportedAudioFormat,
                            "requested input_format is not supported",
                            false,
                            CloseReason::ProtocolError,
                            None,
                            None,
                        )
                        .await;
                        return;
                    }
                    let dp_rank = match open.dp_rank {
                        Some(rank) if caps.supports_dp_rank(rank) => rank,
                        Some(rank) => {
                            out.send_fatal(
                                ErrorCode::RankUnavailable,
                                format!("dp_rank {rank} is unavailable"),
                                false,
                                CloseReason::ProtocolError,
                                None,
                                None,
                            )
                            .await;
                            return;
                        }
                        None => caps.available_dp_ranks.first().copied().unwrap_or(0),
                    };
                    if !ready.load(Ordering::SeqCst) {
                        out.send_fatal(
                            ErrorCode::NotReady,
                            "worker realtime service is not ready",
                            true,
                            CloseReason::Draining,
                            None,
                            None,
                        )
                        .await;
                        return;
                    }
                    let Some((guard, active)) =
                        try_acquire_slot(&active_sessions, caps.max_sessions)
                    else {
                        out.send_fatal(
                            ErrorCode::CapacityExhausted,
                            "realtime session slot capacity exhausted",
                            true,
                            CloseReason::SessionLimitExceeded,
                            None,
                            None,
                        )
                        .await;
                        return;
                    };
                    _slot = Some(guard);
                    accepted_format = Some(proto_fmt);
                    include_provisional = open.include_provisional_partials;
                    opened = true;
                    if !out
                        .send(server_frame::Payload::OpenAck(OpenAck {
                            session_id: open.session_id,
                            protocol_version: open.protocol_version,
                            model_id: caps.model_id.clone(),
                            model_revision: caps.model_revision.clone(),
                            engine: caps.engine.clone(),
                            dp_rank,
                            accepted_input_format: Some(proto_fmt),
                            initial_generation: active_gen,
                            limits: Some(proto_limits(caps.limits)),
                            active_sessions: active,
                            max_sessions: caps.max_sessions,
                        }))
                        .await
                    {
                        return;
                    }
                }
                client_frame::Payload::Close(close) => {
                    let _ = out
                        .send(server_frame::Payload::Closed(SessionClosed {
                            reason: CloseReason::ClientRequested as i32,
                            message: close.message,
                            last_completed_generation: None,
                        }))
                        .await;
                    return;
                }
                _ => {
                    out.send_fatal(
                        ErrorCode::NotOpen,
                        "first frame must be OpenSession",
                        false,
                        CloseReason::ProtocolError,
                        None,
                        None,
                    )
                    .await;
                    return;
                }
            }
            continue;
        }

        let Some(fmt) = accepted_format.as_ref() else {
            return;
        };
        match payload {
            client_frame::Payload::Open(_) => {
                out.send_fatal(
                    ErrorCode::DuplicateOpen,
                    "duplicate OpenSession on already-open stream",
                    false,
                    CloseReason::ProtocolError,
                    None,
                    last_completed,
                )
                .await;
                return;
            }
            client_frame::Payload::Append(append) => {
                if append.utterance_generation != active_gen {
                    out.send_fatal(
                        ErrorCode::StaleGeneration,
                        format!(
                            "expected generation {active_gen}, got {}",
                            append.utterance_generation
                        ),
                        false,
                        CloseReason::ProtocolError,
                        Some(append.utterance_generation),
                        last_completed,
                    )
                    .await;
                    return;
                }
                let samples =
                    match validate_pcm_chunk(&append.pcm, fmt, caps.limits.max_audio_chunk_bytes) {
                        Ok(samples) => samples,
                        Err(msg) => {
                            let code =
                                if append.pcm.len() > caps.limits.max_audio_chunk_bytes as usize {
                                    ErrorCode::FrameTooLarge
                                } else {
                                    ErrorCode::InvalidAudioData
                                };
                            out.send_fatal(
                                code,
                                msg,
                                false,
                                CloseReason::ProtocolError,
                                Some(append.utterance_generation),
                                last_completed,
                            )
                            .await;
                            return;
                        }
                    };
                if append.sample_offset != buffered_samples {
                    out.send_fatal(
                        ErrorCode::InvalidAudioData,
                        format!(
                            "sample_offset mismatch: expected {buffered_samples}, got {}",
                            append.sample_offset
                        ),
                        false,
                        CloseReason::ProtocolError,
                        Some(append.utterance_generation),
                        last_completed,
                    )
                    .await;
                    return;
                }
                let new_bytes = buffered_bytes.saturating_add(append.pcm.len() as u64);
                let new_samples = buffered_samples.saturating_add(samples);
                let new_ms = samples_to_ms(new_samples, fmt.sample_rate_hz);
                if new_bytes > caps.limits.max_buffered_bytes
                    || new_ms > caps.limits.max_buffered_audio_ms
                {
                    out.send_fatal(
                        ErrorCode::BufferExceeded,
                        "session audio buffer limit exceeded",
                        false,
                        CloseReason::ProtocolError,
                        Some(append.utterance_generation),
                        last_completed,
                    )
                    .await;
                    return;
                }
                if caps.limits.max_utterance_duration_ms > 0
                    && new_ms > caps.limits.max_utterance_duration_ms
                {
                    out.send_fatal(
                        ErrorCode::UtteranceTooLong,
                        "utterance exceeds max_utterance_duration_ms",
                        false,
                        CloseReason::ProtocolError,
                        Some(append.utterance_generation),
                        last_completed,
                    )
                    .await;
                    return;
                }
                buffered_bytes = new_bytes;
                buffered_samples = new_samples;
            }
            client_frame::Payload::Commit(commit) => {
                if let Err(msg) = validate_item_id(&commit.item_id) {
                    out.send_fatal(
                        ErrorCode::InvalidFrame,
                        msg,
                        false,
                        CloseReason::ProtocolError,
                        Some(commit.utterance_generation),
                        last_completed,
                    )
                    .await;
                    return;
                }
                if commit.utterance_generation != active_gen {
                    out.send_fatal(
                        ErrorCode::StaleGeneration,
                        format!(
                            "expected generation {active_gen}, got {}",
                            commit.utterance_generation
                        ),
                        false,
                        CloseReason::ProtocolError,
                        Some(commit.utterance_generation),
                        last_completed,
                    )
                    .await;
                    return;
                }
                if buffered_samples == 0 || commit.total_samples == 0 {
                    // Empty commit is non-fatal: session stays open at the same generation.
                    if !out
                        .send(server_frame::Payload::Error(SessionError {
                            code: ErrorCode::EmptyCommit as i32,
                            message: "cannot commit an empty audio buffer".to_string(),
                            fatal: false,
                            retryable: false,
                            retry_after_ms: None,
                            utterance_generation: Some(commit.utterance_generation),
                            engine_request_id: String::new(),
                        }))
                        .await
                    {
                        return;
                    }
                    continue;
                }
                if commit.total_samples != buffered_samples {
                    out.send_fatal(
                        ErrorCode::InvalidAudioData,
                        format!(
                            "total_samples mismatch: expected {buffered_samples}, got {}",
                            commit.total_samples
                        ),
                        false,
                        CloseReason::ProtocolError,
                        Some(commit.utterance_generation),
                        last_completed,
                    )
                    .await;
                    return;
                }
                let Some(next_gen) = active_gen.checked_add(1) else {
                    out.send_fatal(
                        ErrorCode::ProtocolViolation,
                        "utterance_generation overflow on commit",
                        false,
                        CloseReason::ProtocolError,
                        Some(commit.utterance_generation),
                        last_completed,
                    )
                    .await;
                    return;
                };
                let duration_ms = samples_to_ms(buffered_samples, fmt.sample_rate_hz);
                let generation = active_gen;
                active_gen = next_gen;
                let samples = buffered_samples;
                buffered_samples = 0;
                buffered_bytes = 0;
                if !out
                    .send(server_frame::Payload::Committed(UtteranceCommitted {
                        utterance_generation: generation,
                        item_id: commit.item_id.clone(),
                        total_samples: samples,
                        audio_duration_ms: duration_ms,
                    }))
                    .await
                {
                    return;
                }
                let script = lock_unpoisoned(&scripts)
                    .get(&generation)
                    .cloned()
                    .or_else(|| lock_unpoisoned(&queued_scripts).pop_front())
                    .unwrap_or_else(|| default_script.clone());
                pending.push_back(PendingCommit {
                    generation,
                    item_id: commit.item_id,
                    samples,
                    duration_ms,
                    script,
                });
            }
            client_frame::Payload::Clear(clear) => {
                let oldest_gen = pending.front().map_or(active_gen, |c| c.generation);
                if clear.utterance_generation < oldest_gen {
                    if !out
                        .send(server_frame::Payload::Error(SessionError {
                            code: ErrorCode::StaleGeneration as i32,
                            message: "stale clear generation".to_string(),
                            fatal: false,
                            retryable: false,
                            retry_after_ms: None,
                            utterance_generation: Some(clear.utterance_generation),
                            engine_request_id: String::new(),
                        }))
                        .await
                    {
                        return;
                    }
                    continue;
                }
                let Some(next) = clear.utterance_generation.checked_add(1) else {
                    out.send_fatal(
                        ErrorCode::ProtocolViolation,
                        "utterance_generation overflow on clear",
                        false,
                        CloseReason::ProtocolError,
                        Some(clear.utterance_generation),
                        last_completed,
                    )
                    .await;
                    return;
                };
                let mut discarded = 0u64;
                while pending
                    .front()
                    .is_some_and(|c| c.generation <= clear.utterance_generation)
                {
                    let Some(commit) = pending.pop_front() else {
                        break;
                    };
                    if commit.script.inject_stale_on_clear {
                        let _ = out
                            .send(server_frame::Payload::Partial(TranscriptPartial {
                                utterance_generation: commit.generation,
                                partial_seq: 99,
                                kind: PartialKind::StableDelta as i32,
                                text: "stale".to_string(),
                                engine_request_id: commit.script.engine_request_id.clone(),
                                submission_ordinal: commit.script.submission_ordinal,
                                audio_end_ms: commit.duration_ms,
                                token_count: 1,
                            }))
                            .await;
                    }
                    discarded = discarded.saturating_add(commit.samples);
                }
                if clear.utterance_generation >= active_gen {
                    discarded = discarded.saturating_add(buffered_samples);
                    buffered_samples = 0;
                    buffered_bytes = 0;
                    active_gen = next;
                }
                if !out
                    .send(server_frame::Payload::Cleared(UtteranceCleared {
                        utterance_generation: clear.utterance_generation,
                        next_generation: active_gen,
                        discarded_samples: discarded,
                    }))
                    .await
                {
                    return;
                }
            }
            client_frame::Payload::Cancel(cancel) => {
                let target = cancel.utterance_generation;
                if let Some(pos) = pending.iter().position(|c| c.generation == target) {
                    let Some(next) = target.checked_add(1) else {
                        out.send_fatal(
                            ErrorCode::ProtocolViolation,
                            "utterance_generation overflow on cancel",
                            false,
                            CloseReason::ProtocolError,
                            Some(target),
                            last_completed,
                        )
                        .await;
                        return;
                    };
                    pending.remove(pos);
                    active_gen = active_gen.max(next);
                } else if target == active_gen {
                    let Some(next) = target.checked_add(1) else {
                        out.send_fatal(
                            ErrorCode::ProtocolViolation,
                            "utterance_generation overflow on cancel",
                            false,
                            CloseReason::ProtocolError,
                            Some(target),
                            last_completed,
                        )
                        .await;
                        return;
                    };
                    active_gen = next;
                    buffered_samples = 0;
                    buffered_bytes = 0;
                } else {
                    if !out
                        .send(server_frame::Payload::Error(SessionError {
                            code: ErrorCode::StaleGeneration as i32,
                            message: format!(
                                "cancel generation {target} does not match an active or pending utterance"
                            ),
                            fatal: false,
                            retryable: false,
                            retry_after_ms: None,
                            utterance_generation: Some(target),
                            engine_request_id: String::new(),
                        }))
                        .await
                    {
                        return;
                    }
                    continue;
                }
                if !out
                    .send(server_frame::Payload::Error(SessionError {
                        code: ErrorCode::Cancelled as i32,
                        message: cancel.reason,
                        fatal: false,
                        retryable: false,
                        retry_after_ms: None,
                        utterance_generation: Some(target),
                        engine_request_id: String::new(),
                    }))
                    .await
                {
                    return;
                }
            }
            client_frame::Payload::Close(close) => {
                let reason = CloseReason::try_from(close.reason)
                    .ok()
                    .filter(|&r| r != CloseReason::Unspecified)
                    .unwrap_or(CloseReason::ClientRequested);
                let _ = out
                    .send(server_frame::Payload::Closed(SessionClosed {
                        reason: reason as i32,
                        message: close.message,
                        last_completed_generation: last_completed,
                    }))
                    .await;
                return;
            }
        }
    }
}

async fn emit_commit(
    out: &mut Outbound,
    commit: PendingCommit,
    include_provisional: bool,
    last_completed: &mut Option<u64>,
) -> bool {
    let mut partial_seq = 0u64;
    for partial in commit.script.partials {
        if !include_provisional && partial.kind != PartialKind::StableDelta {
            continue;
        }
        partial_seq += 1;
        if !out
            .send(server_frame::Payload::Partial(TranscriptPartial {
                utterance_generation: commit.generation,
                partial_seq,
                kind: partial.kind as i32,
                text: partial.text,
                engine_request_id: partial.engine_request_id,
                submission_ordinal: partial.submission_ordinal,
                audio_end_ms: partial.audio_end_ms,
                token_count: partial.token_count,
            }))
            .await
        {
            return false;
        }
    }
    if let Some((code, message, fatal)) = commit.script.error {
        if fatal {
            out.send_fatal(
                code,
                message,
                false,
                CloseReason::EngineError,
                Some(commit.generation),
                *last_completed,
            )
            .await;
            return false;
        }
        return out
            .send(server_frame::Payload::Error(SessionError {
                code: code as i32,
                message,
                fatal: false,
                retryable: false,
                retry_after_ms: None,
                utterance_generation: Some(commit.generation),
                engine_request_id: commit.script.engine_request_id,
            }))
            .await;
    }
    let output_tokens =
        u32::try_from(commit.script.final_text.split_whitespace().count()).unwrap_or(u32::MAX);
    let ok = out
        .send(server_frame::Payload::Final(TranscriptFinal {
            utterance_generation: commit.generation,
            item_id: commit.item_id,
            text: commit.script.final_text,
            engine_request_id: commit.script.engine_request_id,
            submission_ordinal: commit.script.submission_ordinal,
            usage: Some(TranscriptUsage {
                input_audio_ms: commit.duration_ms,
                input_tokens: 0,
                output_tokens,
                total_tokens: output_tokens,
                cached_tokens: 0,
                reencoded_audio_ms: commit.duration_ms,
                audio_tokens: 0,
            }),
            detected_language: commit.script.detected_language,
        }))
        .await;
    if ok {
        *last_completed = Some(commit.generation);
    }
    ok
}

#[tonic::async_trait]
impl RealtimeService for MockRealtimeService {
    type SessionStream = ReceiverStream<Result<ServerFrame, Status>>;

    async fn get_capabilities(
        &self,
        _request: Request<GetCapabilitiesRequest>,
    ) -> Result<Response<GetCapabilitiesResponse>, Status> {
        let resp = match &self.mode {
            RealtimeMockMode::Supported {
                capabilities,
                ready,
                ..
            } => {
                let mut resp = capabilities_from_worker(capabilities);
                resp.ready = ready.load(Ordering::SeqCst);
                resp
            }
            RealtimeMockMode::Unsupported { engine, reason } => {
                unsupported_capabilities(engine.clone(), reason.clone())
            }
        };
        Ok(Response::new(resp))
    }

    async fn session(
        &self,
        request: Request<Streaming<ClientFrame>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        match &self.mode {
            RealtimeMockMode::Unsupported { reason, .. } => {
                Err(Status::unimplemented(reason.clone()))
            }
            RealtimeMockMode::Supported {
                capabilities,
                ready,
                scripts,
                queued_scripts,
                default_script,
                outbound_capacity,
                frame_notify,
            } => {
                let (tx, rx) = mpsc::channel(*outbound_capacity);
                let out = Outbound { tx, next_seq: 1 };
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test-only mock session task exits when its gRPC stream or mock server stops"
                )]
                tokio::spawn(run_session(
                    request.into_inner(),
                    out,
                    capabilities.clone(),
                    Arc::clone(ready),
                    Arc::clone(scripts),
                    Arc::clone(queued_scripts),
                    default_script.clone(),
                    Arc::clone(&self.active_sessions),
                    Arc::clone(&self.recorded_frames),
                    Arc::clone(frame_notify),
                    self.stopped.clone(),
                ));
                Ok(Response::new(ReceiverStream::new(rx)))
            }
        }
    }
}
