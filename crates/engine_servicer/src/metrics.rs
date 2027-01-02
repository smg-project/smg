//! Prometheus metrics of a servicer, whichever engine it serves: the
//! `smg_servicer_*` families, observed at the points the request path
//! already passes, and the `GET /metrics` listener that renders them.
//!
//! The recorder is this module's own instance, never the process-global one:
//! a process that hosts a servicer beside another metrics user (the Python
//! extension links the gateway too) never fights over the global recorder,
//! and two servicers in one process keep two registries. Every handle is
//! resolved once, per rank and per label value, when the servicer starts;
//! the request path never builds a key, hashes a label or takes a lock.
//!
//! What the request path does, and nothing else: one clock read at arrival,
//! one clock read plus one histogram push and two atomic adds at the first
//! output, one atomic add (and, with the inter-token histogram on, one clock
//! read and one push) per output chunk, and one clock read plus a handful of
//! pushes when the stream ends. Counters are plain atomics the scrape maps
//! onto Prometheus counters; the one per-chunk histogram sits behind a
//! pressure sampler that drops observations above a bound and counts the
//! drops, so a scraper that never comes cannot grow the process. Without a
//! listener nothing is recorded beyond the token totals the stats line reads.
//!
//! The listener runs on a dedicated thread with its own runtime: a slow or
//! concurrent scraper never shares the request runtime. It binds beside the
//! gRPC listener, before the engine connects, so a scrape during the engine's
//! start answers; `stop` closes it at once (a scrape in flight gets its bytes
//! or a reset), inside the lifecycle owner's stop budget. A scrape that fails
//! answers 500 for that scrape alone and is counted; the next one renders
//! again.

use std::{
    future::IntoFuture,
    net::SocketAddr,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    extract::State as AxumState,
    http::{header::CONTENT_TYPE, StatusCode},
    response::IntoResponse,
    routing::get,
    Router,
};
use engine_zmq_client::protocol::{
    cache_hits::{CacheHitSource, CacheHits},
    StepMetrics,
};
use futures::FutureExt;
use metrics::{Counter, Gauge, Histogram, Key, KeyName, Label, Level, Metadata, Recorder};
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder, PrometheusHandle};
use smg_grpc_client::{vllm_proto as vllm, WorkerMediaFault};
use tokio::{net::TcpListener, time::Instant};
use tonic::{Code, Status};
use tracing::{info, warn};

use crate::{realtime::RealtimeAccountingSnapshot, ServerThread, ServicerError, Shutdown};

const CONTENT_TYPE_PROMETHEUS: &str = "text/plain; version=0.0.4; charset=utf-8";
pub(crate) const UPKEEP_INTERVAL: Duration = Duration::from_secs(5);
pub(crate) const ITL_PENDING_BOUND: u32 = 512 * 1024;
const METRICS_STOP_FLOOR: Duration = Duration::from_millis(500);

/// vLLM's time-to-first-token buckets (seconds): the same edges, so a
/// dashboard built for the engine's own server reads this family by `le`.
pub(crate) const TTFT_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];
/// vLLM's inter-token latency buckets (seconds), for the per-chunk latency
/// and the per-request mean.
pub(crate) const INTER_TOKEN_BUCKETS: &[f64] = &[
    0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0,
    40.0, 80.0,
];
/// vLLM's request latency buckets (seconds), for the end-to-end latency.
pub(crate) const REQUEST_LATENCY_BUCKETS: &[f64] = &[
    0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0,
    480.0, 960.0, 1920.0, 7680.0,
];
pub(crate) const PARAMS_N_BUCKETS: &[f64] = &[1.0, 2.0, 5.0, 10.0, 20.0];
pub(crate) const MEDIA_ITEMS_BUCKETS: &[f64] =
    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 16.0, 32.0, 64.0];
const DEFAULT_MAX_MODEL_LEN: u32 = 32_768;

/// A 1-2-5 series of bucket edges up to `max_value`, as vLLM's `build_1_2_5_buckets`.
pub(crate) fn one_two_five_buckets(max_value: u32) -> Vec<f64> {
    let max_value = f64::from(max_value.max(1));
    let mut buckets = Vec::new();
    let mut exponent = 0;
    loop {
        for mantissa in [1.0, 2.0, 5.0] {
            let value = mantissa * 10f64.powi(exponent);
            if value > max_value {
                return buckets;
            }
            buckets.push(value);
        }
        exponent += 1;
    }
}

/// A fan-out (`n > 1`) is one request: its reason is that of the last choice to end, with an abort
/// winning over the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum FinishReason {
    Stop = 0,
    Length = 1,
    Abort = 2,
    Error = 3,
    Cut = 4,
}

impl FinishReason {
    const ALL: [Self; 5] = [
        Self::Stop,
        Self::Length,
        Self::Abort,
        Self::Error,
        Self::Cut,
    ];
    const NONE: u8 = u8::MAX;

    const fn label(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Abort => "abort",
            Self::Error => "error",
            Self::Cut => "cut",
        }
    }

    /// Anything other than `length`, `abort` or `error` counts as a stop, the way the adapters
    /// normalize an unknown wire value.
    pub(crate) fn from_wire(finish_reason: &str) -> Self {
        match finish_reason {
            "length" => Self::Length,
            "abort" => Self::Abort,
            "error" => Self::Error,
            _ => Self::Stop,
        }
    }

    fn from_u8(value: u8) -> Option<Self> {
        Self::ALL.into_iter().find(|reason| *reason as u8 == value)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    DuplicateId = 0,
    Draining = 1,
    InvalidArgument = 2,
    Media = 3,
}

impl Refusal {
    const ALL: [Self; 4] = [
        Self::DuplicateId,
        Self::Draining,
        Self::InvalidArgument,
        Self::Media,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::DuplicateId => "duplicate_id",
            Self::Draining => "draining",
            Self::InvalidArgument => "invalid_argument",
            Self::Media => "media",
        }
    }
}

/// The one refusal told apart by its text: must match the registry's draining message.
pub(crate) const DRAINING_MESSAGE: &str = "servicer is draining";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ServicerState {
    Starting = 0,
    Serving = 1,
    Draining = 2,
    EngineDown = 3,
    WarmingUp = 4,
}

impl ServicerState {
    const ALL: [Self; 5] = [
        Self::Starting,
        Self::Serving,
        Self::Draining,
        Self::EngineDown,
        Self::WarmingUp,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Serving => "serving",
            Self::Draining => "draining",
            Self::EngineDown => "engine_down",
            Self::WarmingUp => "warming_up",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Snapshot {
    pub(crate) active: usize,
    pub(crate) state: Option<ServicerState>,
    pub(crate) realtime: Option<RealtimeAccountingSnapshot>,
}

pub(crate) struct Identity {
    pub(crate) model: String,
    pub(crate) wire: &'static str,
    pub(crate) ranks: usize,
    pub(crate) max_model_len: u32,
    pub(crate) matches_string_stops: bool,
    /// Whether this servicer processes media itself (the worker-side media
    /// path): the three media families are registered only then, so a wire
    /// that measures no media exports no media series.
    pub(crate) processes_media: bool,
    /// Whether the engine reports vLLM step stats (cache hits, preemptions, eager steps, KV transfers).
    pub(crate) reports_cache_hits: bool,
    /// Whether a native realtime session backend is mounted: realtime families are registered only
    /// then so unary-only servicers export no realtime series.
    pub(crate) serves_realtime: bool,
}

/// The handles of one data-parallel rank.
struct RankHandles {
    requests_total: [Counter; FinishReason::ALL.len()],
    prompt_tokens: Counter,
    prompt_tokens_cached: Counter,
    /// Indexed by [`CacheHitSource`] discriminant.
    prompt_tokens_cached_by_source: Option<[Counter; CacheHitSource::ALL.len()]>,
    step_telemetry: Option<StepTelemetryHandles>,
    generation_tokens: Counter,
    string_stops: Option<Counter>,
    time_to_first_token: Histogram,
    e2e_latency: Histogram,
    time_per_output_token: Histogram,
    inter_token_latency: Histogram,
    request_prompt_tokens: Histogram,
    request_generation_tokens: Histogram,
    request_params_max_tokens: Histogram,
    request_params_n: Histogram,
}

struct StepTelemetryHandles {
    rank: Box<str>,
    preemptions: Counter,
    eager_steps: OnceLock<Counter>,
    bytes: Counter,
    failures: Counter,
    expired: Counter,
    duration: Histogram,
}

/// These exist whether or not a listener does: the periodic stats line reads the token totals.
#[derive(Default)]
struct RankTotals {
    prompt_tokens: AtomicU64,
    prompt_tokens_cached: AtomicU64,
    generation_tokens: AtomicU64,
    string_stops: AtomicU64,
}

struct Recorded {
    handle: PrometheusHandle,
    ranks: Vec<RankHandles>,
    other_rank: OnceLock<RankHandles>,
    registrar: Registrar,
    refused: [Counter; Refusal::ALL.len()],
    errors: Vec<OnceLock<Counter>>,
    active: Gauge,
    state: [Gauge; ServicerState::ALL.len()],
    dropped_inter_token: Counter,
    dropped_kv: Option<Counter>,
    scrape_seconds: Gauge,
    scrapes_ok: Counter,
    scrapes_failed: Counter,
    media_items: Option<[Histogram; MEDIA_MODALITIES.len()]>,
    media_stages: Option<[Histogram; MediaStage::ALL.len()]>,
    media_outcomes: Option<[Counter; MediaOutcome::ALL.len()]>,
    realtime: Option<RealtimeHandles>,
}

struct Registrar {
    recorder: metrics_exporter_prometheus::PrometheusRecorder,
    model: String,
    wire: &'static str,
}

impl Registrar {
    fn metadata() -> Metadata<'static> {
        Metadata::new(module_path!(), Level::INFO, Some(module_path!()))
    }

    fn labels(&self, extra: &[(&'static str, &str)]) -> Vec<Label> {
        let mut labels = Vec::with_capacity(2 + extra.len());
        labels.push(Label::new("model", self.model.clone()));
        labels.push(Label::new("wire", self.wire));
        for (name, value) in extra {
            labels.push(Label::new(*name, value.to_string()));
        }
        labels
    }

    fn counter(&self, name: &'static str, extra: &[(&'static str, &str)]) -> Counter {
        let key = Key::from_parts(name, self.labels(extra));
        self.recorder.register_counter(&key, &Self::metadata())
    }

    fn gauge(&self, name: &'static str, extra: &[(&'static str, &str)]) -> Gauge {
        let key = Key::from_parts(name, self.labels(extra));
        self.recorder.register_gauge(&key, &Self::metadata())
    }

    fn histogram(&self, name: &'static str, extra: &[(&'static str, &str)]) -> Histogram {
        let key = Key::from_parts(name, self.labels(extra));
        self.recorder.register_histogram(&key, &Self::metadata())
    }

    fn describe_counter(&self, name: &'static str, help: &'static str) {
        self.recorder
            .describe_counter(KeyName::from_const_str(name), None, help.into());
    }

    fn describe_gauge(&self, name: &'static str, help: &'static str) {
        self.recorder
            .describe_gauge(KeyName::from_const_str(name), None, help.into());
    }

    fn describe_histogram(&self, name: &'static str, help: &'static str) {
        self.recorder
            .describe_histogram(KeyName::from_const_str(name), None, help.into());
    }

    fn rank(&self, rank: &str, string_stops: bool, cache_hits: bool) -> RankHandles {
        let labels: &[(&'static str, &str)] = &[("rank", rank)];
        RankHandles {
            requests_total: FinishReason::ALL.map(|reason| {
                self.counter(
                    names::REQUESTS_TOTAL,
                    &[("rank", rank), ("finish_reason", reason.label())],
                )
            }),
            prompt_tokens: self.counter(names::PROMPT_TOKENS_TOTAL, labels),
            prompt_tokens_cached: self.counter(names::PROMPT_TOKENS_CACHED_TOTAL, labels),
            prompt_tokens_cached_by_source: cache_hits.then(|| {
                CacheHitSource::ALL.map(|source| {
                    self.counter(
                        names::PROMPT_TOKENS_CACHED_BY_SOURCE_TOTAL,
                        &[("rank", rank), ("source", source.label())],
                    )
                })
            }),
            step_telemetry: cache_hits.then(|| StepTelemetryHandles {
                rank: rank.into(),
                preemptions: self.counter(names::PREEMPTIONS_TOTAL, labels),
                eager_steps: OnceLock::new(),
                bytes: self.counter(names::KV_TRANSFER_BYTES_TOTAL, labels),
                failures: self.counter(names::KV_TRANSFER_FAILURES_TOTAL, labels),
                expired: self.counter(names::KV_TRANSFER_EXPIRED_TOTAL, labels),
                duration: self.histogram(names::KV_TRANSFER_DURATION_SECONDS, labels),
            }),
            generation_tokens: self.counter(names::GENERATION_TOKENS_TOTAL, labels),
            string_stops: string_stops.then(|| self.counter(names::STRING_STOPS_TOTAL, labels)),
            time_to_first_token: self.histogram(names::TIME_TO_FIRST_TOKEN_SECONDS, labels),
            e2e_latency: self.histogram(names::E2E_REQUEST_LATENCY_SECONDS, labels),
            time_per_output_token: self
                .histogram(names::REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS, labels),
            inter_token_latency: self.histogram(names::INTER_TOKEN_LATENCY_SECONDS, labels),
            request_prompt_tokens: self.histogram(names::REQUEST_PROMPT_TOKENS, labels),
            request_generation_tokens: self.histogram(names::REQUEST_GENERATION_TOKENS, labels),
            request_params_max_tokens: self.histogram(names::REQUEST_PARAMS_MAX_TOKENS, labels),
            request_params_n: self.histogram(names::REQUEST_PARAMS_N, labels),
        }
    }
}

pub(crate) mod names {
    pub(crate) const REQUESTS_TOTAL: &str = "smg_servicer_requests_total";
    pub(crate) const REQUESTS_REFUSED_TOTAL: &str = "smg_servicer_requests_refused_total";
    pub(crate) const REQUESTS_ACTIVE: &str = "smg_servicer_requests_active";
    pub(crate) const REQUEST_ERRORS_TOTAL: &str = "smg_servicer_request_errors_total";
    pub(crate) const PROMPT_TOKENS_TOTAL: &str = "smg_servicer_prompt_tokens_total";
    pub(crate) const PROMPT_TOKENS_CACHED_TOTAL: &str = "smg_servicer_prompt_tokens_cached_total";
    pub(crate) const PROMPT_TOKENS_CACHED_BY_SOURCE_TOTAL: &str =
        "smg_servicer_prompt_tokens_cached_by_source_total";
    pub(crate) const PREEMPTIONS_TOTAL: &str = "smg_servicer_preemptions_total";
    pub(crate) const EAGER_STEPS_TOTAL: &str = "smg_servicer_eager_steps_total";
    pub(crate) const KV_TRANSFER_DURATION_SECONDS: &str =
        "smg_servicer_kv_transfer_duration_seconds";
    pub(crate) const KV_TRANSFER_BYTES_TOTAL: &str = "smg_servicer_kv_transfer_bytes_total";
    pub(crate) const KV_TRANSFER_FAILURES_TOTAL: &str = "smg_servicer_kv_transfer_failures_total";
    pub(crate) const KV_TRANSFER_EXPIRED_TOTAL: &str = "smg_servicer_kv_transfer_expired_total";
    pub(crate) const GENERATION_TOKENS_TOTAL: &str = "smg_servicer_generation_tokens_total";
    pub(crate) const STRING_STOPS_TOTAL: &str = "smg_servicer_string_stops_total";
    pub(crate) const TIME_TO_FIRST_TOKEN_SECONDS: &str = "smg_servicer_time_to_first_token_seconds";
    pub(crate) const E2E_REQUEST_LATENCY_SECONDS: &str = "smg_servicer_e2e_request_latency_seconds";
    pub(crate) const REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS: &str =
        "smg_servicer_request_time_per_output_token_seconds";
    pub(crate) const INTER_TOKEN_LATENCY_SECONDS: &str = "smg_servicer_inter_token_latency_seconds";
    pub(crate) const REQUEST_PROMPT_TOKENS: &str = "smg_servicer_request_prompt_tokens";
    pub(crate) const REQUEST_GENERATION_TOKENS: &str = "smg_servicer_request_generation_tokens";
    pub(crate) const REQUEST_PARAMS_MAX_TOKENS: &str = "smg_servicer_request_params_max_tokens";
    pub(crate) const REQUEST_PARAMS_N: &str = "smg_servicer_request_params_n";
    pub(crate) const STATE: &str = "smg_servicer_state";
    pub(crate) const START_TIME_SECONDS: &str = "smg_servicer_start_time_seconds";
    pub(crate) const METRICS_DROPPED_TOTAL: &str = "smg_servicer_metrics_dropped_total";
    pub(crate) const METRICS_SCRAPE_SECONDS: &str = "smg_servicer_metrics_scrape_seconds";
    pub(crate) const METRICS_SCRAPES_TOTAL: &str = "smg_servicer_metrics_scrapes_total";
    pub(crate) const MEDIA_ITEMS_PER_REQUEST: &str = "smg_servicer_media_items_per_request";
    pub(crate) const MEDIA_PROCESSING_SECONDS: &str = "smg_servicer_media_processing_seconds";
    pub(crate) const MEDIA_REQUESTS_TOTAL: &str = "smg_servicer_media_requests_total";
    pub(crate) const REALTIME_OPEN_SLOTS: &str = "smg_servicer_realtime_open_slots";
    pub(crate) const REALTIME_PENDING_OPENS: &str = "smg_servicer_realtime_pending_opens";
    pub(crate) const REALTIME_PROCESSING_UTTERANCES: &str =
        "smg_servicer_realtime_processing_utterances";
    pub(crate) const REALTIME_BACKLOG_SECONDS: &str = "smg_servicer_realtime_backlog_seconds";
    pub(crate) const REALTIME_BUFFERED_BYTES: &str = "smg_servicer_realtime_buffered_bytes";
    pub(crate) const REALTIME_MAX_SESSIONS: &str = "smg_servicer_realtime_max_sessions";
    pub(crate) const REALTIME_SESSIONS_OPENED_TOTAL: &str =
        "smg_servicer_realtime_sessions_opened_total";
    pub(crate) const REALTIME_SESSIONS_REJECTED_TOTAL: &str =
        "smg_servicer_realtime_sessions_rejected_total";
    pub(crate) const REALTIME_SESSIONS_CLOSED_TOTAL: &str =
        "smg_servicer_realtime_sessions_closed_total";
    pub(crate) const REALTIME_UTTERANCES_TOTAL: &str = "smg_servicer_realtime_utterances_total";
    pub(crate) const REALTIME_AUDIO_BYTES_TOTAL: &str = "smg_servicer_realtime_audio_bytes_total";
    pub(crate) const REALTIME_STALE_EVENTS_DROPPED_TOTAL: &str =
        "smg_servicer_realtime_stale_events_dropped_total";
    pub(crate) const REALTIME_UTTERANCE_DURATION_SECONDS: &str =
        "smg_servicer_realtime_utterance_duration_seconds";
    pub(crate) const REALTIME_SESSION_DURATION_SECONDS: &str =
        "smg_servicer_realtime_session_duration_seconds";
    pub(crate) const REALTIME_PREPROCESS_DURATION_SECONDS: &str =
        "smg_servicer_realtime_preprocess_duration_seconds";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RealtimeRejectReason {
    CapacityExhausted = 0,
    Draining = 1,
    WarmingUp = 2,
    NotReady = 3,
    UnsupportedVersion = 4,
    UnsupportedModel = 5,
    UnsupportedOperation = 6,
    UnsupportedAudioFormat = 7,
    RankUnavailable = 8,
    DuplicateOpen = 9,
    InvalidFrame = 10,
    EnginePaused = 11,
    EngineFailure = 12,
    Internal = 13,
}

impl RealtimeRejectReason {
    const ALL: [Self; 14] = [
        Self::CapacityExhausted,
        Self::Draining,
        Self::WarmingUp,
        Self::NotReady,
        Self::UnsupportedVersion,
        Self::UnsupportedModel,
        Self::UnsupportedOperation,
        Self::UnsupportedAudioFormat,
        Self::RankUnavailable,
        Self::DuplicateOpen,
        Self::InvalidFrame,
        Self::EnginePaused,
        Self::EngineFailure,
        Self::Internal,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::CapacityExhausted => "capacity_exhausted",
            Self::Draining => "draining",
            Self::WarmingUp => "warming_up",
            Self::NotReady => "not_ready",
            Self::UnsupportedVersion => "unsupported_version",
            Self::UnsupportedModel => "unsupported_model",
            Self::UnsupportedOperation => "unsupported_operation",
            Self::UnsupportedAudioFormat => "unsupported_audio_format",
            Self::RankUnavailable => "rank_unavailable",
            Self::DuplicateOpen => "duplicate_open",
            Self::InvalidFrame => "invalid_frame",
            Self::EnginePaused => "engine_paused",
            Self::EngineFailure => "engine_failure",
            Self::Internal => "internal",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RealtimeCloseLabel {
    Unspecified = 0,
    ClientRequested = 1,
    ClientHalfClose = 2,
    ServerShutdown = 3,
    Draining = 4,
    IdleTimeout = 5,
    SetupTimeout = 6,
    ProtocolError = 7,
    SessionLimitExceeded = 8,
    EngineError = 9,
    Cancelled = 10,
    ClientDisconnected = 11,
}

impl RealtimeCloseLabel {
    const ALL: [Self; 12] = [
        Self::Unspecified,
        Self::ClientRequested,
        Self::ClientHalfClose,
        Self::ServerShutdown,
        Self::Draining,
        Self::IdleTimeout,
        Self::SetupTimeout,
        Self::ProtocolError,
        Self::SessionLimitExceeded,
        Self::EngineError,
        Self::Cancelled,
        Self::ClientDisconnected,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Unspecified => "unspecified",
            Self::ClientRequested => "client_requested",
            Self::ClientHalfClose => "client_half_close",
            Self::ServerShutdown => "server_shutdown",
            Self::Draining => "draining",
            Self::IdleTimeout => "idle_timeout",
            Self::SetupTimeout => "setup_timeout",
            Self::ProtocolError => "protocol_error",
            Self::SessionLimitExceeded => "session_limit_exceeded",
            Self::EngineError => "engine_error",
            Self::Cancelled => "cancelled",
            Self::ClientDisconnected => "client_disconnected",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RealtimeUtteranceOutcome {
    Completed = 0,
    Cleared = 1,
    Cancelled = 2,
    EmptyCommit = 3,
    Error = 4,
    Aborted = 5,
}

impl RealtimeUtteranceOutcome {
    const ALL: [Self; 6] = [
        Self::Completed,
        Self::Cleared,
        Self::Cancelled,
        Self::EmptyCommit,
        Self::Error,
        Self::Aborted,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Cleared => "cleared",
            Self::Cancelled => "cancelled",
            Self::EmptyCommit => "empty_commit",
            Self::Error => "error",
            Self::Aborted => "aborted",
        }
    }
}

struct RealtimeHandles {
    open_slots: Gauge,
    pending_opens: Gauge,
    processing_utterances: Gauge,
    backlog_seconds: Gauge,
    buffered_bytes: Gauge,
    max_sessions: Gauge,
    sessions_opened: Counter,
    sessions_rejected: [Counter; RealtimeRejectReason::ALL.len()],
    sessions_closed: [Counter; RealtimeCloseLabel::ALL.len()],
    utterances: [Counter; RealtimeUtteranceOutcome::ALL.len()],
    audio_bytes: Counter,
    stale_events_dropped: Counter,
    utterance_duration: Histogram,
    session_duration: Histogram,
    preprocess_duration: Histogram,
}

impl RealtimeHandles {
    fn new(registrar: &Registrar) -> Self {
        Self {
            open_slots: registrar.gauge(names::REALTIME_OPEN_SLOTS, &[]),
            pending_opens: registrar.gauge(names::REALTIME_PENDING_OPENS, &[]),
            processing_utterances: registrar.gauge(names::REALTIME_PROCESSING_UTTERANCES, &[]),
            backlog_seconds: registrar.gauge(names::REALTIME_BACKLOG_SECONDS, &[]),
            buffered_bytes: registrar.gauge(names::REALTIME_BUFFERED_BYTES, &[]),
            max_sessions: registrar.gauge(names::REALTIME_MAX_SESSIONS, &[]),
            sessions_opened: registrar.counter(names::REALTIME_SESSIONS_OPENED_TOTAL, &[]),
            sessions_rejected: RealtimeRejectReason::ALL.map(|reason| {
                registrar.counter(
                    names::REALTIME_SESSIONS_REJECTED_TOTAL,
                    &[("reason", reason.label())],
                )
            }),
            sessions_closed: RealtimeCloseLabel::ALL.map(|reason| {
                registrar.counter(
                    names::REALTIME_SESSIONS_CLOSED_TOTAL,
                    &[("reason", reason.label())],
                )
            }),
            utterances: RealtimeUtteranceOutcome::ALL.map(|outcome| {
                registrar.counter(
                    names::REALTIME_UTTERANCES_TOTAL,
                    &[("outcome", outcome.label())],
                )
            }),
            audio_bytes: registrar.counter(names::REALTIME_AUDIO_BYTES_TOTAL, &[]),
            stale_events_dropped: registrar
                .counter(names::REALTIME_STALE_EVENTS_DROPPED_TOTAL, &[]),
            utterance_duration: registrar
                .histogram(names::REALTIME_UTTERANCE_DURATION_SECONDS, &[]),
            session_duration: registrar.histogram(names::REALTIME_SESSION_DURATION_SECONDS, &[]),
            preprocess_duration: registrar
                .histogram(names::REALTIME_PREPROCESS_DURATION_SECONDS, &[]),
        }
    }

    fn set_snapshot(&self, snapshot: RealtimeAccountingSnapshot) {
        self.open_slots.set(f64::from(snapshot.open_slots));
        self.pending_opens.set(f64::from(snapshot.pending_opens));
        self.processing_utterances
            .set(f64::from(snapshot.processing_utterances));
        self.backlog_seconds
            .set(snapshot.backlog_ms as f64 / 1_000.0);
        self.buffered_bytes.set(snapshot.buffered_bytes as f64);
        self.max_sessions.set(f64::from(snapshot.max_sessions));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MediaStage {
    Wait = 0,
    Process = 1,
}

impl MediaStage {
    const ALL: [Self; 2] = [Self::Wait, Self::Process];

    const fn label(self) -> &'static str {
        match self {
            Self::Wait => "wait",
            Self::Process => "process",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MediaOutcome {
    Ok = 0,
    Refused = 1,
    Client = 2,
    Transient = 3,
    Invalid = 4,
    Unavailable = 5,
    Internal = 6,
}

impl MediaOutcome {
    const ALL: [Self; 7] = [
        Self::Ok,
        Self::Refused,
        Self::Client,
        Self::Transient,
        Self::Invalid,
        Self::Unavailable,
        Self::Internal,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Refused => "refused",
            Self::Client => "client",
            Self::Transient => "transient",
            Self::Invalid => "invalid",
            Self::Unavailable => "unavailable",
            Self::Internal => "internal",
        }
    }
}

const MEDIA_MODALITIES: [&str; 3] = ["image", "video", "audio"];

pub(crate) struct ServicerMetrics {
    totals: Vec<RankTotals>,
    other_totals: RankTotals,
    recorded: Option<Recorded>,
    inter_token_pending: AtomicU32,
    inter_token_dropped: AtomicU64,
}

impl ServicerMetrics {
    /// Without a listener nothing is recorded, because nothing would ever drain it.
    pub(crate) fn new(identity: &Identity, enabled: bool) -> Result<Arc<Self>, ServicerError> {
        let ranks = identity.ranks.max(1);
        let recorded = enabled
            .then(|| Recorded::new(identity, ranks))
            .transpose()?;
        Ok(Arc::new(Self {
            totals: (0..ranks).map(|_| RankTotals::default()).collect(),
            other_totals: RankTotals::default(),
            recorded,
            inter_token_pending: AtomicU32::new(0),
            inter_token_dropped: AtomicU64::new(0),
        }))
    }

    pub(crate) fn enabled(&self) -> bool {
        self.recorded.is_some()
    }

    pub(crate) fn prompt_tokens_total(&self) -> u64 {
        self.totals()
            .map(|totals| totals.prompt_tokens.load(Ordering::Relaxed))
            .sum()
    }

    pub(crate) fn generation_tokens_total(&self) -> u64 {
        self.totals()
            .map(|totals| totals.generation_tokens.load(Ordering::Relaxed))
            .sum()
    }

    fn totals(&self) -> impl Iterator<Item = &RankTotals> {
        self.totals
            .iter()
            .chain(std::iter::once(&self.other_totals))
    }

    fn slot(&self, rank: Option<u32>) -> usize {
        rank.and_then(|rank| usize::try_from(rank).ok())
            .filter(|rank| *rank < self.totals.len())
            .unwrap_or(self.totals.len())
    }

    fn rank_totals(&self, slot: usize) -> &RankTotals {
        self.totals.get(slot).unwrap_or(&self.other_totals)
    }

    fn rank_handles(&self, slot: usize) -> Option<&RankHandles> {
        let recorded = self.recorded.as_ref()?;
        Some(recorded.ranks.get(slot).unwrap_or_else(|| {
            recorded.other_rank.get_or_init(|| {
                let first = &recorded.ranks[0];
                recorded.registrar.rank(
                    "other",
                    first.string_stops.is_some(),
                    first.prompt_tokens_cached_by_source.is_some(),
                )
            })
        }))
    }

    /// `prompt_tokens` is the servicer's own count of the prompt; the engine's report replaces it
    /// at the first output.
    pub(crate) fn request(
        self: &Arc<Self>,
        arrival: impl Into<Instant>,
        rank: Option<u32>,
        prompt_tokens: u32,
        max_tokens: Option<u32>,
        n: u32,
    ) -> Arc<RequestMetrics> {
        let slot = self.slot(rank);
        if let Some(handles) = self.rank_handles(slot) {
            if let Some(max_tokens) = max_tokens {
                handles.request_params_max_tokens.record(max_tokens);
            }
            handles.request_params_n.record(n.max(1));
        }
        self.observation(slot, arrival.into(), prompt_tokens, true)
    }

    pub(crate) fn uncounted(self: &Arc<Self>) -> Arc<RequestMetrics> {
        self.observation(self.slot(None), Instant::now(), 0, false)
    }

    fn observation(
        self: &Arc<Self>,
        slot: usize,
        arrival: Instant,
        prompt_tokens: u32,
        counted: bool,
    ) -> Arc<RequestMetrics> {
        Arc::new(RequestMetrics {
            metrics: Arc::clone(self),
            slot,
            arrival,
            counted,
            first_output: OnceLock::new(),
            last_output_ns: AtomicU64::new(0),
            prompt_counted: AtomicBool::new(false),
            prompt_tokens: AtomicU32::new(prompt_tokens),
            generation_tokens: AtomicU32::new(0),
            last_finish: AtomicU8::new(FinishReason::NONE),
            aborted: AtomicBool::new(false),
            cut: AtomicBool::new(false),
            errored: AtomicBool::new(false),
        })
    }

    /// Counted before the references are checked, a refused request's included; a modality with
    /// none is not an observation.
    pub(crate) fn media_items(&self, image: usize, video: usize, audio: usize) {
        let Some(handles) = self
            .recorded
            .as_ref()
            .and_then(|recorded| recorded.media_items.as_ref())
        else {
            return;
        };
        for (handle, count) in handles.iter().zip([image, video, audio]) {
            if count > 0 {
                handle.record(count as f64);
            }
        }
    }

    pub(crate) fn media_stage(&self, stage: MediaStage, took: Duration) {
        if let Some(handles) = self
            .recorded
            .as_ref()
            .and_then(|recorded| recorded.media_stages.as_ref())
        {
            handles[stage as usize].record(took);
        }
    }

    pub(crate) fn media_outcome(&self, outcome: MediaOutcome) {
        if let Some(handles) = self
            .recorded
            .as_ref()
            .and_then(|recorded| recorded.media_outcomes.as_ref())
        {
            handles[outcome as usize].increment(1);
        }
    }

    /// Adds a rank's cached prompt tokens by source; a scrape calls it, off the request path.
    pub(crate) fn cache_hits(&self, engine_index: u32, hits: &CacheHits) {
        let Some(counters) = self
            .rank_handles(self.slot(Some(engine_index)))
            .and_then(|handles| handles.prompt_tokens_cached_by_source.as_ref())
        else {
            return;
        };
        for (source, tokens) in hits.iter() {
            counters[source as usize].increment(tokens);
        }
    }

    pub(crate) fn step_metrics(&self, engine_index: u32, delta: &StepMetrics) {
        let Some(rec) = &self.recorded else { return };
        let Some(r) = self.rank_handles(self.slot(Some(engine_index))) else {
            return;
        };
        let Some(h) = &r.step_telemetry else { return };
        let t = &delta.telemetry;
        h.preemptions.increment(t.preemptions);
        if t.last_step_eager.is_some() || t.eager_steps > 0 {
            let r = &rec.registrar;
            let c = || r.counter(names::EAGER_STEPS_TOTAL, &[("rank", &h.rank)]);
            h.eager_steps.get_or_init(c).increment(t.eager_steps);
        }
        h.bytes.increment(t.kv_transfer_bytes);
        h.failures.increment(t.kv_transfer_failures);
        h.expired.increment(t.kv_transfer_expired);
        delta.durations.iter().for_each(|&s| h.duration.record(s));
        if let Some(d) = &rec.dropped_kv {
            d.increment(delta.dropped_durations);
        }
    }

    /// SGLang PD media preprocessing/reuse attempts, on this servicer's
    /// recorder (never the gateway's process-global recorder).
    pub(crate) fn media_identity(&self, outcome: &'static str) {
        if let Some(recorded) = &self.recorded {
            recorded
                .registrar
                .counter("smg_servicer_media_identity_total", &[("outcome", outcome)])
                .increment(1);
        }
    }

    pub(crate) fn realtime_session_opened(&self) {
        if let Some(handles) = self
            .recorded
            .as_ref()
            .and_then(|recorded| recorded.realtime.as_ref())
        {
            handles.sessions_opened.increment(1);
        }
    }

    pub(crate) fn realtime_session_rejected(&self, reason: RealtimeRejectReason) {
        if let Some(handles) = self
            .recorded
            .as_ref()
            .and_then(|recorded| recorded.realtime.as_ref())
        {
            handles.sessions_rejected[reason as usize].increment(1);
        }
    }

    pub(crate) fn realtime_session_closed(
        &self,
        reason: RealtimeCloseLabel,
        duration: Option<Duration>,
    ) {
        if let Some(handles) = self
            .recorded
            .as_ref()
            .and_then(|recorded| recorded.realtime.as_ref())
        {
            handles.sessions_closed[reason as usize].increment(1);
            if let Some(duration) = duration {
                handles.session_duration.record(duration);
            }
        }
    }

    pub(crate) fn realtime_utterance(
        &self,
        outcome: RealtimeUtteranceOutcome,
        duration: Option<Duration>,
    ) {
        if let Some(handles) = self
            .recorded
            .as_ref()
            .and_then(|recorded| recorded.realtime.as_ref())
        {
            handles.utterances[outcome as usize].increment(1);
            if let Some(duration) = duration {
                handles.utterance_duration.record(duration);
            }
        }
    }

    pub(crate) fn realtime_audio_bytes(&self, bytes: u64) {
        if let Some(handles) = self
            .recorded
            .as_ref()
            .and_then(|recorded| recorded.realtime.as_ref())
        {
            handles.audio_bytes.increment(bytes);
        }
    }

    pub(crate) fn realtime_stale_event_dropped(&self) {
        if let Some(handles) = self
            .recorded
            .as_ref()
            .and_then(|recorded| recorded.realtime.as_ref())
        {
            handles.stale_events_dropped.increment(1);
        }
    }

    pub(crate) fn realtime_preprocess(&self, duration: Duration) {
        if let Some(handles) = self
            .recorded
            .as_ref()
            .and_then(|recorded| recorded.realtime.as_ref())
        {
            handles.preprocess_duration.record(duration);
        }
    }

    pub(crate) fn request_not_started(&self, status: &Status) {
        let Some(recorded) = &self.recorded else {
            return;
        };
        let refusal = match status.code() {
            Code::AlreadyExists => Some(Refusal::DuplicateId),
            Code::Unavailable if status.message() == DRAINING_MESSAGE => Some(Refusal::Draining),
            _ if status
                .metadata()
                .contains_key(WorkerMediaFault::METADATA_KEY) =>
            {
                Some(Refusal::Media)
            }
            Code::InvalidArgument => Some(Refusal::InvalidArgument),
            _ => None,
        };
        match refusal {
            Some(refusal) => recorded.refused[refusal as usize].increment(1),
            None => recorded.error(status.code()).increment(1),
        }
    }

    fn inter_token(&self, slot: usize, latency: Duration) {
        let Some(handles) = self.rank_handles(slot) else {
            return;
        };
        let pending = self.inter_token_pending.fetch_add(1, Ordering::Relaxed);
        if pending >= ITL_PENDING_BOUND {
            self.inter_token_pending.fetch_sub(1, Ordering::Relaxed);
            self.inter_token_dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        handles.inter_token_latency.record(latency);
    }

    fn upkeep(&self) {
        if let Some(recorded) = &self.recorded {
            recorded.handle.run_upkeep();
        }
        self.inter_token_pending.store(0, Ordering::Relaxed);
    }

    pub(crate) fn render(&self, snapshot: Snapshot) -> String {
        let Some(recorded) = &self.recorded else {
            return String::new();
        };
        self.upkeep();
        recorded
            .active
            .set(u32::try_from(snapshot.active).unwrap_or(u32::MAX));
        for state in ServicerState::ALL {
            recorded.state[state as usize].set(u8::from(snapshot.state == Some(state)));
        }
        if let (Some(handles), Some(realtime)) = (&recorded.realtime, snapshot.realtime) {
            handles.set_snapshot(realtime);
        }
        for (slot, totals) in self.totals.iter().enumerate() {
            if let Some(handles) = recorded.ranks.get(slot) {
                handles.absolute(totals);
            }
        }
        if let Some(handles) = recorded.other_rank.get() {
            handles.absolute(&self.other_totals);
        }
        recorded
            .dropped_inter_token
            .absolute(self.inter_token_dropped.load(Ordering::Relaxed));
        recorded.handle.render()
    }

    fn scrape(&self, snapshot: impl FnOnce() -> Snapshot) -> (StatusCode, String) {
        let Some(recorded) = &self.recorded else {
            return (StatusCode::NOT_FOUND, String::new());
        };
        let started = Instant::now();
        match catch_unwind(AssertUnwindSafe(|| self.render(snapshot()))) {
            Ok(body) => {
                recorded.scrape_seconds.set(started.elapsed());
                recorded.scrapes_ok.increment(1);
                (StatusCode::OK, body)
            }
            Err(_) => {
                recorded.scrapes_failed.increment(1);
                warn!("the metrics scrape failed; the next one renders again");
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "metrics scrape failed; the next scrape renders again\n".to_string(),
                )
            }
        }
    }
}

impl RankHandles {
    fn absolute(&self, totals: &RankTotals) {
        self.prompt_tokens
            .absolute(totals.prompt_tokens.load(Ordering::Relaxed));
        self.prompt_tokens_cached
            .absolute(totals.prompt_tokens_cached.load(Ordering::Relaxed));
        self.generation_tokens
            .absolute(totals.generation_tokens.load(Ordering::Relaxed));
        if let Some(string_stops) = &self.string_stops {
            string_stops.absolute(totals.string_stops.load(Ordering::Relaxed));
        }
    }
}

impl Recorded {
    fn new(identity: &Identity, ranks: usize) -> Result<Self, ServicerError> {
        let max_model_len = if identity.max_model_len == 0 {
            DEFAULT_MAX_MODEL_LEN
        } else {
            identity.max_model_len
        };
        let token_buckets = one_two_five_buckets(max_model_len);
        let buckets: [(&str, &[f64]); 14] = [
            (names::MEDIA_ITEMS_PER_REQUEST, MEDIA_ITEMS_BUCKETS),
            (names::MEDIA_PROCESSING_SECONDS, TTFT_BUCKETS),
            (names::KV_TRANSFER_DURATION_SECONDS, TTFT_BUCKETS),
            (names::TIME_TO_FIRST_TOKEN_SECONDS, TTFT_BUCKETS),
            (names::E2E_REQUEST_LATENCY_SECONDS, REQUEST_LATENCY_BUCKETS),
            (
                names::REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS,
                INTER_TOKEN_BUCKETS,
            ),
            (names::INTER_TOKEN_LATENCY_SECONDS, INTER_TOKEN_BUCKETS),
            (names::REQUEST_PROMPT_TOKENS, &token_buckets),
            (names::REQUEST_GENERATION_TOKENS, &token_buckets),
            (names::REQUEST_PARAMS_MAX_TOKENS, &token_buckets),
            (names::REQUEST_PARAMS_N, PARAMS_N_BUCKETS),
            (
                names::REALTIME_UTTERANCE_DURATION_SECONDS,
                REQUEST_LATENCY_BUCKETS,
            ),
            (
                names::REALTIME_SESSION_DURATION_SECONDS,
                REQUEST_LATENCY_BUCKETS,
            ),
            (names::REALTIME_PREPROCESS_DURATION_SECONDS, TTFT_BUCKETS),
        ];
        let mut builder = PrometheusBuilder::new().upkeep_timeout(UPKEEP_INTERVAL);
        for (name, edges) in buckets {
            builder = builder
                .set_buckets_for_metric(Matcher::Full(name.to_string()), edges)
                .map_err(|error| {
                    ServicerError::Startup(format!("metrics buckets of {name}: {error}"))
                })?;
        }
        let recorder = builder.build_recorder();
        let handle = recorder.handle();
        let registrar = Registrar {
            recorder,
            model: identity.model.clone(),
            wire: identity.wire,
        };
        describe(&registrar);
        let ranks = (0..ranks)
            .map(|rank| {
                registrar.rank(
                    &rank.to_string(),
                    identity.matches_string_stops,
                    identity.reports_cache_hits,
                )
            })
            .collect();
        let refused = Refusal::ALL.map(|refusal| {
            registrar.counter(
                names::REQUESTS_REFUSED_TOTAL,
                &[("reason", refusal.label())],
            )
        });
        let state = ServicerState::ALL
            .map(|state| registrar.gauge(names::STATE, &[("state", state.label())]));
        let start_time = registrar.gauge(names::START_TIME_SECONDS, &[]);
        start_time.set(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or(Duration::ZERO),
        );
        let kv_drop = [("family", "kv_transfer_duration")];
        Ok(Self {
            handle,
            ranks,
            other_rank: OnceLock::new(),
            refused,
            errors: (0..=GRPC_CODES).map(|_| OnceLock::new()).collect(),
            active: registrar.gauge(names::REQUESTS_ACTIVE, &[]),
            state,
            dropped_inter_token: registrar.counter(
                names::METRICS_DROPPED_TOTAL,
                &[("family", "inter_token_latency")],
            ),
            dropped_kv: identity
                .reports_cache_hits
                .then(|| registrar.counter(names::METRICS_DROPPED_TOTAL, &kv_drop)),
            scrape_seconds: registrar.gauge(names::METRICS_SCRAPE_SECONDS, &[]),
            scrapes_ok: registrar.counter(names::METRICS_SCRAPES_TOTAL, &[("code", "200")]),
            scrapes_failed: registrar.counter(names::METRICS_SCRAPES_TOTAL, &[("code", "500")]),
            media_items: identity.processes_media.then(|| {
                MEDIA_MODALITIES.map(|modality| {
                    registrar.histogram(names::MEDIA_ITEMS_PER_REQUEST, &[("modality", modality)])
                })
            }),
            media_stages: identity.processes_media.then(|| {
                MediaStage::ALL.map(|stage| {
                    registrar
                        .histogram(names::MEDIA_PROCESSING_SECONDS, &[("stage", stage.label())])
                })
            }),
            media_outcomes: identity.processes_media.then(|| {
                MediaOutcome::ALL.map(|outcome| {
                    registrar.counter(names::MEDIA_REQUESTS_TOTAL, &[("outcome", outcome.label())])
                })
            }),
            realtime: identity
                .serves_realtime
                .then(|| RealtimeHandles::new(&registrar)),
            registrar,
        })
    }

    fn error(&self, code: Code) -> &Counter {
        let index = usize::try_from(i32::from(code))
            .ok()
            .filter(|index| *index <= GRPC_CODES)
            .unwrap_or(GRPC_CODES);
        self.errors[index].get_or_init(|| {
            self.registrar
                .counter(names::REQUEST_ERRORS_TOTAL, &[("code", code_label(code))])
        })
    }
}

/// The largest gRPC status code (`UNAUTHENTICATED`).
const GRPC_CODES: usize = 16;

fn code_label(code: Code) -> &'static str {
    match code {
        Code::Ok => "ok",
        Code::Cancelled => "cancelled",
        Code::Unknown => "unknown",
        Code::InvalidArgument => "invalid_argument",
        Code::DeadlineExceeded => "deadline_exceeded",
        Code::NotFound => "not_found",
        Code::AlreadyExists => "already_exists",
        Code::PermissionDenied => "permission_denied",
        Code::ResourceExhausted => "resource_exhausted",
        Code::FailedPrecondition => "failed_precondition",
        Code::Aborted => "aborted",
        Code::OutOfRange => "out_of_range",
        Code::Unimplemented => "unimplemented",
        Code::Internal => "internal",
        Code::Unavailable => "unavailable",
        Code::DataLoss => "data_loss",
        Code::Unauthenticated => "unauthenticated",
    }
}

fn describe(registrar: &Registrar) {
    registrar.describe_counter(
        names::REQUESTS_TOTAL,
        "Requests whose stream ended, by how they ended; a fan-out (n > 1) is one request with \
         the reason of its last choice to end, an abort winning.",
    );
    registrar.describe_counter(
        names::REQUESTS_REFUSED_TOTAL,
        "Requests refused before they reached the engine, by reason.",
    );
    registrar.describe_gauge(
        names::REQUESTS_ACTIVE,
        "Admitted requests still preprocessing, streaming, or unwinding an abort.",
    );
    registrar.describe_counter(
        names::REQUEST_ERRORS_TOTAL,
        "Requests that failed with a gRPC status, by code.",
    );
    registrar.describe_counter(
        names::PROMPT_TOKENS_TOTAL,
        "Prompt tokens as the engine reported them at each request's first output.",
    );
    registrar.describe_counter(
        names::PROMPT_TOKENS_CACHED_TOTAL,
        "Prompt tokens the engine served from its prefix cache.",
    );
    registrar.describe_counter(
        names::PROMPT_TOKENS_CACHED_BY_SOURCE_TOTAL,
        "Prompt tokens found cached at admission, by the cache tier that supplied them, as \
         vLLM's vllm:prompt_tokens_cached_by_source: device, host, disk, p2p or \
         external_unspecified (no tier named, one this servicer does not know, or a vLLM \
         before 0.32).",
    );
    for (name, help) in [
        (names::PREEMPTIONS_TOTAL, "Engine request preemptions."),
        (names::EAGER_STEPS_TOTAL, "Steps run without CUDA graphs."),
        (names::KV_TRANSFER_BYTES_TOTAL, "KV transfer bytes moved."),
        (names::KV_TRANSFER_FAILURES_TOTAL, "Failed KV transfers."),
        (names::KV_TRANSFER_EXPIRED_TOTAL, "KV-expired requests."),
    ] {
        registrar.describe_counter(name, help);
    }
    registrar.describe_histogram(
        names::KV_TRANSFER_DURATION_SECONDS,
        "Seconds per completed KV connector transfer.",
    );
    registrar.describe_counter(
        names::GENERATION_TOKENS_TOTAL,
        "Generated tokens streamed to callers.",
    );
    registrar.describe_counter(
        names::STRING_STOPS_TOTAL,
        "Requests this servicer ended on a stop string it matched itself.",
    );
    registrar.describe_histogram(
        names::TIME_TO_FIRST_TOKEN_SECONDS,
        "Seconds from a request's arrival at the servicer to its first output.",
    );
    registrar.describe_histogram(
        names::E2E_REQUEST_LATENCY_SECONDS,
        "Seconds from a request's arrival at the servicer to the end of its stream.",
    );
    registrar.describe_histogram(
        names::REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS,
        "Mean seconds per generated token after the first, per request (servicer clock).",
    );
    registrar.describe_histogram(
        names::INTER_TOKEN_LATENCY_SECONDS,
        "Seconds between consecutive output chunks of a choice, per token when a chunk carries \
         several (servicer clock; sampled above a pending-observation bound).",
    );
    registrar.describe_histogram(names::REQUEST_PROMPT_TOKENS, "Prompt tokens per request.");
    registrar.describe_histogram(
        names::REQUEST_GENERATION_TOKENS,
        "Generated tokens per request.",
    );
    registrar.describe_histogram(
        names::REQUEST_PARAMS_MAX_TOKENS,
        "The max_tokens parameter of requests that set it.",
    );
    registrar.describe_histogram(names::REQUEST_PARAMS_N, "The n parameter of requests.");
    registrar.describe_gauge(
        names::STATE,
        "The servicer's lifecycle state, one-hot: starting, serving, warming_up (readiness held, \
         admitting the warm-up's own requests only), draining (admission closed) or engine_down.",
    );
    registrar.describe_gauge(
        names::START_TIME_SECONDS,
        "When the servicer started, in seconds since the Unix epoch.",
    );
    registrar.describe_counter(
        names::METRICS_DROPPED_TOTAL,
        "Observations dropped above a pending bound, by family.",
    );
    registrar.describe_histogram(
        names::MEDIA_ITEMS_PER_REQUEST,
        "Media references a request carried, by modality, counted before they are checked (a \
         refused request counts).",
    );
    registrar.describe_histogram(
        names::MEDIA_PROCESSING_SECONDS,
        "Seconds a request's worker-side media spent in a stage: waiting for a processing slot, \
         or being processed.",
    );
    registrar.describe_counter(
        names::MEDIA_REQUESTS_TOTAL,
        "Requests with worker-side media, by outcome: ok, refused before processing, or the \
         processor's verdict (client, transient, invalid, unavailable, internal).",
    );
    registrar.describe_gauge(
        names::METRICS_SCRAPE_SECONDS,
        "How long the last scrape took to render.",
    );
    registrar.describe_counter(
        names::METRICS_SCRAPES_TOTAL,
        "Scrapes answered, by HTTP status code.",
    );
    registrar.describe_gauge(
        names::REALTIME_OPEN_SLOTS,
        "Currently admitted native realtime sessions holding a local slot (sampled at scrape).",
    );
    registrar.describe_gauge(
        names::REALTIME_PENDING_OPENS,
        "Native realtime streams waiting to finish initial OpenSession admission (sampled at scrape).",
    );
    registrar.describe_gauge(
        names::REALTIME_PROCESSING_UTTERANCES,
        "Committed native realtime utterances currently executing in the backend (sampled at scrape).",
    );
    registrar.describe_gauge(
        names::REALTIME_BACKLOG_SECONDS,
        "Queued and in-flight native realtime audio duration in seconds across open sessions (sampled at scrape).",
    );
    registrar.describe_gauge(
        names::REALTIME_BUFFERED_BYTES,
        "Aggregate bytes reserved for queued native realtime PCM audio across open sessions (sampled at scrape).",
    );
    registrar.describe_gauge(
        names::REALTIME_MAX_SESSIONS,
        "Configured local slot cap for concurrent native realtime sessions.",
    );
    registrar.describe_counter(
        names::REALTIME_SESSIONS_OPENED_TOTAL,
        "Native realtime sessions that completed atomic admission.",
    );
    registrar.describe_counter(
        names::REALTIME_SESSIONS_REJECTED_TOTAL,
        "Native realtime session opens rejected before OpenAck, by reason.",
    );
    registrar.describe_counter(
        names::REALTIME_SESSIONS_CLOSED_TOTAL,
        "Native realtime sessions that ended, by close reason.",
    );
    registrar.describe_counter(
        names::REALTIME_UTTERANCES_TOTAL,
        "Native realtime utterances settled, by outcome.",
    );
    registrar.describe_counter(
        names::REALTIME_AUDIO_BYTES_TOTAL,
        "Accepted inbound raw PCM audio bytes across native realtime sessions.",
    );
    registrar.describe_counter(
        names::REALTIME_STALE_EVENTS_DROPPED_TOTAL,
        "Late backend realtime events dropped because their utterance generation was fenced.",
    );
    registrar.describe_histogram(
        names::REALTIME_UTTERANCE_DURATION_SECONDS,
        "Seconds from CommitUtterance to terminal completion, cancellation, or error.",
    );
    registrar.describe_histogram(
        names::REALTIME_SESSION_DURATION_SECONDS,
        "Seconds from OpenAck to session termination.",
    );
    registrar.describe_histogram(
        names::REALTIME_PREPROCESS_DURATION_SECONDS,
        "Seconds spent executing offloaded blocking realtime PCM preprocessing.",
    );
}

pub(crate) struct RequestMetrics {
    metrics: Arc<ServicerMetrics>,
    slot: usize,
    arrival: Instant,
    counted: bool,
    first_output: OnceLock<Instant>,
    /// Nanoseconds from arrival to the last output chunk; 0 before any.
    last_output_ns: AtomicU64,
    prompt_counted: AtomicBool,
    prompt_tokens: AtomicU32,
    generation_tokens: AtomicU32,
    /// [`FinishReason`] as `u8`; [`FinishReason::NONE`] while no choice has ended.
    last_finish: AtomicU8,
    aborted: AtomicBool,
    cut: AtomicBool,
    errored: AtomicBool,
}

impl RequestMetrics {
    pub(crate) fn choice(self: &Arc<Self>) -> ChoiceMetrics {
        ChoiceMetrics {
            request: Arc::clone(self),
            last_chunk: None,
        }
    }

    pub(crate) fn cut(&self) {
        self.cut.store(true, Ordering::Relaxed);
    }

    pub(crate) fn failed(&self, code: Code) {
        if !self.counted {
            return;
        }
        if !self.errored.swap(true, Ordering::Relaxed) {
            if let Some(recorded) = &self.metrics.recorded {
                recorded.error(code).increment(1);
            }
        }
        self.last_finish
            .store(FinishReason::Error as u8, Ordering::Relaxed);
    }

    fn output(&self, now: Option<Instant>, prompt_tokens: u32, cached_tokens: u32) {
        if !self.counted {
            return;
        }
        if prompt_tokens > 0 && !self.prompt_counted.swap(true, Ordering::Relaxed) {
            let totals = self.metrics.rank_totals(self.slot);
            totals
                .prompt_tokens
                .fetch_add(u64::from(prompt_tokens), Ordering::Relaxed);
            totals
                .prompt_tokens_cached
                .fetch_add(u64::from(cached_tokens), Ordering::Relaxed);
            self.prompt_tokens.store(prompt_tokens, Ordering::Relaxed);
        }
        let Some(now) = now else {
            return;
        };
        if self.first_output.set(now).is_ok() {
            if let Some(handles) = self.metrics.rank_handles(self.slot) {
                handles
                    .time_to_first_token
                    .record(now.saturating_duration_since(self.arrival));
            }
        }
    }

    fn choice_ended(&self, reason: FinishReason) {
        if reason == FinishReason::Abort {
            self.aborted.store(true, Ordering::Relaxed);
        }
        self.last_finish.store(reason as u8, Ordering::Relaxed);
    }

    fn finish_reason(&self) -> FinishReason {
        if self.cut.load(Ordering::Relaxed) {
            return FinishReason::Cut;
        }
        if self.aborted.load(Ordering::Relaxed) {
            return FinishReason::Abort;
        }
        // No choice ended: the caller went away with the stream open, which
        // aborts the engine side, so it is counted as an abort.
        FinishReason::from_u8(self.last_finish.load(Ordering::Relaxed))
            .unwrap_or(FinishReason::Abort)
    }
}

impl Drop for RequestMetrics {
    fn drop(&mut self) {
        if !self.counted {
            return;
        }
        let Some(handles) = self.metrics.rank_handles(self.slot) else {
            return;
        };
        let now = Instant::now();
        let reason = self.finish_reason();
        handles.requests_total[reason as usize].increment(1);
        handles
            .e2e_latency
            .record(now.saturating_duration_since(self.arrival));
        let generation_tokens = self.generation_tokens.load(Ordering::Relaxed);
        if generation_tokens > 1 {
            if let Some(first) = self.first_output.get() {
                let first_ns = first.saturating_duration_since(self.arrival).as_nanos();
                let last_ns = u128::from(self.last_output_ns.load(Ordering::Relaxed));
                let span = Duration::from_nanos(
                    u64::try_from(last_ns.saturating_sub(first_ns)).unwrap_or(u64::MAX),
                );
                handles
                    .time_per_output_token
                    .record(span / (generation_tokens - 1));
            }
        }
        handles
            .request_prompt_tokens
            .record(self.prompt_tokens.load(Ordering::Relaxed));
        handles.request_generation_tokens.record(generation_tokens);
    }
}

pub(crate) struct ChoiceMetrics {
    request: Arc<RequestMetrics>,
    last_chunk: Option<Instant>,
}

impl ChoiceMetrics {
    /// Returns the instant it read; `None` without a listener and for an uncounted request.
    pub(crate) fn chunk(
        &mut self,
        tokens: u32,
        prompt_tokens: u32,
        cached_tokens: u32,
    ) -> Option<Instant> {
        if !self.request.counted {
            return None;
        }
        let metrics = &self.request.metrics;
        if tokens > 0 {
            metrics
                .rank_totals(self.request.slot)
                .generation_tokens
                .fetch_add(u64::from(tokens), Ordering::Relaxed);
            self.request
                .generation_tokens
                .fetch_add(tokens, Ordering::Relaxed);
        }
        let now = metrics.enabled().then(Instant::now);
        self.request.output(now, prompt_tokens, cached_tokens);
        let now = now?;
        if tokens > 0 {
            if let Some(last) = self.last_chunk {
                metrics.inter_token(
                    self.request.slot,
                    now.saturating_duration_since(last) / tokens,
                );
            }
            self.last_chunk = Some(now);
            let since_arrival = now.saturating_duration_since(self.request.arrival);
            self.request.last_output_ns.store(
                u64::try_from(since_arrival.as_nanos()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
        Some(now)
    }

    pub(crate) fn complete(&mut self, finish_reason: &str, prompt_tokens: u32, cached_tokens: u32) {
        self.request.output(
            self.request.metrics.enabled().then(Instant::now),
            prompt_tokens,
            cached_tokens,
        );
        self.request
            .choice_ended(FinishReason::from_wire(finish_reason));
    }

    pub(crate) fn string_stop(&mut self) {
        if !self.request.counted {
            return;
        }
        self.request
            .metrics
            .rank_totals(self.request.slot)
            .string_stops
            .fetch_add(1, Ordering::Relaxed);
        self.request.choice_ended(FinishReason::Stop);
    }

    pub(crate) fn ended(&mut self, finish_reason: &str) {
        self.request
            .choice_ended(FinishReason::from_wire(finish_reason));
    }

    pub(crate) fn failed(&mut self, code: Code) {
        self.request.failed(code);
    }
}

pub(crate) fn complete_finish_reason(response: &vllm::GenerateResponse) -> Option<&str> {
    match response.response.as_ref()? {
        vllm::generate_response::Response::Complete(complete) => {
            Some(complete.finish_reason.as_str())
        }
        vllm::generate_response::Response::Chunk(_) => None,
    }
}

pub(crate) type Probe = Arc<dyn Fn() -> Snapshot + Send + Sync>;

struct ListenerState {
    metrics: Arc<ServicerMetrics>,
    probe: Probe,
}

async fn serve_scrape(AxumState(state): AxumState<Arc<ListenerState>>) -> impl IntoResponse {
    let probe = Arc::clone(&state.probe);
    let (status, body) = state.metrics.scrape(move || probe());
    (status, [(CONTENT_TYPE, CONTENT_TYPE_PROMETHEUS)], body)
}

pub(crate) struct MetricsListener {
    thread: ServerThread,
}

impl MetricsListener {
    pub(crate) fn start(
        bind_address: &str,
        metrics: Arc<ServicerMetrics>,
        probe: Probe,
    ) -> Result<Self, ServicerError> {
        let state = Arc::new(ListenerState { metrics, probe });
        let thread = ServerThread::start_current_thread(
            "smg-servicer-metrics",
            bind_address,
            move |listener: TcpListener, shutdown: Shutdown, _last_error| async move {
                let upkeep = Arc::clone(&state);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "the upkeep tick lives as long as the listener's runtime; the runtime drop ends it"
                )]
                let _upkeep = tokio::spawn(async move {
                    let mut ticker = tokio::time::interval(UPKEEP_INTERVAL);
                    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                    loop {
                        ticker.tick().await;
                        upkeep.metrics.upkeep();
                    }
                });
                info!(address = %listener.local_addr().map(|a| a.to_string()).unwrap_or_default(), "servicer metrics listening (/metrics)");
                let app = Router::new()
                    .route("/metrics", get(serve_scrape))
                    .with_state(state);
                // No drain on stop: the runtime goes with the thread, which
                // closes every connection, in flight or idle, at once.
                tokio::select! {
                    served = axum::serve(listener, app).into_future() => served.map_err(|error| error.to_string()),
                    () = shutdown.map(|_| ()) => Ok(()),
                }
            },
        )
        .map_err(|error| match error {
            ServicerError::Startup(message) => {
                ServicerError::Startup(format!("metrics listener: {message}"))
            }
            other => other,
        })?;
        Ok(Self { thread })
    }

    pub(crate) fn address(&self) -> SocketAddr {
        self.thread.address()
    }

    pub(crate) fn stop(&self, remaining: Duration) -> Result<(), ServicerError> {
        self.thread.stop(remaining.max(METRICS_STOP_FLOOR))
    }
}

#[cfg(test)]
#[path = "../tests/unit/metrics/tests.rs"]
mod tests;
