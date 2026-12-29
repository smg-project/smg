//! Shared transport-neutral placement and single-session lease gating for Realtime sessions.
//!
//! One opened session holds one placement, one worker handle, one DP rank, and one Grand Central
//! lease until close, with no controller query per frame, segment, or turn.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt,
    sync::{
        atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::{
    http::{header::RETRY_AFTER, HeaderMap, HeaderValue},
    response::Response,
};
use dashmap::{mapref::entry::Entry, DashMap};
use parking_lot::Mutex as SyncMutex;
use smg_external_router::worker::ExternalWorker;
use smg_grand_central::engine::{worker_id, WorkerId};
use smg_grpc_client::{BoxedTraceInjector, RealtimeClient};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerLoadGuard, WorkerType},
    realtime::{
        NativeRealtimeCapabilities, RealtimeOperation, RealtimeTransportKind,
        REALTIME_PROTOCOL_VERSION,
    },
    registry::{
        event::WorkerEvent, url_fingerprint, GenerationObserver, GenerationScope,
        NativeRealtimeView, RoutingSnapshot,
    },
    runtime::{
        AvailableAggregate, AvailableWaker, BreakerProbe, BreakerProbeOutcome, PoolRoutingSummary,
        PublishedRouting, MAX_SYNC_BREAKER_PROBES,
    },
    UNKNOWN_MODEL_ID,
};
use tokio::{
    sync::{
        broadcast::{self, error::RecvError},
        Notify, OwnedSemaphorePermit, Semaphore,
    },
    time::Instant as TokioInstant,
};
use tracing::warn;

use crate::{
    middleware::TenantRequestMeta,
    policies::{PolicyRegistry, UnderController},
    routers::{
        common::{
            overload,
            place_request::extend_tried_urls,
            placement::{
                self, ByHost, ClientError, DecisionUnavailable, GivenUp, MissVerdict,
                PlacementFailure, PlacementInputs, RefusalSite, SingleMiss, MAX_DECIDE_FRAME_BYTES,
                MAX_TRIED_ENGINES,
            },
            retry::mark_non_retryable,
            snapshot::{ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt},
            worker_selection::{SelectWorkerRequest, WorkerSelector},
        },
        error,
        external::GatewayWorker,
        grpc::backend_client::{get_backend_client, BackendClient},
    },
};

/// Default total wall-clock wait for a single Realtime session placement or setup.
pub const DEFAULT_REALTIME_SETUP_TIMEOUT: Duration = Duration::from_secs(10);

/// Default cap on concurrent setup waiters queued inside one gateway instance.
pub const DEFAULT_MAX_WAITING_SETUPS: usize = 256;

/// Upper bound on each individual remote Grand Central ask within a native setup budget.
const NATIVE_CONTROLLER_ASK_WAIT: Duration = Duration::from_millis(500);

/// Default pause between retries after a transient controller `Busy`, `Late`, or `NoCredit` reply.
const TRANSIENT_CONTROLLER_RETRY_DELAY: Duration = Duration::from_millis(25);

/// Minimum protocol version supporting `Demands` on `DecideRequest`.
const MIN_DEMANDS_PROTOCOL: u32 = 2;

/// Minimum protocol version supporting `HelloPage` lease restoration on reconnect.
const LEASE_RESTORE_PROTOCOL: u32 = 3;

/// Fallback horizon when `Instant::now() + setup_timeout` overflows.
const FAR_FUTURE_TIMEOUT: Duration = Duration::from_secs(86_400 * 365 * 30);

/// Maximum consecutive retries when a controller pick has no locally eligible target or expired.
const MAX_GIVEN_UP_RETRIES: usize = 1;

/// Maximum consecutive retries when each rejected remote pick adds newly excluded listeners or URLs.
const MAX_EXCLUDED_TARGET_RETRIES: usize = 4;

/// Fixed non-header overhead reserved when checking exclusion lists against `MAX_DECIDE_FRAME_BYTES`.
const REMOTE_FRAME_ENVELOPE_RESERVE: usize = 512;

const REALTIME_CAPACITY_EXHAUSTED_CODE: &str = "realtime_capacity_exhausted";
const REALTIME_CONTROLLER_UNAVAILABLE_CODE: &str = "realtime_controller_unavailable";
const REALTIME_LEASE_EXPIRED_CODE: &str = "realtime_lease_expired";
const REALTIME_CONNECT_FAILED_CODE: &str = "realtime_connect_failed";

/// Transport and capability filter evaluated before selecting a gateway router family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RealtimeRouteFilter {
    pub transport: RealtimeTransportKind,
    pub operation: Option<RealtimeOperation>,
    pub protocol_version: u32,
}

impl RealtimeRouteFilter {
    /// Filter for legacy HTTP/WebRTC/WebSocket relay workers (`realtime=true`).
    #[must_use]
    pub const fn http_relay() -> Self {
        Self {
            transport: RealtimeTransportKind::HttpRelay,
            operation: None,
            protocol_version: 0,
        }
    }

    /// Filter for native gRPC Realtime workers supporting `operation` on the current wire version.
    #[must_use]
    pub const fn native_grpc(operation: RealtimeOperation) -> Self {
        Self {
            transport: RealtimeTransportKind::NativeGrpc,
            operation: Some(operation),
            protocol_version: REALTIME_PROTOCOL_VERSION,
        }
    }
}

/// Placement criteria and setup bounds for one Realtime session (once per session, never per turn).
#[derive(Clone, Debug)]
pub struct RealtimePlacementRequest<'a> {
    pub model: &'a str,
    pub transport: RealtimeTransportKind,
    pub operation: Option<RealtimeOperation>,
    pub protocol_version: u32,
    pub headers: Option<&'a HeaderMap>,
    pub caller: Option<&'a TenantRequestMeta>,
    /// Exact worker URLs (including `@rank`) rejected pre-open on native gRPC setups; sibling
    /// ranks stay eligible. Ignored by legacy HTTP relay placements.
    pub exclude_workers: &'a [String],
    /// `Duration::ZERO` disables waiting and runs one immediate placement attempt.
    pub setup_timeout: Duration,
    /// Optional unique correlation ID (such as `session_id`) for Grand Central tracing.
    pub request_id: Option<&'a str>,
}

impl<'a> RealtimePlacementRequest<'a> {
    /// Request targeting a native gRPC Realtime worker for `model` and `operation`.
    #[must_use]
    pub const fn native_grpc(model: &'a str, operation: RealtimeOperation) -> Self {
        Self {
            model,
            transport: RealtimeTransportKind::NativeGrpc,
            operation: Some(operation),
            protocol_version: REALTIME_PROTOCOL_VERSION,
            headers: None,
            caller: None,
            exclude_workers: &[],
            setup_timeout: DEFAULT_REALTIME_SETUP_TIMEOUT,
            request_id: None,
        }
    }

    /// Request targeting a legacy HTTP Realtime relay worker for `model`.
    #[must_use]
    pub const fn http_relay(model: &'a str) -> Self {
        Self {
            model,
            transport: RealtimeTransportKind::HttpRelay,
            operation: None,
            protocol_version: 0,
            headers: None,
            caller: None,
            exclude_workers: &[],
            setup_timeout: DEFAULT_REALTIME_SETUP_TIMEOUT,
            request_id: None,
        }
    }

    /// Extract the static routing filter matching this placement request.
    #[must_use]
    pub const fn route_filter(&self) -> RealtimeRouteFilter {
        RealtimeRouteFilter {
            transport: self.transport,
            operation: self.operation,
            protocol_version: self.protocol_version,
        }
    }
}

impl From<&RealtimePlacementRequest<'_>> for RealtimeRouteFilter {
    fn from(request: &RealtimePlacementRequest<'_>) -> Self {
        request.route_filter()
    }
}

/// Distinct per-worker or fleet-wide Realtime session counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RealtimeWorkerSlotCounts {
    /// Placements reserved locally or dispatched upstream awaiting `OpenAck`.
    pub pending: usize,
    /// Confirmed open sessions (`OpenAck` received, not yet closed).
    pub live: usize,
    /// Active utterances or turns currently processing inside live sessions.
    pub processing: usize,
}

impl RealtimeWorkerSlotCounts {
    /// Total slots occupying the worker's `max_sessions` budget (`pending + live`).
    #[must_use]
    pub const fn reserved(self) -> usize {
        self.pending.saturating_add(self.live)
    }
}

/// Lifecycle phase of a single [`RealtimeLeaseGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RealtimeLeasePhase {
    Pending,
    Dispatched,
    Live,
    Released,
}

/// Structured placement refusal for pre-upgrade HTTP and post-upgrade WebSocket error mapping.
#[derive(Debug)]
pub enum RealtimePlacementError {
    ModelNotFound {
        model: String,
    },
    NoEligibleWorker {
        model: String,
        reason: String,
    },
    WorkersUnavailable {
        model: String,
        retry_after_secs: u32,
    },
    AllEligibleExcluded {
        model: String,
        retry_after_secs: u32,
    },
    CapacityExhausted {
        model: String,
        retry_after_secs: u32,
    },
    SetupTimeout {
        model: String,
        retry_after_secs: u32,
    },
    ControllerUnavailable {
        model: String,
        reason: &'static str,
        retry_after_secs: u32,
    },
    LeaseExpired {
        model: String,
    },
    PolicyRefused(Box<Response>),
    ConnectFailed {
        worker_url: String,
        reason: String,
    },
}

impl RealtimePlacementError {
    /// Convert this error into a non-retryable HTTP response with `Retry-After` when applicable.
    #[must_use]
    pub fn into_http_response(self) -> Response {
        match self {
            Self::ModelNotFound { model } => error::model_not_found(&model),
            Self::NoEligibleWorker { model, reason } => {
                let mut response = error::service_unavailable(
                    placement::NO_AVAILABLE_WORKERS_CODE,
                    format!("No eligible realtime worker for model '{model}': {reason}"),
                );
                mark_non_retryable(&mut response);
                response
            }
            Self::WorkersUnavailable {
                model,
                retry_after_secs,
            } => retry_after_response(
                error::service_unavailable(
                    placement::NO_AVAILABLE_WORKERS_CODE,
                    format!("All eligible realtime workers for model '{model}' are unavailable"),
                ),
                retry_after_secs,
            ),
            Self::AllEligibleExcluded {
                model,
                retry_after_secs,
            } => retry_after_response(
                error::service_unavailable(
                    placement::NO_AVAILABLE_WORKERS_CODE,
                    format!("All eligible realtime workers for model '{model}' were already tried"),
                ),
                retry_after_secs,
            ),
            Self::CapacityExhausted {
                model,
                retry_after_secs,
            } => retry_after_response(
                error::too_many_requests(
                    REALTIME_CAPACITY_EXHAUSTED_CODE,
                    format!("Realtime session capacity exhausted for model '{model}'"),
                ),
                retry_after_secs,
            ),
            Self::SetupTimeout {
                model,
                retry_after_secs,
            } => retry_after_response(
                error::too_many_requests(
                    placement::HOLD_TIMEOUT_CODE,
                    format!("Timed out waiting for realtime session capacity for model '{model}'"),
                ),
                retry_after_secs,
            ),
            Self::ControllerUnavailable {
                model,
                reason,
                retry_after_secs,
            } => retry_after_response(
                error::service_unavailable(
                    REALTIME_CONTROLLER_UNAVAILABLE_CODE,
                    format!(
                        "Cannot establish safe realtime session capacity for model '{model}': \
                         {reason}"
                    ),
                ),
                retry_after_secs,
            ),
            Self::LeaseExpired { model } => retry_after_response(
                error::service_unavailable(
                    REALTIME_LEASE_EXPIRED_CODE,
                    format!("Realtime placement lease expired before dispatch for model '{model}'"),
                ),
                1,
            ),
            Self::PolicyRefused(response) => *response,
            Self::ConnectFailed { worker_url, reason } => {
                let mut response = error::bad_gateway(
                    REALTIME_CONNECT_FAILED_CODE,
                    format!("Failed to connect to realtime worker '{worker_url}': {reason}"),
                );
                mark_non_retryable(&mut response);
                response
            }
        }
    }

    /// Stable machine-readable error code for HTTP or WebSocket error payloads.
    #[must_use]
    pub fn error_code(&self) -> &str {
        match self {
            Self::ModelNotFound { .. } => placement::MODEL_NOT_FOUND_CODE,
            Self::NoEligibleWorker { .. }
            | Self::WorkersUnavailable { .. }
            | Self::AllEligibleExcluded { .. } => placement::NO_AVAILABLE_WORKERS_CODE,
            Self::CapacityExhausted { .. } => REALTIME_CAPACITY_EXHAUSTED_CODE,
            Self::SetupTimeout { .. } => placement::HOLD_TIMEOUT_CODE,
            Self::ControllerUnavailable { .. } => REALTIME_CONTROLLER_UNAVAILABLE_CODE,
            Self::LeaseExpired { .. } => REALTIME_LEASE_EXPIRED_CODE,
            Self::PolicyRefused(response) => error::extract_error_code_from_response(response),
            Self::ConnectFailed { .. } => REALTIME_CONNECT_FAILED_CODE,
        }
    }

    /// Optional client retry pacing hint in whole seconds.
    #[must_use]
    pub fn retry_after_secs(&self) -> Option<u32> {
        match self {
            Self::WorkersUnavailable {
                retry_after_secs, ..
            }
            | Self::AllEligibleExcluded {
                retry_after_secs, ..
            }
            | Self::CapacityExhausted {
                retry_after_secs, ..
            }
            | Self::SetupTimeout {
                retry_after_secs, ..
            }
            | Self::ControllerUnavailable {
                retry_after_secs, ..
            } => Some(*retry_after_secs),
            Self::LeaseExpired { .. } => Some(1),
            Self::PolicyRefused(response) => response_retry_after_secs(response),
            Self::ModelNotFound { .. }
            | Self::NoEligibleWorker { .. }
            | Self::ConnectFailed { .. } => None,
        }
    }

    /// Whether a client may retry a fresh pre-open setup after waiting.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::WorkersUnavailable { .. }
            | Self::CapacityExhausted { .. }
            | Self::SetupTimeout { .. }
            | Self::ControllerUnavailable { .. }
            | Self::LeaseExpired { .. } => true,
            Self::PolicyRefused(response) => {
                let status = response.status();
                status.as_u16() == 429 || status.as_u16() == 503
            }
            Self::ModelNotFound { .. }
            | Self::NoEligibleWorker { .. }
            | Self::AllEligibleExcluded { .. }
            | Self::ConnectFailed { .. } => false,
        }
    }
}

impl fmt::Display for RealtimePlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModelNotFound { model } => write!(f, "no worker serves model '{model}'"),
            Self::NoEligibleWorker { model, reason } => {
                write!(
                    f,
                    "no eligible realtime worker for model '{model}': {reason}"
                )
            }
            Self::WorkersUnavailable { model, .. } => {
                write!(
                    f,
                    "all eligible realtime workers for '{model}' are unavailable"
                )
            }
            Self::AllEligibleExcluded { model, .. } => {
                write!(
                    f,
                    "all eligible realtime workers for '{model}' were already tried"
                )
            }
            Self::CapacityExhausted { model, .. } => {
                write!(f, "realtime session capacity exhausted for '{model}'")
            }
            Self::SetupTimeout { model, .. } => {
                write!(f, "timed out waiting for realtime capacity for '{model}'")
            }
            Self::ControllerUnavailable { model, reason, .. } => {
                write!(
                    f,
                    "remote controller unavailable for realtime model '{model}': {reason}"
                )
            }
            Self::LeaseExpired { model } => {
                write!(f, "realtime lease expired before dispatch for '{model}'")
            }
            Self::PolicyRefused(response) => {
                write!(
                    f,
                    "realtime placement refused by policy ({} {})",
                    response.status(),
                    error::extract_error_code_from_response(response)
                )
            }
            Self::ConnectFailed { worker_url, reason } => {
                write!(
                    f,
                    "failed to connect to realtime worker '{worker_url}': {reason}"
                )
            }
        }
    }
}

impl std::error::Error for RealtimePlacementError {}

fn retry_after_response(mut response: Response, retry_after_secs: u32) -> Response {
    mark_non_retryable(&mut response);
    response
        .headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from(retry_after_secs.max(1)));
    response
}

fn response_retry_after_secs(response: &Response) -> Option<u32> {
    response
        .headers()
        .get(RETRY_AFTER)?
        .to_str()
        .ok()?
        .parse::<u32>()
        .ok()
}

/// Whether `worker` can serve legacy HTTP/WebRTC/WebSocket Realtime relay traffic.
#[must_use]
pub fn is_http_realtime_eligible(worker: &dyn Worker) -> bool {
    *worker.worker_type() == WorkerType::Regular
        && *worker.connection_mode() == ConnectionMode::Http
        && worker.is_realtime_capable()
}

/// Validate `worker` against `canonical_model` and a native gRPC `filter`, returning its static
/// capabilities and optional explicit DP rank pin (`None` lets a multi-rank unranked worker pick).
#[must_use]
pub fn resolve_native_realtime_eligibility<'a>(
    worker: &'a dyn Worker,
    canonical_model: &str,
    filter: RealtimeRouteFilter,
) -> Option<(&'a NativeRealtimeCapabilities, Option<u32>)> {
    if filter.transport != RealtimeTransportKind::NativeGrpc
        || *worker.worker_type() != WorkerType::Regular
        || *worker.connection_mode() != ConnectionMode::Grpc
    {
        return None;
    }
    let caps = worker.native_realtime_capabilities()?;
    if caps.max_sessions == 0 || !caps.supports_version(filter.protocol_version) {
        return None;
    }
    if let Some(operation) = filter.operation {
        if !caps.operations.contains(&operation) {
            return None;
        }
    }
    if !worker.supports_model(canonical_model)
        || !worker.supports_native_realtime_model(canonical_model)
    {
        return None;
    }
    let resolved_rank = match worker.dp_rank() {
        Some(wr) => {
            let wr = u32::try_from(wr).ok()?;
            caps.supports_dp_rank(wr).then_some(Some(wr))?
        }
        None => {
            let live_ranks: &[u32] = if caps.available_dp_ranks.is_empty() {
                &[0]
            } else {
                &caps.available_dp_ranks
            };
            (live_ranks.len() == 1).then_some(live_ranks[0])
        }
    };
    Some((caps, resolved_rank))
}

/// Whether `worker` satisfies `canonical_model` and `filter` for native gRPC Realtime.
#[must_use]
pub fn is_native_realtime_eligible(
    worker: &dyn Worker,
    canonical_model: &str,
    filter: RealtimeRouteFilter,
) -> bool {
    resolve_native_realtime_eligibility(worker, canonical_model, filter).is_some()
}

/// Reuse `worker`'s pooled gRPC channel to construct a [`RealtimeClient`].
pub async fn connect_realtime_client(
    worker: &dyn Worker,
    trace_injector: BoxedTraceInjector,
) -> Result<RealtimeClient, RealtimePlacementError> {
    let worker_url = worker.redacted_url().to_owned();
    let client =
        get_backend_client(worker)
            .await
            .map_err(|err| RealtimePlacementError::ConnectFailed {
                worker_url: worker_url.clone(),
                reason: err.to_string(),
            })?;
    match client.as_deref() {
        Some(BackendClient::Grpc(grpc)) => Ok(RealtimeClient::from_channel(
            grpc.channel().clone(),
            trace_injector,
        )),
        Some(BackendClient::Zmq(_)) => Err(RealtimePlacementError::ConnectFailed {
            worker_url,
            reason: "worker uses ZMQ transport, not native gRPC".to_owned(),
        }),
        None => Err(RealtimePlacementError::ConnectFailed {
            worker_url,
            reason: "worker has no gRPC engine connection".to_owned(),
        }),
    }
}

#[inline]
fn unpack_slots(word: u64) -> (u32, u32) {
    ((word & u64::from(u32::MAX)) as u32, (word >> 32) as u32)
}

#[inline]
fn pack_slots(pending: u32, live: u32) -> u64 {
    u64::from(pending) | (u64::from(live) << 32)
}

static NEXT_GATE_OWNER: AtomicU64 = AtomicU64::new(1);

struct ModelCapacity {
    snapshot_id: usize,
    model_id: Box<str>,
    routing: Weak<RoutingSnapshot>,
    agg: Arc<AvailableAggregate>,
}

struct ModelCapacitySlot {
    current: Arc<ModelCapacity>,
    previous: Option<Arc<ModelCapacity>>,
}

#[derive(Debug)]
struct TrackerGenerationObserver(Weak<RealtimeAdmissionTracker>);

impl GenerationObserver<ModelWorkerSnapshot> for TrackerGenerationObserver {
    fn on_generation(
        &self,
        scope: GenerationScope<'_>,
        generation: Option<&Arc<ModelWorkerSnapshot>>,
    ) {
        if let Some(tracker) = self.0.upgrade() {
            tracker.on_generation(scope, generation.map(|g| g.routing_arc()));
        }
    }
}

/// Shared listener-scoped counter (`max_sessions` spans sibling DP ranks on one `base_url`).
struct WorkerSlotEntry {
    base_url: Box<str>,
    owner: u64,
    /// Low 32 bits = `pending`, high 32 bits = `live`, updated atomically together.
    slots: AtomicU64,
    processing: AtomicUsize,
    any_gated: AtomicBool,
    gated: SyncMutex<Vec<Weak<ModelCapacity>>>,
}

impl WorkerSlotEntry {
    fn new(base_url: Box<str>) -> Self {
        Self {
            base_url,
            owner: NEXT_GATE_OWNER.fetch_add(1, Ordering::Relaxed),
            slots: AtomicU64::new(0),
            processing: AtomicUsize::new(0),
            any_gated: AtomicBool::new(false),
            gated: SyncMutex::new(Vec::new()),
        }
    }

    fn counts(&self) -> RealtimeWorkerSlotCounts {
        let (pending, live) = unpack_slots(self.slots.load(Ordering::Acquire));
        RealtimeWorkerSlotCounts {
            pending: pending as usize,
            live: live as usize,
            processing: self.processing.load(Ordering::Acquire),
        }
    }

    fn is_empty(&self) -> bool {
        self.slots.load(Ordering::Acquire) == 0 && self.processing.load(Ordering::Acquire) == 0
    }

    fn try_reserve_pending(&self, max_sessions: u32) -> Option<usize> {
        let mut next_reserved = 0usize;
        self.slots
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                let (pending, live) = unpack_slots(word);
                let total = pending.checked_add(live)?;
                if total >= max_sessions {
                    return None;
                }
                next_reserved = (total + 1) as usize;
                Some(pack_slots(pending + 1, live))
            })
            .ok()?;
        Some(next_reserved)
    }

    fn attach_and_sync(&self, cap: &Arc<ModelCapacity>) {
        let Some(routing) = cap.routing.upgrade() else {
            return;
        };
        let Some(view) = routing.native_realtime_view(&cap.model_id) else {
            return;
        };
        let mut gated = self.gated.lock();
        // Publish `any_gated` before reading `slots` so a concurrent release cannot miss it.
        self.any_gated.store(true, Ordering::Relaxed);
        fence(Ordering::SeqCst);
        let reserved = self.counts().reserved();
        let active = view
            .listener_max_sessions(&self.base_url)
            .is_some_and(|max| reserved >= max as usize);
        let target = Arc::as_ptr(cap);
        let pos = gated.iter().position(|w| std::ptr::eq(w.as_ptr(), target));
        match (pos, active) {
            (None, true) => {
                if let Some(summary) = view.listener_summary(&self.base_url) {
                    if summary.set_available_gate(&cap.agg, self.owner, true) {
                        gated.push(Arc::downgrade(cap));
                    }
                }
            }
            (Some(idx), false) => {
                gated.swap_remove(idx);
                if let Some(summary) = view.listener_summary(&self.base_url) {
                    summary.set_available_gate(&cap.agg, self.owner, false);
                }
            }
            _ => {}
        }
        gated.retain(|w| w.strong_count() > 0);
        self.any_gated.store(!gated.is_empty(), Ordering::Release);
    }

    fn sync_existing_gates(&self) {
        let mut gated = self.gated.lock();
        let reserved = self.counts().reserved();
        gated.retain(|weak| {
            let Some(cap) = weak.upgrade() else {
                return false;
            };
            let Some(routing) = cap.routing.upgrade() else {
                return false;
            };
            let Some(view) = routing.native_realtime_view(&cap.model_id) else {
                return false;
            };
            let active = view
                .listener_max_sessions(&self.base_url)
                .is_some_and(|max| reserved >= max as usize);
            if !active {
                if let Some(summary) = view.listener_summary(&self.base_url) {
                    summary.set_available_gate(&cap.agg, self.owner, false);
                }
            }
            active
        });
        self.any_gated.store(!gated.is_empty(), Ordering::Release);
    }

    fn promote_pending_to_live(&self) {
        let _ = self
            .slots
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                let (pending, live) = unpack_slots(word);
                let next_pending = pending.checked_sub(1)?;
                let next_live = live.checked_add(1)?;
                Some(pack_slots(next_pending, next_live))
            });
    }

    fn release_pending(&self) -> bool {
        self.slots
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                let (pending, live) = unpack_slots(word);
                Some(pack_slots(pending.checked_sub(1)?, live))
            })
            .is_ok()
    }

    fn release_live(&self) -> bool {
        self.slots
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                let (pending, live) = unpack_slots(word);
                Some(pack_slots(pending, live.checked_sub(1)?))
            })
            .is_ok()
    }
}

#[derive(Debug, Default)]
struct ModelSlotSignal {
    refs: AtomicUsize,
    release_gen: AtomicU64,
    notify: Notify,
}

impl AvailableWaker for ModelSlotSignal {
    fn wake_available(&self) {
        self.release_gen.fetch_add(1, Ordering::AcqRel);
        self.notify.notify_waiters();
    }
}

struct ModelSignalGuard {
    tracker: Arc<RealtimeAdmissionTracker>,
    model: Box<str>,
    signal: Arc<ModelSlotSignal>,
}

impl ModelSignalGuard {
    fn release_gen(&self) -> u64 {
        self.signal.release_gen.load(Ordering::Acquire)
    }
}

impl Drop for ModelSignalGuard {
    fn drop(&mut self) {
        self.tracker.release_model_signal(&self.model, &self.signal);
    }
}

struct RealtimeAdmissionTracker {
    entries: DashMap<Box<str>, Arc<WorkerSlotEntry>>,
    model_signals: DashMap<Box<str>, Arc<ModelSlotSignal>>,
    model_capacities: DashMap<Box<str>, ModelCapacitySlot>,
    fleet_capacity: SyncMutex<Option<ModelCapacitySlot>>,
    has_fleet_capacity: AtomicBool,
    latest_fleet: SyncMutex<Option<Weak<RoutingSnapshot>>>,
    worker_registry: Weak<WorkerRegistry>,
    total_pending: AtomicUsize,
    total_live: AtomicUsize,
    total_processing: AtomicUsize,
    waiters: Arc<Semaphore>,
}

impl fmt::Debug for RealtimeAdmissionTracker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimeAdmissionTracker")
            .field("totals", &self.totals())
            .field("tracked_listeners", &self.entries.len())
            .finish_non_exhaustive()
    }
}

impl RealtimeAdmissionTracker {
    fn new(max_waiting: usize, worker_registry: Weak<WorkerRegistry>) -> Self {
        Self {
            entries: DashMap::new(),
            model_signals: DashMap::new(),
            model_capacities: DashMap::new(),
            fleet_capacity: SyncMutex::new(None),
            has_fleet_capacity: AtomicBool::new(false),
            latest_fleet: SyncMutex::new(None),
            worker_registry,
            total_pending: AtomicUsize::new(0),
            total_live: AtomicUsize::new(0),
            total_processing: AtomicUsize::new(0),
            waiters: Arc::new(Semaphore::new(max_waiting)),
        }
    }

    fn worker_counts(&self, worker: &dyn Worker) -> RealtimeWorkerSlotCounts {
        self.entries
            .get(worker.base_url())
            .map_or_else(RealtimeWorkerSlotCounts::default, |entry| entry.counts())
    }

    fn has_room_by_base(&self, base_url: &str, max_sessions: u32) -> bool {
        self.entries
            .get(base_url)
            .map_or(0, |entry| entry.counts().reserved())
            < max_sessions as usize
    }

    fn has_room(&self, worker: &dyn Worker, max_sessions: u32) -> bool {
        self.has_room_by_base(worker.base_url(), max_sessions)
    }

    fn totals(&self) -> RealtimeWorkerSlotCounts {
        RealtimeWorkerSlotCounts {
            pending: self.total_pending.load(Ordering::Acquire),
            live: self.total_live.load(Ordering::Acquire),
            processing: self.total_processing.load(Ordering::Acquire),
        }
    }

    fn try_reserve_pending(
        self: &Arc<Self>,
        worker: &dyn Worker,
        max_sessions: u32,
    ) -> Option<SlotReservation> {
        let base_url = worker.base_url();
        let reserved = if let Some(existing) = self.entries.get(base_url) {
            // Shard read lock blocks `remove_if` while `slots` transitions from 0 -> 1.
            existing
                .try_reserve_pending(max_sessions)
                .map(|count| (Arc::clone(existing.value()), count))
        } else {
            let slot = self
                .entries
                .entry(Box::from(base_url))
                .or_insert_with(|| Arc::new(WorkerSlotEntry::new(Box::from(base_url))));
            let entry = Arc::clone(slot.value());
            let count = slot.try_reserve_pending(max_sessions);
            // Shard guard is dropped before pruning to avoid re-entering the same shard.
            drop(slot);
            if let Some(count) = count {
                Some((entry, count))
            } else {
                self.prune_if_empty(&entry);
                None
            }
        };
        let (entry, new_reserved) = reserved?;
        let model = worker
            .native_realtime_capabilities()
            .map(|caps| Arc::<str>::from(caps.model_id.as_str()));
        let wildcard = worker.supports_model(UNKNOWN_MODEL_ID);
        self.total_pending.fetch_add(1, Ordering::AcqRel);
        // Pairs with `populate_model_capacity` so neither side can miss the other's insertion.
        fence(Ordering::SeqCst);
        if !self.model_capacities.is_empty() || self.has_fleet_capacity.load(Ordering::Acquire) {
            self.sync_reserved_gates(
                &entry,
                new_reserved,
                max_sessions,
                model.as_deref(),
                wildcard,
            );
        }
        Some(SlotReservation {
            tracker: Arc::clone(self),
            entry,
            model,
            wildcard,
            state: SlotState::Pending,
        })
    }

    fn on_generation(&self, scope: GenerationScope<'_>, routing: Option<&Arc<RoutingSnapshot>>) {
        match scope {
            GenerationScope::Model(model_id) => {
                let Some(routing) = routing else {
                    self.remove_model_capacity(model_id);
                    return;
                };
                let Some(view) = routing.native_realtime_view(model_id) else {
                    self.remove_model_capacity(model_id);
                    return;
                };
                let target_id = Arc::as_ptr(routing) as usize;
                if self
                    .model_capacities
                    .get(model_id)
                    .is_some_and(|slot| slot.current.snapshot_id == target_id)
                {
                    return;
                }
                let cap = Arc::new(ModelCapacity {
                    snapshot_id: target_id,
                    model_id: Box::from(model_id),
                    routing: Arc::downgrade(routing),
                    agg: Arc::new(AvailableAggregate::default()),
                });
                let mut displaced = None;
                match self.model_capacities.entry(Box::from(model_id)) {
                    Entry::Occupied(mut occupied) => {
                        let slot = occupied.get_mut();
                        if slot.current.snapshot_id == target_id {
                            return;
                        }
                        let prev = std::mem::replace(&mut slot.current, Arc::clone(&cap));
                        displaced = slot.previous.replace(prev);
                    }
                    Entry::Vacant(vacant) => {
                        vacant.insert(ModelCapacitySlot {
                            current: Arc::clone(&cap),
                            previous: None,
                        });
                    }
                }
                drop(displaced);
                self.populate_model_capacity(&cap, view);
            }
            GenerationScope::Fleet => {
                let Some(routing) = routing else {
                    *self.latest_fleet.lock() = None;
                    let removed = self.fleet_capacity.lock().take();
                    self.has_fleet_capacity.store(false, Ordering::Release);
                    drop(removed);
                    return;
                };
                let fleet_changed = {
                    let mut latest = self.latest_fleet.lock();
                    let same = latest
                        .as_ref()
                        .is_some_and(|w| std::ptr::eq(w.as_ptr(), Arc::as_ptr(routing)));
                    if !same {
                        *latest = Some(Arc::downgrade(routing));
                    }
                    !same
                };
                if fleet_changed {
                    fence(Ordering::SeqCst);
                }
                let Some(view) = routing.native_realtime_view(UNKNOWN_MODEL_ID) else {
                    let removed = self.fleet_capacity.lock().take();
                    self.has_fleet_capacity.store(false, Ordering::Release);
                    drop(removed);
                    if fleet_changed {
                        self.reconcile_occupied_with_fleet(routing);
                    }
                    return;
                };
                let target_id = Arc::as_ptr(routing) as usize;
                let mut displaced = None;
                let inserted = {
                    let mut slot_guard = self.fleet_capacity.lock();
                    if slot_guard
                        .as_ref()
                        .is_some_and(|slot| slot.current.snapshot_id == target_id)
                    {
                        None
                    } else {
                        let cap = Arc::new(ModelCapacity {
                            snapshot_id: target_id,
                            model_id: Box::from(UNKNOWN_MODEL_ID),
                            routing: Arc::downgrade(routing),
                            agg: Arc::new(AvailableAggregate::default()),
                        });
                        match slot_guard.as_mut() {
                            Some(slot) => {
                                let prev = std::mem::replace(&mut slot.current, Arc::clone(&cap));
                                displaced = slot.previous.replace(prev);
                            }
                            None => {
                                *slot_guard = Some(ModelCapacitySlot {
                                    current: Arc::clone(&cap),
                                    previous: None,
                                });
                            }
                        }
                        self.has_fleet_capacity.store(true, Ordering::Release);
                        Some(cap)
                    }
                };
                drop(displaced);
                if let Some(cap) = inserted {
                    self.populate_model_capacity(&cap, view);
                }
                if fleet_changed {
                    self.reconcile_occupied_with_fleet(routing);
                }
            }
            _ => {}
        }
    }

    fn reconcile_occupied_with_fleet(&self, fleet: &RoutingSnapshot) {
        if self.entries.is_empty() || self.model_capacities.is_empty() {
            return;
        }
        let occupied: Vec<Arc<WorkerSlotEntry>> = self
            .entries
            .iter()
            .filter(|e| e.counts().reserved() > 0)
            .map(|e| Arc::clone(e.value()))
            .collect();
        for entry in occupied {
            for model in fleet.native_realtime_models_for_listener(&entry.base_url) {
                let name = model.as_ref();
                let pair = self.model_capacities.get(name).map(|slot| {
                    (
                        Arc::clone(&slot.current),
                        slot.previous
                            .as_ref()
                            .filter(|prev| prev.routing.strong_count() > 0)
                            .cloned(),
                    )
                });
                if let Some((current, previous)) = pair {
                    entry.attach_and_sync(&current);
                    if let Some(prev) = previous {
                        entry.attach_and_sync(&prev);
                    }
                }
            }
        }
    }

    fn lookup_model_capacity(
        &self,
        model_id: &str,
        routing: &RoutingSnapshot,
    ) -> Option<Arc<ModelCapacity>> {
        let target_id = std::ptr::from_ref(routing) as usize;
        if let Some(slot) = self.model_capacities.get(model_id) {
            if slot.current.snapshot_id == target_id {
                return Some(Arc::clone(&slot.current));
            }
            if let Some(prev) = slot
                .previous
                .as_ref()
                .filter(|prev| prev.snapshot_id == target_id)
            {
                return Some(Arc::clone(prev));
            }
        }
        if model_id == UNKNOWN_MODEL_ID {
            let guard = self.fleet_capacity.lock();
            if let Some(slot) = guard.as_ref() {
                if slot.current.snapshot_id == target_id {
                    return Some(Arc::clone(&slot.current));
                }
                return slot
                    .previous
                    .as_ref()
                    .filter(|prev| prev.snapshot_id == target_id)
                    .cloned();
            }
        }
        None
    }

    fn populate_model_capacity(&self, cap: &Arc<ModelCapacity>, view: NativeRealtimeView<'_>) {
        fence(Ordering::SeqCst);
        if self.entries.is_empty() {
            return;
        }
        if view.listener_count() < self.entries.len() {
            for base in view.listener_base_urls() {
                let entry = self.entries.get(base).map(|e| Arc::clone(e.value()));
                if let Some(entry) = entry {
                    entry.attach_and_sync(cap);
                }
            }
            return;
        }
        let occupied: Vec<Arc<WorkerSlotEntry>> = self
            .entries
            .iter()
            .filter(|e| e.counts().reserved() > 0 && view.listener_max_sessions(e.key()).is_some())
            .map(|e| Arc::clone(e.value()))
            .collect();
        for entry in occupied {
            entry.attach_and_sync(cap);
        }
    }

    fn remove_model_capacity(&self, model_id: &str) {
        if self.model_capacities.contains_key(model_id) {
            let removed = self.model_capacities.remove(model_id);
            drop(removed);
        }
    }

    fn sync_reserved_gates(
        &self,
        entry: &WorkerSlotEntry,
        new_reserved: usize,
        max_sessions: u32,
        reserved_model: Option<&str>,
        reserved_wildcard: bool,
    ) {
        let mut caps: Vec<Arc<ModelCapacity>> = Vec::new();
        let mut push_cap = |cap: Arc<ModelCapacity>| {
            if !caps.iter().any(|existing| Arc::ptr_eq(existing, &cap)) {
                caps.push(cap);
            }
        };
        let mut push_model = |model: &str| {
            let pair = self.model_capacities.get(model).map(|slot| {
                (
                    Arc::clone(&slot.current),
                    slot.previous
                        .as_ref()
                        .filter(|prev| prev.routing.strong_count() > 0)
                        .cloned(),
                )
            });
            if let Some((current, previous)) = pair {
                push_cap(current);
                if let Some(prev) = previous {
                    push_cap(prev);
                }
            }
            if model == UNKNOWN_MODEL_ID {
                let fleet_pair = self.fleet_capacity.lock().as_ref().map(|slot| {
                    (
                        Arc::clone(&slot.current),
                        slot.previous
                            .as_ref()
                            .filter(|prev| prev.routing.strong_count() > 0)
                            .cloned(),
                    )
                });
                if let Some((current, previous)) = fleet_pair {
                    push_cap(current);
                    if let Some(prev) = previous {
                        push_cap(prev);
                    }
                }
            }
        };
        if let Some(model) = reserved_model {
            push_model(model);
        }
        if reserved_wildcard && reserved_model != Some(UNKNOWN_MODEL_ID) {
            push_model(UNKNOWN_MODEL_ID);
        }
        let pending_fleet = self.latest_fleet.lock().as_ref().and_then(Weak::upgrade);
        let global_fleet = self
            .worker_registry
            .upgrade()
            .map(|r| r.global_generation());
        if let Some(fleet) = global_fleet.as_ref() {
            for model in fleet
                .routing()
                .native_realtime_models_for_listener(&entry.base_url)
            {
                let name = model.as_ref();
                if reserved_model != Some(name) && !(reserved_wildcard && name == UNKNOWN_MODEL_ID)
                {
                    push_model(name);
                }
            }
        }
        if let Some(fleet) = pending_fleet.as_ref() {
            let same = global_fleet
                .as_ref()
                .is_some_and(|g| Arc::ptr_eq(g.routing_arc(), fleet));
            if !same {
                for model in fleet.native_realtime_models_for_listener(&entry.base_url) {
                    push_model(model.as_ref());
                }
            }
        }
        let has_existing = entry.any_gated.load(Ordering::Acquire);
        if caps.is_empty() && !has_existing {
            return;
        }
        let maybe_full = new_reserved >= max_sessions as usize
            || caps.iter().any(|cap| {
                cap.routing
                    .upgrade()
                    .and_then(|r| {
                        r.native_realtime_view(&cap.model_id)?
                            .listener_max_sessions(&entry.base_url)
                    })
                    .is_some_and(|cap_max| new_reserved >= cap_max as usize)
            });
        if !maybe_full && !has_existing {
            return;
        }
        if has_existing {
            entry.sync_existing_gates();
        }
        for cap in &caps {
            entry.attach_and_sync(cap);
        }
    }

    fn prune_if_empty(&self, entry: &Arc<WorkerSlotEntry>) {
        if entry.is_empty() {
            self.entries
                .remove_if(entry.base_url.as_ref(), |_, current| {
                    Arc::ptr_eq(current, entry) && current.is_empty()
                });
        }
    }

    fn acquire_model_signal(self: &Arc<Self>, model: &str) -> ModelSignalGuard {
        let signal = if let Some(existing) = self.model_signals.get(model) {
            existing.refs.fetch_add(1, Ordering::AcqRel);
            Arc::clone(existing.value())
        } else {
            let entry = self
                .model_signals
                .entry(Box::from(model))
                .or_insert_with(|| Arc::new(ModelSlotSignal::default()));
            entry.refs.fetch_add(1, Ordering::AcqRel);
            Arc::clone(entry.value())
        };
        ModelSignalGuard {
            tracker: Arc::clone(self),
            model: Box::from(model),
            signal,
        }
    }

    fn release_model_signal(&self, model: &str, signal: &Arc<ModelSlotSignal>) {
        if signal.refs.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.model_signals.remove_if(model, |_, current| {
                Arc::ptr_eq(current, signal) && current.refs.load(Ordering::Acquire) == 0
            });
        }
    }

    fn notify_model(&self, model: &str) {
        let signal = self.model_signals.get(model).map(|entry| {
            entry.refs.fetch_add(1, Ordering::AcqRel);
            Arc::clone(entry.value())
        });
        if let Some(signal) = signal {
            signal.release_gen.fetch_add(1, Ordering::AcqRel);
            signal.notify.notify_waiters();
            self.release_model_signal(model, &signal);
        }
    }

    fn notify_release(
        &self,
        base_url: &str,
        reserved_model: Option<&str>,
        reserved_wildcard: bool,
    ) {
        if let Some(model) = reserved_model {
            self.notify_model(model);
        }
        let notified_wildcard = reserved_wildcard && reserved_model != Some(UNKNOWN_MODEL_ID);
        if notified_wildcard {
            self.notify_model(UNKNOWN_MODEL_ID);
        }
        let pending_fleet = self.latest_fleet.lock().as_ref().and_then(Weak::upgrade);
        let global_fleet = self
            .worker_registry
            .upgrade()
            .map(|r| r.global_generation());
        if let Some(fleet) = global_fleet.as_ref() {
            for model in fleet
                .routing()
                .native_realtime_models_for_listener(base_url)
            {
                let name = model.as_ref();
                if reserved_model != Some(name) && !(notified_wildcard && name == UNKNOWN_MODEL_ID)
                {
                    self.notify_model(name);
                }
            }
        }
        if let Some(fleet) = pending_fleet.as_ref() {
            let same = global_fleet
                .as_ref()
                .is_some_and(|g| Arc::ptr_eq(g.routing_arc(), fleet));
            if !same {
                let global_models = global_fleet.as_ref().map_or(&[][..], |g| {
                    g.routing().native_realtime_models_for_listener(base_url)
                });
                for model in fleet.native_realtime_models_for_listener(base_url) {
                    let name = model.as_ref();
                    if reserved_model != Some(name)
                        && !(notified_wildcard && name == UNKNOWN_MODEL_ID)
                        && !global_models.iter().any(|m| m.as_ref() == name)
                    {
                        self.notify_model(name);
                    }
                }
            }
        }
    }

    fn try_acquire_wait_permit(&self) -> Option<OwnedSemaphorePermit> {
        Arc::clone(&self.waiters).try_acquire_owned().ok()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Pending,
    Live,
    Released,
}

struct SlotReservation {
    tracker: Arc<RealtimeAdmissionTracker>,
    entry: Arc<WorkerSlotEntry>,
    model: Option<Arc<str>>,
    wildcard: bool,
    state: SlotState,
}

impl SlotReservation {
    fn promote_pending_to_live(&mut self) {
        if self.state != SlotState::Pending {
            return;
        }
        self.entry.promote_pending_to_live();
        self.tracker.total_pending.fetch_sub(1, Ordering::AcqRel);
        self.tracker.total_live.fetch_add(1, Ordering::AcqRel);
        self.state = SlotState::Live;
    }

    fn begin_processing(&self) -> RealtimeProcessingGuard {
        self.entry.processing.fetch_add(1, Ordering::AcqRel);
        self.tracker.total_processing.fetch_add(1, Ordering::AcqRel);
        RealtimeProcessingGuard {
            inner: Some((Arc::clone(&self.tracker), Arc::clone(&self.entry))),
        }
    }

    fn finish_release(&self) {
        fence(Ordering::SeqCst);
        if self.entry.any_gated.load(Ordering::SeqCst) {
            self.entry.sync_existing_gates();
        }
        self.tracker.prune_if_empty(&self.entry);
        self.tracker
            .notify_release(&self.entry.base_url, self.model.as_deref(), self.wildcard);
    }

    fn release_inner(&mut self) {
        match std::mem::replace(&mut self.state, SlotState::Released) {
            SlotState::Pending => {
                if self.entry.release_pending() {
                    self.tracker.total_pending.fetch_sub(1, Ordering::AcqRel);
                    self.finish_release();
                }
            }
            SlotState::Live => {
                if self.entry.release_live() {
                    self.tracker.total_live.fetch_sub(1, Ordering::AcqRel);
                    self.finish_release();
                }
            }
            SlotState::Released => {}
        }
    }
}

impl Drop for SlotReservation {
    fn drop(&mut self) {
        self.release_inner();
    }
}

/// RAII token tracking one active processing utterance inside a Realtime session.
#[derive(Default)]
pub struct RealtimeProcessingGuard {
    inner: Option<(Arc<RealtimeAdmissionTracker>, Arc<WorkerSlotEntry>)>,
}

impl fmt::Debug for RealtimeProcessingGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimeProcessingGuard")
            .field("active", &self.inner.is_some())
            .finish()
    }
}

impl Drop for RealtimeProcessingGuard {
    fn drop(&mut self) {
        if let Some((tracker, entry)) = self.inner.take() {
            entry.processing.fetch_sub(1, Ordering::AcqRel);
            tracker.total_processing.fetch_sub(1, Ordering::AcqRel);
            tracker.prune_if_empty(&entry);
        }
    }
}

#[cfg(test)]
type ReleaseHook = Box<dyn FnOnce(RealtimeLeasePhase) + Send>;

/// Move-only RAII guard tying one Realtime session's slot reservation to one load guard and one
/// Grand Central lease. Dropping releases all held state idempotently (at most once).
pub struct RealtimeLeaseGuard {
    model: String,
    transport: RealtimeTransportKind,
    phase: RealtimeLeasePhase,
    dp_rank: Option<u32>,
    slot: Option<SlotReservation>,
    load_guard: Option<WorkerLoadGuard>,
    placed: Option<placement::Placed>,
    controller: Option<Arc<UnderController>>,
    answered_session: Option<u64>,
    #[cfg(test)]
    on_release: Option<ReleaseHook>,
}

impl fmt::Debug for RealtimeLeaseGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RealtimeLeaseGuard")
            .field("model", &self.model)
            .field("transport", &self.transport)
            .field("phase", &self.phase)
            .field("dp_rank", &self.dp_rank)
            .field("has_slot", &self.slot.is_some())
            .field("has_load_guard", &self.load_guard.is_some())
            .field("has_placed", &self.placed.is_some())
            .field("answered_session", &self.answered_session)
            .finish()
    }
}

impl RealtimeLeaseGuard {
    fn new_pending(
        model: String,
        slot: SlotReservation,
        load_guard: WorkerLoadGuard,
        placed: Option<placement::Placed>,
        controller: Option<Arc<UnderController>>,
        answered_session: Option<u64>,
        dp_rank: Option<u32>,
    ) -> Self {
        Self {
            model,
            transport: RealtimeTransportKind::NativeGrpc,
            phase: RealtimeLeasePhase::Pending,
            dp_rank,
            slot: Some(slot),
            load_guard: Some(load_guard),
            placed,
            controller,
            answered_session,
            #[cfg(test)]
            on_release: None,
        }
    }

    fn new_http(model: String, placed: Option<placement::Placed>) -> Self {
        Self {
            model,
            transport: RealtimeTransportKind::HttpRelay,
            phase: RealtimeLeasePhase::Pending,
            dp_rank: None,
            slot: None,
            load_guard: None,
            placed,
            controller: None,
            answered_session: None,
            #[cfg(test)]
            on_release: None,
        }
    }

    /// Construct a standalone guard for unit tests mocking [`RealtimePlacer`].
    #[cfg(test)]
    pub fn for_test(
        model: impl Into<String>,
        dp_rank: Option<u32>,
        load_guard: Option<WorkerLoadGuard>,
        on_release: Option<ReleaseHook>,
    ) -> Self {
        Self {
            model: model.into(),
            transport: RealtimeTransportKind::NativeGrpc,
            phase: RealtimeLeasePhase::Pending,
            dp_rank,
            slot: None,
            load_guard,
            placed: None,
            controller: None,
            answered_session: None,
            on_release,
        }
    }

    /// Override the transport kind on a standalone test guard.
    #[cfg(test)]
    #[must_use]
    pub fn with_transport(mut self, transport: RealtimeTransportKind) -> Self {
        self.transport = transport;
        self
    }

    /// Current lifecycle phase of this lease guard.
    #[must_use]
    pub fn phase(&self) -> RealtimeLeasePhase {
        self.phase
    }

    /// Pinned DP rank (`None` until placed on a single rank or confirmed via `OpenAck`).
    #[must_use]
    pub fn dp_rank(&self) -> Option<u32> {
        self.dp_rank
    }

    /// Remote controller dispatch deadline while unsent, if backed by a remote lease.
    #[must_use]
    pub fn dispatch_deadline(&self) -> Option<Instant> {
        self.placed
            .as_ref()
            .and_then(placement::Placed::dispatch_deadline)
    }

    /// Transition `Pending -> Dispatched` right before sending `OpenSession`.
    ///
    /// Releases the lease and returns an error if `dispatch_deadline()` expired or the remote
    /// controller session closed or changed. Idempotent once `Dispatched` or `Live`.
    pub fn mark_dispatched(&mut self) -> Result<(), RealtimePlacementError> {
        if self.transport != RealtimeTransportKind::NativeGrpc {
            return Err(RealtimePlacementError::NoEligibleWorker {
                model: self.model.clone(),
                reason: "mark_dispatched is only valid for native gRPC realtime placements"
                    .to_owned(),
            });
        }
        match self.phase {
            RealtimeLeasePhase::Dispatched | RealtimeLeasePhase::Live => Ok(()),
            RealtimeLeasePhase::Released => Err(RealtimePlacementError::LeaseExpired {
                model: self.model.clone(),
            }),
            RealtimeLeasePhase::Pending => {
                if self
                    .dispatch_deadline()
                    .is_some_and(|deadline| Instant::now() >= deadline)
                {
                    let model = self.model.clone();
                    self.release_inner();
                    return Err(RealtimePlacementError::LeaseExpired { model });
                }
                if let Some(under) = &self.controller {
                    let standing = under.link.stands().then(|| under.link.session()).flatten();
                    let reason = match (standing, self.answered_session) {
                        (None, _) => Some("controller_session_closed"),
                        (Some(current), Some(answered)) if current != answered => {
                            Some("controller_session_changed")
                        }
                        _ => None,
                    };
                    if let Some(reason) = reason {
                        let model = self.model.clone();
                        self.release_inner();
                        return Err(RealtimePlacementError::ControllerUnavailable {
                            model,
                            reason,
                            retry_after_secs: 1,
                        });
                    }
                }
                if let Some(placed) = self.placed.take() {
                    if let Some(ahead) = self.load_guard.take() {
                        let sent = match (&self.controller, self.answered_session) {
                            (Some(_), Some(answered)) => {
                                match placed.try_sent_on_session(ahead, answered) {
                                    Ok(sent) => sent,
                                    Err((ahead, gone)) => {
                                        self.load_guard = Some(ahead);
                                        self.placed = Some(placed);
                                        let model = self.model.clone();
                                        let reason = match gone {
                                            placement::SessionGone::Changed => {
                                                "controller_session_changed"
                                            }
                                            _ => "controller_session_closed",
                                        };
                                        self.release_inner();
                                        return Err(
                                            RealtimePlacementError::ControllerUnavailable {
                                                model,
                                                reason,
                                                retry_after_secs: 1,
                                            },
                                        );
                                    }
                                }
                            }
                            _ => placed.sent(ahead),
                        };
                        placed.take_count().count();
                        self.load_guard = Some(sent);
                    }
                }
                self.phase = RealtimeLeasePhase::Dispatched;
                Ok(())
            }
        }
    }

    /// Transition `Pending | Dispatched -> Live` after receiving `OpenAck`.
    ///
    /// Calls `mark_dispatched()` first when still `Pending`, atomically shifts `pending -> live`,
    /// records `dp_rank`, and commits any surrounding preemption watch.
    pub fn mark_live(&mut self, dp_rank: u32) -> Result<(), RealtimePlacementError> {
        if self.phase == RealtimeLeasePhase::Pending {
            self.mark_dispatched()?;
        }
        match self.phase {
            RealtimeLeasePhase::Dispatched => {
                if let Some(slot) = &mut self.slot {
                    slot.promote_pending_to_live();
                }
                let _ = placement::committed();
                self.dp_rank = Some(dp_rank);
                self.phase = RealtimeLeasePhase::Live;
                Ok(())
            }
            RealtimeLeasePhase::Live => {
                self.dp_rank = Some(dp_rank);
                Ok(())
            }
            RealtimeLeasePhase::Pending | RealtimeLeasePhase::Released => {
                Err(RealtimePlacementError::LeaseExpired {
                    model: self.model.clone(),
                })
            }
        }
    }

    /// Count one active utterance separately from `pending` and `live`; safe to drop in any order.
    #[must_use]
    pub fn begin_processing(&self) -> RealtimeProcessingGuard {
        match &self.slot {
            Some(slot) if self.phase != RealtimeLeasePhase::Released => slot.begin_processing(),
            _ => RealtimeProcessingGuard::default(),
        }
    }

    /// Explicitly release the reservation and lease early (equivalent to `drop`).
    pub fn release(mut self) {
        self.release_inner();
    }

    fn take_http_placed(&mut self) -> Option<placement::Placed> {
        debug_assert!(
            self.slot.is_none(),
            "http relay guard must not hold a native slot"
        );
        drop(self.slot.take());
        let placed = self.placed.take()?;
        self.phase = RealtimeLeasePhase::Released;
        self.controller = None;
        self.answered_session = None;
        Some(placed)
    }

    fn release_inner(&mut self) {
        let prev = std::mem::replace(&mut self.phase, RealtimeLeasePhase::Released);
        if prev == RealtimeLeasePhase::Released {
            return;
        }
        drop(self.slot.take());
        drop(self.load_guard.take());
        drop(self.placed.take());
        self.controller = None;
        self.answered_session = None;
        #[cfg(test)]
        if let Some(hook) = self.on_release.take() {
            hook(prev);
        }
    }
}

impl Drop for RealtimeLeaseGuard {
    fn drop(&mut self) {
        self.release_inner();
    }
}

/// One admitted worker placement for a single Realtime session.
#[derive(Debug)]
pub struct RealtimePlacement {
    pub transport: RealtimeTransportKind,
    pub canonical_model: String,
    pub worker: Arc<dyn Worker>,
    pub capabilities: Option<NativeRealtimeCapabilities>,
    pub dp_rank: Option<u32>,
    pub lease: RealtimeLeaseGuard,
}

impl RealtimePlacement {
    /// Reuse the selected worker's pooled gRPC channel to build a [`RealtimeClient`].
    pub async fn connect_client(
        &self,
        trace_injector: BoxedTraceInjector,
    ) -> Result<RealtimeClient, RealtimePlacementError> {
        connect_realtime_client(self.worker.as_ref(), trace_injector).await
    }

    /// Adapt an `HttpRelay` placement into the legacy HTTP [`ExternalWorker`] handle.
    pub fn into_external_worker(
        mut self,
        headers: Option<&HeaderMap>,
    ) -> Result<Arc<dyn ExternalWorker>, RealtimePlacementError> {
        if self.transport != RealtimeTransportKind::HttpRelay {
            let model = self.canonical_model;
            self.lease.release();
            return Err(RealtimePlacementError::NoEligibleWorker {
                model,
                reason: "into_external_worker is only valid for HTTP relay realtime placements"
                    .to_owned(),
            });
        }
        if let Some(placed) = self.lease.take_http_placed() {
            Ok(GatewayWorker::placed(&placed, headers))
        } else {
            self.lease.release();
            Ok(GatewayWorker::handle(self.worker))
        }
    }
}

/// Placement abstraction implemented by [`GatewayRealtimePlacer`] and mockable in handler tests.
#[async_trait]
pub trait RealtimePlacer: Send + Sync + fmt::Debug {
    async fn place(
        &self,
        request: &RealtimePlacementRequest<'_>,
    ) -> Result<RealtimePlacement, RealtimePlacementError>;
}

#[derive(Default)]
struct LocalExclusions {
    listeners: Vec<String>,
    listener_set: HashSet<String>,
    urls: Vec<String>,
    url_set: HashSet<String>,
    ungated_listeners: Vec<String>,
    checked_state: Option<(usize, u64, u64, bool)>,
    checked_listener_count: usize,
    preferred_reps: HashMap<String, WorkerId>,
    engine_gen: Option<Weak<RoutingSnapshot>>,
    engine_native_only: bool,
    engine_listener_count: usize,
    cached_engine_ids: Vec<WorkerId>,
    cached_engine_index: HashMap<String, usize>,
    rank_gen: Option<Weak<RoutingSnapshot>>,
    rank_listener_count: usize,
    cached_rank_ids: Vec<WorkerId>,
    exact_gen: Option<Weak<RoutingSnapshot>>,
    exact_url_count: usize,
    cached_exact_ids: Vec<WorkerId>,
    cached_exact_set: HashSet<WorkerId>,
}

fn push_unique_id(ids: &mut Vec<WorkerId>, set: &mut HashSet<WorkerId>, id: WorkerId) {
    if !set.is_empty() {
        if set.insert(id) {
            ids.push(id);
        }
        return;
    }
    if ids.contains(&id) {
        return;
    }
    ids.push(id);
    if ids.len() > 8 {
        set.extend(ids.iter().copied());
    }
}

fn same_routing_gen(
    cached: Option<&Weak<RoutingSnapshot>>,
    routing: &Arc<RoutingSnapshot>,
) -> bool {
    cached.is_some_and(|weak| std::ptr::eq(weak.as_ptr(), Arc::as_ptr(routing)))
}

impl LocalExclusions {
    fn is_empty(&self) -> bool {
        self.listeners.is_empty() && self.urls.is_empty()
    }

    fn contains(&self, base: &str, url: &str) -> bool {
        self.listener_set.contains(base) || self.url_set.contains(url)
    }

    fn insert_listener(&mut self, base: String) -> bool {
        if self.listener_set.insert(base.clone()) {
            self.listeners.push(base);
            true
        } else {
            false
        }
    }

    fn insert_url(&mut self, url: String) -> bool {
        if self.url_set.insert(url.clone()) {
            self.urls.push(url);
            true
        } else {
            false
        }
    }

    fn update_engine_representative(&mut self, base: &str, id: WorkerId) -> bool {
        let Some(&idx) = self.cached_engine_index.get(base) else {
            return false;
        };
        if self.cached_engine_ids[idx] == id {
            return false;
        }
        self.cached_engine_ids[idx] = id;
        self.preferred_reps.insert(base.to_owned(), id);
        true
    }

    fn ensure_engine_ids(
        &mut self,
        routing: &Arc<RoutingSnapshot>,
        pool: RoutingPool,
        native_view: Option<NativeRealtimeView<'_>>,
    ) {
        if self.listeners.is_empty() {
            return;
        }
        let native_only = native_view.is_some();
        if !same_routing_gen(self.engine_gen.as_ref(), routing)
            || self.engine_native_only != native_only
        {
            self.engine_gen = Some(Arc::downgrade(routing));
            self.engine_native_only = native_only;
            self.engine_listener_count = 0;
            self.cached_engine_ids.clear();
            self.cached_engine_index.clear();
        }
        if self.engine_listener_count < self.listeners.len() {
            for base in &self.listeners[self.engine_listener_count..] {
                let rep = if let Some(view) = native_view {
                    view.listener_representative(base)
                        .map(|w| worker_id(w.as_ref()))
                } else {
                    let ranks = routing.ranks_at(pool, base);
                    self.preferred_reps
                        .get(base)
                        .copied()
                        .filter(|wanted| ranks.iter().any(|w| worker_id(w.as_ref()) == *wanted))
                        .or_else(|| ranks.first().map(|w| worker_id(w.as_ref())))
                };
                if let Some(id) = rep {
                    let idx = self.cached_engine_ids.len();
                    self.cached_engine_ids.push(id);
                    self.cached_engine_index.insert(base.clone(), idx);
                }
            }
            self.engine_listener_count = self.listeners.len();
        }
    }

    fn ensure_rank_ids(&mut self, routing: &Arc<RoutingSnapshot>, pool: RoutingPool) {
        if self.listeners.is_empty() {
            return;
        }
        if !same_routing_gen(self.rank_gen.as_ref(), routing) {
            self.rank_gen = Some(Arc::downgrade(routing));
            self.rank_listener_count = 0;
            self.cached_rank_ids.clear();
        }
        if self.rank_listener_count < self.listeners.len() {
            for base in &self.listeners[self.rank_listener_count..] {
                for worker in routing.ranks_at(pool, base) {
                    self.cached_rank_ids.push(worker_id(worker.as_ref()));
                }
            }
            self.rank_listener_count = self.listeners.len();
        }
    }

    fn ensure_exact_ids(
        &mut self,
        routing: &Arc<RoutingSnapshot>,
        pool: RoutingPool,
        caller_excluded: &[String],
    ) {
        if self.urls.is_empty() && caller_excluded.is_empty() {
            return;
        }
        if !same_routing_gen(self.exact_gen.as_ref(), routing) {
            self.exact_gen = Some(Arc::downgrade(routing));
            self.exact_url_count = 0;
            self.cached_exact_ids.clear();
            self.cached_exact_set.clear();
            if !caller_excluded.is_empty() {
                let mut caller_ids = Vec::new();
                extend_tried_urls(routing, pool, caller_excluded, &mut caller_ids);
                for id in caller_ids {
                    push_unique_id(&mut self.cached_exact_ids, &mut self.cached_exact_set, id);
                }
            }
        }
        if self.exact_url_count < self.urls.len() {
            let mut url_ids = Vec::new();
            extend_tried_urls(
                routing,
                pool,
                &self.urls[self.exact_url_count..],
                &mut url_ids,
            );
            self.exact_url_count = self.urls.len();
            for id in url_ids {
                push_unique_id(&mut self.cached_exact_ids, &mut self.cached_exact_set, id);
            }
        }
    }

    fn clear(&mut self) {
        self.listeners.clear();
        self.listener_set.clear();
        self.urls.clear();
        self.url_set.clear();
        self.ungated_listeners.clear();
        self.checked_state = None;
        self.checked_listener_count = 0;
        self.preferred_reps.clear();
        self.engine_gen = None;
        self.engine_listener_count = 0;
        self.cached_engine_ids.clear();
        self.cached_engine_index.clear();
        self.rank_gen = None;
        self.rank_listener_count = 0;
        self.cached_rank_ids.clear();
        self.exact_gen = None;
        self.exact_url_count = 0;
        self.cached_exact_ids.clear();
        self.cached_exact_set.clear();
    }

    #[cfg(test)]
    fn from_slices(listeners: &[String], urls: &[String]) -> Self {
        let mut out = Self::default();
        for base in listeners {
            out.insert_listener(base.clone());
        }
        for url in urls {
            out.insert_url(url.clone());
        }
        out
    }
}

fn build_tracker(
    worker_registry: &Arc<WorkerRegistry>,
    max_waiting: usize,
) -> (
    Arc<RealtimeAdmissionTracker>,
    Arc<dyn GenerationObserver<ModelWorkerSnapshot>>,
) {
    let tracker = Arc::new(RealtimeAdmissionTracker::new(
        max_waiting,
        Arc::downgrade(worker_registry),
    ));
    let observer: Arc<dyn GenerationObserver<ModelWorkerSnapshot>> =
        Arc::new(TrackerGenerationObserver(Arc::downgrade(&tracker)));
    worker_registry.register_generation_observer(&observer);
    (tracker, observer)
}

/// Shared gateway placement engine and per-worker slot tracker for Realtime sessions.
#[derive(Debug)]
pub struct GatewayRealtimePlacer {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    tracker: Arc<RealtimeAdmissionTracker>,
    _generation_observer: Arc<dyn GenerationObserver<ModelWorkerSnapshot>>,
    rr_cursor: AtomicUsize,
    warned_protocol_v2: AtomicBool,
    #[cfg(test)]
    omit_native_demand: AtomicBool,
}

impl GatewayRealtimePlacer {
    /// Create a placer backed by `worker_registry` and `policy_registry`.
    #[must_use]
    pub fn new(worker_registry: Arc<WorkerRegistry>, policy_registry: Arc<PolicyRegistry>) -> Self {
        let (tracker, _generation_observer) =
            build_tracker(&worker_registry, DEFAULT_MAX_WAITING_SETUPS);
        Self {
            worker_registry,
            policy_registry,
            tracker,
            _generation_observer,
            rr_cursor: AtomicUsize::new(0),
            warned_protocol_v2: AtomicBool::new(false),
            #[cfg(test)]
            omit_native_demand: AtomicBool::new(false),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_omit_native_demand(&self, omit: bool) {
        self.omit_native_demand.store(omit, Ordering::Relaxed);
    }

    /// Override the maximum number of concurrent setup waiters queued inside this gateway.
    #[must_use]
    pub fn with_max_waiting(mut self, max_waiting: usize) -> Self {
        let (tracker, observer) = build_tracker(&self.worker_registry, max_waiting);
        self.tracker = tracker;
        self._generation_observer = observer;
        self
    }

    /// Whether the fleet currently holds at least one native gRPC Realtime worker (O(1)).
    #[must_use]
    pub fn has_native_realtime_worker(&self) -> bool {
        self.worker_registry
            .global_generation()
            .routing()
            .realtime_summary()
            .has_native_realtime
    }

    /// Current `pending`, `live`, and `processing` counts held by this gateway on `worker`'s host.
    #[must_use]
    pub fn worker_counts(&self, worker: &dyn Worker) -> RealtimeWorkerSlotCounts {
        self.tracker.worker_counts(worker)
    }

    /// Fleet-wide `pending`, `live`, and `processing` counts held by this gateway.
    #[must_use]
    pub fn totals(&self) -> RealtimeWorkerSlotCounts {
        self.tracker.totals()
    }

    /// Shared HTTP relay selector preserving lazy caller lookup and legacy classic hold semantics.
    pub(crate) async fn select_http_worker<'m>(
        &self,
        model_id: &str,
        headers: Option<&HeaderMap>,
        caller: impl Fn() -> Option<&'m TenantRequestMeta> + Send + Sync,
    ) -> Result<Arc<dyn ExternalWorker>, Response> {
        let mut hold = placement::RequestHold::default();
        loop {
            let placed = self
                .place_http_once(model_id, headers, &caller, &hold, None)
                .await
                .ok()
                .flatten();
            let Some(turn) = placement::turn(hold, &self.policy_registry) else {
                if let Some(placed) = placed {
                    return placed.map(|p| GatewayWorker::placed(&p, headers));
                }
                break;
            };
            drop(placed);
            hold = turn.await?;
        }
        WorkerSelector::new(&self.worker_registry)
            .select_worker(&SelectWorkerRequest {
                model_id,
                worker_type: Some(WorkerType::Regular),
                connection_mode: Some(ConnectionMode::Http),
                require_realtime_capable: true,
                ..Default::default()
            })
            .await
            .map(GatewayWorker::handle)
    }

    async fn place_http_once<'m>(
        &self,
        model_id: &str,
        headers: Option<&HeaderMap>,
        caller: impl Fn() -> Option<&'m TenantRequestMeta> + Send + Sync,
        hold: &placement::RequestHold,
        deadline: Option<TokioInstant>,
    ) -> Result<Option<Result<placement::Placed, Response>>, ()> {
        let own = placement::OwnPlacer(self.policy_registry.engine());
        if own.0.is_none() {
            return Ok(None);
        }
        let (workers, policies) = (&self.worker_registry, &self.policy_registry);
        let canonical = workers.resolve_model_alias(model_id);
        let model_id = canonical.as_deref().unwrap_or(model_id);
        let realtime = |worker: &dyn Worker| is_http_realtime_eligible(worker);
        let inputs = PlacementInputs {
            headers,
            candidate_filter: Some(&realtime),
            hold: Some(hold),
            ..PlacementInputs::default()
        };
        let pool = RoutingPool::HttpRegular;
        let callers = policies.callers();
        let stated = || callers.states_by(placement::Stated::nothing(), &caller);
        let selected = match own.decider(policies) {
            placement::Decider::Here(own) => {
                own.select_single_uncounted(workers, policies, model_id, pool, inputs, stated, None)
            }
            placement::Decider::Controller(asking) => {
                let (asking, clamped) = if let Some(deadline) = deadline {
                    let left = deadline.saturating_duration_since(TokioInstant::now());
                    if left.is_zero() {
                        return Err(());
                    }
                    let configured = policies.controller_answer_wait();
                    let clamped = left < configured;
                    (
                        asking.with_wait(left.min(configured).max(Duration::from_nanos(1))),
                        clamped,
                    )
                } else {
                    (asking, false)
                };
                let ask = asking.ask_realtime(workers, model_id, pool, &inputs, stated());
                let answer = match deadline {
                    Some(deadline) => tokio::time::timeout_at(deadline, ask)
                        .await
                        .map_err(|_| ())?,
                    None => ask.await,
                };
                if clamped
                    && answer.by_host() == Some(ByHost::Late)
                    && deadline.is_some_and(|deadline| TokioInstant::now() >= deadline)
                {
                    return Err(());
                }
                asking.placer().select_single_uncounted(
                    workers,
                    policies,
                    model_id,
                    pool,
                    inputs,
                    stated,
                    Some(answer),
                )
            }
        };
        let Some(selected) = selected else {
            return Ok(None);
        };
        if hold.waits() {
            return Ok(Some(Err(placement::decision_failed(model_id))));
        }
        Ok(Some(
            selected.map_err(|miss| self.http_refusal(model_id, miss)),
        ))
    }

    fn http_refusal(&self, model_id: &str, miss: SingleMiss) -> Response {
        let pool = placement::candidates(
            &self.worker_registry,
            model_id,
            RoutingPool::HttpRegular,
            None,
        );
        let shedding = self.worker_registry.overload_shed_enabled();
        let response = match placement::classify_miss(
            miss,
            pool.as_slice(),
            pool.summary(),
            model_id,
            shedding,
        ) {
            MissVerdict::AllOverloaded(block) => {
                overload::selection_shed_with(model_id, block.as_ref())
            }
            MissVerdict::Other(failure) => match failure {
                PlacementFailure::NoCandidates => error::model_not_found(model_id),
                PlacementFailure::AllOverloaded(refusal)
                | PlacementFailure::NoPlanBound(refusal)
                | PlacementFailure::DecisionFailed(refusal)
                | PlacementFailure::Refused(refusal) => refusal,
                PlacementFailure::ShedUnder(name) => placement::no_available_workers_because(
                    "All workers are unavailable (circuit breaker open or unhealthy)",
                    placement::shed_under(name, None),
                ),
                PlacementFailure::Unavailable
                | PlacementFailure::PolicyDeclined(_)
                | PlacementFailure::NoCompatiblePair { .. }
                | PlacementFailure::PrefillAtCapacity => placement::no_available_workers(
                    "All workers are unavailable (circuit breaker open or unhealthy)",
                ),
            },
        };
        placement::report_refusal(
            &self.worker_registry,
            RefusalSite {
                function: "Router::select_realtime_worker",
                mode: "Regular",
                pools: &[("regular", RoutingPool::HttpRegular)],
                canonical: false,
            },
            None,
            model_id,
            response,
        )
    }

    fn resolve_native_snapshot<'a>(
        &self,
        requested_model: &'a str,
    ) -> (Cow<'a, str>, Arc<ModelWorkerSnapshot>) {
        if requested_model == UNKNOWN_MODEL_ID {
            return (
                Cow::Borrowed(UNKNOWN_MODEL_ID),
                self.worker_registry.get_routing_snapshot(UNKNOWN_MODEL_ID),
            );
        }
        self.worker_registry
            .resolve_model_generation(requested_model)
            .unwrap_or_else(|| {
                (
                    Cow::Borrowed(requested_model),
                    self.worker_registry.get_routing_snapshot(requested_model),
                )
            })
    }

    async fn place_native_grpc(
        &self,
        request: &RealtimePlacementRequest<'_>,
    ) -> Result<RealtimePlacement, RealtimePlacementError> {
        let filter = request.route_filter();
        let deadline = setup_deadline(request.setup_timeout);

        let mut wait_permit: Option<OwnedSemaphorePermit> = None;
        let mut model_signal: Option<ModelSignalGuard> = None;
        let mut attached_routing: Option<Weak<RoutingSnapshot>> = None;
        let mut registry_events: Option<broadcast::Receiver<WorkerEvent>> = None;
        let mut local = LocalExclusions::default();
        let mut hold = placement::RequestHold::default();
        let mut given_up_attempts: usize = 0;
        let mut excluded_retry_attempts: usize = 0;
        let mut full_listener_exclusions: usize = 0;
        let mut initial_listeners: Option<usize> = None;
        let mut asked_again = false;
        let mut recheck_cold = false;

        loop {
            let (canonical_model, snapshot) = self.resolve_native_snapshot(request.model);
            let model_id = canonical_model.as_ref();
            if model_signal
                .as_ref()
                .is_some_and(|signal| signal.model.as_ref() != model_id)
            {
                model_signal = None;
                attached_routing = None;
            }
            let seen_gen = model_signal
                .as_ref()
                .map_or(0, ModelSignalGuard::release_gen);
            let routing = snapshot.routing();
            let Some(native_view) = routing.native_realtime_view(model_id) else {
                return Err(self.missing_native_worker_error(request.model, model_id, &snapshot));
            };
            if !native_view.matches(filter.operation, filter.protocol_version) {
                return Err(self.missing_native_worker_error(request.model, model_id, &snapshot));
            }
            let max_full_exclusions = (*initial_listeners
                .get_or_insert_with(|| native_view.listener_count()))
            .saturating_add(MAX_EXCLUDED_TARGET_RETRIES);
            if !request.exclude_workers.is_empty()
                && request.exclude_workers.len() >= native_view.worker_count()
            {
                recheck_cold = true;
            }

            let precheck = if recheck_cold {
                recheck_cold = false;
                match self.classify_native_pool_outcome(
                    request.model,
                    &snapshot,
                    model_id,
                    filter,
                    request.exclude_workers,
                    &mut local,
                    false,
                )? {
                    PoolAction::Proceed => None,
                    PoolAction::ClearAndContinue => {
                        if excluded_retry_attempts < MAX_EXCLUDED_TARGET_RETRIES {
                            excluded_retry_attempts += 1;
                            local.clear();
                            Some(NativeStep::Continue)
                        } else if self.policy_registry.has_controller() {
                            return Err(RealtimePlacementError::ControllerUnavailable {
                                model: request.model.to_owned(),
                                reason: "controller_returned_ineligible_targets",
                                retry_after_secs: 1,
                            });
                        } else {
                            Some(NativeStep::WaitForSlot)
                        }
                    }
                    PoolAction::WaitForSlot => Some(NativeStep::WaitForSlot),
                }
            } else {
                None
            };

            let step = if let Some(step) = precheck {
                step
            } else if self.policy_registry.has_controller() {
                self.place_native_remote(
                    request,
                    &snapshot,
                    model_id,
                    filter,
                    &mut local,
                    deadline,
                    &mut hold,
                    &mut wait_permit,
                    &mut asked_again,
                )
                .await?
            } else if let Some(engine) = self.policy_registry.engine() {
                self.place_native_embedded(
                    engine,
                    request,
                    &snapshot,
                    model_id,
                    filter,
                    &mut local,
                    deadline,
                    &mut hold,
                    &mut wait_permit,
                    asked_again,
                )
                .await?
            } else {
                self.place_native_classic(
                    model_id,
                    filter,
                    native_view.workers(),
                    request.exclude_workers,
                    &local,
                )
            };

            let mut should_wait = false;
            match step {
                NativeStep::Placed(placement) => return Ok(*placement),
                NativeStep::RetryExcludingListener(base_url) => {
                    hold = placement::RequestHold::default();
                    asked_again = true;
                    let inserted = local.insert_listener(base_url);
                    if inserted && full_listener_exclusions < max_full_exclusions {
                        full_listener_exclusions += 1;
                    } else if excluded_retry_attempts < MAX_EXCLUDED_TARGET_RETRIES {
                        excluded_retry_attempts += 1;
                    } else if self.policy_registry.has_controller() {
                        return Err(RealtimePlacementError::ControllerUnavailable {
                            model: request.model.to_owned(),
                            reason: "controller_returned_ineligible_targets",
                            retry_after_secs: 1,
                        });
                    } else {
                        should_wait = true;
                    }
                    recheck_cold = true;
                }
                NativeStep::RetryAfter(delay) => {
                    self.wait_for_retry(request.model, deadline, &mut wait_permit, delay)
                        .await?;
                }
                NativeStep::PastDeadline => {
                    if given_up_attempts < MAX_GIVEN_UP_RETRIES && deadline.is_some() {
                        given_up_attempts += 1;
                    } else {
                        return Err(RealtimePlacementError::LeaseExpired {
                            model: request.model.to_owned(),
                        });
                    }
                }
                NativeStep::ClassicEmpty(stats) => match self.outcome_from_stats(
                    request.model,
                    &snapshot,
                    model_id,
                    request.exclude_workers,
                    stats,
                    true,
                )? {
                    PoolAction::Proceed => {}
                    PoolAction::ClearAndContinue => {
                        if excluded_retry_attempts < MAX_EXCLUDED_TARGET_RETRIES {
                            excluded_retry_attempts += 1;
                            local.clear();
                        } else {
                            should_wait = true;
                        }
                    }
                    PoolAction::WaitForSlot => should_wait = true,
                },
                NativeStep::NoTargetHeld {
                    full_targets,
                    ineligible_urls,
                } => {
                    let mut added_full_count = 0usize;
                    let mut added_ineligible = false;
                    for (base, rep_id) in full_targets {
                        if local.insert_listener(base.clone())
                            || local.update_engine_representative(&base, rep_id)
                        {
                            added_full_count += 1;
                        }
                    }
                    for url in ineligible_urls {
                        added_ineligible |= local.insert_url(url);
                    }
                    let (fresh_model, fresh) = self.resolve_native_snapshot(request.model);
                    match self.classify_native_pool_outcome(
                        request.model,
                        &fresh,
                        fresh_model.as_ref(),
                        filter,
                        request.exclude_workers,
                        &mut local,
                        false,
                    )? {
                        action @ (PoolAction::Proceed | PoolAction::ClearAndContinue) => {
                            let clearing = matches!(action, PoolAction::ClearAndContinue);
                            if added_full_count > 0
                                && !clearing
                                && full_listener_exclusions < max_full_exclusions
                            {
                                full_listener_exclusions =
                                    full_listener_exclusions.saturating_add(added_full_count);
                            } else if (added_ineligible || clearing)
                                && excluded_retry_attempts < MAX_EXCLUDED_TARGET_RETRIES
                            {
                                excluded_retry_attempts += 1;
                            } else if given_up_attempts < MAX_GIVEN_UP_RETRIES && deadline.is_some()
                            {
                                given_up_attempts += 1;
                            } else {
                                return Err(RealtimePlacementError::ControllerUnavailable {
                                    model: request.model.to_owned(),
                                    reason: "controller_returned_ineligible_targets",
                                    retry_after_secs: 1,
                                });
                            }
                            if clearing {
                                local.clear();
                            }
                        }
                        PoolAction::WaitForSlot => should_wait = true,
                    }
                }
                NativeStep::CheckMiss(miss, is_endpoint_exhaustion) => {
                    let verdict = self.classify_native_miss(model_id, miss);
                    if matches!(verdict, MissVerdict::AllOverloaded(_)) {
                        if local.listeners.is_empty() {
                            return Err(map_native_verdict(request.model, model_id, verdict).0);
                        }
                        // An approved listener rejected solely for being locally full must keep
                        // waiting instead of letting an overloaded or limit-refused sibling shed.
                        match self.probe_approved_full_listeners(
                            &snapshot,
                            model_id,
                            filter,
                            request.exclude_workers,
                            &local,
                        ) {
                            PoolAction::WaitForSlot => should_wait = true,
                            PoolAction::ClearAndContinue
                                if excluded_retry_attempts < MAX_EXCLUDED_TARGET_RETRIES =>
                            {
                                excluded_retry_attempts += 1;
                                hold = placement::RequestHold::default();
                                local.clear();
                            }
                            PoolAction::Proceed | PoolAction::ClearAndContinue => {
                                return Err(map_native_verdict(request.model, model_id, verdict).0);
                            }
                        }
                    } else {
                        // Restrict folded "controller" and `ShedUnder` rechecks to genuine
                        // endpoint exhaustion so `PolicyDeclined` returns terminal 503.
                        let is_shed_under =
                            matches!(verdict, MissVerdict::Other(PlacementFailure::ShedUnder(_)));
                        let remote_try_exhausted = is_endpoint_exhaustion
                            && !local.listeners.is_empty()
                            && matches!(
                                verdict,
                                MissVerdict::Other(PlacementFailure::ShedUnder("controller"))
                            );
                        let (err, check_pool) =
                            map_native_verdict(request.model, model_id, verdict);
                        if (check_pool && (!is_shed_under || is_endpoint_exhaustion))
                            || remote_try_exhausted
                        {
                            match self.classify_native_pool_outcome(
                                request.model,
                                &snapshot,
                                model_id,
                                filter,
                                request.exclude_workers,
                                &mut local,
                                true,
                            )? {
                                PoolAction::Proceed => return Err(err),
                                PoolAction::ClearAndContinue => {
                                    if excluded_retry_attempts < MAX_EXCLUDED_TARGET_RETRIES {
                                        excluded_retry_attempts += 1;
                                        hold = placement::RequestHold::default();
                                        local.clear();
                                    } else {
                                        return Err(err);
                                    }
                                }
                                PoolAction::WaitForSlot => should_wait = true,
                            }
                        } else {
                            return Err(err);
                        }
                    }
                }
                NativeStep::WaitForSlot => should_wait = true,
                NativeStep::Continue => {}
            }

            if should_wait {
                hold = placement::RequestHold::default();
                let (wait_model, wait_snapshot) = self.resolve_native_snapshot(request.model);
                let wait_model_id = wait_model.as_ref();
                if model_signal
                    .as_ref()
                    .is_some_and(|signal| signal.model.as_ref() != wait_model_id)
                {
                    model_signal = None;
                    attached_routing = None;
                }
                let outcome = self
                    .wait_for_slot(
                        request,
                        wait_model_id,
                        wait_snapshot.routing_arc(),
                        seen_gen,
                        deadline,
                        &mut wait_permit,
                        &mut model_signal,
                        &mut attached_routing,
                        &mut registry_events,
                    )
                    .await?;
                drop(wait_snapshot);
                excluded_retry_attempts = 0;
                given_up_attempts = 0;
                match outcome {
                    WaitOutcome::Subscribed => {
                        local.checked_state = None;
                        recheck_cold = true;
                    }
                    WaitOutcome::Woke => {
                        local.clear();
                        initial_listeners = None;
                        full_listener_exclusions = 0;
                        let (woke_model, woke_snapshot) =
                            self.resolve_native_snapshot(request.model);
                        if woke_snapshot
                            .routing()
                            .native_realtime_view(woke_model.as_ref())
                            .and_then(NativeRealtimeView::summary)
                            .and_then(PoolRoutingSummary::try_snapshot)
                            .is_some_and(|snap| {
                                (snap.has_available() == Some(false)
                                    && snap.count(PublishedRouting::Overloaded) == 0
                                    && snap.stalled() == 0)
                                    || snap.has_due_breaker_probe()
                            })
                        {
                            recheck_cold = true;
                        }
                    }
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn missing_native_worker_error(
        &self,
        requested_model: &str,
        model_id: &str,
        snapshot: &ModelWorkerSnapshot,
    ) -> RealtimePlacementError {
        if snapshot.is_empty() && !self.worker_registry.contains_model(model_id) {
            RealtimePlacementError::ModelNotFound {
                model: requested_model.to_owned(),
            }
        } else {
            RealtimePlacementError::NoEligibleWorker {
                model: requested_model.to_owned(),
                reason: "no gRPC worker satisfies requested native realtime capabilities, \
                         protocol version, or operation"
                    .to_owned(),
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn unavailable_or_shed(
        &self,
        requested_model: &str,
        model_id: &str,
        native_workers: &[Arc<dyn Worker>],
        caller_excluded: Option<&[String]>,
        may_be_overloaded: bool,
    ) -> RealtimePlacementError {
        if may_be_overloaded && self.worker_registry.overload_shed_enabled() {
            let eligible: Vec<Arc<dyn Worker>> = native_workers
                .iter()
                .filter(|w| {
                    caller_excluded
                        .is_none_or(|excluded| !excluded.iter().any(|entry| entry == w.url()))
                })
                .cloned()
                .collect();
            if let Some(shed) = overload::shed_if_all_overloaded(&eligible, model_id, true) {
                return RealtimePlacementError::PolicyRefused(Box::new(shed));
            }
        }
        RealtimePlacementError::WorkersUnavailable {
            model: requested_model.to_owned(),
            retry_after_secs: placement::NO_AVAILABLE_WORKERS_RETRY_AFTER_SECS,
        }
    }

    #[cold]
    #[inline(never)]
    fn outcome_from_stats(
        &self,
        requested_model: &str,
        snapshot: &ModelWorkerSnapshot,
        model_id: &str,
        caller_excluded: &[String],
        stats: NativePoolStats,
        may_be_overloaded: bool,
    ) -> Result<PoolAction, RealtimePlacementError> {
        let native_workers = snapshot
            .routing()
            .native_realtime_view(model_id)
            .map_or(&[][..], NativeRealtimeView::workers);
        if stats.eligible_total == 0 {
            return Err(self.missing_native_worker_error(requested_model, model_id, snapshot));
        }
        if stats.eligible_available == 0 {
            return Err(self.unavailable_or_shed(
                requested_model,
                model_id,
                native_workers,
                None,
                may_be_overloaded,
            ));
        }
        if stats.eligible_caller_unexcluded == 0 {
            return Err(RealtimePlacementError::AllEligibleExcluded {
                model: requested_model.to_owned(),
                retry_after_secs: 1,
            });
        }
        if stats.eligible_available_unexcluded == 0 {
            return Err(self.unavailable_or_shed(
                requested_model,
                model_id,
                native_workers,
                Some(caller_excluded),
                may_be_overloaded,
            ));
        }
        if stats.eligible_unexcluded_with_room == 0 {
            Ok(PoolAction::WaitForSlot)
        } else {
            Ok(PoolAction::ClearAndContinue)
        }
    }

    #[cold]
    #[inline(never)]
    fn probe_approved_full_listeners(
        &self,
        snapshot: &ModelWorkerSnapshot,
        model_id: &str,
        filter: RealtimeRouteFilter,
        caller_excluded: &[String],
        local: &LocalExclusions,
    ) -> PoolAction {
        if local.listeners.is_empty() {
            return PoolAction::Proceed;
        }
        let routing = snapshot.routing();
        let Some(view) = routing.native_realtime_view(model_id) else {
            return PoolAction::Proceed;
        };
        let fast_filter = is_default_native_filter(filter) && view.all_support(filter.operation);
        let mut probed_due = false;
        let mut saw_probe_in_progress = false;
        if fast_filter {
            if let (Some(summary), Some(index)) = (view.summary_arc(), view.member_index()) {
                'retry: for _ in 0..4 {
                    let Some((snap, snap_seq)) = summary.try_snapshot_with_sequence() else {
                        continue;
                    };
                    let untracked = snap.has_untracked_indeterminate();
                    let due = snap.has_due_breaker_probe();
                    let indeterminate = untracked || due;
                    let mut excl_by_base: Option<HashMap<&str, usize>> =
                        (!caller_excluded.is_empty() || !local.urls.is_empty()).then(HashMap::new);
                    if let Some(by_base) = excl_by_base.as_mut() {
                        let total_excl = caller_excluded.len().saturating_add(local.urls.len());
                        let mut seen_excl: Option<HashSet<&str>> =
                            (total_excl > 8).then(|| HashSet::with_capacity(total_excl));
                        let mut prior: Vec<&str> = Vec::new();
                        for url in caller_excluded.iter().chain(local.urls.iter()) {
                            let duplicate = if let Some(seen) = seen_excl.as_mut() {
                                !seen.insert(url.as_str())
                            } else if prior.contains(&url.as_str()) {
                                true
                            } else {
                                prior.push(url.as_str());
                                false
                            };
                            if duplicate {
                                continue;
                            }
                            if let Some(worker) = index
                                .worker_by_url_fingerprint(view.workers(), url_fingerprint(url))
                                .filter(|w| w.url() == url.as_str())
                            {
                                let base = worker.base_url();
                                if !local.listener_set.contains(base) {
                                    continue;
                                }
                                let avail = if indeterminate {
                                    worker.runtime_state().is_some_and(|rt| {
                                        rt.published_routing() == PublishedRouting::Available
                                    })
                                } else {
                                    worker.is_available()
                                };
                                if avail {
                                    *by_base.entry(base).or_default() += 1;
                                }
                            }
                        }
                        if !summary.sequence_unchanged(snap_seq) {
                            continue;
                        }
                    }
                    let mut saw_full_available = false;
                    let mut saw_due_with_room = false;
                    for base in &local.listeners {
                        let Some(max) = view.listener_max_sessions(base) else {
                            continue;
                        };
                        let Some(listener_summary) = view.listener_summary(base) else {
                            break 'retry;
                        };
                        let Some(lsnap) = listener_summary.try_snapshot() else {
                            continue 'retry;
                        };
                        let excl_avail = excl_by_base
                            .as_ref()
                            .and_then(|m| m.get(base.as_str()).copied())
                            .unwrap_or(0);
                        let has_room = self.tracker.has_room_by_base(base, max);
                        if lsnap.count(PublishedRouting::Available) > excl_avail {
                            if !summary.sequence_unchanged(snap_seq) {
                                continue 'retry;
                            }
                            if has_room {
                                return PoolAction::ClearAndContinue;
                            }
                            saw_full_available = true;
                        } else if lsnap.has_due_breaker_probe() && has_room {
                            saw_due_with_room = true;
                        }
                    }
                    if !summary.sequence_unchanged(snap_seq) {
                        continue;
                    }
                    if saw_full_available && !untracked && (!saw_due_with_room || probed_due) {
                        return PoolAction::WaitForSlot;
                    }
                    if due && !probed_due && (!saw_full_available || saw_due_with_room) {
                        probed_due = true;
                        match summary.probe_due_breakers(MAX_SYNC_BREAKER_PROBES) {
                            BreakerProbeOutcome::Drained | BreakerProbeOutcome::NoneDue => {
                                continue 'retry;
                            }
                            BreakerProbeOutcome::InProgress => {
                                saw_probe_in_progress = true;
                                if !untracked {
                                    if !summary.sequence_unchanged(snap_seq) {
                                        continue 'retry;
                                    }
                                    return PoolAction::WaitForSlot;
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                    if saw_full_available && !untracked {
                        return PoolAction::WaitForSlot;
                    }
                    if !untracked && due && summary.is_breaker_probe_in_progress() {
                        return PoolAction::WaitForSlot;
                    }
                    if indeterminate {
                        break;
                    }
                    return PoolAction::Proceed;
                }
            }
        }
        let caller_set: Option<HashSet<&str>> = (caller_excluded.len() > 8)
            .then(|| caller_excluded.iter().map(String::as_str).collect());
        let scan_approved = |workers: &[Arc<dyn Worker>]| -> Option<PoolAction> {
            let mut saw_full = false;
            for worker in workers {
                let base = worker.base_url();
                if !local.listener_set.contains(base) {
                    continue;
                }
                let max_sessions = if fast_filter {
                    view.listener_max_sessions(base)
                        .or_else(|| {
                            worker
                                .native_realtime_capabilities()
                                .map(|c| c.max_sessions)
                        })
                        .filter(|&max| max > 0)
                } else {
                    resolve_native_realtime_eligibility(worker.as_ref(), model_id, filter)
                        .map(|(caps, _)| caps.max_sessions)
                };
                let Some(max_sessions) = max_sessions else {
                    continue;
                };
                let url = worker.url();
                let excluded_url = local.url_set.contains(url)
                    || match caller_set.as_ref() {
                        Some(seen) => seen.contains(url),
                        None => caller_excluded.iter().any(|entry| entry == url),
                    };
                if excluded_url || !worker.is_available() {
                    continue;
                }
                if self.tracker.has_room_by_base(base, max_sessions) {
                    return Some(PoolAction::ClearAndContinue);
                }
                saw_full = true;
            }
            saw_full.then_some(PoolAction::WaitForSlot)
        };
        let mut found_wait = match scan_approved(view.workers()) {
            Some(PoolAction::ClearAndContinue) => return PoolAction::ClearAndContinue,
            Some(PoolAction::WaitForSlot) => true,
            _ => false,
        };
        if !probed_due {
            if let Some(summary) = view.summary_arc() {
                let mut transitioned = Vec::new();
                let outcome = summary
                    .probe_due_breakers_reporting(MAX_SYNC_BREAKER_PROBES, &mut transitioned);
                if !transitioned.is_empty() {
                    match scan_approved(&transitioned) {
                        Some(PoolAction::ClearAndContinue) => return PoolAction::ClearAndContinue,
                        Some(PoolAction::WaitForSlot) => found_wait = true,
                        _ => {}
                    }
                }
                if matches!(outcome, BreakerProbeOutcome::InProgress) {
                    saw_probe_in_progress = true;
                }
            }
        }
        if found_wait
            || saw_probe_in_progress
            || view
                .summary()
                .is_some_and(PoolRoutingSummary::is_breaker_probe_in_progress)
        {
            PoolAction::WaitForSlot
        } else {
            PoolAction::Proceed
        }
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "cold-path pool classifier inspecting snapshot, filter, and exclusion state"
    )]
    fn classify_native_pool_outcome(
        &self,
        requested_model: &str,
        snapshot: &ModelWorkerSnapshot,
        model_id: &str,
        filter: RealtimeRouteFilter,
        caller_excluded: &[String],
        local: &mut LocalExclusions,
        after_miss: bool,
    ) -> Result<PoolAction, RealtimePlacementError> {
        let routing = snapshot.routing();
        let Some(view) = routing.native_realtime_view(model_id) else {
            return Err(self.missing_native_worker_error(requested_model, model_id, snapshot));
        };
        let eligible_total = view.worker_count();
        if eligible_total == 0 {
            return Err(self.missing_native_worker_error(requested_model, model_id, snapshot));
        }
        let native_workers = view.workers();
        let has_engine = self.policy_registry.engine().is_some();
        let fast_filter = is_default_native_filter(filter);
        let allow_vetoed_slow = !after_miss && has_engine;
        let mut last_summary_snap = None;
        let mut probed_due = false;
        let mut saw_probe_in_progress = false;
        let mut revalidated_fast = false;
        let mut cached_slow = None;
        let stats = 'classify: loop {
            if fast_filter {
                if let (Some(summary), Some(index), Some(cap)) = (
                    view.summary_arc(),
                    view.member_index(),
                    self.tracker.lookup_model_capacity(model_id, routing),
                ) {
                    let agg_id = Arc::as_ptr(&cap.agg) as usize;
                    'retry: for _ in 0..4 {
                        let Some((snap, snap_seq)) = summary.try_snapshot_with_sequence() else {
                            continue;
                        };
                        last_summary_snap = Some(snap);
                        let untracked = snap.has_untracked_indeterminate();
                        let due = snap.has_due_breaker_probe();
                        let indeterminate = untracked || due;
                        let eligible_available = snap.count(PublishedRouting::Available);
                        let eligible_overloaded = snap.count(PublishedRouting::Overloaded);
                        let eligible_stalled = snap.stalled();
                        let may_be_overloaded = eligible_overloaded > 0;
                        let allow_vetoed = !after_miss && has_engine;
                        let allow_overloaded = allow_vetoed && may_be_overloaded;
                        let allow_stalled = allow_vetoed && eligible_stalled > 0;
                        if eligible_available == 0 && !allow_overloaded && !allow_stalled {
                            if due && !probed_due {
                                probed_due = true;
                                match summary.probe_due_breakers(MAX_SYNC_BREAKER_PROBES) {
                                    BreakerProbeOutcome::Drained | BreakerProbeOutcome::NoneDue => {
                                        continue 'retry;
                                    }
                                    BreakerProbeOutcome::InProgress => {
                                        saw_probe_in_progress = true;
                                        if !untracked {
                                            if !summary.sequence_unchanged(snap_seq) {
                                                continue 'retry;
                                            }
                                            return Ok(PoolAction::WaitForSlot);
                                        }
                                        break;
                                    }
                                    _ => break,
                                }
                            }
                            if !untracked && due && summary.is_breaker_probe_in_progress() {
                                return Ok(PoolAction::WaitForSlot);
                            }
                            if indeterminate {
                                break;
                            }
                            return Err(self.unavailable_or_shed(
                                requested_model,
                                model_id,
                                native_workers,
                                None,
                                may_be_overloaded,
                            ));
                        }
                        let need_gated = !(eligible_available == 0
                            && (allow_overloaded || allow_stalled)
                            && local.is_empty());
                        let gated = if need_gated {
                            let Some(gated) = cap.agg.try_read_with_sequence() else {
                                continue;
                            };
                            Some(gated)
                        } else {
                            None
                        };
                        #[cfg(test)]
                        tests::after_classify_snapshot();
                        let mut caller_excl_eligible = 0usize;
                        let mut caller_excl_available = 0usize;
                        let mut caller_excl_avail_on_full = 0usize;
                        let mut caller_excl_overloaded = 0usize;
                        let mut caller_excl_over_on_full = 0usize;
                        let mut caller_excl_stalled = 0usize;
                        let mut caller_excl_stalled_on_full = 0usize;
                        let mut seen_caller: Option<HashSet<&str>> = (caller_excluded.len() > 8)
                            .then(|| HashSet::with_capacity(caller_excluded.len()));
                        let mut caller_by_base: Option<HashMap<&str, (usize, usize, usize)>> =
                            (!local.listeners.is_empty() && !caller_excluded.is_empty())
                                .then(HashMap::new);
                        for (at, url) in caller_excluded.iter().enumerate() {
                            let duplicate = if let Some(seen) = seen_caller.as_mut() {
                                !seen.insert(url.as_str())
                            } else {
                                caller_excluded[..at].iter().any(|prev| prev == url)
                            };
                            if duplicate {
                                continue;
                            }
                            if let Some(worker) = index
                                .worker_by_url_fingerprint(native_workers, url_fingerprint(url))
                                .filter(|w| w.url() == url.as_str())
                            {
                                caller_excl_eligible += 1;
                                let base = worker.base_url();
                                let avail = if indeterminate {
                                    worker.runtime_state().is_some_and(|rt| {
                                        rt.published_routing() == PublishedRouting::Available
                                    })
                                } else {
                                    worker.is_available()
                                };
                                if avail {
                                    caller_excl_available += 1;
                                    if need_gated
                                        && view
                                            .listener_summary(base)
                                            .is_some_and(|s| s.is_gated_by(&cap.agg))
                                    {
                                        caller_excl_avail_on_full += 1;
                                    }
                                    if let Some(by_base) = caller_by_base.as_mut() {
                                        by_base.entry(base).or_default().0 += 1;
                                    }
                                } else if may_be_overloaded && worker.is_published_overloaded() {
                                    caller_excl_overloaded += 1;
                                    if need_gated
                                        && view
                                            .listener_summary(base)
                                            .is_some_and(|s| s.is_gated_by(&cap.agg))
                                    {
                                        caller_excl_over_on_full += 1;
                                    }
                                    if let Some(by_base) = caller_by_base.as_mut() {
                                        by_base.entry(base).or_default().1 += 1;
                                    }
                                } else if eligible_stalled > 0 && worker.is_published_stalled() {
                                    caller_excl_stalled += 1;
                                    if need_gated
                                        && view
                                            .listener_summary(base)
                                            .is_some_and(|s| s.is_gated_by(&cap.agg))
                                    {
                                        caller_excl_stalled_on_full += 1;
                                    }
                                    if let Some(by_base) = caller_by_base.as_mut() {
                                        by_base.entry(base).or_default().2 += 1;
                                    }
                                }
                            }
                        }
                        if caller_excl_eligible >= eligible_total {
                            return Err(RealtimePlacementError::AllEligibleExcluded {
                                model: requested_model.to_owned(),
                                retry_after_secs: 1,
                            });
                        }
                        if !summary.sequence_unchanged(snap_seq)
                            || gated
                                .as_ref()
                                .is_some_and(|g| !cap.agg.sequence_unchanged(g.seq))
                        {
                            continue;
                        }
                        let avail_unexcluded =
                            eligible_available.saturating_sub(caller_excl_available);
                        let over_unexcluded =
                            eligible_overloaded.saturating_sub(caller_excl_overloaded);
                        let stalled_unexcluded =
                            eligible_stalled.saturating_sub(caller_excl_stalled);
                        let has_vetoed_unexcluded = (allow_overloaded && over_unexcluded > 0)
                            || (allow_stalled && stalled_unexcluded > 0);
                        if avail_unexcluded == 0 && !has_vetoed_unexcluded {
                            if due && !probed_due {
                                probed_due = true;
                                match summary.probe_due_breakers(MAX_SYNC_BREAKER_PROBES) {
                                    BreakerProbeOutcome::Drained | BreakerProbeOutcome::NoneDue => {
                                        continue 'retry;
                                    }
                                    BreakerProbeOutcome::InProgress => {
                                        saw_probe_in_progress = true;
                                        if !untracked {
                                            if !summary.sequence_unchanged(snap_seq) {
                                                continue 'retry;
                                            }
                                            return Ok(PoolAction::WaitForSlot);
                                        }
                                        break;
                                    }
                                    _ => break,
                                }
                            }
                            if !untracked && due && summary.is_breaker_probe_in_progress() {
                                return Ok(PoolAction::WaitForSlot);
                            }
                            if indeterminate {
                                break;
                            }
                            return Err(self.unavailable_or_shed(
                                requested_model,
                                model_id,
                                native_workers,
                                Some(caller_excluded),
                                may_be_overloaded,
                            ));
                        }
                        // Let Grand Central evaluate vetoed-only pools before parking so configured
                        // overload refusals or liveness lifts survive stale caller exclusions.
                        if avail_unexcluded == 0 && has_vetoed_unexcluded && local.is_empty() {
                            return Ok(PoolAction::Proceed);
                        }
                        let Some(gated) = gated else {
                            return Ok(PoolAction::Proceed);
                        };
                        let state_key = (agg_id, gated.release_seq, snap_seq, allow_vetoed);
                        let incremental = local.checked_state == Some(state_key);
                        let start = if incremental {
                            local.checked_listener_count
                        } else {
                            0
                        };
                        let mut next_ungated = Vec::new();
                        let mut extra_avail_full = 0usize;
                        let mut extra_over_full = 0usize;
                        let mut extra_stalled_full = 0usize;
                        let prior_ungated: &[String] = if incremental {
                            &local.ungated_listeners
                        } else {
                            &[]
                        };
                        for base in prior_ungated
                            .iter()
                            .chain(local.listeners.get(start..).unwrap_or_default())
                        {
                            let Some(max) = view.listener_max_sessions(base) else {
                                continue;
                            };
                            let Some(listener_summary) = view.listener_summary(base) else {
                                break 'retry;
                            };
                            let (excl_avail, excl_over, excl_stalled) = caller_by_base
                                .as_ref()
                                .and_then(|by_base| by_base.get(base.as_str()).copied())
                                .unwrap_or((0, 0, 0));
                            if self.tracker.has_room_by_base(base, max) {
                                let Some(lsnap) = listener_summary.try_snapshot() else {
                                    continue 'retry;
                                };
                                if !summary.sequence_unchanged(snap_seq) {
                                    continue 'retry;
                                }
                                if lsnap.count(PublishedRouting::Available) > excl_avail
                                    || (allow_overloaded
                                        && lsnap.count(PublishedRouting::Overloaded) > excl_over)
                                    || (allow_stalled && lsnap.stalled() > excl_stalled)
                                {
                                    return Ok(PoolAction::ClearAndContinue);
                                }
                            } else if !listener_summary.is_gated_by(&cap.agg) {
                                let Some(lsnap) = listener_summary.try_snapshot() else {
                                    continue 'retry;
                                };
                                extra_avail_full += lsnap
                                    .count(PublishedRouting::Available)
                                    .saturating_sub(excl_avail);
                                if may_be_overloaded {
                                    extra_over_full += lsnap
                                        .count(PublishedRouting::Overloaded)
                                        .saturating_sub(excl_over);
                                }
                                if eligible_stalled > 0 {
                                    extra_stalled_full +=
                                        lsnap.stalled().saturating_sub(excl_stalled);
                                }
                                next_ungated.push(base.clone());
                            }
                        }
                        for url in &local.urls {
                            let skipped_by_caller = seen_caller.as_ref().map_or_else(
                                || caller_excluded.iter().any(|entry| entry == url),
                                |seen| seen.contains(url.as_str()),
                            );
                            if skipped_by_caller {
                                continue;
                            }
                            if let Some(worker) = index
                                .worker_by_url_fingerprint(native_workers, url_fingerprint(url))
                                .filter(|w| w.url() == url.as_str())
                            {
                                let base = worker.base_url();
                                let avail = if indeterminate {
                                    worker.runtime_state().is_some_and(|rt| {
                                        rt.published_routing() == PublishedRouting::Available
                                    })
                                } else {
                                    worker.is_available()
                                };
                                let over =
                                    !avail && allow_overloaded && worker.is_published_overloaded();
                                let stalled = !avail
                                    && !over
                                    && allow_stalled
                                    && worker.is_published_stalled();
                                if (avail || over || stalled) && !local.listener_set.contains(base)
                                {
                                    if !summary.sequence_unchanged(snap_seq) {
                                        continue 'retry;
                                    }
                                    if view
                                        .listener_max_sessions(base)
                                        .is_some_and(|max| self.tracker.has_room_by_base(base, max))
                                    {
                                        return Ok(PoolAction::ClearAndContinue);
                                    }
                                    if view
                                        .listener_summary(base)
                                        .is_some_and(|s| !s.is_gated_by(&cap.agg))
                                    {
                                        if avail {
                                            extra_avail_full += 1;
                                        } else if over {
                                            extra_over_full += 1;
                                        } else {
                                            extra_stalled_full += 1;
                                        }
                                    }
                                }
                            }
                        }
                        if !summary.sequence_unchanged(snap_seq)
                            || !cap.agg.sequence_unchanged(gated.seq)
                        {
                            continue;
                        }
                        // Tracked breaker transitions bump `snap_seq`, so preserve cursor progress
                        // when only tracked due deadlines remain unprobed behind a healthy spare.
                        if !untracked {
                            local.ungated_listeners = next_ungated;
                            local.checked_state = Some(state_key);
                            local.checked_listener_count = local.listeners.len();
                        }
                        let avail_unexcluded_full = gated
                            .available
                            .saturating_sub(caller_excl_avail_on_full)
                            .saturating_add(extra_avail_full);
                        if avail_unexcluded > avail_unexcluded_full {
                            return Ok(PoolAction::Proceed);
                        }
                        let over_unexcluded_full = gated
                            .overloaded
                            .saturating_sub(caller_excl_over_on_full)
                            .saturating_add(extra_over_full);
                        if allow_overloaded && over_unexcluded > over_unexcluded_full {
                            return Ok(PoolAction::Proceed);
                        }
                        let stalled_unexcluded_full = gated
                            .stalled
                            .saturating_sub(caller_excl_stalled_on_full)
                            .saturating_add(extra_stalled_full);
                        if allow_stalled && stalled_unexcluded > stalled_unexcluded_full {
                            return Ok(PoolAction::Proceed);
                        }
                        if due && !probed_due {
                            probed_due = true;
                            match summary.probe_due_breakers(MAX_SYNC_BREAKER_PROBES) {
                                BreakerProbeOutcome::Drained | BreakerProbeOutcome::NoneDue => {
                                    continue 'retry;
                                }
                                BreakerProbeOutcome::InProgress => {
                                    saw_probe_in_progress = true;
                                    if !untracked {
                                        if !summary.sequence_unchanged(snap_seq) {
                                            continue 'retry;
                                        }
                                        return Ok(PoolAction::WaitForSlot);
                                    }
                                    break;
                                }
                                _ => break,
                            }
                        }
                        if !untracked && due && summary.is_breaker_probe_in_progress() {
                            return Ok(PoolAction::WaitForSlot);
                        }
                        if indeterminate {
                            break;
                        }
                        return Ok(PoolAction::WaitForSlot);
                    }
                }
            }
            if let Some(prev) = cached_slow.take() {
                break prev;
            }
            // Fallback only when a non-BasicWorker, untracked stale state, unprobeable breaker,
            // custom filter, or rapid churn occurs; runs at most once per setup call.
            let summary = view.summary_arc();
            let before_seq = summary
                .and_then(|s| s.try_snapshot_with_sequence())
                .map(|(_, seq)| seq);
            let unvalidated = (!fast_filter).then_some(filter);
            let Some(mut stats) = classify_native_pool_slow(
                view,
                model_id,
                unvalidated,
                allow_vetoed_slow,
                caller_excluded,
                local,
                &self.tracker,
            ) else {
                return Ok(PoolAction::Proceed);
            };
            if !probed_due {
                probed_due = true;
                if let Some(summary) = summary {
                    let mut transitioned = Vec::new();
                    let outcome = summary
                        .probe_due_breakers_reporting(MAX_SYNC_BREAKER_PROBES, &mut transitioned);
                    if !transitioned.is_empty() {
                        let Some(delta) = classify_native_workers_slow(
                            &transitioned,
                            view,
                            model_id,
                            unvalidated,
                            allow_vetoed_slow,
                            caller_excluded,
                            local,
                            &self.tracker,
                        ) else {
                            return Ok(PoolAction::Proceed);
                        };
                        stats.merge_routable_max(delta);
                    }
                    let changed_or_unknown =
                        before_seq.is_none_or(|seq| !summary.sequence_unchanged(seq));
                    let retry_fast = match outcome {
                        BreakerProbeOutcome::Drained => true,
                        BreakerProbeOutcome::InProgress => {
                            saw_probe_in_progress = true;
                            changed_or_unknown
                        }
                        BreakerProbeOutcome::NoneDue => changed_or_unknown,
                        _ => false,
                    };
                    if matches!(
                        outcome,
                        BreakerProbeOutcome::Drained | BreakerProbeOutcome::InProgress
                    ) || (matches!(outcome, BreakerProbeOutcome::NoneDue) && changed_or_unknown)
                    {
                        last_summary_snap = None;
                    }
                    if retry_fast && fast_filter && !revalidated_fast {
                        revalidated_fast = true;
                        cached_slow = Some(stats);
                        continue 'classify;
                    }
                }
            } else if fast_filter
                && !revalidated_fast
                && before_seq.is_some_and(|seq| summary.is_some_and(|s| !s.sequence_unchanged(seq)))
            {
                revalidated_fast = true;
                last_summary_snap = None;
                cached_slow = Some(stats);
                continue 'classify;
            }
            break stats;
        };
        let may_be_overloaded = stats.eligible_overloaded > 0
            || last_summary_snap
                .or_else(|| view.summary().and_then(PoolRoutingSummary::try_snapshot))
                .is_none_or(|snap| snap.count(PublishedRouting::Overloaded) > 0);
        let allow_overloaded = allow_vetoed_slow && may_be_overloaded;
        let allow_stalled = allow_vetoed_slow && stats.eligible_stalled > 0;
        let has_vetoed = (allow_overloaded && stats.eligible_overloaded > 0) || allow_stalled;
        if stats.eligible_total == 0 {
            return Err(self.missing_native_worker_error(requested_model, model_id, snapshot));
        }
        if stats.eligible_available == 0 && !has_vetoed {
            if saw_probe_in_progress
                || view
                    .summary()
                    .is_some_and(PoolRoutingSummary::is_breaker_probe_in_progress)
            {
                return Ok(PoolAction::WaitForSlot);
            }
            return Err(self.unavailable_or_shed(
                requested_model,
                model_id,
                native_workers,
                None,
                may_be_overloaded,
            ));
        }
        if stats.eligible_caller_unexcluded == 0 {
            return Err(RealtimePlacementError::AllEligibleExcluded {
                model: requested_model.to_owned(),
                retry_after_secs: 1,
            });
        }
        let has_vetoed_unexcluded = (allow_overloaded && stats.eligible_overloaded_unexcluded > 0)
            || (allow_stalled && stats.eligible_stalled_unexcluded > 0);
        if stats.eligible_available_unexcluded == 0 && !has_vetoed_unexcluded {
            if saw_probe_in_progress
                || view
                    .summary()
                    .is_some_and(PoolRoutingSummary::is_breaker_probe_in_progress)
            {
                return Ok(PoolAction::WaitForSlot);
            }
            return Err(self.unavailable_or_shed(
                requested_model,
                model_id,
                native_workers,
                Some(caller_excluded),
                may_be_overloaded,
            ));
        }
        if stats.eligible_available_unexcluded == 0 && has_vetoed_unexcluded && local.is_empty() {
            return Ok(PoolAction::Proceed);
        }
        if stats.eligible_unexcluded_with_room > 0
            || (allow_overloaded && stats.eligible_overloaded_unexcluded_with_room > 0)
            || (allow_stalled && stats.eligible_stalled_unexcluded_with_room > 0)
        {
            Ok(PoolAction::ClearAndContinue)
        } else {
            Ok(PoolAction::WaitForSlot)
        }
    }

    fn ensure_wait_permit(
        &self,
        model: &str,
        wait_permit: &mut Option<OwnedSemaphorePermit>,
    ) -> Result<(), RealtimePlacementError> {
        if wait_permit.is_none() {
            let permit = self.tracker.try_acquire_wait_permit().ok_or_else(|| {
                RealtimePlacementError::CapacityExhausted {
                    model: model.to_owned(),
                    retry_after_secs: 1,
                }
            })?;
            *wait_permit = Some(permit);
        }
        Ok(())
    }

    async fn wait_for_retry(
        &self,
        model: &str,
        deadline: Option<TokioInstant>,
        wait_permit: &mut Option<OwnedSemaphorePermit>,
        delay: Duration,
    ) -> Result<(), RealtimePlacementError> {
        let Some(deadline) = deadline else {
            return Err(RealtimePlacementError::ControllerUnavailable {
                model: model.to_owned(),
                reason: "controller_transient_unavailable",
                retry_after_secs: 1,
            });
        };
        let remaining = deadline.saturating_duration_since(TokioInstant::now());
        if remaining.is_zero() {
            return Err(RealtimePlacementError::SetupTimeout {
                model: model.to_owned(),
                retry_after_secs: 1,
            });
        }
        self.ensure_wait_permit(model, wait_permit)?;
        tokio::time::sleep(delay.min(remaining)).await;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "parks a setup on per-model slot signal and registry broadcast until deadline"
    )]
    async fn wait_for_slot(
        &self,
        request: &RealtimePlacementRequest<'_>,
        canonical_model: &str,
        routing: &Arc<RoutingSnapshot>,
        seen_gen: u64,
        deadline: Option<TokioInstant>,
        wait_permit: &mut Option<OwnedSemaphorePermit>,
        model_signal: &mut Option<ModelSignalGuard>,
        attached_routing: &mut Option<Weak<RoutingSnapshot>>,
        registry_events: &mut Option<broadcast::Receiver<WorkerEvent>>,
    ) -> Result<WaitOutcome, RealtimePlacementError> {
        let Some(deadline) = deadline else {
            return Err(RealtimePlacementError::CapacityExhausted {
                model: request.model.to_owned(),
                retry_after_secs: 1,
            });
        };
        if TokioInstant::now() >= deadline {
            return Err(RealtimePlacementError::SetupTimeout {
                model: request.model.to_owned(),
                retry_after_secs: 1,
            });
        }
        self.ensure_wait_permit(request.model, wait_permit)?;
        let attach = |signal: &Arc<ModelSlotSignal>,
                      attached: &mut Option<Weak<RoutingSnapshot>>| {
            let same = attached
                .as_ref()
                .is_some_and(|w| std::ptr::eq(w.as_ptr(), Arc::as_ptr(routing)));
            if same {
                return false;
            }
            if let Some(summary) = routing
                .native_realtime_view(canonical_model)
                .and_then(NativeRealtimeView::summary)
            {
                let waker: Arc<dyn AvailableWaker> = Arc::clone(signal) as _;
                if summary.add_available_waker(&waker) {
                    *attached = Some(Arc::downgrade(routing));
                    return true;
                }
            }
            false
        };
        let (Some(signal), Some(events)) = (model_signal.as_ref(), registry_events.as_mut()) else {
            let guard = self.tracker.acquire_model_signal(canonical_model);
            attach(&guard.signal, attached_routing);
            *model_signal = Some(guard);
            *registry_events = Some(self.worker_registry.subscribe_events());
            return Ok(WaitOutcome::Subscribed);
        };
        if attach(&signal.signal, attached_routing) {
            return Ok(WaitOutcome::Subscribed);
        }
        let notified = signal.signal.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if signal.release_gen() != seen_gen {
            return Ok(WaitOutcome::Woke);
        }
        let filter = request.route_filter();
        let wait = async {
            loop {
                tokio::select! {
                    biased;
                    () = notified.as_mut() => return,
                    event = events.recv() => match event {
                        Ok(event) if is_relevant_registry_event(&event, canonical_model, filter) => {
                            return;
                        }
                        Ok(_) => {}
                        Err(RecvError::Lagged(_)) => return,
                        Err(RecvError::Closed) => {
                            notified.await;
                            return;
                        }
                    },
                }
            }
        };
        let probe_at = if let Some(summary) = routing
            .native_realtime_view(canonical_model)
            .and_then(NativeRealtimeView::summary)
        {
            let mut snap = None;
            for _ in 0..4 {
                if let Some(read) = summary.try_snapshot() {
                    snap = Some(read);
                    break;
                }
            }
            let Some(snap) = snap else {
                return Ok(WaitOutcome::Woke);
            };
            match snap.breaker_probe_status() {
                BreakerProbe::None => None,
                BreakerProbe::In(wait) => TokioInstant::now()
                    .checked_add(wait)
                    .filter(|&at| at < deadline),
                _ if summary.is_breaker_probe_in_progress() => TokioInstant::now()
                    .checked_add(Duration::from_millis(5))
                    .filter(|&at| at < deadline),
                _ => return Ok(WaitOutcome::Woke),
            }
        } else {
            None
        };
        let wake_at = probe_at.unwrap_or(deadline);
        match tokio::time::timeout_at(wake_at, wait).await {
            Ok(()) => Ok(WaitOutcome::Woke),
            Err(_) if probe_at.is_some() && TokioInstant::now() < deadline => Ok(WaitOutcome::Woke),
            Err(_) => Err(RealtimePlacementError::SetupTimeout {
                model: request.model.to_owned(),
                retry_after_secs: 1,
            }),
        }
    }

    async fn wait_for_turn(
        &self,
        model: &str,
        deadline: Option<TokioInstant>,
        wait_permit: &mut Option<OwnedSemaphorePermit>,
        hold: placement::RequestHold,
    ) -> Result<placement::RequestHold, RealtimePlacementError> {
        let Some(turn) = placement::turn(hold, &self.policy_registry) else {
            return Err(RealtimePlacementError::ControllerUnavailable {
                model: model.to_owned(),
                reason: "hold_missing_turn",
                retry_after_secs: 1,
            });
        };
        let Some(deadline) = deadline else {
            drop(turn);
            return Err(RealtimePlacementError::CapacityExhausted {
                model: model.to_owned(),
                retry_after_secs: 1,
            });
        };
        if TokioInstant::now() >= deadline {
            drop(turn);
            return Err(RealtimePlacementError::SetupTimeout {
                model: model.to_owned(),
                retry_after_secs: 1,
            });
        }
        self.ensure_wait_permit(model, wait_permit)?;
        match tokio::time::timeout_at(deadline, turn).await {
            Ok(Ok(next_hold)) => Ok(next_hold),
            Ok(Err(response)) => Err(map_turn_refusal(model, response)),
            Err(_) => Err(RealtimePlacementError::SetupTimeout {
                model: model.to_owned(),
                retry_after_secs: 1,
            }),
        }
    }

    fn place_native_classic(
        &self,
        model_id: &str,
        filter: RealtimeRouteFilter,
        pool_workers: &[Arc<dyn Worker>],
        caller_excluded: &[String],
        local: &LocalExclusions,
    ) -> NativeStep {
        struct Candidate<'a> {
            load: usize,
            worker: &'a Arc<dyn Worker>,
            caps: &'a NativeRealtimeCapabilities,
            dp_rank: Option<u32>,
        }

        let len = pool_workers.len();
        if len == 0 {
            return NativeStep::ClassicEmpty(NativePoolStats::default());
        }
        let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % len;
        let mut best: Option<Candidate<'_>> = None;
        let mut stats = NativePoolStats::default();
        for offset in 0..len {
            let worker = &pool_workers[(start + offset) % len];
            let Some((caps, dp_rank)) =
                resolve_native_realtime_eligibility(worker.as_ref(), model_id, filter)
            else {
                continue;
            };
            stats.eligible_total += 1;
            let url = worker.url();
            let caller_skipped = caller_excluded.iter().any(|entry| entry == url);
            if !caller_skipped {
                stats.eligible_caller_unexcluded += 1;
            }
            if !worker.is_available() {
                continue;
            }
            stats.eligible_available += 1;
            if caller_skipped {
                continue;
            }
            stats.eligible_available_unexcluded += 1;
            if !self.tracker.has_room(worker.as_ref(), caps.max_sessions) {
                continue;
            }
            stats.eligible_unexcluded_with_room += 1;
            let base = worker.base_url();
            if local.contains(base, url) {
                continue;
            }
            let load = worker.load();
            if best.as_ref().is_none_or(|b| load < b.load) {
                best = Some(Candidate {
                    load,
                    worker,
                    caps,
                    dp_rank,
                });
            }
        }
        let Some(best) = best else {
            return NativeStep::ClassicEmpty(stats);
        };
        let Some(slot) = self
            .tracker
            .try_reserve_pending(best.worker.as_ref(), best.caps.max_sessions)
        else {
            return NativeStep::RetryExcludingListener(best.worker.base_url().to_owned());
        };
        let load_guard = WorkerLoadGuard::with_key(Arc::clone(best.worker), None);
        NativeStep::Placed(Box::new(RealtimePlacement {
            transport: RealtimeTransportKind::NativeGrpc,
            canonical_model: model_id.to_owned(),
            worker: Arc::clone(best.worker),
            capabilities: Some(best.caps.clone()),
            dp_rank: best.dp_rank,
            lease: RealtimeLeaseGuard::new_pending(
                model_id.to_owned(),
                slot,
                load_guard,
                None,
                None,
                None,
                best.dp_rank,
            ),
        }))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates embedded Grand Central engine placement, filter, and hold state"
    )]
    async fn place_native_embedded(
        &self,
        engine: &'static smg_grand_central::engine::InProcess,
        request: &RealtimePlacementRequest<'_>,
        snapshot: &ModelWorkerSnapshot,
        model_id: &str,
        filter: RealtimeRouteFilter,
        local: &mut LocalExclusions,
        deadline: Option<TokioInstant>,
        hold: &mut placement::RequestHold,
        wait_permit: &mut Option<OwnedSemaphorePermit>,
        asked_again: bool,
    ) -> Result<NativeStep, RealtimePlacementError> {
        let pool = RoutingPool::GrpcPipelineRegular;
        let routing_arc = snapshot.routing_arc();
        let native_view = routing_arc.native_realtime_view(model_id);
        // Use the pre-filtered native Realtime `PublishedList` (avoiding an opaque `admits`
        // closure and keeping mixed-pool `pool.draw` bounded) whenever the view covers the filter.
        let use_indexed_demand = is_default_native_filter(filter)
            && snapshot.lent_native_realtime(model_id).is_some()
            && native_view.is_some_and(|view| view.all_support(filter.operation));
        if use_indexed_demand {
            local.ensure_exact_ids(routing_arc, pool, request.exclude_workers);
            local.ensure_engine_ids(routing_arc, pool, native_view);
        } else {
            local.ensure_rank_ids(routing_arc, pool);
        }
        let local = &*local;
        let (tried_ids, tried_engines, native_demand) = if use_indexed_demand {
            (
                local.cached_exact_ids.as_slice(),
                local.cached_engine_ids.as_slice(),
                true,
            )
        } else {
            (local.cached_rank_ids.as_slice(), &[][..], false)
        };
        let caller_set: Option<HashSet<&str>> = (!use_indexed_demand
            && request.exclude_workers.len() > 8)
            .then(|| request.exclude_workers.iter().map(String::as_str).collect());
        let candidate_filter = |worker: &dyn Worker| {
            !is_excluded(worker, request.exclude_workers, caller_set.as_ref(), local)
                && is_native_realtime_eligible(worker, model_id, filter)
        };
        let inputs = PlacementInputs {
            headers: request.headers,
            rid: request.request_id,
            candidate_filter: (!use_indexed_demand).then_some(&candidate_filter as _),
            tried_ids,
            tried_engines,
            hold: Some(hold),
            asked_again: asked_again || !request.exclude_workers.is_empty(),
            ..PlacementInputs::default()
        };
        let callers = self.policy_registry.callers();
        let stated = || callers.states(placement::Stated::nothing(), request.caller);
        let selected = placement::OwnPlacer(Some(engine))
            .select_native_realtime_uncounted_of(
                &self.policy_registry,
                model_id,
                snapshot,
                pool,
                inputs,
                stated,
                native_demand,
            )
            .ok_or_else(|| RealtimePlacementError::WorkersUnavailable {
                model: request.model.to_owned(),
                retry_after_secs: 1,
            })?;
        if hold.waits() {
            drop(selected);
            let current = std::mem::take(hold);
            *hold = self
                .wait_for_turn(request.model, deadline, wait_permit, current)
                .await?;
            return Ok(NativeStep::Continue);
        }
        match selected {
            Ok(placed) => self.finalize_native_placed(placed, model_id, filter, None),
            Err(miss) => Ok(NativeStep::CheckMiss(miss, true)),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates remote Grand Central ask, fail-closed checks, and bounded hold state"
    )]
    async fn place_native_remote(
        &self,
        request: &RealtimePlacementRequest<'_>,
        snapshot: &ModelWorkerSnapshot,
        model_id: &str,
        filter: RealtimeRouteFilter,
        local: &mut LocalExclusions,
        deadline: Option<TokioInstant>,
        hold: &mut placement::RequestHold,
        wait_permit: &mut Option<OwnedSemaphorePermit>,
        asked_again: &mut bool,
    ) -> Result<NativeStep, RealtimePlacementError> {
        let Some(under) = self.policy_registry.controller() else {
            return Err(RealtimePlacementError::ControllerUnavailable {
                model: request.model.to_owned(),
                reason: "controller_keeper_stopped",
                retry_after_secs: 1,
            });
        };
        let Some(engine) = self.policy_registry.engine() else {
            return Err(RealtimePlacementError::ControllerUnavailable {
                model: request.model.to_owned(),
                reason: "controller_engine_missing",
                retry_after_secs: 1,
            });
        };
        let has_ticket = hold.stated().is_some();
        if !under.link.stands() && !has_ticket {
            return Err(RealtimePlacementError::ControllerUnavailable {
                model: request.model.to_owned(),
                reason: "controller_session_closed",
                retry_after_secs: 1,
            });
        }
        let welcome = under.link.welcome();
        let protocol = welcome.protocol;
        if under.link.stands() && protocol < MIN_DEMANDS_PROTOCOL {
            return Err(RealtimePlacementError::ControllerUnavailable {
                model: request.model.to_owned(),
                reason: "controller_protocol_too_old",
                retry_after_secs: 1,
            });
        }
        if under.link.stands()
            && protocol < LEASE_RESTORE_PROTOCOL
            && !self.warned_protocol_v2.swap(true, Ordering::Relaxed)
        {
            warn!(
                protocol,
                "Grand Central controller speaks protocol {protocol}; native realtime lease \
                 restoration across reconnect requires protocol {LEASE_RESTORE_PROTOCOL}"
            );
        }

        let configured_wait = self.policy_registry.controller_answer_wait();
        let remaining = match deadline {
            Some(deadline) => {
                let left = deadline.saturating_duration_since(TokioInstant::now());
                if left.is_zero() {
                    return Err(RealtimePlacementError::SetupTimeout {
                        model: request.model.to_owned(),
                        retry_after_secs: 1,
                    });
                }
                Some(left)
            }
            None => None,
        };
        let ask_wait = compute_native_ask_wait(configured_wait, remaining);

        #[cfg(test)]
        let omit_demand = self.omit_native_demand.load(Ordering::Relaxed);
        #[cfg(not(test))]
        let omit_demand = false;
        let pool = RoutingPool::GrpcPipelineRegular;
        let compact_engines =
            !omit_demand && (!under.link.stands() || welcome.supports_tried_engines);
        let routing_arc = snapshot.routing_arc();
        local.ensure_exact_ids(routing_arc, pool, request.exclude_workers);
        if compact_engines {
            local.ensure_engine_ids(routing_arc, pool, None);
        } else {
            local.ensure_rank_ids(routing_arc, pool);
        }
        let local = &*local;
        let mut legacy_tried: Vec<WorkerId> = Vec::new();
        let (tried_ids, tried_engines): (&[WorkerId], &[WorkerId]) = if compact_engines {
            (&local.cached_exact_ids, &local.cached_engine_ids)
        } else if local.cached_exact_ids.is_empty() {
            (&local.cached_rank_ids, &[])
        } else if local.cached_rank_ids.is_empty() {
            (&local.cached_exact_ids, &[])
        } else {
            let mut seen: HashSet<WorkerId> = HashSet::new();
            for &id in local
                .cached_rank_ids
                .iter()
                .chain(local.cached_exact_ids.iter())
            {
                push_unique_id(&mut legacy_tried, &mut seen, id);
            }
            (&legacy_tried, &[])
        };
        let exclusion_bytes = tried_ids
            .len()
            .saturating_add(tried_engines.len())
            .saturating_mul(8);
        let min_frame = exclusion_bytes
            .saturating_add(REMOTE_FRAME_ENVELOPE_RESERVE)
            .saturating_add(model_id.len());
        if tried_engines.len() > MAX_TRIED_ENGINES || min_frame > MAX_DECIDE_FRAME_BYTES {
            return Err(RealtimePlacementError::ControllerUnavailable {
                model: request.model.to_owned(),
                reason: "controller_exclusion_frame_limit",
                retry_after_secs: 1,
            });
        }

        let skipped: SyncMutex<SkippedTargets> = SyncMutex::new((Vec::new(), Vec::new()));
        let caller_set: Option<HashSet<&str>> = (request.exclude_workers.len() > 8)
            .then(|| request.exclude_workers.iter().map(String::as_str).collect());
        // Runs only over the controller's bounded (`MAX_TARGETS`) returned targets inside `holds`.
        let candidate_filter = |worker: &dyn Worker| {
            if is_excluded(worker, request.exclude_workers, caller_set.as_ref(), local) {
                let base = worker.base_url();
                if local.listener_set.contains(base) {
                    let mut guard = skipped.lock();
                    if !guard.0.iter().any(|(b, _)| b == base) {
                        guard.0.push((base.to_owned(), worker_id(worker)));
                    }
                }
                return false;
            }
            let Some((caps, _)) = resolve_native_realtime_eligibility(worker, model_id, filter)
            else {
                let mut guard = skipped.lock();
                let url = worker.url();
                if !guard.1.iter().any(|u| u == url) {
                    guard.1.push(url.to_owned());
                }
                return false;
            };
            if !self.tracker.has_room(worker, caps.max_sessions) {
                let mut guard = skipped.lock();
                let base = worker.base_url();
                if !guard.0.iter().any(|(b, _)| b == base) {
                    guard.0.push((base.to_owned(), worker_id(worker)));
                }
                return false;
            }
            true
        };
        let inputs = PlacementInputs {
            headers: request.headers,
            rid: request.request_id,
            candidate_filter: Some(&candidate_filter),
            tried_ids,
            tried_engines,
            hold: Some(hold),
            asked_again: *asked_again || !request.exclude_workers.is_empty(),
            ..PlacementInputs::default()
        };
        let callers = self.policy_registry.callers();
        let stated = || callers.states(placement::Stated::nothing(), request.caller);
        let own = placement::OwnPlacer(Some(engine));
        let placement::Decider::Controller(asking) = own.decider(&self.policy_registry) else {
            return Err(RealtimePlacementError::ControllerUnavailable {
                model: request.model.to_owned(),
                reason: "controller_keeper_stopped",
                retry_after_secs: 1,
            });
        };
        let asking = asking.with_wait(ask_wait);
        let ask = if omit_demand {
            asking.ask_of(model_id, snapshot, pool, None, &inputs, stated())
        } else {
            asking.ask_native_realtime_of(model_id, snapshot, pool, &inputs, stated())
        };
        let asked = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, ask).await.map_err(|_| {
                RealtimePlacementError::SetupTimeout {
                    model: request.model.to_owned(),
                    retry_after_secs: 1,
                }
            })?,
            None => ask.await,
        };

        if let Some(by_host) = asked.by_host() {
            let reason = by_host_reason(
                by_host,
                asked.unavailable(),
                under.link.welcome().supports_tried_engines,
            );
            let retry_delay = match asked.unavailable() {
                Some(DecisionUnavailable::Busy(busy)) if busy.retry_after_micros > 0 => {
                    Duration::from_micros(u64::from(busy.retry_after_micros))
                }
                _ => TRANSIENT_CONTROLLER_RETRY_DELAY,
            };
            if (has_ticket
                && matches!(
                    by_host,
                    ByHost::NoSession | ByHost::Busy | ByHost::Late | ByHost::NoCredit
                ))
                || (asked.has_kept() && deadline.is_some())
            {
                match asking.placer().hold_asked(
                    &self.worker_registry,
                    model_id,
                    pool,
                    &inputs,
                    stated,
                    asked,
                ) {
                    Some(Ok(true)) if hold.waits() => {
                        let current = std::mem::take(hold);
                        *hold = self
                            .wait_for_turn(request.model, deadline, wait_permit, current)
                            .await?;
                        return Ok(NativeStep::Continue);
                    }
                    Some(Err((miss, is_endpoint_exhaustion))) => {
                        return Ok(NativeStep::CheckMiss(miss, is_endpoint_exhaustion));
                    }
                    _ => {}
                }
                return Err(RealtimePlacementError::ControllerUnavailable {
                    model: request.model.to_owned(),
                    reason,
                    retry_after_secs: 1,
                });
            }
            drop(asked);
            return match by_host {
                ByHost::Busy | ByHost::Late | ByHost::NoCredit | ByHost::InFlight
                    if deadline.is_some() =>
                {
                    Ok(NativeStep::RetryAfter(retry_delay))
                }
                _ => Err(RealtimePlacementError::ControllerUnavailable {
                    model: request.model.to_owned(),
                    reason,
                    retry_after_secs: 1,
                }),
            };
        }

        let answered_session = asked.session();
        let outcome = asking
            .placer()
            .select_single_uncounted_saying(
                &self.worker_registry,
                &self.policy_registry,
                model_id,
                pool,
                inputs,
                stated,
                asked,
            )
            .ok_or_else(|| RealtimePlacementError::ControllerUnavailable {
                model: request.model.to_owned(),
                reason: "controller_engine_missing",
                retry_after_secs: 1,
            })?;

        let selected = match outcome {
            Ok(selected) => selected,
            Err(why) => {
                *hold = placement::RequestHold::default();
                *asked_again = true;
                return match why {
                    GivenUp::PastDeadline => Ok(NativeStep::PastDeadline),
                    GivenUp::NoTargetHeld => {
                        let (full_targets, ineligible_urls) = skipped.into_inner();
                        Ok(NativeStep::NoTargetHeld {
                            full_targets,
                            ineligible_urls,
                        })
                    }
                    _ => Err(RealtimePlacementError::ControllerUnavailable {
                        model: request.model.to_owned(),
                        reason: "controller_pick_given_up",
                        retry_after_secs: 1,
                    }),
                };
            }
        };

        if hold.waits() {
            drop(selected);
            let current = std::mem::take(hold);
            *hold = self
                .wait_for_turn(request.model, deadline, wait_permit, current)
                .await?;
            return Ok(NativeStep::Continue);
        }

        match selected {
            Ok(placed) => self.finalize_native_placed(
                placed,
                model_id,
                filter,
                Some((under, answered_session)),
            ),
            Err((miss, is_endpoint_exhaustion)) => {
                Ok(NativeStep::CheckMiss(miss, is_endpoint_exhaustion))
            }
        }
    }

    fn finalize_native_placed(
        &self,
        placed: placement::Placed,
        model_id: &str,
        filter: RealtimeRouteFilter,
        controller: Option<(Arc<UnderController>, Option<u64>)>,
    ) -> Result<NativeStep, RealtimePlacementError> {
        let worker = Arc::clone(placed.worker());
        let Some((caps, resolved_rank)) =
            resolve_native_realtime_eligibility(worker.as_ref(), model_id, filter)
        else {
            drop(placed);
            return Err(RealtimePlacementError::NoEligibleWorker {
                model: model_id.to_owned(),
                reason: "selected worker failed local native realtime eligibility check".to_owned(),
            });
        };
        let dp_rank = resolved_rank;
        let caps = caps.clone();
        let Some(slot) = self
            .tracker
            .try_reserve_pending(worker.as_ref(), caps.max_sessions)
        else {
            let base_url = worker.base_url().to_owned();
            drop(placed);
            return Ok(NativeStep::RetryExcludingListener(base_url));
        };
        let (controller, answered_session) = match controller {
            Some((under, session)) => (Some(under), session),
            None => (None, None),
        };
        let ahead = placed.ahead(None);
        Ok(NativeStep::Placed(Box::new(RealtimePlacement {
            transport: RealtimeTransportKind::NativeGrpc,
            canonical_model: model_id.to_owned(),
            worker,
            capabilities: Some(caps),
            dp_rank,
            lease: RealtimeLeaseGuard::new_pending(
                model_id.to_owned(),
                slot,
                ahead,
                Some(placed),
                controller,
                answered_session,
                dp_rank,
            ),
        })))
    }

    #[cold]
    #[inline(never)]
    fn classify_native_miss(&self, model_id: &str, miss: SingleMiss) -> MissVerdict {
        let pool = placement::candidates(
            &self.worker_registry,
            model_id,
            RoutingPool::GrpcPipelineRegular,
            None,
        );
        let shedding = self.worker_registry.overload_shed_enabled();
        placement::classify_miss(miss, pool.as_slice(), pool.summary(), model_id, shedding)
    }
}

fn map_native_verdict(
    requested_model: &str,
    model_id: &str,
    verdict: MissVerdict,
) -> (RealtimePlacementError, bool) {
    match verdict {
        MissVerdict::AllOverloaded(block) => (
            RealtimePlacementError::PolicyRefused(Box::new(overload::selection_shed_with(
                model_id,
                block.as_ref(),
            ))),
            false,
        ),
        MissVerdict::Other(PlacementFailure::NoCandidates) => (
            RealtimePlacementError::ModelNotFound {
                model: requested_model.to_owned(),
            },
            true,
        ),
        MissVerdict::Other(
            PlacementFailure::AllOverloaded(response)
            | PlacementFailure::NoPlanBound(response)
            | PlacementFailure::DecisionFailed(response)
            | PlacementFailure::Refused(response),
        ) => (
            RealtimePlacementError::PolicyRefused(Box::new(response)),
            false,
        ),
        MissVerdict::Other(failure) => {
            let check_pool = matches!(
                failure,
                PlacementFailure::ShedUnder("admits" | "healthy" | "not-tried")
                    | PlacementFailure::Unavailable
            );
            (
                RealtimePlacementError::WorkersUnavailable {
                    model: requested_model.to_owned(),
                    retry_after_secs: placement::NO_AVAILABLE_WORKERS_RETRY_AFTER_SECS,
                },
                check_pool,
            )
        }
    }
}

#[async_trait]
impl RealtimePlacer for GatewayRealtimePlacer {
    async fn place(
        &self,
        request: &RealtimePlacementRequest<'_>,
    ) -> Result<RealtimePlacement, RealtimePlacementError> {
        match request.transport {
            RealtimeTransportKind::NativeGrpc => self.place_native_grpc(request).await,
            RealtimeTransportKind::HttpRelay => {
                let mut hold = placement::RequestHold::default();
                let caller = || request.caller;
                let deadline = setup_deadline(request.setup_timeout);
                let mut wait_permit = None;
                loop {
                    let placed = self
                        .place_http_once(request.model, request.headers, caller, &hold, deadline)
                        .await
                        .map_err(|()| RealtimePlacementError::SetupTimeout {
                            model: request.model.to_owned(),
                            retry_after_secs: 1,
                        })?;
                    if hold.waits() {
                        drop(placed);
                        let current = std::mem::take(&mut hold);
                        hold = self
                            .wait_for_turn(request.model, deadline, &mut wait_permit, current)
                            .await?;
                        continue;
                    }
                    if let Some(placed) = placed {
                        let placed = placed.map_err(|resp| {
                            RealtimePlacementError::PolicyRefused(Box::new(resp))
                        })?;
                        let canonical = self
                            .worker_registry
                            .resolve_model_alias(request.model)
                            .map_or_else(|| request.model.to_owned(), |s| s.to_string());
                        let worker = Arc::clone(placed.worker());
                        return Ok(RealtimePlacement {
                            transport: RealtimeTransportKind::HttpRelay,
                            canonical_model: canonical.clone(),
                            worker,
                            capabilities: None,
                            dp_rank: None,
                            lease: RealtimeLeaseGuard::new_http(canonical, Some(placed)),
                        });
                    }
                    break;
                }
                let worker = WorkerSelector::new(&self.worker_registry)
                    .select_worker(&SelectWorkerRequest {
                        model_id: request.model,
                        worker_type: Some(WorkerType::Regular),
                        connection_mode: Some(ConnectionMode::Http),
                        require_realtime_capable: true,
                        ..Default::default()
                    })
                    .await
                    .map_err(|resp| RealtimePlacementError::PolicyRefused(Box::new(resp)))?;
                let canonical = self
                    .worker_registry
                    .resolve_model_alias(request.model)
                    .map_or_else(|| request.model.to_owned(), |s| s.to_string());
                Ok(RealtimePlacement {
                    transport: RealtimeTransportKind::HttpRelay,
                    canonical_model: canonical.clone(),
                    worker,
                    capabilities: None,
                    dp_rank: None,
                    lease: RealtimeLeaseGuard::new_http(canonical, None),
                })
            }
        }
    }
}

type SkippedTargets = (Vec<(String, WorkerId)>, Vec<String>);

enum NativeStep {
    Placed(Box<RealtimePlacement>),
    RetryExcludingListener(String),
    RetryAfter(Duration),
    PastDeadline,
    ClassicEmpty(NativePoolStats),
    NoTargetHeld {
        full_targets: Vec<(String, WorkerId)>,
        ineligible_urls: Vec<String>,
    },
    CheckMiss(SingleMiss, bool),
    WaitForSlot,
    Continue,
}

enum PoolAction {
    Proceed,
    ClearAndContinue,
    WaitForSlot,
}

enum WaitOutcome {
    Subscribed,
    Woke,
}

#[derive(Clone, Copy, Debug, Default)]
struct NativePoolStats {
    eligible_total: usize,
    eligible_available: usize,
    eligible_overloaded: usize,
    eligible_stalled: usize,
    eligible_caller_unexcluded: usize,
    eligible_available_unexcluded: usize,
    eligible_overloaded_unexcluded: usize,
    eligible_stalled_unexcluded: usize,
    eligible_unexcluded_with_room: usize,
    eligible_overloaded_unexcluded_with_room: usize,
    eligible_stalled_unexcluded_with_room: usize,
}

fn setup_deadline(setup_timeout: Duration) -> Option<TokioInstant> {
    (!setup_timeout.is_zero()).then(|| {
        let now = TokioInstant::now();
        now.checked_add(setup_timeout)
            .unwrap_or_else(|| now + FAR_FUTURE_TIMEOUT)
    })
}

fn compute_native_ask_wait(configured: Duration, remaining: Option<Duration>) -> Duration {
    match remaining {
        Some(remaining) if remaining.is_zero() => Duration::ZERO,
        Some(remaining) => remaining
            .min(configured)
            .min(NATIVE_CONTROLLER_ASK_WAIT)
            .max(Duration::from_nanos(1)),
        None => configured
            .min(NATIVE_CONTROLLER_ASK_WAIT)
            .max(Duration::from_millis(1)),
    }
}

impl NativePoolStats {
    fn merge_routable_max(&mut self, other: Self) {
        self.eligible_available = self.eligible_available.max(other.eligible_available);
        self.eligible_available_unexcluded = self
            .eligible_available_unexcluded
            .max(other.eligible_available_unexcluded);
        self.eligible_overloaded = self.eligible_overloaded.max(other.eligible_overloaded);
        self.eligible_overloaded_unexcluded = self
            .eligible_overloaded_unexcluded
            .max(other.eligible_overloaded_unexcluded);
        self.eligible_stalled = self.eligible_stalled.max(other.eligible_stalled);
        self.eligible_stalled_unexcluded = self
            .eligible_stalled_unexcluded
            .max(other.eligible_stalled_unexcluded);
        self.eligible_unexcluded_with_room = self
            .eligible_unexcluded_with_room
            .max(other.eligible_unexcluded_with_room);
        self.eligible_overloaded_unexcluded_with_room = self
            .eligible_overloaded_unexcluded_with_room
            .max(other.eligible_overloaded_unexcluded_with_room);
        self.eligible_stalled_unexcluded_with_room = self
            .eligible_stalled_unexcluded_with_room
            .max(other.eligible_stalled_unexcluded_with_room);
    }
}

#[cfg(test)]
thread_local! {
    static SLOW_POOL_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Returns `None` immediately upon finding a routable, unexcluded worker with room.
#[cold]
#[inline(never)]
fn classify_native_pool_slow(
    view: NativeRealtimeView<'_>,
    model_id: &str,
    unvalidated_filter: Option<RealtimeRouteFilter>,
    allow_vetoed: bool,
    caller_excluded: &[String],
    local: &LocalExclusions,
    tracker: &RealtimeAdmissionTracker,
) -> Option<NativePoolStats> {
    #[cfg(test)]
    SLOW_POOL_SCANS.with(|count| count.set(count.get() + 1));
    classify_native_workers_slow(
        view.workers(),
        view,
        model_id,
        unvalidated_filter,
        allow_vetoed,
        caller_excluded,
        local,
        tracker,
    )
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared fallback classifier over either the whole view or the bounded probed subset"
)]
fn classify_native_workers_slow(
    workers: &[Arc<dyn Worker>],
    view: NativeRealtimeView<'_>,
    model_id: &str,
    unvalidated_filter: Option<RealtimeRouteFilter>,
    allow_vetoed: bool,
    caller_excluded: &[String],
    local: &LocalExclusions,
    tracker: &RealtimeAdmissionTracker,
) -> Option<NativePoolStats> {
    let mut stats = NativePoolStats::default();
    let mut last_full_base: Option<&str> = None;
    let caller_set: Option<HashSet<&str>> =
        (caller_excluded.len() > 8).then(|| caller_excluded.iter().map(String::as_str).collect());
    for worker in workers {
        let base = worker.base_url();
        let max_sessions = match unvalidated_filter {
            Some(filter) => {
                let Some((caps, _)) =
                    resolve_native_realtime_eligibility(worker.as_ref(), model_id, filter)
                else {
                    continue;
                };
                caps.max_sessions
            }
            None => {
                let Some(max) = view
                    .listener_max_sessions(base)
                    .or_else(|| {
                        worker
                            .native_realtime_capabilities()
                            .map(|c| c.max_sessions)
                    })
                    .filter(|&max| max > 0)
                else {
                    continue;
                };
                max
            }
        };
        stats.eligible_total += 1;
        let url = worker.url();
        let caller_skipped = match caller_set.as_ref() {
            Some(seen) => seen.contains(url),
            None => caller_excluded.iter().any(|entry| entry == url),
        };
        if !caller_skipped {
            stats.eligible_caller_unexcluded += 1;
        }
        let avail = worker.is_available();
        let over = !avail && allow_vetoed && worker.is_published_overloaded();
        let stalled = !avail && !over && allow_vetoed && worker.is_published_stalled();
        if !avail && !over && !stalled {
            continue;
        }
        if avail {
            stats.eligible_available += 1;
            if !caller_skipped {
                stats.eligible_available_unexcluded += 1;
            }
        } else if over {
            stats.eligible_overloaded += 1;
            if !caller_skipped {
                stats.eligible_overloaded_unexcluded += 1;
            }
        } else {
            stats.eligible_stalled += 1;
            if !caller_skipped {
                stats.eligible_stalled_unexcluded += 1;
            }
        }
        if caller_skipped || last_full_base == Some(base) {
            continue;
        }
        if tracker.has_room(worker.as_ref(), max_sessions) {
            if !local.contains(base, url) {
                return None;
            }
            if avail {
                stats.eligible_unexcluded_with_room += 1;
            } else if over {
                stats.eligible_overloaded_unexcluded_with_room += 1;
            } else {
                stats.eligible_stalled_unexcluded_with_room += 1;
            }
        } else {
            last_full_base = Some(base);
        }
    }
    Some(stats)
}

fn is_default_native_filter(filter: RealtimeRouteFilter) -> bool {
    filter.transport == RealtimeTransportKind::NativeGrpc
        && filter.protocol_version == REALTIME_PROTOCOL_VERSION
        && filter
            .operation
            .is_none_or(|op| matches!(op, RealtimeOperation::Transcription))
}

fn is_excluded(
    worker: &dyn Worker,
    caller_excluded: &[String],
    caller_set: Option<&HashSet<&str>>,
    local: &LocalExclusions,
) -> bool {
    let url = worker.url();
    local.contains(worker.base_url(), url)
        || match caller_set {
            Some(seen) => seen.contains(url),
            None => caller_excluded.iter().any(|entry| entry == url),
        }
}

fn by_host_reason(
    by_host: ByHost,
    unavailable: Option<&DecisionUnavailable>,
    supports_tried_engines: bool,
) -> &'static str {
    if matches!(
        unavailable,
        Some(DecisionUnavailable::Unsent(ClientError::TooLarge(_)))
    ) {
        return "controller_exclusion_frame_limit";
    }
    if matches!(
        unavailable,
        Some(DecisionUnavailable::Unsent(ClientError::OutOfRange(
            "tried_engines"
        )))
    ) {
        return if supports_tried_engines {
            "controller_exclusion_frame_limit"
        } else {
            "controller_exclusion_unsupported"
        };
    }
    match by_host {
        ByHost::NoSession => "controller_session_closed",
        ByHost::Late => "controller_answer_late",
        ByHost::Busy => "controller_busy",
        ByHost::NoCredit => "controller_no_credit",
        ByHost::InFlight => "controller_request_in_flight",
        ByHost::Unsent => "controller_protocol_unsupported",
        ByHost::NotAsked => "controller_ask_skipped",
        ByHost::PastDeadline => "controller_lease_expired",
        ByHost::NoTargetHeld => "controller_returned_ineligible_targets",
        _ => "controller_unavailable",
    }
}

fn map_turn_refusal(model: &str, response: Response) -> RealtimePlacementError {
    let retry_after_secs = response_retry_after_secs(&response).unwrap_or(1);
    match error::extract_error_code_from_response(&response) {
        placement::HOLD_TIMEOUT_CODE => RealtimePlacementError::SetupTimeout {
            model: model.to_owned(),
            retry_after_secs,
        },
        placement::HOLD_FULL_CODE => RealtimePlacementError::CapacityExhausted {
            model: model.to_owned(),
            retry_after_secs,
        },
        _ => RealtimePlacementError::PolicyRefused(Box::new(response)),
    }
}

fn is_relevant_registry_event(
    event: &WorkerEvent,
    canonical_model: &str,
    filter: RealtimeRouteFilter,
) -> bool {
    match event {
        WorkerEvent::Registered { worker, .. }
        | WorkerEvent::Removed { worker, .. }
        | WorkerEvent::StatusChanged { worker, .. } => {
            is_native_realtime_eligible(worker.as_ref(), canonical_model, filter)
        }
        WorkerEvent::Replaced { old, new, .. } => {
            is_native_realtime_eligible(new.as_ref(), canonical_model, filter)
                || is_native_realtime_eligible(old.as_ref(), canonical_model, filter)
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/realtime_placement/tests.rs"]
mod tests;

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
#[path = "../../../tests/unit/routers/common/realtime_placement/remote.rs"]
mod remote;
