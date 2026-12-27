//! Shared transport-neutral placement and single-session lease gating for Realtime sessions.
//!
//! One opened session holds one placement, one worker handle, one DP rank, and one Grand Central
//! lease until close, with no controller query per frame, segment, or turn.

use std::{
    fmt,
    pin::Pin,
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
use dashmap::DashMap;
use parking_lot::Mutex as SyncMutex;
use smg_external_router::worker::ExternalWorker;
use smg_grpc_client::{BoxedTraceInjector, RealtimeClient};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerLoadGuard, WorkerType},
    realtime::{
        NativeRealtimeCapabilities, RealtimeOperation, RealtimeTransportKind,
        REALTIME_PROTOCOL_VERSION,
    },
    registry::event::WorkerEvent,
};
use tokio::{
    sync::{
        broadcast::{self, error::RecvError},
        futures::Notified,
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
            placement::{
                self, ByHost, DecisionUnavailable, GivenUp, MissVerdict, PlacementFailure,
                PlacementInputs, RefusalSite, SingleMiss,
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
    pub dp_rank: Option<u32>,
}

impl RealtimeRouteFilter {
    /// Filter for legacy HTTP/WebRTC/WebSocket relay workers (`realtime=true`).
    #[must_use]
    pub const fn http_relay() -> Self {
        Self {
            transport: RealtimeTransportKind::HttpRelay,
            operation: None,
            protocol_version: 0,
            dp_rank: None,
        }
    }

    /// Filter for native gRPC Realtime workers supporting `operation` on the current wire version.
    #[must_use]
    pub const fn native_grpc(operation: RealtimeOperation) -> Self {
        Self {
            transport: RealtimeTransportKind::NativeGrpc,
            operation: Some(operation),
            protocol_version: REALTIME_PROTOCOL_VERSION,
            dp_rank: None,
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
    pub dp_rank: Option<u32>,
    pub headers: Option<&'a HeaderMap>,
    pub caller: Option<&'a TenantRequestMeta>,
    /// Exact worker URLs (including `@rank`) rejected pre-open; sibling ranks stay eligible.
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
            dp_rank: None,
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
            dp_rank: None,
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
            dp_rank: self.dp_rank,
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
    filter: &RealtimeRouteFilter,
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
    let resolved_rank = match (worker.dp_rank(), filter.dp_rank) {
        (Some(wr), Some(rr)) => {
            let wr = u32::try_from(wr).ok()?;
            (wr == rr && caps.supports_dp_rank(wr)).then_some(Some(wr))?
        }
        (Some(wr), None) => {
            let wr = u32::try_from(wr).ok()?;
            caps.supports_dp_rank(wr).then_some(Some(wr))?
        }
        (None, Some(rr)) => caps.supports_dp_rank(rr).then_some(Some(rr))?,
        (None, None) => {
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
    filter: &RealtimeRouteFilter,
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

/// Shared listener-scoped counter (`max_sessions` spans sibling DP ranks on one `base_url`).
struct WorkerSlotEntry {
    base_url: Box<str>,
    /// Low 32 bits = `pending`, high 32 bits = `live`, updated atomically together.
    slots: AtomicU64,
    processing: AtomicUsize,
    has_waiter_models: AtomicBool,
    waiter_models: SyncMutex<Vec<Weak<ModelWaiterEntry>>>,
}

impl WorkerSlotEntry {
    fn new(base_url: Box<str>) -> Self {
        Self {
            base_url,
            slots: AtomicU64::new(0),
            processing: AtomicUsize::new(0),
            has_waiter_models: AtomicBool::new(false),
            waiter_models: SyncMutex::new(Vec::new()),
        }
    }

    fn attach_waiter_model(&self, model: &Arc<ModelWaiterEntry>) -> bool {
        let weak = Arc::downgrade(model);
        let mut list = self.waiter_models.lock();
        let mut already = false;
        list.retain(|existing| {
            if existing.strong_count() == 0 {
                return false;
            }
            if Weak::ptr_eq(existing, &weak) {
                already = true;
            }
            true
        });
        if !already {
            list.push(weak);
            self.has_waiter_models.store(true, Ordering::Release);
            drop(list);
            fence(Ordering::SeqCst);
        }
        !already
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

    fn try_reserve_pending(&self, max_sessions: u32) -> bool {
        self.slots
            .try_update(Ordering::AcqRel, Ordering::Acquire, |word| {
                let (pending, live) = unpack_slots(word);
                if pending.checked_add(live).is_none_or(|t| t >= max_sessions) {
                    return None;
                }
                Some(pack_slots(pending + 1, live))
            })
            .is_ok()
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

struct ModelWaiterEntry {
    model: Box<str>,
    notify: Notify,
    waiters: AtomicUsize,
}

struct ModelWaiterHandle {
    tracker: Arc<RealtimeAdmissionTracker>,
    entry: Arc<ModelWaiterEntry>,
}

impl Drop for ModelWaiterHandle {
    fn drop(&mut self) {
        if self.entry.waiters.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.tracker
                .model_waiters
                .remove_if(self.entry.model.as_ref(), |_, current| {
                    Arc::ptr_eq(current, &self.entry)
                        && current.waiters.load(Ordering::Acquire) == 0
                });
        }
    }
}

struct RealtimeAdmissionTracker {
    entries: DashMap<Box<str>, Arc<WorkerSlotEntry>>,
    model_waiters: DashMap<Box<str>, Arc<ModelWaiterEntry>>,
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
    fn new(max_waiting: usize) -> Self {
        Self {
            entries: DashMap::new(),
            model_waiters: DashMap::new(),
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

    fn has_room(&self, worker: &dyn Worker, max_sessions: u32) -> bool {
        self.worker_counts(worker).reserved() < max_sessions as usize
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
        canonical_model: &str,
    ) -> Option<SlotReservation> {
        let base_url = worker.base_url();
        let reserved = if let Some(existing) = self.entries.get(base_url) {
            // Shard read lock blocks `remove_if` while `slots` transitions from 0 -> 1.
            existing
                .try_reserve_pending(max_sessions)
                .then(|| Arc::clone(existing.value()))
        } else {
            let slot = self
                .entries
                .entry(Box::from(base_url))
                .or_insert_with(|| Arc::new(WorkerSlotEntry::new(Box::from(base_url))));
            let entry = Arc::clone(slot.value());
            let ok = slot.try_reserve_pending(max_sessions);
            // Shard guard is dropped before pruning to avoid re-entering the same shard.
            drop(slot);
            if ok {
                Some(entry)
            } else {
                self.prune_if_empty(&entry);
                None
            }
        };
        let entry = reserved?;
        self.total_pending.fetch_add(1, Ordering::AcqRel);
        Some(SlotReservation {
            tracker: Arc::clone(self),
            entry,
            model: Box::from(canonical_model),
            state: SlotState::Pending,
        })
    }

    fn prune_if_empty(&self, entry: &Arc<WorkerSlotEntry>) {
        if entry.is_empty() {
            self.entries
                .remove_if(entry.base_url.as_ref(), |_, current| {
                    Arc::ptr_eq(current, entry) && current.is_empty()
                });
        }
    }

    fn register_model_waiter(self: &Arc<Self>, canonical_model: &str) -> ModelWaiterHandle {
        let entry = if let Some(existing) = self.model_waiters.get(canonical_model) {
            existing.waiters.fetch_add(1, Ordering::AcqRel);
            Arc::clone(existing.value())
        } else {
            let slot = self
                .model_waiters
                .entry(Box::from(canonical_model))
                .or_insert_with(|| {
                    Arc::new(ModelWaiterEntry {
                        model: Box::from(canonical_model),
                        notify: Notify::new(),
                        waiters: AtomicUsize::new(0),
                    })
                });
            slot.waiters.fetch_add(1, Ordering::AcqRel);
            Arc::clone(slot.value())
        };
        ModelWaiterHandle {
            tracker: Arc::clone(self),
            entry,
        }
    }

    fn notify_model(&self, canonical_model: &str) {
        let entry = self
            .model_waiters
            .get(canonical_model)
            .map(|e| Arc::clone(e.value()));
        if let Some(entry) = entry {
            entry.notify.notify_waiters();
        }
    }

    fn attach_listener_waiters(
        &self,
        native_workers: &[Arc<dyn Worker>],
        model_id: &str,
        filter: &RealtimeRouteFilter,
        caller_excluded: &[String],
        handle: &ModelWaiterHandle,
    ) -> bool {
        let mut recheck = false;
        let mut last_base: Option<&str> = None;
        for worker in native_workers {
            let url = worker.url();
            if !worker.is_available()
                || caller_excluded.iter().any(|entry| entry == url)
                || resolve_native_realtime_eligibility(worker.as_ref(), model_id, filter).is_none()
            {
                continue;
            }
            let base = worker.base_url();
            if last_base == Some(base) {
                continue;
            }
            last_base = Some(base);
            let entry = self.entries.get(base).map(|e| Arc::clone(e.value()));
            match entry {
                Some(entry) => {
                    if entry.attach_waiter_model(&handle.entry) {
                        recheck = true;
                    }
                }
                None => recheck = true,
            }
        }
        recheck
    }

    fn notify_release(&self, entry: &WorkerSlotEntry, canonical_model: &str) {
        self.notify_model(canonical_model);
        fence(Ordering::SeqCst);
        if !entry.has_waiter_models.load(Ordering::Acquire) {
            return;
        }
        let extras: Vec<Arc<ModelWaiterEntry>> = {
            let mut list = entry.waiter_models.lock();
            let mut live = Vec::new();
            list.retain(|weak| {
                let Some(arc) = weak.upgrade() else {
                    return false;
                };
                if arc.model.as_ref() != canonical_model {
                    live.push(arc);
                }
                true
            });
            if list.is_empty() {
                entry.has_waiter_models.store(false, Ordering::SeqCst);
            }
            live
        };
        for target in extras {
            target.notify.notify_waiters();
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
    model: Box<str>,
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

    fn release_inner(&mut self) {
        match std::mem::replace(&mut self.state, SlotState::Released) {
            SlotState::Pending => {
                if self.entry.release_pending() {
                    self.tracker.total_pending.fetch_sub(1, Ordering::AcqRel);
                    self.tracker.prune_if_empty(&self.entry);
                    self.tracker.notify_release(&self.entry, &self.model);
                }
            }
            SlotState::Live => {
                if self.entry.release_live() {
                    self.tracker.total_live.fetch_sub(1, Ordering::AcqRel);
                    self.tracker.prune_if_empty(&self.entry);
                    self.tracker.notify_release(&self.entry, &self.model);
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
                        let sent = placed.sent(ahead);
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

    /// Accumulate session token usage onto the dispatched or live Grand Central end handle.
    pub fn add_tokens(&self, tokens_in: u32, tokens_out: u32, tokens_cached: u32) {
        if !matches!(
            self.phase,
            RealtimeLeasePhase::Dispatched | RealtimeLeasePhase::Live
        ) {
            return;
        }
        let Some(guard) = &self.load_guard else {
            return;
        };
        let end = placement::RequestEnd::of(guard);
        if end.is_empty() {
            return;
        }
        if tokens_in != 0 || tokens_out != 0 {
            end.add_tokens(tokens_in, tokens_out);
        }
        if tokens_cached != 0 {
            end.add_cached_tokens(tokens_cached);
        }
    }

    /// Report an optional terminal `(status, answered)` outcome once, then release the lease.
    pub fn finish_with(mut self, outcome: Option<(u16, bool)>) {
        if let (Some((status, answered)), Some(guard)) = (outcome, &self.load_guard) {
            if matches!(
                self.phase,
                RealtimeLeasePhase::Dispatched | RealtimeLeasePhase::Live
            ) {
                placement::RequestEnd::of(guard).report(status, || answered);
            }
        }
        self.release_inner();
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

/// Shared gateway placement engine and per-worker slot tracker for Realtime sessions.
#[derive(Debug)]
pub struct GatewayRealtimePlacer {
    worker_registry: Arc<WorkerRegistry>,
    policy_registry: Arc<PolicyRegistry>,
    tracker: Arc<RealtimeAdmissionTracker>,
    rr_cursor: AtomicUsize,
    warned_protocol_v2: AtomicBool,
    #[cfg(test)]
    omit_native_demand: AtomicBool,
}

impl GatewayRealtimePlacer {
    /// Create a placer backed by `worker_registry` and `policy_registry`.
    #[must_use]
    pub fn new(worker_registry: Arc<WorkerRegistry>, policy_registry: Arc<PolicyRegistry>) -> Self {
        Self {
            worker_registry,
            policy_registry,
            tracker: Arc::new(RealtimeAdmissionTracker::new(DEFAULT_MAX_WAITING_SETUPS)),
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
        self.tracker = Arc::new(RealtimeAdmissionTracker::new(max_waiting));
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
                .place_http_once(model_id, headers, &caller, &hold)
                .await;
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
    ) -> Option<Result<placement::Placed, Response>> {
        let own = placement::OwnPlacer(self.policy_registry.engine());
        own.0?;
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
                let ask = asking.ask_realtime(workers, model_id, pool, &inputs, stated());
                let answer = Some(ask.await);
                asking.placer().select_single_uncounted(
                    workers, policies, model_id, pool, inputs, stated, answer,
                )
            }
        }?;
        if hold.waits() {
            return Some(Err(placement::decision_failed(model_id)));
        }
        Some(selected.map_err(|miss| self.http_refusal(model_id, miss)))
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

    async fn place_native_grpc(
        &self,
        request: &RealtimePlacementRequest<'_>,
    ) -> Result<RealtimePlacement, RealtimePlacementError> {
        let canonical = self.worker_registry.resolve_model_alias(request.model);
        let model_id = canonical.as_deref().unwrap_or(request.model);
        let filter = request.route_filter();
        let deadline = setup_deadline(request.setup_timeout);

        let mut wait_permit: Option<OwnedSemaphorePermit> = None;
        let mut registry_events: Option<broadcast::Receiver<WorkerEvent>> = None;
        let mut model_waiter: Option<ModelWaiterHandle> = None;
        let mut local_excluded_listeners: Vec<String> = Vec::new();
        let mut hold = placement::RequestHold::default();
        let mut given_up_attempts: usize = 0;
        let mut asked_again = false;
        let mut recheck_cold = false;

        loop {
            let slot_notify = model_waiter.as_ref().map(|h| Arc::clone(&h.entry));
            let notified = slot_notify.as_ref().map(|entry| entry.notify.notified());
            tokio::pin!(notified);
            if let Some(n) = notified.as_mut().as_pin_mut() {
                n.enable();
            }

            let snapshot = self.worker_registry.get_routing_snapshot(model_id);
            let routing = snapshot.routing();
            if !routing.has_native_realtime_matching(
                filter.operation,
                filter.protocol_version,
                filter.dp_rank,
            ) {
                return Err(self.missing_native_worker_error(request.model, model_id, &snapshot));
            }
            if !request.exclude_workers.is_empty()
                && request.exclude_workers.len() >= routing.native_realtime_worker_count()
            {
                recheck_cold = true;
            }

            let precheck = if recheck_cold {
                recheck_cold = false;
                match self.classify_native_pool_outcome(
                    request.model,
                    &snapshot,
                    model_id,
                    &filter,
                    request.exclude_workers,
                    &local_excluded_listeners,
                )? {
                    PoolAction::Proceed => None,
                    PoolAction::ClearAndContinue => {
                        local_excluded_listeners.clear();
                        Some(NativeStep::Continue)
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
                    model_id,
                    &filter,
                    &local_excluded_listeners,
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
                    model_id,
                    &filter,
                    &local_excluded_listeners,
                    deadline,
                    &mut hold,
                    &mut wait_permit,
                    asked_again,
                )
                .await?
            } else {
                self.place_native_classic(
                    model_id,
                    &filter,
                    routing.native_realtime_workers(),
                    request.exclude_workers,
                    &local_excluded_listeners,
                )
            };

            let mut should_wait = false;
            match step {
                NativeStep::Placed(placement) => return Ok(*placement),
                NativeStep::RetryExcludingListener(base_url) => {
                    asked_again = true;
                    if !local_excluded_listeners.contains(&base_url) {
                        local_excluded_listeners.push(base_url);
                    }
                    if local_excluded_listeners.len() >= routing.native_realtime_listener_count() {
                        recheck_cold = true;
                    }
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
                NativeStep::NoCandidate => match self.classify_native_pool_outcome(
                    request.model,
                    &snapshot,
                    model_id,
                    &filter,
                    request.exclude_workers,
                    &local_excluded_listeners,
                )? {
                    PoolAction::Proceed => {}
                    PoolAction::ClearAndContinue => local_excluded_listeners.clear(),
                    PoolAction::WaitForSlot => should_wait = true,
                },
                NativeStep::NoTargetHeld => {
                    let fresh = self.worker_registry.get_routing_snapshot(model_id);
                    match self.classify_native_pool_outcome(
                        request.model,
                        &fresh,
                        model_id,
                        &filter,
                        request.exclude_workers,
                        &local_excluded_listeners,
                    )? {
                        PoolAction::Proceed => {
                            if given_up_attempts < MAX_GIVEN_UP_RETRIES && deadline.is_some() {
                                given_up_attempts += 1;
                            } else {
                                return Err(RealtimePlacementError::ControllerUnavailable {
                                    model: request.model.to_owned(),
                                    reason: "controller_returned_ineligible_targets",
                                    retry_after_secs: 1,
                                });
                            }
                        }
                        PoolAction::ClearAndContinue => local_excluded_listeners.clear(),
                        PoolAction::WaitForSlot => should_wait = true,
                    }
                }
                NativeStep::CheckMiss(miss) => {
                    let (err, check_pool) = self.map_native_miss(request.model, model_id, miss);
                    if !check_pool {
                        return Err(err);
                    }
                    match self.classify_native_pool_outcome(
                        request.model,
                        &snapshot,
                        model_id,
                        &filter,
                        request.exclude_workers,
                        &local_excluded_listeners,
                    )? {
                        PoolAction::Proceed => return Err(err),
                        PoolAction::ClearAndContinue => local_excluded_listeners.clear(),
                        PoolAction::WaitForSlot => should_wait = true,
                    }
                }
                NativeStep::WaitForSlot => should_wait = true,
                NativeStep::Continue => {}
            }

            if should_wait {
                local_excluded_listeners.clear();
                if self.subscribe_before_wait(
                    request.model,
                    model_id,
                    &filter,
                    routing.native_realtime_workers(),
                    request.exclude_workers,
                    deadline,
                    &mut wait_permit,
                    &mut registry_events,
                    &mut model_waiter,
                )? {
                    recheck_cold = true;
                    continue;
                }
                self.wait_for_slot(
                    request,
                    model_id,
                    deadline,
                    &mut wait_permit,
                    notified.as_pin_mut(),
                    registry_events.as_mut(),
                )
                .await?;
                recheck_cold = true;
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
                         protocol version, operation, or DP rank"
                    .to_owned(),
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn classify_native_pool_outcome(
        &self,
        requested_model: &str,
        snapshot: &ModelWorkerSnapshot,
        model_id: &str,
        filter: &RealtimeRouteFilter,
        caller_excluded: &[String],
        local_excluded_listeners: &[String],
    ) -> Result<PoolAction, RealtimePlacementError> {
        let native_workers = snapshot.routing().native_realtime_workers();
        let Some(stats) = classify_native_pool(
            native_workers,
            model_id,
            filter,
            caller_excluded,
            local_excluded_listeners,
            &self.tracker,
        ) else {
            return Ok(PoolAction::Proceed);
        };
        if stats.eligible_total == 0 {
            return Err(self.missing_native_worker_error(requested_model, model_id, snapshot));
        }
        if stats.eligible_available == 0 {
            if self.worker_registry.overload_shed_enabled() {
                let eligible: Vec<Arc<dyn Worker>> = native_workers
                    .iter()
                    .filter(|w| is_native_realtime_eligible(w.as_ref(), model_id, filter))
                    .cloned()
                    .collect();
                if let Some(shed) = overload::shed_if_all_overloaded(&eligible, model_id, true) {
                    return Err(RealtimePlacementError::PolicyRefused(Box::new(shed)));
                }
            }
            return Err(RealtimePlacementError::WorkersUnavailable {
                model: requested_model.to_owned(),
                retry_after_secs: placement::NO_AVAILABLE_WORKERS_RETRY_AFTER_SECS,
            });
        }
        if stats.eligible_caller_unexcluded == 0 {
            return Err(RealtimePlacementError::AllEligibleExcluded {
                model: requested_model.to_owned(),
                retry_after_secs: 1,
            });
        }
        if stats.eligible_unexcluded_with_room == 0 {
            Ok(PoolAction::WaitForSlot)
        } else {
            Ok(PoolAction::ClearAndContinue)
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

    /// Subscribe to registry events and listener/model slot notifications so the caller rechecks.
    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates permit, registry subscription, and listener-scoped waiter attachment"
    )]
    fn subscribe_before_wait(
        &self,
        model: &str,
        canonical_model: &str,
        filter: &RealtimeRouteFilter,
        native_workers: &[Arc<dyn Worker>],
        caller_excluded: &[String],
        deadline: Option<TokioInstant>,
        wait_permit: &mut Option<OwnedSemaphorePermit>,
        registry_events: &mut Option<broadcast::Receiver<WorkerEvent>>,
        model_waiter: &mut Option<ModelWaiterHandle>,
    ) -> Result<bool, RealtimePlacementError> {
        if !deadline.is_some_and(|d| TokioInstant::now() < d) {
            return Ok(false);
        }
        let mut recheck = false;
        if registry_events.is_none() || model_waiter.is_none() {
            self.ensure_wait_permit(model, wait_permit)?;
            if registry_events.is_none() {
                *registry_events = Some(self.worker_registry.subscribe_events());
            }
            if model_waiter.is_none() {
                *model_waiter = Some(self.tracker.register_model_waiter(canonical_model));
            }
            recheck = true;
        }
        if let Some(handle) = model_waiter.as_ref() {
            if self.tracker.attach_listener_waiters(
                native_workers,
                canonical_model,
                filter,
                caller_excluded,
                handle,
            ) {
                recheck = true;
            }
        }
        Ok(recheck)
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

    async fn wait_for_slot(
        &self,
        request: &RealtimePlacementRequest<'_>,
        canonical_model: &str,
        deadline: Option<TokioInstant>,
        wait_permit: &mut Option<OwnedSemaphorePermit>,
        notified: Option<Pin<&mut Notified<'_>>>,
        registry_events: Option<&mut broadcast::Receiver<WorkerEvent>>,
    ) -> Result<(), RealtimePlacementError> {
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
        let Some(mut notified) = notified else {
            return Ok(());
        };
        let filter = request.route_filter();
        let wait = async {
            let Some(events) = registry_events else {
                notified.await;
                return;
            };
            loop {
                tokio::select! {
                    biased;
                    () = notified.as_mut() => return,
                    event = events.recv() => match event {
                        Ok(event) if is_relevant_registry_event(&event, canonical_model, &filter) => {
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
        tokio::time::timeout_at(deadline, wait).await.map_err(|_| {
            RealtimePlacementError::SetupTimeout {
                model: request.model.to_owned(),
                retry_after_secs: 1,
            }
        })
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
        filter: &RealtimeRouteFilter,
        pool_workers: &[Arc<dyn Worker>],
        caller_excluded: &[String],
        local_excluded_listeners: &[String],
    ) -> NativeStep {
        struct Candidate<'a> {
            load: usize,
            worker: &'a Arc<dyn Worker>,
            caps: &'a NativeRealtimeCapabilities,
            dp_rank: Option<u32>,
        }

        let len = pool_workers.len();
        if len == 0 {
            return NativeStep::NoCandidate;
        }
        let start = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % len;
        let mut best: Option<Candidate<'_>> = None;
        for offset in 0..len {
            let worker = &pool_workers[(start + offset) % len];
            if is_excluded(worker.as_ref(), caller_excluded, local_excluded_listeners)
                || !worker.is_available()
            {
                continue;
            }
            let Some((caps, dp_rank)) =
                resolve_native_realtime_eligibility(worker.as_ref(), model_id, filter)
            else {
                continue;
            };
            if !self.tracker.has_room(worker.as_ref(), caps.max_sessions) {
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
            return NativeStep::NoCandidate;
        };
        let Some(slot) = self.tracker.try_reserve_pending(
            best.worker.as_ref(),
            best.caps.max_sessions,
            model_id,
        ) else {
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
        model_id: &str,
        filter: &RealtimeRouteFilter,
        local_excluded_listeners: &[String],
        deadline: Option<TokioInstant>,
        hold: &mut placement::RequestHold,
        wait_permit: &mut Option<OwnedSemaphorePermit>,
        asked_again: bool,
    ) -> Result<NativeStep, RealtimePlacementError> {
        let candidate_filter = |worker: &dyn Worker| {
            !is_excluded(worker, request.exclude_workers, local_excluded_listeners)
                && is_native_realtime_eligible(worker, model_id, filter)
        };
        let inputs = PlacementInputs {
            headers: request.headers,
            rid: request.request_id,
            candidate_filter: Some(&candidate_filter),
            tried: local_excluded_listeners,
            hold: Some(hold),
            asked_again: asked_again || !request.exclude_workers.is_empty(),
            ..PlacementInputs::default()
        };
        let callers = self.policy_registry.callers();
        let stated = || callers.states(placement::Stated::nothing(), request.caller);
        let selected = placement::OwnPlacer(Some(engine))
            .select_single_uncounted(
                &self.worker_registry,
                &self.policy_registry,
                model_id,
                RoutingPool::GrpcPipelineRegular,
                inputs,
                stated,
                None,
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
            Err(miss) => Ok(NativeStep::CheckMiss(miss)),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates remote Grand Central ask, fail-closed checks, and bounded hold state"
    )]
    async fn place_native_remote(
        &self,
        request: &RealtimePlacementRequest<'_>,
        model_id: &str,
        filter: &RealtimeRouteFilter,
        local_excluded_listeners: &[String],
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
        let protocol = under.link.welcome().protocol;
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

        // Runs only over the controller's bounded (`MAX_TARGETS`) returned targets inside `holds`.
        let candidate_filter = |worker: &dyn Worker| {
            !is_excluded(worker, request.exclude_workers, local_excluded_listeners)
                && resolve_native_realtime_eligibility(worker, model_id, filter)
                    .is_some_and(|(caps, _)| self.tracker.has_room(worker, caps.max_sessions))
        };
        let inputs = PlacementInputs {
            headers: request.headers,
            rid: request.request_id,
            candidate_filter: Some(&candidate_filter),
            tried: local_excluded_listeners,
            tried_urls: request.exclude_workers,
            hold: Some(hold),
            asked_again: *asked_again,
            ..PlacementInputs::default()
        };
        let pool = RoutingPool::GrpcPipelineRegular;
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
        #[cfg(test)]
        let omit_demand = self.omit_native_demand.load(Ordering::Relaxed);
        #[cfg(not(test))]
        let omit_demand = false;
        let dp_rank = request.dp_rank.and_then(|r| u16::try_from(r).ok());
        let ask = if omit_demand {
            asking.ask(
                &self.worker_registry,
                model_id,
                pool,
                None,
                &inputs,
                stated(),
            )
        } else {
            asking.ask_native_realtime(
                &self.worker_registry,
                model_id,
                pool,
                dp_rank,
                &inputs,
                stated(),
            )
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
                    Some(Err(miss)) => return Ok(NativeStep::CheckMiss(miss)),
                    _ => {}
                }
                return Err(RealtimePlacementError::ControllerUnavailable {
                    model: request.model.to_owned(),
                    reason: by_host_reason(by_host),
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
                    reason: by_host_reason(by_host),
                    retry_after_secs: 1,
                }),
            };
        }

        let answered_session = asked.session();
        let (selected, given_up) = asking
            .placer()
            .select_single_uncounted_saying(
                &self.worker_registry,
                &self.policy_registry,
                model_id,
                pool,
                inputs,
                stated,
                Some(asked),
            )
            .ok_or_else(|| RealtimePlacementError::ControllerUnavailable {
                model: request.model.to_owned(),
                reason: "controller_engine_missing",
                retry_after_secs: 1,
            })?;

        if let Some(why) = given_up {
            // Never dispatch a local fallback placement generated after giving up a controller pick.
            drop(selected);
            *hold = placement::RequestHold::default();
            *asked_again = true;
            return match why {
                GivenUp::PastDeadline => Ok(NativeStep::PastDeadline),
                GivenUp::NoTargetHeld => Ok(NativeStep::NoTargetHeld),
                _ => Err(RealtimePlacementError::ControllerUnavailable {
                    model: request.model.to_owned(),
                    reason: "controller_pick_given_up",
                    retry_after_secs: 1,
                }),
            };
        }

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
            Err(miss) => Ok(NativeStep::CheckMiss(miss)),
        }
    }

    fn finalize_native_placed(
        &self,
        placed: placement::Placed,
        model_id: &str,
        filter: &RealtimeRouteFilter,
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
        let Some(slot) =
            self.tracker
                .try_reserve_pending(worker.as_ref(), caps.max_sessions, model_id)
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
    fn map_native_miss(
        &self,
        requested_model: &str,
        model_id: &str,
        miss: SingleMiss,
    ) -> (RealtimePlacementError, bool) {
        let pool = placement::candidates(
            &self.worker_registry,
            model_id,
            RoutingPool::GrpcPipelineRegular,
            None,
        );
        let shedding = self.worker_registry.overload_shed_enabled();
        let verdict =
            placement::classify_miss(miss, pool.as_slice(), pool.summary(), model_id, shedding);
        map_native_verdict(requested_model, model_id, verdict)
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
                PlacementFailure::ShedUnder("admits")
                    | PlacementFailure::Unavailable
                    | PlacementFailure::PolicyDeclined(_)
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
                        .place_http_once(request.model, request.headers, caller, &hold)
                        .await;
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

enum NativeStep {
    Placed(Box<RealtimePlacement>),
    RetryExcludingListener(String),
    RetryAfter(Duration),
    PastDeadline,
    NoCandidate,
    NoTargetHeld,
    CheckMiss(SingleMiss),
    WaitForSlot,
    Continue,
}

enum PoolAction {
    Proceed,
    ClearAndContinue,
    WaitForSlot,
}

struct NativePoolStats {
    eligible_total: usize,
    eligible_available: usize,
    eligible_caller_unexcluded: usize,
    eligible_unexcluded_with_room: usize,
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

/// Returns `None` immediately upon finding a ready, unexcluded worker with room.
#[cold]
#[inline(never)]
fn classify_native_pool(
    native_workers: &[Arc<dyn Worker>],
    model_id: &str,
    filter: &RealtimeRouteFilter,
    caller_excluded: &[String],
    local_excluded_listeners: &[String],
    tracker: &RealtimeAdmissionTracker,
) -> Option<NativePoolStats> {
    let mut stats = NativePoolStats {
        eligible_total: 0,
        eligible_available: 0,
        eligible_caller_unexcluded: 0,
        eligible_unexcluded_with_room: 0,
    };
    let mut last_full_base: Option<&str> = None;
    for worker in native_workers {
        let Some((caps, _)) =
            resolve_native_realtime_eligibility(worker.as_ref(), model_id, filter)
        else {
            continue;
        };
        stats.eligible_total += 1;
        if !worker.is_available() {
            continue;
        }
        stats.eligible_available += 1;
        let url = worker.url();
        if caller_excluded.iter().any(|entry| entry == url) {
            continue;
        }
        stats.eligible_caller_unexcluded += 1;
        let base = worker.base_url();
        if last_full_base == Some(base) {
            continue;
        }
        if tracker.has_room(worker.as_ref(), caps.max_sessions) {
            if !local_excluded_listeners.iter().any(|entry| entry == base) {
                return None;
            }
            stats.eligible_unexcluded_with_room += 1;
        } else {
            last_full_base = Some(base);
        }
    }
    Some(stats)
}

fn is_excluded(
    worker: &dyn Worker,
    caller_excluded: &[String],
    local_excluded_listeners: &[String],
) -> bool {
    let url = worker.url();
    let base = worker.base_url();
    caller_excluded.iter().any(|entry| entry == url)
        || local_excluded_listeners.iter().any(|entry| entry == base)
}

fn by_host_reason(by_host: ByHost) -> &'static str {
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
    filter: &RealtimeRouteFilter,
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
