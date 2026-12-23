//! The worker fleet's lifecycle: the health probe schedule, the status state machine the probes
//! drive, the removal of failed workers, and the admin fan-outs.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    future::Future,
    ops::{Bound, ControlFlow},
    pin::Pin,
    sync::{Arc, Weak},
    task::Poll,
    time::Duration,
};

#[cfg(feature = "axum")]
use axum::response::{IntoResponse, Response};
use chrono::Utc;
use futures::stream::{self, FuturesUnordered, StreamExt};
use reqwest::StatusCode;
use rustc_hash::FxHashMap;
use tokio::{
    sync::{broadcast, mpsc, Notify},
    task::JoinHandle,
};
use tonic::Code;
use tracing::{debug, error, info, warn};

use crate::{
    connection::{
        engine::{AdminAnswer, EngineConnection, EngineConnector, NO_ENGINE_CONNECTOR},
        engine_admin::{
            self, admin_backend_client, admin_grpc_result, admin_http_post_classified,
            no_backend_client, AdminHttpPostError, FLUSH_HTTP_TIMEOUT, PROFILE_HTTP_TIMEOUT,
        },
        http_client::{answers_grpc, LazyHttpClient, STALE_POOL_TLS_POLICY},
    },
    health::{
        liveness,
        port::{HealthSink, ProbeAnswer},
    },
    identity::{
        basic::{
            is_tls_policy_current, try_http_client, ConnectionMode, RuntimeType, Worker,
            WorkerType, WorkerTypeExt, GRPC_CONNECT_FAILED,
        },
        endpoint::{grpc_base_url, Endpoint},
        error::{WorkerError, WorkerResult},
    },
    jobs::{WorkerJobAsker, WorkerJobs},
    labels::DISCOVERY_PROVIDER_LABEL,
    load::{
        metrics_aggregator::{self, MetricPack},
        state::LoadSnapshot,
    },
    metrics::writers::Metrics,
    metrics_labels,
    registry::{
        event::{WorkerConnected, WorkerEvent, WorkerSignal},
        Generation, ProbeSnapshot, WorkerId, WorkerOrigin, WorkerRegistry,
    },
    runtime::{StallReason, WorkerRuntime},
    settings::UnhealthyRemovalScope,
    worker::{
        EngineAggregateMetricsSnapshot, EngineDial, FlushCacheResult, GrpcPolicyRefusal,
        HealthCheckConfig, LoadReportSource, ProfileOptions, ProfileResult, SchedulerLoadSnapshot,
        WorkerLoadResponse, WorkerStatus,
    },
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CONCURRENT: usize = 32;
const MAX_CONCURRENT_HEALTH_PROBES: usize = 128;

/// Thirty years, which no process outlives; the schedule adds a delay to its clock, which cannot
/// hold every sum.
pub const MAX_PROBE_DELAY: Duration = Duration::from_secs(30 * 365 * 24 * 60 * 60);

enum FanOutError {
    Request(reqwest::Error),
    Client(String),
}

struct WorkerResponse {
    url: String,
    result: Result<reqwest::Response, FanOutError>,
}

type AdminGroupOutcome = (Vec<(String, String)>, Vec<(String, String)>);

/// Addressed to `worker.base_url()`: `url()` carries an SMG-internal `@{dp_rank}` suffix. Callers
/// wanting one request per base worker must dedupe by base URL first.
async fn fan_out(
    workers: &[Arc<dyn Worker>],
    endpoint: &str,
    method: reqwest::Method,
) -> Vec<WorkerResponse> {
    let futures: Vec<_> = workers
        .iter()
        .map(|worker| {
            let worker = Arc::clone(worker);
            let url = worker.base_url().to_string();
            let full_url = worker.endpoint_url(endpoint);
            let api_key = worker.api_key().cloned();
            let method = method.clone();

            async move {
                let client = match try_http_client(worker.as_ref()) {
                    Ok(client) => client,
                    Err(reason) => {
                        return WorkerResponse {
                            url,
                            result: Err(FanOutError::Client(reason.to_owned())),
                        };
                    }
                };
                let mut req = client.request(method, &full_url).timeout(REQUEST_TIMEOUT);
                if let Some(key) = api_key {
                    req = req.bearer_auth(key);
                }
                WorkerResponse {
                    url,
                    result: req.send().await.map_err(FanOutError::Request),
                }
            }
        })
        .collect();

    stream::iter(futures)
        .buffer_unordered(MAX_CONCURRENT)
        .collect()
        .await
}

enum ScrapeOutcome {
    Answered(usize),
    Closed(usize),
}

pub enum EngineMetricsResult {
    Ok(String),
    Err(String),
}

#[cfg(feature = "axum")]
impl IntoResponse for EngineMetricsResult {
    fn into_response(self) -> Response {
        match self {
            Self::Ok(text) => (StatusCode::OK, text).into_response(),
            Self::Err(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg).into_response(),
        }
    }
}

/// Handle to the background health loop that probes workers and moves their status; its associated
/// functions also run admin calls across the fleet.
pub struct WorkerManager {
    handle: Option<JoinHandle<()>>,
    shutdown_notify: Arc<Notify>,
}

impl std::fmt::Debug for WorkerManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerManager").finish()
    }
}

#[derive(Debug, Clone)]
pub struct WorkerManagerConfig {
    pub default_check_interval_secs: u64,
    pub remove_unhealthy: UnhealthyRemovalScope,
}

struct ProfileVerb {
    doing: &'static str,
    done: &'static str,
    call: &'static str,
}

const PROFILE_START: ProfileVerb = ProfileVerb {
    doing: "Starting",
    done: "started",
    call: "start",
};

const PROFILE_STOP: ProfileVerb = ProfileVerb {
    doing: "Stopping",
    done: "stopped",
    call: "stop",
};

enum AdminOp<'a> {
    Flush,
    StartProfile {
        options: &'a ProfileOptions,
        http_body: Result<serde_json::Value, String>,
    },
    StopProfile,
}

impl AdminOp<'_> {
    fn operation(&self) -> &'static str {
        match self {
            Self::Flush => "flush_cache",
            Self::StartProfile { .. } => "start_profile",
            Self::StopProfile => "stop_profile",
        }
    }

    fn http_route(&self) -> &'static str {
        match self {
            Self::Flush => "/flush_cache",
            Self::StartProfile { .. } => "/start_profile",
            Self::StopProfile => "/stop_profile",
        }
    }

    fn http_timeout(&self) -> Duration {
        match self {
            Self::Flush => FLUSH_HTTP_TIMEOUT,
            Self::StartProfile { .. } | Self::StopProfile => PROFILE_HTTP_TIMEOUT,
        }
    }

    fn http_body(&self) -> Result<Option<&serde_json::Value>, &str> {
        match self {
            Self::Flush | Self::StopProfile => Ok(None),
            Self::StartProfile { http_body, .. } => {
                http_body.as_ref().map(Some).map_err(String::as_str)
            }
        }
    }

    async fn call_grpc(&self, client: &dyn EngineConnection) -> Result<AdminAnswer, tonic::Status> {
        match self {
            Self::Flush => client.flush_cache(0.0).await,
            Self::StartProfile { options, .. } => client.start_profile(options).await,
            Self::StopProfile => client.stop_profile().await,
        }
    }
}

impl WorkerManager {
    /// `zmq_transport_enabled` comes from configuration, not the registry: config workers register
    /// in the background after this call.
    pub fn maybe_start<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        config: WorkerManagerConfig,
        job_queue: Option<Arc<dyn WorkerJobs>>,
        health_checks_enabled: bool,
        zmq_transport_enabled: bool,
    ) -> Option<Self> {
        let sink: Arc<dyn HealthSink> = registry.clone();
        Self::maybe_start_with_sink(
            registry,
            sink,
            config,
            job_queue,
            health_checks_enabled,
            zmq_transport_enabled,
        )
    }

    /// Start the health loop reporting to `sink`, or `None` when health checks and ZMQ are off
    /// and no worker awaits a connect signal.
    pub fn maybe_start_with_sink<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        sink: Arc<dyn HealthSink>,
        config: WorkerManagerConfig,
        job_queue: Option<Arc<dyn WorkerJobs>>,
        health_checks_enabled: bool,
        zmq_transport_enabled: bool,
    ) -> Option<Self> {
        if !health_checks_enabled
            && !zmq_transport_enabled
            && !registry.has_workers_awaiting_connect_signal()
        {
            info!(
                "Global health checks disabled, ZMQ transport off, and no workers await the \
                 connect signal; skipping WorkerManager"
            );
            return None;
        }
        let default_check_interval_secs = config.default_check_interval_secs;
        let manager = Self::start_with_sink(registry, sink, config, job_queue);
        debug!("Started WorkerManager loop with {default_check_interval_secs}s default interval");
        Some(manager)
    }

    /// Start the background loop that schedules probes from registry events, probes due workers and
    /// moves their status in `registry`.
    pub fn start<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        config: WorkerManagerConfig,
        job_queue: Option<Arc<dyn WorkerJobs>>,
    ) -> Self {
        let sink: Arc<dyn HealthSink> = registry.clone();
        Self::start_with_sink(registry, sink, config, job_queue)
    }

    /// The schedule reads the status on the worker objects in `registry`, so a sink that keeps it
    /// elsewhere writes it there, by the registry's guarded transition, before it answers.
    pub fn start_with_sink<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        sink: Arc<dyn HealthSink>,
        config: WorkerManagerConfig,
        job_queue: Option<Arc<dyn WorkerJobs>>,
    ) -> Self {
        let shutdown_notify = Arc::new(Notify::new());
        let shutdown_clone = shutdown_notify.clone();

        // Subscribe before snapshotting the registry: a later registration is then either in the
        // snapshot or arrives as a Registered event, which the loop applies idempotently.
        let events_rx = registry.subscribe_events();

        // On the caller's thread, so a worker registered right after start() returns does
        // not race the task's own reconcile.
        let mut next_check = DeadlineSchedule::new();
        reconcile_from_registry(&registry, &mut next_check, &config);

        let signals = HeldSignals::take(&registry);

        #[expect(
            clippy::disallowed_methods,
            reason = "WorkerManager loop runs for the lifetime of the registry; handle is stored and abort() runs on drop"
        )]
        let handle = tokio::spawn(async move {
            run_health_loop(
                registry,
                sink,
                events_rx,
                signals,
                next_check,
                config,
                job_queue,
                shutdown_clone,
            )
            .await;
        });

        Self {
            handle: Some(handle),
            shutdown_notify,
        }
    }

    /// As [`Self::start_with_sink`], with `first_due` giving how long each already-probed worker
    /// waits for its first probe (`None` means its own interval).
    pub fn start_with_sink_due<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        sink: Arc<dyn HealthSink>,
        config: WorkerManagerConfig,
        job_queue: Option<Arc<dyn WorkerJobs>>,
        first_due: impl Fn(&WorkerId) -> Option<Duration>,
    ) -> Self {
        let shutdown_notify = Arc::new(Notify::new());
        let shutdown_clone = shutdown_notify.clone();

        let events_rx = registry.subscribe_events();
        let mut next_check = DeadlineSchedule::new();
        reconcile_with_first_due(&registry, &mut next_check, &config, first_due);
        let signals = HeldSignals::take(&registry);

        #[expect(
            clippy::disallowed_methods,
            reason = "WorkerManager loop runs for the lifetime of the registry; handle is stored and abort() runs on drop"
        )]
        let handle = tokio::spawn(async move {
            run_health_loop(
                registry,
                sink,
                events_rx,
                signals,
                next_check,
                config,
                job_queue,
                shutdown_clone,
            )
            .await;
        });

        Self {
            handle: Some(handle),
            shutdown_notify,
        }
    }

    /// A removal or label re-read still waiting for a job-queue slot is not awaited and may reach
    /// the queue after this returns.
    pub async fn shutdown(&mut self) {
        self.shutdown_notify.notify_one();
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for WorkerManager {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

struct ProbeCompletion {
    worker_id: WorkerId,
    worker: Arc<dyn Worker>,
    expected_revision: u64,
    launched_status: WorkerStatus,
    launched_at: tokio::time::Instant,
    probe_result: WorkerResult<()>,
    probe_contact: Option<(u64, u64)>,
    http2_downgraded: bool,
}

struct LivenessProbeGate {
    worker: Weak<dyn Worker>,
    revision: u64,
    not_before: Option<tokio::time::Instant>,
    queued: Option<tokio::time::Instant>,
    dispatched: bool,
}

impl LivenessProbeGate {
    fn for_worker(worker: &Arc<dyn Worker>, revision: u64) -> Self {
        Self {
            worker: Arc::downgrade(worker),
            revision,
            not_before: None,
            queued: None,
            dispatched: false,
        }
    }

    fn matches(&self, worker: &Arc<dyn Worker>, revision: u64) -> bool {
        self.revision == revision
            && self
                .worker
                .upgrade()
                .is_some_and(|current| Arc::ptr_eq(&current, worker))
    }
}

fn ready_unreachable_probed(snapshot: &ProbeSnapshot, config: &WorkerManagerConfig) -> bool {
    snapshot.worker.stall_reason() == Some(StallReason::Unreachable)
        && snapshot.status == WorkerStatus::Ready
        && matches!(
            ProbeSlot::of_snapshot(
                snapshot.worker.as_ref(),
                snapshot.status,
                snapshot.origin,
                config,
            ),
            ProbeSlot::Probe(_)
        )
}

fn timeout_gap(worker: &dyn Worker) -> Duration {
    Duration::from_secs(worker.metadata().health_config.timeout_secs.max(1))
}

struct ProbeDispatch<'a> {
    next_check: &'a mut DeadlineSchedule,
    in_flight: &'a mut HashSet<WorkerId>,
    probes: &'a mut ProbeFutures,
    liveness_gates: &'a mut LivenessProbeGates,
}

#[derive(Default)]
struct LivenessProbeGates(FxHashMap<WorkerId, LivenessProbeGate>);

impl LivenessProbeGates {
    fn drop_stale(&mut self, worker_id: &WorkerId, worker: &Arc<dyn Worker>, revision: u64) {
        if self
            .0
            .get(worker_id)
            .is_some_and(|g| !g.matches(worker, revision))
        {
            self.0.remove(worker_id);
        }
    }

    fn gate_for(
        &mut self,
        worker_id: &WorkerId,
        worker: &Arc<dyn Worker>,
        revision: u64,
    ) -> &mut LivenessProbeGate {
        let gate = self
            .0
            .entry(worker_id.clone())
            .or_insert_with(|| LivenessProbeGate::for_worker(worker, revision));
        if !gate.matches(worker, revision) {
            *gate = LivenessProbeGate::for_worker(worker, revision);
        }
        gate
    }

    fn has_dispatched(
        &self,
        worker_id: &WorkerId,
        worker: &Arc<dyn Worker>,
        revision: u64,
    ) -> bool {
        self.0
            .get(worker_id)
            .is_some_and(|g| g.matches(worker, revision) && g.dispatched)
    }

    fn clear_queued(&mut self, worker_id: &WorkerId) {
        if let Some(gate) = self.0.get_mut(worker_id) {
            gate.queued = None;
        }
    }

    /// Bring a `Ready` worker vetoed `Unreachable` forward for probing, bounded to one probe per
    /// timeout window measured from actual probe dispatch.
    fn probe_unreachable<G: Generation>(
        &mut self,
        registry: &Arc<WorkerRegistry<G>>,
        worker_id: &WorkerId,
        next_check: &mut DeadlineSchedule,
        in_flight: &HashSet<WorkerId>,
        config: &WorkerManagerConfig,
    ) {
        let Some(snapshot) = registry.snapshot_for_probe(worker_id) else {
            self.0.remove(worker_id);
            return;
        };
        self.drop_stale(worker_id, &snapshot.worker, snapshot.revision);
        if !in_flight.contains(worker_id) {
            self.probe_unreachable_snapshot(worker_id, &snapshot, next_check, config);
        }
    }

    fn probe_unreachable_snapshot(
        &mut self,
        worker_id: &WorkerId,
        snapshot: &ProbeSnapshot,
        next_check: &mut DeadlineSchedule,
        config: &WorkerManagerConfig,
    ) {
        if !ready_unreachable_probed(snapshot, config) {
            return;
        }
        let now = tokio::time::Instant::now();
        let due = self
            .0
            .get(worker_id)
            .filter(|g| g.matches(&snapshot.worker, snapshot.revision))
            .and_then(|g| g.not_before)
            .filter(|&at| at > now)
            .unwrap_or(now);
        if next_check.bring_forward(worker_id.clone(), due) {
            self.gate_for(worker_id, &snapshot.worker, snapshot.revision)
                .queued = Some(due);
        }
    }

    fn probe_unreachable_all<G: Generation>(
        &mut self,
        registry: &Arc<WorkerRegistry<G>>,
        next_check: &mut DeadlineSchedule,
        in_flight: &HashSet<WorkerId>,
        config: &WorkerManagerConfig,
    ) {
        for d in registry.reconcile_snapshot() {
            self.probe_unreachable(registry, &d.worker_id, next_check, in_flight, config);
        }
    }

    fn on_launched(
        &mut self,
        worker_id: &WorkerId,
        worker: &Arc<dyn Worker>,
        revision: u64,
        launched_status: WorkerStatus,
        scheduled_due: Option<tokio::time::Instant>,
        launched_at: tokio::time::Instant,
    ) {
        let gate = self.gate_for(worker_id, worker, revision);
        gate.dispatched = true;
        if std::mem::take(&mut gate.queued).is_some_and(|due| scheduled_due == Some(due))
            && launched_status == WorkerStatus::Ready
        {
            gate.not_before = Some(deadline_after(launched_at, timeout_gap(worker.as_ref())));
        } else if gate.not_before.is_some_and(|at| launched_at >= at) {
            gate.not_before = None;
        }
    }

    fn on_ready_probe<G: Generation>(
        &mut self,
        registry: &Arc<WorkerRegistry<G>>,
        worker_id: &WorkerId,
        probed: (&Arc<dyn Worker>, u64, tokio::time::Instant),
        next_check: &mut DeadlineSchedule,
        config: &WorkerManagerConfig,
    ) {
        let (worker, expected_revision, launched_at) = probed;
        let Some(snapshot) = registry.snapshot_for_probe(worker_id) else {
            self.0.remove(worker_id);
            return;
        };
        self.drop_stale(worker_id, &snapshot.worker, snapshot.revision);
        if snapshot.revision != expected_revision || !Arc::ptr_eq(&snapshot.worker, worker) {
            self.probe_unreachable_snapshot(worker_id, &snapshot, next_check, config);
            return;
        }
        if ready_unreachable_probed(&snapshot, config) {
            let due = deadline_after(launched_at, timeout_gap(snapshot.worker.as_ref()));
            let queued = next_check
                .bring_forward(worker_id.clone(), due)
                .then_some(due);
            let gate = self.gate_for(worker_id, &snapshot.worker, snapshot.revision);
            gate.not_before = Some(due);
            gate.queued = queued;
            gate.dispatched = true;
            return;
        }
        let now = tokio::time::Instant::now();
        if let Some(gate) = self.0.get_mut(worker_id) {
            if gate.queued.is_none() && gate.not_before.is_some_and(|at| now >= at) {
                gate.not_before = None;
            }
        }
    }

    fn remove(&mut self, worker_id: &WorkerId) {
        self.0.remove(worker_id);
    }

    fn retain_matching<G: Generation>(&mut self, registry: &WorkerRegistry<G>) {
        self.0.retain(|worker_id, gate| {
            gate.queued = None;
            registry
                .snapshot_for_probe(worker_id)
                .is_some_and(|s| gate.matches(&s.worker, s.revision))
        });
    }
}

#[derive(Debug)]
struct RemovalCandidate {
    worker_id: WorkerId,
    url: String,
    expected_revision: u64,
}

type ProbeFutures = FuturesUnordered<Pin<Box<dyn Future<Output = ProbeCompletion> + Send>>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeSlot {
    Probe(Duration),
    Unprobed,
    /// Failed under `--remove-unhealthy-workers` and the removal will take it: the schedule never
    /// holds it. Without the flag, or for a worker the removal skips, a Failed worker keeps its
    /// slot: the probe is the only way an engine that comes back on the same address rejoins.
    Removal,
}

impl ProbeSlot {
    fn of(
        status: WorkerStatus,
        disable_health_check: bool,
        check_interval_secs: u64,
        config: &WorkerManagerConfig,
        removable: bool,
    ) -> Self {
        if status == WorkerStatus::Failed && removable {
            return Self::Removal;
        }
        if disable_health_check || status == WorkerStatus::Draining {
            return Self::Unprobed;
        }
        Self::Probe(Duration::from_secs(if check_interval_secs > 0 {
            check_interval_secs
        } else {
            config.default_check_interval_secs
        }))
    }

    fn of_worker<G: Generation>(
        registry: &Arc<WorkerRegistry<G>>,
        worker_id: &WorkerId,
        worker: &dyn Worker,
        status: WorkerStatus,
        config: &WorkerManagerConfig,
    ) -> Self {
        let health = &worker.metadata().health_config;
        Self::of(
            status,
            health.disable_health_check,
            health.check_interval_secs,
            config,
            should_remove_failed(registry, worker_id, config.remove_unhealthy),
        )
    }

    fn of_snapshot(
        worker: &dyn Worker,
        status: WorkerStatus,
        origin: Option<WorkerOrigin>,
        config: &WorkerManagerConfig,
    ) -> Self {
        let metadata = worker.metadata();
        let health = &metadata.health_config;
        Self::of(
            status,
            health.disable_health_check,
            health.check_interval_secs,
            config,
            removable_on_failure(origin, config.remove_unhealthy, || {
                metadata.spec.labels.contains_key(DISCOVERY_PROVIDER_LABEL)
            }),
        )
    }
}

#[derive(Clone, Eq, PartialEq)]
#[cfg_attr(test, derive(Debug))]
enum DeadlineKey {
    Entry(tokio::time::Instant, WorkerId),
    After(tokio::time::Instant),
}

impl DeadlineKey {
    fn sort_key(&self) -> (tokio::time::Instant, bool, &str) {
        match self {
            Self::Entry(at, id) => (*at, false, id.as_str()),
            Self::After(at) => (*at, true, ""),
        }
    }
}

impl Ord for DeadlineKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl PartialOrd for DeadlineKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Default)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
struct DeadlineSchedule {
    deadlines: FxHashMap<WorkerId, tokio::time::Instant>,
    ordered: BTreeSet<DeadlineKey>,
}

impl DeadlineSchedule {
    fn new() -> Self {
        Self::default()
    }

    fn insert(&mut self, worker_id: WorkerId, deadline: tokio::time::Instant) {
        if let Some(old) = self.deadlines.insert(worker_id.clone(), deadline) {
            if old == deadline {
                return;
            }
            let removed = self
                .ordered
                .remove(&DeadlineKey::Entry(old, worker_id.clone()));
            debug_assert!(removed, "ordered index out of sync with deadlines");
        }
        self.ordered.insert(DeadlineKey::Entry(deadline, worker_id));
    }

    fn bring_forward(&mut self, worker_id: WorkerId, deadline: tokio::time::Instant) -> bool {
        if self
            .deadlines
            .get(&worker_id)
            .is_some_and(|&old| old <= deadline)
        {
            return false;
        }
        self.insert(worker_id, deadline);
        true
    }

    fn remove(&mut self, worker_id: &WorkerId) {
        if let Some(old) = self.deadlines.remove(worker_id) {
            let removed = self
                .ordered
                .remove(&DeadlineKey::Entry(old, worker_id.clone()));
            debug_assert!(removed, "ordered index out of sync with deadlines");
        }
    }

    fn contains_key(&self, worker_id: &WorkerId) -> bool {
        self.deadlines.contains_key(worker_id)
    }

    fn clear(&mut self) {
        self.deadlines.clear();
        self.ordered.clear();
    }

    fn clamp_after(
        &mut self,
        now: tokio::time::Instant,
        mut first_due: impl FnMut(&WorkerId) -> Option<Duration>,
    ) {
        let updates: Vec<(WorkerId, tokio::time::Instant)> = self
            .ordered
            .range((Bound::Excluded(DeadlineKey::After(now)), Bound::Unbounded))
            .filter_map(|key| match key {
                DeadlineKey::Entry(deadline, worker_id) => {
                    let clamped = (*deadline).min(deadline_after(now, first_due(worker_id)?));
                    (clamped < *deadline).then(|| (worker_id.clone(), clamped))
                }
                DeadlineKey::After(_) => None,
            })
            .collect();
        for (worker_id, deadline) in updates {
            self.insert(worker_id, deadline);
        }
    }

    fn next_sleep_until(
        &self,
        now: tokio::time::Instant,
        in_flight: &HashSet<WorkerId>,
        slot_free: bool,
        default_interval: Duration,
    ) -> tokio::time::Instant {
        let earliest = if slot_free {
            self.ordered.iter().find_map(|key| {
                #[cfg(test)]
                note_schedule_visit();
                match key {
                    DeadlineKey::Entry(deadline, id)
                        if *deadline > now || !in_flight.contains(id) =>
                    {
                        Some(*deadline)
                    }
                    _ => None,
                }
            })
        } else {
            self.ordered
                .range((Bound::Excluded(DeadlineKey::After(now)), Bound::Unbounded))
                .find_map(|key| {
                    #[cfg(test)]
                    note_schedule_visit();
                    match key {
                        DeadlineKey::Entry(deadline, _) => Some(*deadline),
                        DeadlineKey::After(_) => None,
                    }
                })
        };
        earliest.unwrap_or_else(|| deadline_after(now, default_interval))
    }

    fn take_due(
        &self,
        now: tokio::time::Instant,
        in_flight: &HashSet<WorkerId>,
        capacity: usize,
    ) -> Vec<WorkerId> {
        self.ordered
            .range(..DeadlineKey::After(now))
            .filter_map(|key| {
                #[cfg(test)]
                note_schedule_visit();
                match key {
                    DeadlineKey::Entry(_, worker_id) if !in_flight.contains(worker_id) => {
                        Some(worker_id.clone())
                    }
                    _ => None,
                }
            })
            .take(capacity)
            .collect()
    }
}

#[cfg(test)]
thread_local! {
    static SCHEDULE_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_schedule_visit() {
    SCHEDULE_VISITS.with(|c| c.set(c.get() + 1));
}

fn schedule_at(
    next_check: &mut DeadlineSchedule,
    worker_id: WorkerId,
    slot: ProbeSlot,
    now: tokio::time::Instant,
    immediate: bool,
) {
    match slot {
        ProbeSlot::Probe(interval) => {
            let delay = if immediate { Duration::ZERO } else { interval };
            next_check.insert(worker_id, deadline_after(now, delay));
        }
        ProbeSlot::Unprobed | ProbeSlot::Removal => {
            next_check.remove(&worker_id);
        }
    }
}

/// `now + delay`, the delay capped at [`MAX_PROBE_DELAY`]: a deadline that far out never
/// comes, and the clock may not hold a longer sum.
fn deadline_after(now: tokio::time::Instant, delay: Duration) -> tokio::time::Instant {
    now + delay.min(MAX_PROBE_DELAY)
}

type WaitingHandOver = Pin<Box<dyn Future<Output = ()> + Send>>;

/// The loop never waits for a queue slot: while it waited, no probe would launch, no outcome apply,
/// no registry event be read and no shutdown heard.
struct LoopJobs {
    queue: Arc<dyn WorkerJobs>,
    waiting: parking_lot::Mutex<FuturesUnordered<WaitingHandOver>>,
}

impl LoopJobs {
    fn new(queue: Arc<dyn WorkerJobs>) -> Self {
        Self {
            queue,
            waiting: parking_lot::Mutex::new(FuturesUnordered::new()),
        }
    }

    /// Call on the loop's own task alone: the loop's `next_handed` branch next polls a waiting
    /// hand-over.
    async fn begin<T: Send + 'static>(
        &self,
        hand_over: impl Future<Output = T> + Send + 'static,
        said: impl FnOnce(T) + Send + 'static,
    ) -> Option<T> {
        let mut hand_over = Box::pin(hand_over);
        let first = std::future::poll_fn(|cx| Poll::Ready(hand_over.as_mut().poll(cx))).await;
        match first {
            Poll::Ready(handed) => Some(handed),
            Poll::Pending => {
                self.waiting
                    .lock()
                    .push(Box::pin(async move { said(hand_over.await) }));
                None
            }
        }
    }

    async fn next_handed(&self) {
        std::future::poll_fn(|cx| match self.waiting.lock().poll_next_unpin(cx) {
            Poll::Ready(Some(())) => Poll::Ready(()),
            Poll::Ready(None) | Poll::Pending => Poll::Pending,
        })
        .await;
    }

    fn wait_out(&self) {
        let waiting = std::mem::take(&mut *self.waiting.lock());
        if waiting.is_empty() {
            return;
        }
        #[expect(
            clippy::disallowed_methods,
            reason = "the hand-overs that wait in the queue's line outlive the loop; the task ends with the last of them"
        )]
        let _waited_out = tokio::spawn(waiting.collect::<()>());
    }
}

#[async_trait::async_trait]
impl WorkerJobs for LoopJobs {
    async fn remove_workers_at(
        &self,
        url: String,
        guards: Vec<(WorkerId, u64)>,
        asker: WorkerJobAsker,
    ) -> Result<(), String> {
        let queue = Arc::clone(&self.queue);
        let said_url = url.clone();
        self.begin(
            async move { queue.remove_workers_at(url, guards, asker).await },
            move |handed| {
                if let Err(error) = handed {
                    say_removal_refused(&said_url, &error);
                }
            },
        )
        .await
        .unwrap_or(Ok(()))
    }

    async fn refresh_worker_labels(
        &self,
        url: String,
        asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        let queue = Arc::clone(&self.queue);
        let said_url = url.clone();
        self.begin(
            async move { queue.refresh_worker_labels(url, asker).await },
            move |handed| {
                if !matches!(handed, Ok(true)) {
                    say_label_refresh(&said_url, handed);
                }
            },
        )
        .await
        .unwrap_or(Ok(true))
    }

    async fn add_worker(
        &self,
        spec: crate::worker::WorkerSpec,
        mode: crate::jobs::WorkerRegistrationMode,
        asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        self.queue.add_worker(spec, mode, asker).await
    }

    async fn add_worker_with_pool_tls_digest(
        &self,
        spec: crate::worker::WorkerSpec,
        mode: crate::jobs::WorkerRegistrationMode,
        asker: WorkerJobAsker,
        expected_pool_tls_digest: Option<[u8; 32]>,
    ) -> Result<bool, String> {
        self.queue
            .add_worker_with_pool_tls_digest(spec, mode, asker, expected_pool_tls_digest)
            .await
    }

    fn job_in_flight(&self, url: &str) -> bool {
        self.queue.job_in_flight(url)
    }
}

async fn next_handed(jobs: Option<&LoopJobs>) {
    match jobs {
        Some(jobs) => jobs.next_handed().await,
        None => std::future::pending().await,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the loop's own inputs, each handed once by the start: no caller builds them twice"
)]
async fn run_health_loop<G: Generation>(
    registry: Arc<WorkerRegistry<G>>,
    sink: Arc<dyn HealthSink>,
    mut events_rx: broadcast::Receiver<WorkerEvent>,
    mut signals: HeldSignals<G>,
    mut next_check: DeadlineSchedule,
    config: WorkerManagerConfig,
    job_queue: Option<Arc<dyn WorkerJobs>>,
    shutdown: Arc<Notify>,
) {
    let loop_jobs = job_queue.map(|queue| Arc::new(LoopJobs::new(queue)));
    let job_queue: Option<Arc<dyn WorkerJobs>> =
        loop_jobs.clone().map(|jobs| jobs as Arc<dyn WorkerJobs>);
    let removal_queue = if config.remove_unhealthy == UnhealthyRemovalScope::Disabled {
        None
    } else {
        job_queue.clone()
    };
    let mut probes: ProbeFutures = FuturesUnordered::new();
    let mut in_flight: HashSet<WorkerId> = HashSet::new();
    let mut pending_removals: HashMap<WorkerId, u64> = HashMap::new();
    let mut liveness_gates = LivenessProbeGates::default();

    tell_liveness_of_all(&registry, sink.as_ref());
    liveness_gates.probe_unreachable_all(&registry, &mut next_check, &in_flight, &config);

    loop {
        let now = tokio::time::Instant::now();
        let removals = queue_due_probes_with_gates(
            &registry,
            job_queue.is_some().then_some(&sink),
            &config,
            &mut ProbeDispatch {
                next_check: &mut next_check,
                in_flight: &mut in_flight,
                probes: &mut probes,
                liveness_gates: &mut liveness_gates,
            },
            now,
        );
        for removal in removals {
            if let Some(jq) = removal_queue.as_deref() {
                submit_removal_once(
                    &registry,
                    &removal,
                    jq,
                    config.remove_unhealthy,
                    &mut pending_removals,
                )
                .await;
            }
        }

        // A deadline at or behind this pass's clock, with its probe in flight or no slot free, is
        // served by a probe that ends; sleeping to it would spin the loop.
        let slot_free = in_flight.len() < MAX_CONCURRENT_HEALTH_PROBES;
        let sleep_until = next_check.next_sleep_until(
            now,
            &in_flight,
            slot_free,
            Duration::from_secs(config.default_check_interval_secs),
        );

        tokio::select! {
            Some(completion) = probes.next(), if !probes.is_empty() => {
                let worker_id = completion.worker_id.clone();
                let worker = Arc::clone(&completion.worker);
                let expected_revision = completion.expected_revision;
                let launched_at = completion.launched_at;
                let probe_ok = completion.probe_result.is_ok();
                in_flight.remove(&worker_id);
                let mut recheck_ready = false;
                match apply_probe_completion(
                    &registry,
                    sink.as_ref(),
                    completion,
                    removal_queue.as_deref().map(|queue| (queue, config.remove_unhealthy)),
                    job_queue.as_deref(),
                )
                .await
                {
                    ProbeAnswer::Moved { new, .. } => {
                        if ProbeSlot::of_worker(
                            &registry,
                            &worker_id,
                            worker.as_ref(),
                            new,
                            &config,
                        ) == ProbeSlot::Removal
                        {
                            next_check.remove(&worker_id);
                            liveness_gates.remove(&worker_id);
                            if removal_queue.is_some() {
                                pending_removals.insert(worker_id.clone(), expected_revision);
                            }
                        } else {
                            if new != WorkerStatus::Failed {
                                pending_removals.remove(&worker_id);
                            }
                            recheck_ready = new == WorkerStatus::Ready;
                        }
                    }
                    ProbeAnswer::Stood(status)
                        if probe_ok
                            && matches!(
                                status,
                                WorkerStatus::NotReady | WorkerStatus::Failed
                            ) =>
                    {
                        let slot = ProbeSlot::of_worker(
                            &registry,
                            &worker_id,
                            worker.as_ref(),
                            status,
                            &config,
                        );
                        if matches!(slot, ProbeSlot::Probe(_)) {
                            let gap = Duration::from_secs(
                                worker.metadata().health_config.timeout_secs.max(1),
                            );
                            let due = deadline_after(tokio::time::Instant::now(), gap);
                            next_check.bring_forward(worker_id.clone(), due);
                        }
                    }
                    ProbeAnswer::Stood(WorkerStatus::Ready) => recheck_ready = true,
                    ProbeAnswer::Stale => {
                        liveness_gates.probe_unreachable(
                            &registry,
                            &worker_id,
                            &mut next_check,
                            &in_flight,
                            &config,
                        );
                    }
                    ProbeAnswer::Stood(_) => {}
                }
                if recheck_ready {
                    liveness_gates.on_ready_probe(
                        &registry,
                        &worker_id,
                        (&worker, expected_revision, launched_at),
                        &mut next_check,
                        &config,
                    );
                }
            }
            () = tokio::time::sleep_until(sleep_until) => {}
            () = next_handed(loop_jobs.as_deref()) => {}
            signal = signals.recv() => {
                match signal {
                    Some(WorkerSignal::LivenessMoved { url }) => {
                        if let Some(worker_id) =
                            apply_liveness_signal(&registry, sink.as_ref(), &url)
                        {
                            liveness_gates.probe_unreachable(
                                &registry,
                                &worker_id,
                                &mut next_check,
                                &in_flight,
                                &config,
                            );
                        }
                    }
                    Some(WorkerSignal::Connected(connected)) => {
                        apply_connect_signal_and_refresh(
                            &registry,
                            sink.as_ref(),
                            connected,
                            &mut next_check,
                            &config,
                            job_queue.as_deref(),
                        )
                        .await;
                    }
                    None => signals.receiver = None,
                }
            }
            event = events_rx.recv() => {
                tell_liveness_at_event(&event, &registry, sink.as_ref());
                let lagged = matches!(event, Err(broadcast::error::RecvError::Lagged(_)));
                let promoted_ready = match &event {
                    Ok(WorkerEvent::StatusChanged {
                        worker_id,
                        new_status: WorkerStatus::Ready,
                        ..
                    }) => Some(worker_id.clone()),
                    _ => None,
                };
                match apply_registry_event(
                    event,
                    &registry,
                    &mut next_check,
                    &mut pending_removals,
                    &mut liveness_gates,
                    &config,
                ) {
                    ControlFlow::Break(()) => break,
                    ControlFlow::Continue(Some(removal)) => {
                        if let Some(jq) = removal_queue.as_deref() {
                            submit_removal_once(
                                &registry,
                                &removal,
                                jq,
                                config.remove_unhealthy,
                                &mut pending_removals,
                            )
                            .await;
                        }
                    }
                    ControlFlow::Continue(None) => {}
                }
                if let Some(worker_id) = promoted_ready {
                    liveness_gates.probe_unreachable(
                        &registry,
                        &worker_id,
                        &mut next_check,
                        &in_flight,
                        &config,
                    );
                }
                if lagged {
                    liveness_gates.probe_unreachable_all(
                        &registry,
                        &mut next_check,
                        &in_flight,
                        &config,
                    );
                }
            }
            () = shutdown.notified() => {
                debug!("WorkerManager received shutdown signal");
                break;
            }
        }
    }
    if let Some(jobs) = &loop_jobs {
        jobs.wait_out();
    }
}

fn apply_registry_event<G: Generation>(
    event: Result<WorkerEvent, broadcast::error::RecvError>,
    registry: &Arc<WorkerRegistry<G>>,
    next_check: &mut DeadlineSchedule,
    pending_removals: &mut HashMap<WorkerId, u64>,
    liveness_gates: &mut LivenessProbeGates,
    config: &WorkerManagerConfig,
) -> ControlFlow<(), Option<RemovalCandidate>> {
    match event {
        Ok(WorkerEvent::Registered { worker_id, .. }) => {
            pending_removals.remove(&worker_id);
            let Some(ProbeSnapshot {
                worker,
                status,
                origin,
                ..
            }) = registry.snapshot_for_probe(&worker_id)
            else {
                next_check.remove(&worker_id);
                return ControlFlow::Continue(None);
            };
            let slot = ProbeSlot::of_snapshot(worker.as_ref(), status, origin, config);
            schedule_at(
                next_check,
                worker_id,
                slot,
                tokio::time::Instant::now(),
                true,
            );
        }
        Ok(WorkerEvent::Replaced { worker_id, .. }) => {
            let Some(ProbeSnapshot {
                worker,
                status,
                revision,
                origin,
            }) = registry.snapshot_for_probe(&worker_id)
            else {
                next_check.remove(&worker_id);
                liveness_gates.remove(&worker_id);
                pending_removals.remove(&worker_id);
                return ControlFlow::Continue(None);
            };
            liveness_gates.drop_stale(&worker_id, &worker, revision);
            let slot = ProbeSlot::of_snapshot(worker.as_ref(), status, origin, config);
            if matches!(slot, ProbeSlot::Probe(_))
                && next_check.contains_key(&worker_id)
                && liveness_gates.has_dispatched(&worker_id, &worker, revision)
            {
                pending_removals.remove(&worker_id);
                return ControlFlow::Continue(None);
            }
            if matches!(slot, ProbeSlot::Probe(_)) {
                liveness_gates.clear_queued(&worker_id);
            } else {
                liveness_gates.remove(&worker_id);
            }
            schedule_at(
                next_check,
                worker_id.clone(),
                slot,
                tokio::time::Instant::now(),
                true,
            );
            if slot == ProbeSlot::Removal {
                return ControlFlow::Continue(Some(RemovalCandidate {
                    worker_id,
                    url: worker.base_url().to_string(),
                    expected_revision: revision,
                }));
            }
            pending_removals.remove(&worker_id);
        }
        Ok(WorkerEvent::Removed { worker_id, .. }) => {
            next_check.remove(&worker_id);
            liveness_gates.remove(&worker_id);
            pending_removals.remove(&worker_id);
        }
        Ok(WorkerEvent::StatusChanged {
            worker_id,
            new_status,
            ..
        }) => {
            if new_status != WorkerStatus::Failed {
                pending_removals.remove(&worker_id);
            }
            if !next_check.contains_key(&worker_id) {
                if let Some(ProbeSnapshot {
                    worker,
                    status,
                    origin,
                    ..
                }) = registry.snapshot_for_probe(&worker_id)
                {
                    let slot = ProbeSlot::of_snapshot(worker.as_ref(), status, origin, config);
                    schedule_at(
                        next_check,
                        worker_id,
                        slot,
                        tokio::time::Instant::now(),
                        true,
                    );
                } else {
                    pending_removals.remove(&worker_id);
                }
            }
        }
        Err(broadcast::error::RecvError::Lagged(n)) => {
            warn!("WorkerManager lagged {n} events; rebuilding schedule from registry");
            next_check.clear();
            pending_removals.retain(|worker_id, expected_revision| {
                registry.snapshot_for_probe(worker_id).is_some_and(
                    |ProbeSnapshot {
                         worker,
                         status,
                         revision,
                         origin,
                     }| {
                        revision == *expected_revision
                            && ProbeSlot::of_snapshot(worker.as_ref(), status, origin, config)
                                == ProbeSlot::Removal
                    },
                )
            });
            reconcile_from_registry(registry, next_check, config);
            liveness_gates.retain_matching(registry);
        }
        Err(broadcast::error::RecvError::Closed) => {
            debug!("WorkerEvent channel closed; WorkerManager exiting");
            return ControlFlow::Break(());
        }
    }
    ControlFlow::Continue(None)
}

fn reconcile_from_registry<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    next_check: &mut DeadlineSchedule,
    config: &WorkerManagerConfig,
) {
    let now = tokio::time::Instant::now();
    for descriptor in registry.reconcile_snapshot() {
        let slot = ProbeSlot::of(
            descriptor.status,
            descriptor.disable_health_check,
            descriptor.check_interval_secs,
            config,
            should_remove_failed(registry, &descriptor.worker_id, config.remove_unhealthy),
        );
        let immediate = descriptor.status == WorkerStatus::Pending;
        schedule_at(next_check, descriptor.worker_id, slot, now, immediate);
    }
}

fn reconcile_with_first_due<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    next_check: &mut DeadlineSchedule,
    config: &WorkerManagerConfig,
    first_due: impl Fn(&WorkerId) -> Option<Duration>,
) {
    reconcile_from_registry(registry, next_check, config);
    next_check.clamp_after(tokio::time::Instant::now(), first_due);
}

#[cfg(test)]
fn queue_due_probes<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    http2_sink: Option<&Arc<dyn HealthSink>>,
    config: &WorkerManagerConfig,
    next_check: &mut DeadlineSchedule,
    in_flight: &mut HashSet<WorkerId>,
    probes: &mut ProbeFutures,
    now: tokio::time::Instant,
) -> Vec<RemovalCandidate> {
    let mut liveness_gates = LivenessProbeGates::default();
    queue_due_probes_with_gates(
        registry,
        http2_sink,
        config,
        &mut ProbeDispatch {
            next_check,
            in_flight,
            probes,
            liveness_gates: &mut liveness_gates,
        },
        now,
    )
}

fn queue_due_probes_with_gates<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    http2_sink: Option<&Arc<dyn HealthSink>>,
    config: &WorkerManagerConfig,
    dispatch: &mut ProbeDispatch<'_>,
    now: tokio::time::Instant,
) -> Vec<RemovalCandidate> {
    let ProbeDispatch {
        next_check,
        in_flight,
        probes,
        liveness_gates,
    } = dispatch;
    let capacity = MAX_CONCURRENT_HEALTH_PROBES.saturating_sub(in_flight.len());
    if capacity == 0 {
        return Vec::new();
    }

    let due_ids = next_check.take_due(now, in_flight, capacity);

    let mut removals = Vec::new();
    for worker_id in due_ids {
        let Some(ProbeSnapshot {
            worker,
            status: launched_status,
            revision: expected_revision,
            origin,
        }) = registry.snapshot_for_probe(&worker_id)
        else {
            next_check.remove(&worker_id);
            liveness_gates.remove(&worker_id);
            continue;
        };

        let slot = ProbeSlot::of_snapshot(worker.as_ref(), launched_status, origin, config);
        let interval = match slot {
            ProbeSlot::Probe(interval) => interval,
            ProbeSlot::Unprobed => {
                next_check.remove(&worker_id);
                liveness_gates.remove(&worker_id);
                continue;
            }
            ProbeSlot::Removal => {
                next_check.remove(&worker_id);
                liveness_gates.remove(&worker_id);
                removals.push(RemovalCandidate {
                    worker_id: worker_id.clone(),
                    url: worker.base_url().to_string(),
                    expected_revision,
                });
                continue;
            }
        };

        let scheduled_due = next_check.deadlines.get(&worker_id).copied();
        next_check.insert(worker_id.clone(), deadline_after(now, interval));
        in_flight.insert(worker_id.clone());
        liveness_gates.on_launched(
            &worker_id,
            &worker,
            expected_revision,
            launched_status,
            scheduled_due,
            now,
        );
        let http2_sink = http2_sink
            .filter(|_| {
                launched_status == WorkerStatus::Ready
                    && *worker.connection_mode() == ConnectionMode::Http
                    && !worker.http2()
            })
            .cloned();
        probes.push(Box::pin(async move {
            let probe_result = worker.check_health_async().await;
            let probe_contact = probe_result
                .is_ok()
                .then(|| {
                    let contact_ms = liveness::now_ms();
                    liveness::contact_failure_seq(&worker).map(|seq| (seq, contact_ms))
                })
                .flatten();
            if probe_result.is_ok() && engine_id_may_be_stale(launched_status, worker.as_ref()) {
                let timeout =
                    Duration::from_secs(worker.metadata().health_config.timeout_secs.max(1));
                refresh_kv_engine_id_after_recovery(&worker, timeout).await;
            }
            let http2_downgraded = match (probe_result.is_ok(), http2_sink) {
                (true, Some(sink)) => match sink.http2_probe_client(&worker_id) {
                    Some(client) => !http2_health_reachable(worker.as_ref(), &client).await,
                    None => false,
                },
                _ => false,
            };
            ProbeCompletion {
                worker_id,
                worker,
                expected_revision,
                launched_status,
                launched_at: now,
                probe_result,
                probe_contact,
                http2_downgraded,
            }
        }));
    }

    removals
}

async fn apply_probe_completion<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    sink: &dyn HealthSink,
    completion: ProbeCompletion,
    removal: Option<(&dyn WorkerJobs, UnhealthyRemovalScope)>,
    refresh_queue: Option<&dyn WorkerJobs>,
) -> ProbeAnswer {
    let ProbeCompletion {
        worker_id,
        worker,
        expected_revision,
        launched_status,
        launched_at: _,
        probe_result,
        probe_contact,
        http2_downgraded,
    } = completion;

    let probe_ok = match probe_result {
        Ok(()) => true,
        Err(WorkerError::HealthCheckFailed { ref reason, .. })
            if reason == liveness::LOCAL_DIAL_ABORT_PROBE_SKIP =>
        {
            debug!(worker_url = %worker.redacted_url(), "Health probe skipped");
            return registry
                .snapshot_for_probe(&worker_id)
                .filter(|s| s.revision == expected_revision && Arc::ptr_eq(&s.worker, &worker))
                .map_or(ProbeAnswer::Stale, |s| ProbeAnswer::Stood(s.status));
        }
        Err(err) => {
            warn!(
                worker_url = %worker.redacted_url(),
                error = %err,
                "Health probe failed"
            );
            false
        }
    };
    Metrics::record_worker_health_check(
        worker.worker_type().as_metric_label(),
        if probe_ok {
            metrics_labels::CB_SUCCESS
        } else {
            metrics_labels::CB_FAILURE
        },
    );
    if probe_ok {
        let current = registry
            .with_current_worker(&worker, || {
                let matches = registry
                    .get(&worker_id)
                    .is_some_and(|w| Arc::ptr_eq(&w, &worker))
                    && worker.revision() == expected_revision;
                if matches {
                    liveness::on_probe_passed_if_seq(&worker, probe_contact);
                }
                matches
            })
            .unwrap_or(false);
        if !current {
            debug!(
                worker_url = %worker.redacted_url(),
                expected_revision,
                "Discarding stale probe outcome after worker replacement"
            );
            return ProbeAnswer::Stale;
        }
    }

    // The single pending worker stays out of placement until the same connected link has a worker
    // per engine.
    #[cfg(feature = "workflow")]
    if probe_ok && needs_rank_refresh(&worker) {
        if let Some(queue) = refresh_queue {
            submit_label_refresh(&worker, queue).await;
            return ProbeAnswer::Stood(worker.status());
        }
    }
    let answer = sink.probe_outcome(&worker_id, probe_ok, expected_revision, launched_status);
    if answer == ProbeAnswer::Stale {
        debug!(
            worker_url = %worker.redacted_url(),
            expected_revision,
            "Discarding stale probe outcome after worker replacement"
        );
        return answer;
    }

    if let ProbeAnswer::Moved { old, new } = answer {
        info!(
            worker_url = %worker.redacted_url(),
            ?old,
            ?new,
            "Worker status transition"
        );
        if new == WorkerStatus::Failed {
            if let Some((jq, scope)) = removal {
                submit_removal_job(
                    registry,
                    &worker_id,
                    worker.base_url(),
                    expected_revision,
                    jq,
                    scope,
                )
                .await;
            }
        }
        if new == WorkerStatus::Ready && labels_follow_the_engine(registry, &worker_id, &worker) {
            if let Some(jq) = refresh_queue {
                submit_label_refresh(&worker, jq).await;
            }
        }
    } else if http2_downgraded
        && answer == ProbeAnswer::Stood(WorkerStatus::Ready)
        && labels_follow_the_engine(registry, &worker_id, &worker)
    {
        if let Some(jq) = refresh_queue {
            submit_label_refresh(&worker, jq).await;
        }
    }

    answer
}

async fn http2_health_reachable(worker: &dyn Worker, slot: &LazyHttpClient) -> bool {
    let Ok(client) = slot.try_client() else {
        return true;
    };
    let health_url = worker.endpoint_url(&worker.metadata().health_endpoint);
    let timeout = Duration::from_secs(worker.metadata().health_config.timeout_secs.max(1));
    let mut request = client.get(&health_url).timeout(timeout);
    if let Some(api_key) = worker.api_key() {
        request = request.bearer_auth(api_key);
    }
    match request.send().await {
        Ok(resp) if answers_grpc(resp.headers()) => {
            debug!(
                worker_url = %worker.redacted_url(),
                status = %resp.status(),
                "HTTP/2 health revalidation received a gRPC response"
            );
            false
        }
        Ok(resp)
            if matches!(
                resp.status(),
                StatusCode::HTTP_VERSION_NOT_SUPPORTED | StatusCode::UNSUPPORTED_MEDIA_TYPE
            ) =>
        {
            debug!(
                worker_url = %worker.redacted_url(),
                status = %resp.status(),
                "HTTP/2 health revalidation returned non-success status"
            );
            false
        }
        Ok(resp) => {
            if !resp.status().is_success() {
                debug!(
                    worker_url = %worker.redacted_url(),
                    status = %resp.status(),
                    "HTTP/2 health revalidation returned non-success status; treating as inconclusive"
                );
            }
            true
        }
        Err(err) => {
            let timeout = err.is_timeout();
            debug!(
                worker_url = %worker.redacted_url(),
                error = %err.without_url(),
                timeout,
                "HTTP/2 health revalidation failed"
            );
            timeout
        }
    }
}

struct HeldSignals<G: Generation> {
    registry: Arc<WorkerRegistry<G>>,
    receiver: Option<mpsc::UnboundedReceiver<WorkerSignal>>,
}

impl<G: Generation> HeldSignals<G> {
    fn take(registry: &Arc<WorkerRegistry<G>>) -> Self {
        Self {
            registry: Arc::clone(registry),
            receiver: registry.take_connect_signal_receiver(),
        }
    }

    /// Cancel safe: a signal leaves the channel only in the `recv` that returns it.
    async fn recv(&mut self) -> Option<WorkerSignal> {
        loop {
            match &mut self.receiver {
                Some(receiver) => return receiver.recv().await,
                None => {
                    self.registry.connect_signal_receiver_returned().await;
                    self.receiver = self.registry.take_connect_signal_receiver();
                }
            }
        }
    }
}

impl<G: Generation> Drop for HeldSignals<G> {
    fn drop(&mut self) {
        if let Some(receiver) = self.receiver.take() {
            self.registry.return_connect_signal_receiver(receiver);
        }
    }
}

/// The waiting-signal mark is taken before the sink reads the veto, so a later move signals again
/// and the sink's last read is never older than the last move.
fn tell_liveness(sink: &dyn HealthSink, worker_id: &WorkerId, worker: &dyn Worker) {
    if let Some(runtime) = worker.runtime_state() {
        runtime.liveness_signal_taken();
    }
    sink.liveness_moved(worker_id, worker.revision());
}

fn apply_liveness_signal<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    sink: &dyn HealthSink,
    url: &str,
) -> Option<WorkerId> {
    let worker_id = registry.get_id_by_url(url)?;
    let worker = registry.get(&worker_id)?;
    tell_liveness(sink, &worker_id, worker.as_ref());
    Some(worker_id)
}

fn tell_liveness_of_all<G: Generation>(registry: &Arc<WorkerRegistry<G>>, sink: &dyn HealthSink) {
    for descriptor in registry.reconcile_snapshot() {
        if let Some(worker) = registry.get(&descriptor.worker_id) {
            tell_liveness(sink, &descriptor.worker_id, worker.as_ref());
        }
    }
}

fn tell_liveness_at_event<G: Generation>(
    event: &Result<WorkerEvent, broadcast::error::RecvError>,
    registry: &Arc<WorkerRegistry<G>>,
    sink: &dyn HealthSink,
) {
    match event {
        Ok(WorkerEvent::Replaced {
            worker_id,
            new: worker,
            ..
        }) => tell_liveness(sink, worker_id, worker.as_ref()),
        Err(broadcast::error::RecvError::Lagged(_)) => tell_liveness_of_all(registry, sink),
        Ok(
            WorkerEvent::Registered { .. }
            | WorkerEvent::Removed { .. }
            | WorkerEvent::StatusChanged { .. },
        )
        | Err(broadcast::error::RecvError::Closed) => {}
    }
}

async fn apply_connect_signal_and_refresh<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    sink: &dyn HealthSink,
    connected: WorkerConnected,
    next_check: &mut DeadlineSchedule,
    config: &WorkerManagerConfig,
    job_queue: Option<&dyn WorkerJobs>,
) {
    #[cfg(feature = "workflow")]
    if let Some(queue) = job_queue {
        if let Some(worker) = registry.get_by_url(&connected.url) {
            if worker.revision() == connected.revision && needs_rank_refresh(&worker) {
                submit_label_refresh(&worker, queue).await;
                return;
            }
        }
    }
    let Some((worker_id, worker)) =
        apply_connect_signal(registry, sink, connected, next_check, config)
    else {
        return;
    };
    if let Some(jq) = job_queue {
        if labels_follow_the_engine(registry, &worker_id, &worker) {
            submit_label_refresh(&worker, jq).await;
        }
    }
}

#[cfg(feature = "workflow")]
fn needs_rank_refresh(worker: &Arc<dyn Worker>) -> bool {
    use crate::identity::basic::BasicWorker;

    worker
        .as_any()
        .downcast_ref::<BasicWorker>()
        .is_some_and(|worker| worker.discovered_zmq_ranks().is_some())
}

/// A contact is not a health read: a servicer answers load polls through a not-serving warm-up, so
/// where a worker not on ZMQ has a health probe, the probe decides.
fn apply_connect_signal<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    sink: &dyn HealthSink,
    connected: WorkerConnected,
    next_check: &mut DeadlineSchedule,
    config: &WorkerManagerConfig,
) -> Option<(WorkerId, Arc<dyn Worker>)> {
    let WorkerConnected { url, revision } = connected;
    let Some(worker_id) = registry.get_id_by_url(&url) else {
        debug!(worker_url = %Endpoint::redacted_str(&url), "Connect signal for an unknown worker; ignoring");
        return None;
    };
    let Some(worker) = registry.get(&worker_id) else {
        debug!(worker_url = %Endpoint::redacted_str(&url), "Connect signal for a removed worker; ignoring");
        return None;
    };
    let slot = ProbeSlot::of_worker(
        registry,
        &worker_id,
        worker.as_ref(),
        worker.status(),
        config,
    );
    if slot == ProbeSlot::Removal {
        debug!(worker_url = %Endpoint::redacted_str(&url), "Connect signal for a worker being removed; ignoring");
        return None;
    }
    if matches!(slot, ProbeSlot::Probe(_)) && *worker.connection_mode() != ConnectionMode::Zmq {
        if worker.revision() != revision {
            debug!(worker_url = %Endpoint::redacted_str(&url), "Connect signal for a replaced worker; ignoring");
            return None;
        }
        debug!(worker_url = %Endpoint::redacted_str(&url), "Contact from a demoted worker: its health probe runs now");
        schedule_at(
            next_check,
            worker_id,
            slot,
            tokio::time::Instant::now(),
            true,
        );
        return None;
    }
    match sink.connected(&worker_id, revision) {
        Some((old, new)) => {
            debug!(worker_url = %Endpoint::redacted_str(&url), ?old, ?new, "Promoted worker on connect signal");
            // Schedule it whatever its slot was (a Failed worker's may have gone):
            // else a later engine death leaves it Ready with a dead client forever.
            let worker = registry.get(&worker_id)?;
            let slot = ProbeSlot::of_worker(registry, &worker_id, worker.as_ref(), new, config);
            schedule_at(
                next_check,
                worker_id.clone(),
                slot,
                tokio::time::Instant::now(),
                false,
            );
            Some((worker_id, worker))
        }
        None => {
            debug!(worker_url = %Endpoint::redacted_str(&url), "Connect signal applied no transition");
            None
        }
    }
}

fn engine_id_may_be_stale(launched_status: WorkerStatus, worker: &dyn Worker) -> bool {
    match launched_status {
        WorkerStatus::Failed | WorkerStatus::NotReady => true,
        WorkerStatus::Pending => worker.kv_engine_id().is_none(),
        WorkerStatus::Ready => !worker.kv_engine_id_confirmed(),
        WorkerStatus::Draining => false,
    }
}

/// A server-info failure is an error here, so the caller tells a read that did not complete (retry
/// later) from an engine that reports no id.
async fn read_kv_engine_id(worker: &dyn Worker) -> Result<Option<String>, String> {
    let policy_current = || {
        is_tls_policy_current(worker)
            .then_some(())
            .ok_or_else(|| STALE_POOL_TLS_POLICY.to_string())
    };
    policy_current()?;
    let connected = match worker.engine_connector() {
        Some(connector) => {
            let runtime = worker.metadata().spec.runtime_type;
            let dial = EngineDial::for_worker(worker)?;
            connector
                .connect_grpc_with(&grpc_base_url(worker.base_url()), runtime, &dial)
                .await
        }
        None => Err(NO_ENGINE_CONNECTOR.to_string()),
    };
    let connection = connected.map_err(|e| format!("Failed to connect to gRPC: {e}"))?;
    policy_current()?;
    connection
        .kv_engine_id()
        .await
        .map_err(|e| format!("Failed to fetch gRPC server info: {e}"))
}

/// For tests, read the worker's KV engine id over gRPC through its connector: `Ok(None)` is an
/// engine that reports no id, `Err` a read that did not complete.
#[cfg(any(test, feature = "test-util"))]
pub async fn read_kv_engine_id_for_test(worker: &dyn Worker) -> Result<Option<String>, String> {
    read_kv_engine_id(worker).await
}

async fn refresh_kv_engine_id_after_recovery(worker: &Arc<dyn Worker>, timeout: Duration) {
    let spec = &worker.metadata().spec;
    if !matches!(spec.worker_type, WorkerType::Prefill | WorkerType::Decode)
        || *worker.connection_mode() != ConnectionMode::Grpc
        || spec.kv_connector.is_none()
    {
        return;
    }
    let read = tokio::time::timeout(timeout, read_kv_engine_id(worker.as_ref())).await;
    // A read that did not complete leaves the id unconfirmed, so the next probe retries.
    // A completed read confirms it, whether or not the engine reports an id.
    worker.set_kv_engine_id_confirmed(false);
    match read {
        Ok(Ok(Some(discovered))) => {
            let previous = worker.kv_engine_id();
            if worker.refresh_kv_engine_id(Some(discovered.clone())) {
                info!(
                    worker_url = %worker.redacted_url(),
                    ?previous,
                    discovered,
                    "Recovered PD worker reports a new KV engine id"
                );
            }
            worker.set_kv_engine_id_confirmed(true);
        }
        // A known id is kept, never cleared.
        Ok(Ok(None)) => {
            match worker.kv_engine_id() {
                Some(previous) => warn!(
                    worker_url = %worker.redacted_url(),
                    previous,
                    "Recovered PD worker reports no KV engine id; keeping the previous one"
                ),
                None => debug!(
                    worker_url = %worker.redacted_url(),
                    "PD worker reports no KV engine id; handoffs carry none"
                ),
            }
            worker.set_kv_engine_id_confirmed(true);
        }
        Ok(Err(error)) => warn!(
            worker_url = %worker.redacted_url(),
            %error,
            "Could not re-read the KV engine id of a recovered PD worker; keeping the previous one and retrying on the next probe"
        ),
        Err(_) => warn!(
            worker_url = %worker.redacted_url(),
            timeout_secs = timeout.as_secs(),
            "Re-reading the KV engine id of a recovered PD worker timed out; keeping the previous one and retrying on the next probe"
        ),
    }
}

fn labels_follow_the_engine<G: Generation>(
    registry: &WorkerRegistry<G>,
    worker_id: &WorkerId,
    worker: &Arc<dyn Worker>,
) -> bool {
    registry.origin_of(worker_id) == Some(WorkerOrigin::Local)
        && worker.metadata().spec.runtime_type != RuntimeType::External
}

async fn submit_label_refresh(worker: &Arc<dyn Worker>, job_queue: &dyn WorkerJobs) {
    let url = worker.url().to_string();
    let handed = job_queue
        .refresh_worker_labels(url.clone(), WorkerJobAsker::Health)
        .await;
    say_label_refresh(&url, handed);
}

fn say_label_refresh(url: &str, handed: Result<bool, String>) {
    match handed {
        Ok(true) => debug!(
            worker_url = %Endpoint::redacted_str(url),
            "Submitted a label refresh for a worker that came into service"
        ),
        Ok(false) => debug!(
            worker_url = %Endpoint::redacted_str(url),
            "A job for the worker is in flight; its label refresh runs when that job ends"
        ),
        Err(error) => warn!(
            worker_url = %Endpoint::redacted_str(url),
            %error,
            "Could not submit a label refresh for a worker that came into service"
        ),
    }
}

impl<G: Generation> HealthSink for WorkerRegistry<G> {
    fn probe_outcome(
        &self,
        worker_id: &WorkerId,
        passed: bool,
        revision: u64,
        launched: WorkerStatus,
    ) -> ProbeAnswer {
        let Some((status, transition)) =
            self.apply_if_revision(worker_id, revision, |current_worker| {
                let state = current_worker.runtime_state();
                let state = state.as_deref();
                if launched == WorkerStatus::Pending {
                    if let Some(state) = state {
                        state.total_pending_probes_increment();
                    }
                }
                let health_config = &current_worker.metadata().health_config;
                let status = state.map_or_else(|| current_worker.status(), WorkerRuntime::status);
                (
                    status,
                    compute_next_status(current_worker, state, passed, health_config),
                )
            })
        else {
            return ProbeAnswer::Stale;
        };
        match transition {
            Some((old, new)) => ProbeAnswer::Moved { old, new },
            None => ProbeAnswer::Stood(status),
        }
    }

    fn connected(
        &self,
        worker_id: &WorkerId,
        revision: u64,
    ) -> Option<(WorkerStatus, WorkerStatus)> {
        // Decided under the worker's lock: a worker its removal drains stays Draining,
        // and a signal queued before the mark does not put it back.
        self.apply_if_revision(worker_id, revision, |worker| {
            let leaving = worker.status() == WorkerStatus::Draining;
            ((), (!leaving).then_some(WorkerStatus::Ready))
        })?
        .1
    }
}

fn compute_next_status(
    worker: &Arc<dyn Worker>,
    state: Option<&WorkerRuntime>,
    probe_ok: bool,
    health_config: &HealthCheckConfig,
) -> Option<WorkerStatus> {
    let current_status = worker.status();
    let success_threshold = health_config.success_threshold as usize;
    let failure_threshold = health_config.failure_threshold as usize;
    let liveness_threshold = failure_threshold * 3;
    let max_pending_probes = failure_threshold * 10;

    if probe_ok {
        if let Some(state) = state {
            state.consecutive_failures_reset();
        }
        let successes = state.map_or(0, WorkerRuntime::consecutive_successes_increment);
        let needed = if current_status == WorkerStatus::Pending {
            1
        } else {
            success_threshold
        };

        if matches!(
            current_status,
            WorkerStatus::Pending | WorkerStatus::NotReady | WorkerStatus::Failed
        ) && successes >= needed
        {
            if let Some(state) = state {
                state.consecutive_successes_reset();
                state.total_pending_probes_reset();
            }
            return Some(WorkerStatus::Ready);
        }

        None
    } else {
        if let Some(state) = state {
            state.consecutive_successes_reset();
        }
        let failures = state.map_or(0, WorkerRuntime::consecutive_failures_increment);

        match current_status {
            WorkerStatus::Ready => {
                if failures >= failure_threshold {
                    if let Some(state) = state {
                        state.consecutive_failures_reset();
                    }
                    return Some(WorkerStatus::NotReady);
                }
            }
            WorkerStatus::NotReady => {
                if failures >= liveness_threshold {
                    if let Some(state) = state {
                        state.consecutive_failures_reset();
                    }
                    return Some(WorkerStatus::Failed);
                }
            }
            WorkerStatus::Pending => {
                if state.map_or(0, WorkerRuntime::total_pending_probes) >= max_pending_probes {
                    if let Some(state) = state {
                        state.consecutive_failures_reset();
                    }
                    return Some(WorkerStatus::Failed);
                }
            }
            WorkerStatus::Failed | WorkerStatus::Draining => {
                // Failed is removed by `--remove-unhealthy-workers`, else stays probed so a
                // restart is noticed; Draining is removed by the discovery drain timer.
            }
        }

        None
    }
}

/// Failed mesh-imported workers stay registered under every scope: the live CRDT key re-imports a
/// locally removed one on the next reconcile, churning forever.
fn removable_on_failure(
    origin: Option<WorkerOrigin>,
    scope: UnhealthyRemovalScope,
    is_discovered: impl FnOnce() -> bool,
) -> bool {
    if origin == Some(WorkerOrigin::Mesh) {
        return false;
    }
    match scope {
        UnhealthyRemovalScope::Disabled => false,
        UnhealthyRemovalScope::AllLocal => true,
        UnhealthyRemovalScope::DiscoveryOwned => is_discovered(),
    }
}

fn should_remove_failed<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    worker_id: &WorkerId,
    scope: UnhealthyRemovalScope,
) -> bool {
    removable_on_failure(registry.origin_of(worker_id), scope, || {
        registry.get(worker_id).is_some_and(|worker| {
            worker
                .metadata()
                .spec
                .labels
                .contains_key(DISCOVERY_PROVIDER_LABEL)
        })
    })
}

async fn submit_removal_once<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    removal: &RemovalCandidate,
    job_queue: &dyn WorkerJobs,
    scope: UnhealthyRemovalScope,
    pending_removals: &mut HashMap<WorkerId, u64>,
) {
    if pending_removals.get(&removal.worker_id) == Some(&removal.expected_revision) {
        return;
    }
    if submit_removal_job(
        registry,
        &removal.worker_id,
        &removal.url,
        removal.expected_revision,
        job_queue,
        scope,
    )
    .await
    {
        pending_removals.insert(removal.worker_id.clone(), removal.expected_revision);
    }
}

async fn submit_removal_job<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    worker_id: &WorkerId,
    worker_url: &str,
    expected_revision: u64,
    job_queue: &dyn WorkerJobs,
    scope: UnhealthyRemovalScope,
) -> bool {
    if !should_remove_failed(registry, worker_id, scope) {
        debug!(
            worker_id = %worker_id.as_str(),
            ?scope,
            "skipping removal of a failed worker outside the removal scope \
             (mesh-imported, or not discovered under the discovery default)"
        );
        return false;
    }
    let url = worker_url.to_string();
    warn!(
        worker_id = %worker_id.as_str(),
        worker_url = %Endpoint::redacted_str(&url),
        expected_revision,
        "Removing failed worker from registry"
    );
    match job_queue
        .remove_worker(
            url.clone(),
            worker_id,
            expected_revision,
            WorkerJobAsker::Health,
        )
        .await
    {
        Ok(()) => true,
        Err(e) => {
            say_removal_refused(&url, &e);
            false
        }
    }
}

fn say_removal_refused(url: &str, error: &str) {
    error!(
        worker_url = %Endpoint::redacted_str(url),
        error = %error,
        "Failed to submit worker removal job"
    );
}

impl WorkerManager {
    pub fn get_worker_urls<G: Generation>(registry: &Arc<WorkerRegistry<G>>) -> Vec<String> {
        registry
            .get_all()
            .iter()
            .map(|w| w.url().to_string())
            .collect()
    }

    /// Mask an unmatched profile target without misreading `userinfo@<digits>` as a DP rank; of the
    /// authority-only targets, only a registered, credential-free DP base keeps its `@rank` suffix.
    fn redact_unmatched_profile_url<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
        url: &str,
    ) -> String {
        let trimmed = url.trim();
        if let Some((base, rank)) = trimmed.rsplit_once('@') {
            let valid_rank =
                rank.bytes().all(|b| b.is_ascii_digit()) && rank.parse::<usize>().is_ok();
            if valid_rank && !base.contains(['?', '#']) {
                if let Ok(base_endpoint) = Endpoint::parse_unranked(base) {
                    if !base_endpoint.has_credentials() && worker_registry.has_ranked_dp_base(base)
                    {
                        return format!("{}@{rank}", base_endpoint.redacted());
                    }
                }
            }
        }
        Endpoint::redacted_str_unmatched(trimmed)
    }

    /// Flush the cache on every worker that takes it (a ZMQ worker without admin calls is skipped);
    /// the result names workers by redacted URL.
    pub async fn flush_cache_all<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
    ) -> FlushCacheResult {
        Self::flush_cache_all_with_keys(worker_registry).await.0
    }

    fn map_grpc_admin(
        ranks: Vec<(String, String)>,
        operation: &str,
        outcome: Result<AdminAnswer, tonic::Status>,
    ) -> AdminGroupOutcome {
        let (mut ok, mut err) = (Vec::new(), Vec::new());
        for pair in ranks {
            match admin_grpc_result(&pair.1, operation, outcome.clone()) {
                Ok(()) => ok.push(pair),
                Err(e) => {
                    let msg = e.display_redacted(&pair.1, &pair.0);
                    err.push((pair.0, msg));
                }
            }
        }
        (ok, err)
    }

    fn worker_url_pairs(members: &[Arc<dyn Worker>]) -> Vec<(String, String)> {
        members
            .iter()
            .map(|w| (w.redacted_url().to_string(), w.url().to_string()))
            .collect()
    }

    fn log_dropped_rank_errors(operation: &str, per_rank: &[(String, String)]) {
        for (worker_url, error) in per_rank {
            warn!(
                operation = %operation,
                worker_url = %worker_url,
                error = %error,
                "admin call fell back past rank error"
            );
        }
    }

    /// One admin call per DP engine: ranked workers share their rank-free base URL; an unranked
    /// worker is its own group.
    fn admin_group_key(worker: &dyn Worker) -> (bool, String) {
        let ranked = worker.dp_rank().is_some();
        let addr = if ranked {
            worker.base_url()
        } else {
            worker.url()
        };
        (ranked, addr.to_string())
    }

    async fn admin_direct_group(
        mode: ConnectionMode,
        mut members: Vec<Arc<dyn Worker>>,
        op: &AdminOp<'_>,
    ) -> AdminGroupOutcome {
        members.sort_by_key(|w| w.dp_rank());
        match mode {
            ConnectionMode::Http => Self::admin_http_group(members, op).await,
            ConnectionMode::Grpc | ConnectionMode::Zmq => Self::admin_grpc_group(members, op).await,
        }
    }

    async fn admin_http_group(
        members: Vec<Arc<dyn Worker>>,
        op: &AdminOp<'_>,
    ) -> AdminGroupOutcome {
        let operation = op.operation();
        let route = op.http_route();
        let timeout = op.http_timeout();
        let pairs = Self::worker_url_pairs(&members);
        let body = match op.http_body() {
            Ok(body) => body,
            Err(reason) => {
                return (
                    Vec::new(),
                    pairs
                        .into_iter()
                        .map(|(redacted, raw)| {
                            let err = engine_admin::failed(&raw, operation, reason.to_string());
                            let msg = err.display_redacted(&raw, &redacted);
                            (redacted, msg)
                        })
                        .collect(),
                );
            }
        };
        let mut per_rank = Vec::with_capacity(members.len());
        let mut tried_rank: Vec<(Arc<reqwest::Client>, Option<String>, String, String)> =
            Vec::new();
        for (worker, (redacted, raw)) in members.into_iter().zip(pairs.iter()) {
            let client = match try_http_client(worker.as_ref()) {
                Ok(c) => c,
                Err(cause) => {
                    let err = engine_admin::failed(raw, operation, cause.to_string());
                    per_rank.push((redacted.clone(), err.display_redacted(raw, redacted)));
                    continue;
                }
            };
            let api_key = worker.api_key().cloned();
            let endpoint = worker.endpoint_url(route);
            if let Some((_, _, _, prior_err)) = tried_rank
                .iter()
                .find(|(c, k, ep, _)| Arc::ptr_eq(c, &client) && *k == api_key && *ep == endpoint)
            {
                per_rank.push((redacted.clone(), prior_err.clone()));
                continue;
            }
            drop(worker);
            match admin_http_post_classified(
                &client,
                endpoint.clone(),
                api_key.as_ref(),
                body,
                operation,
                timeout,
            )
            .await
            {
                Ok(()) => {
                    Self::log_dropped_rank_errors(operation, &per_rank);
                    return (pairs, Vec::new());
                }
                Err(AdminHttpPostError::RankLocal(e)) => {
                    let msg = e.display_redacted(raw, redacted);
                    tried_rank.push((client, api_key, endpoint, msg.clone()));
                    per_rank.push((redacted.clone(), msg));
                }
                Err(AdminHttpPostError::Terminal(e)) => {
                    Self::log_dropped_rank_errors(operation, &per_rank);
                    return (
                        Vec::new(),
                        pairs
                            .into_iter()
                            .map(|(r, raw)| {
                                let msg = e.display_redacted(&raw, &r);
                                (r, msg)
                            })
                            .collect(),
                    );
                }
            }
        }
        (Vec::new(), per_rank)
    }

    fn is_grpc_policy_refusal(status: &tonic::Status) -> bool {
        let mut source = std::error::Error::source(status);
        while let Some(err) = source {
            if err.is::<GrpcPolicyRefusal>() {
                return true;
            }
            source = err.source();
        }
        false
    }

    async fn admin_grpc_group(
        mut members: Vec<Arc<dyn Worker>>,
        op: &AdminOp<'_>,
    ) -> AdminGroupOutcome {
        let operation = op.operation();
        // Try already-connected ranks first so an unready rank never triggers an extra dial.
        members.sort_by_key(|w| (w.engine_connection_if_initialized().is_none(), w.dp_rank()));
        let pairs = Self::worker_url_pairs(&members);
        let mut per_rank = Vec::with_capacity(members.len());
        let mut tried_dials: Vec<(_, _, Option<Option<String>>, String)> = Vec::new();
        let mut tried_auth_clients: Vec<(Arc<dyn EngineConnection>, tonic::Status)> = Vec::new();
        let mut tried_auth_dials: Vec<(Arc<dyn EngineConnector>, Option<String>, tonic::Status)> =
            Vec::new();
        for (worker, (redacted, raw)) in members.into_iter().zip(pairs.iter()) {
            let was_uninitialized = worker.engine_connection_if_initialized().is_none();
            let connector = worker.engine_connector();
            let runtime = worker.metadata().spec.runtime_type;
            let api_key = worker.api_key().cloned();
            if was_uninitialized {
                if let Some(ref conn) = connector {
                    if let Some((_, _, _, prior_reason)) =
                        tried_dials.iter().find(|(c, rt, k, _)| {
                            Arc::ptr_eq(c, conn)
                                && *rt == runtime
                                && k.as_ref().is_none_or(|prior| *prior == api_key)
                        })
                    {
                        let err = WorkerError::ConnectionFailed {
                            url: raw.clone(),
                            reason: prior_reason.clone(),
                        };
                        per_rank.push((redacted.clone(), err.display_redacted(raw, redacted)));
                        continue;
                    }
                    if let Some((_, _, prior_status)) = tried_auth_dials
                        .iter()
                        .find(|(c, k, _)| Arc::ptr_eq(c, conn) && *k == api_key)
                    {
                        let err = engine_admin::failed(raw, operation, prior_status.to_string());
                        per_rank.push((redacted.clone(), err.display_redacted(raw, redacted)));
                        continue;
                    }
                }
            }
            let client = match worker
                .engine_connection()
                .await
                .and_then(|c| admin_backend_client(raw, operation, c))
            {
                Ok(c) => c,
                Err(e) => {
                    if let WorkerError::ConnectionFailed { ref reason, .. } = e {
                        if was_uninitialized
                            && reason.starts_with(GRPC_CONNECT_FAILED)
                            && !reason.contains(NO_ENGINE_CONNECTOR)
                        {
                            if let (Some(conn), Some(detail)) =
                                (connector, reason.strip_prefix(GRPC_CONNECT_FAILED))
                            {
                                let key = (!conn.is_key_independent_connect_failure(detail))
                                    .then_some(api_key);
                                tried_dials.push((conn, runtime, key, reason.clone()));
                            }
                        }
                    }
                    per_rank.push((redacted.clone(), e.display_redacted(raw, redacted)));
                    continue;
                }
            };
            drop(worker);
            if let Some((_, prior_status)) = tried_auth_clients
                .iter()
                .find(|(c, _)| Arc::ptr_eq(c, &client))
            {
                let err = engine_admin::failed(raw, operation, prior_status.to_string());
                per_rank.push((redacted.clone(), err.display_redacted(raw, redacted)));
                continue;
            }
            let outcome = op.call_grpc(client.as_ref()).await;
            if let Err(ref status) = outcome {
                if Self::is_grpc_policy_refusal(status) {
                    let err = engine_admin::failed(raw, operation, status.to_string());
                    per_rank.push((redacted.clone(), err.display_redacted(raw, redacted)));
                    continue;
                }
                if matches!(
                    status.code(),
                    Code::Unauthenticated | Code::PermissionDenied
                ) {
                    let err = engine_admin::failed(raw, operation, status.to_string());
                    tried_auth_clients.push((client, status.clone()));
                    if was_uninitialized {
                        if let Some(conn) = connector {
                            tried_auth_dials.push((conn, api_key, status.clone()));
                        }
                    }
                    per_rank.push((redacted.clone(), err.display_redacted(raw, redacted)));
                    continue;
                }
            }
            Self::log_dropped_rank_errors(operation, &per_rank);
            return Self::map_grpc_admin(pairs, operation, outcome);
        }
        (Vec::new(), per_rank)
    }

    /// As [`Self::flush_cache_all`], plus the raw URLs of the workers that succeeded.
    pub async fn flush_cache_all_with_keys<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
    ) -> (FlushCacheResult, Vec<String>) {
        let all_workers = worker_registry.get_all();
        let total_workers = all_workers.len();
        let http_workers = all_workers
            .iter()
            .filter(|w| matches!(w.connection_mode(), ConnectionMode::Http))
            .count();
        let op = AdminOp::Flush;
        let mut direct: HashMap<_, Vec<Arc<dyn Worker>>> = HashMap::new();
        let mut zmq = HashMap::new();
        let mut prefailed = Vec::new();
        let mut zmq_skipped = 0usize;
        for worker in all_workers {
            match *worker.connection_mode() {
                ConnectionMode::Zmq => match worker.engine_connection().await {
                    Ok(Some(client)) if client.carries_admin_calls() => {
                        let names = (worker.redacted_url().to_string(), worker.url().to_string());
                        let key = Arc::as_ptr(&client).cast::<()>().addr();
                        zmq.entry(key).or_insert((client, Vec::new())).1.push(names);
                    }
                    Ok(Some(_)) => zmq_skipped += 1,
                    Ok(None) => {
                        let raw = worker.url();
                        let redacted = worker.redacted_url().to_string();
                        let err = no_backend_client(raw, op.operation());
                        let msg = err.display_redacted(raw, &redacted);
                        prefailed.push((redacted, msg));
                    }
                    Err(e) => {
                        let redacted = worker.redacted_url().to_string();
                        let msg = e.display_redacted(worker.url(), &redacted);
                        prefailed.push((redacted, msg));
                    }
                },
                mode @ (ConnectionMode::Http | ConnectionMode::Grpc) => {
                    direct
                        .entry((mode, Self::admin_group_key(worker.as_ref())))
                        .or_default()
                        .push(worker);
                }
            }
        }
        let eligible = total_workers - zmq_skipped;
        let grpc_workers = total_workers - http_workers - zmq_skipped;

        if eligible == 0 {
            let message = if zmq_skipped > 0 {
                format!(
                    "No cache-flush-capable workers available \
                     ({zmq_skipped} ZMQ workers skipped: no cache-flush RPC)"
                )
            } else {
                "No workers available for cache flush".to_string()
            };
            info!("{}", message);
            let result = FlushCacheResult {
                successful: vec![],
                failed: vec![],
                total_workers,
                http_workers,
                grpc_workers,
                zmq_workers: zmq_skipped,
                message,
            };
            return (result, Vec::new());
        }

        info!(
            "Flushing cache on {} workers ({} HTTP, {} gRPC, {} ZMQ skipped)",
            eligible, http_workers, grpc_workers, zmq_skipped
        );

        // One flush per DP engine (or shared ZMQ handle); all groups share MAX_CONCURRENT.
        let op_ref = &op;
        let flushes: Vec<_> = direct
            .into_iter()
            .map(|((mode, _), members)| {
                futures::future::Either::Left(async move {
                    Self::admin_direct_group(mode, members, op_ref).await
                })
            })
            .chain(zmq.into_values().map(|(c, ranks)| {
                futures::future::Either::Right(async move {
                    Self::map_grpc_admin(
                        ranks,
                        op_ref.operation(),
                        op_ref.call_grpc(c.as_ref()).await,
                    )
                })
            }))
            .collect();
        let outcomes: Vec<_> = stream::iter(flushes)
            .buffer_unordered(MAX_CONCURRENT)
            .collect()
            .await;
        let mut ok_pairs = Vec::new();
        let mut failed = prefailed;
        for (ok, err) in outcomes {
            ok_pairs.extend(ok);
            failed.extend(err);
        }
        let (successful, successful_keys): (Vec<String>, Vec<String>) =
            ok_pairs.into_iter().unzip();

        let mut message = if failed.is_empty() {
            format!(
                "Successfully flushed cache on all {} workers",
                successful.len()
            )
        } else {
            format!(
                "Cache flush: {} succeeded, {} failed",
                successful.len(),
                failed.len()
            )
        };
        if zmq_skipped > 0 {
            message.push_str(&format!(
                " ({zmq_skipped} ZMQ workers skipped: no cache-flush RPC)"
            ));
        }

        info!("{}", message);

        let result = FlushCacheResult {
            successful,
            failed,
            total_workers,
            http_workers,
            grpc_workers,
            zmq_workers: zmq_skipped,
            message,
        };
        (result, successful_keys)
    }

    /// Start a profiling run on all workers, or only on the one matching `worker_url`; the result
    /// names workers by redacted URL.
    pub async fn start_profile_all<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
        options: &ProfileOptions,
        worker_url: Option<&str>,
    ) -> ProfileResult {
        Self::admin_profile(worker_registry, worker_url, Some(options)).await
    }

    /// Stop the in-flight profiling run on all workers, or only on the one matching `worker_url`;
    /// the result names workers by redacted URL.
    pub async fn stop_profile_all<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
        worker_url: Option<&str>,
    ) -> ProfileResult {
        Self::admin_profile(worker_registry, worker_url, None).await
    }

    async fn admin_profile<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
        worker_url: Option<&str>,
        options: Option<&ProfileOptions>,
    ) -> ProfileResult {
        let workers = match worker_url {
            Some(url) => {
                let exact = |key: &str| worker_registry.get_by_url(key).filter(|w| w.url() == key);
                let trimmed = url.trim();
                let Some(worker) =
                    exact(url).or_else(|| (trimmed != url).then_some(trimmed).and_then(exact))
                else {
                    return ProfileResult {
                        successful: vec![],
                        failed: vec![],
                        total_workers: 0,
                        message: format!(
                            "No worker matching url '{}'",
                            Self::redact_unmatched_profile_url(worker_registry, trimmed)
                        ),
                    };
                };
                vec![worker]
            }
            None => worker_registry.get_all(),
        };
        let total_workers = workers.len();

        if workers.is_empty() {
            return ProfileResult {
                successful: vec![],
                failed: vec![],
                total_workers,
                message: "No workers available for profiling".to_string(),
            };
        }

        let (verb, op) = match options {
            Some(options) => (
                &PROFILE_START,
                AdminOp::StartProfile {
                    options,
                    http_body: serde_json::to_value(options)
                        .map_err(|e| format!("failed to serialize profile options: {e}")),
                },
            ),
            None => (&PROFILE_STOP, AdminOp::StopProfile),
        };

        info!("{} profiling on {} workers", verb.doing, total_workers);

        let mut direct: HashMap<_, Vec<Arc<dyn Worker>>> = HashMap::new();
        let mut zmq = HashMap::new();
        let mut failed = Vec::new();
        for worker in workers {
            match *worker.connection_mode() {
                ConnectionMode::Zmq => {
                    let redacted = worker.redacted_url().to_string();
                    let raw = worker.url().to_string();
                    match worker
                        .engine_connection()
                        .await
                        .and_then(|conn| admin_backend_client(&raw, op.operation(), conn))
                    {
                        Ok(client) => {
                            let key = Arc::as_ptr(&client).cast::<()>().addr();
                            zmq.entry(key)
                                .or_insert((client, Vec::new()))
                                .1
                                .push((redacted, raw));
                        }
                        Err(e) => {
                            let err = e.display_redacted(&raw, &redacted);
                            failed.push((redacted, err));
                        }
                    }
                }
                mode @ (ConnectionMode::Http | ConnectionMode::Grpc) => {
                    direct
                        .entry((mode, Self::admin_group_key(worker.as_ref())))
                        .or_default()
                        .push(worker);
                }
            }
        }

        // One profile call per DP engine (or shared ZMQ handle); all groups share MAX_CONCURRENT.
        let op_ref = &op;
        let calls: Vec<_> = direct
            .into_iter()
            .map(|((mode, _), members)| {
                futures::future::Either::Left(async move {
                    Self::admin_direct_group(mode, members, op_ref).await
                })
            })
            .chain(zmq.into_values().map(|(client, ranks)| {
                futures::future::Either::Right(async move {
                    let outcome = op_ref.call_grpc(client.as_ref()).await;
                    Self::map_grpc_admin(ranks, op_ref.operation(), outcome)
                })
            }))
            .collect();

        let outcomes: Vec<_> = stream::iter(calls)
            .buffer_unordered(MAX_CONCURRENT)
            .collect()
            .await;
        let mut successful = Vec::new();
        for (ok, err) in outcomes {
            successful.extend(ok.into_iter().map(|(redacted, _)| redacted));
            failed.extend(err);
        }

        let message = if failed.is_empty() {
            format!(
                "Successfully {} profiling on all {} workers",
                verb.done,
                successful.len()
            )
        } else {
            format!(
                "Profile {}: {} succeeded, {} failed",
                verb.call,
                successful.len(),
                failed.len()
            )
        };

        info!("{}", message);

        ProfileResult {
            successful,
            failed,
            total_workers,
            message,
        }
    }

    /// A rank names its worker by the masked address: the route is public, and a registered address
    /// may carry a password or a token.
    pub fn fleet_loads<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
        snapshot: &LoadSnapshot,
        model_id: Option<&str>,
        version: &str,
    ) -> WorkerLoadResponse {
        let mut workers = worker_registry.get_all();
        workers.sort_by(|a, b| a.url().cmp(b.url()));

        let now = tokio::time::Instant::now().into_std();
        let (mut loads, mut rank_count) = (Vec::new(), 0);
        for worker in workers {
            if model_id.is_some_and(|model| !worker.supports_model(model)) {
                continue;
            }
            let Some((report, sampled_at, _, rank_fresh_at)) =
                snapshot.report_with_revision(worker.url())
            else {
                continue;
            };
            let worker_type = worker.worker_type().to_string();
            rank_count += usize::try_from(report.dp_rank_count)
                .unwrap_or(0)
                .max(report.loads.len());
            for (i, rank) in report.loads.iter().enumerate() {
                if rank.verdict_excluded {
                    continue;
                }
                let mut row = SchedulerLoadSnapshot {
                    worker: Some(worker.redacted_url().to_string()),
                    worker_type: Some(worker_type.clone()),
                    ..rank.clone()
                };
                let from = rank_fresh_at
                    .and_then(|fresh| fresh.get(i).copied().flatten())
                    .or(row.sampled_at)
                    .unwrap_or(sampled_at);
                row.rebase_prefill_work(from, now);
                let elapsed_ns = now.saturating_duration_since(from).as_nanos();
                let elapsed_ms = u32::try_from(elapsed_ns.div_ceil(1_000_000)).unwrap_or(u32::MAX);
                for value in &mut row.values {
                    if let Some(age) = &mut value.age_ms {
                        *age = age.saturating_add(elapsed_ms);
                    }
                }
                if let Some(age) = &mut row.kept_used_tokens_age_ms {
                    *age = age.saturating_add(elapsed_ms);
                }
                if let Some(age) = &mut row.kept_total_tokens_age_ms {
                    *age = age.saturating_add(elapsed_ms);
                }
                row.sampled_at = Some(now);
                loads.push(row);
            }
        }

        WorkerLoadResponse {
            timestamp: Utc::now().to_rfc3339(),
            version: version.to_string(),
            dp_rank_count: i32::try_from(rank_count).unwrap_or(i32::MAX),
            aggregate: EngineAggregateMetricsSnapshot::from_ranks(&loads),
            loads,
            sampled_at: Some(now),
            dp_rank_count_unverified: false,
            source: LoadReportSource::Poll,
        }
    }

    /// The aggregator refuses two series with one label set, so registrations sharing a masked
    /// address are tried in URL order, one per round, until one answers or a non-401/403 failure
    /// closes it.
    pub async fn get_engine_metrics<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
    ) -> EngineMetricsResult {
        let workers = worker_registry.get_all();

        if workers.is_empty() {
            return EngineMetricsResult::Err("No available workers".to_string());
        }

        let mut seen = HashSet::new();
        let mut named = HashSet::new();
        let mut not_scraped = String::new();
        let mut registrations: BTreeMap<String, Vec<Arc<dyn Worker>>> = BTreeMap::new();
        for worker in workers {
            let base_url = worker.base_url().to_string();
            if !seen.insert(base_url.clone()) {
                continue;
            }
            let address = Endpoint::redacted_url(&base_url);
            if *worker.connection_mode() == ConnectionMode::Http {
                registrations.entry(address).or_default().push(worker);
            } else if named.insert(address.clone()) {
                not_scraped.push_str(&format!(
                    "# not scraped: {address} ({} worker): /engine_metrics aggregates the HTTP workers' /metrics\n",
                    worker.connection_mode()
                ));
            }
        }

        if registrations.is_empty() {
            return EngineMetricsResult::Ok(format!(
                "# no HTTP worker registered: /engine_metrics aggregates the HTTP workers' /metrics\n{not_scraped}"
            ));
        }
        for same_address in registrations.values_mut() {
            same_address.sort_by(|a, b| a.base_url().cmp(b.base_url()));
        }

        let mut metric_packs = Vec::new();
        let mut outcome: HashMap<String, ScrapeOutcome> = HashMap::new();
        for round in 0.. {
            let targets: Vec<Arc<dyn Worker>> = registrations
                .iter()
                .filter(|(address, _)| !outcome.contains_key(*address))
                .filter_map(|(_, same_address)| same_address.get(round).cloned())
                .collect();
            if targets.is_empty() {
                break;
            }
            for resp in fan_out(&targets, "metrics", reqwest::Method::GET).await {
                let address = Endpoint::redacted_url(&resp.url);
                let registration = round + 1;
                let of = registrations.get(&address).map_or(1, Vec::len);
                match resp.result {
                    Ok(response) if response.status().is_success() => match response.text().await {
                        Ok(text) => {
                            outcome.insert(address.clone(), ScrapeOutcome::Answered(registration));
                            metric_packs.push(MetricPack {
                                labels: vec![("worker_addr".into(), address)],
                                metrics_text: text,
                            });
                        }
                        Err(error) => {
                            warn!(
                                worker_url = %address,
                                registration,
                                of,
                                error = ?error.without_url(),
                                "GET /metrics of an HTTP worker answered but its body was not read"
                            );
                            outcome.insert(address, ScrapeOutcome::Closed(registration));
                        }
                    },
                    Ok(response) => {
                        let status = response.status();
                        warn!(
                            worker_url = %address,
                            registration,
                            of,
                            %status,
                            "GET /metrics of an HTTP worker failed"
                        );
                        if !matches!(status, StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN) {
                            outcome.insert(address, ScrapeOutcome::Closed(registration));
                        }
                    }
                    Err(FanOutError::Request(error)) => {
                        warn!(
                            worker_url = %address,
                            registration,
                            of,
                            error = ?error.without_url(),
                            "GET /metrics of an HTTP worker failed"
                        );
                        outcome.insert(address, ScrapeOutcome::Closed(registration));
                    }
                    Err(FanOutError::Client(reason)) => {
                        warn!(
                            worker_url = %address,
                            registration,
                            of,
                            %reason,
                            "GET /metrics of an HTTP worker skipped: worker HTTP client unavailable"
                        );
                        outcome.insert(address, ScrapeOutcome::Closed(registration));
                    }
                }
            }
        }
        for (address, same_address) in &registrations {
            let of = same_address.len();
            match outcome.get(address) {
                Some(ScrapeOutcome::Answered(registration)) if of > 1 => not_scraped.push_str(&format!(
                    "# scraped once: {address} ({of} registrations under other credentials, tried in URL order): registration {registration} answered\n"
                )),
                Some(ScrapeOutcome::Answered(_)) => {}
                Some(ScrapeOutcome::Closed(registration)) if of > 1 => not_scraped.push_str(&format!(
                    "# not scraped: {address} ({of} registrations under other credentials): registration {registration} failed and closed the address, only a 401 or 403 tries the next\n"
                )),
                None if of > 1 => not_scraped.push_str(&format!(
                    "# not scraped: {address} ({of} registrations under other credentials, tried in URL order): none answered\n"
                )),
                Some(ScrapeOutcome::Closed(_)) | None => not_scraped.push_str(&format!(
                    "# not scraped: {address}: GET /metrics failed\n"
                )),
            }
        }

        if metric_packs.is_empty() {
            return EngineMetricsResult::Err("All backend requests failed".to_string());
        }

        match metrics_aggregator::aggregate_metrics(metric_packs) {
            Ok(mut text) => {
                if !not_scraped.is_empty() {
                    if !text.ends_with('\n') {
                        text.push('\n');
                    }
                    text.push_str(&not_scraped);
                }
                EngineMetricsResult::Ok(text)
            }
            Err(e) => EngineMetricsResult::Err(format!("Failed to aggregate metrics: {e}")),
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod local_dial_abort_tests {
    use super::*;
    use crate::{
        common_proto::KvEventBatch,
        connection::engine::{HealthAnswer, LoadRecordStream, NoConnector, ZmqLink},
        identity::builder::BasicWorkerBuilder,
        registry::{RoutingSnapshot, WorkerRegistry},
    };

    #[derive(Debug)]
    struct ScriptedHealthEngine(tonic::Status);

    #[async_trait::async_trait]
    impl EngineConnection for ScriptedHealthEngine {
        fn carries_admin_calls(&self) -> bool {
            false
        }
        fn is_alive(&self) -> bool {
            true
        }
        async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
            Err(self.0.clone())
        }
        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            Err(tonic::Status::unimplemented("unscripted"))
        }
        async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unscripted"))
        }
        async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unscripted"))
        }
        async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unscripted"))
        }
        async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            Err(tonic::Status::unimplemented("unscripted"))
        }
        async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            Err(tonic::Status::unimplemented("unscripted"))
        }
        async fn subscribe_kv_events(
            &self,
            _: u64,
        ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
            Err(tonic::Status::unimplemented("unscripted"))
        }
        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
            Err(tonic::Status::unimplemented("unscripted"))
        }
    }

    #[async_trait::async_trait]
    impl EngineConnector for ScriptedHealthEngine {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            Ok(Arc::new(Self(self.0.clone())))
        }
        async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("grpc only".into())
        }
        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    fn make_worker(url: &str, status: tonic::Status, initial: WorkerStatus) -> Arc<dyn Worker> {
        let w = Arc::new(
            BasicWorkerBuilder::<NoConnector>::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(HealthCheckConfig {
                    failure_threshold: 1,
                    timeout_secs: 5,
                    ..Default::default()
                })
                .engine_connector(Arc::new(ScriptedHealthEngine(status)))
                .build(),
        );
        w.set_status(initial);
        w
    }

    #[tokio::test(start_paused = true)]
    async fn local_dial_abort_health_probe_is_skipped_and_preserves_counters_and_status() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let abort =
            liveness::local_dial_abort_status("127.0.0.1:1", "dial ended without an outcome");
        let ready = make_worker(
            "grpc://abort-ready.invalid:50051",
            abort.clone(),
            WorkerStatus::Ready,
        );
        let ready_id = registry.register(Arc::clone(&ready)).expect("register");
        let ready_rev = ready.revision();

        let probe_result = ready.check_health_async().await;
        let answer = apply_probe_completion(
            &registry,
            registry.as_ref(),
            ProbeCompletion {
                worker_id: ready_id.clone(),
                worker: Arc::clone(&ready),
                expected_revision: ready_rev,
                launched_status: WorkerStatus::Ready,
                launched_at: tokio::time::Instant::now(),
                probe_result,
                probe_contact: None,
                http2_downgraded: false,
            },
            None,
            None,
        )
        .await;
        assert_eq!(answer, ProbeAnswer::Stood(WorkerStatus::Ready));
        assert_eq!(ready.status(), WorkerStatus::Ready);
        assert_eq!(ready.runtime_state().unwrap().consecutive_failures(), 0);

        let stale = apply_probe_completion(
            &registry,
            registry.as_ref(),
            ProbeCompletion {
                worker_id: ready_id.clone(),
                worker: Arc::clone(&ready),
                expected_revision: ready_rev + 1,
                launched_status: WorkerStatus::Ready,
                launched_at: tokio::time::Instant::now(),
                probe_result: ready.check_health_async().await,
                probe_contact: None,
                http2_downgraded: false,
            },
            None,
            None,
        )
        .await;
        assert_eq!(stale, ProbeAnswer::Stale);

        let pending = make_worker(
            "grpc://abort-pending.invalid:50051",
            abort,
            WorkerStatus::Pending,
        );
        let pending_id = registry.register(Arc::clone(&pending)).expect("register");
        let pending_ans = apply_probe_completion(
            &registry,
            registry.as_ref(),
            ProbeCompletion {
                worker_id: pending_id,
                worker: Arc::clone(&pending),
                expected_revision: pending.revision(),
                launched_status: WorkerStatus::Pending,
                launched_at: tokio::time::Instant::now(),
                probe_result: pending.check_health_async().await,
                probe_contact: None,
                http2_downgraded: false,
            },
            None,
            None,
        )
        .await;
        assert_eq!(pending_ans, ProbeAnswer::Stood(WorkerStatus::Pending));
        assert_eq!(pending.status(), WorkerStatus::Pending);
        assert_eq!(pending.runtime_state().unwrap().total_pending_probes(), 0);

        let msg = "127.0.0.1:1: dial ended without an outcome";
        let mut unmarked = tonic::Status::unavailable(msg);
        unmarked.set_source(Arc::new(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            std::io::Error::other(msg),
        )));
        for (url, status) in [
            (
                "grpc://wire-fail.invalid:50051",
                tonic::Status::unavailable(msg),
            ),
            ("grpc://unmarked-fail.invalid:50051", unmarked),
        ] {
            let w = make_worker(url, status, WorkerStatus::Ready);
            let id = registry.register(Arc::clone(&w)).expect("register");
            let ans = apply_probe_completion(
                &registry,
                registry.as_ref(),
                ProbeCompletion {
                    worker_id: id,
                    worker: Arc::clone(&w),
                    expected_revision: w.revision(),
                    launched_status: WorkerStatus::Ready,
                    launched_at: tokio::time::Instant::now(),
                    probe_result: w.check_health_async().await,
                    probe_contact: None,
                    http2_downgraded: false,
                },
                None,
                None,
            )
            .await;
            assert_eq!(
                ans,
                ProbeAnswer::Moved {
                    old: WorkerStatus::Ready,
                    new: WorkerStatus::NotReady,
                },
                "{url} must still demote ready worker"
            );
            assert_eq!(w.status(), WorkerStatus::NotReady);
        }
    }
}
