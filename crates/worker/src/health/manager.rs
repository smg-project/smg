//! The worker fleet's lifecycle: the health probe schedule, the status
//! state machine the probes drive, the removal of failed workers, and the
//! admin fan-outs (cache flush, profiling, engine metrics, fleet loads).
//!
//! The schedule is one deadline per probed worker. Every slot a worker is
//! given comes from one decision, `ProbeSlot::of`: what the schedule does
//! with a worker of a given status under the manager's configuration (a
//! removed worker's slot and the lag recovery's rebuild are the only writes
//! beside it). A worker's deadline is re-armed when its probe launches, and
//! on its completion only to bring the next read of a demoted worker whose
//! probe just passed to a probe's timeout from now (its return is
//! consecutive reads, not consecutive intervals); `in_flight` keeps a slow
//! probe from being joined by a second one.
//!
//! What a probe's outcome or a connect signal does to a worker's status
//! crosses the port of [`super::port`]: this loop is the port's collector.
//! It says the fact to a [`HealthSink`], and what the fact did to the status
//! is the sink's answer. The schedule still reads the status on the worker
//! object (the places are on the trait). The registry's impl of the port,
//! further down, is the state machine.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    future::Future,
    ops::{Bound, ControlFlow},
    pin::Pin,
    sync::Arc,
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
use tracing::{debug, error, info, warn};

use crate::{
    connection::{engine::NO_ENGINE_CONNECTOR, http_client::STALE_POOL_TLS_POLICY},
    health::{
        liveness,
        port::{HealthSink, ProbeAnswer},
    },
    identity::{
        basic::{
            is_tls_policy_current, try_http_client, ConnectionMode, RuntimeType, Worker,
            WorkerType, WorkerTypeExt,
        },
        endpoint::{grpc_base_url, Endpoint},
        error::WorkerResult,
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
    runtime::WorkerRuntime,
    settings::UnhealthyRemovalScope,
    worker::{
        EngineAggregateMetricsSnapshot, EngineDial, FlushCacheResult, HealthCheckConfig,
        LoadReportSource, ProfileOptions, ProfileResult, SchedulerLoadSnapshot, WorkerLoadResponse,
        WorkerStatus,
    },
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_CONCURRENT: usize = 32;
const MAX_CONCURRENT_HEALTH_PROBES: usize = 128;

/// The longest delay the schedule holds, and the longest probe interval or
/// probe timeout the worker API takes: thirty years, which no process
/// outlives. The schedule adds a delay to its clock, and the clock cannot
/// hold every sum a caller's number makes.
pub const MAX_PROBE_DELAY: Duration = Duration::from_secs(30 * 365 * 24 * 60 * 60);

/// Why a fan-out HTTP request failed before or during transport.
enum FanOutError {
    Request(reqwest::Error),
    Client(String),
}

/// Result of a fan-out request to a single worker
struct WorkerResponse {
    url: String,
    result: Result<reqwest::Response, FanOutError>,
}

/// Fan out requests to workers in parallel
///
/// Requests are addressed to `worker.base_url()`, so every rank worker of
/// the same base worker targets the rank-free endpoint —
/// `worker.url()` carries an `@{dp_rank}` suffix that is SMG-internal and
/// not a valid server address (#1993). Callers that want one request per
/// base worker must dedupe by base URL first (see `get_engine_metrics`).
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

/// What an address's rounds ended with: the registration that answered,
/// or the one whose failure closed the address (a transport error, a
/// timeout, a status other than 401 or 403, an unread body).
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

/// Lifecycle coordinator for the worker fleet.
///
/// Owns the background health check loop, applies the state machine to
/// probe outcomes, and triggers removal of `Failed` workers when
/// `--remove-unhealthy-workers` is set. Subscribes to `WorkerRegistry`
/// events to keep its internal schedule in sync with registrations,
/// removals, and replacements.
///
/// The static helpers (`get_worker_urls`, `flush_cache_all`,
/// `get_engine_metrics`, `fleet_loads`) are operational commands that
/// don't depend on lifecycle state and remain associated functions.
pub struct WorkerManager {
    handle: Option<JoinHandle<()>>,
    shutdown_notify: Arc<Notify>,
}

impl std::fmt::Debug for WorkerManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerManager").finish()
    }
}

/// Configuration for the WorkerManager health check loop.
#[derive(Debug, Clone)]
pub struct WorkerManagerConfig {
    /// Default check interval used when a worker has no override.
    pub default_check_interval_secs: u64,
    /// Which workers that reach Failed are removed ([`WorkerJobs::remove_worker`]).
    pub remove_unhealthy: UnhealthyRemovalScope,
}

/// How a profiling call is spelled in its log line and its summary.
struct ProfileVerb {
    /// The log line as the call goes out (`Starting profiling on 3 workers`).
    doing: &'static str,
    /// The summary when every worker answered (`Successfully started profiling on all 3 workers`).
    done: &'static str,
    /// The summary when some did not (`Profile start: 2 succeeded, 1 failed`).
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

impl WorkerManager {
    /// Start the manager only if the background loop has work to do.
    ///
    /// The loop serves two roles: health polling and consuming the connect
    /// signal that promotes workers waiting on a backend handshake (the
    /// manager is that signal's sole consumer). When health checks are
    /// globally disabled AND the ZMQ transport is off AND no worker is already
    /// awaiting the connect signal, the loop would idle with nothing to
    /// service, so it is skipped and `None` is returned.
    ///
    /// `zmq_transport_enabled` is decided from configuration up front, not from
    /// the registry, because config workers register in the background after
    /// this call — the registry snapshot here cannot be trusted to already show
    /// them. When ZMQ is configured the loop starts regardless of the
    /// health-check flag so it is ready to consume the connect signal the
    /// instant a ZMQ worker's handshake lands. Health polling continues to
    /// honor each worker's own disable flag, so starting the loop with global
    /// health checks off does not resurrect polling for other transports.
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

    /// [`Self::maybe_start`] over the sink a host hands.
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

    /// Create and start the WorkerManager background loop.
    ///
    /// Spawns a single task that:
    ///   - Subscribes to `WorkerRegistry` events to maintain a per-worker
    ///     deadline schedule.
    ///   - Probes due workers via `Worker::check_health_async()`.
    ///   - Applies the state machine to probe outcomes and calls
    ///     `WorkerRegistry::transition_status()` to publish StatusChanged.
    ///   - Asks for the removal of Failed workers when removal is enabled.
    pub fn start<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        config: WorkerManagerConfig,
        job_queue: Option<Arc<dyn WorkerJobs>>,
    ) -> Self {
        let sink: Arc<dyn HealthSink> = registry.clone();
        Self::start_with_sink(registry, sink, config, job_queue)
    }

    /// [`Self::start`] over the sink a host hands: the loop says each
    /// probe's outcome and each connect signal to `sink`, and what the fact
    /// did to the status is the sink's answer. `registry` holds the worker
    /// objects the loop probes, and the loop's schedule reads their status
    /// (the places are on [`HealthSink`]): a sink that keeps the status
    /// elsewhere writes it on the worker object before it answers, by the
    /// registry's guarded transition. [`Self::start`] hands the registry as
    /// the sink too, since it runs this crate's status state machine over
    /// those objects.
    pub fn start_with_sink<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        sink: Arc<dyn HealthSink>,
        config: WorkerManagerConfig,
        job_queue: Option<Arc<dyn WorkerJobs>>,
    ) -> Self {
        let shutdown_notify = Arc::new(Notify::new());
        let shutdown_clone = shutdown_notify.clone();

        // Subscribe BEFORE snapshotting the registry. Any registration that
        // lands after this line either (a) is already in the snapshot below
        // because it happened synchronously on this thread, or (b) arrives
        // as a Registered event in the broadcast buffer and is idempotently
        // applied by the event loop. The "a or b" dichotomy is what makes
        // startup deterministic regardless of task scheduling, and both
        // paths read a worker without a verdict at once: the bootstrap
        // below schedules a Pending worker as the event does.
        let events_rx = registry.subscribe_events();

        // Run the bootstrap reconcile synchronously on the caller's thread
        // so the initial schedule is captured deterministically — not
        // whenever the spawned task happens to be scheduled. A worker
        // registered between WorkerManager::start() returning and the task
        // running (e.g. the gateway's mesh replay loop, which runs
        // synchronously right after start()) would otherwise race the
        // task's own reconcile call.
        let mut next_check = DeadlineSchedule::new();
        reconcile_from_registry(&registry, &mut next_check, &config);

        // Drain the connect-readiness signal (workers wake us the instant
        // their backend handshake lands). One loop holds the receiver: a
        // second manager on the same registry runs poll-only until the
        // first ends and hands it back.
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

    /// [`Self::start_with_sink`] for a host that knows when its workers are
    /// next due. `first_due` is asked once for each worker the start finds
    /// with a verdict, on the caller's thread, and answers how long from
    /// now that worker's first probe waits. A wait past the worker's own
    /// interval is its interval, and so is `None`: the worker is then armed
    /// as [`Self::start_with_sink`] arms it. A worker with no verdict is
    /// due at once and a worker that is not probed holds no time: the host
    /// is asked of neither. From its first probe on a worker is armed from
    /// each launch, as under every start. So is a worker registered later,
    /// and one the loop seeds again behind a lagged subscription.
    pub fn start_with_sink_due<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        sink: Arc<dyn HealthSink>,
        config: WorkerManagerConfig,
        job_queue: Option<Arc<dyn WorkerJobs>>,
        first_due: impl Fn(&WorkerId) -> Option<Duration>,
    ) -> Self {
        let shutdown_notify = Arc::new(Notify::new());
        let shutdown_clone = shutdown_notify.clone();

        // The steps of `start_with_sink`, in its order and for its reasons:
        // the subscription ahead of the bootstrap, the bootstrap on the
        // caller's thread, then the connect signals and the loop. The
        // bootstrap alone differs: the host's word follows the standing one.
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

    /// Gracefully shut down the WorkerManager loop, awaiting the task.
    /// Prefer this over dropping when an async context is available — it
    /// lets the in-flight probe iteration finish instead of aborting. A
    /// removal or a label re-read that still waits for a slot of the job
    /// queue is not awaited here: one task waits it out, so it may reach the
    /// queue after this returns.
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
    probe_result: WorkerResult<()>,
}

#[derive(Debug)]
struct RemovalCandidate {
    worker_id: WorkerId,
    url: String,
    expected_revision: u64,
}

type ProbeFutures = FuturesUnordered<Pin<Box<dyn Future<Output = ProbeCompletion> + Send>>>;

/// What the schedule does with a worker. Decided in one place,
/// [`ProbeSlot::of`], for every writer of the schedule (the bootstrap and
/// lag-recovery reconcile, the registration, replacement and status events,
/// the connect signal, the due probes) and for the readers that ask whether a
/// Failed worker is being removed (the connect signal, the loop after a
/// probe).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeSlot {
    /// Probed at this interval: the worker's own when it sets one, else the
    /// manager's default.
    Probe(Duration),
    /// Never probed: health checks are disabled for the worker, or its drain
    /// is the removal workflow's (`DrainWorkersStep`) and ends in a removal;
    /// a probe would only churn metrics, and `compute_next_status` is a
    /// no-op for Draining anyway.
    Unprobed,
    /// Failed under `--remove-unhealthy-workers`, and the removal will take
    /// the worker: the schedule never holds it (a reconcile stays
    /// side-effect-free, and a slot would queue the removal at its due
    /// time). Without the flag, and for a worker the removal skips (a mesh
    /// import is owner-managed: [`removable_on_failure`]), a Failed worker
    /// keeps its slot: the probe is the only way an engine that comes back
    /// on the same address rejoins.
    Removal,
}

impl ProbeSlot {
    /// The slot of a worker at `status`; `removable` is the registry's word
    /// on whether a removal would take this worker
    /// ([`removable_on_failure`]). A Failed worker under removal is `Removal`
    /// whatever its health settings, so the connect signal can ask this to
    /// recognise a last poll's contact (the order only shows there: a worker
    /// with its checks disabled never holds a deadline).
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

    /// The slot of a registered worker at `status`: the status the caller
    /// read at a probe's launch, or the one a transition just installed.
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

    /// The slot decided solely from a locked [`ProbeSnapshot`], without
    /// re-reading registry ownership or labels outside the mutation lock.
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

/// Schedule entry ordered by `(deadline, worker_id)`; `After` is a range bound only.
#[derive(Clone, Eq, PartialEq)]
#[cfg_attr(test, derive(Debug))]
enum DeadlineKey {
    Entry(tokio::time::Instant, WorkerId),
    /// Range-bound sentinel that sorts strictly after every `Entry(at, _)`.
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

/// Indexed health-probe deadline schedule (`deadlines` and `ordered` hold
/// the same `(worker_id, deadline)` entries; `After` is never stored).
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

    fn bring_forward(&mut self, worker_id: WorkerId, deadline: tokio::time::Instant) {
        if self
            .deadlines
            .get(&worker_id)
            .is_some_and(|&old| old <= deadline)
        {
            return;
        }
        self.insert(worker_id, deadline);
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

/// Writes `worker_id`'s slot. A probed worker is due at once (`immediate`: a
/// registration or replacement is probed without waiting an interval, so is
/// a demoted worker a contact brings forward, a worker the bootstrap finds
/// without a verdict, and one a status change puts back in a probed state
/// with no deadline held) or after its interval; any other slot
/// leaves the schedule. (A demoted worker's passing probe short of
/// its success threshold brings the next read to a probe timeout away, or
/// leaves an earlier deadline standing; that write is the health loop's own.)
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

/// `now + delay`, the delay capped at [`MAX_PROBE_DELAY`]: a deadline that
/// far out never comes, and the sum of the clock and a longer delay may not
/// exist.
fn deadline_after(now: tokio::time::Instant, delay: Duration) -> tokio::time::Instant {
    now + delay.min(MAX_PROBE_DELAY)
}

/// A hand-over of the loop that waits in the line of the job queue, with
/// what is said at its end.
type WaitingHandOver = Pin<Box<dyn Future<Output = ()> + Send>>;

/// The loop's wrapper of the job queue. The loop never waits for a slot of
/// the queue: while it waited, no probe was launched, no outcome applied, no
/// registry event read and no shutdown heard. A hand-over is polled once
/// where the loop asks it. One that does not end there found no slot: it
/// keeps its place in the line of the queue, as it had while the loop
/// waited there, and the loop reads its end by a branch of its own. What
/// still waits when the loop ends is waited out by one task.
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

    /// Polls `hand_over` once. `Some` is its end. `None` says that it found
    /// no slot and waits in the line; `said` is told its end then. Called on
    /// the loop's own task alone: a hand-over that waits is next polled by
    /// the loop's branch on `next_handed`.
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

    /// Ends when a hand-over that waited in the line ends; pending while
    /// none waits.
    async fn next_handed(&self) {
        std::future::poll_fn(|cx| match self.waiting.lock().poll_next_unpin(cx) {
            Poll::Ready(Some(())) => Poll::Ready(()),
            Poll::Ready(None) | Poll::Pending => Poll::Pending,
        })
        .await;
    }

    /// Gives what still waits in the line to one task that waits it out:
    /// the end of the loop ends no hand-over.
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
        // One that waits in the line is not refused: its end is said then.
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
            // The caller was answered `Ok(true)`: any other end is said.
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

/// The end of the next hand-over of the loop that waited in the line of the
/// job queue; pending while none waits, and for a loop with no queue.
async fn next_handed(jobs: Option<&LoopJobs>) {
    match jobs {
        Some(jobs) => jobs.next_handed().await,
        None => std::future::pending().await,
    }
}

/// Background task body: deadline-driven probe loop + event subscription.
///
/// The loop keeps deadline scheduling, in-flight probe tracking, and event
/// handling in one place. Probes run concurrently via `FuturesUnordered` so a
/// slow worker does not block unrelated health checks or registry events.
///
/// `next_check` is seeded by `WorkerManager::start()` via a synchronous
/// `reconcile_from_registry` call, so this function never runs a bootstrap
/// reconcile of its own — by the time the task is scheduled, the caller's
/// thread has already captured a consistent registry snapshot. The only
/// in-loop reconcile is the lag-recovery rebuild triggered by
/// `RecvError::Lagged`.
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
    // The loop reaches the queue through its own wrapper, which never waits
    // for a slot there.
    let loop_jobs = job_queue.map(|queue| Arc::new(LoopJobs::new(queue)));
    let job_queue: Option<Arc<dyn WorkerJobs>> =
        loop_jobs.clone().map(|jobs| jobs as Arc<dyn WorkerJobs>);
    // Removals go to the queue only under a removal scope; label refreshes
    // (a worker coming into service) always do.
    let removal_queue = if config.remove_unhealthy == UnhealthyRemovalScope::Disabled {
        None
    } else {
        job_queue.clone()
    };
    let mut probes: ProbeFutures = FuturesUnordered::new();
    let mut in_flight: HashSet<WorkerId> = HashSet::new();
    // Deduplicates pending health removals by `(worker_id, expected_revision)`
    // across `queue_due_probes`, `Replaced`, and probe completions.
    let mut pending_removals: HashMap<WorkerId, u64> = HashMap::new();

    // The sink is told every worker's liveness once at the start. A host
    // that starts a loop for each term of its lead writes what its objects
    // know at the term's start this way, with no call of its own.
    tell_liveness_of_all(&registry, sink.as_ref());

    loop {
        let now = tokio::time::Instant::now();
        let removals = queue_due_probes(
            &registry,
            &config,
            &mut next_check,
            &mut in_flight,
            &mut probes,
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

        // The loop sleeps until the earliest deadline its next pass can
        // serve. A deadline at or behind the clock of this pass is served by
        // a probe that ends, where its worker's probe is in flight or no
        // slot is free, and that wakes the loop by its own branch. A sleep
        // until such a deadline returns at once, and the loop turned without
        // a wait for as long as the probe ran.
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
                let probe_ok = completion.probe_result.is_ok();
                in_flight.remove(&worker_id);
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
                        // A worker that just failed under removal leaves the
                        // schedule (its removal is in flight, or waits its
                        // turn at the job queue). Every other
                        // transition keeps the deadline armed at the probe's
                        // launch.
                        if ProbeSlot::of_worker(
                            &registry,
                            &worker_id,
                            worker.as_ref(),
                            new,
                            &config,
                        ) == ProbeSlot::Removal
                        {
                            next_check.remove(&worker_id);
                            if removal_queue.is_some() {
                                pending_removals.insert(worker_id, expected_revision);
                            }
                        } else if new != WorkerStatus::Failed {
                            pending_removals.remove(&worker_id);
                        }
                    }
                    // A demoted worker's probe passed short of its success
                    // threshold: its next read is due at most a probe's
                    // timeout from now, and never after a deadline the
                    // schedule already holds (the interval's, or a contact's
                    // immediate one), so the threshold is consecutive reads a
                    // round trip apart, not consecutive intervals. Whatever took
                    // the worker out (its transport within seconds where
                    // something contacts it; the probes alone where nothing
                    // does, an HTTP worker or a gRPC worker under a policy
                    // that opens no stream), its return was read by the
                    // schedule alone: each further read waited a whole
                    // interval, and a worker the gateway kept through a
                    // restart stayed out of routing for one to two intervals
                    // after its engine answered while a worker re-registered
                    // for the same engine served on one read. The gap keeps a
                    // run of passes a run of reads (a flapping engine has to
                    // answer across it); a failed read, a stale outcome and a
                    // worker already Ready keep the deadline armed at the
                    // launch. The status is the sink's answer, read where
                    // the outcome was judged: the loop does not read the
                    // worker object a second time for it.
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
                            // Brought forward, never pushed back: a deadline
                            // the schedule already holds earlier (the
                            // interval's, armed at the launch, or the immediate
                            // one a connect signal wrote while the probe was in
                            // flight) stands.
                            let gap = Duration::from_secs(
                                worker.metadata().health_config.timeout_secs.max(1),
                            );
                            let due = deadline_after(tokio::time::Instant::now(), gap);
                            next_check.bring_forward(worker_id, due);
                        }
                    }
                    ProbeAnswer::Stood(_) | ProbeAnswer::Stale => {}
                }
            }
            () = tokio::time::sleep_until(sleep_until) => {}
            // A hand-over that waited in the line of the job queue ended.
            () = next_handed(loop_jobs.as_deref()) => {}
            signal = signals.recv() => {
                match signal {
                    Some(WorkerSignal::LivenessMoved { url }) => {
                        apply_liveness_signal(&registry, sink.as_ref(), &url);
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
                    // The registry holds a sender and this loop holds the
                    // registry, so no loop meets a closed channel. One that
                    // did would drop the receiver, not hand it back, and
                    // the branch would lie dormant.
                    None => signals.receiver = None,
                }
            }
            event = events_rx.recv() => {
                tell_liveness_at_event(&event, &registry, sink.as_ref());
                match apply_registry_event(
                    event,
                    &registry,
                    &mut next_check,
                    &mut pending_removals,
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

/// Keeps the schedule in step with the registry: a registered or replaced
/// worker is probed at once, a replaced worker that is Failed within the
/// removal scope leaves the schedule and is returned for removal at its
/// current revision, a worker whose status moves into a probed state while the
/// schedule holds no deadline for it is probed at once, a removed one leaves
/// the schedule, and a lagged subscription rebuilds it from a fresh snapshot.
/// `Break` when the registry is gone and the loop has nothing left to serve.
fn apply_registry_event<G: Generation>(
    event: Result<WorkerEvent, broadcast::error::RecvError>,
    registry: &Arc<WorkerRegistry<G>>,
    next_check: &mut DeadlineSchedule,
    pending_removals: &mut HashMap<WorkerId, u64>,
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
                pending_removals.remove(&worker_id);
                return ControlFlow::Continue(None);
            };
            let slot = ProbeSlot::of_snapshot(worker.as_ref(), status, origin, config);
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
            pending_removals.remove(&worker_id);
        }
        // The loop's own transitions and a contact's promotion find their
        // deadline in place. Another writer's finds none when the worker last
        // read a state without a slot (`Draining`, or `Failed` with its
        // removal due): a transition out of it puts back in service a worker
        // the schedule no longer holds.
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
        }
        Err(broadcast::error::RecvError::Closed) => {
            debug!("WorkerEvent channel closed; WorkerManager exiting");
            return ControlFlow::Break(());
        }
    }
    ControlFlow::Continue(None)
}

/// Side-effect-free startup reconcile: rebuild the schedule from the
/// current registry snapshot without publishing new events or removals. A
/// worker the snapshot holds still Pending has no verdict yet, so it is due
/// at once, as its registration under a running loop would have made it
/// (`apply_registry_event`): a start-up worker whose registration landed
/// before the loop subscribed is read when the loop starts, not one interval
/// later. For a ZMQ worker that first read starts the connect driver that
/// binds the handshake the engine dials. A worker that carries a verdict
/// keeps its interval. The lag-recovery rebuild (`apply_registry_event` on
/// `RecvError::Lagged`) shares this seed: a worker still Pending after a lag
/// is read at once too, one read toward its pending cap, as the `Registered`
/// events the lag lost would have been.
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

/// The bootstrap of the start that takes a host's first due times
/// ([`WorkerManager::start_with_sink_due`]): the standing bootstrap
/// ([`reconcile_from_registry`]) to the letter, then the host's word on each
/// worker that bootstrap armed past now. Such a worker carries a verdict and
/// waits its own interval. The host brings its first probe forward, to
/// `first_due` from now, and moves none back: a wait past the interval
/// leaves the interval's deadline standing, and so does `None`. The host is
/// not asked of a worker that is due at once, which has no verdict, nor of
/// one that holds no time.
fn reconcile_with_first_due<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    next_check: &mut DeadlineSchedule,
    config: &WorkerManagerConfig,
    first_due: impl Fn(&WorkerId) -> Option<Duration>,
) {
    reconcile_from_registry(registry, next_check, config);
    next_check.clamp_after(tokio::time::Instant::now(), first_due);
}

fn queue_due_probes<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    config: &WorkerManagerConfig,
    next_check: &mut DeadlineSchedule,
    in_flight: &mut HashSet<WorkerId>,
    probes: &mut ProbeFutures,
    now: tokio::time::Instant,
) -> Vec<RemovalCandidate> {
    let capacity = MAX_CONCURRENT_HEALTH_PROBES.saturating_sub(in_flight.len());
    if capacity == 0 {
        return Vec::new();
    }

    // The free slots go to the workers that have been due longest.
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
            continue;
        };

        let slot = ProbeSlot::of_snapshot(worker.as_ref(), launched_status, origin, config);
        let interval = match slot {
            ProbeSlot::Probe(interval) => interval,
            ProbeSlot::Unprobed => {
                next_check.remove(&worker_id);
                continue;
            }
            ProbeSlot::Removal => {
                next_check.remove(&worker_id);
                removals.push(RemovalCandidate {
                    worker_id: worker_id.clone(),
                    url: worker.base_url().to_string(),
                    expected_revision,
                });
                continue;
            }
        };

        next_check.insert(worker_id.clone(), deadline_after(now, interval));
        in_flight.insert(worker_id.clone());
        probes.push(Box::pin(async move {
            let probe_result = worker.check_health_async().await;
            if probe_result.is_ok() && engine_id_may_be_stale(launched_status, worker.as_ref()) {
                let timeout =
                    Duration::from_secs(worker.metadata().health_config.timeout_secs.max(1));
                refresh_kv_engine_id_after_recovery(&worker, timeout).await;
            }
            ProbeCompletion {
                worker_id,
                worker,
                expected_revision,
                launched_status,
                probe_result,
            }
        }));
    }

    removals
}

/// Says a completed probe's outcome to `sink`, and does the collector's part
/// of the answer: the log lines and the two jobs after a transition.
/// `removal` is where a worker that just failed goes, and which ones go:
/// `None` when nothing is removed.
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
        probe_result,
    } = completion;

    let probe_ok = match probe_result {
        Ok(()) => true,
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
        liveness::on_probe_passed(&worker);
    }

    // Expansion runs in a label refresh, serialized with registration and
    // removal. Keep the single pending worker out of placement until the
    // same connected link has a worker for each of its engines.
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
        // At INFO: a worker that leaves or rejoins routing is the line an
        // outage is read from (a refusal names the pool's healthy count, not
        // why it moved); the probe failures behind it are WARN lines already.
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
    }

    answer
}

/// The registry's connect-signal receiver in one loop's hands. It goes back
/// to the registry when the loop's task ends, by its return or by the abort
/// at the manager's drop, with the signals no loop has read. So a host that
/// runs one loop after another over a registry (one for each term of its
/// lead) is signalled in each of them, not in the first alone.
struct HeldSignals<G: Generation> {
    registry: Arc<WorkerRegistry<G>>,
    receiver: Option<mpsc::UnboundedReceiver<WorkerSignal>>,
}

impl<G: Generation> HeldSignals<G> {
    /// The receiver where no other loop holds it. Else none yet:
    /// [`Self::recv`] takes it when it comes back.
    fn take(registry: &Arc<WorkerRegistry<G>>) -> Self {
        Self {
            registry: Arc::clone(registry),
            receiver: registry.take_connect_signal_receiver(),
        }
    }

    /// The next signal. A loop that holds no receiver waits here for the
    /// loop that does to end, then takes it: the `select!` branch lies
    /// dormant meanwhile and never spins. Cancel safe: a signal leaves the
    /// channel only in the `recv` that returns it.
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

/// Say to `sink` that the liveness veto of `worker` may have moved
/// ([`HealthSink::liveness_moved`]). The mark of a waiting signal is taken
/// first and the sink reads the veto after: a move behind that read signals
/// again, so the sink's last read is never older than the last move.
fn tell_liveness(sink: &dyn HealthSink, worker_id: &WorkerId, worker: &dyn Worker) {
    if let Some(runtime) = worker.runtime_state() {
        runtime.liveness_signal_taken();
    }
    sink.liveness_moved(worker_id, worker.revision());
}

/// A liveness signal ([`WorkerSignal::LivenessMoved`]): the sink is told of
/// the worker that stands at the URL now, at its revision. A replacement
/// shares the running state of the worker it replaced, the veto with the
/// rest, so a signal raised through the earlier object is the
/// replacement's too. The signal of a worker that left is nobody's.
fn apply_liveness_signal<G: Generation>(
    registry: &Arc<WorkerRegistry<G>>,
    sink: &dyn HealthSink,
    url: &str,
) {
    let Some(worker_id) = registry.get_id_by_url(url) else {
        return;
    };
    let Some(worker) = registry.get(&worker_id) else {
        return;
    };
    tell_liveness(sink, &worker_id, worker.as_ref());
}

/// The liveness of every worker the registry holds: at the loop's start,
/// and at its rebuild behind a lagged subscription, which may have lost a
/// replacement's event.
fn tell_liveness_of_all<G: Generation>(registry: &Arc<WorkerRegistry<G>>, sink: &dyn HealthSink) {
    for descriptor in registry.reconcile_snapshot() {
        if let Some(worker) = registry.get(&descriptor.worker_id) {
            tell_liveness(sink, &descriptor.worker_id, worker.as_ref());
        }
    }
}

/// The liveness tells a registry event carries. A worker laid in another's
/// place took its running state, the veto with it: the sink is told at the
/// replacement's revision, where a tell of the earlier object may have met
/// a sink already past it. A registered worker starts with no veto and is
/// told of at its first move. A lagged subscription tells every worker.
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

/// A connect signal is a transition into service like a probe's: the
/// promoted worker's labels follow its engine under the same rule
/// (`labels_follow_the_engine`, a job queue to run the refresh on).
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

/// Act on a connect signal: a backend handshake that just completed, or a
/// contact from a worker the health checker demoted while its transport was
/// gone (see `health::liveness::on_contact`). Resolves the URL to a live
/// worker id; a signal that lost a race with a same-URL replacement, or
/// names a worker already removed, is discarded.
///
/// A contact is not a health read. A servicer answers its load poll and
/// relays KV events through a warm-up whose health it holds at not-serving,
/// and an engine whose `/health` answers 503 while it drains still answers
/// `GetLoads`; a worker promoted on that contact takes requests its engine is
/// not ready for. So where the worker has a health probe, the probe decides:
/// the signal moves it to now (one round trip instead of up to an interval
/// of waiting) and the state machine promotes on its success threshold, as
/// for any demoted worker. The signal is said to `sink`, which flips the
/// status, only where it is the health read: a ZMQ handshake (there is no
/// health RPC on that wire; the handshake is what its probe reads), or a
/// worker whose checks are off (nothing to read). Returns the worker the
/// signal moved into service, for what follows a transition (the label
/// refresh); `None` when nothing moved.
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
    // A Failed worker under removal is on its way out: the contact that
    // signalled it was a last poll, not a return.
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
            // A promoted worker serves traffic, so it is on the schedule from
            // here whatever its slot was (a Failed worker's may have gone):
            // otherwise a later engine death would leave it Ready with a dead
            // client forever.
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
            // No transition: already Ready (idempotent), or a stale revision
            // after a same-URL replacement. Polling covers either case.
            debug!(worker_url = %Endpoint::redacted_str(&url), "Connect signal applied no transition");
            None
        }
    }
}

/// Whether a probe launched at `launched_status` that succeeds should re-read
/// the worker's KV engine id: after a failure (the engine may be a new
/// process), while a worker that registered before its engine reported an id
/// is still pending, or while a Ready worker's last recovery re-read has not
/// been confirmed. A Draining worker, or a pending one that already has an
/// id, is the same process registration read.
fn engine_id_may_be_stale(launched_status: WorkerStatus, worker: &dyn Worker) -> bool {
    match launched_status {
        WorkerStatus::Failed | WorkerStatus::NotReady => true,
        WorkerStatus::Pending => worker.kv_engine_id().is_none(),
        WorkerStatus::Ready => !worker.kv_engine_id_confirmed(),
        WorkerStatus::Draining => false,
    }
}

/// Re-read the KV transfer engine id a gRPC engine reports, for a PD worker
/// that came back on the same address (#2491): a restarted engine process
/// carries a new id, and a handoff minted for the old one strands the decode.
/// The read makes a connection of its own, through the worker's connector,
/// to the worker's base address: a data-parallel rank is no part of the dial.
///
/// Unlike registration discovery, a server-info failure is an error here
/// rather than a tolerated gap: the caller must tell a read that did not
/// complete (retry later) from an engine that reports no id (nothing to
/// retry).
///
/// The call carries the worker's key. Check plaintext permission before
/// the dial and again before the RPC in case the policy changed.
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

/// `read_kv_engine_id` for a host's tests: the read through the host's own
/// connector, over an engine on the wire.
#[cfg(any(test, feature = "test-util"))]
pub async fn read_kv_engine_id_for_test(worker: &dyn Worker) -> Result<Option<String>, String> {
    read_kv_engine_id(worker).await
}

/// A PD worker that answers its probe again may be a new engine process on
/// the same address, with a new KV transfer engine id (#2491); a worker
/// registered while its engine was still coming up may have none at all.
/// Re-read the id before the worker is promoted, so the next handoff is
/// minted for the engine that is actually there. Only gRPC engines report
/// the id. The read is bounded by the probe timeout: one that fails or
/// expires keeps the previous id, says so, and is retried on the next probe;
/// one that completes without an id keeps the previous id and is not
/// retried. A stale id is a better outcome than a probe slot held forever or
/// a handoff with no id at all, and an id the engine does report wins over
/// the spec's: it is the one a handoff must target.
async fn refresh_kv_engine_id_after_recovery(worker: &Arc<dyn Worker>, timeout: Duration) {
    let spec = &worker.metadata().spec;
    if !matches!(spec.worker_type, WorkerType::Prefill | WorkerType::Decode)
        || *worker.connection_mode() != ConnectionMode::Grpc
        || spec.kv_connector.is_none()
    {
        return;
    }
    let read = tokio::time::timeout(timeout, read_kv_engine_id(worker.as_ref())).await;
    // A read that did not complete leaves the id unconfirmed, so the next
    // probe retries instead of the worker serving with a possibly stale id
    // until its next outage. A completed read confirms it, whether or not
    // the engine reports an id: there is nothing to retry.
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
        // The engine completed the read and reports no id (a servicer that
        // predates it, or a connector without one). A known id is kept, never
        // cleared, and nothing is retried.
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

/// Whether a worker's labels are re-read from its engine when it comes into
/// service: a worker this node registered itself (a mesh import carries its
/// owner's labels) that is a self-hosted engine (an external provider is
/// never read for engine metadata, at registration or later), over a
/// transport with metadata endpoints, or over the ZMQ wire, where the engine
/// reports its geometry at the handshake and the worker's own link holds it
/// for the refresh step to read. Judged by kind, not by what registration's
/// read returned: a read that failed leaves empty labels behind, and the
/// first transition into service is what fills them in; an engine that
/// offers no metadata answers a refresh with no labels, which the refresh
/// step skips.
fn labels_follow_the_engine<G: Generation>(
    registry: &WorkerRegistry<G>,
    worker_id: &WorkerId,
    worker: &Arc<dyn Worker>,
) -> bool {
    registry.origin_of(worker_id) == Some(WorkerOrigin::Local)
        && worker.metadata().spec.runtime_type != RuntimeType::External
}

/// A worker that came into service may be a new engine process on the same
/// address, or an engine that finished loading after the worker was
/// registered on provisional information. Its labels, and everything derived
/// from them (the decode admission window, multimodal placement, PD pairing),
/// are re-read through the update workflow, which rebuilds the worker only if
/// they changed. While another job for the worker is in flight (its
/// registration, whose last steps run after the worker is in the registry
/// and a handshake can complete; an update) the refresh is kept and runs
/// when that job ends ([`WorkerJobs::refresh_worker_labels`]), never submitted beside
/// it (it would take that job's status under the URL) and never dropped: a
/// worker that stays in service has no next transition to retry on, and on
/// the ZMQ wire this refresh is what gives it its window. A failed
/// submission is logged; the next transition retries.
async fn submit_label_refresh(worker: &Arc<dyn Worker>, job_queue: &dyn WorkerJobs) {
    let url = worker.url().to_string();
    let handed = job_queue
        .refresh_worker_labels(url.clone(), WorkerJobAsker::Health)
        .await;
    say_label_refresh(&url, handed);
}

/// Says what the job queue answered a label refresh.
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

/// The registry is this crate's health sink: the status state machine over
/// the worker objects it holds. The consecutive counts are the worker's own
/// runtime state, the thresholds the worker's own settings, and the guard
/// the registry's: an outcome judged at an equal revision is judged on the
/// worker the probe was launched at.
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
                // The status that stands, read off the runtime state in hand
                // where the worker keeps one: no second load of that state.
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
        // Decided under the worker's lock: a worker its removal drains stays
        // so, and a signal queued before the mark does not put it back.
        self.apply_if_revision(worker_id, revision, |worker| {
            let leaving = worker.status() == WorkerStatus::Draining;
            ((), (!leaving).then_some(WorkerStatus::Ready))
        })?
        .1
    }
}

/// Apply the state machine to a probe outcome. Returns the next status if
/// a transition is needed, `None` if the worker stays in its current state.
///
/// State machine rules:
///   - Pending → Ready on the first passing probe
///   - Pending → Failed on `max_pending_probes` (10 × failure_threshold) total
///   - NotReady → Ready on `success_threshold` consecutive successes
///   - NotReady → Failed on `liveness_failure_threshold` (3 × failure_threshold)
///   - Ready → NotReady on `failure_threshold` consecutive failures
///   - Failed → Ready on `success_threshold` consecutive successes: the engine
///     came back on the same address (a restart), and without
///     `--remove-unhealthy-workers` this is the only way it rejoins
///   - Failed stays Failed on failure; Draining never transitions here
fn compute_next_status(
    worker: &Arc<dyn Worker>,
    state: Option<&WorkerRuntime>,
    probe_ok: bool,
    health_config: &HealthCheckConfig,
) -> Option<WorkerStatus> {
    let current_status = worker.status();
    let success_threshold = health_config.success_threshold as usize;
    let failure_threshold = health_config.failure_threshold as usize;
    // Liveness threshold: tolerate longer outages before declaring Failed,
    // analogous to K8s having separate readiness and liveness probes.
    let liveness_threshold = failure_threshold * 3;
    // Pending cap: prevent misconfigured URLs from sitting in Pending forever.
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
                // Nowhere further down to go. Failed is removed by
                // `--remove-unhealthy-workers` and otherwise stays probed so
                // a restart is noticed; Draining is removed by the discovery
                // drain timer once in-flight requests settle.
            }
        }

        None
    }
}

/// Whether a Failed worker of `origin` is within the removal `scope`;
/// `is_discovered` (read only under `DiscoveryOwned`) says whether a
/// discovery provider registered it.
///
/// Failed mesh-imported workers stay registered (demoted, unroutable) under
/// every scope: they are owner-managed, and a local removal only
/// desynchronizes this node — the live CRDT key re-imports the worker on the
/// next reconcile, probes fail again, and the remove/re-import loop churns
/// forever. Under `DiscoveryOwned` a local worker goes only when a discovery
/// provider registered it (it carries the provider label): the provider
/// registers it again once its engine returns, while nothing would re-add a
/// static or API-added one.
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

/// [`removable_on_failure`] for `worker_id` as the registry holds it now.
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

/// Says a removal the job queue refused.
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

    /// Fan an admin operation out to workers in parallel, collecting
    /// successful worker keys and per-worker failure messages.
    ///
    /// `name` runs before `op` takes ownership of each worker so the `Arc`
    /// drops as soon as its own future completes. The connection-mode dispatch
    /// (HTTP endpoint vs gRPC RPC) lives in the [`Worker`] admin methods, so
    /// the fan-out is uniform.
    async fn admin_fan_out<K, N, F, Fut>(
        workers: Vec<Arc<dyn Worker>>,
        name: N,
        op: F,
    ) -> (Vec<K>, Vec<(K, String)>)
    where
        N: Fn(&dyn Worker) -> K,
        F: Fn(Arc<dyn Worker>) -> Fut,
        Fut: Future<Output = WorkerResult<()>>,
    {
        let futures: Vec<_> = workers
            .into_iter()
            .map(|worker| {
                let key = name(worker.as_ref());
                let fut = op(worker);
                async move { (key, fut.await) }
            })
            .collect();

        let results: Vec<(K, WorkerResult<()>)> = stream::iter(futures)
            .buffer_unordered(MAX_CONCURRENT)
            .collect()
            .await;

        let mut successful = Vec::new();
        let mut failed = Vec::new();
        for (key, result) in results {
            match result {
                Ok(()) => successful.push(key),
                Err(e) => failed.push((key, e.to_string())),
            }
        }
        (successful, failed)
    }

    /// Workers targeted by an admin op: all registered workers, or only
    /// the worker(s) whose URL matches the filter.
    fn admin_target_workers<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
        url_filter: Option<&str>,
    ) -> Vec<Arc<dyn Worker>> {
        let workers = worker_registry.get_all();
        match url_filter {
            Some(url) => workers.into_iter().filter(|w| w.url() == url).collect(),
            None => workers,
        }
    }

    /// Flush caches on all capable workers. The outcome names each worker by
    /// its `redacted_url()`, a display string and not a registry key; a caller
    /// that looks workers up or clears per-worker state by URL takes the raw
    /// URLs from [`Self::flush_cache_all_with_keys`].
    pub async fn flush_cache_all<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
    ) -> FlushCacheResult {
        Self::flush_cache_all_with_keys(worker_registry).await.0
    }

    /// Flush caches on all capable workers, returning the redacted outcome
    /// alongside the raw URLs of workers that succeeded for cache-key cleanup.
    pub async fn flush_cache_all_with_keys<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
    ) -> (FlushCacheResult, Vec<String>) {
        let all_workers = worker_registry.get_all();
        let total_workers = all_workers.len();
        let http_workers = all_workers
            .iter()
            .filter(|w| matches!(w.connection_mode(), ConnectionMode::Http))
            .count();
        // A ZMQ engine flushes when its wire carries control
        // calls (a scheduler that declares them); fan out only to
        // workers that can succeed instead of reporting the others as failed.
        let mut workers = Vec::with_capacity(all_workers.len());
        for worker in all_workers {
            if matches!(worker.connection_mode(), ConnectionMode::Zmq)
                && !matches!(
                    worker.engine_connection().await,
                    Ok(Some(client)) if client.carries_admin_calls()
                )
            {
                continue;
            }
            workers.push(worker);
        }
        let zmq_skipped = total_workers - workers.len();
        // The ZMQ engines that flush ride the gRPC pipeline's admin path.
        let grpc_workers = total_workers - http_workers - zmq_skipped;

        if workers.is_empty() {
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
            workers.len(),
            http_workers,
            grpc_workers,
            zmq_skipped
        );

        let (ok_pairs, failed_pairs) = Self::admin_fan_out(
            workers,
            |w| (w.redacted_url().to_string(), w.url().to_string()),
            |w| async move { w.flush_cache().await },
        )
        .await;
        let (successful, successful_keys): (Vec<String>, Vec<String>) =
            ok_pairs.into_iter().unzip();
        let failed: Vec<(String, String)> = failed_pairs
            .into_iter()
            .map(|((redacted, _raw), err)| (redacted, err))
            .collect();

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

    /// Start a profiling run on all workers, or on the single worker
    /// matching `worker_url`.
    pub async fn start_profile_all<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
        options: &ProfileOptions,
        worker_url: Option<&str>,
    ) -> ProfileResult {
        let options = options.clone();
        Self::admin_profile(worker_registry, worker_url, &PROFILE_START, move |w| {
            let options = options.clone();
            async move { w.start_profile(&options).await }
        })
        .await
    }

    /// Stop the in-flight profiling run on all workers, or on the single
    /// worker matching `worker_url`.
    pub async fn stop_profile_all<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
        worker_url: Option<&str>,
    ) -> ProfileResult {
        Self::admin_profile(worker_registry, worker_url, &PROFILE_STOP, |w| async move {
            w.stop_profile().await
        })
        .await
    }

    /// One profiling call on all workers, or on the single worker matching
    /// `worker_url`: an empty fleet is answered with why, the call fans out
    /// ([`Self::admin_fan_out`]), and the summary says all succeeded or how
    /// many did not; `verb` spells the call in the log and the summary.
    async fn admin_profile<G: Generation, F, Fut>(
        worker_registry: &WorkerRegistry<G>,
        worker_url: Option<&str>,
        verb: &ProfileVerb,
        op: F,
    ) -> ProfileResult
    where
        F: Fn(Arc<dyn Worker>) -> Fut,
        Fut: Future<Output = WorkerResult<()>>,
    {
        let workers = Self::admin_target_workers(worker_registry, worker_url);
        let total_workers = workers.len();

        if workers.is_empty() {
            return ProfileResult {
                successful: vec![],
                failed: vec![],
                total_workers,
                message: match worker_url {
                    Some(url) => {
                        format!("No worker matching url '{}'", Endpoint::redacted_str(url))
                    }
                    None => "No workers available for profiling".to_string(),
                },
            };
        }

        info!("{} profiling on {} workers", verb.doing, total_workers);

        let (successful, failed) = Self::admin_fan_out(workers, |w| w.url().to_string(), op).await;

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

    /// Build the fleet-wide load body from the monitor's published
    /// snapshot, with each rank's report under its worker's address.
    ///
    /// No request reaches a worker. That is what makes the route safe to
    /// stack — a gateway registered as a worker under another gateway
    /// answers from its cache instead of fanning one upstream poll out
    /// across its whole fleet.
    ///
    /// Workers the monitor has no load for are left out rather than reported
    /// as idle, so a gateway that has not polled yet answers with an empty
    /// `loads` array. A withdrawn rank lists no row but still counts in
    /// `dp_rank_count`, so the answer reads as short of a rank.
    ///
    /// A rank names its worker by the masked address: the route is public,
    /// and a registered address may carry a password or a token.
    ///
    /// `version` is the serving host's own name and version, as the body
    /// reports it. The host hands it in: this crate's version is not the
    /// server's.
    pub fn fleet_loads<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
        snapshot: &LoadSnapshot,
        model_id: Option<&str>,
        version: &str,
    ) -> WorkerLoadResponse {
        let mut workers = worker_registry.get_all();
        workers.sort_by(|a, b| a.url().cmp(b.url()));

        let (mut loads, mut rank_count) = (Vec::new(), 0);
        for worker in workers {
            if model_id.is_some_and(|model| !worker.supports_model(model)) {
                continue;
            }
            let Some(report) = snapshot.get(worker.url()) else {
                continue;
            };
            let worker_type = worker.worker_type().to_string();
            rank_count += usize::try_from(report.dp_rank_count)
                .unwrap_or(0)
                .max(report.loads.len());
            loads.extend(report.current_ranks().map(|rank| SchedulerLoadSnapshot {
                worker: Some(worker.redacted_url().to_string()),
                worker_type: Some(worker_type.clone()),
                ..rank.clone()
            }));
        }

        WorkerLoadResponse {
            timestamp: Utc::now().to_rfc3339(),
            version: version.to_string(),
            dp_rank_count: i32::try_from(rank_count).unwrap_or(i32::MAX),
            aggregate: EngineAggregateMetricsSnapshot::from_ranks(&loads),
            loads,
            sampled_at: None,
            dp_rank_count_unverified: false,
            source: LoadReportSource::Poll,
        }
    }

    /// The HTTP workers' own `/metrics`, scraped and aggregated under a
    /// `worker_addr` label. A worker on another transport has no HTTP
    /// server behind its base URL (a gRPC worker's is its gRPC listener, a
    /// ZMQ worker's its socket), so it is left out and named in a comment
    /// line of the answer; its metrics listener is scraped directly. A fleet
    /// with no HTTP worker gets the comment lines alone, a 200: the
    /// aggregate of zero HTTP workers, not a failed scrape.
    ///
    /// An address is scraped once. The rank workers of one engine share one
    /// base URL (#1993). Registrations of one host and port under other
    /// credentials share the masked address the label carries, and the
    /// aggregator refuses two series with one label set: they are tried in
    /// the order of their URLs, one per round, until one answers or a
    /// failure that says nothing of the credentials (anything but a 401 or
    /// 403) closes the address, so a registration with stale credentials
    /// never hides one that works and a hung host costs one request. Every
    /// failed scrape is a warn line; a comment line names the registration
    /// that answered, the one that closed the address, or an address none
    /// answered for.
    pub async fn get_engine_metrics<G: Generation>(
        worker_registry: &WorkerRegistry<G>,
    ) -> EngineMetricsResult {
        let workers = worker_registry.get_all();

        if workers.is_empty() {
            return EngineMetricsResult::Err("No available workers".to_string());
        }

        // One scrape target per base URL (the DP ranks share one), grouped
        // by the masked address the `worker_addr` label carries; a worker
        // on another transport is named once per address.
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

        // Round k scrapes registration k of every address still open; the
        // common fleet has one round. A group's registrations share the
        // host, so only a 401 or 403, the credentials refused, opens the
        // next registration: every other failure answers the same for all
        // of them and closes the address in its round.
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
                        // The error's Display names its kind and the
                        // request URL alone; the Debug form carries the
                        // cause, and without the URL (the masked address
                        // beside it names the target).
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
