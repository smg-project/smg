//! Worker load monitoring service.
//!
//! `WorkerMonitor` consolidates the previous `LoadMonitor` (per-group
//! polling loops) and `WorkerLoadManager` (DP rank load cache) into a
//! single coordinator that subscribes to `WorkerRegistry` events.
//!
//! ## Lifecycle
//!
//! - `new()` creates the cache and watch channel without spawning any
//!   tasks. The factory layer reads `worker_load_manager` immediately so
//!   policies that need the DP cache can be wired before workers exist.
//! - `start_event_loop()` subscribes to the registry, runs a synchronous
//!   bootstrap reconcile, and spawns the background event-handling task.
//!   It must be called after the initial worker population (mesh replay,
//!   K8s discovery, etc.) has finished — same ordering rule as
//!   `WorkerManager::start`.
//! - `Drop` aborts the event task and every per-group polling loop.
//!
//! ## Group lifecycle (event-driven)
//!
//! Polling is keyed by `WorkerGroupKey = (model_id, worker_type,
//! connection_mode)`. The event loop reacts to:
//!
//! - `Registered` / `Replaced`: reconcile every group the worker
//!   participates in. New groups start a polling loop; existing groups
//!   restart with a new interval if the per-worker override changed. A
//!   group whose loop stands asks the worker at once (see Polling).
//! - `Removed`: reconcile every group the removed worker participated
//!   in. Empty groups stop their loops and evict cached state.
//! - `StatusChanged`: workers leaving `Ready` are evicted from the
//!   watch-channel snapshot and the DP cache (the group loop is left
//!   alone and will skip non-Ready workers on its next tick). A worker
//!   that turns `Ready` from `Pending` is asked at once by the loops of
//!   its groups (see Polling).
//! - `RecvError::Lagged`: stop every loop, reset scoring, and
//!   rebuild from the current registry snapshot. Monitoring state is
//!   derived data; full rebuild is the recovery mechanism. A worker
//!   that pushed its loads and left in the lost window is evicted
//!   there, as its event would have. Admission keeps each surviving
//!   registration's last publication, including a start or withdrawal.
//!
//! ## Polling
//!
//! Each group runs a single `tokio::time::interval` loop. Every tick:
//!
//! 1. Fetch the group's `Ready` workers, less those the routing side asks
//!    for no load ([`LoadConsumer::polls`]). Polling is unconditional by
//!    default; with `--disable-load-monitoring` the tick is skipped
//!    unless a load-aware policy, engine-metrics re-export, or overload
//!    protection on a group member needs the data (the original
//!    conditional gate — never "never poll").
//! 2. Fetch loads concurrently from each of them that its load stream
//!    does not serve and whose last fetch, in any group, is delivered.
//! 3. Batch answers within `POLLED_PUBLISH_WINDOW` of the first. Merge
//!    newer and queued pushes and publish each outcome for the registration asked.
//! 4. Pass the merged reports to load-aware policies and the DP cache.
//!
//! A group's interval is the smallest its workers state for themselves, in
//! whole seconds, and the monitor's own where none states one
//! ([`WorkerMonitor::with_interval`]). It is never under
//! [`LEAST_POLL_INTERVAL`]. A tick ends at the next one at the latest. A
//! fetch still open then is kept: its answer is a batch when it comes, and
//! its engine is asked again behind it, at once where the tick it comes in
//! has not ended. Where another worker holds the worker's URL by then, an
//! answer is not told to the sink and nothing of it is published; a fetch
//! that failed is said as one, as at any tick.
//!
//! A worker that joins a group whose loop stands is asked at once and not
//! at the next tick, so it holds a report ahead of that tick. It joins at
//! its registration or in another worker's place where it is `Ready` by
//! then, and else at its turn from `Pending` to `Ready`. A worker that
//! comes back into the ready set is no join: the next tick picks it up.
//! A worker registered `NotReady`, as one imported from the mesh while
//! unhealthy, is no join at its first turn to `Ready` either: the next
//! tick picks it up. The loop runs a tick for the engines of the workers
//! that joined alone, by the same fetch and publish, and asks no other
//! engine of the group. Workers that join while a tick is at work are
//! asked together when it ends.
//!
//! ## The port
//!
//! What a pushed record or a poll's answer means for routing crosses the
//! port of [`super::port`]: the monitor is the port's collector. It says
//! each fact to a [`LoadSink`] and keeps the report a worker, with its
//! gauges, liveness and the published snapshot. The sink
//! [`WorkerMonitor::new`] builds, in `classic_sink`, keeps the receipts of
//! the pushed records, the overload verdict, the cache of rank loads and
//! the trim of what the routing side booked.

use std::{
    borrow::Cow,
    collections::HashMap,
    fmt::Debug,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
    thread::ThreadId,
    time::{Duration, Instant},
};

use dashmap::DashMap;
use futures::{future::BoxFuture, stream::FuturesUnordered};
use parking_lot::{Condvar, Mutex, RwLock};
use reqwest::StatusCode;
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::{
    sync::{broadcast, Notify},
    task::JoinHandle,
    time::MissedTickBehavior,
};
use tracing::{debug, info, warn};

#[cfg(feature = "workflow")]
use crate::connection::engine::EngineConnector;
use crate::{
    connection::engine::LoadSource,
    health::liveness,
    identity::{
        basic::{try_http_client, ConnectionMode, Worker},
        endpoint::Endpoint,
        metadata::http_route_url,
        running_window::{stated_running_window, StatedWindow, WindowAccumulator},
    },
    labels::shadow_set,
    load::{
        counts::{FetchFailure, PollCounts, PollTotals},
        port::{GroupTick, LoadSink, PollMode, PolledMember, PolledRanks, PolledReport},
        state::{
            LoadOutcome, LoadReceiver, LoadSnapshot, LoadState, PlaceholderObserve, PollWindow,
        },
    },
    metrics::writers::Metrics,
    registry::{
        event::WorkerEvent, worker_model_ids, Generation, MonitorEvent, WorkerGroupSummary,
        WorkerRegistry,
    },
    runtime::WorkerRuntime,
    value_bounds,
    worker::{
        LoadRecord, LoadReportSource, LoadTelemetry, RuntimeType, SchedulerLoadSnapshot,
        WorkerGroupKey, WorkerLoadResponse, WorkerStatus,
    },
};

mod classic_sink;
mod scrape;

use classic_sink::ClassicLoadSink;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) const ENGINE_LOADS_ROUTE: &str = "/v1/loads";

const MAX_LOAD_ANSWER_BYTES: usize = 64 * 1024 * 1024;

type PolledRankLoads<'a> = (&'a Arc<dyn Worker>, HashMap<isize, isize>);

struct MaskedLoads<'a>(&'a [PolledRankLoads<'a>]);

impl Debug for MaskedLoads<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_map()
            .entries(
                self.0
                    .iter()
                    .map(|(worker, ranks)| (Endpoint::redacted_str(worker.url()), ranks)),
            )
            .finish()
    }
}

/// A URL outlives the worker registered at it, so loads name the worker whose poll laid them; a
/// same-URL `replace()` hands the new worker the old runtime, which may read them.
#[derive(Debug)]
struct RankLoads {
    loads: HashMap<isize, isize>,
    layer: Weak<dyn Worker>,
    runtime: Option<Weak<WorkerRuntime>>,
}

impl RankLoads {
    fn laid_by(worker: &Arc<dyn Worker>, loads: HashMap<isize, isize>) -> Self {
        Self {
            loads,
            layer: Arc::downgrade(worker),
            runtime: worker
                .runtime_state()
                .map(|runtime| Arc::downgrade(&runtime)),
        }
    }

    fn is_laid_by(&self, worker: &dyn Worker) -> bool {
        std::ptr::addr_eq(self.layer.as_ptr(), std::ptr::from_ref(worker))
    }

    fn is_of(&self, worker: &dyn Worker) -> bool {
        self.is_laid_by(worker)
            || self.runtime.as_ref().is_some_and(|laid| {
                worker
                    .runtime_state()
                    .is_some_and(|runtime| std::ptr::eq(laid.as_ptr(), Arc::as_ptr(&runtime)))
            })
    }

    fn matches_removal(
        &self,
        worker: &dyn Worker,
        is_current: impl Fn(&Arc<dyn Worker>) -> bool,
    ) -> bool {
        self.is_of(worker)
            && (self.is_laid_by(worker)
                || !self.layer.upgrade().is_some_and(|owner| is_current(&owner)))
    }

    fn select_and_increment(
        &mut self,
        worker: &dyn Worker,
        increment: isize,
        width: Option<usize>,
    ) -> Option<isize> {
        let (&dp_rank, _) = self
            .loads
            .iter()
            .filter(|(rank, _)| {
                width.is_none_or(|width| usize::try_from(**rank).is_ok_and(|r| r < width))
                    && worker
                        .dp_rank()
                        .is_none_or(|pinned| **rank == pinned as isize)
            })
            .min_by_key(|&(rank, load)| (*load, *rank))?;
        if let Some(v) = self.loads.get_mut(&dp_rank) {
            *v += increment;
        }
        Some(dp_rank)
    }

    fn remove_rank(&mut self, rank: isize) {
        self.loads.remove(&rank);
    }
}

/// DP rank load cache for load-aware routing. Only a poll feeds it, so a worker served by its load
/// stream keeps its last poll's entry, however old.
#[derive(Debug, Default)]
pub struct WorkerLoadManager {
    dp_cached_loads: RwLock<HashMap<String, RankLoads>>,
}

impl WorkerLoadManager {
    pub fn new() -> Self {
        Self {
            dp_cached_loads: RwLock::new(HashMap::new()),
        }
    }

    #[cfg(test)]
    pub(crate) fn update_dp_loads(&self, loads: Vec<PolledRankLoads<'_>>) {
        self.update_dp_loads_if(loads, |_| true);
    }

    pub(crate) fn update_dp_loads_if(
        &self,
        loads: Vec<PolledRankLoads<'_>>,
        is_current: impl Fn(&Arc<dyn Worker>) -> bool,
    ) {
        debug!(
            "WorkerLoadManager update_dp_loads map:{:?}",
            MaskedLoads(&loads)
        );
        let mut cached = self.dp_cached_loads.write();
        for (worker, loads) in loads {
            if is_current(worker) {
                cached.insert(worker.url().to_string(), RankLoads::laid_by(worker, loads));
            }
        }
    }

    /// Missing telemetry returns `None`, and so do loads another worker laid at the URL
    /// (`RankLoads`).
    pub fn select_and_increment_lowest_dp_load(
        &self,
        worker: &dyn Worker,
        increment: isize,
    ) -> Option<isize> {
        self.select_and_increment_dp_load_within(worker, increment, None)
    }

    /// Like [`Self::select_and_increment_lowest_dp_load`], choosing only among ranks below `width`
    /// when it is given.
    pub fn select_and_increment_dp_load_within(
        &self,
        worker: &dyn Worker,
        increment: isize,
        width: Option<usize>,
    ) -> Option<isize> {
        let mut cached = self.dp_cached_loads.write();
        cached
            .get_mut(worker.url())
            .filter(|laid| laid.is_of(worker))?
            .select_and_increment(worker, increment, width)
    }

    pub(crate) fn remove_workers_for(
        &self,
        workers: &[&Arc<dyn Worker>],
        is_current: impl Fn(&Arc<dyn Worker>) -> bool,
    ) {
        let mut cached = self.dp_cached_loads.write();
        for worker in workers {
            let url = worker.url();
            if cached
                .get(url)
                .is_some_and(|laid| laid.matches_removal(worker.as_ref(), &is_current))
            {
                cached.remove(url);
            }
        }
    }

    /// Drop a single worker's cached DP loads.
    pub fn remove_worker(&self, url: &str) {
        self.dp_cached_loads.write().remove(url);
    }

    pub(crate) fn remove_worker_for(
        &self,
        worker: &dyn Worker,
        is_current: impl Fn(&Arc<dyn Worker>) -> bool,
    ) {
        let url = worker.url();
        let mut cached = self.dp_cached_loads.write();
        if cached
            .get(url)
            .is_some_and(|laid| laid.matches_removal(worker, &is_current))
        {
            cached.remove(url);
        }
    }

    pub(crate) fn remove_rank_for(
        &self,
        worker: &dyn Worker,
        rank: usize,
        is_current: impl Fn(&Arc<dyn Worker>) -> bool,
    ) {
        let Ok(rank) = isize::try_from(rank) else {
            return;
        };
        if let Some(laid) = self
            .dp_cached_loads
            .write()
            .get_mut(worker.url())
            .filter(|laid| laid.matches_removal(worker, &is_current))
        {
            laid.remove_rank(rank);
        }
    }

    /// Drop every cached DP load entry.
    pub fn clear(&self) {
        self.dp_cached_loads.write().clear();
    }
}

/// A row without token capacity is no token count of its rank, whatever the rows beside it carry: a
/// report can hold rows of more than one origin.
fn dp_rank_token_loads(report: &WorkerLoadResponse) -> HashMap<isize, isize> {
    report
        .loads
        .iter()
        .filter(|rank| rank.max_total_num_tokens > 0)
        .map(|rank| (rank.dp_rank as isize, rank.num_used_tokens as isize))
        .collect()
}

struct GroupState {
    handle: JoinHandle<()>,
    interval: Duration,
    joins: Arc<Joined>,
}

#[derive(Default)]
struct Joined {
    workers: Mutex<FxHashMap<String, Arc<dyn Worker>>>,
    wake: Notify,
}

pub(crate) enum NativeLoads {
    Available(WorkerLoadResponse),
    Absent,
    Unreadable(FetchFailure),
    /// Nothing was learned about the endpoint: retry on the next tick.
    Inconclusive(FetchFailure),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeLoadsPath {
    Gateway,
    Engine,
}

impl NativeLoadsPath {
    /// Gateway first: a gateway serves only `/loads`, and an engine 404s it once and is then
    /// memoized onto its own route.
    const DISCOVERY: [Self; 2] = [Self::Gateway, Self::Engine];

    fn index(self) -> usize {
        match self {
            Self::Gateway => 0,
            Self::Engine => 1,
        }
    }

    fn probe_url(self, worker: &Arc<dyn Worker>) -> String {
        let base = worker.http_base_url();
        match self {
            Self::Engine => Self::engine_url(base),
            // A gateway's unscoped `/loads` blends every model it fronts; a worker registered for
            // one model must be asked about that model alone.
            Self::Gateway => match worker.models().as_slice() {
                [card] => {
                    let model: String =
                        url::form_urlencoded::byte_serialize(card.id.as_bytes()).collect();
                    http_route_url(base, &format!("/loads?model={model}"))
                }
                _ => http_route_url(base, "/loads"),
            },
        }
    }

    fn engine_url(base: &str) -> String {
        let route = format!("{ENGINE_LOADS_ROUTE}?include=core,disagg,queues,memory");
        http_route_url(base, &route)
    }
}

/// Absence is tracked per route: one flag for both would discard a 404 whenever the other route was
/// inconclusive, and re-ask the dead route forever.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct NativeLoadsMemo {
    answered: Option<NativeLoadsPath>,
    absent: [bool; NativeLoadsPath::DISCOVERY.len()],
}

impl NativeLoadsMemo {
    fn candidates(self) -> impl Iterator<Item = NativeLoadsPath> {
        NativeLoadsPath::DISCOVERY
            .into_iter()
            .filter(move |&path| match self.answered {
                Some(answered) => path == answered,
                None => !self.absent[path.index()],
            })
    }

    fn record_answered(&mut self, path: NativeLoadsPath) {
        self.answered = Some(path);
        self.absent[path.index()] = false;
    }

    fn record_absent(&mut self, path: NativeLoadsPath) {
        self.absent[path.index()] = true;
        if self.answered == Some(path) {
            self.answered = None;
        }
    }

    #[cfg(test)]
    pub(crate) fn answered(self) -> Option<NativeLoadsPath> {
        self.answered
    }

    #[cfg(test)]
    pub(crate) fn is_absent(self, path: NativeLoadsPath) -> bool {
        self.absent[path.index()]
    }
}

/// A URL outlives its worker and probe rounds overlap: a file is read only by its own worker, and a
/// round writes at its end only into the file it began with.
pub(crate) struct NativeLoadsFile {
    memo: NativeLoadsMemo,
    prober: Weak<dyn Worker>,
    number: u64,
}

static NATIVE_LOADS_ROUNDS: AtomicU64 = AtomicU64::new(0);

impl NativeLoadsFile {
    fn is_of(&self, worker: &Arc<dyn Worker>) -> bool {
        std::ptr::addr_eq(self.prober.as_ptr(), Arc::as_ptr(worker))
    }

    /// A file with a greater number is of a round that started behind this one, whichever of the
    /// two put first.
    pub(crate) fn next_round() -> u64 {
        NATIVE_LOADS_ROUNDS.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn put_by(worker: &Arc<dyn Worker>, round: u64) -> Self {
        Self {
            memo: NativeLoadsMemo::default(),
            prober: Arc::downgrade(worker),
            number: round,
        }
    }
}

/// Publishes readings under the term and policy generation at poll start or push receipt.
pub trait OverloadWriter: Send + Sync {
    /// Terms increase on takeover. Within a term each new policy advances the generation.
    fn version(&self) -> Option<(u64, u64)>;
    /// Reject stale readings and return whether the worker's flag changed.
    fn write(&self, worker: &Arc<dyn Worker>, overloaded: bool, version: (u64, u64)) -> bool;
}

/// The routing side as the load monitor sees it: whoever reads the loads the monitor publishes and
/// books requests on workers.
pub trait LoadConsumer: Send + Sync {
    /// Whether a reader wants worker loads, so the monitor has to fetch them.
    fn needs_loads(&self) -> bool;

    /// Trim what the readers booked on `worker` to the requests the router still holds there.
    fn reconcile_in_flight(&self, worker: &dyn Worker);

    /// A host that owns its verdicts takes each reading, including repeats.
    /// Missing reports, evictions and resets leave those verdicts alone.
    fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
        None
    }

    /// A worker excluded at a tick is neither polled nor trimmed, and wants no load stream; pushed
    /// records are still taken and judged.
    fn polls(&self, _worker: &dyn Worker) -> bool {
        true
    }
}

#[derive(Clone, Copy)]
struct RankSet {
    ranks: Option<u64>,
    since: Instant,
    version: Option<(u64, u64)>,
}

struct PushedFile {
    report: WorkerLoadResponse,
    pusher: Arc<dyn Worker>,
    /// A failure already complete at this push cannot retire it.
    next_completion: u64,
    revision: u64,
    next_seq: u64,
    coverage: RankCoverage,
    samples: Vec<RankSample>,
    queued: bool,
    /// Rank set stated by the record or poll that last established membership (`None`: no
    /// `dp_rank_mask`), with its receipt or ask instant and policy version.
    set: Option<RankSet>,
}

static NEXT_PUSH_REVISION: AtomicU64 = AtomicU64::new(1);

fn pushed_expected_dp_ranks(worker: &Arc<dyn Worker>) -> usize {
    if worker.dp_rank().is_some() {
        return 1;
    }
    if worker.metadata().spec.runtime_type == RuntimeType::Vllm {
        // Multi-frontend vLLM serves a subset of cluster-wide `dp_size` labels,
        // so use only verified `spec.dp_size`; otherwise floor at 1 and learn from polls.
        return worker.dp_size().unwrap_or(1).max(1);
    }
    let declared = worker.dp_size().or_else(|| {
        let labels = &worker.metadata().discovered_labels;
        let dp = labels.get("dp_size").and_then(|v| v.parse::<usize>().ok());
        let attn = labels
            .get("attn_dp_size")
            .and_then(|v| v.parse::<usize>().ok());
        match (dp, attn) {
            (None, None) => None,
            _ => dp.unwrap_or(1).checked_mul(attn.unwrap_or(1)),
        }
    });
    declared.unwrap_or(1).max(1)
}

pub(super) type PollStamp = (Option<(u64, u64)>, Instant);
const DEFER_SNAPSHOT: u8 = 1;
pub(super) const DEFER_VERDICT: u8 = 2;
type RemapKey = ((Option<(u64, u64)>, Option<Instant>), u64);
type BatchDemoted = FxHashMap<usize, Option<bool>>;
type PolledRankWidth = (Weak<dyn Worker>, RankCoverage);

#[derive(Clone, Copy, Default)]
struct RankCoverage {
    expected: usize,
    observed: u64,
    polled: Option<PollStamp>,
    reading: Option<PollStamp>,
}

impl RankCoverage {
    /// Count global rank IDs, including those seen only on a previous poll.
    fn floor(self) -> usize {
        self.expected.max(self.observed.count_ones() as usize)
    }

    fn stale_version(self, version: Option<(u64, u64)>) -> bool {
        self.polled.is_some_and(|(v, _)| v > version)
            || self.reading.is_some_and(|(v, _)| v > version)
    }

    fn blocks_missing(self, (ver, at): PollStamp, masked: bool) -> bool {
        (ver.is_some() && self.stale_version(ver))
            || (masked && self.reading.is_some_and(|r| r > (ver, at)))
    }

    /// An attested listing replaces speculative IDs even before KV profiling.
    /// Only a complete poll, a departure or a masked or counted restart can shrink the independent width.
    fn observe(&mut self, poll: &PolledWidth, ranks: u64, reset_width: bool, verified: bool) {
        let expected = poll.declared.max(poll.polled);
        if reset_width || expected > self.expected || poll.polled > poll.declared {
            self.polled = self.polled.max(Some(poll.at));
        }
        self.expected = if reset_width {
            expected
        } else {
            self.expected.max(expected)
        };
        if reset_width || (verified && poll.polled >= self.expected) {
            self.observed = ranks;
        } else {
            self.observed |= ranks;
        }
    }
}

fn same_worker_weak(weak: &Weak<dyn Worker>, worker: &Arc<dyn Worker>) -> bool {
    weak.strong_count() > 0 && std::ptr::addr_eq(weak.as_ptr(), Arc::as_ptr(worker))
}

fn rank_bit(rank: i32) -> u64 {
    const { assert!(value_bounds::MAX_RANKS <= u64::BITS as usize) };
    if value_bounds::considers(None, rank) {
        1_u64 << rank
    } else {
        0
    }
}

fn rank_mask(load: &WorkerLoadResponse) -> u64 {
    load.loads
        .iter()
        .fold(0, |mask, row| mask | rank_bit(row.dp_rank))
}

fn lists_rank_set(load: &WorkerLoadResponse, ranks: u64, set: u64) -> bool {
    let n = load.loads.len();
    ranks == set && usize::try_from(load.dp_rank_count) == Ok(n) && ranks.count_ones() as usize == n
}

/// Rank set a record states (`Some(mask)`), or `Some(None)` without `dp_rank_mask`.
/// A mask omitting `dp_rank` or disagreeing with `dp_rank_count` (0 on a placeholder) states none.
fn stated_rank_set(dp_rank: i32, width: Option<u32>, mask: Option<u64>) -> Option<Option<u64>> {
    let Some(ranks) = mask else { return Some(None) };
    let agrees = width.is_some_and(|w| w == 0 || w == ranks.count_ones());
    (agrees && ranks & rank_bit(dp_rank) != 0).then_some(mask)
}

/// Whether a poll carries per-rank telemetry (gRPC `GetLoads`, even when KV
/// capacity is unprofiled, or HTTP with absolute token capacity) rather than an
/// aggregated ratio-only `/metrics` scrape.
fn carries_per_rank_telemetry(is_grpc: bool, load: &WorkerLoadResponse) -> bool {
    is_grpc || load.has_absolute_token_data()
}

fn is_placeholder_only_poll(load: &WorkerLoadResponse) -> bool {
    !load.loads.is_empty() && load.loads.iter().all(|row| row.is_placeholder)
}

fn clear_deferred(reports: &mut FxHashMap<String, PushedFile>, w: &Arc<dyn Worker>) {
    if let Some(f) = reports.get_mut(w.url()).filter(|f| f.pushed_by(w)) {
        f.samples.iter_mut().for_each(|s| s.deferred = 0);
    }
}

/// A non-empty answer needs absolute token capacity and a real row, so ratio-only `/metrics`
/// scrapes, zero-capacity partial gRPC replies, and placeholder-only polls cannot shrink ranks.
fn confirms_complete_ranks(load: &WorkerLoadResponse) -> bool {
    if load.loads.is_empty() {
        load.dp_rank_count <= 0
    } else {
        !is_placeholder_only_poll(load) && load.has_absolute_token_data() && load.lists_every_rank()
    }
}

fn floor_declared_rank_count(worker: &Arc<dyn Worker>, load: &mut WorkerLoadResponse) {
    let is_grpc = *worker.connection_mode() == ConnectionMode::Grpc;
    if !load.loads.is_empty()
        && load.ranks_are_dp_ranks()
        && carries_per_rank_telemetry(is_grpc, load)
    {
        let declared = pushed_expected_dp_ranks(worker);
        if declared > 1 {
            let floor = i32::try_from(declared).unwrap_or(i32::MAX);
            if floor > load.dp_rank_count {
                load.dp_rank_count = floor;
                load.dp_rank_count_unverified = true;
            }
        }
    }
}

#[derive(Default)]
struct MergedPoll {
    pushed: usize,
    excluded_complete: bool,
    added_current: bool,
    replayed_push: bool,
    placeholder_preserved: bool,
    queued_window: Option<StatedWindow>,
    queued_window_term: u64,
    pushed_ranks: Vec<i32>,
    placeholder_observe: Vec<PlaceholderObserve>,
}

#[derive(Clone, Default)]
struct PollMerge {
    carries_capacity: bool,
    replayed_push: bool,
    keep_demoted: bool,
    revision: u64,
    freshness: Option<Arc<[Option<Instant>]>>,
    report_fresh: Option<Instant>,
    transient_window: bool,
    window_term: u64,
    queued_window_term: u64,
    poll_window: PollWindow,
    has_pushed: bool,
    placeholder_observe: Vec<PlaceholderObserve>,
}

struct PolledWidth {
    declared: usize,
    polled: usize,
    complete: bool,
    ranks: u64,
    verified: bool,
    at: PollStamp,
}

impl PolledWidth {
    fn of(worker: &Arc<dyn Worker>, load: &WorkerLoadResponse, at: PollStamp) -> Self {
        let is_grpc = *worker.connection_mode() == ConnectionMode::Grpc;
        let ranks = rank_mask(load);
        let polled = if worker.dp_rank().is_some() {
            usize::from(!load.loads.is_empty())
        } else {
            // gRPC servicers (e.g. Python vLLM `scheduler_loads.py`) advertise
            // managed width via `dp_rank_count`; HTTP `/v1/loads` uses row count.
            let advertised = if is_grpc {
                usize::try_from(load.dp_rank_count).unwrap_or(0)
            } else {
                0
            };
            (ranks.count_ones() as usize).max(advertised)
        };
        Self {
            declared: pushed_expected_dp_ranks(worker),
            polled,
            complete: confirms_complete_ranks(load),
            ranks: if carries_per_rank_telemetry(is_grpc, load) {
                ranks
            } else {
                0
            },
            verified: is_grpc && load.verified_dp_rank_count().is_some(),
            at,
        }
    }
}

impl PushedFile {
    fn pushed_by(&self, worker: &Arc<dyn Worker>) -> bool {
        Arc::ptr_eq(&self.pusher, worker)
    }

    fn started_by(pusher: &Arc<dyn Worker>, mut coverage: RankCoverage) -> Self {
        coverage.expected = coverage.expected.max(pushed_expected_dp_ranks(pusher));
        Self {
            report: WorkerLoadResponse {
                dp_rank_count_unverified: true,
                source: LoadReportSource::Events,
                ..WorkerLoadResponse::default()
            },
            coverage,
            pusher: Arc::clone(pusher),
            next_completion: 0,
            revision: 0,
            next_seq: 0,
            samples: Vec::new(),
            queued: false,
            set: None,
        }
    }

    fn advertised_pushed_dp_ranks(&self) -> usize {
        self.samples
            .iter()
            .map(|sample| sample.pushed_width)
            .max()
            .unwrap_or(0)
    }

    fn advertised_dp_ranks_for(&self, version: Option<(u64, u64)>) -> usize {
        self.samples
            .iter()
            .filter(|sample| sample.counts_for_verdict(version))
            .map(|sample| sample.verification.verified_width())
            .max()
            .unwrap_or(0)
    }

    fn is_conflicting_remap_union(&self, load: &WorkerLoadResponse) -> bool {
        let advertised = self.advertised_dp_ranks_for(None);
        advertised > 0 && load.current_ranks().count() > advertised
    }

    /// A remap union that states no whole window keeps current only the `advertised` ranks it
    /// heard from last (policy version, then receipt or ask instant), so the running count covers
    /// no more ranks than the window it is held to. A tie at the cut keeps only the ranks heard
    /// strictly later; push order breaks the tie only when no rank was heard later.
    fn exclude_superseded_remap_ranks(
        &self,
        load: &mut WorkerLoadResponse,
        poll_stamp: Option<PollStamp>,
        version: Option<(u64, u64)>,
    ) {
        let advertised = self.advertised_dp_ranks_for(version);
        if advertised == 0 || current_ranks_window_known(load) {
            return;
        }
        let mut ranks: Vec<_> = load
            .loads
            .iter()
            .enumerate()
            .filter(|(_, row)| !row.verdict_excluded)
            .map(|(idx, row)| {
                let key = self
                    .report
                    .loads
                    .binary_search_by_key(&row.dp_rank, |r| r.dp_rank)
                    .ok()
                    .map_or_else(
                        || {
                            let s = poll_stamp.filter(|_| !row.is_placeholder);
                            (s.map_or((None, None), |(v, t)| (v, Some(t))), 0)
                        },
                        |i| self.samples[i].remap_key(),
                    );
                (idx, key)
            })
            .collect();
        if ranks.len() <= advertised {
            return;
        }
        ranks.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
        let (cut_stamp, cut_seq) = ranks[advertised - 1].1;
        let (next_stamp, next_seq) = ranks[advertised].1;
        let (top_stamp, top_seq) = ranks[0].1;
        for &(idx, (stamp, seq)) in &ranks {
            let excluded = if next_stamp < cut_stamp {
                stamp < cut_stamp
            } else if top_stamp > cut_stamp {
                stamp <= cut_stamp
            } else if next_seq < cut_seq {
                stamp < cut_stamp || seq < cut_seq
            } else {
                stamp < cut_stamp || (top_seq > cut_seq && seq <= cut_seq)
            };
            if excluded {
                load.loads[idx].verdict_excluded = true;
            }
        }
    }

    fn confirms_pushed_set(&self, poll: &PolledWidth) -> bool {
        self.report
            .loads
            .iter()
            .zip(&self.samples)
            .filter(|(row, sample)| {
                poll.ranks & rank_bit(row.dp_rank) != 0 && sample.pushed_width == poll.polled
            })
            .count()
            == poll.polled
    }

    /// That count is no width: a single-rank worker whose engine has not reported yet publishes
    /// `1/2`.
    fn pushed_dp_ranks(&self, rows: usize) -> usize {
        let advertised = self.advertised_pushed_dp_ranks();
        if self.pusher.dp_rank().is_none() && self.report.loads.iter().any(|row| row.is_placeholder)
        {
            advertised.max(rows.saturating_add(1))
        } else {
            advertised
        }
    }

    fn has_verified_rank_set(&self, count: usize) -> bool {
        let rows = self.report.loads.len();
        if rows == 0 || rows != count {
            return false;
        }
        let pinned = self.pusher.dp_rank().is_some();
        self.report
            .loads
            .iter()
            .zip(&self.samples)
            .all(|(row, sample)| {
                let width = sample.verification.verified_width();
                !row.is_placeholder
                    && !sample.is_excluded()
                    && if pinned { width > 0 } else { width == count }
            })
    }

    fn sync_rank_count(&mut self) {
        let rows = self.report.loads.len();
        let count = rows
            .max(self.coverage.floor())
            .max(self.pushed_dp_ranks(rows));
        self.report.dp_rank_count = i32::try_from(count).unwrap_or(i32::MAX);
        self.report.dp_rank_count_unverified = !self.has_verified_rank_set(count);
    }

    fn rank_set(&self) -> Option<u64> {
        self.set.and_then(|set| set.ranks)
    }

    fn outdates(&self, stated: Option<u64>, (ver, at): PollStamp, reset_width: bool) -> bool {
        let newer = |s: &RankSample| {
            s.version > ver
                || (s.belongs_to(ver) && s.received.or(s.asked).is_some_and(|t| t > at))
                || s.excluded.is_some_and(|ex| ex > (ver, at))
        };
        let older_set = self.set.is_some_and(|s| (s.version, s.since) > (ver, at));
        let older_width = self
            .coverage
            .polled
            .is_some_and(|(v, t)| v > ver || (reset_width && v == ver && t > at));
        let older_reading = self.coverage.reading.is_some_and(|r| r > (ver, at));
        self.rank_set() != stated
            && (older_set || older_width || older_reading || self.samples.iter().any(newer))
    }

    /// Starts the file over from `rank` when `next.ranks` differs from the prior set; undated
    /// poll-only ranks stay observed. Returns whether receipts must be reconciled.
    fn restart_at(&mut self, next: RankSet, rank: i32, reset_width: bool) -> bool {
        let before = self.rank_set();
        if before == next.ranks {
            return false;
        }
        let rows = self.report.loads.len();
        let dated = before.unwrap_or(0) | rank_mask(&self.report);
        self.coverage = RankCoverage {
            expected: if reset_width {
                pushed_expected_dp_ranks(&self.pusher)
            } else {
                self.coverage.expected
            },
            observed: next.ranks.unwrap_or(0) | rank_bit(rank) | (self.coverage.observed & !dated),
            polled: (!reset_width).then_some(self.coverage.polled).flatten(),
            reading: self.coverage.reading,
        };
        self.retain_rows(|row, _| row.dp_rank == rank);
        self.set = Some(next);
        before.is_some() || self.report.loads.len() < rows
    }

    /// Drops an answer behind the last restart (unless it lists the set whole), naming a missing
    /// rank with a newer receipt, or naming a rank outside the set behind a pushed row.
    fn overrules(&self, load: &WorkerLoadResponse, at: PollStamp, newer: u64) -> bool {
        let Some(set) = self.set.filter(|_| load.ranks_are_dp_ranks()) else {
            return false;
        };
        let (ver, asked) = at;
        let behind = |s: &RankSample| {
            s.version > ver || (s.belongs_to(ver) && s.received.is_some_and(|t| t >= asked))
        };
        let ranks = rank_mask(load);
        let missing_newer = ranks & !rank_mask(&self.report) & newer != 0;
        let whole = set.version == ver && set.ranks.is_some_and(|m| lists_rank_set(load, ranks, m));
        let outside = set.ranks.is_some_and(|m| ranks & !m != 0);
        (at < (set.version, set.since) && !whole)
            || missing_newer
            || (outside && self.samples.iter().any(behind))
    }

    fn restore_polled(
        &mut self,
        load: &WorkerLoadResponse,
        (at, received): (PollStamp, Instant),
        (ranks, same, newer): (u64, bool, u64),
    ) {
        let Some(set) = self.set else { return };
        let Some(m) = set.ranks.filter(|&m| ranks != 0 && ranks & !m == 0) else {
            return;
        };
        let (ver, asked) = at;
        if at < (set.version, set.since)
            && !(same && ver == set.version && lists_rank_set(load, ranks, m))
        {
            return;
        }
        // `FetchClaims` serializes fetches through publication (see `same_version_poll`).
        let asked = match self.coverage.reading {
            Some((v, t)) if v == ver => asked.max(t),
            _ => asked,
        };
        let rows = &mut self.report.loads;
        for polled in &load.loads {
            let bit = rank_bit(polled.dp_rank);
            if m & bit == 0 || newer & bit != 0 {
                continue;
            }
            if let Err(pos) = rows.binary_search_by_key(&polled.dp_rank, |r| r.dp_rank) {
                let mut row = polled.clone();
                let sampled = *row.sampled_at.get_or_insert(received);
                rows.insert(pos, row);
                let mut s =
                    RankSample::polled((sampled, asked), ver, 0, RankVerification::Unattested);
                s.remap_key = polled.is_placeholder.then_some(((None, None), 0));
                self.samples.insert(pos, s);
            }
        }
    }

    fn matches_verified_report(&self, load: &WorkerLoadResponse) -> bool {
        !self.report.dp_rank_count_unverified
            && load.dp_rank_count == self.report.dp_rank_count
            && load.loads.len() == self.report.loads.len()
            && self
                .report
                .loads
                .iter()
                .all(|filed| load.loads.iter().any(|row| row.dp_rank == filed.dp_rank))
    }

    fn queued_window(&self) -> (Option<StatedWindow>, u64) {
        let ok = self.queued && self.samples.iter().all(|s| !s.is_excluded());
        let window = (ok && !self.is_conflicting_remap_union(&self.report))
            .then(|| stated_running_window(&self.report))
            .filter(|w| !matches!(w, StatedWindow::Incomplete));
        let term = if window.is_some() {
            self.samples
                .iter()
                .map(|s| s.version.map_or(0, |(t, _)| t))
                .min()
                .unwrap_or(0)
        } else {
            0
        };
        (window, term)
    }

    fn take_queued(&mut self, timestamp: &mut Option<String>) -> Option<(LoadOutcome, u64)> {
        self.queued = false;
        if self.report.loads.is_empty() {
            return None;
        }
        for sample in &mut self.samples {
            sample.unpublished = false;
        }
        self.sync_rank_count();
        let mut load = self.report.clone();
        for (row, sample) in load.loads.iter_mut().zip(&self.samples) {
            row.verdict_excluded = sample.is_excluded();
        }
        self.stamp(&mut load, timestamp);
        let transient = self.is_conflicting_remap_union(&load);
        if transient {
            self.exclude_superseded_remap_ranks(&mut load, None, None);
            if let Some(at) = NewestSample::of(load.current_ranks()) {
                load.sampled_at = Some(at);
            }
        }
        let mut any_pub = false;
        for (r, s) in load.loads.iter().zip(&mut self.samples) {
            any_pub |= !r.verdict_excluded && std::mem::take(&mut s.deferred) & DEFER_SNAPSHOT != 0;
        }
        let freshness = self.freshness_for(&load);
        let report_fresh = freshness.as_deref().and_then(|fresh| {
            NewestSample::of_at(
                load.loads
                    .iter()
                    .zip(fresh)
                    .filter(|(r, _)| !r.verdict_excluded)
                    .map(|(r, &at)| (r, r.sampled_at.max(at))),
            )
        });
        let mut observe = Vec::new();
        let mut term: Option<u64> = None;
        for (row, sample) in load.loads.iter().zip(&self.samples) {
            if row.verdict_excluded {
                continue;
            }
            let rank_term = sample.version.map_or(0, |(t, _)| t);
            term = Some(term.map_or(rank_term, |cur| cur.min(rank_term)));
            if row.is_placeholder {
                observe.extend(
                    sample
                        .observe_at
                        .map(|obs| (row.dp_rank, obs, sample.alone)),
                );
            }
        }
        let term = term.unwrap_or(0);
        let outcome = LoadOutcome::report_with_observe(Arc::new(load), &observe).with_push_report(
            self.revision,
            freshness,
            report_fresh,
        );
        let outcome = outcome.with_poll_context(transient && !any_pub, (None, None));
        Some((
            if transient {
                outcome.transient_window()
            } else {
                outcome
            },
            term,
        ))
    }

    fn window_term(&self, loads: &[SchedulerLoadSnapshot], fallback: Option<(u64, u64)>) -> u64 {
        let filed = &self.report.loads;
        let rank = |r: &SchedulerLoadSnapshot| {
            let ver = filed
                .binary_search_by_key(&r.dp_rank, |l| l.dp_rank)
                .ok()
                .map_or(fallback, |i| self.samples[i].version);
            ver.map_or(0, |(t, _)| t)
        };
        loads
            .iter()
            .filter(|r| !r.verdict_excluded)
            .map(rank)
            .min()
            .unwrap_or(0)
    }

    fn freshness_for(&self, load: &WorkerLoadResponse) -> Option<Arc<[Option<Instant>]>> {
        self.samples
            .iter()
            .any(|s| !s.is_excluded() && s.fresh.is_some())
            .then_some(())?;
        let loads = &self.report.loads;
        let fresh = |r: &SchedulerLoadSnapshot| {
            if r.verdict_excluded {
                return None;
            }
            let i = loads.binary_search_by_key(&r.dp_rank, |l| l.dp_rank).ok()?;
            (!self.samples[i].is_excluded()).then_some(self.samples[i].fresh)?
        };
        let ranks: Arc<[_]> = load.loads.iter().map(fresh).collect();
        ranks.iter().any(Option::is_some).then_some(ranks)
    }

    fn stamp(&mut self, load: &mut WorkerLoadResponse, timestamp: &mut Option<String>) {
        if self.report.timestamp.is_empty() {
            let at = timestamp.get_or_insert_with(|| chrono::Utc::now().to_rfc3339());
            self.report.timestamp.clone_from(at);
        }
        load.timestamp.clone_from(&self.report.timestamp);
        "pushed".clone_into(&mut load.version);
        load.sampled_at = NewestSample::of(load.current_ranks()).or(self.report.sampled_at);
        load.aggregate = None;
        load.source = LoadReportSource::Events;
    }

    fn retain_rows(
        &mut self,
        mut keep: impl FnMut(&mut SchedulerLoadSnapshot, &mut RankSample) -> bool,
    ) {
        let stated = &mut self.samples;
        let (mut read, mut kept) = (0, 0);
        self.report.loads.retain_mut(|row| {
            let mut own = stated.get(read).copied().unwrap_or_default();
            read += 1;
            let stays = keep(row, &mut own);
            if stays {
                if let Some(slot) = stated.get_mut(kept) {
                    *slot = own;
                }
                kept += 1;
            }
            stays
        });
        stated.truncate(kept);
    }

    fn rank_idx(&self, dp_rank: i32) -> Option<usize> {
        let loads = &self.report.loads;
        loads.binary_search_by_key(&dp_rank, |r| r.dp_rank).ok()
    }

    fn row_counts(&self, dp_rank: i32, ver: Option<(u64, u64)>) -> bool {
        self.rank_idx(dp_rank)
            .is_none_or(|i| self.samples[i].counts_for_verdict(ver))
    }

    pub(super) fn has_deferred(&self, rows: &[SchedulerLoadSnapshot], mask: u8) -> bool {
        let hit = |i: usize| !self.samples[i].is_excluded() && self.samples[i].deferred & mask != 0;
        rows.iter()
            .any(|r| !r.verdict_excluded && self.rank_idx(r.dp_rank).is_some_and(hit))
    }

    pub(super) fn clear_deferred_for(&mut self, rows: &[SchedulerLoadSnapshot], mask: u8) {
        for r in rows.iter().filter(|r| !r.verdict_excluded) {
            if let Some(i) = self.rank_idx(r.dp_rank) {
                self.samples[i].deferred &= !mask;
            }
        }
    }

    fn for_verdict<'a>(
        &self,
        report: &'a WorkerLoadResponse,
        version: Option<(u64, u64)>,
        remap_stamp: Option<PollStamp>,
    ) -> Cow<'a, WorkerLoadResponse> {
        let foreign = |s: &RankSample| !s.is_excluded() && !s.belongs_to(version);
        if version.is_some() && remap_stamp.is_some() && self.samples.iter().any(foreign) {
            return Cow::Owned(self.remap_for_verdict(report, (version, remap_stamp)));
        }
        if report.loads.iter().all(|row| !row.verdict_excluded)
            && self.samples.iter().all(|s| s.counts_for_verdict(version))
        {
            return Cow::Borrowed(report);
        }
        let current = |row: &&SchedulerLoadSnapshot| {
            !row.verdict_excluded && self.row_counts(row.dp_rank, version)
        };
        Cow::Owned(WorkerLoadResponse {
            loads: report.loads.iter().filter(current).cloned().collect(),
            ..Default::default()
        })
    }

    fn remap_for_verdict(
        &self,
        report: &WorkerLoadResponse,
        (ver, at): (Option<(u64, u64)>, Option<PollStamp>),
    ) -> WorkerLoadResponse {
        let keep = |r: &&SchedulerLoadSnapshot| self.row_counts(r.dp_rank, ver);
        let mut load = WorkerLoadResponse::default();
        let rows = &mut load.loads;
        rows.extend(report.loads.iter().filter(keep).cloned());
        rows.iter_mut().for_each(|r| r.verdict_excluded = false);
        self.exclude_superseded_remap_ranks(&mut load, at, ver);
        load.loads.retain(|row| !row.verdict_excluded);
        load
    }

    fn pushed_for_verdict(&self, ver: Option<(u64, u64)>) -> Cow<'_, WorkerLoadResponse> {
        let adv = self.advertised_dp_ranks_for(ver);
        let c = |s: &&RankSample| s.counts_for_verdict(ver);
        if adv > 0 && self.samples.iter().filter(c).count() > adv {
            return Cow::Owned(self.remap_for_verdict(&self.report, (ver, None)));
        }
        self.for_verdict(&self.report, ver, None)
    }

    fn sync_sampled_at(&mut self, fallback: Instant) {
        let mut newest = NewestSample::default();
        for (row, s) in self.report.loads.iter().zip(&self.samples) {
            if !s.is_excluded() {
                newest.note(row);
            }
        }
        self.report.sampled_at = newest.get().or(Some(fallback));
    }
}

/// Newest sample instant among current rows: reported ranks', else placeholders'.
#[derive(Default)]
struct NewestSample {
    reported: Option<Instant>,
    placeholder: Option<Instant>,
}

impl NewestSample {
    fn note_at(&mut self, is_placeholder: bool, at: Option<Instant>) {
        if let Some(at) = at {
            let slot = if is_placeholder {
                &mut self.placeholder
            } else {
                &mut self.reported
            };
            *slot = Some(slot.map_or(at, |prev| prev.max(at)));
        }
    }

    fn note(&mut self, row: &SchedulerLoadSnapshot) {
        self.note_at(row.is_placeholder, row.sampled_at);
    }

    fn get(&self) -> Option<Instant> {
        self.reported.or(self.placeholder)
    }

    fn of_at<'a>(
        rows: impl IntoIterator<Item = (&'a SchedulerLoadSnapshot, Option<Instant>)>,
    ) -> Option<Instant> {
        let mut newest = Self::default();
        for (row, at) in rows {
            newest.note_at(row.is_placeholder, at);
        }
        newest.get()
    }

    fn of<'a>(rows: impl IntoIterator<Item = &'a SchedulerLoadSnapshot>) -> Option<Instant> {
        Self::of_at(rows.into_iter().map(|row| (row, row.sampled_at)))
    }

    /// Newest instant of rows on `pushed` ranks, capped at `poll_at` once a current row was polled.
    fn poll_cutoff<'a>(
        rows: impl IntoIterator<Item = (&'a SchedulerLoadSnapshot, Option<Instant>)>,
        pushed: &[i32],
        poll_at: Instant,
    ) -> Instant {
        let (mut newest, mut polled) = (Self::default(), false);
        for (row, at) in rows {
            if pushed.contains(&row.dp_rank) {
                newest.note_at(row.is_placeholder, at);
            } else {
                polled = true;
            }
        }
        match newest.get() {
            Some(at) if polled => at.min(poll_at),
            Some(at) => at,
            None => poll_at,
        }
    }
}

/// Width verification of one rank on the current load stream: `Unattested`
/// until a push states a positive width, and again after a reconnect or a
/// push stating none (no poll lifts it); `Verified(w)` once attested at
/// width `w`; `Downgraded` when an unverified, partial, or stale-version poll
/// replaces a `Verified` rank's row or a poll omits it (a verified poll
/// restores it).
#[derive(Clone, Copy, Default)]
enum RankVerification {
    #[default]
    Unattested,
    Downgraded,
    Verified(usize),
}

impl RankVerification {
    fn from_push(advertised: Option<u32>) -> Self {
        match advertised.filter(|&width| width > 0) {
            Some(width) => Self::Verified(width as usize),
            None => Self::Unattested,
        }
    }

    fn on_poll(self, polled_verified_width: usize) -> Self {
        match self {
            Self::Unattested => Self::Unattested,
            Self::Downgraded | Self::Verified(_) if polled_verified_width > 0 => {
                Self::Verified(polled_verified_width)
            }
            Self::Downgraded | Self::Verified(_) => Self::Downgraded,
        }
    }

    fn downgrade(self) -> Self {
        match self {
            Self::Unattested => Self::Unattested,
            Self::Downgraded | Self::Verified(_) => Self::Downgraded,
        }
    }

    fn verified_width(self) -> usize {
        match self {
            Self::Verified(width) => width,
            Self::Unattested | Self::Downgraded => 0,
        }
    }
}

fn current_ranks_window_known(load: &WorkerLoadResponse) -> bool {
    let mut acc = WindowAccumulator::default();
    for rank in load.current_ranks() {
        acc.push(rank.max_running_requests);
    }
    matches!(acc.finish(), StatedWindow::Known(_))
}

#[derive(Clone, Copy, Default)]
struct RankSample {
    version: Option<(u64, u64)>,
    received: Option<Instant>,
    fresh: Option<Instant>,
    asked: Option<Instant>,
    seq: u64,
    unpublished: bool,
    deferred: u8,
    used: Option<Instant>,
    total: Option<Instant>,
    observe_at: Option<Instant>,
    /// Its record states a servicer of this rank alone.
    alone: bool,
    excluded: Option<PollStamp>,
    remap_key: Option<RemapKey>,
    pushed_width: usize,
    verification: RankVerification,
}

impl RankSample {
    fn remap_key(&self) -> RemapKey {
        if self.is_excluded() {
            return ((None, None), 0);
        }
        let at = self.received.or(self.asked);
        self.remap_key.unwrap_or(((self.version, at), self.seq))
    }

    fn belongs_to(&self, version: Option<(u64, u64)>) -> bool {
        self.version == version
    }

    fn is_excluded(&self) -> bool {
        self.excluded.is_some()
    }

    fn counts_for_verdict(&self, version: Option<(u64, u64)>) -> bool {
        !self.is_excluded() && (version.is_none() || self.belongs_to(version))
    }

    fn keeps_rank(&self, version: Option<(u64, u64)>, pushed_since: bool) -> bool {
        self.version > version || (pushed_since && self.belongs_to(version))
    }

    fn older_push(&self, version: Option<(u64, u64)>, at: Instant, masked: bool) -> bool {
        let older =
            self.received.is_some_and(|t| t > at) || (masked && self.asked.is_some_and(|t| t > at));
        self.keeps_rank(version, older) || self.excluded.is_some_and(|ex| ex > (version, at))
    }

    /// Ask instant to date a same-version refresh with: at least this rank's last same-version ask
    /// or exclusion. `FetchClaims` holds a worker's one open fetch until its answer is published,
    /// so a later delivery was fetched after every earlier answer was asked.
    fn same_version_poll(&self, version: Option<(u64, u64)>, asked: Instant) -> Instant {
        let prev = self.belongs_to(version).then_some(self.asked).flatten();
        let excl = self.excluded.and_then(|(v, t)| (v == version).then_some(t));
        prev.max(excl).map_or(asked, |t| t.max(asked))
    }

    fn polled(
        (at, asked): (Instant, Instant),
        version: Option<(u64, u64)>,
        pushed_width: usize,
        verification: RankVerification,
    ) -> Self {
        Self {
            version,
            received: None,
            fresh: None,
            asked: Some(asked),
            seq: 0,
            unpublished: false,
            deferred: 0,
            used: Some(at),
            total: Some(at),
            observe_at: None,
            alone: false,
            excluded: None,
            remap_key: None,
            pushed_width,
            verification,
        }
    }

    fn date(
        &mut self,
        entry: &mut SchedulerLoadSnapshot,
        (at, received, fresh): (Instant, Instant, Instant),
        version: Option<(u64, u64)>,
    ) {
        self.version = version;
        self.received = Some(received);
        self.fresh = (fresh > at).then_some(fresh);
        self.asked = None;
        self.unpublished = true;
        self.deferred = DEFER_SNAPSHOT | DEFER_VERDICT;
        self.excluded = None;
        self.remap_key = None;
        let kept = entry.kept;
        let used = kept.contains(LoadTelemetry::USED_TOKENS);
        let total = kept.contains(LoadTelemetry::TOTAL_TOKENS);
        entry.kept_used_tokens_age_ms = age_at(&mut self.used, used, fresh);
        entry.kept_total_tokens_age_ms = age_at(&mut self.total, total, fresh);
    }
}

/// A kept count's age is rounded up to a whole millisecond: a reader ends the count by this age,
/// and a count must never read younger than it is.
fn age_at(stated: &mut Option<Instant>, kept: bool, at: Instant) -> Option<u32> {
    if !kept {
        *stated = Some(at);
        return None;
    }
    let since = at.saturating_duration_since((*stated)?);
    Some(u32::try_from(since.as_nanos().div_ceil(1_000_000)).unwrap_or(u32::MAX))
}

/// Load monitoring service that subscribes to `WorkerRegistry` events.
pub struct WorkerMonitor<G> {
    worker_registry: Arc<WorkerRegistry<G>>,
    sink: Arc<dyn LoadSink>,
    pub worker_load_manager: Arc<WorkerLoadManager>,
    default_interval: Duration,
    engine_metrics: bool,
    conditional_polling: bool,
    load_state: Arc<LoadState<G>>,
    native_loads_memo: Arc<DashMap<String, NativeLoadsFile>>,
    group_handles: Mutex<HashMap<WorkerGroupKey, GroupState>>,
    polls: Mutex<PollOrder>,
    delivered: Condvar,
    fetching: Arc<Mutex<FxHashMap<usize, u64>>>,
    event_task: Mutex<Option<JoinHandle<()>>>,
    eviction_flush_task: Mutex<Option<JoinHandle<()>>>,
    liveness_sweep_task: Mutex<Option<JoinHandle<()>>>,
    /// The sink is called under this map's lock at a record and at a poll's answer.
    pushed_reports: Mutex<FxHashMap<String, PushedFile>>,
    polled_dp_ranks: Mutex<FxHashMap<String, PolledRankWidth>>,
    pending_pushed: Mutex<FxHashMap<usize, Arc<dyn Worker>>>,
    pushed_notify: Arc<Notify>,
    pushed_flush_task: Mutex<Option<JoinHandle<()>>>,
    poll_counts: Arc<PollCounts>,
    classic: Option<Arc<ClassicLoadSink<G>>>,
}

type MemberAnswer = (Arc<dyn Worker>, Option<WorkerLoadResponse>);
type EngineAnswer = Vec<MemberAnswer>;

struct HostRanks {
    newer: Option<FxHashSet<i32>>,
    leaving: FxHashSet<i32>,
}

fn keep_telemetry(
    fresh: &mut SchedulerLoadSnapshot,
    previous: SchedulerLoadSnapshot,
    carried: LoadTelemetry,
) {
    if !carried.contains(LoadTelemetry::CACHE_HIT_RATE) {
        fresh.cache_hit_rate = previous.cache_hit_rate;
    }
    if !carried.contains(LoadTelemetry::USED_TOKENS) {
        fresh.num_used_tokens = previous.num_used_tokens;
    }
    if !carried.contains(LoadTelemetry::TOTAL_TOKENS) {
        fresh.max_total_num_tokens = previous.max_total_num_tokens;
    }
    if !carried.contains(LoadTelemetry::MEMORY) {
        fresh.memory = previous.memory;
    }
    if !carried.contains(LoadTelemetry::QUEUES) {
        fresh.queues = previous.queues;
    }
    if !carried.contains(LoadTelemetry::DISAGGREGATION) {
        fresh.kv_transfer_latency_ms = previous.kv_transfer_latency_ms;
        fresh.kv_transfer_speed_gb_s = previous.kv_transfer_speed_gb_s;
        fresh.prefill_queue_reqs = previous.prefill_queue_reqs;
        fresh.decode_queue_reqs = previous.decode_queue_reqs;
        fresh.disagg_mode = previous.disagg_mode;
    }
}

/// A pushed record is sampled this much before its receipt on top of its own
/// `age_ms`: the servicer-to-gateway one-way latency.
pub(crate) const PUSHED_ONE_WAY_MARGIN: Duration = Duration::from_millis(20);
const PUSHED_PUBLISH_WINDOW: Duration = Duration::from_millis(20);
const POLLED_PUBLISH_WINDOW: Duration = PUSHED_PUBLISH_WINDOW;

const EVICTION_DEBOUNCE: Duration = Duration::from_millis(20);

impl<G> Debug for WorkerMonitor<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerMonitor")
            .field("default_interval", &self.default_interval)
            .finish_non_exhaustive()
    }
}

impl<G: Generation> WorkerMonitor<G> {
    /// The caller must invoke [`Self::start_event_loop`] once initial workers are registered. Drop
    /// skips reset; a host keeping the registry clears flags itself.
    pub fn new(
        worker_registry: Arc<WorkerRegistry<G>>,
        load_consumer: Arc<impl LoadConsumer + 'static>,
        default_interval_secs: u64,
        engine_metrics: bool,
        conditional_polling: bool,
    ) -> Self {
        let worker_load_manager = Arc::new(WorkerLoadManager::new());
        let classic = Arc::new(ClassicLoadSink::new(
            Arc::clone(&worker_registry),
            load_consumer,
            Arc::clone(&worker_load_manager),
        ));
        let mut monitor = Self::with_sink(
            worker_registry,
            classic.clone(),
            default_interval_secs,
            engine_metrics,
            conditional_polling,
        );
        monitor.worker_load_manager = worker_load_manager;
        monitor.classic = Some(classic);
        monitor
    }

    /// Builds a monitor that hands its facts to `sink` and still keeps the reports, gauges,
    /// liveness and the published load snapshot itself.
    pub fn with_sink(
        worker_registry: Arc<WorkerRegistry<G>>,
        sink: Arc<dyn LoadSink>,
        default_interval_secs: u64,
        engine_metrics: bool,
        conditional_polling: bool,
    ) -> Self {
        let load_state = Arc::new(LoadState::new(Arc::clone(&worker_registry)));
        Self {
            worker_registry,
            sink,
            worker_load_manager: Arc::new(WorkerLoadManager::new()),
            default_interval: Duration::from_secs(default_interval_secs.max(1)),
            engine_metrics,
            conditional_polling,
            load_state,
            native_loads_memo: Arc::new(DashMap::new()),
            group_handles: Mutex::new(HashMap::new()),
            polls: Mutex::new(PollOrder::default()),
            delivered: Condvar::new(),
            fetching: Arc::new(Mutex::new(FxHashMap::default())),
            event_task: Mutex::new(None),
            eviction_flush_task: Mutex::new(None),
            liveness_sweep_task: Mutex::new(None),
            pushed_reports: Mutex::new(FxHashMap::default()),
            polled_dp_ranks: Mutex::new(FxHashMap::default()),
            pending_pushed: Mutex::new(FxHashMap::default()),
            pushed_notify: Arc::new(Notify::new()),
            pushed_flush_task: Mutex::new(None),
            poll_counts: Arc::new(PollCounts::default()),
            classic: None,
        }
    }

    /// Sets the monitor's own interval: what a group polls at where none of its workers states an
    /// interval for itself.
    #[must_use]
    pub fn with_interval(mut self, interval: Duration) -> Self {
        self.default_interval = interval.max(LEAST_POLL_INTERVAL);
        self
    }

    /// The monitor's own interval: what a group polls at where none of its workers states one for
    /// itself.
    pub fn interval(&self) -> Duration {
        self.default_interval
    }

    /// What the monitor's polls did since it was built, as plain numbers: for a host that renders
    /// series of its own and cannot read the process recorder's.
    pub fn poll_totals(&self) -> PollTotals {
        self.poll_counts.totals()
    }

    /// Apply `KvEventBatch.load` for `dp_rank` at `received_at` unless a later version
    /// already updated this rank. Overload and liveness see it immediately. Only a mix of
    /// terms or policy generations needs a filtered report for overload. Routing
    /// sees one copy per publish window. Dispatch credit uses `sampled_at`, the
    /// receipt less the record's age and, for remote servicers, the one-way margin.
    ///
    /// Negative ranks and other virtual workers' ranks reach no reader and update
    /// no state. Other records mark the stream live, even if the rank exceeds the
    /// report's bounds or the handle is not registered yet, but not if the registry
    /// let go of it. Only the current handle at the URL can start or replace a report.
    /// The sink and liveness still hear a worker outside `Ready`. Its rows and gauges
    /// follow when a join or flush finds it `Ready`.
    pub fn apply_pushed_load<R: LoadRecord>(
        self: &Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &R,
        received_at: Instant,
    ) {
        self.apply_pushed_load_sent_by(worker, dp_rank, record, received_at, received_at);
    }

    /// Like [`Self::apply_pushed_load`], using `sent_by` to bound `sampled_at` and placeholder
    /// `observe_at`.
    pub fn apply_pushed_load_sent_by<R: LoadRecord>(
        self: &Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &R,
        received_at: Instant,
        sent_by: Instant,
    ) {
        if dp_rank < 0
            || worker
                .dp_rank()
                .is_some_and(|rank| usize::try_from(dp_rank) != Ok(rank))
        {
            return;
        }
        // The policy or term can change while this record waits for the reports lock.
        let version = self.classic.as_ref().and_then(|sink| sink.version());
        // Direct ZMQ measures age from receipt in this gateway.
        let margin = if *worker.connection_mode() == ConnectionMode::Zmq {
            Duration::ZERO
        } else {
            PUSHED_ONE_WAY_MARGIN
        };
        let age = record.age();
        let offset = age.saturating_add(margin);
        let sub = |base: Instant| base.checked_sub(offset).unwrap_or(base);
        let base = received_at.min(sent_by);
        let (sampled_at, fresh_at) = (sub(base), sub(received_at));
        let observe_at = base.checked_sub(age).unwrap_or(base).max(sampled_at);
        let url = worker.url();
        let runtime = worker.runtime_state();
        if let Some(state) = &runtime {
            liveness::on_load_record(worker, state);
            state.enable_load_timeline();
        } else {
            worker.enable_load_timeline();
        }
        if !value_bounds::considers(worker.dp_rank(), dp_rank) {
            return;
        }
        let mut reports = self.pushed_reports.lock();
        let mut on_file = reports.get_mut(url).filter(|file| file.pushed_by(worker));
        if on_file.is_none() {
            // Streams can outlive removal or start before the old report's eviction.
            // The registry's handle identifies which worker can start a report.
            if !self.worker_registry.is_current_handle(worker) {
                return;
            }
            let coverage = self
                .polled_dp_ranks
                .lock()
                .remove(url)
                .filter(|(w, _)| same_worker_weak(w, worker))
                .map(|(_, coverage)| coverage)
                .unwrap_or_default();
            let started = PushedFile::started_by(worker, coverage);
            if let Some(left) = reports.insert(url.to_string(), started) {
                // The sink forgets the replaced report under this hold, so the receipts are this
                // worker's alone.
                self.unqueue(&left);
                self.sink.forget(&left.pusher);
            }
            on_file = reports.get_mut(url);
        }
        let Some(file) = on_file else {
            return;
        };
        let advertised = record.dp_rank_count();
        let stated_set = stated_rank_set(dp_rank, advertised, record.managed_rank_mask());
        let alone = stated_set.flatten() == Some(rank_bit(dp_rank));
        let pushed_set = stated_set.filter(|_| file.pusher.dp_rank().is_none());
        let reset_width =
            pushed_set.is_some_and(|ranks| ranks.is_some() || advertised.is_some_and(|w| w > 0));
        let stamp = (version, received_at);
        if pushed_set.is_some_and(|set| file.outdates(set, stamp, reset_width)) {
            return;
        }
        let restarting = pushed_set.is_some_and(|set| file.rank_set() != set);
        let masked = file.rank_set().is_some();
        let report = &mut file.report;
        // A partial push keeps omitted telemetry from the last report that
        // supplied it. The push always replaces the full list of named values.
        let mut fresh = record.snapshot();
        fresh.dp_rank = dp_rank;
        fresh.sampled_at = Some(sampled_at);
        if !alone {
            fresh.prefill_pending_tokens = None;
        }
        let dropped = record.values_sent().saturating_sub(fresh.values.len());
        if dropped != 0 {
            Metrics::record_engine_load_values_dropped(url, dropped);
        }
        let at = match report
            .loads
            .binary_search_by_key(&dp_rank, |load| load.dp_rank)
        {
            Ok(at) if file.samples[at].older_push(version, received_at, masked) => return,
            Ok(at) if restarting => {
                report.loads[at] = fresh;
                file.samples[at] = RankSample::default();
                at
            }
            Ok(at) => {
                let previous = std::mem::replace(&mut report.loads[at], fresh);
                keep_telemetry(&mut report.loads[at], previous, record.telemetry());
                at
            }
            Err(_)
                if file.set.is_some_and(|s| s.version > version)
                    || file.coverage.blocks_missing(stamp, masked)
                    || self
                        .classic
                        .as_ref()
                        .is_some_and(|c| c.newer_receipt(worker, dp_rank, stamp)) =>
            {
                return;
            }
            Err(at) => {
                report.loads.insert(at, fresh);
                // A row that is new on the file has had nothing stated.
                file.samples.insert(at, RankSample::default());
                at
            }
        };
        file.next_seq = file.next_seq.saturating_add(1);
        let seq = file.next_seq;
        if let Some(stated) = file.samples.get_mut(at) {
            stated.seq = seq;
            let stamps = (sampled_at, received_at, fresh_at);
            stated.date(&mut report.loads[at], stamps, version);
            if let Some(width) = advertised {
                report.loads[at].is_placeholder = width == 0;
            }
            stated.observe_at = report.loads[at]
                .is_placeholder
                .then_some(observe_at)
                .filter(|&obs| obs != sampled_at);
            stated.alone = alone;
            stated.verification = RankVerification::from_push(advertised);
            if file.pusher.dp_rank().is_none() {
                file.coverage.observed |= rank_bit(dp_rank);
                if let Some(width) = advertised.filter(|&width| width > 0) {
                    stated.pushed_width = width as usize;
                }
                if let Some(ranks) = pushed_set {
                    let next = RankSet {
                        ranks,
                        since: received_at,
                        version,
                    };
                    if file.restart_at(next, dp_rank, reset_width) {
                        if let Some(classic) = &self.classic {
                            classic.retain_receipts(worker, &file.report, ranks.unwrap_or(0));
                        }
                    }
                }
            }
        }
        file.sync_rank_count();
        file.sync_sampled_at(sampled_at);
        let report = &mut file.report;
        report.timestamp.clear();
        file.next_completion = NEXT_POLL_COMPLETION.load(Ordering::Relaxed);
        file.revision = NEXT_PUSH_REVISION.fetch_add(1, Ordering::Relaxed);
        // Keep the receipt and its row under the same lock.
        if let Some(classic) = &self.classic {
            let reading = if worker.metadata().overload.is_enabled() {
                file.pushed_for_verdict(version)
            } else {
                Cow::Borrowed(&file.report)
            };
            let demoted = !file.has_deferred(&reading.loads, DEFER_VERDICT)
                && self.published_demoted(worker, None) == Some(true);
            classic.record_at(worker, dp_rank, &reading, received_at, (version, demoted));
        } else {
            self.sink
                .record(worker, dp_rank, report, received_at, sampled_at);
        }
        liveness::on_load_report(
            worker,
            runtime.as_deref(),
            file.report.total_waiting_reqs(),
            record.engine_silence(),
            record.reports_every_step(),
            record.prefill_pending(),
        );
        // A record feeds the DP-rank token cache nothing: its one reader is the HTTP pair router's
        // rank pick, and an HTTP worker pushes no records.
        if !file.queued {
            file.queued = true;
            self.pending_pushed
                .lock()
                .insert(Arc::as_ptr(worker).addr(), Arc::clone(worker));
        }
        drop(reports);
        self.start_pushed_flusher();
        self.pushed_notify.notify_one();
    }

    /// Clear prior width attestations on `worker`'s pushed file on stream reconnect.
    pub fn reset_pushed_verification(&self, worker: &Arc<dyn Worker>) {
        let mut reports = self.pushed_reports.lock();
        if let Some(file) = reports
            .get_mut(worker.url())
            .filter(|file| file.pushed_by(worker))
        {
            file.samples
                .iter_mut()
                .for_each(|s| s.verification = RankVerification::Unattested);
            file.sync_rank_count();
        }
    }

    /// Withdraws `worker`'s pushed load report, queued pushes, receipts, push marker, and engine
    /// stall evidence when its stream is retired, without disturbing any successor at the same URL
    /// or other workers' in-flight polls.
    pub fn retire_pushed_loads(&self, worker: &Arc<dyn Worker>) {
        self.retire_pushed_loads_if(worker, None);
    }

    #[doc(hidden)]
    pub fn retire_pushed_loads_if(&self, worker: &Arc<dyn Worker>, expected_seq: Option<u64>) {
        let url = worker.url();
        let mut reports = self.pushed_reports.lock();
        if !self.worker_registry.is_current_handle(worker) {
            return;
        }
        if let Some(state) = worker.runtime_state() {
            if !state.retire_load_records(expected_seq) {
                return;
            }
        } else if expected_seq.is_some_and(|seq| seq != 0) {
            return;
        }
        let had_pushed = reports.get(url).is_some_and(|file| file.pushed_by(worker));
        if let Some(file) = had_pushed.then(|| reports.remove(url)).flatten() {
            self.unqueue(&file);
        }
        let loads_wanted = self.loads_wanted(std::slice::from_ref(worker));
        let withdraw = self
            .load_state
            .snapshot()
            .sample_has_pushed(worker)
            .is_some_and(|has_pushed| had_pushed || has_pushed || !loads_wanted);
        let key = Arc::as_ptr(worker).addr();
        {
            let mut order = self.polls.lock();
            let had_evicted_push = order
                .evicted_pushers
                .remove(&key)
                .is_some_and(|w| same_worker_weak(&w, worker));
            if had_pushed || had_evicted_push || withdraw || !loads_wanted {
                order.retired += 1;
                let retired = order.retired;
                order.last.entry(key).or_default().retired = retired;
            }
        }
        if had_pushed
            || ((withdraw || !loads_wanted)
                && reports.get(url).is_none_or(|file| file.pushed_by(worker)))
        {
            self.sink.forget(worker);
        }
        if withdraw {
            self.load_state
                .publish(vec![(Arc::clone(worker), LoadOutcome::Empty)]);
        }
    }

    /// Whether the group of `workers` needs live load state: never when the host polls none of
    /// them, and under `--disable-load-monitoring` only when routing, metrics or overload needs it.
    pub fn loads_wanted(&self, workers: &[Arc<dyn Worker>]) -> bool {
        let mut asked = workers
            .iter()
            .filter(|worker| self.sink.polls(worker.as_ref()))
            .peekable();
        if !workers.is_empty() && asked.peek().is_none() {
            return false;
        }
        if !self.conditional_polling {
            return true;
        }
        let routing_needs_load = self.sink.needs_loads();
        let overload_needs_load = asked.any(|w| w.metadata().overload.is_enabled());
        routing_needs_load || self.engine_metrics || overload_needs_load
    }

    fn poll_mode_for(
        &self,
        worker: &Arc<dyn Worker>,
        now: Instant,
        interval: Duration,
    ) -> PollMode {
        let mode = self.sink.poll_mode(worker, now, interval);
        if mode == PollMode::Poll || self.classic.is_none() {
            return mode;
        }
        let reports = self.pushed_reports.lock();
        let Some(file) = reports
            .get(worker.url())
            .filter(|file| file.pushed_by(worker))
        else {
            return PollMode::Poll;
        };
        if self
            .classic
            .as_ref()
            .is_some_and(|c| c.missing_receipt(worker, &file.report, file.rank_set().unwrap_or(0)))
        {
            return PollMode::Fallback;
        }
        let advertised = file.advertised_pushed_dp_ranks();
        if advertised > 0
            && file.report.loads.len() >= advertised
            && file.coverage.floor() > advertised
        {
            return PollMode::Fallback;
        }
        mode
    }

    #[cfg(test)]
    pub(crate) fn poll_mode(&self, url: &str, now: Instant, interval: Duration) -> PollMode {
        self.classic.as_ref().map_or(PollMode::Poll, |classic| {
            classic.poll_mode_of(url, now, interval)
        })
    }

    #[cfg(test)]
    pub(crate) fn has_receipt(&self, url: &str, rank: i32) -> bool {
        self.classic
            .as_ref()
            .is_some_and(|classic| classic.has_receipt(url, rank))
    }

    fn receipts_since(&self, worker: &Arc<dyn Worker>, since: PollStamp) -> u64 {
        self.classic
            .as_ref()
            .map_or(0, |c| c.receipts_since(worker, since))
    }

    fn note_polled_width(
        &self,
        worker: &Arc<dyn Worker>,
        load: &WorkerLoadResponse,
        at: PollStamp,
    ) {
        if worker.dp_rank().is_some() || !self.worker_registry.is_current_handle(worker) {
            return;
        }
        let width = PolledWidth::of(worker, load, at);
        let mut polled = self.polled_dp_ranks.lock();
        if let Some((_, coverage)) = polled
            .get_mut(worker.url())
            .filter(|(w, _)| same_worker_weak(w, worker))
        {
            let stale = coverage.stale_version(at.0);
            let reset = width.complete && !stale;
            coverage.observe(&width, width.ranks, reset, width.verified);
            if !stale && !load.loads.is_empty() {
                coverage.reading = coverage.reading.max(Some(at));
            }
            return;
        }
        let mut coverage = RankCoverage::default();
        coverage.observe(&width, width.ranks, width.complete, width.verified);
        if !load.loads.is_empty() {
            coverage.reading = Some(at);
        }
        if coverage.expected > 1 || coverage.observed != 0 || coverage.reading.is_some() {
            polled.insert(worker.url().to_string(), (Arc::downgrade(worker), coverage));
        }
    }

    /// Floors `dp_rank_count`; returns whether `file`'s width raised it past non-file rules.
    fn floor_rank_count(
        &self,
        worker: &Arc<dyn Worker>,
        file: Option<&PushedFile>,
        load: &mut WorkerLoadResponse,
        polled_rows: usize,
    ) -> bool {
        let is_grpc = *worker.connection_mode() == ConnectionMode::Grpc;
        let mut min_count = if load.loads.len() > polled_rows {
            load.loads.len()
        } else {
            0
        };
        let mut file_learned = 0;
        if worker.dp_rank().is_none()
            && load.ranks_are_dp_ranks()
            && carries_per_rank_telemetry(is_grpc, load)
        {
            let learned = match file {
                Some(file) => file
                    .coverage
                    .floor()
                    .max(file.advertised_pushed_dp_ranks())
                    .max(file.report.loads.len()),
                None => self
                    .polled_dp_ranks
                    .lock()
                    .get(worker.url())
                    .filter(|(w, _)| same_worker_weak(w, worker))
                    .map_or(0, |(_, coverage)| coverage.floor()),
            };
            if file.is_some() {
                file_learned = learned;
            } else {
                min_count = min_count.max(learned);
            }
            // A legacy idle row and a cold placeholder can have identical gauges.
            if load.loads.iter().any(|row| row.is_placeholder) {
                min_count = min_count.max(load.loads.len().saturating_add(1));
            }
        }
        let non_file = min_count;
        let min_count = non_file.max(file_learned);
        if min_count > 0 {
            let floor = i32::try_from(min_count).unwrap_or(i32::MAX);
            if floor > load.dp_rank_count {
                let raised_by_file = file_learned > non_file;
                load.dp_rank_count = floor;
                load.dp_rank_count_unverified = true;
                return raised_by_file;
            }
        }
        false
    }

    #[cfg(test)]
    pub(crate) fn apply_polled_load(
        &self,
        url: &str,
        load: &WorkerLoadResponse,
        polled_at: Instant,
    ) -> usize {
        let worker = self.worker_registry.get_by_url(url);
        let mut load = load.clone();
        if let Some(worker) = &worker {
            floor_declared_rank_count(worker, &mut load);
        }
        if !load.ranks_are_dp_ranks() {
            return 0;
        }
        let mut reports = self.pushed_reports.lock();
        let file = reports
            .get_mut(url)
            .filter(|file| worker.as_ref().is_none_or(|w| file.pushed_by(w)));
        match (file, &worker) {
            (Some(file), _) => {
                self.lay_polled(file, &mut load, None, (polled_at, polled_at), None)
                    .pushed
            }
            (None, Some(worker)) => {
                self.note_polled_width(worker, &load, (None, polled_at));
                0
            }
            (None, None) => 0,
        }
    }

    fn lay_polled(
        &self,
        file: &mut PushedFile,
        load: &mut WorkerLoadResponse,
        host: Option<&HostRanks>,
        (asked, received): (Instant, Instant),
        version: Option<(u64, u64)>,
    ) -> MergedPoll {
        let mut local = PolledRanks::default();
        if let Some(classic) = &self.classic {
            classic.merge(
                &file.pusher,
                load,
                Some(&file.report),
                (version, asked),
                &mut local,
            );
        }
        let width = PolledWidth::of(&file.pusher, load, (version, asked));
        let stale_version = file.samples.iter().any(|sample| {
            sample.version > version || sample.excluded.is_some_and(|(v, _)| v > version)
        }) || file.set.is_some_and(|s| s.version > version)
            || file.coverage.stale_version(version);
        // A partial answer naming a rank outside the pushed set completes no report.
        let outside = !width.complete && file.rank_set().is_some_and(|set| width.ranks & !set != 0);
        let clear_pushed_width = !stale_version && width.complete;
        let polled_verified_width = if !stale_version && width.verified {
            width.polled
        } else {
            0
        };
        let (queued_window, queued_window_term) = file.queued_window();
        let on_file = file.report.loads.len();
        let listed = load.loads.len();
        let placeholder_only_poll = is_placeholder_only_poll(load);
        let mut pushed = 0;
        let (mut added_current, mut placeholder_preserved) = (false, false);
        let mut replayed_push = true;
        let mut excluded = false;
        let mut cutoff = NewestSample::default();
        let mut pushed_ranks = Vec::new();
        let mut placeholder_observe = Vec::new();
        file.retain_rows(|row, sample| {
            let rank = &row.dp_rank;
            let (newer, leaving) = match host {
                Some(host) => {
                    let leaves = host.leaving.contains(rank);
                    let newer = host.newer.as_ref().map_or_else(
                        || !leaves && sample.received.is_some_and(|at| at >= asked),
                        |set| set.contains(rank),
                    );
                    (newer, leaves)
                }
                None => (local.newer.contains(rank), local.leaving.contains(rank)),
            };
            let slot = load.loads.iter().position(|r| r.dp_rank == row.dp_rank);
            let keep_excluded = slot.is_some() && sample.excluded.is_some_and(|(v, _)| v > version);
            let keep_ph = placeholder_only_poll && slot.is_some() && sample.received.is_some();
            let preserve_placeholder = keep_ph && !sample.is_excluded() && !row.is_placeholder;
            placeholder_preserved |= preserve_placeholder;
            if !keep_excluded && !sample.keeps_rank(version, newer) && !preserve_placeholder {
                if let Some(i) = slot {
                    let polled_row = &load.loads[i];
                    let prev_key = polled_row.is_placeholder.then(|| sample.remap_key());
                    row.clone_from(polled_row);
                    let at = *row.sampled_at.get_or_insert(received);
                    let pushed_width =
                        if clear_pushed_width || polled_verified_width > sample.pushed_width {
                            0
                        } else {
                            sample.pushed_width
                        };
                    let verification = sample.verification.on_poll(polled_verified_width);
                    let asked = sample.same_version_poll(version, asked);
                    *sample = RankSample::polled((at, asked), version, pushed_width, verification);
                    sample.remap_key = prev_key;
                    return true;
                }
                if !newer && !leaving {
                    sample.verification = sample.verification.downgrade();
                }
                // An omitted pre-poll row stays out of overload verdicts until refreshed, unless
                // the poll listed no row on an `OverloadWriter` host (an empty poll is no reading
                // there).
                if !newer && !leaving && (version.is_none() || listed > 0) {
                    excluded |= !sample.is_excluded();
                    sample.excluded = sample.excluded.max(Some((version, asked)));
                }
                if !newer && (leaving || !sample.unpublished) {
                    return !leaving;
                }
            }
            replayed_push &= sample.received.is_some() && !sample.unpublished;
            sample.unpublished = false;
            row.verdict_excluded = sample.is_excluded();
            if !row.verdict_excluded {
                cutoff.note(row);
                pushed_ranks.push(row.dp_rank);
                if row.is_placeholder {
                    let observed = |obs| (row.dp_rank, obs, sample.alone);
                    placeholder_observe.extend(sample.observe_at.map(observed));
                }
            }
            if let Some(i) = slot {
                load.loads[i].clone_from(row);
            } else {
                added_current |= !row.verdict_excluded;
                let at = load.loads.iter().position(|r| r.dp_rank > row.dp_rank);
                load.loads
                    .insert(at.unwrap_or(load.loads.len()), row.clone());
            }
            pushed += 1;
            true
        });
        self.unqueue(file);
        file.queued = false;
        let same_members = load.loads.len() == listed;
        let can_remap = !stale_version
            && width.verified
            && !width.complete
            && file.pusher.dp_rank().is_none()
            && width.polled
                >= file
                    .coverage
                    .expected
                    .max(file.advertised_pushed_dp_ranks())
            && (width.polled >= on_file || file.confirms_pushed_set(&width));
        let remapped = same_members && can_remap;
        if remapped {
            file.retain_rows(|row, _| width.ranks & rank_bit(row.dp_rank) != 0);
        }
        let retained = file.report.loads.len();
        let departed = retained < on_file;
        let mut cov = file.coverage;
        let reset_width = !stale_version && (width.complete || departed);
        if file.pusher.dp_rank().is_none() {
            let ranks = if same_members {
                width.ranks
            } else {
                rank_mask(load)
            };
            file.coverage.observe(&width, ranks, reset_width, remapped);
            if !stale_version && listed > 0 && pushed < load.loads.len() {
                file.coverage.reading = file.coverage.reading.max(Some((version, asked)));
            }
        }
        let authoritative = !stale_version && (width.complete || remapped);
        if authoritative && pushed == 0 {
            if let Some(s) = file
                .set
                .filter(|s| s.ranks.is_some() && (version, asked) >= (s.version, s.since))
            {
                let empty = load.loads.is_empty() && width.complete;
                let exact =
                    width.ranks != 0 && width.ranks.count_ones() as usize == load.loads.len();
                if empty || (exact && (s.ranks != Some(width.ranks) || s.version < version)) {
                    let ranks = Some(width.ranks);
                    file.set = Some(RankSet {
                        ranks,
                        since: asked,
                        version,
                    });
                }
            }
        }
        if !stale_version {
            let newer = self.receipts_since(&file.pusher, (version, asked));
            file.restore_polled(
                load,
                ((version, asked), received),
                (width.ranks, same_members, newer),
            );
        }
        file.sync_rank_count();
        file.sync_sampled_at(received);
        let keep = file.rank_set().unwrap_or(0);
        let report = &mut file.report;
        if departed || authoritative {
            if let Some(classic) = &self.classic {
                classic.retain_receipts(&file.pusher, report, keep);
            }
        }
        if pushed > 0 {
            load.dp_rank_count_unverified = true;
            load.sampled_at = Some(cutoff.get().map_or(received, |at| at.min(received)));
            for row in &mut load.loads {
                row.sampled_at.get_or_insert(received);
            }
        }
        let min_ranks = usize::try_from(load.dp_rank_count).unwrap_or(0).max(1);
        let mut excluded_complete = !same_members && !added_current && listed >= min_ranks;
        excluded_complete &= load.current_ranks().count() == listed
            && !(outside && (!can_remap || pushed > load.loads.len() - listed));
        let grpc = *file.pusher.connection_mode() == ConnectionMode::Grpc;
        let has_tok = || load.current_ranks().any(|r| r.max_total_num_tokens > 0);
        if excluded_complete && file.pusher.dp_rank().is_none() && (grpc || has_tok()) {
            cov.observe(&width, width.ranks, reset_width, can_remap);
            let floor = cov.floor().max(file.advertised_pushed_dp_ranks());
            excluded_complete = !load.current_ranks().any(|r| r.is_placeholder)
                && (can_remap || listed >= floor.max(file.report.loads.len()));
        }
        if outside && (!remapped || pushed > 0) {
            let more = i32::try_from(load.loads.len() + 1).unwrap_or(i32::MAX);
            load.dp_rank_count = load.dp_rank_count.max(more);
            load.dp_rank_count_unverified = true;
            replayed_push = false;
        }
        replayed_push &= pushed > 0 && pushed == load.loads.len() && !excluded && !departed;
        MergedPoll {
            pushed,
            excluded_complete,
            added_current,
            replayed_push,
            placeholder_preserved,
            queued_window,
            queued_window_term,
            pushed_ranks,
            placeholder_observe,
        }
    }

    fn end_tick<T: std::borrow::Borrow<WorkerLoadResponse>>(
        &self,
        workers: &[Arc<dyn Worker>],
        group_loads: &[(Arc<dyn Worker>, T, bool)],
    ) {
        let reports: Vec<PolledReport<'_>> = group_loads
            .iter()
            .map(|(worker, report, carries_rank_capacity)| PolledReport {
                worker,
                report: report.borrow(),
                carries_rank_capacity: *carries_rank_capacity,
            })
            .collect();
        self.sink.tick(&GroupTick {
            workers,
            reports: &reports,
        });
    }

    /// Only a later answer supersedes a report or withdrawal. A later failure
    /// retires that answer, even when another group delivers the failure first.
    fn begin_delivery(
        &self,
        run: u64,
        engines: &mut Vec<PollAnswer>,
        failures: &mut FxHashMap<usize, u64>,
    ) -> Option<PollTurn<'_, G>> {
        let mut order = self.polls.lock();
        self.delivered
            .wait_while(&mut order, |o| o.delivering.is_some() && o.run == run);
        if run != order.run {
            return None;
        }
        engines.retain_mut(|answer| {
            let recovery_only = answer.recovery_only;
            answer.engine.retain(|(worker, response)| {
                let key = Arc::as_ptr(worker).addr();
                let empty = response.as_ref().is_none_or(|load| load.loads.is_empty());
                if order.is_retired(key, answer.started) || (empty && recovery_only) {
                    return false;
                }
                if !self.load_state.is_current_incarnation(worker) {
                    // Failures still name the workers asked.
                    return response.is_none();
                }
                let last = order.last.entry(key).or_default();
                if answer.completed <= last.answered
                    || (response.is_none() && answer.completed <= last.failed)
                {
                    return false;
                }
                if response.is_none() {
                    last.failed = answer.completed;
                } else {
                    last.answered = answer.completed;
                }
                if last.failed > last.answered {
                    failures.insert(key, last.failed);
                }
                true
            });
            !answer.engine.is_empty()
        });
        order.delivering = Some(std::thread::current().id());
        Some(PollTurn(self))
    }

    fn publish_polled(
        &self,
        run: u64,
        model_id: &str,
        workers: &[Arc<dyn Worker>],
        mut engines: Vec<PollAnswer>,
    ) -> bool {
        let mut failures = FxHashMap::default();
        let Some(_delivery) = self.begin_delivery(run, &mut engines, &mut failures) else {
            return false;
        };
        if engines.is_empty() {
            self.end_tick::<WorkerLoadResponse>(workers, &[]);
            return true;
        }
        let mut told = false;
        for answer in &engines {
            told |= self.tell_failure(&answer.engine, answer.asked);
        }
        // A sink that restarts the monitor from that call ends this run.
        if told && self.polls.lock().run != run {
            return false;
        }
        // A push between merge and publication could be withdrawn by the older poll.
        let mut reports = self.pushed_reports.lock();
        {
            let order = self.polls.lock();
            if order.run != run {
                return false;
            }
            engines.retain_mut(|answer| {
                answer.engine.retain(|(worker, _)| {
                    !order.is_retired(Arc::as_ptr(worker).addr(), answer.started)
                });
                !answer.engine.is_empty()
            });
        }
        let mut outcomes = Vec::with_capacity(engines.len());
        let mut terms = Vec::with_capacity(engines.len());
        let mut group_loads = Vec::new();
        let mut timestamp = None;
        let (mut batch_demoted, mut remaining) = (BatchDemoted::default(), engines.len());
        for answer in engines {
            remaining -= 1;
            let mut engine = answer.engine;
            engine.retain(|(worker, response)| {
                if !self.load_state.is_current_incarnation(worker) {
                    return false;
                }
                let file = reports.get(worker.url()).filter(|f| f.pushed_by(worker));
                if let (Some(file), Some(load)) = (file, response.as_ref()) {
                    let newer = self.receipts_since(worker, (answer.version, answer.asked));
                    if file.overrules(load, (answer.version, answer.asked), newer) {
                        return false;
                    }
                }
                let key = Arc::as_ptr(worker).addr();
                let Some(&failed) = failures.get(&key) else {
                    return true;
                };
                if file.is_some_and(|f| f.next_completion > failed) {
                    failures.remove(&key);
                    return response.is_some();
                }
                true
            });
            let times = (answer.asked, answer.received);
            let state = (&failures, Some(&batch_demoted));
            let merged = self.merge_poll(&mut reports, &mut engine, times, answer.version, state);
            let track_batch = remaining > 0 && self.classic.is_some();
            for ((worker, response), merge) in engine.into_iter().zip(merged) {
                let key = Arc::as_ptr(&worker).addr();
                let Some(load) = response else {
                    let push = self.queued_report(&mut reports, &worker, &mut timestamp);
                    clear_deferred(&mut reports, &worker);
                    if track_batch {
                        let d = self.published_demoted(&worker, Some(&batch_demoted));
                        batch_demoted.insert(key, (push.is_some() || d.is_some()).then_some(true));
                    }
                    let (outcome, term) = push.map_or((LoadOutcome::Failed, 0), |(o, t)| {
                        (LoadOutcome::retired(o), t)
                    });
                    outcomes.push((worker, outcome));
                    terms.push((term, 0));
                    continue;
                };
                if load.current_ranks().next().is_none() {
                    clear_deferred(&mut reports, &worker);
                    let _ = track_batch.then(|| batch_demoted.insert(key, Some(true)));
                    outcomes.push((worker, LoadOutcome::Empty));
                    terms.push((0, 0));
                    continue;
                }
                let load = Arc::new(load);
                let mut report =
                    LoadOutcome::report_with_observe(Arc::clone(&load), &merge.placeholder_observe)
                        .with_push_report(merge.revision, merge.freshness, merge.report_fresh);
                if merge.has_pushed {
                    report = report.with_pushed();
                }
                if merge.transient_window {
                    report = report.transient_window();
                }
                let retired = failures.contains_key(&key);
                if track_batch {
                    let d = self.published_demoted(&worker, Some(&batch_demoted)) == Some(true);
                    batch_demoted.insert(key, Some(retired || (merge.keep_demoted && d)));
                }
                if retired {
                    report = report.retired();
                } else if merge.replayed_push {
                    report = report.replayed();
                }
                report = report.with_poll_context(merge.keep_demoted, merge.poll_window);
                outcomes.push((Arc::clone(&worker), report));
                terms.push((merge.window_term, merge.queued_window_term));
                group_loads.push((worker, load, merge.carries_capacity));
            }
        }
        debug!(
            "Fetched loads from {}/{} polled workers for {model_id}",
            group_loads.len(),
            outcomes.len()
        );
        let skipped = self.load_state.publish_at(outcomes, &terms);
        // Kept under `pushed_reports`: a retirement either fences this poll above or forgets
        // these ranks after the write, so the classic sink's tick below gets no reports.
        if let Some(classic) = &self.classic {
            let snap = self.load_state.snapshot();
            let polled: Vec<_> = group_loads
                .iter()
                .filter(|(w, _, _)| snap.sample_for(w).is_some())
                .map(|(w, r, cap)| PolledReport {
                    worker: w,
                    report: r,
                    carries_rank_capacity: *cap,
                })
                .collect();
            let tick = GroupTick {
                workers: &[],
                reports: &polled,
            };
            classic.update_rank_cache(&tick);
        }
        drop(reports);
        if !group_loads.is_empty() {
            let rows = group_loads.iter().map(|(_, load, _)| load.loads.len());
            let published = rows.sum::<usize>().saturating_sub(skipped);
            if published > 0 {
                self.poll_counts.published(published);
            }
        }
        let tail: &[_] = if self.classic.is_some() {
            &[]
        } else {
            &group_loads
        };
        self.end_tick(workers, tail);
        true
    }

    #[cfg(test)]
    fn reconcile_engine(&self, engine: &mut [MemberAnswer], polled_at: Instant) -> Vec<bool> {
        self.reconcile_poll(engine, polled_at, None)
    }

    #[cfg(test)]
    fn reconcile_poll(
        &self,
        engine: &mut [MemberAnswer],
        polled_at: Instant,
        version: Option<(u64, u64)>,
    ) -> Vec<bool> {
        self.tell_failure(engine, polled_at);
        let times = (polled_at, Instant::now());
        let mut reports = self.pushed_reports.lock();
        let empty = FxHashMap::default();
        self.merge_poll(&mut reports, engine, times, version, (&empty, None))
            .into_iter()
            .map(|merge| merge.carries_capacity)
            .collect()
    }

    // A host can reenter here. The gateway applies failures under the reports lock.
    fn tell_failure(&self, engine: &[MemberAnswer], at: Instant) -> bool {
        let told = self.classic.is_none()
            && !engine.is_empty()
            && engine.iter().all(|(_, response)| response.is_none());
        if told {
            let members: Vec<_> = engine
                .iter()
                .map(|(worker, _)| Arc::clone(worker))
                .collect();
            self.sink.fetch_failed(&members, at);
        }
        told
    }

    fn published_demoted(&self, w: &Arc<dyn Worker>, batch: Option<&BatchDemoted>) -> Option<bool> {
        if let Some(&state) = batch.and_then(|b| b.get(&Arc::as_ptr(w).addr())) {
            return state;
        }
        let snap = self.load_state.snapshot();
        match snap.update_for(w)? {
            super::state::LoadUpdate::Withdrawn(_) => Some(true),
            super::state::LoadUpdate::Sample(s) if s.starting => None,
            super::state::LoadUpdate::Sample(_) => Some(snap.report_for_worker(w).is_none()),
        }
    }

    fn merge_poll(
        &self,
        reports: &mut FxHashMap<String, PushedFile>,
        engine: &mut [MemberAnswer],
        (asked, received): (Instant, Instant),
        version: Option<(u64, u64)>,
        (retired, batch): (&FxHashMap<usize, u64>, Option<&BatchDemoted>),
    ) -> Vec<PollMerge> {
        if self.classic.is_none() && engine.iter().all(|(_, response)| response.is_none()) {
            return vec![PollMerge::default(); engine.len()];
        }
        for (worker, response) in &mut *engine {
            if let Some(load) = response.as_mut() {
                floor_declared_rank_count(worker, load);
            }
        }
        let host = self.classic.is_none().then(|| {
            let members: Vec<_> = engine
                .iter()
                .map(|(worker, response)| PolledMember {
                    worker,
                    answer: response.as_ref(),
                    on_file: reports
                        .get(worker.url())
                        .filter(|file| file.pushed_by(worker))
                        .map(|file| &file.report),
                })
                .collect();
            let listed = members
                .iter()
                .any(|m| m.answer.is_some_and(|load| !load.loads.is_empty()));
            let (newer, leaving) = if listed {
                let ranks = self.sink.report(&members, asked);
                (Some(ranks.newer.into_iter().collect()), ranks.leaving)
            } else {
                (None, self.sink.report_empty(&members, asked))
            };
            HostRanks {
                newer,
                leaving: leaving.into_iter().collect(),
            }
        });
        let mut timestamp = None;
        let mut capacity = Vec::with_capacity(engine.len());
        for (worker, response) in engine {
            let mut file = reports
                .get_mut(worker.url())
                .filter(|file| file.pushed_by(worker));
            let mut merged = MergedPoll::default();
            let mut carries_capacity = false;
            let mut transient_window = false;
            let (mut remap_poll, mut keep_demoted) = (false, false);
            let mut has_pushed = false;
            let mut poll_sampled_at = received;
            if let Some(load) = response {
                // A gateway rollup repeats rank numbers across downstream workers.
                let ranks = load.ranks_are_dp_ranks();
                carries_capacity = ranks && load.has_absolute_token_data();
                let sampled_at = *load.sampled_at.get_or_insert(received);
                poll_sampled_at = sampled_at;
                if ranks {
                    let polled_rows = load.loads.len();
                    let before_count = load.dp_rank_count;
                    let before_unverified = load.dp_rank_count_unverified;
                    match file.as_deref_mut() {
                        Some(file) => {
                            merged = self.lay_polled(
                                file,
                                load,
                                host.as_ref(),
                                (asked, sampled_at),
                                version,
                            );
                            if merged.pushed > 0 && merged.pushed == load.loads.len() {
                                file.stamp(load, &mut timestamp);
                            }
                        }
                        None => self.note_polled_width(worker, load, (version, asked)),
                    }
                    let pushed_count = load.dp_rank_count != before_count
                        || load.dp_rank_count_unverified != before_unverified;
                    if !load.loads.is_empty() {
                        let file_floored =
                            self.floor_rank_count(worker, file.as_deref(), load, polled_rows);
                        if merged.pushed > 0
                            && file
                                .as_deref()
                                .is_some_and(|file| file.matches_verified_report(load))
                        {
                            load.dp_rank_count_unverified = false;
                        }
                        let all_pushed = merged.pushed > 0 && merged.pushed == load.loads.len();
                        let r = merged.added_current || all_pushed || merged.placeholder_preserved;
                        remap_poll = r && load.dp_rank_count_unverified;
                        transient_window = remap_poll
                            && file
                                .as_deref()
                                .is_some_and(|file| file.is_conflicting_remap_union(load));
                        if transient_window {
                            if let Some(file) = file.as_deref() {
                                let at = Some((version, asked));
                                file.exclude_superseded_remap_ranks(load, at, None);
                                if all_pushed {
                                    if let Some(at) = NewestSample::of(load.current_ranks()) {
                                        load.sampled_at = Some(at);
                                    }
                                } else {
                                    load.sampled_at = Some(NewestSample::poll_cutoff(
                                        load.current_ranks().map(|r| (r, r.sampled_at)),
                                        &merged.pushed_ranks,
                                        sampled_at,
                                    ));
                                }
                            }
                        }
                        let no_def = |f: &PushedFile| !f.has_deferred(&load.loads, DEFER_SNAPSHOT);
                        keep_demoted =
                            merged.placeholder_preserved && file.as_deref().is_none_or(no_def);
                        has_pushed =
                            file.is_some() && (merged.pushed > 0 || pushed_count || file_floored);
                    }
                }
            }
            let (revision, freshness, report_fresh) = file
                .as_deref()
                .filter(|_| merged.pushed > 0)
                .map_or((0, None, None), |f| {
                    let freshness = response.as_ref().and_then(|l| f.freshness_for(l));
                    let report_fresh =
                        freshness
                            .as_deref()
                            .zip(response.as_ref())
                            .map(|(fresh, l)| {
                                NewestSample::poll_cutoff(
                                    l.loads
                                        .iter()
                                        .zip(fresh)
                                        .filter(|(r, _)| !r.verdict_excluded)
                                        .map(|(r, &at)| (r, r.sampled_at.max(at))),
                                    &merged.pushed_ranks,
                                    poll_sampled_at,
                                )
                            });
                    (f.revision, freshness, report_fresh)
                });
            let window_term = match (file.as_deref(), response.as_ref()) {
                (Some(f), Some(l)) if l.ranks_are_dp_ranks() => f.window_term(&l.loads, version),
                _ => version.map_or(0, |(t, _)| t),
            };
            let excl = (!transient_window && merged.excluded_complete)
                .then_some(!merged.pushed_ranks.is_empty());
            capacity.push(PollMerge {
                carries_capacity,
                replayed_push: merged.replayed_push,
                keep_demoted,
                revision,
                freshness,
                report_fresh,
                transient_window,
                window_term,
                queued_window_term: merged.queued_window_term,
                poll_window: (excl, merged.queued_window),
                has_pushed,
                placeholder_observe: std::mem::take(&mut merged.placeholder_observe),
            });
            let Some(load) = response.as_ref().filter(|load| !load.loads.is_empty()) else {
                if let Some(classic) = &self.classic {
                    let member = PolledMember {
                        worker,
                        answer: response.as_ref(),
                        on_file: None,
                    };
                    classic.report_empty(&[member], asked);
                }
                continue;
            };
            // Skip liveness when every row came from an already-judged push.
            if merged.pushed < load.loads.len() {
                let state = worker.runtime_state();
                let waiting = load.total_waiting_reqs();
                liveness::on_load_poll(worker, state.as_deref(), waiting);
            }
            let is_retired = retired.contains_key(&Arc::as_ptr(worker).addr());
            if let Some(classic) = &self.classic {
                if version.is_some() || !is_retired {
                    let d = keep_demoted && self.published_demoted(worker, batch) == Some(true);
                    let stamp = (version, remap_poll.then_some(asked), is_retired || d);
                    classic.judge_poll(worker, load, file.as_deref_mut(), &merged, stamp);
                }
            }
            if let Some(f) = file.filter(|_| !is_retired) {
                f.clear_deferred_for(&load.loads, !0);
            }
        }
        capacity
    }

    fn start_pushed_flusher(self: &Arc<Self>) {
        let mut task = self.pushed_flush_task.lock();
        if task.as_ref().is_some_and(|task| !task.is_finished()) {
            return;
        }
        let monitor = Arc::downgrade(self);
        let notify = Arc::clone(&self.pushed_notify);
        #[expect(
            clippy::disallowed_methods,
            reason = "ends when the monitor is stopped or dropped; the stop alone waits on it"
        )]
        let handle = tokio::spawn(async move {
            loop {
                notify.notified().await;
                tokio::time::sleep(PUSHED_PUBLISH_WINDOW).await;
                let Some(monitor) = monitor.upgrade() else {
                    return;
                };
                monitor.flush_pushed();
            }
        });
        *task = Some(handle);
    }

    fn unqueue(&self, file: &PushedFile) {
        if file.queued {
            self.pending_pushed
                .lock()
                .remove(&Arc::as_ptr(&file.pusher).addr());
        }
    }

    fn queued_report(
        &self,
        reports: &mut FxHashMap<String, PushedFile>,
        worker: &Arc<dyn Worker>,
        timestamp: &mut Option<String>,
    ) -> Option<(LoadOutcome, u64)> {
        let file = reports
            .get_mut(worker.url())
            .filter(|f| f.queued && f.pushed_by(worker))?;
        self.unqueue(file);
        file.take_queued(timestamp)
    }

    /// A join takes its own queued push under the same lock as the flusher.
    fn publish_ready(&self, workers: impl IntoIterator<Item = Arc<dyn Worker>>, rebuild: bool) {
        let mut reports = self.pushed_reports.lock();
        if rebuild {
            let all = reports.values_mut().flat_map(|f| &mut f.samples);
            all.for_each(|s| s.deferred *= u8::from(s.unpublished));
        }
        let mut timestamp = None;
        let (mut starts, mut terms) = (Vec::new(), Vec::new());
        for worker in workers
            .into_iter()
            .filter(|worker| self.load_state.is_current_incarnation(worker))
        {
            let (report, term) = self
                .queued_report(&mut reports, &worker, &mut timestamp)
                .unwrap_or((LoadOutcome::Start, 0));
            starts.push((worker, report));
            terms.push((term, 0));
        }
        if rebuild {
            self.load_state.recover_at(starts, &terms);
        } else {
            self.load_state.publish_at(starts, &terms);
        }
    }

    pub(crate) fn flush_pushed(&self) {
        let mut reports = self.pushed_reports.lock();
        let mut pending = self.pending_pushed.lock();
        if pending.is_empty() {
            return;
        }
        let mut timestamp = None;
        let mut fresh = Vec::with_capacity(pending.len());
        let mut terms = Vec::with_capacity(pending.len());
        pending.retain(|_, worker| {
            let Some(file) = reports
                .get_mut(worker.url())
                .filter(|file| file.pushed_by(worker))
            else {
                return false;
            };
            if !self.load_state.is_current_incarnation(worker) {
                if self.worker_registry.is_current_handle(worker) {
                    return true;
                }
                file.queued = false;
                return false;
            }
            if let Some((report, term)) = file.take_queued(&mut timestamp) {
                fresh.push((Arc::clone(worker), report));
                terms.push((term, 0));
            }
            false
        });
        drop(pending);
        if !fresh.is_empty() {
            self.load_state.publish_at(fresh, &terms);
        }
    }

    /// Publishes the pushed reports at once, without the window's wait, for a host's tests.
    #[cfg(any(test, feature = "test-util"))]
    pub fn flush_pushed_for_test(&self) {
        self.flush_pushed();
    }

    #[cfg(test)]
    pub(crate) fn pending_pushed_len(&self) -> usize {
        self.pending_pushed.lock().len()
    }

    /// The current published load snapshot — what routing is acting on, and what `GET /loads`
    /// serves.
    pub fn load_snapshot(&self) -> Arc<LoadSnapshot> {
        self.load_state.snapshot()
    }

    /// Subscribe to the shared per-worker load snapshots.
    pub fn subscribe(&self) -> LoadReceiver {
        self.load_state.subscribe()
    }

    /// Subscribe to registry events, run a synchronous bootstrap reconcile, and spawn the
    /// background event task.
    pub fn start_event_loop(self: &Arc<Self>) {
        // Capture the receiver before reconciling so events that fire
        // during reconcile are buffered, not lost.
        let events_rx = self.worker_registry.subscribe_monitor_events();

        self.reconcile_from_registry();

        // The task holds a `Weak<Self>`: an `Arc` would form a cycle with the stored `JoinHandle`,
        // so `Drop` would never run.
        let monitor = Arc::downgrade(self);
        #[expect(
            clippy::disallowed_methods,
            reason = "WorkerMonitor event loop runs for the lifetime of the registry; the JoinHandle is stored on the monitor and aborted at its stop or in Drop"
        )]
        let handle = tokio::spawn(async move {
            run_event_loop(monitor, events_rx).await;
        });

        replace(&self.event_task, handle);

        let mut flusher = self.eviction_flush_task.lock();
        if flusher.as_ref().is_none_or(JoinHandle::is_finished) {
            let load_state = Arc::clone(&self.load_state);
            let monitor = Arc::downgrade(self);
            #[expect(
                clippy::disallowed_methods,
                reason = "eviction flusher runs for the monitor's lifetime; the JoinHandle is stored on the monitor and aborted at its stop or in Drop"
            )]
            let flush_handle = tokio::spawn(async move {
                eviction_flush_loop(load_state, monitor).await;
            });
            *flusher = Some(flush_handle);
        }
        drop(flusher);

        let monitor = Arc::downgrade(self);
        #[expect(
            clippy::disallowed_methods,
            reason = "liveness sweep runs for the monitor's lifetime; the JoinHandle is stored on the monitor and aborted at its stop or in Drop"
        )]
        let sweep_handle = tokio::spawn(async move {
            liveness_sweep_loop(monitor).await;
        });
        replace(&self.liveness_sweep_task, sweep_handle);
    }

    /// Called by no task of the monitor: the call waits for each of them. Dropping the host's
    /// handle need not stop polling: overlapping polls can keep the monitor alive. A host makes its
    /// stops and starts in turn: a start beside a stop that still waits keeps only its event task.
    pub async fn stop(&self) {
        Awaited::out_of(&self.event_task).ended().await;
        // No group starts behind the event task's end, so the tasks taken
        // here are every task that stands.
        let mut ending: Vec<JoinHandle<()>> = Vec::new();
        for task in [
            &self.eviction_flush_task,
            &self.liveness_sweep_task,
            &self.pushed_flush_task,
        ] {
            ending.extend(task.lock().take());
        }
        {
            let mut handles = self.group_handles.lock();
            ending.extend(handles.drain().map(|(_, state)| state.handle));
        }
        // Each is told to end ahead of the first wait: a stop dropped there
        // drops handles of tasks that are ending.
        for task in &ending {
            task.abort();
        }
        for mut task in ending {
            ended(&mut task).await;
        }
        for worker in self.worker_registry.get_all() {
            if let Some(state) = worker.runtime_state() {
                state.forget_load_records();
            }
        }
        // Every pusher is evicted ahead of the reset, which by itself keeps the file of a worker
        // that stays `Ready`.
        let pushers: Vec<Arc<dyn Worker>> = self
            .pushed_reports
            .lock()
            .values()
            .map(|file| Arc::clone(&file.pusher))
            .collect();
        for pusher in &pushers {
            self.evict_worker_loads(pusher);
        }
        self.polled_dp_ranks.lock().clear();
        self.stop_all_groups();
    }

    pub(crate) fn stop_all_groups(&self) {
        self.reset_groups(None);
    }

    fn reset_groups(&self, ready: Option<Vec<Arc<dyn Worker>>>) {
        let drained: Vec<(WorkerGroupKey, GroupState)> = {
            let mut handles = self.group_handles.lock();
            handles.drain().collect()
        };

        if !drained.is_empty() {
            info!("Stopping all {} load monitor groups", drained.len());
            for (key, state) in drained {
                debug!("Stopping load monitor group: {key}");
                state.handle.abort();
            }
        }

        let caller = std::thread::current().id();
        {
            let mut order = self.polls.lock();
            order.run += 1;
            order.last.clear();
            self.delivered.notify_all();
            self.delivered
                .wait_while(&mut order, |o| o.delivering.is_some_and(|by| by != caller));
            if order.delivering.is_some() {
                order.resets_behind.push(ready);
                return;
            }
            order.delivering = Some(caller);
        }
        let _turn = PollTurn(self);
        self.reset_state(ready);
    }

    fn reset_state(&self, ready: Option<Vec<Arc<dyn Worker>>>) {
        self.evict_lost_pushers();
        self.flush_pending_evictions();

        let clear_evicted = ready.is_none();
        match ready {
            Some(workers) => self.publish_ready(workers, true),
            None => self.load_state.clear(),
        }
        self.native_loads_memo.clear();
        self.polled_dp_ranks.lock().retain(|_, (w, _)| {
            w.upgrade()
                .is_some_and(|w| self.load_state.is_current_incarnation(&w))
        });
        if clear_evicted {
            self.polls.lock().evicted_pushers.clear();
        } else {
            self.polls.lock().evicted_pushers.retain(|_, w| {
                w.upgrade()
                    .is_some_and(|w| self.worker_registry.is_current_handle(&w))
            });
        }
        self.sink.reset();
    }

    fn reconcile_from_registry(self: &Arc<Self>) {
        let mut workers = self.worker_registry.get_all();
        workers.retain(|worker| {
            worker.status() == WorkerStatus::Ready
                && self.loads_wanted(std::slice::from_ref(worker))
        });
        self.reset_groups(Some(workers));
        for key in self.worker_registry.load_group_keys() {
            self.reconcile_group(&key);
        }
    }

    fn reconcile_group(self: &Arc<Self>, key: &WorkerGroupKey) {
        let summary = self.worker_registry.load_group_summary(key);

        if summary.member_count == 0 {
            self.stop_group(key);
            return;
        }

        let desired_interval = group_interval(summary, self.default_interval);

        let needs_start = {
            let mut handles = self.group_handles.lock();
            match handles.get(key) {
                Some(state) if state.interval == desired_interval => false,
                Some(_) => {
                    if let Some(old) = handles.remove(key) {
                        debug!("Restarting load monitor group {key} with new interval {desired_interval:?}");
                        old.handle.abort();
                    }
                    true
                }
                None => true,
            }
        };

        if needs_start {
            self.spawn_group_loop(key.clone(), desired_interval);
        }
    }

    /// Does not evict cached loads: callers must invoke [`Self::evict_worker_loads`] separately,
    /// since a stopped loop never gets a next tick to prune them.
    fn stop_group(&self, key: &WorkerGroupKey) {
        let removed = {
            let mut handles = self.group_handles.lock();
            handles.remove(key)
        };

        if let Some(state) = removed {
            info!("Stopping load monitor for empty group {key}");
            state.handle.abort();
        }
    }

    fn evict_lost_pushers(&self) {
        let lost: Vec<Arc<dyn Worker>> = self
            .pushed_reports
            .lock()
            .values()
            .filter(|file| {
                let current = self.worker_registry.is_current_handle(&file.pusher);
                !current
                    || !matches!(
                        file.pusher.status(),
                        WorkerStatus::Ready | WorkerStatus::Pending
                    )
            })
            .map(|file| Arc::clone(&file.pusher))
            .collect();
        for pusher in &lost {
            self.evict_worker_loads(pusher);
        }
    }

    fn evict_worker_loads(&self, worker: &Arc<dyn Worker>) {
        let key = Arc::as_ptr(worker).addr();
        let url = worker.url();
        self.native_loads_memo
            .remove_if(url, |_, file| file.is_of(worker));
        {
            let mut reports = self.pushed_reports.lock();
            {
                let mut polled = self.polled_dp_ranks.lock();
                if polled
                    .get(url)
                    .is_some_and(|(w, _)| same_worker_weak(w, worker))
                {
                    polled.remove(url);
                }
            }
            let mut evicted_push = false;
            if reports.get(url).is_none_or(|file| file.pushed_by(worker)) {
                // The sink forgets under this hold, so a record of the next worker at the URL lands
                // behind it and keeps its receipt.
                let report = reports.remove(url);
                self.sink.forget(worker);
                if let Some(file) = report {
                    self.unqueue(&file);
                    evicted_push = true;
                }
            }
            if !self.worker_registry.is_current_handle(worker) {
                let mut order = self.polls.lock();
                order.last.remove(&key);
                order.evicted_pushers.remove(&key);
            } else if evicted_push {
                self.polls
                    .lock()
                    .evicted_pushers
                    .insert(key, Arc::downgrade(worker));
            }
        }
        self.load_state.enqueue_eviction(Arc::clone(worker));
    }

    pub(crate) fn flush_pending_evictions(&self) {
        self.load_state.apply_pending_evictions();
    }

    fn spawn_group_loop(self: &Arc<Self>, key: WorkerGroupKey, interval: Duration) {
        info!("Starting load monitor for group {key} with interval {interval:?}");

        let monitor = Arc::downgrade(self);
        let group_key = key.clone();
        let joins = Arc::new(Joined::default());
        let joined = Arc::clone(&joins);
        let open = OpenFetches::new(self);

        #[expect(
            clippy::disallowed_methods,
            reason = "Group polling loop runs for the lifetime of the group; the JoinHandle is stored in group_handles and aborted on group removal, or at the monitor's stop or drop"
        )]
        let handle = tokio::spawn(async move {
            group_monitor_loop(monitor, group_key, interval, joined, open).await;
        });

        let mut handles = self.group_handles.lock();
        // Two reconciles of one group can each spawn a loop: the one written over is aborted, so
        // none polls on with no handle.
        let state = GroupState {
            handle,
            interval,
            joins,
        };
        if let Some(replaced) = handles.insert(key, state) {
            replaced.handle.abort();
        }
    }

    fn collect_worker_group_keys(
        &self,
        worker: &Arc<dyn Worker>,
        extra_models: &[String],
    ) -> Vec<WorkerGroupKey> {
        let worker_type = *worker.worker_type();
        let connection_mode = *worker.connection_mode();
        let extra_keys = extra_models.iter().map(|model_id| WorkerGroupKey {
            model_id: model_id.clone(),
            worker_type,
            connection_mode,
        });
        let mut seen = FxHashSet::default();
        extra_keys
            .chain(self.worker_registry.indexed_group_keys(worker))
            .chain(group_keys_for_worker(worker))
            .filter(|key| seen.insert(key.clone()))
            .collect()
    }

    fn ask_joined(&self, worker: &Arc<dyn Worker>) {
        if !self.load_state.is_current_incarnation(worker) {
            return;
        }
        if self.loads_wanted(std::slice::from_ref(worker)) {
            self.publish_ready([Arc::clone(worker)], false);
        }
        let mut keys = self.worker_registry.indexed_group_keys(worker);
        if keys.is_empty() {
            keys = group_keys_for_worker(worker);
        }
        let handles = self.group_handles.lock();
        for key in keys {
            if let Some(state) = handles.get(&key) {
                state
                    .joins
                    .workers
                    .lock()
                    .insert(worker.url().to_owned(), Arc::clone(worker));
                state.joins.wake.notify_one();
            }
        }
    }

    fn forget_joined(&self, worker: &Arc<dyn Worker>, keys: &[WorkerGroupKey]) {
        let handles = self.group_handles.lock();
        for key in keys {
            if let Some(state) = handles.get(key) {
                let mut joined = state.joins.workers.lock();
                if joined
                    .get(worker.url())
                    .is_some_and(|joined| Arc::ptr_eq(joined, worker))
                {
                    joined.remove(worker.url());
                }
            }
        }
    }

    pub(crate) async fn fetch_http_load(
        worker: &Arc<dyn Worker>,
        native_loads_memo: Option<&DashMap<String, NativeLoadsFile>>,
        started: u64,
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        match Self::fetch_native_loads(worker, native_loads_memo, started).await {
            Ok((path, load)) => {
                liveness::on_contact(worker);
                Ok(Self::scoped_native_load(path, load, worker.dp_rank()))
            }
            Err(native) => Self::fetch_http_gauges(worker, native).await,
        }
    }

    /// An error is a failed poll: with the reason the last failed read ended on, or with none where
    /// no route is there.
    async fn fetch_native_loads(
        worker: &Arc<dyn Worker>,
        native_loads_memo: Option<&DashMap<String, NativeLoadsFile>>,
        started: u64,
    ) -> Result<(NativeLoadsPath, WorkerLoadResponse), Option<FetchFailure>> {
        // Only `Ready` workers are polled, so a definitive "no such endpoint" cannot be a warm-up
        // artifact and is safe to memoize.
        let on_file = native_loads_memo.and_then(|store| {
            let found = store
                .get(worker.url())
                .map(|file| (file.is_of(worker), file.memo, file.number));
            match found {
                Some((true, memo, number)) => Some((memo, number)),
                Some((false, _, number)) if number > started => None,
                _ => {
                    let mut file = store
                        .entry(worker.url().to_string())
                        .or_insert_with(|| NativeLoadsFile::put_by(worker, started));
                    if !file.is_of(worker) {
                        if file.number > started {
                            return None;
                        }
                        *file = NativeLoadsFile::put_by(worker, started);
                    }
                    Some((file.memo, file.number))
                }
            }
        });
        let known = on_file.map(|(memo, _)| memo).unwrap_or_default();
        let mut memo = known;

        let mut response = Err(None);
        for path in known.candidates() {
            match Self::probe_native_loads(worker, path).await {
                NativeLoads::Available(load) => {
                    memo.record_answered(path);
                    response = Ok((path, load));
                    break;
                }
                // On a route that had answered, an unreadable body is one bad answer; on a route
                // that never answered it means something else is mounted, as definitive as a 404.
                NativeLoads::Unreadable(reason) => {
                    if known.answered != Some(path) {
                        memo.record_absent(path);
                    }
                    response = Err(Some(reason));
                }
                NativeLoads::Absent => memo.record_absent(path),
                NativeLoads::Inconclusive(reason) => response = Err(Some(reason)),
            }
        }
        if let (true, Some((_, number))) = (memo != known, on_file) {
            let file = native_loads_memo.and_then(|store| store.get_mut(worker.url()));
            if let Some(mut file) = file.filter(|file| file.number == number) {
                file.memo = memo;
            }
        }
        response
    }

    /// A missing rank is unavailable, not a reason to substitute the backend-wide Prometheus
    /// average.
    fn scoped_native_load(
        path: NativeLoadsPath,
        load: WorkerLoadResponse,
        dp_rank: Option<usize>,
    ) -> WorkerLoadResponse {
        match path {
            NativeLoadsPath::Engine => load.for_dp_rank(dp_rank).unwrap_or_default(),
            NativeLoadsPath::Gateway => load,
        }
    }

    fn scope_to_members(
        reports: &mut Vec<Option<WorkerLoadResponse>>,
        members: &[Arc<dyn Worker>],
        answer: WorkerLoadResponse,
    ) {
        let Some((last, ahead)) = members.split_last() else {
            return;
        };
        for member in ahead {
            reports.push(Some(
                Self::copy_for_dp_rank(&answer, member.dp_rank()).unwrap_or_default(),
            ));
        }
        reports.push(Some(answer.for_dp_rank(last.dp_rank()).unwrap_or_default()));
    }

    fn copy_for_dp_rank(
        answer: &WorkerLoadResponse,
        rank: Option<usize>,
    ) -> Option<WorkerLoadResponse> {
        let Some(rank) = rank else {
            return answer.clone().for_dp_rank(None);
        };
        if !answer.ranks_are_dp_ranks() {
            return None;
        }
        let rank = i32::try_from(rank).ok()?;
        let mut of_rank = answer.loads.iter().filter(|load| load.dp_rank == rank);
        let mut loads = vec![of_rank.next()?.clone()];
        loads.extend(of_rank.cloned());
        let single_unique = loads.len() == 1;
        Some(WorkerLoadResponse {
            timestamp: answer.timestamp.clone(),
            version: answer.version.clone(),
            dp_rank_count: 1,
            dp_rank_count_unverified: answer.dp_rank_count_unverified || !single_unique,
            sampled_at: loads[0].sampled_at.or(answer.sampled_at),
            loads,
            aggregate: None,
            source: answer.source,
        })
    }

    async fn fetch_http_gauges(
        worker: &Arc<dyn Worker>,
        native: Option<FetchFailure>,
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        let no_gauges = native.unwrap_or(FetchFailure::Unsupported);
        // Backend-wide gauges cannot be attributed to a virtual DP worker.
        if worker.dp_rank().is_some() {
            return Err(no_gauges);
        }

        let sampled = tokio::time::Instant::now().into_std();
        let answer = match worker.metadata().spec.runtime_type {
            RuntimeType::Vllm => Self::fetch_http_load_vllm(worker).await,
            RuntimeType::Sglang => Self::fetch_http_load_sglang(worker).await,
            _ => Err(no_gauges),
        };
        answer.map(|mut load| {
            load.sampled_at.get_or_insert(sampled);
            load
        })
    }

    /// Distinguishing `Absent` from `Inconclusive` keeps the memo safe: one timeout must not demote
    /// a healthy backend to `/metrics` permanently.
    async fn probe_native_loads(worker: &Arc<dyn Worker>, path: NativeLoadsPath) -> NativeLoads {
        let url = path.probe_url(worker);
        match Self::authed_request(worker, &url) {
            Ok(request) => Self::read_native_loads(request).await,
            Err(no_client) => NativeLoads::Inconclusive(no_client),
        }
    }

    /// `None` where the host's connector says in time that it keeps a load source for the engine:
    /// the engine is then asked nothing.
    #[cfg(feature = "workflow")]
    pub(crate) async fn read_engine_loads(
        connector: &dyn EngineConnector,
        runtime: RuntimeType,
        client: &reqwest::Client,
        base: &str,
        api_key: Option<&str>,
    ) -> Option<NativeLoads> {
        let source = connector.http_load_source(base, runtime);
        if let Ok(Some(_)) = tokio::time::timeout(LOAD_POLL_DEADLINE, source).await {
            return None;
        }
        let request = client
            .get(NativeLoadsPath::engine_url(base))
            .timeout(REQUEST_TIMEOUT);
        let request = match api_key {
            Some(key) => request.bearer_auth(key),
            None => request,
        };
        Some(Self::read_native_loads(request).await)
    }

    async fn read_native_loads(request: reqwest::RequestBuilder) -> NativeLoads {
        let sampled = tokio::time::Instant::now().into_std();
        let resp = match request.send().await {
            Ok(resp) => resp,
            Err(error) => return NativeLoads::Inconclusive(Self::request_failure(&error)),
        };

        let status = resp.status();
        if matches!(
            status,
            StatusCode::NOT_FOUND | StatusCode::METHOD_NOT_ALLOWED | StatusCode::NOT_IMPLEMENTED
        ) {
            return NativeLoads::Absent;
        }
        if !status.is_success() {
            return NativeLoads::Inconclusive(FetchFailure::Answer);
        }

        // Require an explicit loads array so an unrelated JSON response is not mistaken for an
        // authoritative empty snapshot.
        #[derive(serde::Deserialize)]
        struct NativeResponse {
            #[serde(deserialize_with = "value_bounds::rows")]
            loads: Vec<SchedulerLoadSnapshot>,
            #[serde(flatten)]
            response: WorkerLoadResponse,
        }

        let body = match Self::load_answer(resp, MAX_LOAD_ANSWER_BYTES).await {
            Ok(Some(body)) => body,
            Ok(None) => return NativeLoads::Inconclusive(FetchFailure::Answer),
            Err(error) => return NativeLoads::Inconclusive(Self::request_failure(&error)),
        };
        match serde_json::from_slice::<NativeResponse>(&body) {
            // An empty native snapshot is still authoritative: no rank has
            // telemetry yet. Do not turn it into an aggregate fallback.
            Ok(NativeResponse {
                loads,
                mut response,
            }) => {
                response.loads = loads;
                response.sampled_at.get_or_insert(sampled);
                // Native HTTP `/v1/loads` and `/loads` JSON responses do not carry
                // a `dp_rank_count_verified` field, so keep them unverified.
                response.dp_rank_count_unverified = true;
                response.source = LoadReportSource::Poll;
                NativeLoads::Available(response)
            }
            Err(_) => NativeLoads::Unreadable(FetchFailure::Answer),
        }
    }

    async fn fetch_http_load_vllm(
        worker: &Arc<dyn Worker>,
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        let url = worker.endpoint_url("/metrics");
        let body = Self::authed_text(worker, &url).await?;
        scrape::vllm(&body)
            .map(Self::single_rank)
            .ok_or(FetchFailure::NoLoad)
    }

    async fn fetch_http_load_sglang(
        worker: &Arc<dyn Worker>,
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        let url = worker.endpoint_url("/metrics");
        let body = Self::authed_text(worker, &url).await?;
        scrape::sglang(&body)
            .map(Self::single_rank)
            .ok_or(FetchFailure::NoLoad)
    }

    fn authed_request(
        worker: &Arc<dyn Worker>,
        url: &str,
    ) -> Result<reqwest::RequestBuilder, FetchFailure> {
        let client = try_http_client(&**worker).map_err(|_| FetchFailure::Client)?;
        let req = client.get(url).timeout(REQUEST_TIMEOUT);
        Ok(match worker.api_key() {
            Some(key) => req.bearer_auth(key),
            None => req,
        })
    }

    async fn authed_text(worker: &Arc<dyn Worker>, url: &str) -> Result<String, FetchFailure> {
        let failed = |error: reqwest::Error| Self::request_failure(&error);
        let response = Self::authed_request(worker, url)?
            .send()
            .await
            .map_err(failed)?;
        if !response.status().is_success() {
            return Err(FetchFailure::Answer);
        }
        let Some(body) = Self::load_answer(response, MAX_LOAD_ANSWER_BYTES)
            .await
            .map_err(failed)?
        else {
            return Err(FetchFailure::Answer);
        };
        Ok(String::from_utf8(body)
            .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()))
    }

    async fn load_answer(
        mut response: reqwest::Response,
        size: usize,
    ) -> Result<Option<Vec<u8>>, reqwest::Error> {
        let declared = usize::try_from(response.content_length().unwrap_or(0))
            .ok()
            .filter(|&length| length <= size);
        let Some(declared) = declared else {
            return Ok(None);
        };
        let mut body = Vec::with_capacity(declared.min(64 * 1024));
        while let Some(piece) = response.chunk().await? {
            if piece.len() > size - body.len() {
                return Ok(None);
            }
            body.extend_from_slice(&piece);
        }
        Ok(Some(body))
    }

    fn request_failure(error: &reqwest::Error) -> FetchFailure {
        if error.is_timeout() {
            FetchFailure::Deadline
        } else {
            FetchFailure::Transport
        }
    }

    fn single_rank(snapshot: SchedulerLoadSnapshot) -> WorkerLoadResponse {
        scrape::single_rank(snapshot)
    }

    pub(crate) async fn fetch_backend_load(
        members: &[Arc<dyn Worker>],
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        let worker = members.first().ok_or(FetchFailure::Client)?;
        // The connect stands under the deadline too: a connector that never returns must not stall
        // the group's poll.
        let connected = tokio::time::timeout(LOAD_POLL_DEADLINE, worker.engine_connection());
        let backend_client = match connected.await {
            Ok(Ok(Some(client))) => client,
            Ok(Ok(None)) => {
                debug!("No backend client for worker {}", worker.redacted_url());
                return Err(FetchFailure::Client);
            }
            Ok(Err(e)) => {
                debug!(
                    "Failed to get backend client for {}: {e}",
                    worker.redacted_url()
                );
                return Err(FetchFailure::Transport);
            }
            Err(_) => {
                debug!(
                    "the connect of {} did not end within {LOAD_POLL_DEADLINE:?}",
                    worker.redacted_url()
                );
                return Err(FetchFailure::Deadline);
            }
        };

        // A deadline, so one half-open connection cannot stall the group's poll. A timeout is a
        // slow worker, not a dead one: the connection's keepalive reports those.
        let sampled = tokio::time::Instant::now().into_std();
        match tokio::time::timeout(LOAD_POLL_DEADLINE, backend_client.get_loads()).await {
            Ok(Ok(mut load)) => {
                for member in members {
                    liveness::on_contact(member);
                }
                load.sampled_at.get_or_insert(sampled);
                load.source = LoadReportSource::Poll;
                Ok(load)
            }
            Ok(Err(e)) => {
                debug!("backend GetLoads failed for {}: {e}", worker.redacted_url());
                if liveness::is_connection_code(e.code()) {
                    for member in members {
                        liveness::on_contact_failed(member, "load poll");
                    }
                    return Err(FetchFailure::Transport);
                }
                Err(match e.code() {
                    tonic::Code::Unimplemented => FetchFailure::Unsupported,
                    _ => FetchFailure::Answer,
                })
            }
            Err(_) => {
                debug!(
                    "backend GetLoads for {} did not answer within {LOAD_POLL_DEADLINE:?}",
                    worker.redacted_url()
                );
                Err(FetchFailure::Deadline)
            }
        }
    }

    async fn fetch_source_load(
        worker: &Arc<dyn Worker>,
        source: &dyn LoadSource,
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        let sampled = tokio::time::Instant::now().into_std();
        match tokio::time::timeout(LOAD_POLL_DEADLINE, source.get_loads()).await {
            Ok(Ok(mut load)) => {
                load.sampled_at.get_or_insert(sampled);
                load.source = LoadReportSource::Poll;
                Ok(load)
            }
            Ok(Err(e)) => {
                debug!(
                    "the host's load source failed for {}: {e}",
                    worker.redacted_url()
                );
                Err(FetchFailure::Answer)
            }
            Err(_) => {
                debug!(
                    "the host's load source for {} did not answer within {LOAD_POLL_DEADLINE:?}",
                    worker.redacted_url()
                );
                Err(FetchFailure::Deadline)
            }
        }
    }

    async fn fetch_engine_loads(
        members: Vec<Arc<dyn Worker>>,
        connection_mode: ConnectionMode,
        native_loads_memo: &DashMap<String, NativeLoadsFile>,
        counts: &PollCounts,
    ) -> Vec<(Arc<dyn Worker>, Option<WorkerLoadResponse>)> {
        let over_http = connection_mode == ConnectionMode::Http;
        let mut reports = Vec::with_capacity(members.len());
        // The round takes its number ahead of the connector wait: a round another worker starts
        // during that wait is newer, whichever puts first.
        let started = NativeLoadsFile::next_round();
        let source = match (connection_mode, members.first()) {
            (ConnectionMode::Http, Some(first)) => {
                let asked = tokio::time::timeout(LOAD_POLL_DEADLINE, first.load_source());
                let Ok(source) = asked.await else {
                    debug!(
                        "the host's connector did not say within {LOAD_POLL_DEADLINE:?} \
                         whether it keeps a load source for {}",
                        first.redacted_url()
                    );
                    counts.fetched::<()>(over_http, &Err(FetchFailure::Client));
                    return members.into_iter().map(|member| (member, None)).collect();
                };
                source
            }
            _ => None,
        };
        match (source, connection_mode) {
            (Some(source), _) => {
                let answer = Self::fetch_source_load(&members[0], source.as_ref()).await;
                counts.fetched(over_http, &answer);
                match answer {
                    Ok(load) => Self::scope_to_members(&mut reports, &members, load),
                    Err(_) => reports.resize(members.len(), None),
                }
            }
            (None, ConnectionMode::Http) => {
                if let [worker] = members.as_slice() {
                    let answer =
                        Self::fetch_http_load(worker, Some(native_loads_memo), started).await;
                    counts.fetched(over_http, &answer);
                    reports.push(answer.ok());
                } else {
                    match Self::fetch_native_loads(&members[0], Some(native_loads_memo), started)
                        .await
                    {
                        Ok((path, load)) => {
                            counts.fetched(over_http, &Ok(()));
                            for member in &members {
                                liveness::on_contact(member);
                            }
                            match path {
                                NativeLoadsPath::Engine => {
                                    Self::scope_to_members(&mut reports, &members, load);
                                }
                                NativeLoadsPath::Gateway => {
                                    reports.extend(std::iter::repeat_n(Some(load), members.len()));
                                }
                            }
                        }
                        Err(native) => {
                            let ended = native.unwrap_or(FetchFailure::Unsupported);
                            counts.fetched::<()>(over_http, &Err(ended));
                            reports.resize(members.len(), None);
                        }
                    }
                }
            }
            (None, ConnectionMode::Grpc | ConnectionMode::Zmq) => {
                let answer = Self::fetch_backend_load(&members).await;
                counts.fetched(over_http, &answer);
                match answer {
                    Ok(load) => Self::scope_to_members(&mut reports, &members, load),
                    Err(_) => reports.resize(members.len(), None),
                }
            }
        }
        let mut answers: Vec<_> = members.into_iter().zip(reports).collect();
        for (member, report) in &mut answers {
            // Keep an unpinned engine's advertised `dp_rank_count` when `bound_ranks` drops ranks
            // >= `MAX_RANKS`, so a truncated report never reads as a full listing.
            if let Some(answer) = report {
                let one_engine = answer.ranks_are_dp_ranks();
                let before = answer.loads.len();
                value_bounds::bound_ranks(&mut answer.loads, member.dp_rank(), one_engine);
                if member.dp_rank().is_some() {
                    answer.dp_rank_count = i32::try_from(answer.loads.len()).unwrap_or(i32::MAX);
                } else if one_engine && answer.loads.len() != before {
                    answer.dp_rank_count_unverified = true;
                }
            }
            let dropped: usize = report
                .iter_mut()
                .flat_map(|answer| &mut answer.loads)
                .map(SchedulerLoadSnapshot::bound_values)
                .sum();
            if dropped != 0 {
                counts.dropped(member.url(), dropped);
            }
        }
        answers
    }
}

impl<G> Drop for WorkerMonitor<G> {
    fn drop(&mut self) {
        // The sink is told nothing here: sink code in a drop would run on whatever thread lets the
        // last handle go, under the locks that thread holds.
        if let Some(handle) = self.event_task.get_mut().take() {
            handle.abort();
        }
        if let Some(handle) = self.eviction_flush_task.get_mut().take() {
            handle.abort();
        }
        if let Some(handle) = self.pushed_flush_task.get_mut().take() {
            handle.abort();
        }
        if let Some(handle) = self.liveness_sweep_task.get_mut().take() {
            handle.abort();
        }
        for (_, state) in self.group_handles.get_mut().drain() {
            state.handle.abort();
        }
    }
}

struct Awaited<'a> {
    slot: &'a Mutex<Option<JoinHandle<()>>>,
    handle: Option<JoinHandle<()>>,
}

impl<'a> Awaited<'a> {
    fn out_of(slot: &'a Mutex<Option<JoinHandle<()>>>) -> Self {
        let handle = slot.lock().take();
        Self { slot, handle }
    }

    async fn ended(mut self) {
        if let Some(handle) = &mut self.handle {
            ended(handle).await;
        }
        self.handle = None;
    }
}

impl Drop for Awaited<'_> {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            let mut slot = self.slot.lock();
            if slot.is_none() {
                *slot = Some(handle);
            }
        }
    }
}

fn replace(slot: &Mutex<Option<JoinHandle<()>>>, handle: JoinHandle<()>) {
    if let Some(replaced) = slot.lock().replace(handle) {
        replaced.abort();
    }
}

async fn ended(handle: &mut JoinHandle<()>) {
    handle.abort();
    let _ = handle.await;
}

async fn eviction_flush_loop<G: Generation>(
    load_state: Arc<LoadState<G>>,
    monitor: Weak<WorkerMonitor<G>>,
) {
    loop {
        load_state.eviction_wakeup().await;
        tokio::time::sleep(EVICTION_DEBOUNCE).await;
        let Some(monitor) = monitor.upgrade() else {
            debug!("WorkerMonitor was dropped; exiting eviction flush loop");
            return;
        };
        monitor.flush_pending_evictions();
        drop(monitor);
    }
}

fn polled_engines(polled: &[Arc<dyn Worker>]) -> Vec<Vec<Arc<dyn Worker>>> {
    let mut engines: Vec<Vec<Arc<dyn Worker>>> = Vec::with_capacity(polled.len());
    let mut by_address: HashMap<&str, usize> = HashMap::new();
    for worker in polled {
        if engine_of(worker.as_ref()).0 {
            if let Some(&engine) = by_address.get(worker.base_url()) {
                engines[engine].push(Arc::clone(worker));
                continue;
            }
            by_address.insert(worker.base_url(), engines.len());
        }
        engines.push(vec![Arc::clone(worker)]);
    }
    for members in &mut engines {
        members.sort_by_key(|worker| worker.dp_rank());
    }
    engines
}

fn group_keys_for_worker(worker: &Arc<dyn Worker>) -> Vec<WorkerGroupKey> {
    worker_model_ids(worker)
        .into_iter()
        .map(|model_id| WorkerGroupKey {
            model_id,
            worker_type: *worker.worker_type(),
            connection_mode: *worker.connection_mode(),
        })
        .collect()
}

pub const LEAST_POLL_INTERVAL: Duration = Duration::from_millis(100);

fn group_interval(summary: WorkerGroupSummary, default_interval: Duration) -> Duration {
    let interval = summary
        .min_load_monitor_interval_secs
        .map(|s| Duration::from_secs(s.max(1)))
        .unwrap_or(default_interval);
    interval.max(LEAST_POLL_INTERVAL)
}

async fn run_event_loop<G: Generation>(
    monitor: Weak<WorkerMonitor<G>>,
    mut events_rx: broadcast::Receiver<MonitorEvent>,
) {
    loop {
        let event = events_rx.recv().await;
        let Some(monitor) = monitor.upgrade() else {
            debug!("WorkerMonitor was dropped; exiting event loop");
            return;
        };
        match event {
            Ok((WorkerEvent::Registered { worker, .. }, _)) => {
                let keys = monitor.collect_worker_group_keys(&worker, &[]);
                monitor.ask_joined(&worker);
                for key in &keys {
                    monitor.reconcile_group(key);
                }
            }
            Ok((WorkerEvent::Removed { worker, .. }, indexed_models)) => {
                // Evict before reconciling: if this was the group's last worker, the loop stops and
                // could never prune the stale entry.
                let extra = indexed_models.as_deref().unwrap_or(&[]);
                let keys = monitor.collect_worker_group_keys(&worker, extra);
                monitor.evict_worker_loads(&worker);
                monitor.forget_joined(&worker, &keys);
                for key in &keys {
                    monitor.reconcile_group(key);
                }
            }
            Ok((WorkerEvent::Replaced { old, new, .. }, old_indexed_models)) => {
                let extra = old_indexed_models.as_deref().unwrap_or(&[]);
                let old_keys = monitor.collect_worker_group_keys(&old, extra);
                let new_keys = monitor.collect_worker_group_keys(&new, &[]);
                monitor.evict_worker_loads(&old);
                monitor.forget_joined(&old, &old_keys);
                monitor.ask_joined(&new);
                let mut seen = FxHashSet::default();
                for key in old_keys.into_iter().chain(new_keys) {
                    if seen.insert(key.clone()) {
                        monitor.reconcile_group(&key);
                    }
                }
            }
            Ok((
                WorkerEvent::StatusChanged {
                    worker,
                    old_status,
                    new_status,
                    ..
                },
                _,
            )) => {
                if new_status == WorkerStatus::Ready {
                    if old_status == WorkerStatus::Pending {
                        monitor.ask_joined(&worker);
                    } else if monitor.loads_wanted(std::slice::from_ref(&worker)) {
                        monitor.publish_ready([Arc::clone(&worker)], false);
                    }
                    monitor.pushed_notify.notify_one();
                } else if !monitor.load_state.is_current_incarnation(&worker) {
                    monitor.evict_worker_loads(&worker);
                }
            }
            Err(broadcast::error::RecvError::Lagged(n)) => {
                warn!(
                    skipped = n,
                    "WorkerMonitor lagged behind registry events; rebuilding from snapshot"
                );
                monitor.reconcile_from_registry();
            }
            Err(broadcast::error::RecvError::Closed) => {
                debug!("WorkerMonitor event channel closed; exiting event loop");
                return;
            }
        }
        drop(monitor);
    }
}

const LOAD_POLL_DEADLINE: Duration = Duration::from_secs(3);

pub(super) const KEPT_REPORT_LIFE: Duration =
    Duration::from_secs(10 * LOAD_POLL_DEADLINE.as_secs());

fn sweep_liveness_once<G: Generation>(registry: &WorkerRegistry<G>) {
    let fleet = registry.global_generation();
    let mut shadows = registry.get_all();
    shadows.retain(|worker| shadow_set(worker.as_ref()).is_some());
    for worker in fleet.members().iter().chain(&shadows) {
        registry.with_current_worker(worker, || liveness::sweep(worker));
    }
}

async fn liveness_sweep_loop<G: Generation>(monitor: Weak<WorkerMonitor<G>>) {
    let mut ticker = tokio::time::interval(liveness::SWEEP_INTERVAL);
    loop {
        ticker.tick().await;
        let Some(monitor) = monitor.upgrade() else {
            return;
        };
        sweep_liveness_once(&monitor.worker_registry);
    }
}

async fn group_monitor_loop<G: Generation>(
    monitor: Weak<WorkerMonitor<G>>,
    group_key: WorkerGroupKey,
    interval: Duration,
    joins: Arc<Joined>,
    mut open: OpenFetches,
) {
    let mut interval_timer = tokio::time::interval(interval);
    // Skip missed ticks: the timer's default fires every overrun tick one behind another, with no
    // interval between them.
    interval_timer.set_missed_tick_behavior(MissedTickBehavior::Skip);

    let mut next = tokio::time::Instant::now();
    loop {
        let on_beat = tokio::select! {
            biased;
            at = interval_timer.tick() => {
                next = at + interval;
                true
            }
            () = joins.wake.notified() => false,
        };
        let joined: Vec<Arc<dyn Worker>> = std::mem::take(&mut *joins.workers.lock())
            .into_values()
            .collect();
        let now = tokio::time::Instant::now();
        if on_beat {
            while next <= now {
                next += interval;
            }
        } else if joined.is_empty() || next <= now {
            continue;
        }

        let Some(monitor) = monitor.upgrade() else {
            debug!("WorkerMonitor was dropped; exiting group loop for {group_key}");
            return;
        };
        poll_group(
            &monitor,
            &group_key,
            interval,
            now.into_std(),
            &mut open,
            Some(next),
            (!on_beat).then_some(joined.as_slice()),
        )
        .await;
        drop(monitor);
    }
}

struct PollAnswer {
    asked: Instant,
    received: Instant,
    started: u64,
    version: Option<(u64, u64)>,
    engine: EngineAnswer,
    recovery_only: bool,
    completed: u64,
}

static NEXT_POLL_COMPLETION: AtomicU64 = AtomicU64::new(1);

impl PollAnswer {
    fn new(
        asked: Instant,
        started: u64,
        version: Option<(u64, u64)>,
        engine: EngineAnswer,
    ) -> Self {
        Self {
            asked,
            received: tokio::time::Instant::now().into_std(),
            started,
            version,
            engine,
            recovery_only: false,
            completed: NEXT_POLL_COMPLETION.fetch_add(1, Ordering::Relaxed),
        }
    }
}

#[derive(Default)]
struct PollCompletions {
    answered: u64,
    failed: u64,
    retired: u64,
}

#[derive(Default)]
struct PollOrder {
    run: u64,
    retired: u64,
    last: FxHashMap<usize, PollCompletions>,
    /// Handles whose pushed file an eviction dropped while they stayed registered; their next
    /// accepted retirement fences in-flight polls. Any other path dropping a current pusher's
    /// file outside `retire_pushed_loads_if` must record it here too so fallback polls stay fenced.
    evicted_pushers: FxHashMap<usize, Weak<dyn Worker>>,
    delivering: Option<ThreadId>,
    resets_behind: Vec<Option<Vec<Arc<dyn Worker>>>>,
}

impl PollOrder {
    fn is_retired(&self, key: usize, started: u64) -> bool {
        self.last
            .get(&key)
            .is_some_and(|last| started < last.retired)
    }
}

/// Callbacks can reenter the collector, a restart included: hold no locks there. A reset asked for
/// in the turn runs as the turn ends.
struct PollTurn<'a, G: Generation>(&'a WorkerMonitor<G>);

impl<G: Generation> Drop for PollTurn<'_, G> {
    fn drop(&mut self) {
        let monitor = self.0;
        let mut order = monitor.polls.lock();
        while !order.resets_behind.is_empty() {
            let resets = std::mem::take(&mut order.resets_behind);
            drop(order);
            for ready in resets {
                monitor.reset_state(ready);
            }
            order = monitor.polls.lock();
        }
        order.delivering = None;
        monitor.delivered.notify_all();
    }
}

struct OpenFetches {
    answers: FuturesUnordered<BoxFuture<'static, PollAnswer>>,
    asked: Vec<Arc<dyn Worker>>,
    claims: FetchClaims,
}

/// One fetch of a worker is open at a time in a run, so a worker in two groups has its answers
/// delivered in the order they complete.
struct FetchClaims {
    fetching: Arc<Mutex<FxHashMap<usize, u64>>>,
    run: u64,
    own: FxHashMap<usize, Arc<dyn Worker>>,
}

impl FetchClaims {
    fn claim(&mut self, mut members: Vec<Arc<dyn Worker>>) -> Vec<Arc<dyn Worker>> {
        let mut fetching = self.fetching.lock();
        members.retain(|worker| {
            let key = Arc::as_ptr(worker).addr();
            if fetching.get(&key).is_some_and(|&run| run >= self.run) {
                return false;
            }
            fetching.insert(key, self.run);
            self.own.insert(key, Arc::clone(worker));
            true
        });
        members
    }

    fn release(&mut self, workers: impl IntoIterator<Item = usize>) {
        let mut fetching = self.fetching.lock();
        for key in workers {
            if self.own.remove(&key).is_some() && fetching.get(&key) == Some(&self.run) {
                fetching.remove(&key);
            }
        }
    }
}

impl Drop for FetchClaims {
    fn drop(&mut self) {
        let owned: Vec<usize> = self.own.keys().copied().collect();
        self.release(owned);
    }
}

/// The engine a worker's fetch asks, as [`polled_engines`] groups them: the
/// address of a data-parallel engine for each of its rank workers, and a
/// worker's own URL otherwise. A gRPC rank is asked alone, over the connection it holds.
fn engine_of(worker: &dyn Worker) -> (bool, &str) {
    match worker.dp_rank() {
        Some(_) if *worker.connection_mode() != ConnectionMode::Grpc => (true, worker.base_url()),
        _ => (false, worker.url()),
    }
}

fn of_engines(workers: &[Arc<dyn Worker>], engines: &[Arc<dyn Worker>]) -> Vec<Arc<dyn Worker>> {
    let engines: FxHashSet<(bool, &str)> = engines
        .iter()
        .map(|worker| engine_of(worker.as_ref()))
        .collect();
    workers
        .iter()
        .filter(|worker| engines.contains(&engine_of(worker.as_ref())))
        .cloned()
        .collect()
}

async fn by<T>(
    until: Option<tokio::time::Instant>,
    wait: impl std::future::Future<Output = T>,
) -> Option<T> {
    match until {
        Some(until) => tokio::time::timeout_at(until, wait).await.ok(),
        None => Some(wait.await),
    }
}

impl OpenFetches {
    fn new<G: Generation>(monitor: &WorkerMonitor<G>) -> Self {
        Self {
            answers: FuturesUnordered::new(),
            asked: Vec::new(),
            claims: FetchClaims {
                fetching: Arc::clone(&monitor.fetching),
                run: monitor.polls.lock().run,
                own: FxHashMap::default(),
            },
        }
    }

    fn publish<G: Generation>(
        &mut self,
        monitor: &WorkerMonitor<G>,
        model_id: &str,
        workers: &[Arc<dyn Worker>],
        engines: Vec<PollAnswer>,
    ) -> bool {
        let published = monitor.publish_polled(self.claims.run, model_id, workers, engines);
        if !published {
            *self = Self::new(monitor);
        }
        published
    }

    fn ask<G: Generation>(
        &mut self,
        monitor: &Arc<WorkerMonitor<G>>,
        group_key: &WorkerGroupKey,
        interval: Duration,
        now: Instant,
        started: u64,
        workers: &[Arc<dyn Worker>],
    ) {
        let on_connection = group_key.connection_mode != ConnectionMode::Http;
        let grpc = group_key.connection_mode == ConnectionMode::Grpc;
        let version = monitor.classic.as_ref().and_then(|sink| sink.version());
        let open_engines: FxHashSet<(bool, &str)> = self
            .asked
            .iter()
            .map(|worker| engine_of(worker.as_ref()))
            .collect();
        let mut newly_asked = Vec::new();
        for mut engine in polled_engines(workers) {
            let engine_open = !open_engines.is_empty()
                && engine
                    .first()
                    .is_some_and(|worker| open_engines.contains(&engine_of(worker.as_ref())));
            if engine_open {
                if !grpc {
                    continue;
                }
                engine.retain(|worker| {
                    liveness::needs_recovery(worker)
                        && monitor.poll_mode_for(worker, now, interval) == PollMode::Suppressed
                });
                if engine.is_empty() {
                    continue;
                }
            }
            let mut members = self.claims.claim(engine);
            let mut to_recover = Vec::new();
            members.retain(|worker| {
                let mode = monitor.poll_mode_for(worker, now, interval);
                let recovering =
                    grpc && mode == PollMode::Suppressed && liveness::needs_recovery(worker);
                if engine_open && !recovering {
                    self.claims.release([Arc::as_ptr(worker).addr()]);
                    return false;
                }
                let counted = if recovering { PollMode::Fallback } else { mode };
                monitor
                    .poll_counts
                    .decided(worker.url(), counted, on_connection);
                if recovering {
                    to_recover.push(Arc::clone(worker));
                } else if mode == PollMode::Suppressed {
                    self.claims.release([Arc::as_ptr(worker).addr()]);
                }
                mode != PollMode::Suppressed
            });
            if let Some(first) = members.first() {
                newly_asked.push(Arc::clone(first));
            }
            let fetches = (!members.is_empty())
                .then_some((members, false))
                .into_iter()
                .chain(to_recover.into_iter().map(|worker| (vec![worker], true)));
            for (batch, recovery_only) in fetches {
                let native_loads_memo = Arc::clone(&monitor.native_loads_memo);
                let counts = Arc::clone(&monitor.poll_counts);
                let connection_mode = group_key.connection_mode;
                self.answers.push(Box::pin(async move {
                    let answer = WorkerMonitor::<G>::fetch_engine_loads(
                        batch,
                        connection_mode,
                        &native_loads_memo,
                        &counts,
                    )
                    .await;
                    let mut poll = PollAnswer::new(now, started, version, answer);
                    poll.recovery_only = recovery_only;
                    poll
                }));
            }
        }
        self.asked.extend(newly_asked);
    }
}

#[cfg(any(test, feature = "test-util"))]
async fn poll_group_once<G: Generation>(
    monitor: &Arc<WorkerMonitor<G>>,
    group_key: &WorkerGroupKey,
    interval: Duration,
    now: Instant,
) {
    poll_group(
        monitor,
        group_key,
        interval,
        now,
        &mut OpenFetches::new(monitor),
        None,
        None,
    )
    .await;
}

async fn poll_group<G: Generation>(
    monitor: &Arc<WorkerMonitor<G>>,
    group_key: &WorkerGroupKey,
    interval: Duration,
    now: Instant,
    open: &mut OpenFetches,
    ends: Option<tokio::time::Instant>,
    joined: Option<&[Arc<dyn Worker>]>,
) {
    // A retired handle still in `model_index` mid-replace shares its runtime with its successor, so
    // poll only current, Ready workers.
    let listed = || -> Vec<Arc<dyn Worker>> {
        let (registry, model) = (&monitor.worker_registry, &group_key.model_id);
        let (kind, wire) = (group_key.worker_type, group_key.connection_mode);
        let live = registry.get_workers_filtered(Some(model), Some(kind), Some(wire), None, false);
        // The model's shadow workers are in no list of it, and their copies are placed by load too.
        let sets = registry.shadow_sets(model);
        let sets = sets.iter().flat_map(|sets| sets.values());
        let shadows = sets.flat_map(|set| set.members().to_vec());
        let shadows = shadows.filter(|w| *w.worker_type() == kind && *w.connection_mode() == wire);
        live.into_iter()
            .chain(shadows)
            .filter(|w| {
                monitor.load_state.is_current_incarnation(w) && monitor.sink.polls(w.as_ref())
            })
            .collect()
    };
    let mut started = monitor.polls.lock().retired;
    let mut workers = listed();

    let mut asks = if workers.is_empty() {
        debug!("No Ready workers in group {group_key}, skipping");
        false
    } else if monitor.loads_wanted(&workers) {
        true
    } else {
        debug!("Load monitoring disabled and nothing needs the data, skipping load fetch for group {group_key}");
        false
    };
    if !asks && open.answers.is_empty() {
        return;
    }

    if asks {
        let joiners = joined.map(|joined| {
            let members: Vec<Arc<dyn Worker>> = workers
                .iter()
                .filter(|worker| joined.iter().any(|joined| Arc::ptr_eq(worker, joined)))
                .cloned()
                .collect();
            of_engines(&workers, &members)
        });
        let to_ask = joiners.as_deref().unwrap_or(&workers);
        for worker in to_ask {
            worker.enable_load_timeline();
        }
        open.ask(monitor, group_key, interval, now, started, to_ask);
        if open.answers.is_empty() {
            if joined.is_some() {
                return;
            }
            debug!(
                "Every worker in group {group_key} pushed its load within {interval:?}; no poll"
            );
        }
    }

    let mut told = false;
    let mut recovery_polled_this_tick: FxHashSet<usize> = FxHashSet::default();
    while let Some(first) = by(ends, futures::StreamExt::next(&mut open.answers))
        .await
        .flatten()
    {
        let closes = ends.map(|ends| ends.min(tokio::time::Instant::now() + POLLED_PUBLISH_WINDOW));
        let mut engines = Vec::with_capacity(open.answers.len() + 1);
        engines.push(first);
        by(closes, async {
            while let Some(engine) = futures::StreamExt::next(&mut open.answers).await {
                engines.push(engine);
            }
        })
        .await;
        let late_engines: Vec<Arc<dyn Worker>> = engines
            .iter()
            .filter(|answer| !answer.recovery_only && answer.asked < now)
            .filter_map(|answer| answer.engine.first())
            .map(|(worker, _)| Arc::clone(worker))
            .collect();
        let late_recovery: FxHashSet<usize> = engines
            .iter()
            .filter(|answer| answer.recovery_only && answer.asked < now)
            .flat_map(|answer| &answer.engine)
            .map(|(worker, _)| Arc::as_ptr(worker).addr())
            .collect();
        recovery_polled_this_tick.extend(
            engines
                .iter()
                .filter(|answer| answer.recovery_only && answer.asked >= now)
                .flat_map(|answer| &answer.engine)
                .map(|(worker, _)| Arc::as_ptr(worker).addr()),
        );
        if open.answers.is_empty() {
            open.asked.clear();
        } else {
            let answered: FxHashSet<(bool, &str)> = engines
                .iter()
                .filter(|answer| !answer.recovery_only)
                .filter_map(|answer| answer.engine.first())
                .map(|(worker, _)| engine_of(worker.as_ref()))
                .collect();
            open.asked
                .retain(|asked| !answered.contains(&engine_of(asked.as_ref())));
        }

        let delivered: Vec<usize> = engines
            .iter()
            .flat_map(|answer| &answer.engine)
            .map(|(worker, _)| Arc::as_ptr(worker).addr())
            .collect();
        if !open.publish(monitor, &group_key.model_id, &workers, engines) {
            return;
        }
        open.claims.release(delivered);
        told = true;

        if (!late_engines.is_empty() || !late_recovery.is_empty())
            && ends.is_some_and(|ends| tokio::time::Instant::now() < ends)
        {
            started = monitor.polls.lock().retired;
            workers = listed();
            asks = !workers.is_empty() && monitor.loads_wanted(&workers);
            if asks {
                let late_keys: FxHashSet<(bool, &str)> = late_engines
                    .iter()
                    .map(|worker| engine_of(worker.as_ref()))
                    .collect();
                let again: Vec<Arc<dyn Worker>> = workers
                    .iter()
                    .filter(|worker| {
                        let key = Arc::as_ptr(worker).addr();
                        (late_keys.contains(&engine_of(worker.as_ref()))
                            && !recovery_polled_this_tick.contains(&key))
                            || late_recovery.contains(&key)
                    })
                    .cloned()
                    .collect();
                open.ask(
                    monitor,
                    group_key,
                    interval,
                    tokio::time::Instant::now().into_std(),
                    started,
                    &again,
                );
            }
        }
    }

    if asks && !told {
        open.publish(monitor, &group_key.model_id, &workers, Vec::new());
    }
}

/// `poll_group_once` for a host's tests: one tick over engines the host's own connector reaches.
#[cfg(any(test, feature = "test-util"))]
pub async fn poll_group_once_for_test<G: Generation>(
    monitor: &Arc<WorkerMonitor<G>>,
    group_key: &WorkerGroupKey,
    interval: Duration,
    now: Instant,
) {
    poll_group_once(monitor, group_key, interval, now).await;
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod native_loads_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::{tests::PushedRecord, *};

    #[path = "tests/poll_counts.rs"]
    mod poll_counts;
    use crate::{
        common_proto::KvEventBatch,
        connection::engine::{
            AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
        },
        health::manager::WorkerManager,
        identity::basic::{ConnectionMode, WorkerLoadGuard, WorkerType},
        model_card::ModelCard,
        runtime::StallReason,
        test_support::{
            assert_metric, render_with_recorder, BasicWorkerBuilder, LoadReaders, WorkerMonitor,
            WorkerRegistry,
        },
        worker::{HealthCheckConfig, NamedValue, OverloadUpdate, ProfileOptions, WorkerSpec},
    };

    const ENGINE_METRICS: &str = "vllm:num_requests_running{m=\"a\"} 7.0\n\
         vllm:num_requests_waiting{m=\"a\"} 11.0\n\
         vllm:kv_cache_usage_perc{m=\"a\"} 0.5\n";

    const NATIVE_BODY: &str = r#"{"loads":[{"dp_rank":0,"num_running_reqs":3,
        "num_waiting_reqs":4,"num_waiting_uncached_tokens":900,"token_usage":0.25}]}"#;

    const UNREADABLE_NATIVE_BODY: &str = r#"{"loads":[{"dp_rank":0,"num_running_reqs":NaN}]}"#;

    const NATIVE_DP_BODY: &str = r#"{"dp_rank_count":2,"loads":[
        {"dp_rank":0,"num_running_reqs":3,"token_usage":0.25},
        {"dp_rank":1,"num_running_reqs":9,"token_usage":0.75}]}"#;

    const GATEWAY_FLEET_BODY: &str = r#"{"dp_rank_count":2,"loads":[
        {"worker":"http://engine-a","dp_rank":0,"num_running_reqs":3},
        {"worker":"http://engine-b","dp_rank":0,"num_running_reqs":9}]}"#;

    struct Stub {
        url: String,
        probes: Arc<AtomicUsize>,
        gateway_probes: Arc<AtomicUsize>,
        gateway_query: Arc<Mutex<Option<String>>>,
    }

    async fn spawn_backend(
        gateway: &[(StatusCode, &'static str)],
        engine: &[(StatusCode, &'static str)],
    ) -> Stub {
        fn route(
            hits: &Arc<AtomicUsize>,
            query: &Arc<Mutex<Option<String>>>,
            answers: &[(StatusCode, &'static str)],
        ) -> axum::routing::MethodRouter {
            assert!(!answers.is_empty());
            let answers: Arc<[_]> = answers.into();
            let counter = Arc::clone(hits);
            let sink = Arc::clone(query);
            axum::routing::get(
                move |axum::extract::RawQuery(raw): axum::extract::RawQuery| {
                    let hit = counter.fetch_add(1, Ordering::SeqCst);
                    let answer = answers[hit.min(answers.len() - 1)];
                    let sink = Arc::clone(&sink);
                    async move {
                        *sink.lock() = raw;
                        answer
                    }
                },
            )
        }

        let probes = Arc::new(AtomicUsize::new(0));
        let gateway_probes = Arc::new(AtomicUsize::new(0));
        let gateway_query = Arc::new(Mutex::new(None));
        let engine_query = Arc::new(Mutex::new(None));
        let app = axum::Router::new()
            .route("/loads", route(&gateway_probes, &gateway_query, gateway))
            .route("/v1/loads", route(&probes, &engine_query, engine))
            .route("/metrics", axum::routing::get(|| async { ENGINE_METRICS }));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub");
        let addr = listener.local_addr().expect("stub address");
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub serve");
        });

        Stub {
            url: format!("http://{addr}"),
            probes,
            gateway_probes,
            gateway_query,
        }
    }

    async fn spawn_engine(status: StatusCode, body: &'static str) -> Stub {
        spawn_backend(&[(StatusCode::NOT_FOUND, "")], &[(status, body)]).await
    }

    async fn spawn_gateway(body: &'static str) -> Stub {
        spawn_backend(&[(StatusCode::OK, body)], &[(StatusCode::NOT_FOUND, "")]).await
    }

    fn gauge_worker(url: &str) -> Arc<dyn Worker> {
        gauge_worker_with_overload(url, OverloadUpdate::default())
    }

    fn gauge_dp_worker(url: &str, rank: usize, size: usize) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new("a"))
                .dp_config(rank, size)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    }

    fn gauge_worker_with_overload(url: &str, overload: OverloadUpdate) -> Arc<dyn Worker> {
        gauge_worker_built(url, "a", overload)
    }

    fn gauge_worker_with_model(url: &str, model: &str) -> Arc<dyn Worker> {
        gauge_worker_built(url, model, OverloadUpdate::default())
    }

    fn gauge_worker_built(url: &str, model: &str, overload: OverloadUpdate) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new(model))
                .overload(overload)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    }

    fn monitor_with_readers(readers: LoadReaders) -> (Arc<WorkerRegistry>, Arc<WorkerMonitor>) {
        monitor_with(readers, false)
    }

    fn monitor_with(
        readers: LoadReaders,
        conditional_polling: bool,
    ) -> (Arc<WorkerRegistry>, Arc<WorkerMonitor>) {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            registry.clone(),
            Arc::new(readers),
            1,
            false,
            conditional_polling,
        ));
        (registry, monitor)
    }

    async fn wait_until(label: &str, mut condition: impl FnMut() -> bool) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while !condition() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {label}"));
    }

    #[derive(Debug, Default)]
    struct ReconcileRecorder(Mutex<Vec<(String, usize)>>);

    impl LoadConsumer for ReconcileRecorder {
        fn needs_loads(&self) -> bool {
            false
        }

        fn reconcile_in_flight(&self, worker: &dyn Worker) {
            self.0
                .lock()
                .push((worker.url().to_string(), worker.load()));
        }
    }

    async fn told_by_a_tick_across_a_swap(replaced: bool) -> (String, Vec<(String, usize)>) {
        let let_go = Arc::new(Notify::new());
        let asked = Arc::new(AtomicUsize::new(0));
        let app = axum::Router::new().route(
            "/v1/loads",
            axum::routing::get({
                let (let_go, asked) = (Arc::clone(&let_go), Arc::clone(&asked));
                move || {
                    asked.fetch_add(1, Ordering::SeqCst);
                    let let_go = Arc::clone(&let_go);
                    async move {
                        let_go.notified().await;
                        (StatusCode::OK, NATIVE_BODY)
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub serve");
        });

        let registry = Arc::new(WorkerRegistry::new());
        let recorder = Arc::new(ReconcileRecorder::default());
        let monitor = Arc::new(WorkerMonitor::new(
            registry.clone(),
            Arc::clone(&recorder),
            1,
            false,
            false,
        ));
        let worker = gauge_worker(&url);
        worker.set_status(WorkerStatus::Ready);
        let left = registry.register(Arc::clone(&worker)).unwrap();
        let key = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        let tick = poll_group_once(&monitor, &key, Duration::from_secs(10), Instant::now());
        tokio::pin!(tick);
        tokio::select! {
            () = &mut tick => panic!("the tick ended ahead of its engine's answer"),
            () = wait_until("the tick's fetch", || asked.load(Ordering::SeqCst) == 1) => {}
        }

        let came = gauge_worker(&url);
        came.set_status(WorkerStatus::Ready);
        if replaced {
            assert!(registry.replace(&left, Arc::clone(&came)));
        } else {
            assert!(registry.remove(&left).is_some());
            monitor.evict_worker_loads(&worker);
            registry.register(Arc::clone(&came)).unwrap();
        }
        let held = WorkerLoadGuard::with_key(Arc::clone(&came), None);
        let_go.notify_one();
        tick.await;

        let told = recorder.0.lock().clone();
        drop(held);
        (url, told)
    }

    #[tokio::test]
    async fn a_handle_that_left_trims_nothing_of_the_worker_at_its_url() {
        let (_, told) = told_by_a_tick_across_a_swap(false).await;
        assert!(
            told.is_empty(),
            "the handle that left trimmed what is booked on the worker at its URL: {told:?}"
        );
    }

    #[tokio::test]
    async fn a_replaced_handle_trims_by_the_count_it_shares() {
        let (url, told) = told_by_a_tick_across_a_swap(true).await;
        assert_eq!(told, vec![(url, 1)]);
    }

    #[tokio::test]
    async fn load_poll_reconciles_in_flight_with_the_routing_side() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let registry = Arc::new(WorkerRegistry::new());
        let recorder = Arc::new(ReconcileRecorder::default());
        let monitor = Arc::new(WorkerMonitor::new(
            registry.clone(),
            Arc::clone(&recorder),
            1,
            false,
            false,
        ));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(stub.url.as_str())
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new("a"))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        let held = WorkerLoadGuard::with_key(Arc::clone(&worker), None);
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.start_event_loop();

        wait_until("the poll to reconcile the routing side", || {
            recorder
                .0
                .lock()
                .iter()
                .any(|(url, in_flight)| *url == stub.url && *in_flight == 1)
        })
        .await;
        drop(held);
    }

    #[tokio::test]
    async fn a_worker_that_joins_a_living_group_holds_a_report_ahead_of_the_next_beat() {
        let stood = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let activated = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            registry.clone(),
            Arc::new(LoadReaders::Blind),
            3600,
            false,
            false,
        ));
        let worker = gauge_worker(&stood.url);
        worker.set_status(WorkerStatus::Ready);
        registry.register(worker).unwrap();
        let worker = gauge_worker(&activated.url);
        worker.set_status(WorkerStatus::Pending);
        let activates = registry.register(worker).unwrap();
        monitor.start_event_loop();
        let reported = |url: &str| monitor.load_snapshot().contains(url);
        wait_until("the report of the first beat", || reported(&stood.url)).await;

        let registered = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let worker = gauge_worker(&registered.url);
        worker.set_status(WorkerStatus::Ready);
        let id = registry.register(worker).unwrap();
        wait_until("the report of a worker registered behind the beat", || {
            reported(&registered.url)
        })
        .await;
        assert_eq!(registered.probes.load(Ordering::SeqCst), 1);

        let successor = gauge_worker(&registered.url);
        successor.set_status(WorkerStatus::Ready);
        let replaced = Instant::now();
        assert!(registry.replace(&id, successor));
        wait_until("the report of a worker put in another's place", || {
            monitor
                .load_snapshot()
                .report(&registered.url)
                .is_some_and(|(_, sampled)| sampled > replaced)
        })
        .await;

        assert_eq!(activated.probes.load(Ordering::SeqCst), 0);
        registry.transition_status(&activates, WorkerStatus::Ready);
        wait_until(
            "the report of a worker that turned Ready from Pending behind the beat",
            || reported(&activated.url),
        )
        .await;
        assert_eq!(activated.probes.load(Ordering::SeqCst), 1);

        registry.transition_status(&activates, WorkerStatus::NotReady);
        registry.transition_status(&activates, WorkerStatus::Ready);
        let later = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let worker = gauge_worker(&later.url);
        worker.set_status(WorkerStatus::Ready);
        registry.register(worker).unwrap();
        wait_until(
            "the report of a worker registered behind the return",
            || reported(&later.url),
        )
        .await;
        assert_eq!(activated.probes.load(Ordering::SeqCst), 1);

        assert_eq!(stood.probes.load(Ordering::SeqCst), 1);

        let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker = gauge_worker(&format!("http://{}", silent.local_addr().unwrap()));
        worker.set_status(WorkerStatus::Ready);
        registry.register(worker).unwrap();
        let _asked = silent.accept().await.unwrap();
        for _ in 0..16 {
            let successor = gauge_worker(&registered.url);
            successor.set_status(WorkerStatus::Ready);
            assert!(registry.replace(&id, successor));
        }
        let last = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let worker = gauge_worker(&last.url);
        worker.set_status(WorkerStatus::Ready);
        registry.register(worker).unwrap();
        let yet_to_ask = || -> Vec<String> {
            let groups = monitor.group_handles.lock();
            let group = groups.values().next().unwrap();
            let mut urls: Vec<String> = group.joins.workers.lock().keys().cloned().collect();
            urls.sort();
            urls
        };
        wait_until("the word of the last join", || {
            yet_to_ask().contains(&last.url)
        })
        .await;
        let mut once_each = vec![registered.url.clone(), last.url.clone()];
        once_each.sort();
        assert_eq!(yet_to_ask(), once_each);
    }

    #[tokio::test]
    async fn load_ingestion_flags_worker_over_waiting_threshold() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let (registry, monitor) = monitor_with(LoadReaders::Blind, false);
        let worker = gauge_worker_with_overload(
            &stub.url,
            OverloadUpdate {
                waiting_requests: Some(4),
                token_usage: None,
            },
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.start_event_loop();

        wait_until("worker to be flagged overloaded", || worker.is_overloaded()).await;
        assert_eq!(registry.overloaded_worker_count("a"), 1);
        assert!(
            !worker.is_available(),
            "an overloaded worker is not routable"
        );
    }

    #[tokio::test]
    async fn busy_worker_under_threshold_stays_eligible() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let (registry, monitor) = monitor_with(LoadReaders::Blind, false);
        let worker = gauge_worker_with_overload(
            &stub.url,
            OverloadUpdate {
                waiting_requests: Some(5),
                token_usage: None,
            },
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.start_event_loop();

        let mut rx = monitor.subscribe();
        tokio::time::timeout(Duration::from_secs(10), async {
            while !rx.borrow().contains(&stub.url) {
                rx.changed().await.expect("watch sender alive");
            }
        })
        .await
        .expect("load feed must reach the watch channel");

        assert!(!worker.is_overloaded());
        assert!(worker.is_available());
        assert_eq!(registry.overloaded_worker_count("a"), 0);
    }

    #[tokio::test]
    async fn overload_thresholds_alone_start_load_polling() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let (registry, monitor) = monitor_with(LoadReaders::Blind, true);
        let worker = gauge_worker_with_overload(
            &stub.url,
            OverloadUpdate {
                waiting_requests: None,
                token_usage: Some(0.2),
            },
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.start_event_loop();

        wait_until("the engine to be polled", || {
            stub.probes.load(Ordering::SeqCst) > 0
        })
        .await;
        wait_until("token usage 0.25 to trip the 0.2 ceiling", || {
            worker.is_overloaded()
        })
        .await;
    }

    #[tokio::test]
    async fn unconfigured_thresholds_never_write_the_flag() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let (registry, monitor) = monitor_with(LoadReaders::Aware, false);
        let worker = gauge_worker(&stub.url);
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.start_event_loop();

        let mut rx = monitor.subscribe();
        tokio::time::timeout(Duration::from_secs(10), async {
            while !rx.borrow().contains(&stub.url) {
                rx.changed().await.expect("watch sender alive");
            }
        })
        .await
        .expect("load feed must reach the watch channel");
        tokio::time::sleep(Duration::from_millis(1200)).await;

        assert!(!worker.is_overloaded());
        assert!(worker.is_available());
        assert_eq!(registry.overloaded_worker_count("a"), 0);
    }

    #[tokio::test]
    async fn losing_the_load_feed_clears_the_veto() {
        let (registry, monitor) = monitor_with(LoadReaders::Blind, false);
        let worker = gauge_worker_with_overload(
            "http://127.0.0.1:1",
            OverloadUpdate {
                waiting_requests: Some(1),
                token_usage: None,
            },
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();

        // The loop's start resets every flag, so this one is set after it.
        monitor.start_event_loop();
        registry.set_worker_overloaded(&worker, true);
        assert_eq!(registry.overloaded_worker_count("a"), 1);

        wait_until("the absent feed to clear the veto", || {
            !worker.is_overloaded()
        })
        .await;
        assert_eq!(registry.overloaded_worker_count("a"), 0);
    }

    #[tokio::test]
    async fn stop_all_groups_clears_overload_flags() {
        let (registry, monitor) = monitor_with(LoadReaders::Blind, false);
        let worker = gauge_worker_with_overload(
            "http://127.0.0.1:1",
            OverloadUpdate {
                waiting_requests: Some(1),
                token_usage: None,
            },
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        registry.set_worker_overloaded(&worker, true);

        monitor.stop_all_groups();

        assert!(!worker.is_overloaded());
        assert_eq!(registry.overloaded_worker_count("a"), 0);
    }

    #[tokio::test]
    async fn a_load_aware_reader_starts_load_polling_under_the_conditional_gate() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let (registry, monitor) = monitor_with(LoadReaders::Aware, true);
        let worker = gauge_worker(&stub.url);
        worker.set_status(WorkerStatus::Ready);
        registry.register(worker).unwrap();
        monitor.start_event_loop();

        let mut rx = monitor.subscribe();
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let waiting = rx
                    .borrow()
                    .get(&stub.url)
                    .map(|load| load.total_waiting_uncached_tokens());
                if let Some(waiting) = waiting {
                    assert_eq!(waiting, 900);
                    break;
                }
                rx.changed().await.expect("watch sender alive");
            }
        })
        .await
        .expect("a load-aware reader must trigger load polling under the conditional gate");
    }

    #[tokio::test]
    async fn loads_wanted_follows_the_conditional_gate() {
        let (_registry, by_default) = monitor_with(LoadReaders::Blind, false);
        assert!(by_default.loads_wanted(&[gauge_worker("http://a:8000")]));
        let (_registry, conditional) = monitor_with(LoadReaders::Blind, true);
        assert!(!conditional.loads_wanted(&[gauge_worker("http://a:8000")]));
        assert!(
            conditional.loads_wanted(&[gauge_worker_with_overload(
                "http://a:8000",
                OverloadUpdate {
                    waiting_requests: Some(1),
                    ..Default::default()
                }
            )]),
            "overload protection on a member wants the loads"
        );
        let (_registry, load_aware) = monitor_with(LoadReaders::Aware, true);
        assert!(load_aware.loads_wanted(&[gauge_worker("http://a:8000")]));
    }

    #[tokio::test]
    async fn load_blind_policy_polls_by_default() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let worker = gauge_worker(&stub.url);
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.start_event_loop();

        wait_until("default-on monitoring to poll the engine", || {
            stub.probes.load(Ordering::SeqCst) > 0
        })
        .await;
        assert!(!worker.is_overloaded());
    }

    #[tokio::test]
    async fn disable_load_monitoring_restores_the_conditional_gate() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let (registry, monitor) = monitor_with(LoadReaders::Blind, true);
        let worker = gauge_worker(&stub.url);
        worker.set_status(WorkerStatus::Ready);
        registry.register(worker).unwrap();
        monitor.start_event_loop();

        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(stub.probes.load(Ordering::SeqCst), 0);
        assert!(monitor.load_state.snapshot().is_empty());
    }

    #[tokio::test]
    async fn native_loads_preferred_over_the_gauge_page() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let worker = gauge_worker(&stub.url);
        let memo = DashMap::new();

        let resp =
            WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                .await
                .expect("load response");

        assert_eq!(resp.loads[0].num_waiting_uncached_tokens, 900);
        assert_eq!(resp.loads[0].num_running_reqs, 3);
        assert_eq!(
            memo.get(worker.url()).and_then(|hit| hit.memo.answered()),
            Some(NativeLoadsPath::Engine)
        );
    }

    #[tokio::test]
    async fn a_report_of_one_rank_holds_room_for_one_row() {
        for (body, ranks) in [(NATIVE_BODY, 1), (NATIVE_DP_BODY, 2)] {
            let stub = spawn_engine(StatusCode::OK, body).await;
            let worker = gauge_worker(&stub.url);

            let resp = WorkerMonitor::fetch_http_load(&worker, None, NativeLoadsFile::next_round())
                .await
                .expect("load response");

            assert_eq!(resp.loads.len(), ranks);
            let mut grown = Vec::new();
            for row in &resp.loads {
                grown.push(row.clone());
            }
            let room = if ranks == 1 { 1 } else { grown.capacity() };
            assert_eq!(resp.loads.capacity(), room, "{ranks} ranks");
        }
    }

    fn named_body() -> &'static str {
        let entries: Vec<String> = (0..70)
            .map(|index| format!(r#"{{"name":"ready_{index}","unit":"items","value":{index}}}"#))
            .collect();
        Box::leak(
            format!(
                r#"{{"dp_rank_count":2,"loads":[
                {{"dp_rank":0,"num_running_reqs":3,"values":[{}]}},
                {{"dp_rank":1,"num_running_reqs":9,"values":{{"depth":3}}}}]}}"#,
                entries.join(",")
            )
            .into_boxed_str(),
        )
    }

    type Answers = Vec<(Arc<dyn Worker>, Option<WorkerLoadResponse>)>;

    fn fetched(
        body: &'static str,
        members: impl FnOnce(&str) -> Vec<Arc<dyn Worker>>,
    ) -> (Answers, String) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime");
        let stub = runtime.block_on(spawn_engine(StatusCode::OK, body));
        let members = members(&stub.url);
        let memo = DashMap::new();
        let mut answers = Vec::new();
        let rendered = render_with_recorder(|| {
            answers = runtime.block_on(WorkerMonitor::fetch_engine_loads(
                members,
                ConnectionMode::Http,
                &memo,
                &PollCounts::default(),
            ));
        });
        (answers, rendered)
    }

    #[derive(Debug, Default)]
    struct HostLoads {
        answer: Option<WorkerLoadResponse>,
        calls: AtomicUsize,
        delay: Duration,
    }

    #[async_trait::async_trait]
    impl LoadSource for HostLoads {
        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            self.answer
                .clone()
                .ok_or_else(|| tonic::Status::unavailable("the host's service is down"))
        }
    }

    #[derive(Debug, Default)]
    struct SourceConnector {
        source: Option<Arc<HostLoads>>,
        asked: Mutex<Vec<String>>,
        asked_as: Mutex<Vec<RuntimeType>>,
        silent_asks: AtomicUsize,
    }

    impl SourceConnector {
        fn keeping(answer: Option<WorkerLoadResponse>) -> Arc<Self> {
            Self::keeping_after(answer, Duration::ZERO)
        }

        fn keeping_after(answer: Option<WorkerLoadResponse>, delay: Duration) -> Arc<Self> {
            Arc::new(Self {
                source: Some(Arc::new(HostLoads {
                    answer,
                    calls: AtomicUsize::new(0),
                    delay,
                })),
                asked: Mutex::new(Vec::new()),
                asked_as: Mutex::new(Vec::new()),
                silent_asks: AtomicUsize::new(0),
            })
        }

        fn calls(&self) -> usize {
            self.source
                .as_ref()
                .map_or(0, |source| source.calls.load(Ordering::Relaxed))
        }
    }

    #[async_trait::async_trait]
    impl EngineConnector for SourceConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
            use crate::worker::EngineConnectError;
            Err(EngineConnectError::not_dialed(
                "an HTTP worker connects no engine",
            ))
        }

        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("an HTTP worker connects no engine".to_string())
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Err("an HTTP worker dials no engine".to_string())
        }

        async fn http_load_source(
            &self,
            base_url: &str,
            runtime: RuntimeType,
        ) -> Option<Arc<dyn LoadSource>> {
            self.asked.lock().push(base_url.to_string());
            self.asked_as.lock().push(runtime);
            if self.silent_asks.load(Ordering::Relaxed) > 0 {
                self.silent_asks.fetch_sub(1, Ordering::Relaxed);
                std::future::pending::<()>().await;
            }
            let source = self.source.clone()?;
            Some(source)
        }
    }

    fn hosted_worker(
        url: &str,
        connector: &Arc<SourceConnector>,
        rank: Option<(usize, usize)>,
    ) -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("a"))
            .engine_connector(Arc::clone(connector) as Arc<dyn EngineConnector>)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            });
        if let Some((rank, size)) = rank {
            builder = builder.dp_config(rank, size);
        }
        Arc::new(builder.build())
    }

    fn queue_age(value: f64) -> NamedValue {
        NamedValue {
            name: "queue_age".into(),
            unit: "ms".into(),
            value,
            age_ms: Some(37),
        }
    }

    fn host_answer(ranks: i32) -> WorkerLoadResponse {
        let loads = (0..ranks)
            .map(|rank| SchedulerLoadSnapshot {
                dp_rank: rank,
                num_running_reqs: 41 + 2 * rank,
                values: vec![
                    queue_age(6.5 - f64::from(rank)),
                    NamedValue {
                        name: "".into(),
                        ..queue_age(1.0)
                    },
                ],
                ..Default::default()
            })
            .collect();
        WorkerLoadResponse {
            dp_rank_count: ranks,
            loads,
            ..Default::default()
        }
    }

    async fn engine_fetch(
        members: Vec<Arc<dyn Worker>>,
        memo: &DashMap<String, NativeLoadsFile>,
    ) -> Vec<Option<WorkerLoadResponse>> {
        WorkerMonitor::fetch_engine_loads(
            members,
            ConnectionMode::Http,
            memo,
            &PollCounts::default(),
        )
        .await
        .into_iter()
        .map(|(_, report)| report)
        .collect()
    }

    #[tokio::test]
    async fn an_http_worker_with_a_load_source_reports_its_answer_and_is_asked_nothing() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let connector = SourceConnector::keeping(Some(host_answer(1)));
        let worker = hosted_worker(&stub.url, &connector, None);
        let memo = DashMap::new();
        for _ in 0..2 {
            let report = engine_fetch(vec![Arc::clone(&worker)], &memo)
                .await
                .pop()
                .flatten()
                .expect("the source's answer");
            assert_eq!(report.loads.len(), 1);
            assert_eq!(report.loads[0].num_running_reqs, 41);
            assert_eq!(report.loads[0].values, [queue_age(6.5)]);
        }
        assert_eq!(connector.calls(), 2);
        assert_eq!(
            connector.asked.lock().as_slice(),
            std::slice::from_ref(&stub.url)
        );
        assert_eq!(stub.probes.load(Ordering::Relaxed), 0);
        assert!(memo.is_empty());
    }

    #[tokio::test]
    async fn a_load_report_considers_the_ranks_below_64() {
        let mut answer = host_answer(65);
        answer.loads.insert(0, answer.loads[3].clone());
        let connector = SourceConnector::keeping(Some(answer));
        let worker = hosted_worker("http://engine.invalid:8000", &connector, None);
        let polled = engine_fetch(vec![Arc::clone(&worker)], &DashMap::new())
            .await
            .pop()
            .flatten()
            .expect("the source's answer");
        let mut twice = host_answer(65);
        twice.loads.push(twice.loads[64].clone());
        let connector = SourceConnector::keeping(Some(twice));
        let ranked = hosted_worker("http://ranked.invalid:8000", &connector, Some((64, 65)));
        let kept = engine_fetch(vec![Arc::clone(&ranked)], &DashMap::new())
            .await
            .pop()
            .flatten()
            .expect("the source's answer");

        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        registry.register(Arc::clone(&worker)).unwrap();
        registry.register(Arc::clone(&ranked)).unwrap();
        for rank in 0..65 {
            monitor.apply_pushed_load(&worker, rank, &PushedRecord::requests(3, 0), Instant::now());
        }
        monitor.apply_pushed_load(&ranked, 64, &PushedRecord::requests(3, 0), Instant::now());
        {
            let pushed = monitor.pushed_reports.lock();
            let filed = &pushed[ranked.url()].report.loads;
            let pushed = &pushed[worker.url()].report.loads;

            let last = |loads: &[SchedulerLoadSnapshot]| loads.last().map(|load| load.dp_rank);
            assert_eq!(
                (polled.loads.len(), polled.dp_rank_count, pushed.len()),
                (64, 65, 64)
            );
            assert_eq!(
                polled.verified_dp_rank_count(),
                None,
                "truncating rank 64 must not certify the remaining 64 rows as a complete total"
            );
            assert_eq!((last(&polled.loads), last(pushed)), (Some(63), Some(63)));
            assert_eq!((kept.loads.len(), kept.dp_rank_count), (1, 1));
            assert_eq!((last(&kept.loads), last(filed)), (Some(64), Some(64)));
        }

        let unpinned_dp2 = reg_worker(&registry, "grpc://advertised-dp2.invalid:9000", |b| b);
        monitor.apply_pushed_load(
            &unpinned_dp2,
            0,
            &crate::common_proto::EngineLoad {
                running_requests: 1,
                dp_rank_count: Some(2),
                ..Default::default()
            },
            Instant::now(),
        );
        monitor.flush_pushed();
        let advertised = monitor
            .load_state
            .snapshot()
            .get(unpinned_dp2.url())
            .expect("published partial push")
            .clone();
        assert_eq!(
            (
                advertised.loads.len(),
                advertised.dp_rank_count,
                advertised.lists_every_rank(),
                advertised.verified_dp_rank_count(),
            ),
            (1, 2, false, None),
            "first push advertising dp_rank_count=2 must publish 1/2 (!lists_every_rank)"
        );
        monitor.apply_pushed_load(
            &unpinned_dp2,
            0,
            &crate::common_proto::EngineLoad {
                running_requests: 1,
                dp_rank_count: Some(1),
                ..Default::default()
            },
            Instant::now(),
        );
        monitor.flush_pushed();
        let shrunk = monitor
            .load_state
            .snapshot()
            .get(unpinned_dp2.url())
            .expect("published shrunk push")
            .clone();
        assert_eq!(
            (
                shrunk.loads.len(),
                shrunk.dp_rank_count,
                shrunk.lists_every_rank()
            ),
            (1, 1, true),
            "decreasing pushed dp_rank_count 2 -> 1 must lower the pushed floor to 1/1"
        );
        let pinned_dp2 = reg_worker(&registry, "grpc://pinned-dp2.invalid:9000", |b| {
            b.dp_config(0, 2)
        });
        monitor.apply_pushed_load(
            &pinned_dp2,
            0,
            &crate::common_proto::EngineLoad {
                running_requests: 1,
                dp_rank_count: Some(2),
                ..Default::default()
            },
            Instant::now(),
        );
        monitor.flush_pushed();
        let pinned_pub = monitor
            .load_state
            .snapshot()
            .get(pinned_dp2.url())
            .expect("published pinned push")
            .clone();
        assert_eq!(
            (
                pinned_pub.loads.len(),
                pinned_pub.dp_rank_count,
                pinned_pub.lists_every_rank()
            ),
            (1, 1, true),
            "pinned rank worker must ignore managed dp_rank_count=2 and publish 1/1"
        );
        for (url, rank3_width, expected_count) in [
            ("grpc://advertised-4to2.invalid:9000", 4, 4),
            ("grpc://advertised-4to2-placeholder.invalid:9000", 0, 3),
        ] {
            let unpinned_4to2 = reg_worker(&registry, url, |b| b);
            for (rank, width) in [(0, 4), (3, rank3_width), (0, 2)] {
                monitor.apply_pushed_load(
                    &unpinned_4to2,
                    rank,
                    &crate::common_proto::EngineLoad {
                        running_requests: 1,
                        dp_rank_count: Some(width),
                        ..Default::default()
                    },
                    Instant::now(),
                );
            }
            monitor.flush_pushed();
            let partial_4to2 = monitor
                .load_state
                .snapshot()
                .get(unpinned_4to2.url())
                .expect("published 4->2 partial push")
                .clone();
            assert_eq!(
                (
                    partial_4to2.loads.len(),
                    partial_4to2.dp_rank_count,
                    partial_4to2.lists_every_rank()
                ),
                (2, expected_count, false),
                "{url}: retained rank 3 must keep [0, 3] partial after rank 0 shrinks to 2"
            );
        }

        let placeholder_only = reg_worker(&registry, "grpc://placeholder-only.invalid:9000", |b| b);
        monitor.apply_pushed_load(
            &placeholder_only,
            1,
            &crate::common_proto::EngineLoad {
                running_requests: 0,
                dp_rank_count: Some(0),
                ..Default::default()
            },
            Instant::now(),
        );
        monitor.flush_pushed();
        let ph_pub = monitor
            .load_state
            .snapshot()
            .get(placeholder_only.url())
            .expect("published placeholder-only push")
            .clone();
        assert_eq!(
            (
                ph_pub.loads.len(),
                ph_pub.dp_rank_count,
                ph_pub.lists_every_rank()
            ),
            (1, 2, false),
            "placeholder-only Some(0) push must stay partial (1/2) before any positive width arrives"
        );
        monitor.apply_pushed_load(
            &placeholder_only,
            1,
            &PushedRecord::requests(1, 0),
            Instant::now(),
        );
        monitor.flush_pushed();
        let legacy_after_ph = monitor
            .load_state
            .snapshot()
            .get(placeholder_only.url())
            .expect("published legacy push after placeholder")
            .clone();
        assert_eq!(
            (
                legacy_after_ph.loads.len(),
                legacy_after_ph.dp_rank_count,
                legacy_after_ph.lists_every_rank()
            ),
            (1, 1, true),
            "legacy None push must clear a superseded Some(0) placeholder flag"
        );

        let mut dup_only = host_answer(2);
        dup_only.loads.insert(1, dup_only.loads[0].clone());
        let dup_connector = SourceConnector::keeping(Some(dup_only));
        let dup_worker = hosted_worker("http://dup-only.invalid:8000", &dup_connector, None);
        let dup_polled = engine_fetch(vec![dup_worker], &DashMap::new())
            .await
            .pop()
            .flatten()
            .expect("the source's answer");
        assert_eq!(dup_polled.loads.len(), 2);
        assert_eq!(
            dup_polled.verified_dp_rank_count(),
            None,
            "duplicate-only rank removal must invalidate verification"
        );

        let mut starting_spec = WorkerSpec::new("http://starting-dp65.invalid:8000");
        starting_spec.dp_size = Some(65);
        let starting_worker: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::from_spec(starting_spec).build());
        starting_worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&starting_worker)).unwrap();
        monitor
            .load_state
            .publish(vec![(Arc::clone(&starting_worker), LoadOutcome::Start)]);
        let starting = monitor
            .load_state
            .snapshot()
            .sample_for(&starting_worker)
            .expect("starting placeholder")
            .load
            .clone();
        assert_eq!(starting.dp_rank_count, 64);
        assert_eq!(
            starting.verified_dp_rank_count(),
            None,
            "synthetic Starting idle report must not certify verified rank width"
        );
        let stub = spawn_engine(StatusCode::OK, NATIVE_DP_BODY).await;
        let http_worker = gauge_worker(&stub.url);
        let (_, native) = WorkerMonitor::fetch_native_loads(&http_worker, None, 0)
            .await
            .expect("expected native HTTP load response");
        assert_eq!(
            native.verified_dp_rank_count(),
            None,
            "native HTTP JSON response without wire verification must stay unverified"
        );

        let connector = Arc::new(SourceConnector::default());
        let members = [
            hosted_worker(&stub.url, &connector, Some((0, 2))),
            hosted_worker(&stub.url, &connector, Some((1, 2))),
        ];
        for keep in [None, Some(0), Some(1)] {
            let mut answer = native.clone();
            answer
                .loads
                .retain(|r| keep.is_none_or(|rank| r.dp_rank == rank));
            let mut reports = Vec::new();
            WorkerMonitor::scope_to_members(&mut reports, &members, answer);
            for (rank, report) in [0, 1].into_iter().zip(reports) {
                let scoped = report.unwrap();
                assert_eq!(
                    scoped.loads.len(),
                    usize::from(keep.is_none_or(|r| r == rank))
                );
                assert_eq!(scoped.verified_dp_rank_count(), None);
            }
        }
    }

    #[tokio::test]
    async fn the_rank_workers_of_one_engine_share_one_call_of_their_source() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_DP_BODY).await;
        let connector = SourceConnector::keeping(Some(host_answer(2)));
        let members = vec![
            hosted_worker(&stub.url, &connector, Some((0, 2))),
            hosted_worker(&stub.url, &connector, Some((1, 2))),
        ];
        let ranks: Vec<(i32, i32, f64)> = engine_fetch(members, &DashMap::new())
            .await
            .into_iter()
            .map(|report| {
                let report = report.expect("its rank's report");
                assert_eq!(report.loads.len(), 1);
                let rank = &report.loads[0];
                assert_eq!(rank.values.len(), 1);
                (rank.dp_rank, rank.num_running_reqs, rank.values[0].value)
            })
            .collect();
        assert_eq!(ranks, [(0, 41, 6.5), (1, 43, 5.5)]);
        assert_eq!(connector.calls(), 1);
        assert_eq!(
            connector.asked.lock().as_slice(),
            std::slice::from_ref(&stub.url)
        );
        assert_eq!(stub.probes.load(Ordering::Relaxed), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn a_load_source_answer_keeps_its_stamp_and_stamps_unstamped_at_call_start() {
        let earlier = tokio::time::Instant::now().into_std();
        tokio::time::advance(Duration::from_millis(500)).await;

        let mut stamped = host_answer(1);
        stamped.sampled_at = Some(earlier);
        let kept_connector = SourceConnector::keeping(Some(stamped));
        let kept_worker = hosted_worker("http://stamped.invalid:8000", &kept_connector, None);
        let kept = engine_fetch(vec![kept_worker], &DashMap::new())
            .await
            .pop()
            .flatten()
            .expect("stamped source report");
        assert_eq!(kept.sampled_at, Some(earlier));

        let call_start = tokio::time::Instant::now().into_std();
        let slow_connector =
            SourceConnector::keeping_after(Some(host_answer(1)), Duration::from_millis(200));
        let slow_worker = hosted_worker("http://slow-src.invalid:8000", &slow_connector, None);
        let report = engine_fetch(vec![slow_worker], &DashMap::new())
            .await
            .pop()
            .flatten()
            .expect("delayed source report");
        assert_eq!(report.sampled_at, Some(call_start));
        assert!(tokio::time::Instant::now().into_std() >= call_start + Duration::from_millis(200));
    }

    #[tokio::test(start_paused = true)]
    async fn a_backend_load_answer_stamps_after_connect_and_keeps_its_stamp() {
        use crate::{
            common_proto::KvEventBatch,
            connection::engine::{AdminAnswer, HealthAnswer, LoadRecordStream},
            worker::ProfileOptions,
        };

        #[derive(Debug)]
        struct DelayedBackend {
            answer: WorkerLoadResponse,
            delay: Duration,
        }

        fn unscripted<T>() -> Result<T, tonic::Status> {
            Err(tonic::Status::unimplemented("unscripted"))
        }

        #[async_trait::async_trait]
        impl EngineConnection for DelayedBackend {
            fn carries_admin_calls(&self) -> bool {
                false
            }
            fn is_alive(&self) -> bool {
                true
            }
            async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
                unscripted()
            }
            async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
                if !self.delay.is_zero() {
                    tokio::time::sleep(self.delay).await;
                }
                Ok(self.answer.clone())
            }
            async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
                unscripted()
            }
            async fn start_profile(
                &self,
                _options: &ProfileOptions,
            ) -> Result<AdminAnswer, tonic::Status> {
                unscripted()
            }
            async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
                unscripted()
            }
            async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
                unscripted()
            }
            async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
                unscripted()
            }
            async fn subscribe_kv_events(
                &self,
                _start_seq: u64,
            ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
                unscripted()
            }
            async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
                unscripted()
            }
        }

        #[derive(Debug)]
        struct DelayedConnector {
            connect_delay: Duration,
            backend: Arc<DelayedBackend>,
        }

        #[async_trait::async_trait]
        impl EngineConnector for DelayedConnector {
            async fn connect_grpc(
                &self,
                _base_url: &str,
                _runtime: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
                if !self.connect_delay.is_zero() {
                    tokio::time::sleep(self.connect_delay).await;
                }
                Ok(Arc::clone(&self.backend) as Arc<dyn EngineConnection>)
            }
            async fn connect_zmq(
                &self,
                _link: ZmqLink,
            ) -> Result<Arc<dyn EngineConnection>, String> {
                Err("gRPC only".to_string())
            }
            async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let make_worker = |url: &str, connect_delay, load_delay, answer| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .model(ModelCard::new("a"))
                    .engine_connector(Arc::new(DelayedConnector {
                        connect_delay,
                        backend: Arc::new(DelayedBackend {
                            answer,
                            delay: load_delay,
                        }),
                    }))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            )
        };

        let earlier = tokio::time::Instant::now().into_std();
        tokio::time::advance(Duration::from_millis(500)).await;

        let mut stamped = host_answer(1);
        stamped.sampled_at = Some(earlier);
        let stamped_worker = make_worker(
            "grpc://stamped-backend.invalid:50051",
            Duration::ZERO,
            Duration::from_millis(50),
            stamped,
        );
        let kept = WorkerMonitor::fetch_backend_load(&[stamped_worker])
            .await
            .expect("stamped backend report");
        assert_eq!(kept.sampled_at, Some(earlier));

        let before_connect = tokio::time::Instant::now().into_std();
        let slow_worker = make_worker(
            "grpc://slow-backend.invalid:50051",
            Duration::from_millis(300),
            Duration::from_millis(200),
            host_answer(1),
        );
        let report = WorkerMonitor::fetch_backend_load(&[slow_worker])
            .await
            .expect("delayed backend report");
        assert_eq!(
            report.sampled_at,
            Some(before_connect + Duration::from_millis(300))
        );
        assert!(
            tokio::time::Instant::now().into_std() >= before_connect + Duration::from_millis(500)
        );
    }

    #[test]
    fn a_members_copy_of_its_rank_is_the_answer_scoped_to_that_rank() {
        let mut twice = host_answer(3);
        twice.loads[2].dp_rank = 0;
        twice.timestamp = "2026-01-02T03:04:05Z".to_owned();
        twice.version = "engine-7".to_owned();
        twice.aggregate = Some(Default::default());
        twice.sampled_at = Some(Instant::now());
        let newer = Instant::now() + Duration::from_millis(100);
        twice.loads[1].sampled_at = Some(newer);
        let pinned = WorkerMonitor::copy_for_dp_rank(&twice, Some(1)).unwrap();
        assert_eq!(pinned.sampled_at, Some(newer));
        let mut rollup = host_answer(2);
        rollup.loads[1].worker = Some("http://engine-b".to_owned());
        for answer in [host_answer(3), twice, rollup, WorkerLoadResponse::default()] {
            for rank in [None, Some(0), Some(1), Some(2), Some(usize::MAX)] {
                assert_eq!(
                    format!("{:?}", WorkerMonitor::copy_for_dp_rank(&answer, rank)),
                    format!("{:?}", answer.clone().for_dp_rank(rank)),
                    "rank {rank:?}"
                );
            }
        }
        let own = WorkerMonitor::copy_for_dp_rank(&host_answer(3), Some(1));
        assert_eq!(own.map(|own| own.loads.capacity()), Some(1));
    }

    #[test]
    fn the_last_member_takes_its_engines_answer_itself() {
        let mut answer = host_answer(1);
        answer.version = "engine-7".to_owned();
        let (text, rows) = (answer.version.as_ptr(), answer.loads.as_ptr());
        let mut reports = Vec::new();
        let members = [gauge_worker("http://engine-a")];
        WorkerMonitor::scope_to_members(&mut reports, &members, answer);
        let report = reports.pop().flatten().expect("the member's report");
        assert_eq!(report.version.as_ptr(), text, "the answer, not a copy");
        assert_eq!(report.loads.as_ptr(), rows, "the rows, not a copy");
    }

    #[tokio::test]
    async fn a_worker_whose_host_keeps_no_source_is_polled_over_http_as_before() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let connector = Arc::new(SourceConnector::default());
        let memo = DashMap::new();
        let workers = [
            hosted_worker(&stub.url, &connector, None),
            gauge_worker(&stub.url),
        ];
        let mut probes = 0;
        for worker in workers {
            for _ in 0..2 {
                let report = engine_fetch(vec![Arc::clone(&worker)], &memo)
                    .await
                    .pop()
                    .flatten()
                    .expect("the engine's own answer");
                probes += 1;
                assert_eq!(report.loads[0].num_waiting_uncached_tokens, 900);
                assert_eq!(stub.probes.load(Ordering::Relaxed), probes);
            }
        }
        assert_eq!(
            connector.asked.lock().as_slice(),
            std::slice::from_ref(&stub.url)
        );
        assert_eq!(
            memo.get(&stub.url).and_then(|hit| hit.memo.answered()),
            Some(NativeLoadsPath::Engine)
        );
    }

    #[tokio::test]
    async fn a_load_source_that_fails_is_a_missing_report_and_no_word_on_health() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let connector = SourceConnector::keeping(None);
        let worker = hosted_worker(&stub.url, &connector, None);
        let before = (worker.status(), worker.stall_reason());
        let memo = DashMap::new();
        for _ in 0..2 {
            let reports = engine_fetch(vec![Arc::clone(&worker)], &memo).await;
            assert!(matches!(reports.as_slice(), [None]));
        }
        assert_eq!(connector.calls(), 2);
        assert_eq!(stub.probes.load(Ordering::Relaxed), 0);
        assert!(memo.is_empty());
        assert_eq!((worker.status(), worker.stall_reason()), before);
    }

    #[derive(Debug)]
    struct SilentConnect;

    #[async_trait::async_trait]
    impl EngineConnector for SilentConnect {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
            std::future::pending().await
        }

        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("a gRPC worker runs no handshake".to_string())
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    fn silent_worker(url: &str, model: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(model))
                .engine_connector(Arc::new(SilentConnect))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn a_stop_ends_a_monitor_that_its_own_polls_keep_past_its_drop() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        for (url, model) in [
            ("grpc://engine-a.invalid:50051", "a"),
            ("grpc://engine-b.invalid:50051", "b"),
        ] {
            registry.register(silent_worker(url, model)).unwrap();
        }
        monitor.start_event_loop();
        tokio::time::sleep(Duration::from_millis(1)).await;

        let dropped = Arc::downgrade(&monitor);
        drop(monitor);
        tokio::time::sleep(LOAD_POLL_DEADLINE * 4).await;
        let monitor = dropped
            .upgrade()
            .expect("the dropped monitor's own polls keep it");

        monitor.stop().await;
        drop(monitor);
        assert!(
            dropped.upgrade().is_none(),
            "a stopped monitor outlived its host's handle"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_stop_dropped_at_a_wait_leaves_no_task_running() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        for (url, model) in [
            ("grpc://engine-a.invalid:50051", "a"),
            ("grpc://engine-b.invalid:50051", "b"),
        ] {
            registry.register(silent_worker(url, model)).unwrap();
        }
        monitor.start_event_loop();
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert!(Arc::strong_count(&monitor) > 1);

        {
            let stop = monitor.stop();
            tokio::pin!(stop);
            while !monitor.group_handles.lock().is_empty() {
                let ended = tokio::select! {
                    biased;
                    () = &mut stop => true,
                    () = tokio::task::yield_now() => false,
                };
                assert!(!ended, "the stop ended ahead of its drop");
            }
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert_eq!(
            Arc::weak_count(&monitor),
            0,
            "a task of the monitor runs on"
        );
        assert_eq!(
            Arc::strong_count(&monitor),
            1,
            "a loop's poll still holds the monitor"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_stop_keeps_no_rank_of_a_pushers_file() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        let worker = silent_worker("grpc://engine-a.invalid:50051", "a");
        registry.register(Arc::clone(&worker)).unwrap();
        let published = || -> Vec<(i32, i32)> {
            let snapshot = monitor.load_state.snapshot();
            let ranks = snapshot.get(worker.url()).map(|report| &report.loads);
            ranks
                .into_iter()
                .flatten()
                .map(|rank| (rank.dp_rank, rank.num_running_reqs))
                .collect()
        };
        monitor.start_event_loop();
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(8, 0), Instant::now());
        monitor.apply_pushed_load(&worker, 1, &PushedRecord::requests(5, 0), Instant::now());
        tokio::time::sleep(PUSHED_PUBLISH_WINDOW * 2).await;
        assert_eq!(published(), vec![(0, 8), (1, 5)]);

        monitor.stop().await;
        assert_eq!(published(), vec![], "published while stopped");
        monitor.start_event_loop();
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(1, 0), Instant::now());
        tokio::time::sleep(PUSHED_PUBLISH_WINDOW * 2).await;
        assert_eq!(published(), vec![(0, 1)], "the ranks behind the next start");
        monitor.stop().await;
    }

    #[tokio::test(start_paused = true)]
    async fn a_stop_keeps_no_publish_a_pusher_queued_or_held() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        let [held, queued, later] = ["a", "b", "c"]
            .map(|at| silent_worker(&format!("grpc://engine-{at}.invalid:50051"), "a"));
        held.set_status(WorkerStatus::NotReady);
        for worker in [&held, &queued, &later] {
            registry.register(Arc::clone(worker)).unwrap();
        }
        monitor.start_event_loop();
        let record = PushedRecord::requests(8, 0);
        monitor.apply_pushed_load(&held, 0, &record, Instant::now());
        monitor.flush_pushed();
        assert_eq!(monitor.pending_pushed_len(), 1, "the held report");
        held.set_status(WorkerStatus::Ready);
        monitor.apply_pushed_load(&queued, 0, &record, Instant::now());
        assert_eq!(monitor.pending_pushed_len(), 2);

        monitor.stop().await;
        assert_eq!(monitor.pending_pushed_len(), 0, "queued behind the stop");

        monitor.start_event_loop();
        monitor.apply_pushed_load(&later, 0, &record, Instant::now());
        tokio::time::sleep(PUSHED_PUBLISH_WINDOW * 2).await;
        let snapshot = monitor.load_state.snapshot();
        assert!(
            snapshot.get(later.url()).is_some(),
            "the start's own record"
        );
        for worker in [&held, &queued] {
            assert!(
                snapshot.get(worker.url()).is_none(),
                "{} is published from ahead of the stop",
                worker.url()
            );
        }
        monitor.stop().await;
    }

    #[tokio::test(start_paused = true)]
    async fn a_worker_that_pushed_ahead_of_a_stop_is_polled_at_the_next_start() {
        let (connector, monitor) = polled_every(Duration::from_secs(1), &[None]);
        monitor.start_event_loop();
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert_eq!(connector.calls(), 1);
        let worker = monitor.worker_registry.get_all().pop().expect("the worker");
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(8, 0), Instant::now());

        monitor.stop().await;
        monitor.start_event_loop();
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert_eq!(connector.calls(), 2, "the next start's poll");
        monitor.stop().await;
    }

    #[tokio::test(start_paused = true)]
    async fn a_worker_that_pushed_ahead_of_a_stop_is_judged_by_no_silence_at_the_next_start() {
        let stale = Duration::from_millis(20);
        async fn swept(worker: &Arc<dyn Worker>, stale: Duration) -> Option<StallReason> {
            tokio::time::advance(stale * 2).await;
            liveness::sweep_with(worker, Duration::MAX, Duration::ZERO, stale);
            worker.stall_reason()
        }
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        let worker = silent_worker("grpc://engine-a.invalid:50051", "a");
        registry.register(Arc::clone(&worker)).unwrap();
        let record = PushedRecord::requests(8, 0);
        monitor.start_event_loop();
        monitor.apply_pushed_load(&worker, 0, &record, Instant::now());

        monitor.stop().await;
        monitor.start_event_loop();
        assert_eq!(
            swept(&worker, stale).await,
            None,
            "judged by its stream's silence"
        );

        monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
        assert_eq!(
            swept(&worker, stale).await,
            Some(StallReason::Unreachable),
            "the next record's mark"
        );
        monitor.stop().await;
    }

    #[derive(Default)]
    struct CutConnect {
        at_cut: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
    }

    impl Debug for CutConnect {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CutConnect")
        }
    }

    struct InFlight<'a>(&'a CutConnect);

    impl Drop for InFlight<'_> {
        fn drop(&mut self) {
            if let Some(step) = self.0.at_cut.lock().as_ref() {
                step();
            }
        }
    }

    #[async_trait::async_trait]
    impl EngineConnector for CutConnect {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
            let _in_flight = InFlight(self);
            std::future::pending().await
        }

        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("a gRPC worker runs no handshake".to_string())
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_record_inside_a_stops_wait_leaves_no_file_and_no_mark() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        let connector = Arc::new(CutConnect::default());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://engine-a.invalid:50051")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("a"))
                .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.start_event_loop();
        tokio::time::sleep(Duration::from_millis(1)).await;
        let came = Arc::new(AtomicUsize::new(0));
        let (records, taker, pusher) = (
            Arc::clone(&came),
            Arc::downgrade(&monitor),
            Arc::clone(&worker),
        );
        *connector.at_cut.lock() = Some(Box::new(move || {
            let monitor = taker.upgrade().expect("the monitor stands in its stop");
            monitor.apply_pushed_load(&pusher, 0, &PushedRecord::requests(8, 0), Instant::now());
            records.fetch_add(1, Ordering::SeqCst);
        }));

        monitor.stop().await;
        assert_eq!(came.load(Ordering::SeqCst), 1, "the record inside the stop");
        let runtime = worker.runtime_state().expect("the worker's running state");
        assert!(
            !runtime.pushes_load_records(),
            "the mark of a record that came inside the stop"
        );
        assert!(
            monitor.pushed_reports.lock().is_empty(),
            "the file of a record that came inside the stop"
        );
        assert_eq!(monitor.pending_pushed_len(), 0, "its queued publish");
        // The step holds the worker, and the worker's connector the step.
        connector.at_cut.lock().take();
    }

    #[tokio::test(start_paused = true)]
    async fn a_stop_takes_the_mark_off_a_worker_whose_file_an_eviction_took() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        let worker = silent_worker("grpc://engine-a.invalid:50051", "a");
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.start_event_loop();
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(8, 0), Instant::now());
        worker.set_status(WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        let runtime = worker.runtime_state().expect("the worker's running state");
        assert!(
            monitor.pushed_reports.lock().is_empty(),
            "the eviction left the worker's file"
        );
        assert!(runtime.pushes_load_records(), "the eviction took the mark");

        monitor.stop().await;
        assert!(
            !runtime.pushes_load_records(),
            "the mark of a worker with no report on file"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_rebuild_from_the_registry_keeps_the_mark_of_a_pusher_that_stays() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        let worker = silent_worker("grpc://engine-a.invalid:50051", "a");
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.start_event_loop();
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(8, 0), Instant::now());

        monitor.reconcile_from_registry();
        let runtime = worker.runtime_state().expect("the worker's running state");
        assert!(
            monitor.pushed_reports.lock().contains_key(worker.url()),
            "the rebuild took the file of a pusher that stays"
        );
        assert!(runtime.pushes_load_records(), "the rebuild took the mark");
        monitor.stop().await;
    }

    #[tokio::test(start_paused = true)]
    async fn a_stopped_monitor_holds_none_of_its_pushers() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        let worker = silent_worker("grpc://engine-a.invalid:50051", "a");
        registry.register(Arc::clone(&worker)).unwrap();
        drop(registry.global_generation());
        let handles = Arc::strong_count(&worker);
        monitor.start_event_loop();
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(8, 0), Instant::now());
        assert!(Arc::strong_count(&worker) > handles, "the file's handle");

        monitor.stop().await;
        assert_eq!(
            Arc::strong_count(&worker),
            handles,
            "the handles of a pusher behind the stop"
        );
    }

    fn polled_every(
        interval: Duration,
        own: &[Option<u64>],
    ) -> (Arc<SourceConnector>, Arc<WorkerMonitor>) {
        let connector = SourceConnector::keeping(Some(host_answer(1)));
        let registry = Arc::new(WorkerRegistry::new());
        for (at, stated) in own.iter().enumerate() {
            let mut spec = WorkerSpec::new(format!("http://engine-{at}.invalid:8000"));
            spec.load_monitor_interval_secs = *stated;
            let worker = BasicWorkerBuilder::from_spec(spec)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new("a"))
                .engine_connector(Arc::clone(&connector) as Arc<dyn EngineConnector>)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build();
            registry.register(Arc::new(worker)).unwrap();
        }
        let monitor = WorkerMonitor::new(registry, Arc::new(LoadReaders::Aware), 1, false, false)
            .with_interval(interval);
        (connector, Arc::new(monitor))
    }

    #[tokio::test(start_paused = true)]
    async fn a_monitor_told_a_quarter_second_polls_four_times_a_second() {
        let (connector, monitor) = polled_every(Duration::from_millis(250), &[None]);
        assert_eq!(monitor.interval(), Duration::from_millis(250));
        monitor.start_event_loop();
        tokio::time::sleep(Duration::from_millis(125)).await;
        assert_eq!(connector.calls(), 1);
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(connector.calls(), 5);
    }

    #[tokio::test(start_paused = true)]
    async fn pushed_load_suppression_expires_with_paused_clock_in_group_loop() {
        let (connector, monitor) = polled_every(Duration::from_secs(1), &[None]);
        let worker = monitor.worker_registry.get_all().pop().expect("the worker");
        monitor.start_event_loop();
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert_eq!(connector.calls(), 1);
        tokio::time::advance(Duration::from_millis(500)).await;
        monitor.apply_pushed_load(
            &worker,
            0,
            &PushedRecord::requests(8, 0),
            tokio::time::Instant::now().into_std(),
        );
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert_eq!(connector.calls(), 1, "fresh push suppresses the 1s tick");
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(connector.calls(), 2, "stale push falls back to polling");
        monitor.stop().await;
    }

    #[tokio::test(start_paused = true)]
    async fn an_interval_under_the_least_is_raised_to_it() {
        let (connector, monitor) = polled_every(Duration::from_millis(10), &[None]);
        assert_eq!(monitor.interval(), LEAST_POLL_INTERVAL);
        monitor.start_event_loop();
        tokio::time::sleep(LEAST_POLL_INTERVAL / 2).await;
        assert_eq!(connector.calls(), 1);
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(connector.calls(), 11);
    }

    #[tokio::test(start_paused = true)]
    async fn a_workers_own_second_stands_over_the_monitors_quarter_second() {
        let (connector, monitor) = polled_every(Duration::from_millis(250), &[Some(1), None]);
        monitor.start_event_loop();
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(connector.calls(), 2);
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert_eq!(connector.calls(), 6);
    }

    #[tokio::test(start_paused = true)]
    async fn an_engine_whose_ask_is_open_is_asked_no_second_time_at_every_interval() {
        for interval in [LEAST_POLL_INTERVAL, Duration::from_secs(1)] {
            let (connector, monitor) = polled_every(interval, &[None]);
            connector.silent_asks.store(1, Ordering::Relaxed);
            monitor.start_event_loop();
            tokio::time::sleep(LOAD_POLL_DEADLINE + interval / 2).await;
            assert_eq!(
                connector.calls(),
                1,
                "the polls behind an open ask at {interval:?}"
            );
            tokio::time::sleep(interval).await;
            assert_eq!(connector.calls(), 2, "the next tick at {interval:?}");
            monitor.stop().await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn an_engine_that_answers_is_published_beside_one_whose_ask_is_open() {
        let interval = Duration::from_secs(1);
        let (connector, monitor) = polled_every(interval, &[None, None]);
        connector.silent_asks.store(1, Ordering::Relaxed);
        let published = |monitor: &WorkerMonitor| {
            let snapshot = monitor.load_state.snapshot();
            (0..2)
                .filter(|at| {
                    snapshot
                        .get(&format!("http://engine-{at}.invalid:8000"))
                        .is_some()
                })
                .count()
        };
        monitor.start_event_loop();
        tokio::time::sleep(interval / 2).await;
        assert_eq!(
            (connector.calls(), published(&monitor)),
            (1, 1),
            "the engine that answered, behind the first tick"
        );
        tokio::time::sleep(interval).await;
        assert_eq!(connector.calls(), 2, "the second tick asks it again");
        tokio::time::sleep(LOAD_POLL_DEADLINE - interval).await;
        assert_eq!(
            (connector.calls(), published(&monitor)),
            (5, 2),
            "both engines, behind the open fetch's end"
        );
        monitor.stop().await;
    }

    #[tokio::test(start_paused = true)]
    async fn a_group_at_the_least_interval_asks_each_worker_ten_times_a_second() {
        for workers in [8, 64] {
            let (connector, monitor) = polled_every(LEAST_POLL_INTERVAL, &vec![None; workers]);
            monitor.start_event_loop();
            tokio::time::sleep(LEAST_POLL_INTERVAL / 2).await;
            let (asked, published) = (connector.calls(), monitor.load_state.publish_count());
            assert_eq!(asked, workers, "the first tick of {workers} workers");
            tokio::time::sleep(Duration::from_secs(1)).await;
            assert_eq!(
                (
                    connector.calls() - asked,
                    monitor.load_state.publish_count() - published
                ),
                (10 * workers, 10),
                "one second of {workers} workers"
            );
            monitor.stop().await;
        }
    }

    #[derive(Debug)]
    struct LeavesOut(String);

    impl LoadConsumer for LeavesOut {
        fn needs_loads(&self) -> bool {
            false
        }

        fn reconcile_in_flight(&self, _worker: &dyn Worker) {}

        fn polls(&self, worker: &dyn Worker) -> bool {
            worker.url() != self.0
        }
    }

    #[tokio::test]
    async fn a_shadow_worker_is_asked_for_its_load_as_a_live_one_is() {
        let live = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let shadow = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        registry.register(gauge_worker(&live.url)).unwrap();
        let labelled = BasicWorkerBuilder::new(&shadow.url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("a"))
            .label(crate::labels::SHADOW_LABEL, "new")
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            });
        registry.register(Arc::new(labelled.build())).unwrap();
        let key = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        poll_group_once(&monitor, &key, Duration::from_secs(1), Instant::now()).await;
        let loads = monitor.load_state.snapshot();
        assert!(loads.get(&live.url).is_some() && loads.get(&shadow.url).is_some());
    }

    #[tokio::test]
    async fn a_worker_its_host_leaves_out_is_asked_for_no_load() {
        let asked = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let left_out = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LeavesOut(left_out.url.clone())),
            1,
            false,
            false,
        ));
        let workers = [gauge_worker(&asked.url), gauge_worker(&left_out.url)];
        for worker in &workers {
            registry.register(Arc::clone(worker)).unwrap();
        }
        let key = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        poll_group_once(&monitor, &key, Duration::from_secs(1), Instant::now()).await;

        assert_eq!(asked.probes.load(Ordering::SeqCst), 1);
        assert_eq!(left_out.probes.load(Ordering::SeqCst), 0);
        assert_eq!(left_out.gateway_probes.load(Ordering::SeqCst), 0);
        let snapshot = monitor.load_state.snapshot();
        assert!(snapshot.get(&asked.url).is_some());
        assert!(snapshot.get(&left_out.url).is_none());
        assert!(monitor.loads_wanted(&workers[..1]));
        assert!(
            !monitor.loads_wanted(&workers[1..]),
            "a load stream is wanted for a worker left out"
        );
        assert!(monitor.loads_wanted(&workers));

        let guarded = gauge_worker_with_overload(
            &left_out.url,
            OverloadUpdate {
                waiting_requests: Some(5),
                token_usage: None,
            },
        );
        let group = [Arc::clone(&workers[0]), guarded];
        let by_need = |leaves_out: &str| {
            let routing = Arc::new(LeavesOut(leaves_out.to_string()));
            WorkerMonitor::new(Arc::clone(&registry), routing, 1, false, true)
        };
        assert!(
            !by_need(&left_out.url).loads_wanted(&group),
            "a member left out asks for its group's loads"
        );
        assert!(by_need("").loads_wanted(&group));
    }

    #[tokio::test(start_paused = true)]
    async fn a_connect_that_never_returns_is_a_missing_report_and_stalls_no_other_engine() {
        let silent = silent_worker("grpc://engine-a.invalid:50051", "a");
        let prompt = SourceConnector::keeping(Some(host_answer(1)));
        let beside = hosted_worker("http://engine-b.invalid:8000", &prompt, None);
        let memo = DashMap::new();
        let counts = PollCounts::default();

        let (stalled, answered) = tokio::join!(
            WorkerMonitor::fetch_engine_loads(
                vec![Arc::clone(&silent)],
                ConnectionMode::Grpc,
                &memo,
                &counts,
            ),
            engine_fetch(vec![beside], &memo),
        );
        assert!(matches!(stalled.as_slice(), [(_, None)]));
        assert!(matches!(answered.as_slice(), [Some(_)]));
        assert!(silent.engine_connection_if_initialized().is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn a_connector_that_is_late_to_say_is_a_missing_report_and_asked_again() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let late = SourceConnector::keeping(Some(host_answer(1)));
        late.silent_asks.store(1, Ordering::Relaxed);
        let prompt = SourceConnector::keeping(Some(host_answer(1)));
        let worker = hosted_worker(&stub.url, &late, None);
        let beside = hosted_worker("http://engine-b.invalid:8000", &prompt, None);
        let memo = DashMap::new();

        let (stalled, answered) = tokio::join!(
            engine_fetch(vec![Arc::clone(&worker)], &memo),
            engine_fetch(vec![beside], &memo),
        );
        assert!(matches!(stalled.as_slice(), [None]));
        assert!(matches!(answered.as_slice(), [Some(_)]));
        assert_eq!(late.calls(), 0);
        assert_eq!(stub.probes.load(Ordering::Relaxed), 0);

        let report = engine_fetch(vec![worker], &memo)
            .await
            .pop()
            .flatten()
            .expect("the source's answer at the next poll");
        assert_eq!(report.loads[0].num_running_reqs, 41);
        assert_eq!(late.asked.lock().len(), 2);
        assert_eq!(late.calls(), 1);
        assert_eq!(stub.probes.load(Ordering::Relaxed), 0);
        assert!(memo.is_empty());
    }

    #[cfg(feature = "workflow")]
    #[tokio::test]
    async fn a_registrations_read_asks_the_engine_once_its_connector_is_late_to_say() {
        use crate::connection::client_factory::http_client;

        let stub = spawn_engine(StatusCode::OK, NATIVE_DP_BODY).await;
        let late = SourceConnector::keeping(Some(host_answer(2)));
        late.silent_asks.store(1, Ordering::Relaxed);
        let client = http_client();
        // The wait for the connector runs on a paused clock, and the engine
        // is read on the running one: no request waits on a clock that jumps.
        tokio::time::pause();
        let read = WorkerMonitor::read_engine_loads(
            late.as_ref(),
            RuntimeType::Sglang,
            &client,
            &stub.url,
            None,
        );
        tokio::pin!(read);
        tokio::select! {
            biased;
            _ = &mut read => panic!("the read ended before the connector's deadline"),
            () = std::future::ready(()) => {}
        }
        assert_eq!(*late.asked.lock(), [stub.url.as_str()]);
        assert_eq!(*late.asked_as.lock(), [RuntimeType::Sglang]);
        assert_eq!(stub.probes.load(Ordering::Relaxed), 0);

        tokio::time::advance(LOAD_POLL_DEADLINE + Duration::from_millis(1)).await;
        tokio::time::resume();
        let loads = read.await;
        assert!(
            matches!(&loads, Some(NativeLoads::Available(answer)) if answer.names_dp_ranks(2)),
            "the engine's own answer by rank"
        );
        assert_eq!(stub.probes.load(Ordering::Relaxed), 1);
        assert_eq!(late.asked.lock().len(), 1);
        assert_eq!(late.calls(), 0);
    }

    #[test]
    fn a_polled_answers_named_values_are_bound_and_counted() {
        let (mut answers, rendered) = fetched(named_body(), |url| vec![gauge_worker(url)]);
        let (worker, report) = answers.pop().expect("the one member");
        let report = report.expect("the native answer");
        assert_eq!(report.loads.len(), 2);
        assert_eq!(report.loads[0].values.len(), 64);
        assert_eq!(report.loads[0].values[63].name.as_ref(), "ready_63");
        assert_eq!(report.loads[1].num_running_reqs, 9);
        assert!(report.loads[1].values.is_empty());
        assert_metric(
            &rendered,
            "smg_engine_load_values_dropped_total",
            &[&format!("worker=\"{}\"", worker.url())],
            "6",
        );
    }

    #[test]
    fn a_ranks_dropped_values_are_counted_for_its_own_worker() {
        let (answers, rendered) = fetched(named_body(), |url| {
            vec![gauge_dp_worker(url, 0, 2), gauge_dp_worker(url, 1, 2)]
        });
        let lists: Vec<usize> = answers
            .iter()
            .map(|(_, report)| {
                report.as_ref().expect("its rank's report").loads[0]
                    .values
                    .len()
            })
            .collect();
        assert_eq!(lists, [64, 0]);
        let series: Vec<&str> = rendered
            .lines()
            .filter(|line| line.starts_with("smg_engine_load_values_dropped_total{"))
            .collect();
        assert_eq!(series.len(), 1, "{rendered}");
        assert_metric(
            &rendered,
            "smg_engine_load_values_dropped_total",
            &[&format!("worker=\"{}\"", answers[0].0.url())],
            "6",
        );
    }

    #[tokio::test]
    async fn a_values_key_of_another_shape_keeps_the_native_route() {
        let stub = spawn_engine(
            StatusCode::OK,
            r#"{"loads":[{"dp_rank":0,"num_running_reqs":3,
                "num_waiting_uncached_tokens":900,"values":{"depth":3}}]}"#,
        )
        .await;
        let worker = gauge_worker(&stub.url);
        let memo = DashMap::new();

        let resp =
            WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                .await
                .expect("load response");

        assert_eq!(resp.loads[0].num_waiting_uncached_tokens, 900);
        assert!(resp.loads[0].values.is_empty());
        assert_eq!(
            memo.get(worker.url()).and_then(|hit| hit.memo.answered()),
            Some(NativeLoadsPath::Engine)
        );
    }

    #[tokio::test]
    async fn a_load_answer_past_the_size_is_a_failed_fetch() {
        const SIZE: usize = 64;
        let answer = |declared: bool, length: usize| async move {
            let past = length > SIZE;
            let blanks = " ".repeat(if declared && past { 0 } else { length });
            let (first, rest) = blanks.split_at(blanks.len().min(SIZE));
            let pieces =
                [first, rest].map(|piece| Ok::<_, std::convert::Infallible>(piece.to_string()));
            let end = futures::stream::poll_fn(move |_| {
                if past {
                    std::task::Poll::Pending
                } else {
                    std::task::Poll::Ready(None)
                }
            });
            let pieces = futures::stream::iter(pieces);
            (
                declared.then(|| [(http::header::CONTENT_LENGTH, length.to_string())]),
                axum::body::Body::from_stream(futures::StreamExt::chain(pieces, end)),
            )
        };
        let sized =
            move |axum::extract::Path((declared, length)): axum::extract::Path<(bool, usize)>| {
                answer(declared, length)
            };
        let past = move || answer(true, MAX_LOAD_ANSWER_BYTES + 1);
        let app = axum::Router::new()
            .route("/answer/{declared}/{length}", axum::routing::get(sized))
            .route("/v1/loads", axum::routing::get(past))
            .route("/metrics", axum::routing::get(past));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub");
        let url = format!("http://{}", listener.local_addr().expect("stub address"));
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub serve");
        });
        let worker = gauge_worker(&url);
        let read = |declared: bool, length: usize| {
            let url = format!("{url}/answer/{declared}/{length}");
            let request =
                WorkerMonitor::authed_request(&worker, &url).expect("the worker's client");
            async move {
                let answer = request.send().await.expect("the answer's head");
                let body = WorkerMonitor::load_answer(answer, SIZE).await;
                body.expect("the answer is read").map(|body| body.len())
            }
        };

        for declared in [false, true] {
            assert_eq!(read(declared, SIZE).await, Some(SIZE));
            assert_eq!(read(declared, SIZE + 1).await, None);
        }
        assert!(matches!(
            WorkerMonitor::probe_native_loads(&worker, NativeLoadsPath::Engine).await,
            NativeLoads::Inconclusive(FetchFailure::Answer)
        ));
        assert!(matches!(
            WorkerMonitor::fetch_http_load_vllm(&worker).await,
            Err(FetchFailure::Answer)
        ));
    }

    #[tokio::test]
    async fn a_dp_aware_http_workers_probe_reaches_its_engine() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_DP_BODY).await;
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(stub.url.as_str())
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Vllm)
                .model(ModelCard::new("a"))
                .dp_config(1, 2)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        assert_eq!(worker.url(), format!("{}@1", stub.url));
        let memo = DashMap::new();
        let resp =
            WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                .await
                .expect("the engine answers at its address");
        assert_eq!(resp.loads[0].dp_rank, 1);
        assert_eq!(resp.loads[0].num_running_reqs, 9);
        assert_eq!(stub.probes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn native_loads_are_projected_to_the_virtual_worker_rank() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_DP_BODY).await;
        let worker = gauge_dp_worker(&stub.url, 1, 2);

        let resp = WorkerMonitor::fetch_http_load(&worker, None, 0)
            .await
            .expect("rank 1 load response");

        assert_eq!(resp.dp_rank_count, 1);
        assert_eq!(resp.loads.len(), 1);
        assert_eq!(resp.loads[0].dp_rank, 1);
        assert_eq!(resp.loads[0].num_running_reqs, 9);
    }

    #[tokio::test]
    async fn missing_native_rank_never_uses_prometheus_average() {
        for body in [NATIVE_BODY, r#"{"loads":[]}"#] {
            let stub = spawn_engine(StatusCode::OK, body).await;
            let worker = gauge_dp_worker(&stub.url, 1, 2);
            let memo = DashMap::new();
            for _ in 0..2 {
                assert!(WorkerMonitor::fetch_http_load(
                    &worker,
                    Some(&memo),
                    NativeLoadsFile::next_round()
                )
                .await
                .expect("successful native poll")
                .loads
                .is_empty());
            }
            assert_eq!(stub.probes.load(Ordering::SeqCst), 2);
            assert_eq!(stub.gateway_probes.load(Ordering::SeqCst), 1);
        }
    }

    #[tokio::test]
    async fn gateway_fleet_loads_are_not_projected_as_engine_dp_ranks() {
        let stub = spawn_gateway(GATEWAY_FLEET_BODY).await;
        let worker = gauge_dp_worker(&stub.url, 1, 2);

        let resp = WorkerMonitor::fetch_http_load(&worker, None, 0)
            .await
            .expect("gateway fleet load response");

        assert_eq!(resp.loads.len(), 2);
        assert!(resp.loads.iter().all(|load| load.worker.is_some()));
        assert_eq!(stub.gateway_probes.load(Ordering::SeqCst), 1);
        assert_eq!(stub.probes.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn absent_native_endpoint_falls_back_and_is_probed_once() {
        let stub = spawn_engine(StatusCode::NOT_FOUND, "").await;
        let worker = gauge_worker(&stub.url);
        let memo = DashMap::new();

        for _ in 0..3 {
            let resp =
                WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                    .await
                    .expect("metrics fallback");
            assert_eq!(resp.loads[0].num_running_reqs, 7);
            assert_eq!(resp.loads[0].num_waiting_reqs, 11);
        }

        let hit = memo.get(worker.url()).expect("memo entry").memo;
        assert_eq!(hit.answered(), None);
        assert!(hit.is_absent(NativeLoadsPath::Gateway));
        assert!(hit.is_absent(NativeLoadsPath::Engine));
        assert_eq!(
            stub.probes.load(Ordering::SeqCst),
            1,
            "a 404 is definitive; the probe must not repeat every tick"
        );
        assert_eq!(stub.gateway_probes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn transient_native_failure_is_not_memoized() {
        let stub = spawn_engine(StatusCode::SERVICE_UNAVAILABLE, "").await;
        let worker = gauge_worker(&stub.url);
        let memo = DashMap::new();

        for _ in 0..3 {
            WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                .await
                .expect("metrics fallback");
        }

        let hit = memo.get(worker.url()).expect("memo entry").memo;
        assert!(!hit.is_absent(NativeLoadsPath::Engine));
        assert_eq!(hit.answered(), None);
        assert_eq!(stub.probes.load(Ordering::SeqCst), 3, "probe must retry");
        assert_eq!(stub.gateway_probes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_route_that_had_answered_survives_a_body_that_does_not_read() {
        let stub = spawn_backend(
            &[(StatusCode::NOT_FOUND, "")],
            &[
                (StatusCode::OK, NATIVE_BODY),
                (StatusCode::OK, UNREADABLE_NATIVE_BODY),
                (StatusCode::OK, NATIVE_BODY),
            ],
        )
        .await;
        let worker = gauge_worker(&stub.url);
        let memo = DashMap::new();
        let route = NativeLoadsPath::Engine;

        let resp =
            WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                .await
                .ok();
        assert_eq!(
            resp.as_ref()
                .map(WorkerLoadResponse::total_waiting_uncached_tokens),
            Some(900),
            "first tick uses the native report"
        );
        assert_eq!(
            memo.get(worker.url()).and_then(|hit| hit.memo.answered()),
            Some(route),
            "first tick records the answering route"
        );

        let resp =
            WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                .await
                .ok();
        assert_eq!(
            resp.as_ref().map(WorkerLoadResponse::total_running_reqs),
            Some(7),
            "second tick uses the gauge report"
        );
        let hit = memo
            .get(worker.url())
            .expect("second tick keeps the memo")
            .memo;
        assert_eq!(
            hit.answered(),
            Some(route),
            "second tick keeps the answering route"
        );
        assert!(!hit.is_absent(route), "route stays eligible");

        let resp =
            WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                .await
                .ok();
        assert_eq!(
            resp.as_ref()
                .map(WorkerLoadResponse::total_waiting_uncached_tokens),
            Some(900),
            "third tick uses the native report again"
        );
        assert_eq!(
            stub.probes.load(Ordering::SeqCst),
            3,
            "the answering route is probed on all three ticks"
        );
        assert_eq!(
            stub.gateway_probes.load(Ordering::SeqCst),
            1,
            "the other route is probed only at discovery"
        );
    }

    #[tokio::test]
    async fn non_load_body_on_200_is_treated_as_absent() {
        for body in [
            UNREADABLE_NATIVE_BODY,
            "<html>nope</html>",
            "{}",
            r#"{"status":"ok"}"#,
            r#"{"loads":null}"#,
        ] {
            let stub = spawn_engine(StatusCode::OK, body).await;
            let worker = gauge_worker(&stub.url);
            let memo = DashMap::new();

            WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                .await
                .expect("metrics fallback");

            let hit = memo.get(worker.url()).expect("memo entry").memo;
            assert!(hit.is_absent(NativeLoadsPath::Engine));
        }
    }

    #[tokio::test]
    async fn empty_loads_array_keeps_probing() {
        let stub = spawn_engine(StatusCode::OK, r#"{"loads":[]}"#).await;
        let worker = gauge_worker(&stub.url);
        let memo = DashMap::new();

        for _ in 0..2 {
            assert!(WorkerMonitor::fetch_http_load(
                &worker,
                Some(&memo),
                NativeLoadsFile::next_round()
            )
            .await
            .expect("successful native poll")
            .loads
            .is_empty());
        }

        let hit = memo.get(worker.url()).expect("memo entry").memo;
        assert!(!hit.is_absent(NativeLoadsPath::Engine));
        assert_eq!(stub.probes.load(Ordering::SeqCst), 2);
        assert_eq!(stub.gateway_probes.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn absent_memo_is_bypassed_when_caller_has_none() {
        let stub = spawn_engine(StatusCode::NOT_FOUND, "").await;
        let worker = gauge_worker(&stub.url);

        for _ in 0..2 {
            WorkerMonitor::fetch_http_load(&worker, None, 0)
                .await
                .expect("metrics fallback");
        }

        assert_eq!(stub.probes.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn gateway_route_answers_and_is_memoized() {
        let stub = spawn_gateway(NATIVE_BODY).await;
        let worker = gauge_worker(&stub.url);
        let memo = DashMap::new();

        for _ in 0..3 {
            let resp =
                WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                    .await
                    .expect("load response");
            assert_eq!(resp.loads[0].num_waiting_uncached_tokens, 900);
        }

        assert_eq!(
            memo.get(worker.url()).and_then(|hit| hit.memo.answered()),
            Some(NativeLoadsPath::Gateway)
        );
        assert_eq!(stub.gateway_probes.load(Ordering::SeqCst), 3);
        assert_eq!(
            stub.probes.load(Ordering::SeqCst),
            0,
            "the engine route must not be probed once the gateway one answers"
        );
    }

    #[tokio::test]
    async fn memoized_route_that_stops_answering_is_rediscovered() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let worker = gauge_worker(&stub.url);
        let memo = DashMap::new();
        let mut stale = NativeLoadsMemo::default();
        stale.record_answered(NativeLoadsPath::Gateway);
        let file = NativeLoadsFile {
            memo: stale,
            prober: Arc::downgrade(&worker),
            number: 0,
        };
        memo.insert(worker.url().to_string(), file);

        let resp =
            WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                .await
                .expect("metrics fallback");
        assert_eq!(resp.loads[0].num_running_reqs, 7, "served by /metrics");
        let hit = memo.get(worker.url()).expect("memo entry").memo;
        assert_eq!(hit.answered(), None, "a stale memo must be forgotten");

        let resp =
            WorkerMonitor::fetch_http_load(&worker, Some(&memo), NativeLoadsFile::next_round())
                .await
                .expect("load response");
        assert_eq!(resp.loads[0].num_running_reqs, 3, "served by /v1/loads");
        assert_eq!(
            memo.get(worker.url()).and_then(|hit| hit.memo.answered()),
            Some(NativeLoadsPath::Engine)
        );
        assert_eq!(
            stub.gateway_probes.load(Ordering::SeqCst),
            1,
            "the route that 404'd must not be probed again"
        );
    }

    #[tokio::test]
    async fn a_worker_keeps_its_own_probe_memo_beside_the_worker_before_it() {
        async fn poll(worker: &Arc<dyn Worker>, store: &DashMap<String, NativeLoadsFile>) -> i32 {
            let started = NativeLoadsFile::next_round();
            let report = WorkerMonitor::fetch_http_load(worker, Some(store), started).await;
            report.expect("a load").loads[0].num_running_reqs
        }
        let asks = |stub: &Stub| {
            let engine = stub.probes.load(Ordering::SeqCst);
            (stub.gateway_probes.load(Ordering::SeqCst), engine)
        };
        let absent = (StatusCode::NOT_FOUND, "");
        let native = (StatusCode::OK, NATIVE_BODY);
        let unreadable = (StatusCode::OK, UNREADABLE_NATIVE_BODY);
        let mut rows = Vec::new();

        let stub = spawn_backend(
            &[(StatusCode::SERVICE_UNAVAILABLE, ""), absent],
            &[absent, native, unreadable, native],
        )
        .await;
        let store = DashMap::new();
        let left = gauge_worker(&stub.url);
        assert_eq!(poll(&left, &store).await, 7, "served by /metrics");
        let started = NativeLoadsFile::next_round();
        let mut late = Box::pin(WorkerMonitor::fetch_http_load(&left, Some(&store), started));
        let ended = tokio::select! {
            biased;
            _ = late.as_mut() => true,
            () = std::future::ready(()) => false,
        };
        assert!(!ended, "the probe ended at its first wait");
        let worker = gauge_worker(&stub.url);
        let first = poll(&worker, &store).await;
        late.await.expect("metrics fallback");
        drop(left);
        let reads = [
            first,
            poll(&worker, &store).await,
            poll(&worker, &store).await,
        ];
        rows.push(("a probe of the worker before ends late", reads, asks(&stub)));

        let stub = spawn_backend(&[absent], &[native, native, unreadable, native]).await;
        let store = DashMap::new();
        let (left, worker) = (gauge_worker(&stub.url), gauge_worker(&stub.url));
        let started = NativeLoadsFile::next_round();
        let first = poll(&worker, &store).await;
        let late = WorkerMonitor::fetch_http_load(&left, Some(&store), started).await;
        late.expect("load response");
        drop(left);
        let reads = [
            first,
            poll(&worker, &store).await,
            poll(&worker, &store).await,
        ];
        rows.push((
            "a probe of the worker before begins late",
            reads,
            asks(&stub),
        ));

        let stub = spawn_backend(&[absent], &[native, native, unreadable, native]).await;
        let store = DashMap::new();
        let (left, worker) = (gauge_worker(&stub.url), gauge_worker(&stub.url));
        let (late, started) = (NativeLoadsFile::next_round(), NativeLoadsFile::next_round());
        let late = WorkerMonitor::fetch_http_load(&left, Some(&store), late).await;
        late.expect("load response");
        drop(left);
        let first = WorkerMonitor::fetch_http_load(&worker, Some(&store), started).await;
        let first = first.expect("a load").loads[0].num_running_reqs;
        let reads = [
            first,
            poll(&worker, &store).await,
            poll(&worker, &store).await,
        ];
        rows.push((
            "a round of the worker before puts first",
            reads,
            asks(&stub),
        ));

        let stub = spawn_backend(&[absent], &[absent, native, unreadable, native]).await;
        let (_registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let store = &*monitor.native_loads_memo;
        let worker = gauge_worker(&stub.url);
        let started = NativeLoadsFile::next_round();
        let mut open = Box::pin(WorkerMonitor::fetch_http_load(
            &worker,
            Some(store),
            started,
        ));
        for _ in 0..10_000 {
            if stub.probes.load(Ordering::SeqCst) == 1 {
                break;
            }
            let ended = tokio::select! {
                biased;
                _ = open.as_mut() => true,
                () = std::future::ready(()) => false,
            };
            assert!(!ended, "the open round ended ahead of the eviction");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(
            asks(&stub),
            (1, 1),
            "the engine route answered the open round"
        );
        monitor.evict_worker_loads(&worker);
        let first = poll(&worker, store).await;
        open.await.expect("metrics fallback");
        let reads = [
            first,
            poll(&worker, store).await,
            poll(&worker, store).await,
        ];
        rows.push((
            "a round of its own ends behind its eviction",
            reads,
            asks(&stub),
        ));

        let stub = spawn_backend(&[absent], &[native, unreadable, native]).await;
        let (_registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let store = &*monitor.native_loads_memo;
        let (left, worker) = (gauge_worker(&stub.url), gauge_worker(&stub.url));
        let first = poll(&worker, store).await;
        monitor.evict_worker_loads(&left);
        let reads = [
            first,
            poll(&worker, store).await,
            poll(&worker, store).await,
        ];
        rows.push(("the worker before is evicted late", reads, asks(&stub)));

        let kept = [3, 7, 3];
        assert_eq!(
            rows,
            [
                ("a probe of the worker before ends late", kept, (3, 4)),
                ("a probe of the worker before begins late", kept, (2, 4)),
                ("a round of the worker before puts first", kept, (2, 4)),
                ("a round of its own ends behind its eviction", kept, (2, 4)),
                ("the worker before is evicted late", kept, (1, 3)),
            ]
        );
    }

    #[tokio::test]
    async fn gateway_probe_is_scoped_to_the_worker_model() {
        let stub = spawn_gateway(NATIVE_BODY).await;
        let worker = gauge_worker_with_model(&stub.url, "meta-llama/Llama-3.1-8B");

        WorkerMonitor::fetch_http_load(&worker, None, 0)
            .await
            .expect("load response");

        assert_eq!(
            stub.gateway_query.lock().clone(),
            Some("model=meta-llama%2FLlama-3.1-8B".to_string())
        );
    }

    #[tokio::test]
    async fn successful_missing_rank_evicts_only_that_rank_from_the_dp_cache() {
        for (status, body, missing) in [
            (StatusCode::OK, NATIVE_BODY, true),
            (StatusCode::OK, r#"{"loads":[]}"#, true),
            (StatusCode::SERVICE_UNAVAILABLE, "unavailable", false),
            (StatusCode::NOT_FOUND, "", false),
        ] {
            let stub = spawn_engine(status, body).await;
            let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
            let worker = gauge_dp_worker(&stub.url, 1, 2);
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&worker)).unwrap();
            monitor
                .worker_load_manager
                .update_dp_loads(vec![(&worker, HashMap::from([(0, 100), (1, 200)]))]);
            let key = WorkerGroupKey {
                model_id: "a".to_string(),
                worker_type: WorkerType::Regular,
                connection_mode: ConnectionMode::Http,
            };
            poll_group_once(&monitor, &key, Duration::from_secs(10), Instant::now()).await;
            let cached = monitor.worker_load_manager.dp_cached_loads.read();
            let ranks = &cached
                .get(worker.url())
                .expect("other cached rank remains")
                .loads;
            assert_eq!(ranks.get(&0), Some(&100));
            assert_eq!(ranks.get(&1), if missing { None } else { Some(&200) });
            drop(cached);
            assert!(monitor.load_state.snapshot().get(worker.url()).is_none());
            assert_eq!(
                monitor
                    .worker_load_manager
                    .select_and_increment_lowest_dp_load(worker.as_ref(), 1),
                if missing { None } else { Some(1) },
            );
        }
    }

    #[tokio::test]
    async fn an_answer_for_a_worker_that_left_says_nothing_at_the_url_another_took() {
        const LEFT: &str = r#"{"dp_rank_count":2,"loads":[
            {"dp_rank":0,"num_used_tokens":900,"max_total_num_tokens":1000},
            {"dp_rank":1,"num_used_tokens":100,"max_total_num_tokens":1000}]}"#;
        const CAME: &str = r#"{"dp_rank_count":2,"loads":[
            {"dp_rank":0,"num_used_tokens":100,"max_total_num_tokens":1000},
            {"dp_rank":1,"num_used_tokens":900,"max_total_num_tokens":1000}]}"#;
        let group = |model: &str| WorkerGroupKey {
            model_id: model.to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        for late in [StatusCode::OK, StatusCode::SERVICE_UNAVAILABLE] {
            for model_of_came in ["b", "a"] {
                let case = format!("{late} behind a worker of model {model_of_came}");
                let let_go = Arc::new(Notify::new());
                let asked = Arc::new(AtomicUsize::new(0));
                let app = axum::Router::new().route(
                    "/v1/loads",
                    axum::routing::get({
                        let (let_go, asked) = (Arc::clone(&let_go), Arc::clone(&asked));
                        move || {
                            let first = asked.fetch_add(1, Ordering::SeqCst) == 0;
                            let let_go = Arc::clone(&let_go);
                            async move {
                                if first {
                                    let_go.notified().await;
                                    (late, LEFT)
                                } else {
                                    (StatusCode::OK, CAME)
                                }
                            }
                        }
                    }),
                );
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let url = format!("http://{}", listener.local_addr().unwrap());
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test stub server lives for the duration of the test process"
                )]
                tokio::spawn(async move {
                    axum::serve(listener, app).await.expect("stub serve");
                });

                let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
                let worker = gauge_worker(&url);
                worker.set_status(WorkerStatus::Ready);
                let left = registry.register(worker).unwrap();
                let (of_left, of_came) = (group("a"), group(model_of_came));
                let tick =
                    poll_group_once(&monitor, &of_left, Duration::from_secs(10), Instant::now());
                tokio::pin!(tick);
                tokio::select! {
                    () = &mut tick => panic!("the tick ended ahead of its engine's answer"),
                    () = wait_until("the tick's fetch", || asked.load(Ordering::SeqCst) == 1) => {}
                }

                assert!(registry.remove(&left).is_some());
                let came = gauge_worker_with_model(&url, model_of_came);
                came.set_status(WorkerStatus::Ready);
                registry.register(Arc::clone(&came)).unwrap();
                poll_group_once(&monitor, &of_came, Duration::from_secs(10), Instant::now()).await;
                let lighter_rank = || {
                    monitor
                        .worker_load_manager
                        .select_and_increment_lowest_dp_load(came.as_ref(), 0)
                };
                let used_tokens = || {
                    monitor.load_state.snapshot().get(&url).map(|row| {
                        row.loads
                            .iter()
                            .map(|rank| rank.num_used_tokens)
                            .collect::<Vec<_>>()
                    })
                };
                assert_eq!(used_tokens(), Some(vec![100, 900]), "{case}");
                assert_eq!(lighter_rank(), Some(0), "{case}");

                let_go.notify_one();
                tick.await;
                assert_eq!(used_tokens(), Some(vec![100, 900]), "{case}");
                assert_eq!(lighter_rank(), Some(0), "{case}");
            }
        }
    }

    #[tokio::test]
    async fn an_answer_for_a_worker_that_left_lays_nothing_at_its_url() {
        const LEFT: &str = r#"{"dp_rank_count":2,"loads":[
            {"dp_rank":0,"num_used_tokens":900,"max_total_num_tokens":1000},
            {"dp_rank":1,"num_used_tokens":100,"max_total_num_tokens":1000}]}"#;
        let let_go = Arc::new(Notify::new());
        let asked = Arc::new(AtomicUsize::new(0));
        let app = axum::Router::new().route(
            "/v1/loads",
            axum::routing::get({
                let (let_go, asked) = (Arc::clone(&let_go), Arc::clone(&asked));
                move || {
                    asked.fetch_add(1, Ordering::SeqCst);
                    let let_go = Arc::clone(&let_go);
                    async move {
                        let_go.notified().await;
                        (StatusCode::OK, LEFT)
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub serve");
        });

        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let worker = gauge_worker(&url);
        worker.set_status(WorkerStatus::Ready);
        let left = registry.register(Arc::clone(&worker)).unwrap();
        let key = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        let tick = poll_group_once(&monitor, &key, Duration::from_secs(10), Instant::now());
        tokio::pin!(tick);
        tokio::select! {
            () = &mut tick => panic!("the tick ended ahead of its engine's answer"),
            () = wait_until("the tick's fetch", || asked.load(Ordering::SeqCst) == 1) => {}
        }

        assert!(registry.remove(&left).is_some());
        monitor.evict_worker_loads(&worker);
        let_go.notify_one();
        tick.await;

        let came = gauge_worker(&url);
        came.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&came)).unwrap();
        assert_eq!(
            monitor
                .worker_load_manager
                .select_and_increment_lowest_dp_load(came.as_ref(), 0),
            None,
            "the worker that came is given a rank by the counts of the worker that left"
        );
    }

    #[tokio::test]
    async fn a_worker_that_came_ahead_of_an_eviction_is_given_no_rank_of_the_worker_that_left() {
        const LEFT: &str = r#"{"dp_rank_count":2,"loads":[
            {"dp_rank":0,"num_used_tokens":900,"max_total_num_tokens":1000},
            {"dp_rank":1,"num_used_tokens":100,"max_total_num_tokens":1000}]}"#;
        let app = axum::Router::new().route(
            "/v1/loads",
            axum::routing::get(|| async { (StatusCode::OK, LEFT) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub serve");
        });

        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let worker = gauge_worker(&url);
        worker.set_status(WorkerStatus::Ready);
        let left = registry.register(Arc::clone(&worker)).unwrap();
        let key = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        poll_group_once(&monitor, &key, Duration::from_secs(10), Instant::now()).await;
        assert!(
            monitor
                .worker_load_manager
                .select_and_increment_lowest_dp_load(worker.as_ref(), 0)
                .is_some(),
            "the poll laid no counts of the worker"
        );

        assert!(registry.remove(&left).is_some());
        let came = gauge_worker(&url);
        came.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&came)).unwrap();
        monitor.apply_pushed_load(&came, 0, &PushedRecord::requests(3, 0), Instant::now());
        monitor.evict_worker_loads(&worker);

        assert_eq!(
            monitor
                .worker_load_manager
                .select_and_increment_lowest_dp_load(came.as_ref(), 0),
            None,
            "the worker that came is given a rank by the counts of the worker that left"
        );
    }

    #[tokio::test]
    async fn empty_poll_does_not_resurrect_stale_pushed_ranks() {
        for fresh_offset in [None, Some(Duration::ZERO), Some(Duration::from_millis(1))] {
            let stub = spawn_engine(StatusCode::OK, r#"{"loads":[]}"#).await;
            let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
            let worker = gauge_worker(&stub.url);
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&worker)).unwrap();
            let interval = Duration::from_secs(10);
            let t0 = Instant::now();
            let polled_at = t0 + interval;
            for rank in 0..2 {
                monitor.apply_pushed_load(&worker, rank, &PushedRecord::default(), t0);
            }
            let absolute = WorkerLoadResponse {
                loads: (0..2)
                    .map(|dp_rank| SchedulerLoadSnapshot {
                        dp_rank,
                        num_used_tokens: 100,
                        max_total_num_tokens: 1000,
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            };
            monitor.apply_polled_load(worker.url(), &absolute, t0 + Duration::from_secs(1));
            if let Some(offset) = fresh_offset {
                monitor.apply_pushed_load(&worker, 1, &PushedRecord::default(), polled_at + offset);
            }
            let key = WorkerGroupKey {
                model_id: "a".to_string(),
                worker_type: WorkerType::Regular,
                connection_mode: ConnectionMode::Http,
            };
            poll_group_once(&monitor, &key, interval, polled_at).await;
            monitor.flush_pushed();
            let snapshot = monitor.load_state.snapshot();
            if let Some(report) = snapshot.get(worker.url()) {
                assert!(fresh_offset.is_some());
                assert_eq!(report.loads.len(), 1);
                assert_eq!(report.loads[0].dp_rank, 1);
            }
            assert_eq!(monitor.has_receipt(worker.url(), 1), fresh_offset.is_some());
            monitor.apply_pushed_load(
                &worker,
                0,
                &PushedRecord::default(),
                polled_at + Duration::from_secs(1),
            );
            monitor.flush_pushed();
            let snapshot = monitor.load_state.snapshot();
            let report = snapshot.get(worker.url()).unwrap();
            assert_eq!(
                report.loads.len(),
                if fresh_offset.is_some() { 2 } else { 1 }
            );
            if fresh_offset.is_none() {
                assert_eq!(report.loads[0].dp_rank, 0);
                let cached = monitor.worker_load_manager.dp_cached_loads.read();
                assert!(cached
                    .get(worker.url())
                    .is_none_or(|ranks| !ranks.loads.contains_key(&1)));
            }
        }
    }

    #[tokio::test]
    async fn the_rank_workers_of_one_http_engine_share_one_native_read() {
        const TWO_RANKS: &str = r#"{"loads":[
            {"dp_rank":0,"num_running_reqs":3,"num_waiting_reqs":1,"num_used_tokens":300,"max_total_num_tokens":1000,"token_usage":0.3},
            {"dp_rank":1,"num_running_reqs":9,"num_waiting_reqs":4,"num_used_tokens":900,"max_total_num_tokens":1000,"token_usage":0.9}]}"#;
        let stub = spawn_engine(StatusCode::OK, TWO_RANKS).await;
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let workers = [
            gauge_dp_worker(&stub.url, 0, 2),
            gauge_dp_worker(&stub.url, 1, 2),
        ];
        for worker in &workers {
            registry.register(Arc::clone(worker)).unwrap();
        }
        let key = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        for worker in &workers {
            worker.runtime_state().unwrap().note_transport_failure();
        }
        poll_group_once(&monitor, &key, Duration::from_secs(10), Instant::now()).await;

        let snapshot = monitor.load_state.snapshot();
        for (worker, expected) in workers.iter().zip([(0, 3, 1, 300), (1, 9, 4, 900)]) {
            assert!(
                !worker.runtime_state().unwrap().transport_failure_pending(),
                "the contact is every member's: {}",
                worker.url()
            );
            let report = snapshot.get(worker.url()).expect("published");
            let ranks: Vec<(i32, i64, i64, i64)> = report
                .loads
                .iter()
                .map(|rank| {
                    (
                        rank.dp_rank,
                        i64::from(rank.num_running_reqs),
                        i64::from(rank.num_waiting_reqs),
                        i64::from(rank.num_used_tokens),
                    )
                })
                .collect();
            assert_eq!(ranks, vec![expected], "{}", worker.url());
            assert_eq!(report.dp_rank_count, 1, "{}", worker.url());
            assert_eq!(
                monitor
                    .worker_load_manager
                    .select_and_increment_lowest_dp_load(worker.as_ref(), 0),
                Some(expected.0 as isize),
                "{}",
                worker.url()
            );
        }
        assert_eq!(
            stub.probes.load(Ordering::SeqCst),
            1,
            "one read of the engine's native route for its two rank workers"
        );
    }

    #[tokio::test]
    async fn a_fallback_polls_figures_reach_the_pushed_report_of_a_quiet_rank() {
        const TWO_RANKS: &str = r#"{"loads":[
            {"dp_rank":0,"num_running_reqs":3,"num_waiting_reqs":0,"token_usage":0.25,"cache_hit_rate":0.9},
            {"dp_rank":1,"num_running_reqs":8,"num_waiting_reqs":0,"token_usage":0.5,"cache_hit_rate":0.91}]}"#;
        let stub = spawn_engine(StatusCode::OK, TWO_RANKS).await;
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let worker = gauge_worker(&stub.url);
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        let key = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        let interval = Duration::from_secs(10);
        let t0 = Instant::now();
        let record = |running: i32, hit_rate: f64| {
            PushedRecord::requests(running, 0).cache_hit_rate(hit_rate)
        };
        monitor.apply_pushed_load(&worker, 0, &record(2, 0.5), t0);
        monitor.apply_pushed_load(&worker, 1, &record(8, 0.65), t0);

        poll_group_once(&monitor, &key, interval, t0 + interval).await;
        assert_eq!(stub.probes.load(Ordering::SeqCst), 1, "one fallback poll");

        monitor.apply_pushed_load(
            &worker,
            0,
            &record(4, 0.5),
            t0 + interval + Duration::from_millis(1),
        );
        monitor.flush_pushed();
        let snapshot = monitor.load_state.snapshot();
        let report = snapshot.get(stub.url.as_str()).expect("published");
        assert_eq!(report.version, "pushed");
        let ranks: Vec<(i32, i32, f64)> = report
            .loads
            .iter()
            .map(|rank| (rank.dp_rank, rank.num_running_reqs, rank.cache_hit_rate))
            .collect();
        assert_eq!(ranks, vec![(0, 4, 0.5), (1, 8, 0.91)]);
    }

    #[tokio::test]
    async fn a_windows_records_publish_one_report_in_the_polls_shape() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let worker = gauge_worker("http://w1:8000");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        let t0 = Instant::now();
        let record = |running: i32| PushedRecord::requests(running, 0);
        monitor.apply_pushed_load(&worker, 1, &record(8), t0);
        let last = t0 + Duration::from_millis(5);
        monitor.apply_pushed_load(&worker, 0, &record(2), last);
        assert_eq!(monitor.pending_pushed_len(), 1, "one publish per worker");
        monitor.flush_pushed();
        let snapshot = monitor.load_state.snapshot();
        let (report, sampled_at) = snapshot.report(worker.url()).expect("published");
        assert_eq!(report.version, "pushed");
        assert!(
            chrono::DateTime::parse_from_rfc3339(&report.timestamp).is_ok(),
            "{}",
            report.timestamp
        );
        assert_eq!(report.dp_rank_count, 2);
        let ranks: Vec<(i32, i32)> = report
            .loads
            .iter()
            .map(|rank| (rank.dp_rank, rank.num_running_reqs))
            .collect();
        assert_eq!(ranks, vec![(0, 2), (1, 8)]);
        assert_eq!(sampled_at, last - PUSHED_ONE_WAY_MARGIN);
        assert_eq!(monitor.pending_pushed_len(), 0);
        monitor.flush_pushed();
        assert!(
            Arc::ptr_eq(&snapshot, &monitor.load_state.snapshot()),
            "no record since the publish: no rebuild"
        );
    }

    #[tokio::test]
    async fn direct_zmq_uses_the_cached_receipt_without_a_servicer_margin() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("tcp://localhost:31000")
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::TokenSpeed)
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        let at = Instant::now();
        let record = PushedRecord {
            age: Duration::from_millis(5),
            ..PushedRecord::requests(1, 0)
        };
        monitor.apply_pushed_load(&worker, 0, &record, at + record.age);
        monitor.flush_pushed();
        let snapshot = monitor.load_state.snapshot();
        let (report, sampled_at) = snapshot.report(worker.url()).unwrap();
        assert_eq!(sampled_at, at);
        assert_eq!(report.loads[0].sampled_at, Some(at));
    }

    #[tokio::test]
    async fn an_age_past_the_clock_reads_as_sampled_at_the_receipt() {
        for age in [Duration::MAX, Duration::MAX - PUSHED_ONE_WAY_MARGIN] {
            let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
            let worker = gauge_worker("http://w1:8000");
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&worker)).unwrap();
            let received = Instant::now();
            let record = PushedRecord {
                age,
                ..PushedRecord::requests(3, 0)
            };
            monitor.apply_pushed_load(&worker, 0, &record, received);
            monitor.flush_pushed();
            let snapshot = monitor.load_state.snapshot();
            let (report, sampled_at) = snapshot.report(worker.url()).expect("published");
            assert_eq!(report.loads[0].num_running_reqs, 3, "the record is kept");
            assert_eq!(sampled_at, received, "an age of {age:?}");
        }
    }

    #[tokio::test]
    async fn a_record_for_a_rank_on_file_replaces_its_entry_in_place() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let worker = gauge_worker("http://w1:8000");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        let t0 = Instant::now();
        let heartbeat = PushedRecord::requests(2, 0)
            .cache_hit_rate(0.75)
            .used_tokens(1024)
            .total_tokens(4096);
        monitor.apply_pushed_load(&worker, 0, &heartbeat, t0);
        let core = PushedRecord::requests(5, 0).used_tokens(2048);
        monitor.apply_pushed_load(&worker, 0, &core, t0 + Duration::from_millis(1));
        monitor.flush_pushed();
        let snapshot = monitor.load_state.snapshot();
        let report = snapshot.get(worker.url()).expect("published");
        let entries: Vec<(i32, i32, f64, i32, i32)> = report
            .loads
            .iter()
            .map(|rank| {
                (
                    rank.dp_rank,
                    rank.num_running_reqs,
                    rank.cache_hit_rate,
                    rank.num_used_tokens,
                    rank.max_total_num_tokens,
                )
            })
            .collect();
        assert_eq!(entries, vec![(0, 5, 0.75, 2048, 4096)]);
    }

    struct AfterFallbackPoll {
        rows: Vec<(i32, i32)>,
        rank_count: i32,
        sampled_at: Option<Instant>,
        pushed_at: Instant,
        overloaded: bool,
        cached: Option<(Option<isize>, Option<isize>)>,
        next_rows: Vec<(i32, i32)>,
    }

    async fn fallback_poll_after_rank_0_pushed(answer: &'static str) -> AfterFallbackPoll {
        let stub = spawn_engine(StatusCode::OK, answer).await;
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let worker = gauge_worker_with_overload(
            &stub.url,
            OverloadUpdate {
                waiting_requests: Some(4),
                token_usage: None,
            },
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        let key = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        let interval = Duration::from_secs(10);
        let tick = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .expect("the clock is older than a second");
        let t0 = tick
            .checked_sub(interval)
            .expect("the clock is older than the interval");
        let record = |running: i32, waiting: i32, used: i32| {
            PushedRecord::requests(running, waiting)
                .used_tokens(used)
                .total_tokens(1000)
        };
        monitor
            .worker_load_manager
            .update_dp_loads(vec![(&worker, HashMap::from([(0, 150), (1, 250)]))]);
        monitor.apply_pushed_load(&worker, 0, &record(2, 0, 200), t0);
        monitor.apply_pushed_load(&worker, 1, &record(8, 0, 500), t0);

        let pushed_at = tick + Duration::from_millis(1);
        monitor.apply_pushed_load(&worker, 0, &record(10, 8, 900), pushed_at);
        monitor.flush_pushed();
        let published = |monitor: &WorkerMonitor| {
            let snapshot = monitor.load_state.snapshot();
            let report = snapshot.get(stub.url.as_str()).expect("published");
            let rows: Vec<(i32, i32)> = report
                .loads
                .iter()
                .map(|rank| (rank.dp_rank, rank.num_running_reqs))
                .collect();
            (rows, report.dp_rank_count, report.sampled_at)
        };
        assert_eq!(
            published(&monitor).0,
            vec![(0, 10), (1, 8)],
            "the stream's publish"
        );
        assert!(worker.is_overloaded(), "the pushed record's verdict");

        poll_group_once(&monitor, &key, interval, tick).await;
        assert_eq!(stub.probes.load(Ordering::SeqCst), 1, "one fallback poll");
        let (rows, rank_count, sampled_at) = published(&monitor);
        let overloaded = worker.is_overloaded();
        let cached = {
            let cached = monitor.worker_load_manager.dp_cached_loads.read();
            cached
                .get(stub.url.as_str())
                .map(|ranks| (ranks.loads.get(&0).copied(), ranks.loads.get(&1).copied()))
        };
        let next = pushed_at + Duration::from_millis(1);
        monitor.apply_pushed_load(&worker, 1, &record(8, 0, 500), next);
        monitor.flush_pushed();
        AfterFallbackPoll {
            rows,
            rank_count,
            sampled_at,
            pushed_at,
            overloaded,
            cached,
            next_rows: published(&monitor).0,
        }
    }

    #[tokio::test]
    async fn a_row_pushed_during_a_fallback_poll_is_in_what_the_poll_publishes() {
        const TWO_RANKS: &str = r#"{"loads":[
            {"dp_rank":0,"num_running_reqs":0,"num_waiting_reqs":0,
             "num_used_tokens":100,"max_total_num_tokens":1000},
            {"dp_rank":1,"num_running_reqs":8,"num_waiting_reqs":0,
             "num_used_tokens":500,"max_total_num_tokens":1000}]}"#;
        let after = fallback_poll_after_rank_0_pushed(TWO_RANKS).await;
        assert_eq!(
            after.rows,
            vec![(0, 10), (1, 8)],
            "rank 0 pushed since the tick began: the stream's row is the newer one"
        );
        assert_eq!(
            after.sampled_at,
            Some(after.pushed_at - PUSHED_ONE_WAY_MARGIN),
            "the earlier sample instant, the stream's"
        );
        assert!(
            after.overloaded,
            "the verdict reads the stream's row for rank 0"
        );
        assert_eq!(
            after.cached,
            Some((Some(900), Some(500))),
            "the rank cache reads the stream's row for rank 0"
        );
    }

    #[tokio::test]
    async fn a_row_pushed_during_a_fallback_poll_is_published_though_the_answer_omits_its_rank() {
        const RANK_1_ALONE: &str = r#"{"loads":[
            {"dp_rank":1,"num_running_reqs":8,"num_waiting_reqs":0,
             "num_used_tokens":500,"max_total_num_tokens":1000}]}"#;
        let after = fallback_poll_after_rank_0_pushed(RANK_1_ALONE).await;
        assert_eq!(
            after.rows,
            vec![(0, 10), (1, 8)],
            "the stream's row, at its rank's place"
        );
        assert_eq!(after.rank_count, 2, "the count covers the rows carried");
        assert_eq!(
            after.sampled_at,
            Some(after.pushed_at - PUSHED_ONE_WAY_MARGIN),
            "the earlier sample instant, the stream's"
        );
        assert!(
            after.overloaded,
            "the verdict reads the stream's row for the omitted rank"
        );
        assert_eq!(
            after.cached,
            Some((Some(900), Some(500))),
            "the rank cache holds the omitted rank's row"
        );
        assert_eq!(
            after.next_rows,
            vec![(0, 10), (1, 8)],
            "the omitted rank pushed since the tick: its row stays on file"
        );
    }

    struct AfterNextRecord {
        poll_sampled_at: Option<Instant>,
        before_poll: Instant,
        rows: Vec<(i32, i32)>,
        rank_count: i32,
        overloaded: bool,
        mode: PollMode,
        cached_after_poll: Option<Vec<(isize, isize)>>,
        cached: Option<Vec<(isize, isize)>>,
    }

    async fn next_record_after_a_poll_omits_quiet_rank_0(
        answer: &'static str,
        also_quiet: &[i32],
    ) -> AfterNextRecord {
        let stub = spawn_engine(StatusCode::OK, answer).await;
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let worker = gauge_worker_with_overload(
            &stub.url,
            OverloadUpdate {
                waiting_requests: Some(4),
                token_usage: None,
            },
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        let key = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        let interval = Duration::from_secs(10);
        let tick = Instant::now()
            .checked_sub(Duration::from_secs(3))
            .expect("the clock is older than three seconds");
        let t0 = tick
            .checked_sub(interval)
            .expect("the clock is older than the interval");
        let record = |running: i32, waiting: i32, used: i32| {
            PushedRecord::requests(running, waiting)
                .used_tokens(used)
                .total_tokens(1000)
        };
        let earlier_poll: Vec<(isize, isize)> = [0, 1]
            .into_iter()
            .chain(also_quiet.iter().copied())
            .map(|rank| (rank as isize, 150))
            .collect();
        monitor
            .worker_load_manager
            .update_dp_loads(vec![(&worker, earlier_poll.iter().copied().collect())]);
        monitor.apply_pushed_load(&worker, 0, &record(10, 8, 900), t0);
        monitor.apply_pushed_load(&worker, 1, &record(8, 0, 500), t0);
        for &rank in also_quiet {
            monitor.apply_pushed_load(&worker, rank, &record(3, 0, 300), t0);
        }
        monitor.flush_pushed();
        assert!(
            worker.is_overloaded(),
            "rank 0's record is over the threshold"
        );
        let cached = |monitor: &WorkerMonitor| {
            let loads = monitor.worker_load_manager.dp_cached_loads.read();
            loads.get(stub.url.as_str()).map(|ranks| {
                let mut ranks: Vec<(isize, isize)> = ranks
                    .loads
                    .iter()
                    .map(|(&rank, &tokens)| (rank, tokens))
                    .collect();
                ranks.sort_unstable();
                ranks
            })
        };
        assert_eq!(
            cached(&monitor),
            Some(earlier_poll),
            "the records feed the rank cache nothing: it holds the earlier poll's counts"
        );

        let before_poll = Instant::now();
        poll_group_once(&monitor, &key, interval, tick).await;
        assert_eq!(stub.probes.load(Ordering::SeqCst), 1, "one fallback poll");
        let cached_after_poll = cached(&monitor);
        let poll_sampled_at = monitor
            .load_state
            .snapshot()
            .get(stub.url.as_str())
            .and_then(|report| report.sampled_at);

        let next = tick + Duration::from_secs(2);
        monitor.apply_pushed_load(&worker, 1, &record(8, 0, 500), next);
        monitor.flush_pushed();
        let snapshot = monitor.load_state.snapshot();
        let report = snapshot.get(stub.url.as_str()).expect("published");
        AfterNextRecord {
            poll_sampled_at,
            before_poll,
            rows: report
                .loads
                .iter()
                .map(|rank| (rank.dp_rank, rank.num_running_reqs))
                .collect(),
            rank_count: report.dp_rank_count,
            overloaded: worker.is_overloaded(),
            mode: monitor.poll_mode(&stub.url, next, interval),
            cached_after_poll,
            cached: cached(&monitor),
        }
    }

    #[tokio::test]
    async fn a_quiet_rank_a_fallback_poll_omits_is_not_published_again_by_the_next_record() {
        const RANK_1_ALONE: &str = r#"{"loads":[
            {"dp_rank":1,"num_running_reqs":8,"num_waiting_reqs":0,
             "num_used_tokens":500,"max_total_num_tokens":1000}]}"#;
        let after = next_record_after_a_poll_omits_quiet_rank_0(RANK_1_ALONE, &[]).await;
        assert!(
            after.poll_sampled_at >= Some(after.before_poll),
            "no rank pushed since the tick began: the poll's report carries the poll's own instant"
        );
        assert_eq!(
            after.rows,
            vec![(1, 8)],
            "the omitted rank's old row is off the file"
        );
        assert_eq!(after.rank_count, 1, "the file counts the rows it holds");
        assert!(
            !after.overloaded,
            "no verdict from a row nobody stands behind"
        );
        assert_eq!(
            after.mode,
            PollMode::Suppressed,
            "the receipt went with the row: the stream serves the worker again"
        );
    }

    #[tokio::test]
    async fn a_short_poll_keeps_quiet_ranks_on_file_and_publishes_new_pushes() {
        const RANK_1_NO_CAPACITY: &str = r#"{"loads":[
            {"dp_rank":1,"num_running_reqs":8,"num_waiting_reqs":0,
             "num_used_tokens":0,"max_total_num_tokens":0}]}"#;
        const RANK_1_OF_FOUR: &str = r#"{"dp_rank_count":4,"loads":[
            {"dp_rank":1,"num_running_reqs":8,"num_waiting_reqs":0,
             "num_used_tokens":500,"max_total_num_tokens":1000}]}"#;
        const RANK_64_OF_65: &str = r#"{"dp_rank_count":65,"loads":[
            {"dp_rank":64,"num_running_reqs":8,"num_waiting_reqs":0,
             "num_used_tokens":500,"max_total_num_tokens":1000}]}"#;
        let both = vec![(0, 10), (1, 8)];
        for (answer, count, listed, capacity) in [
            (RANK_1_NO_CAPACITY, 2, true, false),
            (RANK_1_OF_FOUR, 4, true, true),
            (RANK_64_OF_65, 65, false, false),
        ] {
            let quiet = next_record_after_a_poll_omits_quiet_rank_0(answer, &[]).await;
            assert_eq!(quiet.rows, both, "{answer}");
            assert_eq!(quiet.rank_count, 2);
            assert_eq!(quiet.mode, PollMode::Fallback, "the quiet receipt stays");
            assert_eq!(quiet.cached_after_poll, capacity.then(|| vec![(1, 500)]));

            let fresh = fallback_poll_after_rank_0_pushed(answer).await;
            let expected = if listed { both.as_slice() } else { &both[..1] };
            assert_eq!(fresh.rows, expected, "{answer}");
            assert_eq!(fresh.rank_count, count, "keep the advertised width");
            assert_eq!(
                fresh.sampled_at,
                Some(fresh.pushed_at - PUSHED_ONE_WAY_MARGIN)
            );
            assert!(fresh.overloaded);
            assert_eq!(fresh.next_rows, both);
            assert_eq!(fresh.cached, capacity.then_some((Some(900), Some(500))));
        }
    }

    #[tokio::test]
    async fn a_fallback_poll_that_retracts_a_rank_keeps_the_receipt_of_a_rank_that_stays() {
        const RANKS_1_AND_2: &str = r#"{"dp_rank_count":2,"loads":[
            {"dp_rank":1,"num_running_reqs":8,"num_waiting_reqs":0,
             "num_used_tokens":500,"max_total_num_tokens":1000},
            {"dp_rank":2,"num_running_reqs":3,"num_waiting_reqs":0,
             "num_used_tokens":300,"max_total_num_tokens":1000}]}"#;
        let after = next_record_after_a_poll_omits_quiet_rank_0(RANKS_1_AND_2, &[2]).await;
        assert_eq!(
            after.rows,
            vec![(1, 8), (2, 3)],
            "rank 0 alone is off the file"
        );
        assert_eq!(after.rank_count, 2, "the file counts the rows it holds");
        assert_eq!(
            after.mode,
            PollMode::Fallback,
            "rank 2 is still quiet: its receipt stays and the worker stays polled"
        );
    }

    #[tokio::test]
    async fn a_fallback_polls_rollup_by_worker_changes_no_rank_on_file() {
        const ROLLUP: &str = r#"{"loads":[
            {"worker":"http://w1:8000","dp_rank":0,"num_running_reqs":1,"num_waiting_reqs":0,
             "num_used_tokens":100,"max_total_num_tokens":1000}]}"#;
        let after = next_record_after_a_poll_omits_quiet_rank_0(ROLLUP, &[]).await;
        assert_eq!(
            after.cached_after_poll, None,
            "a rollup's entries are no ranks of the worker: its entry leaves the rank cache"
        );
        assert_eq!(
            after.rows,
            vec![(0, 10), (1, 8)],
            "both ranks keep their rows"
        );
        assert_eq!(after.rank_count, 2, "both rows are counted");
        assert_eq!(
            after.mode,
            PollMode::Fallback,
            "rank 0's receipt stays, so the worker stays polled"
        );
    }

    #[tokio::test]
    async fn a_fallback_polls_row_without_token_capacity_is_no_token_count_in_the_rank_cache() {
        const RANK_2_NO_CAPACITY: &str = r#"{"loads":[
            {"dp_rank":2,"num_running_reqs":4,"num_waiting_reqs":0,
             "num_used_tokens":0,"max_total_num_tokens":0}]}"#;
        let after = next_record_after_a_poll_omits_quiet_rank_0(RANK_2_NO_CAPACITY, &[2]).await;
        assert_eq!(
            after.cached_after_poll, None,
            "an answer without token capacity feeds the rank cache nothing"
        );
        assert_eq!(
            after.rows,
            vec![(0, 10), (1, 8), (2, 4)],
            "the answer retracts no rank, and its row is rank 2's on file"
        );
        assert_eq!(
            after.cached, None,
            "the worker's next record feeds the rank cache nothing"
        );
    }

    #[tokio::test]
    async fn a_fallback_polls_answer_feeds_the_rank_cache_its_rows_with_token_capacity_alone() {
        const CAPACITY_ON_RANK_1: &str = r#"{"loads":[
            {"dp_rank":1,"num_running_reqs":0,"num_waiting_reqs":0,
             "num_used_tokens":0,"max_total_num_tokens":1000},
            {"dp_rank":2,"num_running_reqs":4,"num_waiting_reqs":0,
             "num_used_tokens":0,"max_total_num_tokens":0}]}"#;
        let after = next_record_after_a_poll_omits_quiet_rank_0(CAPACITY_ON_RANK_1, &[2]).await;
        assert_eq!(
            after.cached_after_poll,
            Some(vec![(1, 0)]),
            "the poll feeds the idle rank that carries capacity, and it alone"
        );
        assert_eq!(
            after.cached,
            Some(vec![(1, 0)]),
            "rank 1's next record writes nothing over the poll's entry"
        );
    }

    #[tokio::test]
    async fn a_pushed_record_leaves_the_rank_caches_last_entry() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let worker = gauge_worker("http://engine:8000");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        let last_entry = HashMap::from([(0, 900), (1, 500)]);
        monitor
            .worker_load_manager
            .update_dp_loads(vec![(&worker, last_entry.clone())]);

        let core_only = PushedRecord::requests(3, 0);
        let with_tokens = PushedRecord::requests(4, 0)
            .used_tokens(2048)
            .total_tokens(4096);
        for record in [&core_only, &with_tokens] {
            monitor.apply_pushed_load(&worker, 0, record, Instant::now());
            assert_eq!(
                monitor
                    .worker_load_manager
                    .dp_cached_loads
                    .read()
                    .get(worker.url())
                    .map(|laid| laid.loads.clone()),
                Some(last_entry.clone()),
                "no record writes over the last entry"
            );
        }
        monitor.flush_pushed();
        let snapshot = monitor.load_state.snapshot();
        let report = snapshot.get(worker.url()).expect("published");
        assert_eq!(
            (
                report.loads[0].num_used_tokens,
                report.loads[0].max_total_num_tokens
            ),
            (2048, 4096),
            "the report takes the record's token count"
        );
    }

    #[tokio::test]
    async fn a_failed_fetch_keeps_a_busy_report_for_scoring_at_its_original_age() {
        const WORKING: (StatusCode, &str) = (
            StatusCode::OK,
            r#"{"loads":[{"dp_rank":0,"num_running_reqs":8,"num_waiting_reqs":8}]}"#,
        );
        const IDLE: (StatusCode, &str) = (
            StatusCode::OK,
            r#"{"loads":[{"dp_rank":0,"num_running_reqs":0,"num_waiting_reqs":0}]}"#,
        );
        const NO_ROW: (StatusCode, &str) = (StatusCode::OK, r#"{"loads":[]}"#);
        const DOWN: (StatusCode, &str) = (StatusCode::INTERNAL_SERVER_ERROR, "");
        let answers = [
            WORKING, DOWN, DOWN, NO_ROW, WORKING, DOWN, IDLE, DOWN, WORKING, DOWN, WORKING, DOWN,
            WORKING, DOWN,
        ];
        let stub = spawn_backend(&[(StatusCode::NOT_FOUND, "")], &answers).await;
        let (registry, monitor) = monitor_with_readers(LoadReaders::Blind);
        let engine = || -> Arc<dyn Worker> {
            let worker = BasicWorkerBuilder::new(&stub.url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .runtime_type(RuntimeType::Generic)
                .model(ModelCard::new("a"))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker)
        };
        let worker = engine();
        let id = registry.register(Arc::clone(&worker)).unwrap();
        let key = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        let tick = || poll_group_once(&monitor, &key, Duration::from_secs(10), Instant::now());
        let reads = || {
            let snapshot = monitor.load_state.snapshot();
            let stated = |(report, at): (&WorkerLoadResponse, Instant)| {
                (report.loads[0].num_running_reqs, at)
            };
            assert_eq!(
                snapshot.get(&stub.url).is_some(),
                snapshot.report(&stub.url).is_some()
            );
            (
                snapshot.report(&stub.url).map(stated),
                snapshot.report_or_kept(&stub.url).map(stated),
            )
        };

        tick().await;
        let (own, either) = reads();
        let (_, sampled) = own.expect("the engine answered");
        assert_eq!(either, Some((8, sampled)));

        tick().await;
        assert_eq!(
            reads(),
            (None, Some((8, sampled))),
            "the report leaves the live view but keeps its sample time for scoring"
        );
        let publishes = monitor.load_state.publish_count();
        tick().await;
        assert_eq!(reads(), (None, Some((8, sampled))));
        assert_eq!(
            monitor.load_state.publish_count(),
            publishes,
            "a second failed tick publishes nothing"
        );
        tick().await;
        assert_eq!(
            reads(),
            (None, None),
            "an answer with no row ends the kept report"
        );

        tick().await;
        tick().await;
        assert_eq!(reads().1.map(|(running, _)| running), Some(8));
        tick().await;
        let (own, either) = reads();
        assert_eq!(own.map(|(running, _)| running), Some(0));
        assert_eq!(either, own, "a fresh row takes the kept report's place");
        tick().await;
        assert_eq!(
            reads(),
            (None, None),
            "a fresh row ends the kept report, and one that states no request is not kept"
        );

        tick().await;
        let mut aged = monitor
            .load_state
            .snapshot()
            .get(&stub.url)
            .expect("the engine answered")
            .clone();
        aged.sampled_at = Instant::now().checked_sub(KEPT_REPORT_LIFE);
        assert!(
            aged.sampled_at.is_some(),
            "the clock is older than the bound"
        );
        let aged = LoadOutcome::report(Arc::new(aged));
        monitor
            .load_state
            .publish(vec![(Arc::clone(&worker), aged)]);
        tick().await;
        assert_eq!(
            reads(),
            (None, None),
            "a report sampled the bound ago is not kept"
        );

        tick().await;
        let next = engine();
        assert!(registry.replace(&id, Arc::clone(&next)));
        tick().await;
        assert_eq!(
            reads(),
            (None, None),
            "a replacement keeps nothing of the worker it took the URL from"
        );

        tick().await;
        tick().await;
        assert!(reads().1.is_some(), "the replacement's own report is kept");
        registry.remove(&id);
        monitor.evict_worker_loads(&next);
        monitor.flush_pending_evictions();
        assert_eq!(reads(), (None, None), "a kept report ends with its worker");
    }

    #[test]
    fn native_loads_probe_url_uses_http_base_url_when_sni_override_set() {
        let plain: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("https://10.0.0.5:8443")
                .model(ModelCard::new("llama"))
                .build(),
        );
        assert_eq!(
            NativeLoadsPath::Engine.probe_url(&plain),
            "https://10.0.0.5:8443/v1/loads?include=core,disagg,queues,memory"
        );
        assert_eq!(
            NativeLoadsPath::Gateway.probe_url(&plain),
            "https://10.0.0.5:8443/loads?model=llama"
        );

        let sni_pinned: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("https://10.0.0.5:8443")
                .http_request_base_url("https://vllm.ml.svc:8443/prefix/?token=v#local")
                .model(ModelCard::new("llama"))
                .build(),
        );
        assert_eq!(sni_pinned.base_url(), "https://10.0.0.5:8443");
        assert_eq!(
            NativeLoadsPath::Engine.probe_url(&sni_pinned),
            "https://vllm.ml.svc:8443/prefix/v1/loads?token=v&include=core,disagg,queues,memory"
        );
        assert_eq!(
            NativeLoadsPath::Gateway.probe_url(&sni_pinned),
            "https://vllm.ml.svc:8443/prefix/loads?token=v&model=llama"
        );
    }

    fn reg_worker(
        registry: &Arc<WorkerRegistry>,
        url: &str,
        cfg: impl FnOnce(BasicWorkerBuilder) -> BasicWorkerBuilder,
    ) -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> =
            Arc::new(cfg(BasicWorkerBuilder::new(url).model(ModelCard::new("m"))).build());
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).unwrap();
        w
    }

    fn dp_poll(dp_rank_count: i32, ranks: &[i32], max_tokens: i32) -> WorkerLoadResponse {
        WorkerLoadResponse {
            dp_rank_count,
            loads: ranks
                .iter()
                .map(|&dp_rank| SchedulerLoadSnapshot {
                    dp_rank,
                    max_total_num_tokens: max_tokens,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }
    }

    fn push_snap(
        monitor: &Arc<WorkerMonitor>,
        w: &Arc<dyn Worker>,
        ranks: &[i32],
        rec: &PushedRecord,
        at: Instant,
    ) -> WorkerLoadResponse {
        for &r in ranks {
            monitor.apply_pushed_load(w, r, rec, at);
        }
        monitor.flush_pushed();
        monitor
            .load_state
            .snapshot()
            .get(w.url())
            .expect("pushed")
            .clone()
    }

    fn shape(r: &WorkerLoadResponse) -> (usize, i32, bool) {
        (r.loads.len(), r.dp_rank_count, r.lists_every_rank())
    }

    #[tokio::test]
    async fn declared_and_vllm_multi_frontend_dp_rank_widths() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let (t0, idle) = (Instant::now(), PushedRecord::requests(0, 0));
        let dp4 = || HashMap::from([("dp_size".to_string(), "4".to_string())]);

        let grouped = reg_worker(&reg, "grpc://grouped.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .discovered_labels(dp4())
        });
        assert_eq!(
            shape(&push_snap(&mon, &grouped, &[0], &idle, t0)),
            (1, 4, false)
        );
        assert_eq!(
            shape(&push_snap(&mon, &grouped, &[1, 2, 3], &idle, t0)),
            (4, 4, true)
        );

        for (url, ranks) in [
            ("grpc://vllm-a.invalid:50051", [0, 1]),
            ("grpc://vllm-b.invalid:50051", [2, 3]),
        ] {
            let fe = reg_worker(&reg, url, |b| {
                b.connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .discovered_labels(dp4())
            });
            assert_eq!(
                shape(&push_snap(&mon, &fe, &ranks, &idle, t0)),
                (2, 2, true),
                "{url}"
            );
        }
        let fe_b_stamped = reg_worker(&reg, "grpc://vllm-b-stamped.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .discovered_labels(dp4())
        });
        let stamped_two = crate::common_proto::EngineLoad {
            running_requests: 1,
            dp_rank_count: Some(2),
            ..Default::default()
        };
        mon.apply_pushed_load(&fe_b_stamped, 2, &stamped_two, t0);
        mon.flush_pushed();
        assert_eq!(
            shape(
                mon.load_state
                    .snapshot()
                    .get(fe_b_stamped.url())
                    .expect("first rank on stamped multi-frontend vLLM")
            ),
            (1, 2, false),
            "first global rank 2 advertising dp_rank_count=2 stays 1/2"
        );
        mon.apply_pushed_load(&fe_b_stamped, 3, &stamped_two, t0);
        mon.flush_pushed();
        assert_eq!(
            shape(
                mon.load_state
                    .snapshot()
                    .get(fe_b_stamped.url())
                    .expect("both ranks on stamped multi-frontend vLLM")
            ),
            (2, 2, true),
            "global ranks [2, 3] advertising dp_rank_count=2 must publish 2/2, not 2/4"
        );

        let v4 = reg_worker(&reg, "grpc://vllm-4.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .zmq_engine_group(4)
        });
        let _ = push_snap(&mon, &v4, &[0], &idle, t0);
        let _ = mon.apply_polled_load(v4.url(), &dp_poll(1, &[0], 0), t0);
        assert_eq!(shape(&push_snap(&mon, &v4, &[1], &idle, t0)), (2, 4, false));
        let mut eng = vec![(Arc::clone(&v4), Some(dp_poll(1, &[0], 1000)))];
        let _ = mon.reconcile_engine(&mut eng, t0 + Duration::from_secs(1));
        assert_eq!(shape(eng[0].1.as_ref().unwrap()), (1, 4, false));

        let http = reg_worker(&reg, "http://sglang-m.invalid:8000", |b| {
            b.connection_mode(ConnectionMode::Http)
                .discovered_labels(dp4())
        });
        let scraped = scrape::single_rank(SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            token_usage: 0.25,
            ..Default::default()
        });
        let mut m_eng = vec![(http, Some(scraped))];
        let _ = mon.reconcile_engine(&mut m_eng, t0 + Duration::from_secs(1));
        assert_eq!(shape(m_eng[0].1.as_ref().unwrap()), (1, 1, true));
    }

    #[tokio::test]
    async fn polled_rank_width_seeds_and_persists_across_full_partial_and_empty_polls() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let (t0, idle) = (Instant::now(), PushedRecord::requests(0, 0));
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let cases = [
            (
                "grpc://push-full.invalid:50051",
                false,
                vec![dp_poll(4, &[0, 1, 2, 3], 0)],
            ),
            (
                "grpc://poll-full.invalid:50051",
                true,
                vec![dp_poll(4, &[0, 1, 2, 3], 1000), dp_poll(4, &[0], 1000)],
            ),
            (
                "grpc://poll-part.invalid:50051",
                true,
                vec![dp_poll(4, &[0], 1000)],
            ),
            (
                "grpc://push-part.invalid:50051",
                false,
                vec![dp_poll(4, &[0], 1000)],
            ),
            (
                "grpc://poll-emp.invalid:50051",
                true,
                vec![dp_poll(4, &[], 0)],
            ),
        ];
        for (url, pre_push, polls) in cases {
            let w = reg_worker(&reg, url, vllm);
            if !pre_push {
                let _ = push_snap(&mon, &w, &[0], &idle, t0);
            }
            for (i, p) in polls.iter().enumerate() {
                let _ = mon.apply_polled_load(w.url(), p, t0 + Duration::from_secs(i as u64));
            }
            let (next_r, rows) = if pre_push { (0, 1) } else { (1, 2) };
            assert_eq!(
                shape(&push_snap(
                    &mon,
                    &w,
                    &[next_r],
                    &idle,
                    t0 + Duration::from_secs(5)
                )),
                (rows, 4, false),
                "{url}"
            );
            assert_eq!(
                shape(&push_snap(
                    &mon,
                    &w,
                    &[0, 1, 2, 3],
                    &idle,
                    t0 + Duration::from_secs(6)
                )),
                (4, 4, true),
                "{url}"
            );
        }

        let fb = reg_worker(&reg, "grpc://vllm-fb.invalid:50051", vllm);
        let _ = push_snap(&mon, &fb, &[0, 1, 2, 3], &idle, t0);
        let one_of_four = dp_poll(4, &[0], 1000);
        let mut eng = vec![(Arc::clone(&fb), Some(one_of_four.clone()))];
        let _ = mon.reconcile_engine(&mut eng, t0 + Duration::from_secs(10));
        assert_eq!(shape(eng[0].1.as_ref().unwrap()), (1, 4, false));
        let _ = mon.apply_polled_load(fb.url(), &one_of_four, t0 + Duration::from_secs(11));
        assert_eq!(
            shape(&push_snap(
                &mon,
                &fb,
                &[0],
                &idle,
                t0 + Duration::from_secs(12)
            )),
            (4, 4, true)
        );

        let emp = reg_worker(&reg, "grpc://vllm-emp.invalid:50051", vllm);
        let _ = push_snap(&mon, &emp, &[0, 1], &PushedRecord::requests(2, 1), t0);
        let empty_four = dp_poll(4, &[], 0);
        assert_eq!(
            WorkerMonitor::scoped_native_load(NativeLoadsPath::Engine, empty_four.clone(), None)
                .dp_rank_count,
            4
        );
        let mut scoped = Vec::new();
        WorkerMonitor::scope_to_members(&mut scoped, std::slice::from_ref(&emp), empty_four);
        let ans = scoped.pop().flatten().expect("scoped");
        assert_eq!((ans.loads.len(), ans.dp_rank_count), (0, 4));
        let _ = mon.reconcile_engine(
            &mut [(Arc::clone(&emp), Some(ans))],
            t0 + Duration::from_secs(10),
        );
        assert!(mon.has_receipt(emp.url(), 0) && mon.has_receipt(emp.url(), 1));
        assert_eq!(
            shape(&push_snap(
                &mon,
                &emp,
                &[0],
                &idle,
                t0 + Duration::from_secs(11)
            )),
            (2, 4, false)
        );
    }

    #[tokio::test]
    async fn profiled_complete_poll_shrinks_learned_width_while_zero_capacity_preserves_it() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let (t0, idle) = (Instant::now(), PushedRecord::requests(0, 0));
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let shrink_cases = [
            (
                "grpc://sh-ap.invalid:50051",
                true,
                dp_poll(2, &[0, 1], 1000),
                Some(dp_poll(2, &[0], 1000)),
                dp_poll(1, &[0], 1000),
            ),
            (
                "grpc://sh-pp.invalid:50051",
                false,
                dp_poll(2, &[0, 1], 1000),
                None,
                dp_poll(1, &[0], 1000),
            ),
        ];
        for (url, active, seed, inc, shrunk) in shrink_cases {
            let w = reg_worker(&reg, url, vllm);
            if active {
                let _ = push_snap(&mon, &w, &[0, 1], &idle, t0);
            }
            let _ = mon.apply_polled_load(w.url(), &seed, t0 + Duration::from_secs(1));
            if let Some(inc) = inc {
                let _ = mon.apply_polled_load(w.url(), &inc, t0 + Duration::from_secs(2));
                assert_eq!(
                    shape(&push_snap(
                        &mon,
                        &w,
                        &[0],
                        &idle,
                        t0 + Duration::from_secs(2)
                    )),
                    (2, 2, true),
                    "{url} incomplete poll preserves width"
                );
            }
            let _ = mon.apply_polled_load(w.url(), &shrunk, t0 + Duration::from_secs(3));
            assert_eq!(
                shape(&push_snap(
                    &mon,
                    &w,
                    &[0],
                    &idle,
                    t0 + Duration::from_secs(4)
                )),
                (1, 1, true),
                "{url} profiled complete poll shrinks width"
            );
        }

        let pre_zcap = reg_worker(&reg, "grpc://zcap-pre.invalid:50051", vllm);
        let _ = mon.apply_polled_load(pre_zcap.url(), &dp_poll(4, &[], 0), t0);
        let mut pre_eng = vec![(Arc::clone(&pre_zcap), Some(dp_poll(1, &[0], 0)))];
        let _ = mon.reconcile_engine(&mut pre_eng, t0 + Duration::from_secs(1));
        assert_eq!(
            shape(pre_eng[0].1.as_ref().unwrap()),
            (1, 4, false),
            "emitted pre-push zero-capacity 1/1 gRPC poll stays floored to width 4"
        );
        assert_eq!(
            shape(&push_snap(
                &mon,
                &pre_zcap,
                &[0, 1],
                &idle,
                t0 + Duration::from_secs(2)
            )),
            (2, 4, false),
            "pre-push zero-capacity 1/1 gRPC poll must not shrink seeded width 4"
        );

        let active_zcap = reg_worker(&reg, "grpc://zcap-active.invalid:50051", vllm);
        let _ = push_snap(&mon, &active_zcap, &[0, 1, 2, 3], &idle, t0);
        let mut active_eng = vec![(Arc::clone(&active_zcap), Some(dp_poll(1, &[0], 0)))];
        let _ = mon.reconcile_engine(&mut active_eng, t0 + Duration::from_secs(1));
        assert_eq!(
            shape(active_eng[0].1.as_ref().unwrap()),
            (1, 4, false),
            "emitted active zero-capacity 1/1 gRPC poll stays floored to width 4"
        );
        assert_eq!(
            shape(&push_snap(
                &mon,
                &active_zcap,
                &[0],
                &idle,
                t0 + Duration::from_secs(2)
            )),
            (4, 4, true),
            "active zero-capacity 1/1 gRPC poll must not shrink width or retract pushed ranks"
        );

        let sgl = reg_worker(&reg, "grpc://sgl-zcap.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .zmq_engine_group(4)
        });
        let _ = push_snap(&mon, &sgl, &[0, 1], &idle, t0);
        let mut eng = vec![(Arc::clone(&sgl), Some(dp_poll(1, &[1], 0)))];
        let _ = mon.reconcile_engine(&mut eng, t0 + Duration::from_secs(1));
        assert_eq!(shape(eng[0].1.as_ref().unwrap()), (1, 4, false));
        assert!(mon.has_receipt(sgl.url(), 0));
        assert_eq!(
            shape(&push_snap(
                &mon,
                &sgl,
                &[1],
                &idle,
                t0 + Duration::from_secs(2)
            )),
            (2, 4, false)
        );

        let width_rec = |n| crate::common_proto::EngineLoad {
            running_requests: 1,
            dp_rank_count: Some(n),
            ..Default::default()
        };
        let single_zcap = reg_worker(&reg, "grpc://pushed-single-zcap.invalid:50051", vllm);
        mon.apply_pushed_load(&single_zcap, 0, &width_rec(4), t0);
        mon.flush_pushed();
        let mut single_eng = vec![(Arc::clone(&single_zcap), Some(dp_poll(1, &[0], 0)))];
        let _ = mon.reconcile_engine(&mut single_eng, t0 + Duration::from_secs(1));
        assert_eq!(
            shape(single_eng[0].1.as_ref().unwrap()),
            (1, 4, false),
            "zero-capacity 1/1 poll must preserve rank 0's pushed width 4"
        );
        assert_eq!(
            shape(&push_snap(
                &mon,
                &single_zcap,
                &[0],
                &idle,
                t0 + Duration::from_secs(2)
            )),
            (1, 4, false),
            "subsequent push after zero-capacity 1/1 poll must retain pushed width 4"
        );

        let pushed_4to2 = reg_worker(&reg, "grpc://pushed-4to2.invalid:50051", vllm);
        for (rank, n) in [(0, 4), (3, 0), (0, 2)] {
            mon.apply_pushed_load(&pushed_4to2, rank, &width_rec(n), t0);
        }
        mon.flush_pushed();
        let _ = mon.apply_polled_load(
            pushed_4to2.url(),
            &dp_poll(2, &[0, 1], 1000),
            t0 + Duration::from_secs(1),
        );
        assert_eq!(
            shape(&push_snap(
                &mon,
                &pushed_4to2,
                &[0],
                &idle,
                t0 + Duration::from_secs(2)
            )),
            (1, 2, false),
            "complete poll dropping rank 3 removes its width-4 floor"
        );

        let pushed_2to1 = reg_worker(&reg, "grpc://pushed-2to1.invalid:50051", vllm);
        mon.apply_pushed_load(&pushed_2to1, 0, &width_rec(2), t0);
        mon.flush_pushed();
        let _ = mon.apply_polled_load(
            pushed_2to1.url(),
            &dp_poll(1, &[0], 1000),
            t0 + Duration::from_secs(1),
        );
        assert_eq!(
            shape(&push_snap(
                &mon,
                &pushed_2to1,
                &[0],
                &idle,
                t0 + Duration::from_secs(2)
            )),
            (1, 1, true),
            "complete poll confirming 1 rank clears rank 0's pushed width 2"
        );

        let merged_ph = reg_worker(&reg, "grpc://merged-placeholder.invalid:50051", vllm);
        mon.apply_pushed_load(&merged_ph, 0, &width_rec(2), t0);
        mon.flush_pushed();
        mon.apply_pushed_load(&merged_ph, 3, &width_rec(0), t0 + Duration::from_secs(1));
        let mut merged_ph_eng = vec![(Arc::clone(&merged_ph), Some(dp_poll(2, &[0, 1], 0)))];
        let _ = mon.reconcile_engine(&mut merged_ph_eng, t0 + Duration::from_secs(1));
        let merged_ph_out = merged_ph_eng[0].1.as_ref().unwrap();
        assert_eq!(
            shape(merged_ph_out),
            (3, 4, false),
            "merged poll carrying a Some(0) placeholder must stay partial (3/4)"
        );

        let verified_zcap = reg_worker(&reg, "grpc://verified-zcap-ph.invalid:50051", vllm);
        mon.apply_pushed_load(&verified_zcap, 0, &width_rec(0), t0);
        mon.apply_pushed_load(&verified_zcap, 1, &width_rec(2), t0);
        mon.flush_pushed();
        let mut verified_zcap_eng =
            vec![(Arc::clone(&verified_zcap), Some(dp_poll(2, &[0, 1], 0)))];
        let _ = mon.reconcile_engine(&mut verified_zcap_eng, t0 + Duration::from_secs(1));
        let verified_zcap_out = verified_zcap_eng[0].1.as_ref().unwrap();
        assert_eq!(
            shape(verified_zcap_out),
            (2, 2, true),
            "verified zero-capacity [0, 1] poll clears superseded placeholder flag"
        );
        assert_eq!(
            verified_zcap_out.verified_dp_rank_count(),
            Some(2),
            "verified zero-capacity [0, 1] poll remains verified after clearing placeholder"
        );

        let omitted_ph = reg_worker(&reg, "grpc://omitted-ph-verified.invalid:50051", vllm);
        mon.apply_pushed_load(&omitted_ph, 3, &width_rec(0), t0);
        mon.flush_pushed();
        let mut omitted_ph_eng = vec![(Arc::clone(&omitted_ph), Some(dp_poll(2, &[0, 1], 0)))];
        let _ = mon.reconcile_engine(&mut omitted_ph_eng, t0 + Duration::from_secs(1));
        let omitted_ph_out = omitted_ph_eng[0].1.as_ref().unwrap();
        assert_eq!(
            shape(omitted_ph_out),
            (2, 2, true),
            "omitted flushed placeholder rank 3 must not inflate verified [0, 1] poll"
        );
        assert_eq!(
            omitted_ph_out.verified_dp_rank_count(),
            Some(2),
            "omitted flushed placeholder rank 3 must preserve poll verification"
        );

        let still_ph = reg_worker(&reg, "grpc://complete-unverified-ph.invalid:50051", vllm);
        mon.apply_pushed_load(&still_ph, 0, &width_rec(2), t0);
        mon.apply_pushed_load(&still_ph, 1, &width_rec(0), t0);
        mon.flush_pushed();
        let mut unverified_poll = WorkerLoadResponse {
            dp_rank_count_unverified: true,
            ..dp_poll(2, &[0, 1], 1000)
        };
        unverified_poll.loads[1].is_placeholder = true;
        let mut still_ph_eng = vec![(Arc::clone(&still_ph), Some(unverified_poll))];
        let _ = mon.reconcile_engine(&mut still_ph_eng, t0 + Duration::from_secs(1));
        assert_eq!(
            shape(still_ph_eng[0].1.as_ref().unwrap()),
            (2, 3, false),
            "unverified complete poll must keep rank 1's placeholder flag"
        );
        assert_eq!(
            shape(&push_snap(
                &mon,
                &still_ph,
                &[0],
                &idle,
                t0 + Duration::from_secs(2)
            )),
            (2, 3, false),
            "subsequent rank 0 push must remain partial while rank 1 is still a placeholder"
        );

        let unverified_omitted =
            reg_worker(&reg, "grpc://unverified-omitted-ph.invalid:50051", vllm);
        mon.apply_pushed_load(&unverified_omitted, 1, &width_rec(0), t0);
        mon.flush_pushed();
        let legacy_1of1 = WorkerLoadResponse {
            dp_rank_count_unverified: true,
            ..dp_poll(1, &[0], 0)
        };
        let mut unverified_omitted_eng = vec![(Arc::clone(&unverified_omitted), Some(legacy_1of1))];
        let _ = mon.reconcile_engine(&mut unverified_omitted_eng, t0 + Duration::from_secs(1));
        assert_eq!(
            shape(unverified_omitted_eng[0].1.as_ref().unwrap()),
            (1, 2, false),
            "unverified zero-capacity 1/1 poll omitting retained rank 1 must stay 1/2"
        );

        let mixed_ph = reg_worker(&reg, "grpc://mixed-snapshot-ph.invalid:50051", vllm);
        mon.apply_pushed_load(&mixed_ph, 0, &width_rec(0), t0);
        mon.apply_pushed_load(&mixed_ph, 1, &width_rec(0), t0);
        mon.flush_pushed();
        let mut mixed_poll = WorkerLoadResponse {
            dp_rank_count_unverified: true,
            ..dp_poll(2, &[0, 1], 1000)
        };
        mixed_poll.loads[0].is_placeholder = true;
        mixed_poll.loads[1].num_running_reqs = 3;
        let mut mixed_eng = vec![(Arc::clone(&mixed_ph), Some(mixed_poll))];
        let _ = mon.reconcile_engine(&mut mixed_eng, t0 + Duration::from_secs(1));
        assert_eq!(
            shape(mixed_eng[0].1.as_ref().unwrap()),
            (2, 3, false),
            "mixed poll with unreported rank 0 must remain unverified partial (2/3)"
        );
        mon.apply_pushed_load(&mixed_ph, 0, &width_rec(2), t0 + Duration::from_secs(2));
        mon.flush_pushed();
        let mixed_after = mon
            .load_state
            .snapshot()
            .get(mixed_ph.url())
            .expect("published mixed push after rank 0 reports")
            .clone();
        assert_eq!(
            shape(&mixed_after),
            (2, 2, true),
            "rank 1's real poll activity cleared its placeholder so rank 0's Some(2) push publishes 2/2"
        );
        assert_eq!(
            mixed_after.verified_dp_rank_count(),
            None,
            "unverified poll row on rank 1 must keep the 2/2 file unverified"
        );
        mon.apply_pushed_load(&mixed_ph, 1, &width_rec(2), t0 + Duration::from_secs(3));
        mon.flush_pushed();
        let mixed_verified = mon
            .load_state
            .snapshot()
            .get(mixed_ph.url())
            .expect("published mixed push after rank 1 reports")
            .clone();
        assert_eq!(mixed_verified.verified_dp_rank_count(), Some(2));
    }

    #[tokio::test]
    async fn same_rank_push_preserves_verified_poll_membership() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let w = reg_worker(&reg, "grpc://same-rank.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
        });
        let asked = Instant::now();
        let record = |width| crate::common_proto::EngineLoad {
            dp_rank_count: Some(width),
            ..Default::default()
        };
        mon.apply_pushed_load(&w, 3, &record(0), asked - Duration::from_secs(1));
        mon.flush_pushed();
        mon.apply_pushed_load(&w, 0, &record(2), asked + Duration::from_millis(1));
        let mut engine = [(w, Some(dp_poll(2, &[0, 1], 0)))];
        mon.reconcile_engine(&mut engine, asked);
        let load = engine[0].1.as_ref().unwrap();
        assert_eq!(shape(load), (2, 2, true));
        assert_eq!(load.verified_dp_rank_count(), None);
    }

    #[tokio::test]
    async fn alternating_fallback_polls_retain_the_union_until_a_complete_poll() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let w = reg_worker(&reg, "grpc://alternating.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
        });
        let at = Instant::now();
        let placeholder = crate::common_proto::EngineLoad {
            dp_rank_count: Some(0),
            ..Default::default()
        };
        mon.apply_pushed_load(&w, 1, &placeholder, at);
        mon.flush_pushed();
        for rank in [0, 1] {
            let mut poll = dp_poll(1, &[rank], 0);
            poll.dp_rank_count_unverified = true;
            poll.loads[0].num_running_reqs = 1;
            let mut engine = [(Arc::clone(&w), Some(poll))];
            mon.reconcile_engine(&mut engine, at + Duration::from_secs(1));
            assert_eq!(
                shape(engine[0].1.as_ref().unwrap()),
                (1, 2, false),
                "rank {rank}"
            );
        }
        let mut engine = [(w, Some(dp_poll(1, &[1], 1000)))];
        mon.reconcile_engine(&mut engine, at + Duration::from_secs(2));
        assert_eq!(shape(engine[0].1.as_ref().unwrap()), (1, 1, true));
    }

    #[tokio::test]
    async fn idle_snapshot_fields_preserve_unverified_resident_totals() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let w = reg_worker(&reg, "grpc://idle-snapshot.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
        });
        let mut poll = dp_poll(2, &[0, 1], 1024);
        poll.dp_rank_count_unverified = true;
        for (row, resident) in poll.loads.iter_mut().zip([512, 0]) {
            row.active_token_usage = Some(0.0);
            row.num_resident_tokens = Some(resident);
        }
        let mut engine = [(w, Some(poll))];
        mon.reconcile_engine(&mut engine, Instant::now());
        let report = engine[0].1.as_ref().unwrap();
        assert_eq!(report.total_resident_tokens(), Some(512));
        assert_eq!(report.verified_dp_rank_count(), None);
    }

    #[tokio::test]
    async fn legacy_idle_rows_keep_their_count_without_verifying_the_poll() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        for pushed in [false, true] {
            let w = reg_worker(
                &reg,
                &format!("grpc://legacy-{pushed}.invalid:50051"),
                |b| {
                    b.connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::Sglang)
                },
            );
            let mut poll = if pushed {
                push_snap(&mon, &w, &[0], &PushedRecord::requests(1, 0), at);
                dp_poll(2, &[0, 1], 1024)
            } else {
                dp_poll(1, &[0], 1024)
            };
            poll.dp_rank_count_unverified = true;
            let mut engine = [(w, Some(poll))];
            mon.reconcile_engine(&mut engine, at + Duration::from_secs(1));
            let report = engine[0].1.as_ref().unwrap();
            assert!(report.lists_every_rank());
            assert_eq!(report.verified_dp_rank_count(), None);
        }
    }

    #[tokio::test]
    async fn fallback_rank_ids_survive_poll_only_rows_and_the_first_push() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        for first_push in [0, 1, 2] {
            let w = reg_worker(
                &reg,
                &format!("grpc://swap-{first_push}.invalid:50051"),
                |b| b.connection_mode(ConnectionMode::Grpc),
            );
            for (step, ranks) in [[0, 1], [1, 2]].into_iter().enumerate() {
                if step == first_push {
                    push_snap(&mon, &w, &[1], &PushedRecord::requests(1, 0), at);
                }
                let mut poll = dp_poll(2, &ranks, 0);
                poll.dp_rank_count_unverified = true;
                for row in &mut poll.loads {
                    row.num_running_reqs = 1;
                }
                let mut engine = [(Arc::clone(&w), Some(poll))];
                mon.reconcile_engine(&mut engine, at + Duration::from_secs(1));
                let expected = if step == 0 {
                    (2, 2, true)
                } else {
                    (2, 3, false)
                };
                assert_eq!(
                    shape(engine[0].1.as_ref().unwrap()),
                    expected,
                    "push at {first_push}"
                );
            }
        }
    }

    #[tokio::test]
    async fn remap_pushes_require_a_confirming_poll_despite_fresh_receipts() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        for (case, old_width) in [None, Some(0), Some(2)].into_iter().enumerate() {
            let w = reg_worker(
                &reg,
                &format!("grpc://poll-first-{case}.invalid:50051"),
                |b| {
                    b.connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::Vllm)
                },
            );
            if let Some(width) = old_width {
                let old = crate::common_proto::EngineLoad {
                    dp_rank_count: Some(width),
                    ..Default::default()
                };
                for rank in [2, 3] {
                    mon.apply_pushed_load(&w, rank, &old, at);
                }
                mon.flush_pushed();
            } else {
                mon.apply_polled_load(w.url(), &dp_poll(2, &[2, 3], 0), at);
            }
            let record = crate::common_proto::EngineLoad {
                dp_rank_count: Some(2),
                ..Default::default()
            };
            for rank in [0, 1] {
                mon.apply_pushed_load(&w, rank, &record, at);
            }
            mon.flush_pushed();
            let mode =
                || mon.poll_mode_for(&w, at + Duration::from_secs(2), Duration::from_secs(10));
            assert_eq!(mode(), PollMode::Fallback);
            let mut engine = [(Arc::clone(&w), Some(dp_poll(2, &[0, 1], 0)))];
            mon.reconcile_engine(&mut engine, at + Duration::from_secs(1));
            assert_eq!(shape(engine[0].1.as_ref().unwrap()), (2, 2, true));
            assert_eq!(mode(), PollMode::Suppressed);
            assert!(!mon.has_receipt(w.url(), 2));
            assert!(!mon.has_receipt(w.url(), 3));
        }
    }

    #[tokio::test]
    async fn remap_narrow_poll_keeps_retained_ids_in_the_next_fallback() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        let w = reg_worker(&reg, "grpc://narrow.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        });
        let record = crate::common_proto::EngineLoad {
            dp_rank_count: Some(2),
            ..Default::default()
        };
        for rank in [0, 1] {
            mon.apply_pushed_load(&w, rank, &record, at);
        }
        mon.flush_pushed();
        let mut engine = [(Arc::clone(&w), Some(dp_poll(1, &[1], 0)))];
        mon.reconcile_engine(&mut engine, at + Duration::from_secs(1));
        assert_eq!(shape(engine[0].1.as_ref().unwrap()), (1, 2, false));
        let mut fallback = dp_poll(2, &[1, 2], 0);
        fallback.dp_rank_count_unverified = true;
        for row in &mut fallback.loads {
            row.num_running_reqs = 1;
        }
        let mut engine = [(w, Some(fallback))];
        mon.reconcile_engine(&mut engine, at + Duration::from_secs(2));
        assert_eq!(shape(engine[0].1.as_ref().unwrap()), (2, 3, false));
    }

    #[tokio::test]
    async fn remap_clears_only_departed_rank_gauges() {
        let rendered = render_with_recorder(|| {
            let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
            let at = Instant::now();
            let w = reg_worker(&reg, "grpc://gauges.invalid:50051", |b| {
                b.connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
            });
            push_snap(&mon, &w, &[2, 3], &PushedRecord::requests(7, 0), at);
            let mut poll = dp_poll(2, &[1, 2], 0);
            poll.loads[1].num_running_reqs = 7;
            let run = mon.polls.lock().run;
            assert!(mon.publish_polled(
                run,
                w.model_id(),
                std::slice::from_ref(&w),
                vec![PollAnswer::new(
                    at + Duration::from_secs(1),
                    0,
                    None,
                    vec![(Arc::clone(&w), Some(poll))],
                )],
            ));
        });
        for (rank, value) in [(1, " 0"), (2, " 7"), (3, " -1")] {
            let label = format!(r#"dp_rank="{rank}""#);
            assert!(
                rendered
                    .lines()
                    .any(|line| line.starts_with("smg_engine_running_requests{")
                        && line.contains("gauges.invalid")
                        && line.contains(&label)
                        && line.ends_with(value)),
                "{rendered}"
            );
        }
    }

    #[tokio::test]
    async fn verified_membership_resets_only_the_fallback_union() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        let w = reg_worker(&reg, "grpc://reconnected.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        });
        let record = crate::common_proto::EngineLoad {
            dp_rank_count: Some(2),
            ..Default::default()
        };
        for rank in [2, 3] {
            mon.apply_pushed_load(&w, rank, &record, at);
        }
        mon.flush_pushed();
        let mut partial = dp_poll(2, &[0], 0);
        partial.dp_rank_count_unverified = true;
        let mut engine = [(Arc::clone(&w), Some(partial))];
        mon.reconcile_engine(&mut engine, at + Duration::from_secs(1));
        assert_eq!(shape(engine[0].1.as_ref().unwrap()), (1, 3, false));
        let mut verified = [(Arc::clone(&w), Some(dp_poll(2, &[0, 1], 0)))];
        mon.reconcile_engine(&mut verified, at + Duration::from_secs(2));
        assert_eq!(
            verified[0].1.as_ref().unwrap().verified_dp_rank_count(),
            Some(2)
        );
        let mut fallback = dp_poll(2, &[0, 1], 0);
        fallback.dp_rank_count_unverified = true;
        for row in &mut fallback.loads {
            row.num_running_reqs = 1;
        }
        let mut engine = [(Arc::clone(&w), Some(fallback))];
        mon.reconcile_engine(&mut engine, at + Duration::from_secs(3));
        assert_eq!(shape(engine[0].1.as_ref().unwrap()), (2, 2, true));
        let idle = PushedRecord::requests(0, 0);
        let snap = push_snap(&mon, &w, &[0], &idle, at + Duration::from_secs(4));
        assert_eq!(shape(&snap), (1, 2, false));
        let snap = push_snap(&mon, &w, &[1], &idle, at + Duration::from_secs(5));
        assert_eq!(shape(&snap), (2, 2, true));
    }

    #[tokio::test]
    async fn unverified_idle_poll_only_rank_keeps_a_mixed_poll_partial() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        for pushed in [true, false] {
            let w = reg_worker(&reg, &format!("grpc://mixed-{pushed}.invalid:50051"), |b| {
                b.connection_mode(ConnectionMode::Grpc)
            });
            if pushed {
                let placeholder = crate::common_proto::EngineLoad {
                    dp_rank_count: Some(0),
                    ..Default::default()
                };
                mon.apply_pushed_load(&w, 0, &placeholder, at);
                mon.flush_pushed();
            }
            let mut poll = dp_poll(2, &[0, 1], 1000);
            poll.dp_rank_count_unverified = true;
            poll.loads[0].num_running_reqs = 3;
            poll.loads[1].is_placeholder = true;
            let mut engine = [(Arc::clone(&w), Some(poll))];
            mon.reconcile_engine(&mut engine, at + Duration::from_secs(1));
            assert_eq!(shape(engine[0].1.as_ref().unwrap()), (2, 3, false));
            let mut verified = [(w, Some(dp_poll(2, &[0, 1], 1000)))];
            mon.reconcile_engine(&mut verified, at + Duration::from_secs(2));
            assert_eq!(shape(verified[0].1.as_ref().unwrap()), (2, 2, true));
        }
    }

    #[tokio::test]
    async fn first_push_after_stream_timeline_enable_reconciles_local_baseline() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let grpc = |b: BasicWorkerBuilder| b.connection_mode(ConnectionMode::Grpc);
        let busy = PushedRecord::requests(10, 0);

        let early = reg_worker(&reg, "grpc://push-early.invalid:50051", grpc);
        let before_enable = Instant::now();
        early.enable_load_timeline();
        let _ = push_snap(&mon, &early, &[0], &busy, before_enable);
        assert_eq!(
            mon.load_state
                .snapshot()
                .report_for_worker(&early)
                .map(|r| r.2),
            Some(None)
        );

        let later = reg_worker(&reg, "grpc://push-later.invalid:50051", grpc);
        later.enable_load_timeline();
        tokio::time::sleep(PUSHED_ONE_WAY_MARGIN + Duration::from_millis(10)).await;
        let _ = push_snap(&mon, &later, &[0], &busy, Instant::now());
        assert_eq!(
            mon.load_state
                .snapshot()
                .report_for_worker(&later)
                .map(|r| r.2),
            Some(Some(0))
        );
    }

    #[tokio::test]
    async fn empty_poll_overload_verdict_exclusion_respects_writer_and_concurrent_pushes() {
        let ov_worker = |reg: &Arc<WorkerRegistry>, url: &str| {
            reg_worker(reg, url, |b| {
                b.worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .overload(OverloadUpdate {
                        waiting_requests: Some(8),
                        token_usage: None,
                    })
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
            })
        };
        let (reg, mon) = monitor_with_readers(LoadReaders::Blind);
        let (t0, hot, idle) = (
            Instant::now(),
            PushedRecord::requests(1, 8),
            PushedRecord::requests(0, 0),
        );
        let empty_two = dp_poll(2, &[], 0);

        let w = ov_worker(&reg, "grpc://vllm-ov.invalid:50051");
        let _ = push_snap(&mon, &w, &[0], &hot, t0);
        assert!(w.is_overloaded());
        mon.reconcile_engine(
            &mut [(Arc::clone(&w), Some(empty_two.clone()))],
            t0 + Duration::from_secs(1),
        );
        assert!(!w.is_overloaded());
        assert_eq!(
            shape(&mon.pushed_reports.lock()[w.url()].report),
            (1, 2, false)
        );
        let republished = push_snap(&mon, &w, &[1], &idle, t0 + Duration::from_secs(2));
        assert_eq!(shape(&republished), (2, 2, true));
        let excluded: Vec<_> = republished
            .loads
            .iter()
            .map(|row| (row.dp_rank, row.verdict_excluded))
            .collect();
        assert_eq!(
            excluded,
            [(0, true), (1, false)],
            "idle sibling republishes the omitted rank out of verdicts"
        );
        assert!(
            !w.is_overloaded(),
            "idle sibling must not resurrect stale pre-poll veto"
        );
        mon.load_state
            .publish(vec![(Arc::clone(&w), LoadOutcome::Failed)]);
        assert!(
            mon.load_snapshot().report_or_kept(w.url()).is_none(),
            "failed poll must not keep an excluded busy rank for scoring"
        );
        mon.apply_pushed_load(&w, 0, &hot, t0 + Duration::from_secs(3));
        assert!(w.is_overloaded(), "fresh rank 0 restores veto");

        let w_race = ov_worker(&reg, "grpc://vllm-race.invalid:50051");
        let poll_at = t0 + Duration::from_secs(5);
        mon.apply_pushed_load(&w_race, 0, &hot, poll_at + Duration::from_millis(50));
        mon.reconcile_engine(
            &mut [(Arc::clone(&w_race), Some(empty_two.clone()))],
            poll_at,
        );
        mon.apply_pushed_load(&w_race, 1, &idle, poll_at + Duration::from_millis(100));
        assert!(
            w_race.is_overloaded(),
            "rank pushing during empty poll stays in verdict"
        );

        struct Writer(Arc<WorkerRegistry>);
        impl OverloadWriter for Writer {
            fn version(&self) -> Option<(u64, u64)> {
                Some((1, 1))
            }
            fn write(&self, w: &Arc<dyn Worker>, ov: bool, _: (u64, u64)) -> bool {
                self.0.set_worker_overloaded(w, ov)
            }
        }
        impl LoadConsumer for Writer {
            fn needs_loads(&self) -> bool {
                false
            }
            fn reconcile_in_flight(&self, _: &dyn Worker) {}
            fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
                Some(self)
            }
        }
        let w_reg = Arc::new(WorkerRegistry::new());
        let w_mon = Arc::new(WorkerMonitor::new(
            Arc::clone(&w_reg),
            Arc::new(Writer(Arc::clone(&w_reg))),
            1,
            false,
            false,
        ));
        let w_gc = ov_worker(&w_reg, "grpc://gc-ov.invalid:50051");
        w_mon.apply_pushed_load(&w_gc, 0, &hot, t0);
        w_mon.reconcile_poll(
            &mut [(Arc::clone(&w_gc), Some(empty_two))],
            t0 + Duration::from_secs(1),
            Some((1, 1)),
        );
        assert!(
            w_gc.is_overloaded(),
            "empty poll writes no verdict on OverloadWriter host"
        );
        w_mon.apply_pushed_load(&w_gc, 1, &idle, t0 + Duration::from_secs(2));
        assert!(
            w_gc.is_overloaded(),
            "idle sibling must not clear active OverloadWriter veto"
        );
    }

    #[tokio::test]
    async fn ranks_above_max_keep_advertised_denominator_across_poll_and_push() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Blind);
        let (t0, idle) = (Instant::now(), PushedRecord::requests(0, 0));
        let ranks_64: Vec<i32> = (0..64).collect();

        let vllm = reg_worker(&reg, "grpc://vllm-65.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        });
        mon.reconcile_engine(&mut [(Arc::clone(&vllm), Some(dp_poll(65, &[], 0)))], t0);
        assert_eq!(
            shape(&push_snap(
                &mon,
                &vllm,
                &ranks_64,
                &idle,
                t0 + Duration::from_millis(10)
            )),
            (64, 65, false)
        );

        let mut answer = host_answer(65);
        for row in &mut answer.loads {
            row.max_total_num_tokens = 1000;
        }
        let conn = SourceConnector::keeping(Some(answer));
        let polled_w = hosted_worker("http://engine-65.invalid:8000", &conn, None);
        let polled = engine_fetch(vec![polled_w], &DashMap::new())
            .await
            .pop()
            .flatten()
            .unwrap();
        assert_eq!(shape(&polled), (64, 65, false));

        let sgl = reg_worker(&reg, "grpc://sgl-65.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .zmq_engine_group(65)
        });
        assert_eq!(
            shape(&push_snap(
                &mon,
                &sgl,
                &ranks_64,
                &idle,
                t0 + Duration::from_millis(10)
            )),
            (64, 65, false)
        );
    }

    #[tokio::test]
    async fn complete_pushed_grpc_rank_sets_clear_dp_rank_count_unverified() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        let grpc = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
        };
        let pushed_record = |width| crate::common_proto::EngineLoad {
            running_requests: 1,
            dp_rank_count: Some(width),
            ..Default::default()
        };
        let push_ranks =
            |w: &Arc<dyn Worker>, ranks: &[i32], rec: &crate::common_proto::EngineLoad, t| {
                for &rank in ranks {
                    mon.apply_pushed_load(w, rank, rec, t);
                }
                mon.flush_pushed();
                mon.load_state.snapshot().get(w.url()).unwrap().clone()
            };

        let single = reg_worker(&reg, "grpc://verified-single.invalid:50051", grpc);
        let single_pub = push_ranks(&single, &[0], &pushed_record(1), at);
        assert_eq!(single_pub.verified_dp_rank_count(), Some(1));
        assert!(!single_pub.dp_rank_count_unverified);
        assert_eq!(
            mon.poll_mode_for(
                &single,
                at + Duration::from_secs(1),
                Duration::from_secs(10)
            ),
            PollMode::Suppressed
        );

        let dual = reg_worker(&reg, "grpc://verified-dual.invalid:50051", grpc);
        let dual_pub = push_ranks(&dual, &[0, 1], &pushed_record(2), at);
        assert_eq!(dual_pub.verified_dp_rank_count(), Some(2));
        assert!(!dual_pub.dp_rank_count_unverified);

        let global = reg_worker(&reg, "grpc://verified-global.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        });
        let global_pub = push_ranks(&global, &[2, 3], &pushed_record(2), at);
        assert_eq!(global_pub.verified_dp_rank_count(), Some(2));
        assert!(!global_pub.dp_rank_count_unverified);

        let pinned = reg_worker(&reg, "grpc://verified-pinned.invalid:50051", |b| {
            grpc(b).dp_config(0, 2)
        });
        let pinned_pub = push_ranks(&pinned, &[0], &pushed_record(2), at);
        assert_eq!(pinned_pub.verified_dp_rank_count(), Some(1));
        assert!(!pinned_pub.dp_rank_count_unverified);

        let replaced = reg_worker(&reg, "grpc://verified-poll-replaced.invalid:50051", grpc);
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &replaced,
                rank,
                &pushed_record(2),
                at + Duration::from_millis(5),
            );
        }
        let mut eng = [(Arc::clone(&replaced), Some(dp_poll(2, &[0, 1], 1000)))];
        mon.reconcile_engine(&mut eng, at);
        let out = eng[0].1.as_ref().unwrap();
        assert_eq!(out.verified_dp_rank_count(), Some(2));
        assert!(!out.dp_rank_count_unverified);

        let quiet_sibling = reg_worker(&reg, "grpc://verified-quiet-sibling.invalid:50051", grpc);
        let _ = push_ranks(&quiet_sibling, &[0, 1], &pushed_record(2), at);
        let mut eng = [(Arc::clone(&quiet_sibling), Some(dp_poll(2, &[0, 1], 1000)))];
        mon.reconcile_engine(&mut eng, at + Duration::from_secs(1));
        let after = push_ranks(
            &quiet_sibling,
            &[0],
            &pushed_record(2),
            at + Duration::from_secs(2),
        );
        assert_eq!(after.verified_dp_rank_count(), Some(2));
        assert!(!after.dp_rank_count_unverified);
    }

    #[tokio::test]
    async fn pushed_pinned_dp_decode_ranks_publish_decode_slots() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        let grpc = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
        };
        let decode_ranks: Vec<Arc<dyn Worker>> = (0..4)
            .map(|rank| {
                reg_worker(&reg, "grpc://verified-pinned-decode.invalid:50051", |b| {
                    grpc(b).worker_type(WorkerType::Decode).dp_config(rank, 4)
                })
            })
            .collect();
        let active_usages = [0.65, 0.03, 0.25, 0.0];
        for (rank, (worker, &active)) in decode_ranks.iter().zip(&active_usages).enumerate() {
            let record = crate::common_proto::EngineLoad {
                running_requests: if active > 0.0 { 3 } else { 0 },
                max_total_num_tokens: Some(128_000),
                token_usage: 0.9,
                active_token_usage: Some(active),
                dp_rank_count: Some(4),
                ..Default::default()
            };
            mon.apply_pushed_load(worker, rank as i32, &record, at);
        }
        mon.flush_pushed();
        let snapshot = mon.load_state.snapshot();
        assert!(snapshot.all_decodes_measured());
        for (worker, expected) in decode_ranks.iter().zip([83_200, 3_840, 32_000, 0]) {
            let (_, _, slot) = snapshot.decode_report(worker.as_ref()).unwrap();
            let idx = (slot.expect("pushed pinned decode rank measured").get() - 1) as usize;
            assert_eq!(
                snapshot.decode_pages()[idx / 256][idx % 256].active_tokens(),
                expected
            );
        }
    }

    #[tokio::test]
    async fn incomplete_placeholder_unstated_and_mixed_pushed_sets_stay_unverified() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        let grpc = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
        };
        let pushed_record = |width| crate::common_proto::EngineLoad {
            running_requests: 1,
            dp_rank_count: width,
            ..Default::default()
        };
        let push_ranks =
            |w: &Arc<dyn Worker>, ranks: &[i32], rec: &crate::common_proto::EngineLoad, t| {
                for &rank in ranks {
                    mon.apply_pushed_load(w, rank, rec, t);
                }
                mon.flush_pushed();
                mon.load_state.snapshot().get(w.url()).unwrap().clone()
            };

        let partial = reg_worker(&reg, "grpc://unverified-partial.invalid:50051", grpc);
        let partial_pub = push_ranks(&partial, &[0], &pushed_record(Some(2)), at);
        assert!(partial_pub.dp_rank_count_unverified);
        assert_eq!(partial_pub.verified_dp_rank_count(), None);

        let legacy = reg_worker(&reg, "grpc://unverified-legacy.invalid:50051", grpc);
        let legacy_pub = push_ranks(&legacy, &[0], &pushed_record(None), at);
        assert!(legacy_pub.dp_rank_count_unverified);
        assert_eq!(legacy_pub.verified_dp_rank_count(), None);

        let placeholder = reg_worker(&reg, "grpc://unverified-placeholder.invalid:50051", grpc);
        mon.apply_pushed_load(&placeholder, 0, &pushed_record(Some(2)), at);
        mon.apply_pushed_load(&placeholder, 1, &pushed_record(Some(0)), at);
        mon.flush_pushed();
        let ph_pub = mon
            .load_state
            .snapshot()
            .get(placeholder.url())
            .unwrap()
            .clone();
        assert!(ph_pub.dp_rank_count_unverified);
        assert_eq!(ph_pub.verified_dp_rank_count(), None);

        let pinned_ph = reg_worker(&reg, "grpc://unverified-pinned-ph.invalid:50051", |b| {
            grpc(b).dp_config(0, 2)
        });
        let pinned_ph_pub = push_ranks(&pinned_ph, &[0], &pushed_record(Some(0)), at);
        assert!(pinned_ph_pub.dp_rank_count_unverified);
        assert_eq!(pinned_ph_pub.verified_dp_rank_count(), None);

        let pinned_legacy =
            reg_worker(&reg, "grpc://unverified-pinned-legacy.invalid:50051", |b| {
                grpc(b).dp_config(0, 2)
            });
        let pinned_legacy_pub = push_ranks(&pinned_legacy, &[0], &pushed_record(None), at);
        assert!(pinned_legacy_pub.dp_rank_count_unverified);
        assert_eq!(pinned_legacy_pub.verified_dp_rank_count(), None);

        let mixed_width = reg_worker(&reg, "grpc://unverified-mixed-width.invalid:50051", grpc);
        mon.apply_pushed_load(&mixed_width, 0, &pushed_record(Some(2)), at);
        mon.apply_pushed_load(&mixed_width, 1, &pushed_record(None), at);
        mon.flush_pushed();
        let mixed_pub = mon
            .load_state
            .snapshot()
            .get(mixed_width.url())
            .unwrap()
            .clone();
        assert!(mixed_pub.dp_rank_count_unverified);
        assert_eq!(mixed_pub.verified_dp_rank_count(), None);

        let remapped = reg_worker(&reg, "grpc://unverified-remapped.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        });
        let _ = push_ranks(&remapped, &[2, 3], &pushed_record(Some(2)), at);
        let remapped_pub = push_ranks(
            &remapped,
            &[0, 1],
            &pushed_record(Some(2)),
            at + Duration::from_secs(1),
        );
        assert_eq!(remapped_pub.loads.len(), 4);
        assert!(remapped_pub.dp_rank_count_unverified);
        assert_eq!(remapped_pub.verified_dp_rank_count(), None);

        let declared4 = reg_worker(&reg, "grpc://unverified-declared4.invalid:50051", |b| {
            grpc(b).zmq_engine_group(4)
        });
        let declared4_pub = push_ranks(&declared4, &[0, 1], &pushed_record(Some(2)), at);
        assert!(declared4_pub.dp_rank_count_unverified);
        assert_eq!(declared4_pub.verified_dp_rank_count(), None);

        let toggle = reg_worker(&reg, "grpc://unverified-toggle.invalid:50051", grpc);
        let _ = push_ranks(&toggle, &[0, 1], &pushed_record(Some(2)), at);
        let ph = push_ranks(
            &toggle,
            &[1],
            &pushed_record(Some(0)),
            at + Duration::from_secs(1),
        );
        assert!(ph.dp_rank_count_unverified);
        assert_eq!(ph.verified_dp_rank_count(), None);
        let unstated = push_ranks(
            &toggle,
            &[1],
            &pushed_record(None),
            at + Duration::from_secs(2),
        );
        assert!(unstated.dp_rank_count_unverified);
        assert_eq!(unstated.verified_dp_rank_count(), None);
        let recovered = push_ranks(
            &toggle,
            &[1],
            &pushed_record(Some(2)),
            at + Duration::from_secs(3),
        );
        assert!(!recovered.dp_rank_count_unverified);
        assert_eq!(recovered.verified_dp_rank_count(), Some(2));

        let omitted = reg_worker(&reg, "grpc://unverified-omitted.invalid:50051", grpc);
        let _ = push_ranks(&omitted, &[0, 1], &pushed_record(Some(2)), at);
        let mut eng = [(Arc::clone(&omitted), Some(dp_poll(1, &[0], 0)))];
        mon.reconcile_engine(&mut eng, at + Duration::from_secs(1));
        let stale = push_ranks(
            &omitted,
            &[0],
            &pushed_record(Some(2)),
            at + Duration::from_secs(2),
        );
        assert!(stale.dp_rank_count_unverified);
        assert_eq!(stale.verified_dp_rank_count(), None);
        let refreshed = push_ranks(
            &omitted,
            &[1],
            &pushed_record(Some(2)),
            at + Duration::from_secs(3),
        );
        assert!(!refreshed.dp_rank_count_unverified);
        assert_eq!(refreshed.verified_dp_rank_count(), Some(2));
    }

    #[tokio::test]
    async fn empty_poll_on_overload_writer_clears_pushed_verification() {
        struct Writer(Arc<WorkerRegistry>);
        impl OverloadWriter for Writer {
            fn version(&self) -> Option<(u64, u64)> {
                Some((1, 1))
            }
            fn write(&self, w: &Arc<dyn Worker>, ov: bool, _: (u64, u64)) -> bool {
                self.0.set_worker_overloaded(w, ov)
            }
        }
        impl LoadConsumer for Writer {
            fn needs_loads(&self) -> bool {
                false
            }
            fn reconcile_in_flight(&self, _: &dyn Worker) {}
            fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
                Some(self)
            }
        }

        let reg = Arc::new(WorkerRegistry::new());
        let mon = Arc::new(WorkerMonitor::new(
            Arc::clone(&reg),
            Arc::new(Writer(Arc::clone(&reg))),
            1,
            false,
            false,
        ));
        let w = reg_worker(&reg, "grpc://writer-empty-poll.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .overload(OverloadUpdate {
                    waiting_requests: Some(2),
                    token_usage: None,
                })
        });
        let t0 = Instant::now();
        let hot = crate::common_proto::EngineLoad {
            waiting_requests: 5,
            dp_rank_count: Some(2),
            ..Default::default()
        };
        let idle = crate::common_proto::EngineLoad {
            dp_rank_count: Some(2),
            ..Default::default()
        };

        mon.apply_pushed_load(&w, 0, &hot, t0);
        mon.apply_pushed_load(&w, 1, &idle, t0);
        mon.flush_pushed();
        assert_eq!(
            mon.load_state
                .snapshot()
                .get(w.url())
                .unwrap()
                .verified_dp_rank_count(),
            Some(2)
        );
        assert!(w.is_overloaded());

        mon.reconcile_poll(
            &mut [(Arc::clone(&w), Some(dp_poll(2, &[], 0)))],
            t0 + Duration::from_secs(1),
            Some((1, 1)),
        );
        assert!(w.is_overloaded());

        mon.apply_pushed_load(&w, 0, &hot, t0 + Duration::from_secs(2));
        mon.flush_pushed();
        let after_rank0 = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(after_rank0.verified_dp_rank_count(), None);
        assert!(after_rank0.dp_rank_count_unverified);

        mon.apply_pushed_load(&w, 1, &idle, t0 + Duration::from_secs(3));
        mon.flush_pushed();
        let after_both = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(after_both.verified_dp_rank_count(), Some(2));
        assert!(!after_both.dp_rank_count_unverified);
    }

    #[tokio::test]
    async fn reconciled_poll_matching_verified_file_propagates_verification() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        let grpc = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
        };
        let pushed_record = |width| crate::common_proto::EngineLoad {
            running_requests: 1,
            dp_rank_count: Some(width),
            ..Default::default()
        };

        let mixed = reg_worker(&reg, "grpc://verified-mixed-poll.invalid:50051", grpc);
        for rank in [0, 1] {
            mon.apply_pushed_load(&mixed, rank, &pushed_record(2), at);
        }
        mon.flush_pushed();
        let asked = at + Duration::from_secs(1);
        mon.apply_pushed_load(
            &mixed,
            0,
            &pushed_record(2),
            asked + Duration::from_millis(5),
        );
        let mut eng = [(Arc::clone(&mixed), Some(dp_poll(2, &[0, 1], 1000)))];
        mon.reconcile_engine(&mut eng, asked);
        let out = eng[0].1.as_ref().unwrap();
        assert_eq!(out.verified_dp_rank_count(), Some(2));
        assert!(!out.dp_rank_count_unverified);

        let pinned = reg_worker(&reg, "grpc://verified-pinned-empty.invalid:50051", |b| {
            grpc(b).dp_config(0, 2)
        });
        mon.apply_pushed_load(
            &pinned,
            0,
            &pushed_record(2),
            asked + Duration::from_millis(5),
        );
        let mut eng = [(Arc::clone(&pinned), Some(WorkerLoadResponse::default()))];
        mon.reconcile_engine(&mut eng, asked);
        let out = eng[0].1.as_ref().unwrap();
        assert_eq!(out.verified_dp_rank_count(), Some(1));
        assert!(!out.dp_rank_count_unverified);

        let unstated = reg_worker(&reg, "grpc://unverified-poll-replaced.invalid:50051", grpc);
        let legacy = crate::common_proto::EngineLoad {
            running_requests: 1,
            dp_rank_count: None,
            ..Default::default()
        };
        for rank in [0, 1] {
            mon.apply_pushed_load(&unstated, rank, &legacy, asked + Duration::from_millis(5));
        }
        let mut eng = [(Arc::clone(&unstated), Some(dp_poll(2, &[0, 1], 1000)))];
        mon.reconcile_engine(&mut eng, asked);
        let out = eng[0].1.as_ref().unwrap();
        assert_eq!(shape(out), (2, 2, true));
        assert!(out.dp_rank_count_unverified);
        assert_eq!(out.verified_dp_rank_count(), None);

        let mixed_unverified = reg_worker(&reg, "grpc://unverified-mixed-poll.invalid:50051", grpc);
        for rank in [0, 1] {
            mon.apply_pushed_load(&mixed_unverified, rank, &pushed_record(2), at);
        }
        mon.flush_pushed();
        mon.apply_pushed_load(
            &mixed_unverified,
            0,
            &pushed_record(2),
            asked + Duration::from_millis(5),
        );
        let unverified_poll = WorkerLoadResponse {
            dp_rank_count_unverified: true,
            ..dp_poll(2, &[0, 1], 1000)
        };
        let mut eng = [(Arc::clone(&mixed_unverified), Some(unverified_poll))];
        mon.reconcile_engine(&mut eng, asked);
        let out = eng[0].1.as_ref().unwrap();
        assert!(out.dp_rank_count_unverified);
        assert_eq!(out.verified_dp_rank_count(), None);
    }

    #[tokio::test]
    async fn verified_poll_restores_quiet_rank_after_partial_poll() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let grpc = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
        };
        let pushed_record = |width| crate::common_proto::EngineLoad {
            running_requests: 1,
            dp_rank_count: Some(width),
            ..Default::default()
        };

        let listed = reg_worker(&reg, "grpc://partial-poll-listed.invalid:50051", grpc);
        for rank in [0, 1] {
            mon.apply_pushed_load(&listed, rank, &pushed_record(2), t0);
        }
        mon.flush_pushed();
        let mut partial = [(Arc::clone(&listed), Some(dp_poll(2, &[1], 1000)))];
        mon.reconcile_engine(&mut partial, t0 + Duration::from_secs(1));
        mon.apply_pushed_load(
            &listed,
            0,
            &pushed_record(2),
            t0 + Duration::from_millis(1500),
        );
        mon.flush_pushed();
        assert_eq!(
            mon.load_state
                .snapshot()
                .get(listed.url())
                .unwrap()
                .verified_dp_rank_count(),
            None
        );

        let asked2 = t0 + Duration::from_secs(2);
        mon.apply_pushed_load(
            &listed,
            0,
            &pushed_record(2),
            asked2 + Duration::from_millis(5),
        );
        let mut verified = [(Arc::clone(&listed), Some(dp_poll(2, &[0, 1], 1000)))];
        mon.reconcile_engine(&mut verified, asked2);
        let merged = verified[0].1.as_ref().unwrap();
        assert!(!merged.dp_rank_count_unverified);
        assert_eq!(merged.verified_dp_rank_count(), Some(2));

        mon.apply_pushed_load(&listed, 0, &pushed_record(2), t0 + Duration::from_secs(3));
        mon.flush_pushed();
        let later = mon.load_state.snapshot().get(listed.url()).unwrap().clone();
        assert!(!later.dp_rank_count_unverified);
        assert_eq!(later.verified_dp_rank_count(), Some(2));

        let omitted = reg_worker(&reg, "grpc://partial-poll-omitted.invalid:50051", grpc);
        for rank in [0, 1] {
            mon.apply_pushed_load(&omitted, rank, &pushed_record(2), t0);
        }
        mon.flush_pushed();
        let mut partial = [(Arc::clone(&omitted), Some(dp_poll(2, &[0], 1000)))];
        mon.reconcile_engine(&mut partial, t0 + Duration::from_secs(1));
        mon.apply_pushed_load(
            &omitted,
            0,
            &pushed_record(2),
            t0 + Duration::from_millis(1500),
        );
        mon.flush_pushed();
        assert_eq!(
            mon.load_state
                .snapshot()
                .get(omitted.url())
                .unwrap()
                .verified_dp_rank_count(),
            None
        );

        mon.apply_pushed_load(
            &omitted,
            0,
            &pushed_record(2),
            asked2 + Duration::from_millis(5),
        );
        let mut verified = [(Arc::clone(&omitted), Some(dp_poll(2, &[0, 1], 1000)))];
        mon.reconcile_engine(&mut verified, asked2);
        let merged = verified[0].1.as_ref().unwrap();
        assert!(!merged.dp_rank_count_unverified);
        assert_eq!(merged.verified_dp_rank_count(), Some(2));

        let reconnected = reg_worker(&reg, "grpc://partial-then-reconnect.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        });
        for rank in [2, 3] {
            mon.apply_pushed_load(&reconnected, rank, &pushed_record(2), t0);
        }
        mon.flush_pushed();
        let mut partial = [(Arc::clone(&reconnected), Some(dp_poll(2, &[3], 1000)))];
        mon.reconcile_engine(&mut partial, t0 + Duration::from_secs(1));
        mon.reset_pushed_verification(&reconnected);
        mon.apply_pushed_load(
            &reconnected,
            2,
            &pushed_record(2),
            t0 + Duration::from_secs(2),
        );
        let mut pre = [(Arc::clone(&reconnected), Some(dp_poll(2, &[2, 3], 1000)))];
        mon.reconcile_engine(&mut pre, t0 + Duration::from_millis(1500));
        let merged = pre[0].1.as_ref().unwrap();
        assert!(merged.dp_rank_count_unverified);
        assert_eq!(merged.verified_dp_rank_count(), None);
    }

    #[tokio::test]
    async fn pre_reconnect_poll_cannot_certify_partial_remapped_rank_set() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };
        let pushed_record = |width| crate::common_proto::EngineLoad {
            running_requests: 1,
            dp_rank_count: Some(width),
            ..Default::default()
        };

        let w1 = reg_worker(&reg, "grpc://pre-reconnect-after-push.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w1, rank, &pushed_record(2), t0);
        }
        mon.flush_pushed();
        assert_eq!(
            mon.load_state
                .snapshot()
                .get(w1.url())
                .unwrap()
                .verified_dp_rank_count(),
            Some(2)
        );

        let asked = t0 + Duration::from_secs(1);
        mon.reset_pushed_verification(&w1);
        mon.apply_pushed_load(&w1, 2, &pushed_record(2), t0 + Duration::from_secs(2));
        let mut eng = [(Arc::clone(&w1), Some(dp_poll(2, &[2, 3], 1000)))];
        mon.reconcile_engine(&mut eng, asked);
        let merged = eng[0].1.as_ref().unwrap();
        assert!(
            merged.dp_rank_count_unverified,
            "pre-reconnect [2,3] poll must not certify rank 2 from [1,2] with departed rank 3"
        );
        assert_eq!(merged.verified_dp_rank_count(), None);

        mon.apply_pushed_load(&w1, 2, &pushed_record(2), t0 + Duration::from_secs(3));
        mon.flush_pushed();
        let later = mon.load_state.snapshot().get(w1.url()).unwrap().clone();
        assert!(later.dp_rank_count_unverified);
        assert_eq!(later.verified_dp_rank_count(), None);

        for rank in [1, 2] {
            mon.apply_pushed_load(&w1, rank, &pushed_record(2), t0 + Duration::from_secs(4));
        }
        let mut post = [(Arc::clone(&w1), Some(dp_poll(2, &[1, 2], 1000)))];
        mon.reconcile_engine(&mut post, t0 + Duration::from_secs(5));
        for rank in [1, 2] {
            mon.apply_pushed_load(&w1, rank, &pushed_record(2), t0 + Duration::from_secs(6));
        }
        mon.flush_pushed();
        let recovered = mon.load_state.snapshot().get(w1.url()).unwrap().clone();
        assert!(!recovered.dp_rank_count_unverified);
        assert_eq!(recovered.verified_dp_rank_count(), Some(2));

        let w2 = reg_worker(&reg, "grpc://pre-reconnect-before-push.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w2, rank, &pushed_record(2), t0);
        }
        mon.flush_pushed();
        mon.reset_pushed_verification(&w2);
        let mut pre = [(Arc::clone(&w2), Some(dp_poll(2, &[2, 3], 1000)))];
        mon.reconcile_engine(&mut pre, asked);
        mon.apply_pushed_load(&w2, 2, &pushed_record(2), t0 + Duration::from_secs(2));
        mon.flush_pushed();
        let after = mon.load_state.snapshot().get(w2.url()).unwrap().clone();
        assert!(after.dp_rank_count_unverified);
        assert_eq!(after.verified_dp_rank_count(), None);
    }

    fn masked_record(
        running: u32,
        max_running: u32,
        width: Option<u32>,
        mask: Option<u64>,
    ) -> crate::common_proto::EngineLoad {
        crate::common_proto::EngineLoad {
            running_requests: running,
            max_running_requests: max_running,
            dp_rank_count: width,
            dp_rank_mask: mask,
            ..Default::default()
        }
    }

    fn polled_with_load(
        dp_rank_count: i32,
        ranks: &[i32],
        running: i32,
        max_running: i32,
        capacity: i32,
    ) -> WorkerLoadResponse {
        let mut poll = dp_poll(dp_rank_count, ranks, capacity);
        for row in &mut poll.loads {
            row.num_running_reqs = running;
            row.max_running_requests = max_running;
        }
        poll
    }

    fn publish_poll_under(
        mon: &Arc<WorkerMonitor>,
        w: &Arc<dyn Worker>,
        mut poll: WorkerLoadResponse,
        asked: Instant,
        version: Option<(u64, u64)>,
    ) -> Option<WorkerLoadResponse> {
        poll.sampled_at = Some(asked);
        for row in &mut poll.loads {
            row.sampled_at = Some(asked);
        }
        let (run, started) = {
            let order = mon.polls.lock();
            (order.run, order.retired)
        };
        assert!(mon.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(w),
            vec![PollAnswer::new(
                asked,
                started,
                version,
                vec![(Arc::clone(w), Some(poll))],
            )],
        ));
        mon.load_state.snapshot().get(w.url()).cloned()
    }

    fn rank_ids_of(r: &WorkerLoadResponse) -> Vec<i32> {
        r.loads.iter().map(|row| row.dp_rank).collect()
    }

    #[tokio::test]
    async fn dp_rank_mask_disjoint_and_overlapping_remap_reconciles_without_union() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let bulk = reg_worker(&reg, "grpc://mask-bulk.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(
                &bulk,
                rank,
                &masked_record(40, 64, Some(2), Some(0b1100)),
                t0,
            );
        }
        mon.flush_pushed();
        assert_eq!(bulk.max_running_requests(), Some(128));
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &bulk,
                rank,
                &masked_record(40, 64, Some(2), Some(0b0011)),
                t0 + Duration::from_secs(1),
            );
        }
        mon.flush_pushed();
        let after = mon.load_state.snapshot().get(bulk.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&after), [0, 1]);
        assert_eq!(shape(&after), (2, 2, true));
        assert_eq!(after.total_running_reqs(), 80);
        assert_eq!(bulk.max_running_requests(), Some(128));
        assert_eq!(after.verified_dp_rank_count(), Some(2));
        assert_eq!(
            mon.poll_mode_for(&bulk, t0 + Duration::from_secs(2), Duration::from_secs(10)),
            PollMode::Suppressed
        );
        assert!(!mon.has_receipt(bulk.url(), 2));
        assert!(!mon.has_receipt(bulk.url(), 3));
        assert!(mon.has_receipt(bulk.url(), 0) && mon.has_receipt(bulk.url(), 1));

        let staged = reg_worker(&reg, "grpc://mask-staged.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(
                &staged,
                rank,
                &masked_record(40, 64, Some(2), Some(0b1100)),
                t0,
            );
        }
        mon.flush_pushed();
        mon.apply_pushed_load(
            &staged,
            0,
            &masked_record(30, 48, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        let half = mon.load_state.snapshot().get(staged.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&half), [0]);
        assert_eq!(shape(&half), (1, 2, false));
        assert_eq!(half.total_running_reqs(), 30);
        assert_eq!(staged.max_running_requests(), Some(128));
        mon.apply_pushed_load(
            &staged,
            1,
            &masked_record(30, 48, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(2),
        );
        mon.flush_pushed();
        let whole = mon.load_state.snapshot().get(staged.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&whole), [0, 1]);
        assert_eq!(shape(&whole), (2, 2, true));
        assert_eq!(whole.total_running_reqs(), 60);
        assert_eq!(whole.verified_dp_rank_count(), Some(2));
        assert_eq!(staged.max_running_requests(), Some(96));

        for (url, first, second) in [
            ("grpc://mask-overlap-new-first.invalid:50051", 1, 2),
            ("grpc://mask-overlap-shared-first.invalid:50051", 2, 1),
        ] {
            let w = reg_worker(&reg, url, vllm);
            for rank in [2, 3] {
                mon.apply_pushed_load(&w, rank, &masked_record(40, 64, Some(2), Some(0b1100)), t0);
            }
            mon.flush_pushed();
            mon.apply_pushed_load(
                &w,
                first,
                &masked_record(30, 48, Some(2), Some(0b0110)),
                t0 + Duration::from_secs(1),
            );
            mon.flush_pushed();
            let mid = mon.load_state.snapshot().get(w.url()).unwrap().clone();
            assert_eq!(rank_ids_of(&mid), [first], "{url}");
            assert_eq!(shape(&mid), (1, 2, false), "{url}");
            assert_eq!(mid.total_running_reqs(), 30, "{url}");
            assert_eq!(w.max_running_requests(), Some(128), "{url}");
            assert!(!mon.has_receipt(w.url(), 3), "{url}");
            mon.apply_pushed_load(
                &w,
                second,
                &masked_record(30, 48, Some(2), Some(0b0110)),
                t0 + Duration::from_secs(2),
            );
            mon.flush_pushed();
            let done = mon.load_state.snapshot().get(w.url()).unwrap().clone();
            assert_eq!(rank_ids_of(&done), [1, 2], "{url}");
            assert_eq!(shape(&done), (2, 2, true), "{url}");
            assert_eq!(done.total_running_reqs(), 60, "{url}");
            assert_eq!(done.verified_dp_rank_count(), Some(2), "{url}");
            assert_eq!(w.max_running_requests(), Some(96), "{url}");
            assert!(
                mon.has_receipt(w.url(), 1) && mon.has_receipt(w.url(), 2),
                "{url}"
            );
        }

        let shrink = reg_worker(&reg, "grpc://mask-shrink.invalid:50051", vllm);
        let listed_four = polled_with_load(4, &[0, 1, 2, 3], 10, 64, 1000);
        let _ = publish_poll_under(&mon, &shrink, listed_four, t0, None);
        for rank in [0, 1, 2, 3] {
            mon.apply_pushed_load(
                &shrink,
                rank,
                &masked_record(10, 64, Some(4), Some(0b1111)),
                t0,
            );
        }
        mon.flush_pushed();
        assert_eq!(shrink.max_running_requests(), Some(256));
        mon.apply_pushed_load(
            &shrink,
            0,
            &masked_record(20, 48, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        let shrink_half = mon.load_state.snapshot().get(shrink.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&shrink_half), [0]);
        assert_eq!(shape(&shrink_half), (1, 2, false));
        assert_eq!(shrink.max_running_requests(), Some(256));
        mon.apply_pushed_load(
            &shrink,
            1,
            &masked_record(20, 48, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(2),
        );
        mon.flush_pushed();
        let shrink_done = mon.load_state.snapshot().get(shrink.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&shrink_done), [0, 1]);
        assert_eq!(shape(&shrink_done), (2, 2, true));
        assert_eq!(shrink_done.verified_dp_rank_count(), Some(2));
        assert_eq!(shrink.max_running_requests(), Some(96));

        let shrink_ph = reg_worker(&reg, "grpc://mask-shrink-ph.invalid:50051", vllm);
        let mut wide_full = masked_record(10, 64, Some(4), Some(0b1111));
        wide_full.max_total_num_tokens = Some(10_000);
        for rank in [0, 1, 2, 3] {
            mon.apply_pushed_load(&shrink_ph, rank, &wide_full, t0);
        }
        mon.flush_pushed();
        assert_eq!(shrink_ph.max_running_requests(), Some(256));
        mon.apply_pushed_load(
            &shrink_ph,
            2,
            &masked_record(0, 0, Some(0), Some(0b1100)),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        let after_ph = mon
            .load_state
            .snapshot()
            .get(shrink_ph.url())
            .unwrap()
            .clone();
        assert_eq!(rank_ids_of(&after_ph), [2]);
        assert_eq!(shape(&after_ph), (1, 2, false));
        assert_eq!(after_ph.loads[0].max_total_num_tokens, 0);
        assert_eq!(shrink_ph.max_running_requests(), Some(256));
        mon.apply_pushed_load(
            &shrink_ph,
            3,
            &masked_record(20, 48, Some(2), Some(0b1100)),
            t0 + Duration::from_secs(2),
        );
        mon.flush_pushed();
        let half_ph = mon
            .load_state
            .snapshot()
            .get(shrink_ph.url())
            .unwrap()
            .clone();
        assert_eq!(rank_ids_of(&half_ph), [2, 3]);
        assert_eq!(shape(&half_ph), (2, 3, false));
        assert_eq!(shrink_ph.max_running_requests(), Some(256));
        mon.apply_pushed_load(
            &shrink_ph,
            2,
            &masked_record(20, 48, Some(2), Some(0b1100)),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        let done_ph = mon
            .load_state
            .snapshot()
            .get(shrink_ph.url())
            .unwrap()
            .clone();
        assert_eq!(rank_ids_of(&done_ph), [2, 3]);
        assert_eq!(shape(&done_ph), (2, 2, true));
        assert_eq!(done_ph.verified_dp_rank_count(), Some(2));
        assert_eq!(shrink_ph.max_running_requests(), Some(96));

        let mut declared4_spec = WorkerSpec::new("grpc://mask-declared4.invalid:50051");
        declared4_spec.connection_mode = ConnectionMode::Grpc;
        declared4_spec.runtime_type = RuntimeType::Vllm;
        declared4_spec.dp_size = Some(4);
        let declared4: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::from_spec(declared4_spec).build());
        declared4.set_status(WorkerStatus::Ready);
        reg.register(Arc::clone(&declared4)).unwrap();
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &declared4,
                rank,
                &masked_record(10, 48, Some(2), Some(0b0011)),
                t0,
            );
        }
        mon.flush_pushed();
        let d4 = mon
            .load_state
            .snapshot()
            .get(declared4.url())
            .unwrap()
            .clone();
        assert_eq!(shape(&d4), (2, 4, false));
    }

    #[tokio::test]
    async fn dp_rank_mask_placeholder_first_remap_reconciles_without_union() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        for (url, old_mask, ph_mask) in [
            (
                "grpc://mask-ph-masked.invalid:50051",
                Some(0b1100),
                Some(0b0011),
            ),
            ("grpc://mask-ph-unmasked.invalid:50051", Some(0b1100), None),
            ("grpc://mask-ph-legacy-old.invalid:50051", None, None),
        ] {
            let w = reg_worker(&reg, url, vllm);
            for rank in [2, 3] {
                mon.apply_pushed_load(&w, rank, &masked_record(40, 64, Some(2), old_mask), t0);
            }
            mon.flush_pushed();
            assert_eq!(w.max_running_requests(), Some(128), "{url}");

            mon.apply_pushed_load(
                &w,
                0,
                &masked_record(0, 0, Some(0), ph_mask),
                t0 + Duration::from_secs(1),
            );
            mon.flush_pushed();
            let snap = mon.load_state.snapshot();
            let (after_ph, ph_at) = snap.report(w.url()).unwrap();
            let expected_ph = t0 + Duration::from_secs(1) - PUSHED_ONE_WAY_MARGIN;
            assert_eq!(after_ph.sampled_at, Some(expected_ph), "{url}");
            assert_eq!(ph_at, expected_ph, "{url}");
            assert!(!after_ph.lists_every_rank(), "{url}");
            assert_eq!(w.max_running_requests(), Some(128), "{url}");
            if old_mask.is_some() {
                assert_eq!(rank_ids_of(after_ph), [0], "{url}");
                assert_eq!(shape(after_ph), (1, 2, false), "{url}");
            } else {
                let current_ids: Vec<i32> = after_ph.current_ranks().map(|r| r.dp_rank).collect();
                let current_running: i32 =
                    after_ph.current_ranks().map(|r| r.num_running_reqs).sum();
                assert_eq!(current_ids, [0], "{url}");
                assert_eq!(current_running, 0, "{url}");
            }

            mon.apply_pushed_load(
                &w,
                0,
                &masked_record(30, 48, Some(2), Some(0b0011)),
                t0 + Duration::from_secs(2),
            );
            mon.flush_pushed();
            let after_r0 = mon.load_state.snapshot().get(w.url()).unwrap().clone();
            assert_eq!(rank_ids_of(&after_r0), [0], "{url}");
            assert_eq!(shape(&after_r0), (1, 2, false), "{url}");
            assert_eq!(after_r0.total_running_reqs(), 30, "{url}");
            assert_eq!(w.max_running_requests(), Some(128), "{url}");
            assert!(!mon.has_receipt(w.url(), 2), "{url}");
            assert!(!mon.has_receipt(w.url(), 3), "{url}");

            mon.apply_pushed_load(
                &w,
                1,
                &masked_record(30, 48, Some(2), Some(0b0011)),
                t0 + Duration::from_secs(3),
            );
            mon.flush_pushed();
            let done = mon.load_state.snapshot().get(w.url()).unwrap().clone();
            assert_eq!(rank_ids_of(&done), [0, 1], "{url}");
            assert_eq!(shape(&done), (2, 2, true), "{url}");
            assert_eq!(done.total_running_reqs(), 60, "{url}");
            assert_eq!(done.verified_dp_rank_count(), Some(2), "{url}");
            assert_eq!(w.max_running_requests(), Some(96), "{url}");
        }
    }

    #[tokio::test]
    async fn dp_rank_mask_overrules_racing_polls_and_guards_foreign_partial_answers() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let race_full = reg_worker(&reg, "grpc://mask-race-full.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(
                &race_full,
                rank,
                &masked_record(40, 64, Some(2), Some(0b1100)),
                t0,
            );
        }
        mon.flush_pushed();
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &race_full,
                rank,
                &masked_record(35, 48, Some(2), Some(0b0011)),
                t0 + Duration::from_secs(2),
            );
        }
        let _ = publish_poll_under(
            &mon,
            &race_full,
            polled_with_load(2, &[2, 3], 40, 64, 1000),
            t0 + Duration::from_secs(1),
            None,
        );
        mon.flush_pushed();
        let after_full = mon
            .load_state
            .snapshot()
            .get(race_full.url())
            .unwrap()
            .clone();
        assert_eq!(rank_ids_of(&after_full), [0, 1]);
        assert_eq!(shape(&after_full), (2, 2, true));
        assert_eq!(after_full.total_running_reqs(), 70);
        assert_eq!(after_full.verified_dp_rank_count(), Some(2));
        assert_eq!(race_full.max_running_requests(), Some(96));

        let race_partial = reg_worker(&reg, "grpc://mask-race-partial.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(
                &race_partial,
                rank,
                &masked_record(40, 64, Some(2), Some(0b1100)),
                t0,
            );
        }
        mon.flush_pushed();
        mon.apply_pushed_load(
            &race_partial,
            0,
            &masked_record(30, 48, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(2),
        );
        let _ = publish_poll_under(
            &mon,
            &race_partial,
            polled_with_load(2, &[2], 40, 64, 1000),
            t0 + Duration::from_secs(1),
            None,
        );
        mon.flush_pushed();
        let after_r0 = mon
            .load_state
            .snapshot()
            .get(race_partial.url())
            .unwrap()
            .clone();
        assert_eq!(rank_ids_of(&after_r0), [0]);
        assert_eq!(shape(&after_r0), (1, 2, false));
        assert_eq!(race_partial.max_running_requests(), Some(128));
        mon.apply_pushed_load(
            &race_partial,
            1,
            &masked_record(30, 48, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        let attested = mon
            .load_state
            .snapshot()
            .get(race_partial.url())
            .unwrap()
            .clone();
        assert_eq!(rank_ids_of(&attested), [0, 1]);
        assert_eq!(attested.verified_dp_rank_count(), Some(2));
        assert_eq!(race_partial.max_running_requests(), Some(96));

        let behind = reg_worker(&reg, "grpc://mask-race-behind.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(
                &behind,
                rank,
                &masked_record(40, 64, Some(2), Some(0b1100)),
                t0,
            );
        }
        mon.flush_pushed();
        for rank in [1, 2] {
            mon.apply_pushed_load(
                &behind,
                rank,
                &masked_record(30, 48, Some(2), Some(0b0110)),
                t0 + Duration::from_secs(1),
            );
        }
        mon.flush_pushed();
        mon.apply_pushed_load(
            &behind,
            1,
            &masked_record(30, 48, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(3),
        );
        let _ = publish_poll_under(
            &mon,
            &behind,
            polled_with_load(2, &[2, 3], 40, 64, 1000),
            t0 + Duration::from_secs(2),
            None,
        );
        mon.flush_pushed();
        let after_behind = mon.load_state.snapshot().get(behind.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&after_behind), [1, 2]);
        assert_eq!(shape(&after_behind), (2, 2, true));
        assert_eq!(after_behind.verified_dp_rank_count(), Some(2));
        assert_eq!(behind.max_running_requests(), Some(96));

        let whole_new = reg_worker(&reg, "grpc://mask-whole-new.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(
                &whole_new,
                rank,
                &masked_record(40, 64, Some(2), Some(0b1100)),
                t0,
            );
        }
        mon.flush_pushed();
        mon.apply_pushed_load(
            &whole_new,
            0,
            &masked_record(30, 48, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(2),
        );
        let got_whole = publish_poll_under(
            &mon,
            &whole_new,
            polled_with_load(2, &[0, 1], 30, 48, 1000),
            t0 + Duration::from_secs(1),
            None,
        )
        .unwrap();
        assert_eq!(rank_ids_of(&got_whole), [0, 1]);
        assert_eq!(shape(&got_whole), (2, 2, true));
        assert_eq!(got_whole.total_running_reqs(), 60);
        assert_eq!(whole_new.max_running_requests(), Some(96));

        let partial_new = reg_worker(&reg, "grpc://mask-partial-new.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(
                &partial_new,
                rank,
                &masked_record(40, 64, Some(2), Some(0b1100)),
                t0,
            );
        }
        mon.flush_pushed();
        for (running, at) in [(30, 1), (31, 3)] {
            mon.apply_pushed_load(
                &partial_new,
                0,
                &masked_record(running, 48, Some(2), Some(0b0011)),
                t0 + Duration::from_secs(at),
            );
        }
        let merged = publish_poll_under(
            &mon,
            &partial_new,
            polled_with_load(2, &[1], 29, 48, 1000),
            t0 + Duration::from_secs(2),
            None,
        )
        .unwrap();
        assert_eq!(rank_ids_of(&merged), [0, 1]);
        assert_eq!(shape(&merged), (2, 2, true));
        assert_eq!(merged.total_running_reqs(), 60);
        assert_eq!(partial_new.max_running_requests(), Some(96));

        let foreign = reg_worker(&reg, "grpc://mask-foreign-partial.invalid:50051", vllm);
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &foreign,
                rank,
                &masked_record(10, 64, Some(2), Some(0b0011)),
                t0,
            );
        }
        mon.flush_pushed();
        assert_eq!(foreign.max_running_requests(), Some(128));
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &foreign,
                rank,
                &masked_record(10, 48, Some(3), Some(0b0111)),
                t0 + Duration::from_secs(1),
            );
        }
        let got_foreign = publish_poll_under(
            &mon,
            &foreign,
            polled_with_load(3, &[2, 3], 10, 48, 1000),
            t0 + Duration::from_secs(2),
            None,
        )
        .unwrap();
        assert_eq!(rank_ids_of(&got_foreign), [0, 1, 2, 3]);
        assert_eq!(shape(&got_foreign), (4, 5, false));
        assert!(got_foreign.dp_rank_count_unverified);
        assert_eq!(foreign.max_running_requests(), Some(128));

        let newer_whole = reg_worker(&reg, "grpc://mask-newer-whole.invalid:50051", vllm);
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &newer_whole,
                rank,
                &masked_record(30, 48, Some(2), Some(0b0011)),
                t0 + Duration::from_secs(1),
            );
        }
        mon.flush_pushed();
        assert_eq!(newer_whole.max_running_requests(), Some(96));
        let replaced = publish_poll_under(
            &mon,
            &newer_whole,
            polled_with_load(2, &[2, 3], 40, 64, 1000),
            t0 + Duration::from_secs(2),
            None,
        )
        .unwrap();
        assert_eq!(rank_ids_of(&replaced), [2, 3]);
        assert_eq!(shape(&replaced), (2, 2, true));
        assert_eq!(newer_whole.max_running_requests(), Some(128));
    }

    #[tokio::test]
    async fn dp_rank_mask_drops_outdated_records_and_handles_versions_and_undated_polls() {
        struct Writer(Arc<WorkerRegistry>, AtomicUsize);
        impl OverloadWriter for Writer {
            fn version(&self) -> Option<(u64, u64)> {
                Some((self.1.load(Ordering::Relaxed) as u64, 1))
            }
            fn write(&self, w: &Arc<dyn Worker>, ov: bool, _: (u64, u64)) -> bool {
                self.0.set_worker_overloaded(w, ov)
            }
        }
        impl LoadConsumer for Writer {
            fn needs_loads(&self) -> bool {
                false
            }
            fn reconcile_in_flight(&self, _: &dyn Worker) {}
            fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
                Some(self)
            }
        }

        let reg = Arc::new(WorkerRegistry::new());
        let writer = Arc::new(Writer(Arc::clone(&reg), AtomicUsize::new(1)));
        let mon = Arc::new(WorkerMonitor::new(
            Arc::clone(&reg),
            writer.clone(),
            1,
            false,
            false,
        ));
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let outdated = reg_worker(&reg, "grpc://mask-outdated.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(
                &outdated,
                rank,
                &masked_record(40, 64, Some(2), Some(0b1100)),
                t0,
            );
        }
        mon.flush_pushed();
        writer.1.store(2, Ordering::Relaxed);
        let _ = publish_poll_under(
            &mon,
            &outdated,
            polled_with_load(2, &[2, 3], 40, 64, 1000),
            t0 + Duration::from_secs(2),
            Some((2, 1)),
        );
        writer.1.store(1, Ordering::Relaxed);
        mon.apply_pushed_load(
            &outdated,
            0,
            &masked_record(30, 48, Some(1), Some(0b0001)),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        let kept = mon
            .load_state
            .snapshot()
            .get(outdated.url())
            .unwrap()
            .clone();
        assert_eq!(rank_ids_of(&kept), [2, 3]);
        assert_eq!(shape(&kept), (2, 2, true));
        assert_eq!(kept.total_running_reqs(), 80);
        assert_eq!(outdated.max_running_requests(), Some(128));
        assert!(!mon.has_receipt(outdated.url(), 0));
        assert!(mon.has_receipt(outdated.url(), 2) && mon.has_receipt(outdated.url(), 3));

        let ver = reg_worker(&reg, "grpc://mask-version.invalid:50051", vllm);
        writer.1.store(1, Ordering::Relaxed);
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &ver,
                rank,
                &masked_record(10, 64, Some(2), Some(0b0011)),
                t0,
            );
        }
        mon.flush_pushed();
        assert_eq!(ver.max_running_requests(), Some(128));
        mon.apply_pushed_load(
            &ver,
            0,
            &masked_record(10, 96, Some(1), Some(0b0001)),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        let restarted = mon.load_state.snapshot().get(ver.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&restarted), [0]);
        assert_eq!(shape(&restarted), (1, 1, true));
        assert_eq!(ver.max_running_requests(), Some(96));

        let (reg2, mon2) = monitor_with_readers(LoadReaders::Aware);
        let undated = reg_worker(&reg2, "grpc://mask-undated-poll.invalid:50051", vllm);
        let _ = publish_poll_under(
            &mon2,
            &undated,
            polled_with_load(4, &[0, 1, 2, 3], 10, 64, 1000),
            t0,
            None,
        );
        assert_eq!(undated.max_running_requests(), Some(256));
        for rank in [0, 1] {
            mon2.apply_pushed_load(
                &undated,
                rank,
                &masked_record(20, 48, Some(2), Some(0b0011)),
                t0 + Duration::from_secs(1),
            );
        }
        mon2.flush_pushed();
        let partial = mon2
            .load_state
            .snapshot()
            .get(undated.url())
            .unwrap()
            .clone();
        assert_eq!(rank_ids_of(&partial), [0, 1]);
        assert_eq!(shape(&partial), (2, 4, false));
        assert_eq!(undated.max_running_requests(), Some(256));
        assert_eq!(
            mon2.poll_mode_for(
                &undated,
                t0 + Duration::from_secs(2),
                Duration::from_secs(10),
            ),
            PollMode::Fallback
        );
        let confirmed = publish_poll_under(
            &mon2,
            &undated,
            polled_with_load(2, &[0, 1], 20, 48, 1000),
            t0 + Duration::from_secs(2),
            None,
        )
        .unwrap();
        assert_eq!(shape(&confirmed), (2, 2, true));
        assert_eq!(undated.max_running_requests(), Some(96));

        let to_unmasked = reg_worker(&reg2, "grpc://mask-to-unmasked.invalid:50051", vllm);
        for rank in [2, 3] {
            mon2.apply_pushed_load(
                &to_unmasked,
                rank,
                &masked_record(40, 64, Some(2), Some(0b1100)),
                t0,
            );
        }
        mon2.flush_pushed();
        mon2.apply_pushed_load(
            &to_unmasked,
            0,
            &masked_record(30, 48, Some(2), None),
            t0 + Duration::from_secs(1),
        );
        mon2.flush_pushed();
        let unmasked = mon2
            .load_state
            .snapshot()
            .get(to_unmasked.url())
            .unwrap()
            .clone();
        assert_eq!(rank_ids_of(&unmasked), [0]);
        assert_eq!(shape(&unmasked), (1, 2, false));
        assert_eq!(to_unmasked.max_running_requests(), Some(128));
        assert!(!mon2.has_receipt(to_unmasked.url(), 2));
        assert!(!mon2.has_receipt(to_unmasked.url(), 3));

        let shrink_unmasked = reg_worker(&reg2, "grpc://mask-shrink-unmasked.invalid:50051", vllm);
        for rank in [0, 1, 2, 3] {
            mon2.apply_pushed_load(
                &shrink_unmasked,
                rank,
                &masked_record(10, 64, Some(4), Some(0b1111)),
                t0,
            );
        }
        mon2.flush_pushed();
        assert_eq!(shrink_unmasked.max_running_requests(), Some(256));
        for rank in [2, 3] {
            mon2.apply_pushed_load(
                &shrink_unmasked,
                rank,
                &masked_record(20, 48, None, None),
                t0 + Duration::from_secs(1),
            );
        }
        mon2.flush_pushed();
        let shrunk = mon2
            .load_state
            .snapshot()
            .get(shrink_unmasked.url())
            .unwrap()
            .clone();
        assert_eq!(rank_ids_of(&shrunk), [2, 3]);
        assert_eq!(shape(&shrunk), (2, 2, true));
        assert_eq!(shrink_unmasked.max_running_requests(), Some(96));
    }

    #[tokio::test]
    async fn dp_rank_mask_absent_malformed_gateway_rollup_and_pinned_preserve_main_behavior() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let legacy = reg_worker(&reg, "grpc://mask-legacy.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&legacy, rank, &masked_record(40, 64, Some(2), None), t0);
        }
        mon.flush_pushed();
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &legacy,
                rank,
                &masked_record(40, 64, Some(2), None),
                t0 + Duration::from_secs(1),
            );
        }
        mon.flush_pushed();
        let union = mon.load_state.snapshot().get(legacy.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&union), [0, 1, 2, 3]);
        assert_eq!(shape(&union), (4, 4, true));
        assert_eq!(
            mon.poll_mode_for(
                &legacy,
                t0 + Duration::from_secs(2),
                Duration::from_secs(10),
            ),
            PollMode::Fallback
        );
        let confirmed = publish_poll_under(
            &mon,
            &legacy,
            polled_with_load(2, &[0, 1], 40, 64, 1000),
            t0 + Duration::from_secs(2),
            None,
        )
        .unwrap();
        assert_eq!(rank_ids_of(&confirmed), [0, 1]);
        assert_eq!(shape(&confirmed), (2, 2, true));

        for (url, width, bad_mask) in [
            ("grpc://mask-bad-zero.invalid:50051", Some(2), 0u64),
            ("grpc://mask-bad-missing.invalid:50051", Some(2), 0b0110),
            ("grpc://mask-bad-popcount.invalid:50051", Some(2), 0b0111),
            ("grpc://mask-bad-no-width.invalid:50051", None, 0b0011),
        ] {
            let w = reg_worker(&reg, url, vllm);
            for rank in [2, 3] {
                mon.apply_pushed_load(&w, rank, &masked_record(40, 64, Some(2), Some(0b1100)), t0);
            }
            mon.flush_pushed();
            mon.apply_pushed_load(
                &w,
                0,
                &masked_record(30, 48, width, Some(bad_mask)),
                t0 + Duration::from_secs(1),
            );
            mon.flush_pushed();
            let got = mon.load_state.snapshot().get(w.url()).unwrap().clone();
            assert_eq!(rank_ids_of(&got), [0, 2, 3], "{url}");
        }

        let pinned = reg_worker(&reg, "grpc://mask-pinned.invalid:50051@1", |b| {
            vllm(b).dp_config(1, 2)
        });
        mon.apply_pushed_load(
            &pinned,
            1,
            &masked_record(10, 48, Some(2), Some(0b0011)),
            t0,
        );
        mon.flush_pushed();
        let p = mon.load_state.snapshot().get(pinned.url()).unwrap().clone();
        assert_eq!(shape(&p), (1, 1, true));
        assert_eq!(p.verified_dp_rank_count(), Some(1));

        let rollup_w = reg_worker(&reg, "grpc://mask-rollup.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(
                &rollup_w,
                rank,
                &masked_record(40, 64, Some(2), Some(0b1100)),
                t0 + Duration::from_secs(1),
            );
        }
        mon.flush_pushed();
        let rollup = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                SchedulerLoadSnapshot {
                    worker: Some("http://engine-a".into()),
                    dp_rank: 0,
                    num_running_reqs: 5,
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    worker: Some("http://engine-b".into()),
                    dp_rank: 0,
                    num_running_reqs: 7,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let got_rollup = publish_poll_under(&mon, &rollup_w, rollup, t0, None).unwrap();
        assert!(!got_rollup.ranks_are_dp_ranks());
        assert_eq!(got_rollup.total_running_reqs(), 12);
    }

    #[tokio::test]
    async fn dp_rank_mask_verified_zero_capacity_poll_remap_stays_verified() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        for (url, capacity) in [
            ("grpc://mask-remap-cap1000.invalid:50051", 1000),
            ("grpc://mask-remap-cap0.invalid:50051", 0),
        ] {
            let w = reg_worker(&reg, url, vllm);
            for rank in [0, 1] {
                mon.apply_pushed_load(
                    &w,
                    rank,
                    &masked_record(30, 48, Some(2), Some(0b0011)),
                    t0 + Duration::from_secs(1),
                );
            }
            mon.flush_pushed();
            assert_eq!(w.max_running_requests(), Some(96), "{url}");
            let replaced = publish_poll_under(
                &mon,
                &w,
                polled_with_load(2, &[2, 3], 40, 64, capacity),
                t0 + Duration::from_secs(2),
                None,
            )
            .unwrap();
            assert_eq!(rank_ids_of(&replaced), [2, 3], "{url}");
            assert_eq!(shape(&replaced), (2, 2, true), "{url}");
            assert_eq!(replaced.verified_dp_rank_count(), Some(2), "{url}");
            assert_eq!(w.max_running_requests(), Some(128), "{url}");
        }

        let after_complete =
            reg_worker(&reg, "grpc://mask-remap-followup-cap0.invalid:50051", vllm);
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &after_complete,
                rank,
                &masked_record(30, 48, Some(2), Some(0b0011)),
                t0 + Duration::from_secs(1),
            );
        }
        mon.flush_pushed();
        let _ = publish_poll_under(
            &mon,
            &after_complete,
            polled_with_load(2, &[2, 3], 40, 64, 1000),
            t0 + Duration::from_secs(2),
            None,
        )
        .unwrap();
        let followup = publish_poll_under(
            &mon,
            &after_complete,
            polled_with_load(2, &[2, 3], 40, 64, 0),
            t0 + Duration::from_secs(3),
            None,
        )
        .unwrap();
        assert_eq!(rank_ids_of(&followup), [2, 3]);
        assert_eq!(shape(&followup), (2, 2, true));
        assert_eq!(followup.verified_dp_rank_count(), Some(2));
    }

    #[tokio::test]
    async fn dp_rank_mask_authoritative_poll_remap_updates_remembered_set() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        for (url, capacity) in [
            ("grpc://mask-poll-remap-complete.invalid:50051", 1000),
            ("grpc://mask-poll-remap-cap0.invalid:50051", 0),
        ] {
            let w = reg_worker(&reg, url, ov_vllm);
            for rank in [0, 1] {
                mon.apply_pushed_load(&w, rank, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
            }
            mon.flush_pushed();
            assert!(!w.is_overloaded(), "{url}");

            let mut poll = polled_with_load(2, &[1, 2], 10, 64, capacity);
            poll.loads[0].num_waiting_reqs = 20;
            let polled =
                publish_poll_under(&mon, &w, poll, t0 + Duration::from_secs(2), None).unwrap();
            assert_eq!(rank_ids_of(&polled), [1, 2], "{url}");
            assert!(w.is_overloaded(), "{url}");

            mon.apply_pushed_load(
                &w,
                2,
                &masked_record(10, 64, Some(2), Some(0b0110)),
                t0 + Duration::from_secs(3),
            );
            mon.flush_pushed();
            let after = mon.load_state.snapshot().get(w.url()).unwrap().clone();
            assert_eq!(rank_ids_of(&after), [1, 2], "{url}");
            assert_eq!(shape(&after), (2, 2, true), "{url}");
            assert!(w.is_overloaded(), "{url}");
        }
    }

    #[tokio::test]
    async fn dp_rank_mask_stale_generation_cannot_erase_newer_version_ranks() {
        struct Writer(Arc<WorkerRegistry>, AtomicUsize);
        impl OverloadWriter for Writer {
            fn version(&self) -> Option<(u64, u64)> {
                Some((self.1.load(Ordering::Relaxed) as u64, 1))
            }
            fn write(&self, w: &Arc<dyn Worker>, ov: bool, _: (u64, u64)) -> bool {
                self.0.set_worker_overloaded(w, ov)
            }
        }
        impl LoadConsumer for Writer {
            fn needs_loads(&self) -> bool {
                false
            }
            fn reconcile_in_flight(&self, _: &dyn Worker) {}
            fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
                Some(self)
            }
        }

        let reg = Arc::new(WorkerRegistry::new());
        let writer = Arc::new(Writer(Arc::clone(&reg), AtomicUsize::new(2)));
        let mon = Arc::new(WorkerMonitor::new(
            Arc::clone(&reg),
            writer.clone(),
            1,
            false,
            false,
        ));
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        for (url, stale_at) in [
            (
                "grpc://mask-stale-gen-equal.invalid:50051",
                t0 + Duration::from_secs(1),
            ),
            (
                "grpc://mask-stale-gen-later.invalid:50051",
                t0 + Duration::from_secs(2),
            ),
        ] {
            let w = reg_worker(&reg, url, vllm);
            writer.1.store(2, Ordering::Relaxed);
            mon.apply_pushed_load(
                &w,
                1,
                &masked_record(10, 64, Some(1), Some(0b0010)),
                t0 + Duration::from_secs(1),
            );
            mon.flush_pushed();

            writer.1.store(1, Ordering::Relaxed);
            mon.apply_pushed_load(
                &w,
                0,
                &masked_record(10, 48, Some(1), Some(0b0001)),
                stale_at,
            );
            mon.flush_pushed();

            let kept = mon.load_state.snapshot().get(w.url()).unwrap().clone();
            assert_eq!(rank_ids_of(&kept), [1], "{url}");
            assert!(mon.has_receipt(w.url(), 1), "{url}");
            assert!(!mon.has_receipt(w.url(), 0), "{url}");
        }
    }

    #[tokio::test]
    async fn dp_rank_mask_overlapping_remap_keeps_fallback_polling_for_surviving_quiet_rank() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let interval = Duration::from_secs(10);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://mask-overlap-quiet.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w, rank, &masked_record(40, 64, Some(2), Some(0b1100)), t0);
        }
        mon.flush_pushed();
        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(30, 48, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        let mid = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&mid), [1]);
        assert!(!mon.has_receipt(w.url(), 3));
        assert!(mon.has_receipt(w.url(), 2));

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(30, 48, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(11),
        );
        assert_eq!(
            mon.poll_mode_for(&w, t0 + Duration::from_secs(12), interval),
            PollMode::Fallback
        );
        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(2, &[1, 2], 30, 48, 1000),
            t0 + Duration::from_secs(12),
            None,
        )
        .unwrap();
        assert_eq!(
            mon.poll_mode_for(&w, t0 + Duration::from_secs(13), interval),
            PollMode::Fallback
        );

        let shrunk = publish_poll_under(
            &mon,
            &w,
            polled_with_load(1, &[1], 30, 48, 1000),
            t0 + Duration::from_secs(14),
            None,
        )
        .unwrap();
        assert_eq!(rank_ids_of(&shrunk), [1]);
        assert!(!mon.has_receipt(w.url(), 2));
        assert_eq!(
            mon.poll_mode_for(&w, t0 + Duration::from_secs(15), interval),
            PollMode::Suppressed
        );

        let w2 = reg_worker(&reg, "grpc://mask-overlap-reremap.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w2, rank, &masked_record(40, 64, Some(2), Some(0b1100)), t0);
        }
        mon.apply_pushed_load(
            &w2,
            1,
            &masked_record(30, 48, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(1),
        );
        assert!(mon.has_receipt(w2.url(), 2));
        mon.apply_pushed_load(
            &w2,
            1,
            &masked_record(30, 48, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(2),
        );
        assert!(!mon.has_receipt(w2.url(), 2));
    }

    #[tokio::test]
    async fn dp_rank_mask_legacy_unhinted_push_preserves_learned_poll_width() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://mask-legacy-floor.invalid:50051", vllm);
        mon.apply_pushed_load(&w, 0, &masked_record(40, 64, Some(2), Some(0b0011)), t0);
        mon.flush_pushed();
        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(4, &[0], 40, 64, 1000),
            t0 + Duration::from_secs(1),
            None,
        )
        .unwrap();
        assert_eq!(w.max_running_requests(), None);

        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 48, None, None),
            t0 + Duration::from_secs(2),
        );
        mon.flush_pushed();
        let after = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&after), [0]);
        assert_eq!(shape(&after), (1, 4, false));
        assert_eq!(w.max_running_requests(), None);
    }

    #[tokio::test]
    async fn dp_rank_mask_racing_poll_received_after_push_lets_remap_win() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://mask-race-order.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w, rank, &masked_record(40, 64, Some(2), Some(0b1100)), t0);
        }
        mon.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(128));

        let poll = polled_with_load(2, &[2, 3], 40, 64, 1000);
        let run = mon.polls.lock().run;
        assert!(mon.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(&w),
            vec![PollAnswer {
                asked: t0 + Duration::from_secs(1),
                received: t0 + Duration::from_secs(3),
                started: 0,
                version: None,
                engine: vec![(Arc::clone(&w), Some(poll))],
                recovery_only: false,
                completed: NEXT_POLL_COMPLETION.fetch_add(1, Ordering::Relaxed),
            }],
        ));

        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(30, 48, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(2),
        );
        mon.flush_pushed();
        let after = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&after), [0]);
        assert_eq!(shape(&after), (1, 2, false));
        assert_eq!(after.total_running_reqs(), 30);
        assert_eq!(w.max_running_requests(), Some(128));
    }

    #[tokio::test]
    async fn dp_rank_mask_delayed_push_older_than_poll_remap_keeps_overload_veto() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        for (url, hot_rank) in [
            ("grpc://mask-delay-rank1.invalid:50051", 1),
            ("grpc://mask-delay-rank2.invalid:50051", 2),
        ] {
            let w = reg_worker(&reg, url, ov_vllm);
            for rank in [0, 1] {
                mon.apply_pushed_load(&w, rank, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
            }
            mon.flush_pushed();
            assert!(!w.is_overloaded(), "{url}");

            let mut poll = polled_with_load(2, &[1, 2], 10, 64, 1000);
            let slot = usize::from(hot_rank == 2);
            poll.loads[slot].num_waiting_reqs = 20;
            let _ = publish_poll_under(&mon, &w, poll, t0 + Duration::from_secs(2), None).unwrap();
            assert!(w.is_overloaded(), "{url}");

            mon.apply_pushed_load(
                &w,
                hot_rank,
                &masked_record(10, 64, Some(2), Some(0b0110)),
                t0 + Duration::from_secs(1),
            );
            mon.flush_pushed();
            assert!(w.is_overloaded(), "{url}");
            let kept = mon.load_state.snapshot().get(w.url()).unwrap().clone();
            assert_eq!(rank_ids_of(&kept), [1, 2], "{url}");
            assert_eq!(kept.loads[slot].num_waiting_reqs, 20, "{url}");

            mon.apply_pushed_load(
                &w,
                hot_rank,
                &masked_record(10, 64, Some(2), Some(0b0110)),
                t0 + Duration::from_secs(3),
            );
            mon.flush_pushed();
            assert!(!w.is_overloaded(), "{url}");
        }
    }

    #[tokio::test]
    async fn dp_rank_mask_advertised_width_below_poll_floor_triggers_fallback() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let interval = Duration::from_secs(10);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://mask-floor-fallback.invalid:50051", vllm);
        for rank in [0, 1] {
            mon.apply_pushed_load(&w, rank, &masked_record(10, 64, Some(2), None), t0);
        }
        mon.flush_pushed();
        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(4, &[0], 10, 64, 1000),
            t0 + Duration::from_secs(1),
            None,
        )
        .unwrap();
        for rank in [0, 1] {
            mon.apply_pushed_load(
                &w,
                rank,
                &masked_record(20, 48, Some(2), None),
                t0 + Duration::from_secs(2),
            );
        }
        mon.flush_pushed();
        let floored = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(shape(&floored), (2, 4, false));
        assert_eq!(
            mon.poll_mode_for(&w, t0 + Duration::from_secs(3), interval),
            PollMode::Fallback
        );
        let confirmed = publish_poll_under(
            &mon,
            &w,
            polled_with_load(2, &[0, 1], 20, 48, 1000),
            t0 + Duration::from_secs(4),
            None,
        )
        .unwrap();
        assert_eq!(shape(&confirmed), (2, 2, true));
        assert_eq!(w.max_running_requests(), Some(96));
        assert_eq!(
            mon.poll_mode_for(&w, t0 + Duration::from_secs(5), interval),
            PollMode::Suppressed
        );
    }

    #[tokio::test]
    async fn dp_rank_mask_counted_unmasked_downsize_updates_admission_window() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let interval = Duration::from_secs(10);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://mask-counted-downsize.invalid:50051", vllm);
        for rank in [0, 1, 2, 3] {
            mon.apply_pushed_load(&w, rank, &masked_record(10, 64, Some(4), Some(0b1111)), t0);
        }
        mon.flush_pushed();
        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(4, &[0, 1, 2, 3], 10, 64, 1000),
            t0 + Duration::from_secs(1),
            None,
        )
        .unwrap();
        assert_eq!(w.max_running_requests(), Some(256));

        for rank in [0, 1] {
            mon.apply_pushed_load(
                &w,
                rank,
                &masked_record(20, 48, Some(2), None),
                t0 + Duration::from_secs(2),
            );
        }
        mon.flush_pushed();
        let shrunk = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&shrunk), [0, 1]);
        assert_eq!(shape(&shrunk), (2, 2, true));
        assert_eq!(shrunk.verified_dp_rank_count(), Some(2));
        assert_eq!(w.max_running_requests(), Some(96));
        assert_eq!(
            mon.poll_mode_for(&w, t0 + Duration::from_secs(3), interval),
            PollMode::Suppressed
        );
    }

    #[tokio::test]
    async fn dp_rank_mask_overlapping_remap_restores_quiet_rank_fallback_telemetry() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let interval = Duration::from_secs(10);
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        let w = reg_worker(&reg, "grpc://mask-quiet-veto.invalid:50051", ov_vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w, rank, &masked_record(40, 64, Some(2), Some(0b1100)), t0);
        }
        mon.flush_pushed();
        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(30, 48, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        let mid = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&mid), [1]);

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(30, 48, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(11),
        );
        assert_eq!(
            mon.poll_mode_for(&w, t0 + Duration::from_secs(12), interval),
            PollMode::Fallback
        );
        let mut poll = polled_with_load(2, &[1, 2], 15, 48, 1000);
        poll.loads[1].num_waiting_reqs = 20;
        let _ = publish_poll_under(&mon, &w, poll, t0 + Duration::from_secs(12), None).unwrap();
        assert!(w.is_overloaded());

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(30, 48, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(13),
        );
        mon.flush_pushed();
        assert!(w.is_overloaded());
        let after = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&after), [1, 2]);
        assert_eq!(after.loads[1].num_running_reqs, 15);
        assert_eq!(after.loads[1].num_waiting_reqs, 20);
        assert_eq!(
            mon.poll_mode_for(&w, t0 + Duration::from_secs(14), interval),
            PollMode::Fallback
        );

        let w2 = reg_worker(
            &reg,
            "grpc://mask-poll-remap-r2-veto.invalid:50051",
            ov_vllm,
        );
        for rank in [0, 1] {
            mon.apply_pushed_load(&w2, rank, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
        }
        mon.flush_pushed();
        let mut poll2 = polled_with_load(2, &[1, 2], 10, 64, 1000);
        poll2.loads[1].num_waiting_reqs = 20;
        let _ = publish_poll_under(&mon, &w2, poll2, t0 + Duration::from_secs(2), None).unwrap();
        assert!(w2.is_overloaded());
        mon.apply_pushed_load(
            &w2,
            1,
            &masked_record(10, 64, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        assert!(w2.is_overloaded());
        assert_eq!(
            mon.poll_mode_for(&w2, t0 + Duration::from_secs(4), interval),
            PollMode::Fallback
        );
        mon.apply_pushed_load(
            &w2,
            2,
            &masked_record(10, 64, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(5),
        );
        mon.flush_pushed();
        assert!(!w2.is_overloaded());
        assert_eq!(
            mon.poll_mode_for(&w2, t0 + Duration::from_secs(6), interval),
            PollMode::Suppressed
        );
    }

    #[tokio::test]
    async fn dp_rank_mask_losing_poll_preserves_quiet_rank_fallback_receipt() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let interval = Duration::from_secs(10);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://mask-losing-poll.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w, rank, &masked_record(40, 64, Some(2), Some(0b1100)), t0);
        }
        mon.flush_pushed();
        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(30, 48, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        assert!(mon.has_receipt(w.url(), 2));

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(30, 48, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(3),
        );
        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(1, &[1], 30, 48, 1000),
            t0 + Duration::from_secs(2),
            None,
        )
        .unwrap();
        assert!(mon.has_receipt(w.url(), 2));

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(30, 48, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(11),
        );
        assert_eq!(
            mon.poll_mode_for(&w, t0 + Duration::from_secs(12), interval),
            PollMode::Fallback
        );
    }

    #[tokio::test]
    async fn dp_rank_mask_unverified_foreign_zero_capacity_poll_stays_partial() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://mask-foreign-unverified.invalid:50051", vllm);
        mon.apply_pushed_load(&w, 0, &masked_record(10, 64, Some(1), Some(0b0001)), t0);
        mon.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(64));

        let got = publish_poll_under(
            &mon,
            &w,
            polled_with_load(1, &[0, 1], 40, 64, 0),
            t0 + Duration::from_secs(1),
            None,
        )
        .unwrap();
        assert_eq!(rank_ids_of(&got), [0, 1]);
        assert_eq!(shape(&got), (2, 3, false));
        assert!(got.dp_rank_count_unverified);
        assert_eq!(w.max_running_requests(), Some(64));
    }

    #[tokio::test]
    async fn dp_rank_mask_newer_generation_push_beats_older_generation_poll() {
        struct Writer(Arc<WorkerRegistry>, AtomicUsize);
        impl OverloadWriter for Writer {
            fn version(&self) -> Option<(u64, u64)> {
                Some((self.1.load(Ordering::Relaxed) as u64, 1))
            }
            fn write(&self, w: &Arc<dyn Worker>, ov: bool, _: (u64, u64)) -> bool {
                self.0.set_worker_overloaded(w, ov)
            }
        }
        impl LoadConsumer for Writer {
            fn needs_loads(&self) -> bool {
                false
            }
            fn reconcile_in_flight(&self, _: &dyn Worker) {}
            fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
                Some(self)
            }
        }

        let reg = Arc::new(WorkerRegistry::new());
        let writer = Arc::new(Writer(Arc::clone(&reg), AtomicUsize::new(1)));
        let mon = Arc::new(WorkerMonitor::new(
            Arc::clone(&reg),
            writer.clone(),
            1,
            false,
            false,
        ));
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        let w = reg_worker(&reg, "grpc://mask-gen2-same.invalid:50051", ov_vllm);
        for rank in [0, 1] {
            mon.apply_pushed_load(&w, rank, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
        }
        mon.flush_pushed();
        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(2, &[0, 1], 10, 64, 1000),
            t0 + Duration::from_secs(2),
            Some((1, 1)),
        )
        .unwrap();
        assert!(!w.is_overloaded());

        writer.1.store(2, Ordering::Relaxed);
        let mut hot = masked_record(10, 64, Some(2), Some(0b0011));
        hot.waiting_requests = 20;
        mon.apply_pushed_load(&w, 0, &hot, t0 + Duration::from_secs(1));
        mon.flush_pushed();
        assert!(w.is_overloaded());
        let snap = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(snap.loads[0].num_waiting_reqs, 20);

        writer.1.store(1, Ordering::Relaxed);
        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        assert!(w.is_overloaded());

        let w2 = reg_worker(&reg, "grpc://mask-gen2-remap.invalid:50051", ov_vllm);
        writer.1.store(1, Ordering::Relaxed);
        for rank in [0, 1] {
            mon.apply_pushed_load(&w2, rank, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
        }
        mon.flush_pushed();
        let _ = publish_poll_under(
            &mon,
            &w2,
            polled_with_load(2, &[0, 1], 10, 64, 1000),
            t0 + Duration::from_secs(2),
            Some((1, 1)),
        )
        .unwrap();
        writer.1.store(2, Ordering::Relaxed);
        let mut hot_remap = masked_record(10, 64, Some(1), Some(0b0001));
        hot_remap.waiting_requests = 20;
        mon.apply_pushed_load(&w2, 0, &hot_remap, t0 + Duration::from_secs(1));
        mon.flush_pushed();
        assert!(w2.is_overloaded());
        let snap2 = mon.load_state.snapshot().get(w2.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&snap2), [0]);
    }

    #[tokio::test]
    async fn dp_rank_mask_delayed_counted_restart_preserves_newer_poll_width() {
        struct Writer(Arc<WorkerRegistry>, AtomicUsize);
        impl OverloadWriter for Writer {
            fn version(&self) -> Option<(u64, u64)> {
                Some((self.1.load(Ordering::Relaxed) as u64, 1))
            }
            fn write(&self, w: &Arc<dyn Worker>, ov: bool, _: (u64, u64)) -> bool {
                self.0.set_worker_overloaded(w, ov)
            }
        }
        impl LoadConsumer for Writer {
            fn needs_loads(&self) -> bool {
                false
            }
            fn reconcile_in_flight(&self, _: &dyn Worker) {}
            fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
                Some(self)
            }
        }

        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://mask-empty4-delay.invalid:50051", vllm);
        mon.apply_pushed_load(&w, 0, &masked_record(10, 64, Some(1), Some(0b0001)), t0);
        mon.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(64));

        let _ = publish_poll_under(
            &mon,
            &w,
            dp_poll(4, &[], 0),
            t0 + Duration::from_secs(2),
            None,
        );
        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 48, Some(1), None),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        assert_eq!(
            shape(&mon.pushed_reports.lock()[w.url()].report),
            (1, 4, false)
        );
        assert_eq!(w.max_running_requests(), Some(64));

        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 48, Some(1), None),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        let newer = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(shape(&newer), (1, 1, true));
        assert_eq!(w.max_running_requests(), Some(48));

        let reg2 = Arc::new(WorkerRegistry::new());
        let writer = Arc::new(Writer(Arc::clone(&reg2), AtomicUsize::new(1)));
        let mon2 = Arc::new(WorkerMonitor::new(
            Arc::clone(&reg2),
            writer.clone(),
            1,
            false,
            false,
        ));
        let w2 = reg_worker(&reg2, "grpc://mask-empty4-gen.invalid:50051", vllm);
        mon2.apply_pushed_load(&w2, 0, &masked_record(10, 64, Some(1), Some(0b0001)), t0);
        mon2.flush_pushed();
        assert_eq!(w2.max_running_requests(), Some(64));
        writer.1.store(2, Ordering::Relaxed);
        let _ = publish_poll_under(
            &mon2,
            &w2,
            dp_poll(4, &[], 0),
            t0 + Duration::from_secs(1),
            Some((2, 1)),
        );
        writer.1.store(1, Ordering::Relaxed);
        mon2.apply_pushed_load(
            &w2,
            0,
            &masked_record(10, 48, Some(1), None),
            t0 + Duration::from_secs(3),
        );
        mon2.flush_pushed();
        assert_eq!(
            shape(&mon2.pushed_reports.lock()[w2.url()].report),
            (1, 4, false)
        );
        assert_eq!(w2.max_running_requests(), Some(64));
    }

    #[tokio::test]
    async fn dp_rank_mask_empty_poll_allows_later_poll_to_reestablish_membership() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        for (url, capacity) in [
            ("grpc://mask-empty-reest-complete.invalid:50051", 1000),
            ("grpc://mask-empty-reest-cap0.invalid:50051", 0),
        ] {
            let w = reg_worker(&reg, url, ov_vllm);
            mon.apply_pushed_load(&w, 0, &masked_record(10, 64, Some(1), Some(0b0001)), t0);
            mon.flush_pushed();
            assert!(!w.is_overloaded(), "{url}");

            let _ = publish_poll_under(
                &mon,
                &w,
                dp_poll(0, &[], 0),
                t0 + Duration::from_secs(1),
                None,
            );
            assert!(!mon.has_receipt(w.url(), 0), "{url}");

            let mut poll = polled_with_load(1, &[1], 10, 64, capacity);
            poll.loads[0].num_waiting_reqs = 20;
            let got =
                publish_poll_under(&mon, &w, poll, t0 + Duration::from_secs(3), None).unwrap();
            assert_eq!(rank_ids_of(&got), [1], "{url}");
            assert_eq!(shape(&got), (1, 1, true), "{url}");
            assert!(w.is_overloaded(), "{url}");

            mon.apply_pushed_load(
                &w,
                0,
                &masked_record(10, 64, Some(1), Some(0b0001)),
                t0 + Duration::from_secs(2),
            );
            mon.flush_pushed();
            assert!(w.is_overloaded(), "{url}");
            let kept = mon.load_state.snapshot().get(w.url()).unwrap().clone();
            assert_eq!(rank_ids_of(&kept), [1], "{url}");
            assert_eq!(kept.loads[0].num_waiting_reqs, 20, "{url}");

            mon.apply_pushed_load(
                &w,
                0,
                &masked_record(10, 64, Some(1), Some(0b0001)),
                t0 + Duration::from_secs(4),
            );
            mon.flush_pushed();
            assert!(!w.is_overloaded(), "{url}");
            let after = mon.load_state.snapshot().get(w.url()).unwrap().clone();
            assert_eq!(rank_ids_of(&after), [0], "{url}");
            assert_eq!(shape(&after), (1, 1, true), "{url}");
        }
    }

    #[tokio::test]
    async fn dp_rank_mask_whole_set_poll_does_not_restore_older_than_retained_receipt() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        let w = reg_worker(
            &reg,
            "grpc://mask-stale-receipt-restore.invalid:50051",
            ov_vllm,
        );
        for rank in [1, 2] {
            mon.apply_pushed_load(&w, rank, &masked_record(10, 64, Some(2), Some(0b0110)), t0);
        }
        mon.flush_pushed();
        mon.apply_pushed_load(
            &w,
            2,
            &masked_record(10, 64, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(2),
        );
        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(3), Some(0b1110)),
            t0 + Duration::from_secs(3),
        );
        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(4),
        );
        mon.flush_pushed();
        assert!(!w.is_overloaded());

        let mut stale_poll = polled_with_load(2, &[1, 2], 10, 64, 1000);
        stale_poll.loads[1].num_waiting_reqs = 20;
        let _ = publish_poll_under(&mon, &w, stale_poll, t0 + Duration::from_secs(1), None);
        assert!(!w.is_overloaded());

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(5),
        );
        mon.flush_pushed();
        assert!(!w.is_overloaded());
        let after = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&after), [1]);

        let mut fresh_poll = polled_with_load(2, &[1, 2], 10, 64, 1000);
        fresh_poll.loads[1].num_waiting_reqs = 20;
        let _ = publish_poll_under(&mon, &w, fresh_poll, t0 + Duration::from_secs(6), None);
        assert!(w.is_overloaded());
        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(7),
        );
        mon.flush_pushed();
        assert!(w.is_overloaded());
    }

    #[tokio::test]
    async fn dp_rank_mask_excluded_restored_rank_does_not_update_admission_window() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://mask-excluded-window.invalid:50051", vllm);
        mon.apply_pushed_load(&w, 0, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
        mon.flush_pushed();
        assert_eq!(w.max_running_requests(), None);

        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(2, &[1], 10, 64, 1000),
            t0 + Duration::from_secs(1),
            None,
        )
        .unwrap();
        assert_eq!(w.max_running_requests(), None);

        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(2, &[0], 10, 64, 1000),
            t0 + Duration::from_secs(2),
            None,
        )
        .unwrap();
        assert_eq!(w.max_running_requests(), None);

        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        assert_eq!(w.max_running_requests(), None);

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(4),
        );
        mon.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(128));
    }

    #[tokio::test]
    async fn dp_rank_mask_surviving_poll_only_rank_keeps_fallback_polling_after_remap() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let interval = Duration::from_secs(10);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        for (url, exit_by_push) in [
            ("grpc://mask-poll-only-push-exit.invalid:50051", true),
            ("grpc://mask-poll-only-poll-exit.invalid:50051", false),
        ] {
            let w = reg_worker(&reg, url, vllm);
            for rank in [0, 1] {
                mon.apply_pushed_load(&w, rank, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
            }
            mon.flush_pushed();
            let _ = publish_poll_under(
                &mon,
                &w,
                polled_with_load(2, &[1, 2], 10, 64, 1000),
                t0 + Duration::from_secs(2),
                None,
            )
            .unwrap();
            assert!(!mon.has_receipt(w.url(), 2), "{url}");

            mon.apply_pushed_load(
                &w,
                3,
                &masked_record(10, 64, Some(2), Some(0b1100)),
                t0 + Duration::from_secs(3),
            );
            mon.flush_pushed();
            mon.apply_pushed_load(
                &w,
                3,
                &masked_record(10, 64, Some(2), Some(0b1100)),
                t0 + Duration::from_secs(4),
            );
            assert_eq!(
                mon.poll_mode_for(&w, t0 + Duration::from_secs(5), interval),
                PollMode::Fallback,
                "{url}"
            );

            if exit_by_push {
                mon.apply_pushed_load(
                    &w,
                    2,
                    &masked_record(10, 64, Some(2), Some(0b1100)),
                    t0 + Duration::from_secs(6),
                );
            } else {
                let _ = publish_poll_under(
                    &mon,
                    &w,
                    polled_with_load(1, &[3], 10, 64, 1000),
                    t0 + Duration::from_secs(6),
                    None,
                )
                .unwrap();
            }
            assert_eq!(
                mon.poll_mode_for(&w, t0 + Duration::from_secs(7), interval),
                PollMode::Suppressed,
                "{url}"
            );
        }
    }

    fn versioned_monitor() -> (Arc<WorkerRegistry>, Arc<AtomicUsize>, Arc<WorkerMonitor>) {
        struct Writer(Arc<WorkerRegistry>, Arc<AtomicUsize>);
        impl OverloadWriter for Writer {
            fn version(&self) -> Option<(u64, u64)> {
                Some((self.1.load(Ordering::Relaxed) as u64, 1))
            }
            fn write(&self, w: &Arc<dyn Worker>, ov: bool, _: (u64, u64)) -> bool {
                self.0.set_worker_overloaded(w, ov)
            }
        }
        impl LoadConsumer for Writer {
            fn needs_loads(&self) -> bool {
                false
            }
            fn reconcile_in_flight(&self, _: &dyn Worker) {}
            fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
                Some(self)
            }
        }
        let reg = Arc::new(WorkerRegistry::new());
        let gen = Arc::new(AtomicUsize::new(1));
        let mon = Arc::new(WorkerMonitor::new(
            Arc::clone(&reg),
            Arc::new(Writer(Arc::clone(&reg), Arc::clone(&gen))),
            1,
            false,
            false,
        ));
        (reg, gen, mon)
    }

    #[tokio::test]
    async fn dp_rank_mask_newer_generation_poll_remap_drops_older_generation_rank() {
        let (reg, gen, mon) = versioned_monitor();
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        for (url, flush_first) in [
            ("grpc://mask-v2-poll-remap-flushed.invalid:50051", true),
            ("grpc://mask-v2-poll-remap-unflushed.invalid:50051", false),
        ] {
            gen.store(1, Ordering::Relaxed);
            let w = reg_worker(&reg, url, vllm);
            mon.apply_pushed_load(&w, 0, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
            if flush_first {
                mon.flush_pushed();
            }

            gen.store(2, Ordering::Relaxed);
            let got = publish_poll_under(
                &mon,
                &w,
                polled_with_load(1, &[2], 10, 64, 1000),
                t0,
                Some((2, 1)),
            )
            .unwrap();
            assert_eq!(rank_ids_of(&got), [2], "{url}");
            assert_eq!(shape(&got), (1, 1, true), "{url}");
            assert_eq!(w.max_running_requests(), Some(64), "{url}");
            assert!(!mon.has_receipt(w.url(), 0), "{url}");

            mon.apply_pushed_load(&w, 2, &masked_record(10, 64, Some(1), Some(0b0100)), t0);
            mon.flush_pushed();
            let after_stale = publish_poll_under(
                &mon,
                &w,
                polled_with_load(1, &[0], 10, 64, 1000),
                t0 + Duration::from_secs(1),
                Some((1, 1)),
            )
            .unwrap();
            assert_eq!(rank_ids_of(&after_stale), [2], "{url}");
            assert_eq!(w.max_running_requests(), Some(64), "{url}");
        }
    }

    #[tokio::test]
    async fn dp_rank_mask_delayed_push_cannot_clear_newer_same_generation_exclusion() {
        let (reg, gen, mon) = versioned_monitor();
        let t0 = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://mask-v2-excl-delay.invalid:50051", vllm);
        mon.apply_pushed_load(&w, 0, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
        mon.flush_pushed();
        assert_eq!(w.max_running_requests(), None);

        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(2, &[1], 10, 64, 1000),
            t0 + Duration::from_secs(2),
            Some((1, 1)),
        )
        .unwrap();
        assert_eq!(w.max_running_requests(), None);

        gen.store(2, Ordering::Relaxed);
        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(2, &[0], 10, 64, 1000),
            t0 + Duration::from_secs(3),
            Some((2, 1)),
        )
        .unwrap();
        assert_eq!(w.max_running_requests(), None);

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        assert_eq!(w.max_running_requests(), None);

        gen.store(1, Ordering::Relaxed);
        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(4),
        );
        mon.flush_pushed();
        assert_eq!(w.max_running_requests(), None);

        gen.store(2, Ordering::Relaxed);
        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(4),
        );
        mon.flush_pushed();
        assert_eq!(w.max_running_requests(), Some(128));
    }

    #[tokio::test]
    async fn dp_rank_mask_older_generation_retained_receipt_does_not_suppress_newer_fallback() {
        let (reg, gen, mon) = versioned_monitor();
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        let w = reg_worker(&reg, "grpc://mask-v1-receipt-v2-fb.invalid:50051", ov_vllm);
        gen.store(1, Ordering::Relaxed);
        mon.apply_pushed_load(
            &w,
            2,
            &masked_record(10, 64, Some(2), Some(0b1100)),
            t0 + Duration::from_secs(2),
        );
        mon.flush_pushed();

        gen.store(2, Ordering::Relaxed);
        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        assert!(mon.has_receipt(w.url(), 2));
        assert!(!w.is_overloaded());

        let mut fb = polled_with_load(2, &[1, 2], 10, 64, 1000);
        fb.loads[1].num_waiting_reqs = 20;
        let _ = publish_poll_under(&mon, &w, fb, t0 + Duration::from_secs(1), Some((2, 1)));
        assert!(w.is_overloaded());

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(4),
        );
        mon.flush_pushed();
        assert!(w.is_overloaded());
        let kept = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&kept), [1, 2]);

        let w2 = reg_worker(&reg, "grpc://mask-v2-receipt-v2-fb.invalid:50051", ov_vllm);
        mon.apply_pushed_load(
            &w2,
            2,
            &masked_record(10, 64, Some(2), Some(0b1100)),
            t0 + Duration::from_secs(2),
        );
        mon.apply_pushed_load(
            &w2,
            1,
            &masked_record(10, 64, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        let mut stale_fb = polled_with_load(2, &[1, 2], 10, 64, 1000);
        stale_fb.loads[1].num_waiting_reqs = 20;
        let _ = publish_poll_under(
            &mon,
            &w2,
            stale_fb,
            t0 + Duration::from_secs(1),
            Some((2, 1)),
        );
        assert!(!w2.is_overloaded());
    }

    #[tokio::test]
    async fn dp_rank_mask_width_only_poll_allows_unhinted_overload_push_and_keeps_floor() {
        let (reg, gen, mon) = versioned_monitor();
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        let w = reg_worker(
            &reg,
            "grpc://mask-empty4-unhinted-ov.invalid:50051",
            ov_vllm,
        );
        mon.apply_pushed_load(&w, 0, &masked_record(10, 64, Some(1), Some(0b0001)), t0);
        mon.flush_pushed();
        assert!(!w.is_overloaded());
        assert_eq!(w.max_running_requests(), Some(64));

        let _ = publish_poll_under(
            &mon,
            &w,
            dp_poll(4, &[], 0),
            t0 + Duration::from_secs(2),
            Some((1, 1)),
        );
        assert!(!w.is_overloaded());

        let mut hot = masked_record(10, 48, None, None);
        hot.waiting_requests = 20;
        mon.apply_pushed_load(&w, 0, &hot, t0 + Duration::from_secs(1));
        mon.flush_pushed();
        assert!(w.is_overloaded());
        let after = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(shape(&after), (1, 4, false));
        assert_eq!(w.max_running_requests(), Some(64));

        let w2 = reg_worker(
            &reg,
            "grpc://mask-empty4-unhinted-stale.invalid:50051",
            ov_vllm,
        );
        mon.apply_pushed_load(&w2, 0, &masked_record(10, 64, Some(1), Some(0b0001)), t0);
        mon.flush_pushed();
        gen.store(2, Ordering::Relaxed);
        let _ = publish_poll_under(
            &mon,
            &w2,
            dp_poll(4, &[], 0),
            t0 + Duration::from_secs(1),
            Some((2, 1)),
        );
        gen.store(1, Ordering::Relaxed);
        mon.apply_pushed_load(&w2, 0, &hot, t0 + Duration::from_secs(3));
        mon.flush_pushed();
        assert!(!w2.is_overloaded());
        assert_eq!(
            shape(&mon.pushed_reports.lock()[w2.url()].report),
            (1, 4, false)
        );
    }

    #[tokio::test]
    async fn dp_rank_mask_nonempty_poll_after_empty_blocks_delayed_unhinted_push() {
        let (reg, gen, mon) = versioned_monitor();
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        let w = reg_worker(
            &reg,
            "grpc://mask-empty-then-partial-delay.invalid:50051",
            ov_vllm,
        );
        mon.apply_pushed_load(&w, 0, &masked_record(10, 64, Some(1), Some(0b0001)), t0);
        mon.flush_pushed();
        let _ = publish_poll_under(
            &mon,
            &w,
            dp_poll(0, &[], 0),
            t0 + Duration::from_secs(1),
            Some((1, 1)),
        );
        let mut hot_poll = polled_with_load(2, &[0], 10, 64, 1000);
        hot_poll.loads[0].num_waiting_reqs = 20;
        let _ = publish_poll_under(
            &mon,
            &w,
            hot_poll.clone(),
            t0 + Duration::from_secs(3),
            Some((1, 1)),
        );
        assert!(w.is_overloaded());

        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 48, None, None),
            t0 + Duration::from_secs(2),
        );
        mon.flush_pushed();
        assert!(w.is_overloaded());

        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 48, None, None),
            t0 + Duration::from_secs(4),
        );
        mon.flush_pushed();
        assert!(!w.is_overloaded());
        let after = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(shape(&after), (1, 2, false));

        let mut spec2 = WorkerSpec::new("grpc://mask-empty-then-partial-v2.invalid:50051");
        spec2.connection_mode = ConnectionMode::Grpc;
        spec2.runtime_type = RuntimeType::Vllm;
        spec2.dp_size = Some(2);
        let w2: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(spec2)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
                .build(),
        );
        w2.set_status(WorkerStatus::Ready);
        reg.register(Arc::clone(&w2)).unwrap();
        mon.apply_pushed_load(&w2, 0, &masked_record(10, 64, Some(1), Some(0b0001)), t0);
        mon.flush_pushed();
        let _ = publish_poll_under(
            &mon,
            &w2,
            dp_poll(0, &[], 0),
            t0 + Duration::from_secs(1),
            Some((1, 1)),
        );
        let _ = publish_poll_under(
            &mon,
            &w2,
            hot_poll.clone(),
            t0 + Duration::from_secs(3),
            Some((1, 1)),
        );
        assert!(w2.is_overloaded());
        mon.apply_pushed_load(
            &w2,
            0,
            &masked_record(10, 48, None, None),
            t0 + Duration::from_secs(2),
        );
        mon.flush_pushed();
        assert!(w2.is_overloaded());
        gen.store(2, Ordering::Relaxed);
        let _ = publish_poll_under(
            &mon,
            &w2,
            hot_poll,
            t0 + Duration::from_secs(1),
            Some((2, 1)),
        );
        assert!(w2.is_overloaded());
        gen.store(1, Ordering::Relaxed);
        mon.apply_pushed_load(
            &w2,
            0,
            &masked_record(10, 48, None, None),
            t0 + Duration::from_secs(5),
        );
        mon.flush_pushed();
        assert!(w2.is_overloaded());
    }

    #[tokio::test]
    async fn dp_rank_mask_same_generation_poll_clears_newer_asked_exclusion() {
        let (reg, gen, mon) = versioned_monitor();
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        let w = reg_worker(&reg, "grpc://mask-excl-completion.invalid:50051", ov_vllm);
        mon.apply_pushed_load(&w, 0, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
        mon.flush_pushed();

        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(2, &[1], 10, 64, 1000),
            t0 + Duration::from_secs(2),
            Some((1, 1)),
        );
        assert!(!w.is_overloaded());

        let mut hot = polled_with_load(2, &[0, 1], 10, 64, 1000);
        hot.loads[0].num_waiting_reqs = 20;
        let _ = publish_poll_under(&mon, &w, hot, t0 + Duration::from_secs(1), Some((1, 1)));
        assert!(w.is_overloaded());

        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_millis(1500),
        );
        mon.flush_pushed();
        assert!(w.is_overloaded());

        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        assert!(!w.is_overloaded());

        let w2 = reg_worker(
            &reg,
            "grpc://mask-poll-floor-restore.invalid:50051",
            ov_vllm,
        );
        mon.apply_pushed_load(&w2, 0, &masked_record(10, 64, Some(3), Some(0b0111)), t0);
        mon.flush_pushed();
        let _ = publish_poll_under(
            &mon,
            &w2,
            polled_with_load(3, &[1], 10, 64, 1000),
            t0 + Duration::from_secs(2),
            Some((1, 1)),
        );
        let mut hot3 = polled_with_load(3, &[0, 1, 2], 10, 64, 1000);
        hot3.loads[1].num_waiting_reqs = 20;
        hot3.loads[2].num_waiting_reqs = 20;
        let _ = publish_poll_under(&mon, &w2, hot3, t0 + Duration::from_secs(1), Some((1, 1)));
        assert!(w2.is_overloaded());
        for rank in [1, 2] {
            mon.apply_pushed_load(
                &w2,
                rank,
                &masked_record(10, 64, Some(3), Some(0b0111)),
                t0 + Duration::from_millis(1500),
            );
        }
        mon.flush_pushed();
        assert!(w2.is_overloaded());
        let kept2 = mon.load_state.snapshot().get(w2.url()).unwrap().clone();
        assert_eq!(kept2.loads[1].num_waiting_reqs, 20);
        assert_eq!(kept2.loads[2].num_waiting_reqs, 20);
        for rank in [1, 2] {
            mon.apply_pushed_load(
                &w2,
                rank,
                &masked_record(10, 64, Some(3), Some(0b0111)),
                t0 + Duration::from_secs(3),
            );
        }
        mon.flush_pushed();
        assert!(!w2.is_overloaded());

        let w3 = reg_worker(
            &reg,
            "grpc://mask-cross-gen-excl-completion.invalid:50051",
            ov_vllm,
        );
        mon.apply_pushed_load(&w3, 0, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
        mon.flush_pushed();
        gen.store(2, Ordering::Relaxed);
        let _ = publish_poll_under(
            &mon,
            &w3,
            polled_with_load(2, &[1], 10, 64, 1000),
            t0 + Duration::from_secs(2),
            Some((2, 1)),
        );
        let mut hot_v2 = polled_with_load(2, &[0, 1], 10, 64, 1000);
        hot_v2.loads[0].num_waiting_reqs = 20;
        let _ = publish_poll_under(&mon, &w3, hot_v2, t0 + Duration::from_secs(1), Some((2, 1)));
        assert!(w3.is_overloaded());
        mon.apply_pushed_load(
            &w3,
            0,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_millis(1500),
        );
        mon.flush_pushed();
        assert!(w3.is_overloaded());
        mon.apply_pushed_load(
            &w3,
            0,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        assert!(!w3.is_overloaded());
    }

    #[tokio::test]
    async fn dp_rank_mask_older_generation_poll_preserves_newer_generation_exclusion() {
        let (reg, gen, mon) = versioned_monitor();
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        let w = reg_worker(&reg, "grpc://mask-excl-stale-gen.invalid:50051", ov_vllm);
        for rank in [0, 1] {
            mon.apply_pushed_load(&w, rank, &masked_record(10, 64, Some(2), Some(0b0011)), t0);
        }
        mon.flush_pushed();
        assert!(!w.is_overloaded());

        gen.store(2, Ordering::Relaxed);
        let _ = publish_poll_under(
            &mon,
            &w,
            polled_with_load(2, &[0], 10, 64, 1000),
            t0 + Duration::from_secs(1),
            Some((2, 1)),
        );
        assert!(!w.is_overloaded());

        let mut stale_hot = polled_with_load(2, &[0, 1], 10, 64, 1000);
        stale_hot.loads[1].num_waiting_reqs = 20;
        let got = publish_poll_under(
            &mon,
            &w,
            stale_hot,
            t0 + Duration::from_secs(2),
            Some((1, 1)),
        )
        .unwrap();
        assert!(!w.is_overloaded());
        assert!(got.loads[1].verdict_excluded);

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_millis(500),
        );
        mon.flush_pushed();
        let still = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert!(still.loads[1].verdict_excluded);

        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0011)),
            t0 + Duration::from_secs(4),
        );
        mon.flush_pushed();
        let cleared = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert!(!cleared.loads[1].verdict_excluded);
    }

    #[tokio::test]
    async fn dp_rank_mask_older_same_generation_push_does_not_overwrite_sample_or_receipt() {
        let (reg, _gen, mon) = versioned_monitor();
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        let w = reg_worker(&reg, "grpc://mask-older-push-rcpt.invalid:50051", ov_vllm);
        let mut hot = masked_record(10, 64, Some(1), Some(0b0001));
        hot.waiting_requests = 20;
        mon.apply_pushed_load(&w, 0, &hot, t0 + Duration::from_secs(3));
        mon.flush_pushed();
        assert!(w.is_overloaded());

        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 64, Some(1), Some(0b0001)),
            t0 + Duration::from_secs(1),
        );
        mon.flush_pushed();
        assert!(w.is_overloaded());

        let idle_poll = polled_with_load(1, &[0], 10, 64, 1000);
        let _ = publish_poll_under(
            &mon,
            &w,
            idle_poll,
            t0 + Duration::from_secs(2),
            Some((1, 1)),
        );
        assert!(w.is_overloaded());

        mon.apply_pushed_load(
            &w,
            0,
            &masked_record(10, 64, Some(1), Some(0b0001)),
            t0 + Duration::from_secs(4),
        );
        mon.flush_pushed();
        assert!(!w.is_overloaded());
    }

    #[tokio::test]
    async fn dp_rank_mask_missing_row_push_older_than_retained_receipt_is_rejected() {
        let (reg, gen, mon) = versioned_monitor();
        let t0 = Instant::now();
        let ov_vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .overload(OverloadUpdate {
                    waiting_requests: Some(8),
                    token_usage: None,
                })
        };

        let w = reg_worker(
            &reg,
            "grpc://mask-missing-row-stale-rcpt.invalid:50051",
            ov_vllm,
        );
        gen.store(2, Ordering::Relaxed);
        mon.apply_pushed_load(
            &w,
            2,
            &masked_record(10, 64, Some(2), Some(0b1100)),
            t0 + Duration::from_secs(2),
        );
        mon.apply_pushed_load(
            &w,
            1,
            &masked_record(10, 64, Some(2), Some(0b0110)),
            t0 + Duration::from_secs(3),
        );
        mon.flush_pushed();
        assert!(mon.has_receipt(w.url(), 2));

        mon.apply_pushed_load(&w, 2, &masked_record(10, 64, Some(2), Some(0b0110)), t0);
        mon.flush_pushed();
        let kept = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert_eq!(rank_ids_of(&kept), [1]);
        assert_eq!(shape(&kept), (1, 2, false));
        assert_eq!(w.max_running_requests(), None);
        let mut stale_fb = polled_with_load(2, &[1, 2], 10, 64, 1000);
        stale_fb.loads[1].num_waiting_reqs = 20;
        let _ = publish_poll_under(
            &mon,
            &w,
            stale_fb,
            t0 + Duration::from_secs(1),
            Some((2, 1)),
        );
        assert!(!w.is_overloaded());

        gen.store(1, Ordering::Relaxed);
        let mut hot = masked_record(10, 64, Some(2), Some(0b0110));
        hot.waiting_requests = 20;
        mon.apply_pushed_load(&w, 2, &hot, t0 + Duration::from_secs(5));
        mon.flush_pushed();
        assert!(!w.is_overloaded());

        gen.store(3, Ordering::Relaxed);
        mon.apply_pushed_load(&w, 2, &hot, t0);
        mon.flush_pushed();
        assert!(w.is_overloaded());
    }

    #[derive(Debug)]
    struct SwitchableReaders(Arc<AtomicBool>);

    impl LoadConsumer for SwitchableReaders {
        fn needs_loads(&self) -> bool {
            self.0.load(Ordering::Relaxed)
        }

        fn reconcile_in_flight(&self, _worker: &dyn Worker) {}
    }

    #[derive(Debug)]
    struct GatedBackend {
        answer: WorkerLoadResponse,
        started: Arc<Notify>,
        release: Arc<Notify>,
    }

    fn unscripted_rpc<T>() -> Result<T, tonic::Status> {
        Err(tonic::Status::unimplemented("unscripted"))
    }

    #[async_trait::async_trait]
    impl EngineConnection for GatedBackend {
        fn carries_admin_calls(&self) -> bool {
            false
        }
        fn is_alive(&self) -> bool {
            true
        }
        async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
            unscripted_rpc()
        }
        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            self.started.notify_one();
            self.release.notified().await;
            Ok(self.answer.clone())
        }
        async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
            unscripted_rpc()
        }
        async fn start_profile(
            &self,
            _options: &ProfileOptions,
        ) -> Result<AdminAnswer, tonic::Status> {
            unscripted_rpc()
        }
        async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
            unscripted_rpc()
        }
        async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            unscripted_rpc()
        }
        async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            unscripted_rpc()
        }
        async fn subscribe_kv_events(
            &self,
            _start_seq: u64,
        ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
            unscripted_rpc()
        }
        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
            unscripted_rpc()
        }
    }

    #[async_trait::async_trait]
    impl LoadSource for GatedBackend {
        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            self.started.notify_one();
            self.release.notified().await;
            Ok(self.answer.clone())
        }
    }

    #[derive(Debug)]
    struct GatedConnector(Arc<GatedBackend>);

    #[async_trait::async_trait]
    impl EngineConnector for GatedConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
            Ok(Arc::clone(&self.0) as Arc<dyn EngineConnection>)
        }
        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("grpc or http only".to_string())
        }
        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
        async fn http_load_source(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Option<Arc<dyn LoadSource>> {
            Some(Arc::clone(&self.0) as Arc<dyn LoadSource>)
        }
    }

    fn gated_worker(
        url: &str,
        mode: ConnectionMode,
        overload: OverloadUpdate,
        answer: WorkerLoadResponse,
    ) -> (Arc<dyn Worker>, Arc<Notify>, Arc<Notify>) {
        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let backend = Arc::new(GatedBackend {
            answer,
            started: Arc::clone(&started),
            release: Arc::clone(&release),
        });
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(mode)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new("m"))
                .overload(overload)
                .engine_connector(Arc::new(GatedConnector(backend)) as Arc<dyn EngineConnector>)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        (worker, started, release)
    }

    fn waiting_answer(waiting: i32) -> WorkerLoadResponse {
        WorkerLoadResponse {
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_waiting_reqs: waiting,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[tokio::test(start_paused = true)]
    async fn retire_pushed_loads_fences_in_flight_poll_across_load_free_reload() {
        let registry = Arc::new(WorkerRegistry::new());
        let needs_loads = Arc::new(AtomicBool::new(true));
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(SwitchableReaders(Arc::clone(&needs_loads))),
            60,
            false,
            true,
        ));
        let (worker, started, release) = gated_worker(
            "grpc://delayed-poll-retire.invalid:50051",
            ConnectionMode::Grpc,
            OverloadUpdate::default(),
            host_answer(9),
        );
        registry.register(Arc::clone(&worker)).unwrap();

        let group_key = WorkerGroupKey {
            model_id: "m".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        let mut open = OpenFetches::new(&monitor);
        let interval = Duration::from_secs(60);
        let poll_fut = async {
            poll_group(
                &monitor,
                &group_key,
                interval,
                Instant::now(),
                &mut open,
                Some(tokio::time::Instant::now() + Duration::from_millis(50)),
                None,
            )
            .await;
            poll_group(
                &monitor,
                &group_key,
                interval,
                Instant::now(),
                &mut open,
                None,
                None,
            )
            .await;
        };
        let drive_fut = async {
            started.notified().await;
            tokio::time::advance(Duration::from_millis(60)).await;
            tokio::task::yield_now().await;

            monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(2, 0), Instant::now());
            monitor.flush_pushed();
            assert!(monitor.load_snapshot().get(worker.url()).is_some());

            needs_loads.store(false, Ordering::Relaxed);
            monitor.retire_pushed_loads(&worker);
            assert!(monitor.load_snapshot().get(worker.url()).is_none());

            release.notify_one();
        };
        tokio::join!(poll_fut, drive_fut);

        assert!(
            monitor.load_snapshot().get(worker.url()).is_none(),
            "delayed pre-retirement GetLoads answer must not restore withdrawn report"
        );
        let fleet = WorkerManager::fleet_loads(&registry, &monitor.load_snapshot(), None, "test");
        assert!(fleet.loads.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn retire_pushed_loads_keeps_unrelated_http_and_same_group_polls() {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let overload = OverloadUpdate {
            waiting_requests: Some(5),
            token_usage: None,
        };
        let (load_free, free_started, free_release) = gated_worker(
            "grpc://load-free-retire.invalid:50051",
            ConnectionMode::Grpc,
            OverloadUpdate::default(),
            host_answer(1),
        );
        let (guarded_grpc, grpc_started, grpc_release) = gated_worker(
            "grpc://guarded-peer.invalid:50051",
            ConnectionMode::Grpc,
            overload,
            waiting_answer(9),
        );
        let (guarded_http, http_started, http_release) = gated_worker(
            "http://guarded-http.invalid:8000",
            ConnectionMode::Http,
            overload,
            waiting_answer(9),
        );
        for w in [&load_free, &guarded_grpc, &guarded_http] {
            registry.register(Arc::clone(w)).unwrap();
        }

        let grpc_group = WorkerGroupKey {
            model_id: "m".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        let http_group = WorkerGroupKey {
            model_id: "m".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        let interval = Duration::from_secs(60);
        let mut grpc_open = OpenFetches::new(&monitor);
        let mut http_open = OpenFetches::new(&monitor);

        let grpc_fut = poll_group(
            &monitor,
            &grpc_group,
            interval,
            Instant::now(),
            &mut grpc_open,
            None,
            None,
        );
        let http_fut = poll_group(
            &monitor,
            &http_group,
            interval,
            Instant::now(),
            &mut http_open,
            None,
            None,
        );
        let drive_fut = async {
            tokio::join!(
                free_started.notified(),
                grpc_started.notified(),
                http_started.notified()
            );
            monitor.retire_pushed_loads(&load_free);
            free_release.notify_one();
            grpc_release.notify_one();
            http_release.notify_one();
        };
        tokio::join!(grpc_fut, http_fut, drive_fut);

        assert!(
            monitor.load_snapshot().get(load_free.url()).is_none(),
            "retired worker's own in-flight poll must be fenced"
        );
        assert!(
            monitor.load_snapshot().get(guarded_http.url()).is_some(),
            "retiring another worker must not discard an overload-protected HTTP worker's poll"
        );
        assert!(guarded_http.is_overloaded());
        assert!(
            monitor.load_snapshot().get(guarded_grpc.url()).is_some(),
            "retiring a peer must not discard a same-group overload-protected worker's poll"
        );
        assert!(guarded_grpc.is_overloaded());

        monitor.retire_pushed_loads(&guarded_http);
        assert!(
            monitor.load_snapshot().get(guarded_http.url()).is_some(),
            "reconciling a polled overload-protected HTTP worker must keep its polled load"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn retire_pushed_loads_keeps_in_flight_poll_for_enabled_poll_only_http_worker() {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let overload = OverloadUpdate {
            waiting_requests: Some(5),
            token_usage: None,
        };
        let (guarded_http, http_started, http_release) = gated_worker(
            "http://in-flight-reconcile-http.invalid:8000",
            ConnectionMode::Http,
            overload,
            waiting_answer(9),
        );
        let (guarded_grpc, grpc_started, grpc_release) = gated_worker(
            "grpc://in-flight-reconcile-grpc.invalid:50051",
            ConnectionMode::Grpc,
            overload,
            waiting_answer(9),
        );
        for w in [&guarded_http, &guarded_grpc] {
            registry.register(Arc::clone(w)).unwrap();
        }

        let http_group = WorkerGroupKey {
            model_id: "m".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        let grpc_group = WorkerGroupKey {
            model_id: "m".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        let interval = Duration::from_secs(60);
        let mut http_open = OpenFetches::new(&monitor);
        let mut grpc_open = OpenFetches::new(&monitor);

        let http_fut = poll_group(
            &monitor,
            &http_group,
            interval,
            Instant::now(),
            &mut http_open,
            None,
            None,
        );
        let grpc_fut = poll_group(
            &monitor,
            &grpc_group,
            interval,
            Instant::now(),
            &mut grpc_open,
            None,
            None,
        );
        let drive_fut = async {
            tokio::join!(http_started.notified(), grpc_started.notified());
            monitor.retire_pushed_loads(&guarded_http);
            monitor.retire_pushed_loads(&guarded_grpc);
            http_release.notify_one();
            grpc_release.notify_one();
        };
        tokio::join!(http_fut, grpc_fut, drive_fut);

        {
            let snap = monitor.load_snapshot();
            let http_sample = snap.sample_for(&guarded_http).expect(
                "reconciling a still-enabled poll-only HTTP worker must preserve its in-flight load answer",
            );
            assert_eq!(http_sample.load.total_waiting_reqs(), 9);
            assert!(
                guarded_http.is_overloaded(),
                "preserved HTTP load answer of 9 waiting requests must trip overload threshold 5"
            );
            let grpc_sample = snap.sample_for(&guarded_grpc).expect(
                "reconciling a still-enabled poll-only gRPC worker must preserve its in-flight load answer",
            );
            assert_eq!(grpc_sample.load.total_waiting_reqs(), 9);
            assert!(
                guarded_grpc.is_overloaded(),
                "preserved gRPC load answer of 9 waiting requests must trip overload threshold 5"
            );
        }

        guarded_http.set_status(WorkerStatus::NotReady);
        monitor.evict_worker_loads(&guarded_http);
        monitor.flush_pending_evictions();
        guarded_http.set_status(WorkerStatus::Ready);
        assert!(monitor.load_snapshot().sample_for(&guarded_http).is_none());
        assert!(!guarded_http.is_overloaded());

        let http_fut = poll_group(
            &monitor,
            &http_group,
            interval,
            Instant::now(),
            &mut http_open,
            None,
            None,
        );
        let drive_fut = async {
            http_started.notified().await;
            monitor.retire_pushed_loads(&guarded_http);
            http_release.notify_one();
        };
        tokio::join!(http_fut, drive_fut);

        let snap = monitor.load_snapshot();
        let recovered = snap.sample_for(&guarded_http).expect(
            "evicting a poll-only HTTP worker must not make a later no-op reconcile fence its in-flight poll",
        );
        assert_eq!(recovered.load.total_waiting_reqs(), 9);
        assert!(guarded_http.is_overloaded());
    }

    #[tokio::test(start_paused = true)]
    async fn retire_pushed_loads_fences_pre_retirement_poll_across_bounce_reload() {
        let registry = Arc::new(WorkerRegistry::new());
        let needs_loads = Arc::new(AtomicBool::new(true));
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(SwitchableReaders(Arc::clone(&needs_loads))),
            60,
            false,
            true,
        ));
        let (worker, started, release) = gated_worker(
            "grpc://bounce-reload-retire.invalid:50051",
            ConnectionMode::Grpc,
            OverloadUpdate::default(),
            host_answer(1),
        );
        registry.register(Arc::clone(&worker)).unwrap();

        let group_key = WorkerGroupKey {
            model_id: "m".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        let mut open = OpenFetches::new(&monitor);
        let interval = Duration::from_secs(60);
        let poll_fut = async {
            poll_group(
                &monitor,
                &group_key,
                interval,
                Instant::now(),
                &mut open,
                Some(tokio::time::Instant::now() + Duration::from_millis(50)),
                None,
            )
            .await;
            poll_group(
                &monitor,
                &group_key,
                interval,
                Instant::now(),
                &mut open,
                None,
                None,
            )
            .await;
        };
        let drive_fut = async {
            started.notified().await;
            tokio::time::advance(Duration::from_millis(60)).await;
            tokio::task::yield_now().await;

            needs_loads.store(false, Ordering::Relaxed);
            monitor.retire_pushed_loads(&worker);
            needs_loads.store(true, Ordering::Relaxed);

            release.notify_one();
        };
        tokio::join!(poll_fut, drive_fut);

        assert!(
            monitor.load_snapshot().get(worker.url()).is_none(),
            "pre-retirement poll must stay fenced even when needs_loads bounces back to true"
        );

        let next_poll = poll_group_once(&monitor, &group_key, interval, Instant::now());
        let next_drive = async {
            started.notified().await;
            release.notify_one();
        };
        tokio::join!(next_poll, next_drive);
        assert!(
            monitor.load_snapshot().get(worker.url()).is_some(),
            "a fresh poll started after retirement must publish normally"
        );
    }

    #[tokio::test]
    async fn retire_pushed_loads_fences_poll_between_begin_delivery_and_publish() {
        use std::sync::OnceLock;

        struct RetireOnFail {
            monitor: OnceLock<Arc<WorkerMonitor>>,
            target: Arc<dyn Worker>,
        }

        impl LoadSink for RetireOnFail {
            fn record(
                &self,
                _: &Arc<dyn Worker>,
                _: i32,
                _: &WorkerLoadResponse,
                _: Instant,
                _: Instant,
            ) {
            }
            fn poll_mode(&self, _: &Arc<dyn Worker>, _: Instant, _: Duration) -> PollMode {
                PollMode::Poll
            }
            fn report(&self, _: &[PolledMember<'_>], _: Instant) -> PolledRanks {
                PolledRanks::default()
            }
            fn report_empty(&self, _: &[PolledMember<'_>], _: Instant) -> Vec<i32> {
                Vec::new()
            }
            fn fetch_failed(&self, _: &[Arc<dyn Worker>], _: Instant) {
                if let Some(monitor) = self.monitor.get() {
                    monitor.retire_pushed_loads(&self.target);
                }
            }
            fn forget(&self, _: &Arc<dyn Worker>) {}
            fn reset(&self) {}
            fn needs_loads(&self) -> bool {
                false
            }
        }

        let registry = Arc::new(WorkerRegistry::new());
        let failed = reg_worker(&registry, "grpc://fail-trigger.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
        });
        let retired = reg_worker(&registry, "grpc://mid-delivery-retire.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
        });
        let kept = reg_worker(&registry, "grpc://mid-delivery-kept.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
        });
        let sink = Arc::new(RetireOnFail {
            monitor: OnceLock::new(),
            target: Arc::clone(&retired),
        });
        let monitor = Arc::new(WorkerMonitor::with_sink(
            Arc::clone(&registry),
            Arc::clone(&sink) as Arc<dyn LoadSink>,
            60,
            false,
            true,
        ));
        let _ = sink.monitor.set(Arc::clone(&monitor));

        let (run, started) = {
            let order = monitor.polls.lock();
            (order.run, order.retired)
        };
        let now = Instant::now();
        let workers = vec![Arc::clone(&failed), Arc::clone(&retired), Arc::clone(&kept)];
        assert!(monitor.publish_polled(
            run,
            "m",
            &workers,
            vec![
                PollAnswer::new(now, started, None, vec![(Arc::clone(&failed), None)]),
                PollAnswer::new(
                    now,
                    started,
                    None,
                    vec![(Arc::clone(&retired), Some(host_answer(1)))],
                ),
                PollAnswer::new(
                    now,
                    started,
                    None,
                    vec![(Arc::clone(&kept), Some(host_answer(1)))],
                ),
            ],
        ));
        assert!(
            monitor.load_snapshot().get(retired.url()).is_none(),
            "retirement between begin_delivery and pushed_reports must still fence target"
        );
        assert!(
            monitor.load_snapshot().get(kept.url()).is_some(),
            "unrelated worker in the same publish batch must still publish"
        );
    }

    #[tokio::test]
    async fn retire_pushed_loads_withdraws_temporarily_not_ready_worker_before_eviction_flush() {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Aware),
            60,
            false,
            true,
        ));
        let worker = reg_worker(&registry, "grpc://not-ready-retire.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
        });
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(5, 0), Instant::now());
        monitor.flush_pushed();
        assert!(monitor.load_snapshot().get(worker.url()).is_some());

        worker.set_status(WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        monitor.retire_pushed_loads(&worker);

        worker.set_status(WorkerStatus::Ready);
        monitor.flush_pending_evictions();

        assert!(
            monitor.load_snapshot().get(worker.url()).is_none(),
            "retirement while temporarily NotReady must withdraw report even if worker recovers before eviction flush"
        );
        let fleet = WorkerManager::fleet_loads(&registry, &monitor.load_snapshot(), None, "test");
        assert!(fleet.loads.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn retire_pushed_loads_fences_in_flight_poll_when_polls_turns_false() {
        #[derive(Debug)]
        struct SwitchablePolls(Arc<AtomicBool>);

        impl LoadConsumer for SwitchablePolls {
            fn needs_loads(&self) -> bool {
                true
            }
            fn polls(&self, _worker: &dyn Worker) -> bool {
                self.0.load(Ordering::Relaxed)
            }
            fn reconcile_in_flight(&self, _worker: &dyn Worker) {}
        }

        let registry = Arc::new(WorkerRegistry::new());
        let polls_enabled = Arc::new(AtomicBool::new(true));
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(SwitchablePolls(Arc::clone(&polls_enabled))),
            60,
            false,
            false,
        ));
        let (worker, started, release) = gated_worker(
            "grpc://polls-off-retire.invalid:50051",
            ConnectionMode::Grpc,
            OverloadUpdate::default(),
            host_answer(9),
        );
        registry.register(Arc::clone(&worker)).unwrap();

        let group_key = WorkerGroupKey {
            model_id: "m".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        let mut open = OpenFetches::new(&monitor);
        let interval = Duration::from_secs(60);
        let poll_fut = async {
            poll_group(
                &monitor,
                &group_key,
                interval,
                Instant::now(),
                &mut open,
                Some(tokio::time::Instant::now() + Duration::from_millis(50)),
                None,
            )
            .await;
            poll_group(
                &monitor,
                &group_key,
                interval,
                Instant::now(),
                &mut open,
                None,
                None,
            )
            .await;
        };
        let drive_fut = async {
            started.notified().await;
            tokio::time::advance(Duration::from_millis(60)).await;
            tokio::task::yield_now().await;

            polls_enabled.store(false, Ordering::Relaxed);
            monitor.retire_pushed_loads(&worker);
            release.notify_one();
        };
        tokio::join!(poll_fut, drive_fut);

        assert!(
            monitor.load_snapshot().get(worker.url()).is_none(),
            "disabling polls(worker) while a fetch is open must fence the stale poll answer"
        );

        polls_enabled.store(true, Ordering::Relaxed);
        let next_poll = poll_group_once(&monitor, &group_key, interval, Instant::now());
        let next_drive = async {
            started.notified().await;
            release.notify_one();
        };
        tokio::join!(next_poll, next_drive);
        assert!(
            monitor.load_snapshot().get(worker.url()).is_some(),
            "a fresh poll after polls(worker) re-enables must publish normally"
        );
    }

    #[tokio::test]
    async fn retire_pushed_loads_during_end_tick_does_not_repopulate_dp_rank_cache() {
        use std::sync::OnceLock;

        #[derive(Debug)]
        struct RetireOnReconcile {
            monitor: OnceLock<Arc<WorkerMonitor>>,
            target: Arc<dyn Worker>,
            fired: AtomicBool,
        }

        impl LoadConsumer for RetireOnReconcile {
            fn needs_loads(&self) -> bool {
                false
            }
            fn reconcile_in_flight(&self, _worker: &dyn Worker) {
                if !self.fired.swap(true, Ordering::Relaxed) {
                    if let Some(monitor) = self.monitor.get() {
                        monitor.retire_pushed_loads(&self.target);
                    }
                }
            }
        }

        let registry = Arc::new(WorkerRegistry::new());
        let worker = reg_worker(&registry, "grpc://dp-cache-retire.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
        });
        let consumer = Arc::new(RetireOnReconcile {
            monitor: OnceLock::new(),
            target: Arc::clone(&worker),
            fired: AtomicBool::new(false),
        });
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::clone(&consumer),
            60,
            false,
            true,
        ));
        let _ = consumer.monitor.set(Arc::clone(&monitor));

        let dp_response = WorkerLoadResponse {
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_used_tokens: 100,
                    max_total_num_tokens: 1000,
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_used_tokens: 50,
                    max_total_num_tokens: 1000,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (run, started) = {
            let order = monitor.polls.lock();
            (order.run, order.retired)
        };
        let now = Instant::now();
        assert!(monitor.publish_polled(
            run,
            "m",
            std::slice::from_ref(&worker),
            vec![PollAnswer::new(
                now,
                started,
                None,
                vec![(Arc::clone(&worker), Some(dp_response))],
            )],
        ));
        assert!(consumer.fired.load(Ordering::Relaxed));
        assert!(monitor.load_snapshot().get(worker.url()).is_none());
        assert_eq!(
            monitor
                .worker_load_manager
                .select_and_increment_lowest_dp_load(worker.as_ref(), 1),
            None,
            "retirement between snapshot publication and end_tick must not leave DP rank cache repopulated"
        );
    }

    #[tokio::test]
    async fn worker_monitor_stop_preserves_engine_stalled_on_wedged_worker() {
        use crate::common_proto::EngineLoad;

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let worker = reg_worker(&registry, "grpc://stop-keeps-stall.invalid:50051", |b| {
            b.connection_mode(ConnectionMode::Grpc)
        });
        let stalled = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };
        monitor.apply_pushed_load(&worker, 0, &stalled, Instant::now());
        let runtime = worker.runtime_state().expect("runtime");
        assert!(runtime.pushes_load_records());
        assert!(runtime.engine_stalled());
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));

        monitor.stop().await;
        assert!(!runtime.pushes_load_records());
        assert!(
            runtime.engine_stalled(),
            "WorkerMonitor::stop() must preserve engine_stalled"
        );
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::from_secs(30),
            Duration::from_secs(15),
        );
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Wedged),
            "drained wedged worker must not readmit after WorkerMonitor::stop()"
        );
    }

    #[tokio::test]
    async fn retire_pushed_loads_for_stale_handle_preserves_successor_state() {
        use crate::common_proto::EngineLoad;

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let url = "grpc://stale-direct-retire.invalid:50051";
        let old = reg_worker(&registry, url, |b| b.connection_mode(ConnectionMode::Grpc));
        let successor: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new("m"))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        successor.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::clone(&successor));

        let stalled = EngineLoad {
            running_requests: 4,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };
        monitor.apply_pushed_load(&successor, 0, &stalled, Instant::now());
        monitor.flush_pushed();
        let successor_rt = successor.runtime_state().expect("successor runtime");
        assert!(monitor.load_snapshot().get(url).is_some());
        assert!(monitor.has_receipt(url, 0));
        assert!(successor_rt.pushes_load_records());
        assert!(successor_rt.engine_stalled());

        monitor.retire_pushed_loads(&old);

        assert!(
            monitor.load_snapshot().get(url).is_some(),
            "stale handle retirement must not withdraw successor report"
        );
        assert!(
            monitor.has_receipt(url, 0),
            "stale handle retirement must not clear successor receipt"
        );
        assert!(
            successor_rt.pushes_load_records(),
            "stale handle retirement must not clear successor push marker"
        );
        assert!(
            successor_rt.engine_stalled(),
            "stale handle retirement must not clear successor engine_stalled"
        );
    }

    #[tokio::test]
    async fn a_late_record_of_a_replaced_worker_marks_no_pushed_loads_on_its_replacement() {
        use crate::common_proto::EngineLoad;

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let grpc = |b: BasicWorkerBuilder| b.connection_mode(ConnectionMode::Grpc);
        let record = EngineLoad {
            running_requests: 1,
            load_only: true,
            ..Default::default()
        };
        let push = |worker: &Arc<dyn Worker>| {
            monitor.apply_pushed_load(worker, 0, &record, Instant::now());
        };
        let marked =
            |worker: &Arc<dyn Worker>| worker.runtime_state().unwrap().pushes_load_records();
        let replaced_by = |url: &str, runtime: RuntimeType| {
            let old = reg_worker(&registry, url, |b| {
                grpc(b).runtime_type(RuntimeType::Sglang)
            });
            push(&old);
            assert!(marked(&old), "{url}: a registered worker's record marks it");
            let new: Arc<dyn Worker> = Arc::new(
                grpc(BasicWorkerBuilder::new(url))
                    .runtime_type(runtime)
                    .model(ModelCard::new("m"))
                    .build(),
            );
            (old, new)
        };

        // Another engine, whose stream pushes no records, with the registry swapped.
        let (old, new) = replaced_by("grpc://late-swapped.invalid:1", RuntimeType::Mlx);
        registry.register_or_replace(Arc::clone(&new));
        push(&old);
        assert!(
            !marked(&new),
            "a replaced worker's record is not its replacement's"
        );
        std::thread::sleep(Duration::from_millis(5));
        liveness::sweep_with(
            &new,
            Duration::ZERO,
            Duration::ZERO,
            Duration::from_millis(1),
        );
        assert_eq!(
            new.stall_reason(),
            None,
            "no record of its own ever stopped"
        );

        // The same with the runtime taken over and the registry not swapped yet.
        let (old, new) = replaced_by("grpc://late-taken-over.invalid:1", RuntimeType::Mlx);
        assert!(new.inherit_shared_state_from(&*old));
        assert!(registry.is_current_handle(&old));
        push(&old);
        assert!(!marked(&new), "another engine's record before the swap");

        // The same engine, whose replacement was added without a stream.
        let (old, new) = replaced_by("grpc://late-streamless.invalid:1", RuntimeType::Sglang);
        registry.register_or_replace(Arc::clone(&new));
        assert!(marked(&new), "the same engine's mark stays across the swap");
        monitor.retire_pushed_loads(&new);
        push(&old);
        assert!(
            !marked(&new),
            "a record behind the retirement of its stream"
        );
        push(&new);
        assert!(marked(&new), "the replacement's own record marks it");
    }

    #[tokio::test(start_paused = true)]
    async fn retire_pushed_loads_mid_listed_fences_disabled_worker_while_publishing_peer() {
        use std::sync::OnceLock;

        #[derive(Debug)]
        struct DisableFirstDuringListed {
            monitor: OnceLock<Arc<WorkerMonitor>>,
            workers: Mutex<Vec<Arc<dyn Worker>>>,
            armed: AtomicBool,
            first_seen: Mutex<Option<String>>,
            disabled: Mutex<Option<String>>,
        }

        impl DisableFirstDuringListed {
            fn arm(&self) {
                *self.first_seen.lock() = None;
                *self.disabled.lock() = None;
                self.armed.store(true, Ordering::SeqCst);
            }

            fn disabled_url(&self) -> Option<String> {
                self.disabled.lock().clone()
            }
        }

        impl LoadConsumer for DisableFirstDuringListed {
            fn needs_loads(&self) -> bool {
                true
            }

            fn polls(&self, worker: &dyn Worker) -> bool {
                if self.disabled.lock().as_deref() == Some(worker.url()) {
                    return false;
                }
                if self.armed.load(Ordering::SeqCst) {
                    let mut first = self.first_seen.lock();
                    match first.as_deref() {
                        None => {
                            *first = Some(worker.url().to_string());
                        }
                        Some(first_url) if first_url != worker.url() => {
                            let target_url = first_url.to_string();
                            drop(first);
                            self.armed.store(false, Ordering::SeqCst);
                            *self.disabled.lock() = Some(target_url.clone());
                            let target = self
                                .workers
                                .lock()
                                .iter()
                                .find(|w| w.url() == target_url)
                                .cloned()
                                .expect("first worker registered");
                            if let Some(monitor) = self.monitor.get() {
                                monitor.retire_pushed_loads(&target);
                            }
                        }
                        Some(_) => {}
                    }
                }
                true
            }

            fn reconcile_in_flight(&self, _worker: &dyn Worker) {}
        }

        let registry = Arc::new(WorkerRegistry::new());
        let consumer = Arc::new(DisableFirstDuringListed {
            monitor: OnceLock::new(),
            workers: Mutex::new(Vec::new()),
            armed: AtomicBool::new(false),
            first_seen: Mutex::new(None),
            disabled: Mutex::new(None),
        });
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::clone(&consumer),
            60,
            false,
            false,
        ));
        consumer.monitor.set(Arc::clone(&monitor)).unwrap();

        let (worker_a, started_a, release_a) = gated_worker(
            "grpc://mid-listed-a.invalid:50051",
            ConnectionMode::Grpc,
            OverloadUpdate::default(),
            waiting_answer(3),
        );
        let (worker_b, started_b, release_b) = gated_worker(
            "grpc://mid-listed-b.invalid:50051",
            ConnectionMode::Grpc,
            OverloadUpdate::default(),
            waiting_answer(5),
        );
        registry.register(Arc::clone(&worker_a)).unwrap();
        registry.register(Arc::clone(&worker_b)).unwrap();
        *consumer.workers.lock() = vec![Arc::clone(&worker_a), Arc::clone(&worker_b)];

        let group_key = WorkerGroupKey {
            model_id: "m".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        let interval = Duration::from_secs(60);

        // 1. Initial poll_group: A accepted by listed(), then disabled & retired while B is checked.
        consumer.arm();
        let poll_fut = poll_group_once(&monitor, &group_key, interval, Instant::now());
        let drive_fut = async {
            let _ = tokio::join!(started_a.notified(), started_b.notified());
            release_a.notify_one();
            release_b.notify_one();
        };
        tokio::join!(poll_fut, drive_fut);

        let disabled_url = consumer
            .disabled_url()
            .expect("second worker check must disable and retire first worker");
        let peer_url = if disabled_url == worker_a.url() {
            worker_b.url().to_string()
        } else {
            worker_a.url().to_string()
        };
        assert!(
            monitor.load_snapshot().get(&disabled_url).is_none(),
            "disabled worker retired mid-listed must not republish its load"
        );
        assert!(
            monitor.load_snapshot().get(&peer_url).is_some(),
            "enabled peer in the same group must still publish its load"
        );

        // 2. Late re-ask path inside poll_group: same mid-listed disable & retire ordering.
        *consumer.disabled.lock() = None;
        monitor.load_state.clear();
        let mut open = OpenFetches::new(&monitor);
        let earlier = Instant::now() - Duration::from_secs(1);
        let second_tick = Arc::new(Notify::new());
        let late_fut = async {
            // Start initial fetches that stay open past the first poll_group deadline.
            poll_group(
                &monitor,
                &group_key,
                interval,
                earlier,
                &mut open,
                Some(tokio::time::Instant::now() + Duration::from_millis(20)),
                None,
            )
            .await;
            second_tick.notify_one();
            // Second poll_group receives the late answers (asked < now) and re-asks via listed().
            poll_group(
                &monitor,
                &group_key,
                interval,
                Instant::now(),
                &mut open,
                Some(tokio::time::Instant::now() + Duration::from_secs(5)),
                None,
            )
            .await;
        };
        let peer_pub_before = Arc::new(Mutex::new(None::<u64>));
        let peer_pub_before_drive = Arc::clone(&peer_pub_before);
        let drive_late = async {
            let _ = tokio::join!(started_a.notified(), started_b.notified());
            tokio::time::advance(Duration::from_millis(30)).await;
            second_tick.notified().await;
            // Second poll_group reaches open.answers.next().await with no intermediate awaits.
            tokio::task::yield_now().await;
            // Arm before releasing the late answers so the re-ask's listed() triggers retirement.
            consumer.arm();
            release_a.notify_one();
            release_b.notify_one();
            let _ = tokio::join!(started_a.notified(), started_b.notified());
            let late_disabled_url = consumer
                .disabled_url()
                .expect("late re-ask listed() must disable and retire first worker");
            let late_peer = if late_disabled_url == worker_a.url() {
                &worker_b
            } else {
                &worker_a
            };
            let before = monitor
                .load_snapshot()
                .sample_for(late_peer)
                .expect("peer's late answer must be published before re-ask completes")
                .publication;
            *peer_pub_before_drive.lock() = Some(before);
            release_a.notify_one();
            release_b.notify_one();
        };
        tokio::join!(late_fut, drive_late);

        let late_disabled_url = consumer
            .disabled_url()
            .expect("late re-ask listed() must disable and retire first worker");
        let late_peer = if late_disabled_url == worker_a.url() {
            &worker_b
        } else {
            &worker_a
        };
        assert!(
            monitor.load_snapshot().get(&late_disabled_url).is_none(),
            "disabled worker retired mid-listed during late re-ask must not republish its load"
        );
        let pub_before = peer_pub_before
            .lock()
            .expect("captured peer publication before releasing re-asks");
        let pub_after = monitor
            .load_snapshot()
            .sample_for(late_peer)
            .expect("enabled peer must still publish during late re-ask")
            .publication;
        assert!(
            pub_after > pub_before,
            "enabled peer's late re-ask answer must advance publication ({pub_before} -> {pub_after})"
        );
    }

    #[tokio::test]
    async fn excluded_buffered_rank_does_not_retain_stale_busy_rank_after_failed_poll() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let now = Instant::now();
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };
        let w = reg_worker(&reg, "grpc://excluded-stale-retain.invalid:50051", vllm);

        let fresh_rank0 = masked_record(0, 64, Some(2), None);
        mon.apply_pushed_load_sent_by(
            &w,
            0,
            &fresh_rank0,
            now,
            now.checked_sub(Duration::from_secs(5))
                .expect("monotonic clock past 5s"),
        );
        mon.flush_pushed();

        let partial = polled_with_load(2, &[1], 0, 64, 1000);
        publish_poll_under(&mon, &w, partial, now + Duration::from_millis(1), None).unwrap();

        let mut stale_rank1 = masked_record(2, 64, Some(2), None);
        stale_rank1.age_ms = 35_000;
        mon.apply_pushed_load(&w, 1, &stale_rank1, now + Duration::from_millis(2));
        mon.flush_pushed();
        let published = mon.load_state.snapshot().get(w.url()).unwrap().clone();
        assert!(published.loads[0].verdict_excluded);
        assert_eq!(published.loads[1].num_running_reqs, 2);

        let run = mon.polls.lock().run;
        assert!(mon.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(&w),
            vec![PollAnswer::new(
                now + Duration::from_millis(3),
                0,
                None,
                vec![(Arc::clone(&w), None)],
            )],
        ));
        assert!(
            mon.load_snapshot().report_or_kept_for_worker(&w).is_none(),
            "failed poll must not retain 35s-old rank 1 work using excluded rank 0 freshness"
        );
    }

    #[tokio::test]
    async fn remap_union_window_is_transient_for_subsequent_partial_polls() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        let t1 = at + Duration::from_secs(1);
        let t2 = at + Duration::from_secs(2);
        let t3 = at + Duration::from_secs(3);
        let t4 = at + Duration::from_secs(4);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };
        let make_poll = |count, ranks: &[i32], running, window, unverified| {
            let mut poll = polled_with_load(count, ranks, running, window, 0);
            poll.dp_rank_count_unverified = unverified;
            poll
        };
        let pushed_record = |running, window| masked_record(running, window, Some(2), None);

        let w1 = reg_worker(&reg, "grpc://remap-transient-push.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w1, rank, &pushed_record(40, 64), at);
        }
        mon.flush_pushed();
        assert_eq!(w1.max_running_requests(), Some(128));
        for rank in [0, 1] {
            mon.apply_pushed_load(&w1, rank, &pushed_record(40, 64), t1);
        }
        mon.flush_pushed();
        let union = mon.load_snapshot();
        let union_sample = union.sample_for(&w1).unwrap();
        assert_eq!(shape(union_sample.load), (4, 4, true));
        assert_eq!(union_sample.running_window, Some(256));
        assert_eq!(w1.max_running_requests(), Some(128));

        let _ = publish_poll_under(&mon, &w1, make_poll(2, &[0, 1], 40, 64, true), t2, None);
        let partial = mon.load_snapshot();
        let partial_sample = partial.sample_for(&w1).unwrap();
        let partial_running: i32 = partial_sample
            .load
            .current_ranks()
            .map(|r| r.num_running_reqs)
            .sum();
        assert_eq!(shape(partial_sample.load), (2, 4, false));
        assert_eq!(partial_running, 80);
        assert_eq!(
            partial_sample.running_window,
            Some(128),
            "unverified 2/4 poll after pushed union must inherit 128, not 256"
        );

        let _ = publish_poll_under(&mon, &w1, make_poll(2, &[0, 1], 40, 64, false), t3, None);
        let settled = mon.load_snapshot();
        let settled_sample = settled.sample_for(&w1).unwrap();
        assert_eq!(shape(settled_sample.load), (2, 2, true));
        assert_eq!(settled_sample.running_window, Some(128));

        let w2 = reg_worker(&reg, "grpc://remap-transient-poll.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w2, rank, &pushed_record(40, 64), at);
        }
        mon.flush_pushed();
        for rank in [0, 1] {
            mon.apply_pushed_load(&w2, rank, &pushed_record(40, 64), t2);
        }
        let _ = publish_poll_under(&mon, &w2, make_poll(2, &[2, 3], 40, 64, false), t1, None);
        let raced = mon.load_snapshot();
        let raced_sample = raced.sample_for(&w2).unwrap();
        assert_eq!(shape(raced_sample.load), (4, 4, true));
        assert_eq!(raced_sample.running_window, Some(256));
        assert_eq!(w2.max_running_requests(), Some(128));

        let _ = publish_poll_under(&mon, &w2, make_poll(2, &[0, 1], 40, 64, true), t4, None);
        let after_race = mon.load_snapshot();
        let after_race_sample = after_race.sample_for(&w2).unwrap();
        assert_eq!(shape(after_race_sample.load), (2, 4, false));
        assert_eq!(
            after_race_sample.running_window,
            Some(128),
            "unverified 2/4 poll after poll-merged union must inherit 128, not 256"
        );

        let w3 = reg_worker(&reg, "grpc://remap-late-partial.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w3, rank, &pushed_record(50, 64), at);
        }
        mon.flush_pushed();
        for rank in [0, 1] {
            mon.apply_pushed_load(&w3, rank, &pushed_record(50, 64), t2);
        }
        mon.flush_pushed();
        let _ = publish_poll_under(&mon, &w3, make_poll(2, &[2], 50, 64, true), t1, None);
        let late = mon.load_snapshot();
        let late_sample = late.sample_for(&w3).unwrap();
        let late_running: i32 = late_sample
            .load
            .current_ranks()
            .map(|r| r.num_running_reqs)
            .sum();
        assert_eq!(shape(late_sample.load), (3, 4, false));
        assert_eq!(late_running, 150);
        assert_eq!(
            late_sample.running_window,
            Some(192),
            "late 3/4 poll-merged union pairs 192 with its three rows rather than 128"
        );
        let _ = publish_poll_under(&mon, &w3, make_poll(2, &[0, 1], 40, 64, true), t4, None);
        assert_eq!(
            mon.load_snapshot().sample_for(&w3).unwrap().running_window,
            Some(128)
        );

        let w4 = reg_worker(&reg, "grpc://remap-standalone-poll.invalid:50051", vllm);
        for rank in [0, 1] {
            mon.apply_pushed_load(&w4, rank, &pushed_record(10, 64), at);
        }
        mon.flush_pushed();
        let _ = publish_poll_under(
            &mon,
            &w4,
            make_poll(4, &[0, 1, 2, 3], 10, 64, false),
            t1,
            None,
        );
        assert_eq!(
            mon.load_snapshot().sample_for(&w4).unwrap().running_window,
            Some(256)
        );
        let _ = publish_poll_under(
            &mon,
            &w4,
            make_poll(4, &[0, 1, 2, 3], 10, 32, true),
            t2,
            None,
        );
        assert_eq!(
            mon.load_snapshot().sample_for(&w4).unwrap().running_window,
            Some(128)
        );
        let _ = publish_poll_under(&mon, &w4, make_poll(4, &[0, 1], 10, 32, true), t3, None);
        assert_eq!(
            mon.load_snapshot().sample_for(&w4).unwrap().running_window,
            Some(128),
            "standalone unverified 4/4 shrink must update retained window to 128"
        );
    }

    #[tokio::test]
    async fn buffered_decode_push_treats_changed_local_load_as_unknown_for_kv_mean() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let decode_worker = |url: &str| {
            let w = reg_worker(&reg, url, |b| {
                b.worker_type(WorkerType::Decode)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .models(vec![ModelCard::new("long-model")])
            });
            w.enable_load_timeline();
            w
        };
        let d0 = decode_worker("grpc://buf-decode-d0.invalid:50051");
        let d1 = decode_worker("grpc://buf-decode-d1.invalid:50051");

        d0.increment_load();
        for _ in 0..4 {
            d1.increment_load();
        }
        std::thread::sleep(Duration::from_millis(2));
        let t_anchor = Instant::now();
        std::thread::sleep(Duration::from_millis(2));
        for _ in 0..3 {
            d0.increment_load();
        }
        std::thread::sleep(Duration::from_millis(2));
        let t_fresh = Instant::now();

        let make_record = |running: u32, active: f64| crate::common_proto::EngineLoad {
            running_requests: running,
            max_running_requests: 64,
            dp_rank_count: Some(1),
            max_total_num_tokens: Some(1_000_000),
            token_usage: 0.9,
            active_token_usage: Some(active),
            ..Default::default()
        };
        let sent_by = t_anchor + PUSHED_ONE_WAY_MARGIN;
        let received_at = t_fresh + PUSHED_ONE_WAY_MARGIN;
        mon.apply_pushed_load_sent_by(&d0, 0, &make_record(1, 0.60), received_at, sent_by);
        mon.apply_pushed_load_sent_by(&d1, 0, &make_record(4, 0.60), received_at, sent_by);
        mon.flush_pushed();

        let snap = mon.load_snapshot();
        assert_eq!(
            snap.decode_active_kv_mean("long-model"),
            150_000,
            "buffered decode push after 1 -> 4 local load growth must keep clean peer mean at 150k"
        );
        let (_, sampled_at, local_at_sample, fresh) = snap
            .report_fresh_for_worker(&d0)
            .expect("d0 published via monitor");
        assert_eq!(sampled_at, t_anchor);
        assert_eq!(local_at_sample, Some(1));
        assert_eq!(fresh, Some([Some(t_fresh)].as_slice()));
    }

    #[tokio::test]
    async fn same_rank_refresh_without_width_keeps_verified_capacity_increase() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        let t1 = at + Duration::from_secs(1);
        let t2 = at + Duration::from_secs(2);
        let t3 = at + Duration::from_secs(3);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };
        let make_poll = |count, ranks: &[i32], running, window, unverified| {
            let mut poll = polled_with_load(count, ranks, running, window, 0);
            poll.dp_rank_count_unverified = unverified;
            poll
        };

        for (url, race_ranks, race_width) in [
            ("grpc://race-rank0-none.invalid:50051", &[0][..], None),
            ("grpc://race-both-none.invalid:50051", &[0, 1][..], None),
            ("grpc://race-rank0-same.invalid:50051", &[0][..], Some(2)),
        ] {
            let w = reg_worker(&reg, url, vllm);
            let width2 = masked_record(10, 64, Some(2), None);
            for rank in [0, 1] {
                mon.apply_pushed_load(&w, rank, &width2, at);
            }
            mon.flush_pushed();
            assert_eq!(w.max_running_requests(), Some(128));

            let refresh = masked_record(10, 64, race_width, None);
            for &rank in race_ranks {
                mon.apply_pushed_load(&w, rank, &refresh, t2);
            }
            let _ = publish_poll_under(
                &mon,
                &w,
                make_poll(4, &[0, 1, 2, 3], 10, 64, false),
                t1,
                None,
            );
            assert_eq!(
                mon.load_snapshot().sample_for(&w).unwrap().running_window,
                Some(256),
                "{url}"
            );
            assert_eq!(
                w.max_running_requests(),
                Some(256),
                "{url}: verified 4-rank poll must update ReportedWindow despite same-rank refresh"
            );

            let _ = publish_poll_under(&mon, &w, make_poll(4, &[0, 1, 2], 10, 64, true), t3, None);
            assert_eq!(
                mon.load_snapshot().sample_for(&w).unwrap().running_window,
                Some(256),
                "{url}: subsequent 3/4 poll must inherit 256, not 128"
            );
        }
    }

    #[tokio::test]
    async fn remap_union_mixed_window_excludes_superseded_ranks_for_admission() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        let t1 = at + Duration::from_secs(1);
        let t2 = at + Duration::from_secs(2);
        let t3 = at + Duration::from_secs(3);
        let t4 = at + Duration::from_secs(4);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };
        let make_poll = |count, ranks: &[i32], running, window, unverified| {
            let mut poll = polled_with_load(count, ranks, running, window, 0);
            poll.dp_rank_count_unverified = unverified;
            poll
        };
        let pushed_record = |running, window| masked_record(running, window, Some(2), None);

        let w1 = reg_worker(&reg, "grpc://remap-mixed-push.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w1, rank, &pushed_record(40, 64), at);
        }
        mon.flush_pushed();
        for rank in [0, 1] {
            mon.apply_pushed_load(&w1, rank, &pushed_record(40, 64), t1);
        }
        mon.flush_pushed();
        let union = mon.load_snapshot();
        assert_eq!(union.sample_for(&w1).unwrap().running_window, Some(256));

        mon.apply_pushed_load(&w1, 0, &pushed_record(40, 0), t2);
        mon.flush_pushed();
        let mixed = mon.load_snapshot();
        let sample = mixed.sample_for(&w1).unwrap();
        assert_eq!(sample.load.loads.len(), 4);
        assert_eq!(sample.load.dp_rank_count, 4);
        assert!(sample.load.dp_rank_count_unverified);
        let current_ids: Vec<i32> = sample.load.current_ranks().map(|r| r.dp_rank).collect();
        let current_running: i32 = sample
            .load
            .current_ranks()
            .map(|r| r.num_running_reqs)
            .sum();
        assert_eq!(
            current_ids,
            vec![0, 1],
            "superseded ranks [2,3] must be excluded when falling back to pre-remap window"
        );
        assert_eq!(
            current_running, 80,
            "admission running count must reflect replacement ranks (80), not union (160)"
        );
        assert_eq!(sample.running_window, Some(128));
        assert_eq!(w1.max_running_requests(), Some(128));

        let _ = publish_poll_under(&mon, &w1, make_poll(2, &[0, 1], 40, 64, true), t3, None);
        assert_eq!(
            mon.load_snapshot().sample_for(&w1).unwrap().running_window,
            Some(128)
        );
        let _ = publish_poll_under(&mon, &w1, make_poll(2, &[0, 1], 40, 64, false), t4, None);
        let settled = mon.load_snapshot();
        let settled_sample = settled.sample_for(&w1).unwrap();
        assert_eq!(shape(settled_sample.load), (2, 2, true));
        assert_eq!(settled_sample.running_window, Some(128));

        let w2 = reg_worker(&reg, "grpc://remap-mixed-poll.invalid:50051", vllm);
        for rank in [2, 3] {
            mon.apply_pushed_load(&w2, rank, &pushed_record(40, 64), at);
        }
        mon.flush_pushed();
        mon.apply_pushed_load(&w2, 0, &pushed_record(40, 0), t2);
        mon.apply_pushed_load(&w2, 1, &pushed_record(40, 64), t2);
        let _ = publish_poll_under(&mon, &w2, make_poll(2, &[2, 3], 40, 64, false), t1, None);
        let raced = mon.load_snapshot();
        let raced_sample = raced.sample_for(&w2).unwrap();
        let raced_ids: Vec<i32> = raced_sample
            .load
            .current_ranks()
            .map(|r| r.dp_rank)
            .collect();
        let raced_running: i32 = raced_sample
            .load
            .current_ranks()
            .map(|r| r.num_running_reqs)
            .sum();
        assert_eq!(raced_sample.load.loads.len(), 4);
        assert_eq!(raced_ids, vec![0, 1]);
        assert_eq!(raced_running, 80);
        assert_eq!(raced_sample.running_window, Some(128));
    }

    #[tokio::test]
    async fn retire_pushed_loads_withdraws_mixed_poll_after_eviction_before_partial_poll() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let at = Instant::now();
        let t1 = at + Duration::from_secs(1);
        let t2 = at + Duration::from_secs(2);
        let t3 = at + Duration::from_secs(3);
        let t4 = at + Duration::from_secs(4);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };
        let make_poll = |count, ranks: &[i32], running, window, unverified| {
            let mut poll = polled_with_load(count, ranks, running, window, 0);
            poll.dp_rank_count_unverified = unverified;
            poll
        };

        for (url, race_ranks, race_width) in [
            (
                "grpc://retire-mixed-rank0-none.invalid:50051",
                &[0][..],
                None,
            ),
            (
                "grpc://retire-mixed-both-none.invalid:50051",
                &[0, 1][..],
                None,
            ),
            (
                "grpc://retire-mixed-rank0-same.invalid:50051",
                &[0][..],
                Some(2),
            ),
        ] {
            let w = reg_worker(&reg, url, vllm);
            let width2 = masked_record(10, 64, Some(2), None);
            for rank in [0, 1] {
                mon.apply_pushed_load(&w, rank, &width2, at);
            }
            mon.flush_pushed();

            let refresh = masked_record(10, 64, race_width, None);
            for &rank in race_ranks {
                mon.apply_pushed_load(&w, rank, &refresh, t2);
            }
            let _ = publish_poll_under(
                &mon,
                &w,
                make_poll(4, &[0, 1, 2, 3], 10, 64, false),
                t1,
                None,
            );
            {
                let snap = mon.load_snapshot();
                let mixed = snap.sample_for(&w).expect("mixed report published");
                assert_eq!(mixed.load.source, LoadReportSource::Poll, "{url}");
                assert_eq!(mixed.running_window, Some(256), "{url}");
            }

            w.set_status(WorkerStatus::NotReady);
            mon.evict_worker_loads(&w);
            mon.retire_pushed_loads(&w);
            w.set_status(WorkerStatus::Ready);
            mon.flush_pending_evictions();
            let withdrawn_after_retire = mon.load_snapshot().sample_for(&w).is_none();

            let _ = publish_poll_under(&mon, &w, make_poll(4, &[0, 1, 2], 10, 64, true), t3, None);
            let snap = mon.load_snapshot();
            let partial = snap
                .sample_for(&w)
                .expect("fresh post-retirement 3/4 poll must publish");
            assert_eq!(
                partial.running_window, None,
                "{url}: fresh 3/4 poll after retirement must not inherit retired stream's 256-request window"
            );
            assert!(
                withdrawn_after_retire,
                "{url}: retiring after eviction must withdraw mixed report even when worker recovers before eviction flush"
            );

            let _ = publish_poll_under(
                &mon,
                &w,
                make_poll(4, &[0, 1, 2, 3], 10, 48, false),
                t4,
                None,
            );
            mon.retire_pushed_loads(&w);
            let pure = mon.load_snapshot();
            assert_eq!(
                pure.sample_for(&w).and_then(|s| s.running_window),
                Some(192),
                "{url}: pure post-retirement poll must survive a later retire_pushed_loads while polling is enabled"
            );
        }

        let w_inherit = reg_worker(&reg, "grpc://retire-inherited-poll.invalid:50051", vllm);
        let width2 = masked_record(10, 64, Some(2), None);
        for rank in [0, 1] {
            mon.apply_pushed_load(&w_inherit, rank, &width2, at);
        }
        mon.flush_pushed();
        mon.apply_pushed_load(&w_inherit, 0, &masked_record(10, 64, None, None), t2);
        let _ = publish_poll_under(
            &mon,
            &w_inherit,
            make_poll(4, &[0, 1, 2, 3], 10, 64, false),
            t1,
            None,
        );
        let mixed_pub = mon
            .load_snapshot()
            .sample_for(&w_inherit)
            .expect("mixed report published")
            .publication;
        w_inherit.set_status(WorkerStatus::NotReady);
        mon.evict_worker_loads(&w_inherit);
        w_inherit.set_status(WorkerStatus::Ready);
        mon.flush_pending_evictions();

        let _ = publish_poll_under(
            &mon,
            &w_inherit,
            make_poll(4, &[0, 1, 2], 10, 64, true),
            t3,
            None,
        );
        let inherited_pub = {
            let snap = mon.load_snapshot();
            let inherited = snap
                .sample_for(&w_inherit)
                .expect("first 3/4 poll must publish");
            assert!(
                inherited.publication > mixed_pub,
                "first 3/4 poll must produce a new publication"
            );
            assert_eq!(inherited.load.loads.len(), 3);
            assert_eq!(inherited.running_window, Some(256));
            inherited.publication
        };
        mon.retire_pushed_loads(&w_inherit);
        let retired_pub = {
            let snap = mon.load_snapshot();
            assert!(
                snap.sample_for(&w_inherit).is_none(),
                "retirement must also withdraw a partial poll that inherited a mixed report's window"
            );
            snap.update_for(&w_inherit)
                .expect("retirement must publish a withdrawal")
                .publication()
        };
        assert!(retired_pub > inherited_pub);
        let _ = publish_poll_under(
            &mon,
            &w_inherit,
            make_poll(4, &[0, 1, 2], 10, 64, true),
            t4,
            None,
        );
        {
            let snap = mon.load_snapshot();
            let fresh = snap
                .sample_for(&w_inherit)
                .expect("post-retirement 3/4 poll must publish");
            assert!(
                fresh.publication > retired_pub,
                "post-retirement 3/4 poll must produce a new publication"
            );
            assert_eq!(fresh.load.loads.len(), 3);
            assert_eq!(
                fresh.running_window, None,
                "fresh 3/4 poll after retiring an inherited partial poll must not carry 256"
            );
        }
    }

    #[tokio::test]
    async fn retire_pushed_loads_after_eviction_keeps_complete_poll_with_no_pushed_data() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let t2 = t0 + Duration::from_secs(3);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };

        let w = reg_worker(&reg, "grpc://retire-empty-file-poll.invalid:50051", vllm);
        mon.apply_pushed_load(&w, 0, &masked_record(10, 64, Some(1), Some(0b0001)), t0);
        mon.flush_pushed();

        let _ = publish_poll_under(&mon, &w, dp_poll(0, &[], 0), t1, None);
        assert!(!mon.has_receipt(w.url(), 0));
        assert!(mon.pushed_reports.lock().contains_key(w.url()));

        let _ = publish_poll_under(&mon, &w, polled_with_load(1, &[1], 10, 64, 1000), t2, None);
        let poll_pub = {
            let snap = mon.load_snapshot();
            let sample = snap
                .sample_for(&w)
                .expect("complete poll after empty answer must publish");
            assert_eq!(rank_ids_of(sample.load), [1]);
            assert_eq!(sample.load.source, LoadReportSource::Poll);
            assert_eq!(sample.running_window, Some(64));
            sample.publication
        };

        w.set_status(WorkerStatus::NotReady);
        mon.evict_worker_loads(&w);
        w.set_status(WorkerStatus::Ready);
        mon.flush_pending_evictions();
        mon.retire_pushed_loads(&w);

        let snap = mon.load_snapshot();
        let kept = snap
            .sample_for(&w)
            .expect("retiring after eviction must keep a complete poll with no pushed data");
        assert_eq!(kept.publication, poll_pub);
        assert_eq!(rank_ids_of(kept.load), [1]);
        assert_eq!(kept.running_window, Some(64));

        let w_meta = reg_worker(&reg, "grpc://retire-pushed-meta-poll.invalid:50051", vllm);
        mon.apply_pushed_load(&w_meta, 0, &masked_record(10, 64, Some(4), None), t0);
        mon.flush_pushed();

        let _ = publish_poll_under(
            &mon,
            &w_meta,
            polled_with_load(2, &[0, 1], 10, 48, 0),
            t1,
            None,
        );
        {
            let snap = mon.load_snapshot();
            let floored = snap
                .sample_for(&w_meta)
                .expect("floored incomplete poll must publish");
            assert_eq!(floored.load.source, LoadReportSource::Poll);
            assert_eq!(floored.load.loads.len(), 2);
            assert_eq!(floored.load.dp_rank_count, 4);
            assert!(floored.load.dp_rank_count_unverified);
            assert_eq!(floored.running_window, None);
        }

        w_meta.set_status(WorkerStatus::NotReady);
        mon.evict_worker_loads(&w_meta);
        w_meta.set_status(WorkerStatus::Ready);
        mon.flush_pending_evictions();
        mon.retire_pushed_loads(&w_meta);

        assert!(
            mon.load_snapshot().sample_for(&w_meta).is_none(),
            "retiring after eviction must still withdraw a poll whose rank-count metadata came from pushed state"
        );
    }

    #[tokio::test]
    async fn retire_pushed_loads_after_eviction_keeps_polled_window_inherited_through_partial_push()
    {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let t2 = t0 + Duration::from_secs(2);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };
        let make_poll = |count, ranks: &[i32], running, window, unverified| {
            let mut poll = polled_with_load(count, ranks, running, window, 1000);
            poll.dp_rank_count_unverified = unverified;
            poll
        };

        let w = reg_worker(&reg, "grpc://retire-polled-window.invalid:50051", vllm);
        let _ = publish_poll_under(
            &mon,
            &w,
            make_poll(4, &[0, 1, 2, 3], 10, 48, false),
            t0,
            None,
        );
        let polled_pub = {
            let snap = mon.load_snapshot();
            let sample = snap.sample_for(&w).expect("complete 4/4 poll must publish");
            assert_eq!(sample.load.source, LoadReportSource::Poll);
            assert_eq!(sample.load.loads.len(), 4);
            assert_eq!(sample.running_window, Some(192));
            sample.publication
        };

        mon.apply_pushed_load(&w, 0, &masked_record(10, 48, None, None), t1);
        mon.flush_pushed();
        let push_pub = {
            let snap = mon.load_snapshot();
            let sample = snap.sample_for(&w).expect("1/4 push must publish");
            assert!(sample.publication > polled_pub);
            assert_eq!(sample.load.source, LoadReportSource::Events);
            assert_eq!(sample.load.loads.len(), 1);
            assert_eq!(sample.load.dp_rank_count, 4);
            assert_eq!(sample.running_window, Some(192));
            sample.publication
        };

        w.set_status(WorkerStatus::NotReady);
        mon.evict_worker_loads(&w);
        w.set_status(WorkerStatus::Ready);
        mon.flush_pending_evictions();

        let _ = publish_poll_under(&mon, &w, make_poll(4, &[0, 1, 2], 10, 48, true), t2, None);
        let partial_pub = {
            let snap = mon.load_snapshot();
            let sample = snap.sample_for(&w).expect("fresh 3/4 poll must publish");
            assert!(sample.publication > push_pub);
            assert_eq!(sample.load.source, LoadReportSource::Poll);
            assert_eq!(sample.load.loads.len(), 3);
            assert_eq!(sample.running_window, Some(192));
            sample.publication
        };

        mon.retire_pushed_loads(&w);
        let snap = mon.load_snapshot();
        let kept = snap.sample_for(&w).expect(
            "retiring after eviction must keep a 3/4 poll that inherited only a pure-polled window",
        );
        assert_eq!(kept.publication, partial_pub);
        assert_eq!(kept.load.loads.len(), 3);
        assert_eq!(kept.running_window, Some(192));

        let w_push = reg_worker(
            &reg,
            "grpc://retire-partial-push-itself.invalid:50051",
            vllm,
        );
        let _ = publish_poll_under(
            &mon,
            &w_push,
            make_poll(4, &[0, 1, 2, 3], 10, 48, false),
            t0,
            None,
        );
        mon.apply_pushed_load(&w_push, 0, &masked_record(10, 48, None, None), t1);
        mon.flush_pushed();
        w_push.set_status(WorkerStatus::NotReady);
        mon.evict_worker_loads(&w_push);
        w_push.set_status(WorkerStatus::Ready);
        mon.flush_pending_evictions();

        {
            let snap = mon.load_snapshot();
            let sample = snap
                .sample_for(&w_push)
                .expect("1/4 push must survive recovery flush before retirement");
            assert_eq!(sample.load.source, LoadReportSource::Events);
            assert_eq!(sample.load.loads.len(), 1);
            assert_eq!(sample.load.dp_rank_count, 4);
            assert_eq!(sample.running_window, Some(192));
        }

        mon.retire_pushed_loads(&w_push);
        assert!(
            mon.load_snapshot().sample_for(&w_push).is_none(),
            "retiring after eviction must still withdraw the 1/4 push itself even when its retained window came from polling"
        );
    }

    #[tokio::test]
    async fn retire_pushed_loads_after_eviction_fences_pre_retirement_fallback_poll() {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let t2 = t0 + Duration::from_secs(2);
        let t3 = t0 + Duration::from_secs(3);
        let t4 = t0 + Duration::from_secs(4);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };
        let make_poll = |count, ranks: &[i32], running, window, unverified| {
            let mut poll = polled_with_load(count, ranks, running, window, 1000);
            poll.dp_rank_count_unverified = unverified;
            poll
        };

        let w = reg_worker(
            &reg,
            "grpc://retire-fence-fallback-rejoin.invalid:50051",
            vllm,
        );
        for rank in 0..4 {
            mon.apply_pushed_load(&w, rank, &masked_record(10, 64, Some(4), Some(0b1111)), t0);
        }
        mon.flush_pushed();

        let _ = publish_poll_under(
            &mon,
            &w,
            make_poll(4, &[0, 1, 2, 3], 10, 64, false),
            t1,
            None,
        );
        let clean_pub = {
            let snap = mon.load_snapshot();
            let sample = snap
                .sample_for(&w)
                .expect("clean 4/4 poll replacing pushed rows must publish");
            assert_eq!(sample.load.source, LoadReportSource::Poll);
            assert_eq!(sample.load.loads.len(), 4);
            assert_eq!(sample.running_window, Some(256));
            sample.publication
        };

        let (run, pre_retire_started) = {
            let order = mon.polls.lock();
            (order.run, order.retired)
        };
        let mut delayed_poll = make_poll(4, &[0, 1, 2, 3], 10, 64, false);
        delayed_poll.sampled_at = Some(t2);
        for row in &mut delayed_poll.loads {
            row.sampled_at = Some(t2);
        }

        w.set_status(WorkerStatus::NotReady);
        mon.evict_worker_loads(&w);
        w.set_status(WorkerStatus::Ready);
        mon.flush_pending_evictions();
        mon.retire_pushed_loads(&w);
        {
            let snap = mon.load_snapshot();
            let kept = snap
                .sample_for(&w)
                .expect("clean 4/4 poll with no pushed data must survive retirement");
            assert_eq!(kept.publication, clean_pub);
            assert_eq!(kept.running_window, Some(256));
        }

        mon.apply_pushed_load(&w, 0, &masked_record(10, 64, None, None), t3);
        mon.flush_pushed();
        let rejoin_pub = {
            let snap = mon.load_snapshot();
            let sample = snap
                .sample_for(&w)
                .expect("replacement unmasked 1/1 push must publish");
            assert!(sample.publication > clean_pub);
            assert_eq!(sample.load.source, LoadReportSource::Events);
            assert_eq!(sample.load.loads.len(), 1);
            assert_eq!(sample.load.dp_rank_count, 1);
            assert_eq!(sample.running_window, Some(64));
            sample.publication
        };

        assert!(mon.publish_polled(
            run,
            w.model_id(),
            std::slice::from_ref(&w),
            vec![PollAnswer::new(
                t2,
                pre_retire_started,
                None,
                vec![(Arc::clone(&w), Some(delayed_poll))],
            )],
        ));
        {
            let snap = mon.load_snapshot();
            let after = snap
                .sample_for(&w)
                .expect("replacement 1/1 push must remain published");
            assert_eq!(
                after.publication, rejoin_pub,
                "delayed pre-retirement 4/4 poll must be fenced and not overwrite replacement 1/1 push"
            );
            assert_eq!(after.load.loads.len(), 1);
            assert_eq!(after.load.dp_rank_count, 1);
            assert_eq!(
                after.running_window,
                Some(64),
                "delayed pre-retirement 4/4 poll must not inflate replacement 1/1 window from 64 to 256"
            );
        }

        let _ = publish_poll_under(&mon, &w, make_poll(1, &[0], 5, 64, false), t4, None);
        let snap = mon.load_snapshot();
        let fresh = snap
            .sample_for(&w)
            .expect("post-retirement 1/1 poll must publish normally");
        assert!(fresh.publication > rejoin_pub);
        assert_eq!(fresh.load.source, LoadReportSource::Poll);
        assert_eq!(fresh.load.loads.len(), 1);
        assert_eq!(fresh.running_window, Some(64));
    }

    #[tokio::test]
    async fn retire_pushed_loads_after_eviction_keeps_placeholder_floored_poll_without_pushed_data()
    {
        let (reg, mon) = monitor_with_readers(LoadReaders::Aware);
        let t0 = Instant::now();
        let t1 = t0 + Duration::from_secs(1);
        let t2 = t0 + Duration::from_secs(2);
        let vllm = |b: BasicWorkerBuilder| {
            b.connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
        };
        let make_poll = |count, ranks: &[i32], running, window, unverified| {
            let mut poll = polled_with_load(count, ranks, running, window, 1000);
            poll.dp_rank_count_unverified = unverified;
            poll
        };

        let w = reg_worker(&reg, "grpc://retire-placeholder-poll.invalid:50051", vllm);
        let _ = publish_poll_under(
            &mon,
            &w,
            make_poll(4, &[0, 1, 2, 3], 10, 48, false),
            t0,
            None,
        );
        let polled_pub = {
            let snap = mon.load_snapshot();
            let sample = snap.sample_for(&w).expect("complete 4/4 poll must publish");
            assert_eq!(sample.load.source, LoadReportSource::Poll);
            assert_eq!(sample.load.loads.len(), 4);
            assert_eq!(sample.running_window, Some(192));
            sample.publication
        };

        mon.apply_pushed_load(&w, 0, &masked_record(10, 48, None, None), t1);
        mon.flush_pushed();
        let push_pub = {
            let snap = mon.load_snapshot();
            let sample = snap.sample_for(&w).expect("1/4 push must publish");
            assert!(sample.publication > polled_pub);
            assert_eq!(sample.load.source, LoadReportSource::Events);
            assert_eq!(sample.load.loads.len(), 1);
            assert_eq!(sample.load.dp_rank_count, 4);
            assert_eq!(sample.running_window, Some(192));
            sample.publication
        };

        let mut placeholder_poll = make_poll(4, &[0, 1, 2, 3], 10, 48, true);
        placeholder_poll.loads[3].is_placeholder = true;
        let _ = publish_poll_under(&mon, &w, placeholder_poll, t2, None);
        let placeholder_pub = {
            let snap = mon.load_snapshot();
            let sample = snap
                .sample_for(&w)
                .expect("placeholder-floored fallback poll must publish");
            assert!(sample.publication > push_pub);
            assert_eq!(sample.load.source, LoadReportSource::Poll);
            assert_eq!(sample.load.loads.len(), 4);
            assert_eq!(sample.load.dp_rank_count, 5);
            assert!(sample.load.dp_rank_count_unverified);
            assert_eq!(sample.running_window, Some(192));
            sample.publication
        };

        w.set_status(WorkerStatus::NotReady);
        mon.evict_worker_loads(&w);
        w.set_status(WorkerStatus::Ready);
        mon.flush_pending_evictions();
        mon.retire_pushed_loads(&w);

        let snap = mon.load_snapshot();
        let kept = snap.sample_for(&w).expect(
            "retiring after eviction must keep a placeholder-floored poll with no pushed rows",
        );
        assert_eq!(kept.publication, placeholder_pub);
        assert_eq!(kept.load.loads.len(), 4);
        assert_eq!(kept.load.dp_rank_count, 5);
        assert_eq!(kept.running_window, Some(192));

        let w_higher = reg_worker(
            &reg,
            "grpc://retire-placeholder-file-higher.invalid:50051",
            vllm,
        );
        mon.apply_pushed_load(&w_higher, 0, &masked_record(10, 48, Some(6), None), t0);
        mon.flush_pushed();
        let mut higher_poll = polled_with_load(4, &[0, 1, 2, 3], 10, 48, 0);
        higher_poll.dp_rank_count_unverified = true;
        higher_poll.loads[3].is_placeholder = true;
        let _ = publish_poll_under(&mon, &w_higher, higher_poll, t1, None);
        {
            let snap = mon.load_snapshot();
            let sample = snap
                .sample_for(&w_higher)
                .expect("file-floored placeholder poll must publish");
            assert_eq!(sample.load.source, LoadReportSource::Poll);
            assert_eq!(sample.load.loads.len(), 4);
            assert_eq!(sample.load.dp_rank_count, 6);
            assert!(sample.load.dp_rank_count_unverified);
        }
        w_higher.set_status(WorkerStatus::NotReady);
        mon.evict_worker_loads(&w_higher);
        w_higher.set_status(WorkerStatus::Ready);
        mon.flush_pending_evictions();
        mon.retire_pushed_loads(&w_higher);
        assert!(
            mon.load_snapshot().sample_for(&w_higher).is_none(),
            "retiring after eviction must still withdraw when file width raised the count past the placeholder rule"
        );
    }
}

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_overload_rows;

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_minimum_tokens_rows;
