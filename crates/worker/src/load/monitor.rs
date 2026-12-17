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
    connection::engine::{LoadObservation, LoadSource},
    health::liveness,
    identity::{
        basic::{try_http_client, ConnectionMode, Worker},
        endpoint::Endpoint,
        metadata::http_route_url,
    },
    load::{
        counts::{FetchFailure, PollCounts, PollTotals},
        port::{GroupTick, LoadSink, PollMode, PolledMember, PolledRanks, PolledReport},
        state::{LoadOutcome, LoadReceiver, LoadSnapshot, LoadState, Replaced},
    },
    metrics::{
        intern_model_label,
        writers::{registered_engine_role, LoadTest, Metrics},
    },
    registry::{event::WorkerEvent, worker_model_ids, Generation, WorkerRegistry},
    runtime::WorkerRuntime,
    value_bounds,
    worker::{
        LoadRecord, LoadTelemetry, RuntimeType, SchedulerLoadSnapshot, WorkerGroupKey,
        WorkerLoadResponse, WorkerStatus,
    },
};

mod classic_sink;
mod scrape;

use classic_sink::ClassicLoadSink;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// The path of the engine-native load route.
pub(crate) const ENGINE_LOADS_ROUTE: &str = "/v1/loads";

/// The bytes of a load answer the monitor reads, over HTTP. A longer answer
/// is a failed fetch.
const MAX_LOAD_ANSWER_BYTES: usize = 64 * 1024 * 1024;

/// The rank loads one poll laid for one worker: the worker and its
/// `<dp_rank, load>`.
type PolledRankLoads<'a> = (&'a Arc<dyn Worker>, HashMap<isize, isize>);

/// The rank loads by worker as the update line writes them: each address
/// masked. A worker's address may hold a credential in its userinfo or a
/// token in its query. The address is read when the line is written, so
/// nothing is parsed while debug logging is off.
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

/// The rank loads a poll laid at a URL, and whose they are. A URL outlives
/// the worker registered at it, and the loads of a worker that left can
/// still stand there when the next one takes requests: a poll that ends
/// behind its worker's eviction lays them, and an eviction that finds the
/// pushed report of the worker that came leaves them. So the loads name the
/// worker whose poll laid them and the runtime it counts on. That worker
/// reads them, and so does one that counts on its runtime (a same-URL
/// `replace()` hands the worker that comes the runtime of the handle that
/// leaves); a worker registered anew at the URL has no telemetry in them.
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

    fn is_of(&self, worker: &dyn Worker) -> bool {
        std::ptr::addr_eq(self.layer.as_ptr(), std::ptr::from_ref(worker))
            || self.runtime.as_ref().is_some_and(|laid| {
                worker
                    .runtime_state()
                    .is_some_and(|runtime| std::ptr::eq(laid.as_ptr(), Arc::as_ptr(&runtime)))
            })
    }
}

/// DP rank load cache used by load-aware routing policies.
///
/// Pure in-memory data structure with no I/O. `WorkerMonitor` owns the
/// shared `Arc<WorkerLoadManager>` and updates it on every successful
/// poll; routing policies read from it via
/// `select_and_increment_lowest_dp_load`.
///
/// Only a poll feeds it: a worker served by its load stream is not polled,
/// so its entry is its last poll's, however old, and a reader for a worker
/// that streams brings its own feed.
#[derive(Debug, Default)]
pub struct WorkerLoadManager {
    /// `<worker_url, <dp_rank, load>>`, with the worker that laid them.
    dp_cached_loads: RwLock<HashMap<String, RankLoads>>,
}

impl WorkerLoadManager {
    pub fn new() -> Self {
        Self {
            dp_cached_loads: RwLock::new(HashMap::new()),
        }
    }

    /// Replace cached rank loads for the supplied workers, preserving other workers.
    pub(crate) fn update_dp_loads(&self, loads: Vec<PolledRankLoads<'_>>) {
        debug!(
            "WorkerLoadManager update_dp_loads map:{:?}",
            MaskedLoads(&loads)
        );
        let mut cached = self.dp_cached_loads.write();
        for (worker, loads) in loads {
            cached.insert(worker.url().to_string(), RankLoads::laid_by(worker, loads));
        }
    }

    /// Select and increment the least-loaded eligible rank. A virtual worker
    /// can only select its pinned rank; missing telemetry returns `None`, and
    /// so do loads another worker laid at the URL (`RankLoads`).
    pub fn select_and_increment_lowest_dp_load(
        &self,
        worker: &dyn Worker,
        increment: isize,
    ) -> Option<isize> {
        self.select_and_increment_dp_load_within(worker, increment, None)
    }

    /// As above, within the ranks a caller can dispatch to. A rejected rank
    /// receives no optimistic load increment.
    pub fn select_and_increment_dp_load_within(
        &self,
        worker: &dyn Worker,
        increment: isize,
        width: Option<usize>,
    ) -> Option<isize> {
        let mut cached = self.dp_cached_loads.write();
        let loads = &mut cached
            .get_mut(worker.url())
            .filter(|laid| laid.is_of(worker))?
            .loads;
        let (&dp_rank, _) = loads
            .iter()
            .filter(|(rank, _)| {
                width.is_none_or(|width| usize::try_from(**rank).is_ok_and(|r| r < width))
                    && worker
                        .dp_rank()
                        .is_none_or(|pinned| **rank == pinned as isize)
            })
            .min_by_key(|&(rank, load)| (*load, *rank))?;
        if let Some(v) = loads.get_mut(&dp_rank) {
            *v += increment;
        }
        Some(dp_rank)
    }

    pub(crate) fn remove_workers(&self, urls: &[String]) {
        let mut cached = self.dp_cached_loads.write();
        for url in urls {
            cached.remove(url);
        }
    }

    /// Drop a single worker's cached DP loads. Avoids the
    /// `&[String]` allocation that `remove_workers` requires when the
    /// caller only has a single `&str`.
    pub fn remove_worker(&self, url: &str) {
        self.dp_cached_loads.write().remove(url);
    }

    /// Invalidate only the virtual worker's rank after a successful poll omits it.
    fn remove_rank(&self, url: &str, rank: usize) {
        let Ok(rank) = isize::try_from(rank) else {
            return;
        };
        if let Some(laid) = self.dp_cached_loads.write().get_mut(url) {
            laid.loads.remove(&rank);
        }
    }

    /// Drop every cached DP load entry. Called by the monitor's own sink at
    /// the monitor's reset ([`LoadSink::reset`]), so the cache cannot hand
    /// out stale per-rank loads after a full reconcile.
    pub fn clear(&self) {
        self.dp_cached_loads.write().clear();
    }
}

/// The token counts the DP-rank cache takes from a poll's `report`: one per
/// rank whose row carries token capacity. A row without it is no token
/// count of its rank, whatever the rows beside it carry: a poll's report
/// under the stream's rows holds rows of more than one origin.
fn dp_rank_token_loads(report: &WorkerLoadResponse) -> HashMap<isize, isize> {
    report
        .loads
        .iter()
        .filter(|rank| rank.max_total_num_tokens > 0)
        .map(|rank| (rank.dp_rank as isize, rank.num_used_tokens as isize))
        .collect()
}

/// Per-group polling loop state.
struct GroupState {
    handle: JoinHandle<()>,
    interval: Duration,
    /// The workers that joined the group, for its loop: it takes them all
    /// at its next tick, and a tick ends at the next beat at the latest
    /// ([`WorkerMonitor::ask_joined`]).
    joins: Arc<Joined>,
}

/// The workers that joined a group and that its loop has yet to ask, the
/// newest at each URL. A worker that joins again before the loop takes it
/// stands once, and one that leaves the group is taken out
/// ([`WorkerMonitor::forget_joined`]), so no more workers stand here than
/// the group has.
#[derive(Default)]
struct Joined {
    workers: Mutex<FxHashMap<String, Arc<dyn Worker>>>,
    /// Wakes the loop: one wake takes every worker said by then.
    wake: Notify,
}

/// Outcome of probing one native load endpoint.
pub(crate) enum NativeLoads {
    Available(WorkerLoadResponse),
    /// The backend answered, and the endpoint is not there. Memoizable.
    Absent,
    /// The backend answered success with a body that is no load response:
    /// with why. What that says of the route depends on whether it ever
    /// answered.
    Unreadable(FetchFailure),
    /// Nothing was learned about the endpoint — retry on the next tick. With
    /// why: the read's own failure.
    Inconclusive(FetchFailure),
}

/// A route that answers with the native load schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeLoadsPath {
    /// `/loads` — an SMG gateway registered as a worker.
    Gateway,
    /// `/v1/loads` — the engine-native route.
    Engine,
}

impl NativeLoadsPath {
    /// Probe order for a worker nothing is memoized about. Gateway first:
    /// a gateway serves only `/loads`, and an engine 404s it once and is
    /// then memoized onto its own route.
    const DISCOVERY: [Self; 2] = [Self::Gateway, Self::Engine];

    fn index(self) -> usize {
        match self {
            Self::Gateway => 0,
            Self::Engine => 1,
        }
    }

    /// The load route on the worker's rank-free HTTP base or pinned SNI origin.
    fn probe_url(self, worker: &Arc<dyn Worker>) -> String {
        let base = worker.http_base_url();
        match self {
            Self::Engine => Self::engine_url(base),
            // A gateway serves a whole fleet, so an unscoped `/loads` blends
            // every model it fronts. A worker registered for exactly one
            // model must be asked about that model alone.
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

    /// The engine-native route of the engine at `base`. Sections beyond
    /// `core` degrade gracefully: an engine that does not report them omits
    /// the fields, which deserialize to `None`.
    fn engine_url(base: &str) -> String {
        let route = format!("{ENGINE_LOADS_ROUTE}?include=core,disagg,queues,memory");
        http_route_url(base, &route)
    }
}

/// What a worker's probes have established about its native load routes.
///
/// Absence is tracked per route, not per worker: a 404 on one route is a
/// fact that outlives a timeout on the other. Collapsing the two into a
/// single "answered nothing" flag would discard the 404 whenever the other
/// route was merely inconclusive, and the dead route would be re-asked on
/// every tick forever.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct NativeLoadsMemo {
    answered: Option<NativeLoadsPath>,
    absent: [bool; NativeLoadsPath::DISCOVERY.len()],
}

impl NativeLoadsMemo {
    /// Routes worth probing this tick, in discovery order: the route that
    /// answered last if there is one, else everything not known absent.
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

/// A worker's probe memo on file under its URL, with the worker that put
/// the file and the number of the round of probes that put it. A URL
/// outlives the worker registered at it, and a round of probes started for
/// one worker can begin or end after another took its place, or after the
/// worker's own eviction and a later round of it. So a file is its own
/// worker's alone to read and to take away at its eviction, and a round
/// writes at its end only into the file it began with. A round that begins
/// where the file is another worker's leaves a file put by a round that
/// started behind it, as the file of the newer worker at the URL, and
/// keeps nothing on file; where a round that started ahead of it put that
/// file, or none is there, it puts an empty one of its own and asks its
/// routes anew. A round that ends where the file is no longer the one it
/// began with writes nothing.
pub(crate) struct NativeLoadsFile {
    memo: NativeLoadsMemo,
    prober: Weak<dyn Worker>,
    /// The number of the round that put the file ([`Self::next_round`]).
    number: u64,
}

/// The rounds of probes started so far, for every store: a round takes the
/// next number where it starts.
static NATIVE_LOADS_ROUNDS: AtomicU64 = AtomicU64::new(0);

impl NativeLoadsFile {
    fn is_of(&self, worker: &Arc<dyn Worker>) -> bool {
        std::ptr::addr_eq(self.prober.as_ptr(), Arc::as_ptr(worker))
    }

    /// The number of a round of probes that starts now, the next in the
    /// order of starts. A file bears the number of the round that put it,
    /// so a file with a greater number is of a round that started behind
    /// this one, whichever of the two put first.
    pub(crate) fn next_round() -> u64 {
        NATIVE_LOADS_ROUNDS.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// An empty file of `worker`, put by its round of the number `round`.
    fn put_by(worker: &Arc<dyn Worker>, round: u64) -> Self {
        Self {
            memo: NativeLoadsMemo::default(),
            prober: Arc::downgrade(worker),
            number: round,
        }
    }
}

/// Publishes readings under the term and policy generation at poll start or push receipt.
/// Poll-only workers can supply consecutive idle votes. With a native stream,
/// a poll of the same cached observation does not cast a second vote.
pub trait OverloadWriter: Send + Sync {
    /// Terms increase on takeover. Within a term each new policy advances the generation.
    fn version(&self) -> Option<(u64, u64)>;
    /// Reject stale readings and return whether the worker's flag changed.
    fn write(&self, worker: &Arc<dyn Worker>, overloaded: bool, version: (u64, u64)) -> bool;
}

/// The routing side as the load monitor sees it: whoever reads the loads the
/// monitor publishes and books requests on workers. The gateway's policy
/// registry implements it; the monitor names no policy.
pub trait LoadConsumer: Send + Sync {
    /// Whether a reader wants worker loads, so the monitor has to fetch them.
    fn needs_loads(&self) -> bool;

    /// Trim what the readers booked on `worker` to the requests the router
    /// still holds there.
    fn reconcile_in_flight(&self, worker: &dyn Worker);

    /// A host that owns its verdicts takes each reading (see [`OverloadWriter`]).
    /// Missing reports, evictions and resets leave those verdicts alone.
    fn overload_writer(&self) -> Option<&dyn OverloadWriter> {
        None
    }

    /// A worker excluded at a tick is neither polled nor trimmed, and
    /// wants no load stream. Pushed records are still taken and judged.
    /// A change to false keeps the last report and the monitor's verdict
    /// until eviction or reset.
    fn polls(&self, _worker: &dyn Worker) -> bool {
        true
    }
}

/// A partial merge can require a follow-up even when the next push
/// no longer conflicts with the other rows on file.
#[derive(Default)]
struct Confirmation {
    required: bool,
    /// A rejected wider advertisement lasts until fresh rows cover it.
    replay_floor: usize,
    progress: Option<SampleProgress>,
}

/// A full legacy listing discharges the pending poll without proving
/// that lagging pushes have caught up.
#[derive(Clone, Copy)]
struct SampleProgress {
    version: Option<(u64, u64)>,
    checked_at: Instant,
    deferred: bool,
    surplus: Duration,
    oldest: Instant,
    last_receipt: Instant,
}

/// Only the registered worker can start a file, including while `Pending`.
/// A replacement at the same URL starts its own file and queue entry.
struct PushedFile {
    report: WorkerLoadResponse,
    pusher: Arc<dyn Worker>,
    /// A poll started before this push cannot supersede its liveness
    /// verdict, even when the push's load row has since been replaced.
    last_push_receipt: Option<Instant>,
    /// A failure already complete at this push cannot retire it.
    next_completion: u64,
    /// Minimum expected rank count, verified poll width, and monotonic barrier.
    width: WidthAnchor,
    /// The term, generation and token count times travel with each rank.
    samples: Vec<RankSample>,
    /// Hold a non-Ready worker's series until its first publication.
    series_held: bool,
    /// One queue entry per pusher, even across multiple ranks.
    queued: bool,
    confirmation: Confirmation,
    /// Pruning a rank drops its reading, not its sample clock. Only
    /// ranks with no live slot need an entry here.
    pruned: FxHashMap<i32, (Option<Instant>, Option<Instant>)>,
}

/// Static width for this endpoint. A frontend may serve only part of a vLLM cluster.
fn declared_dp_ranks(worker: &Arc<dyn Worker>) -> Option<usize> {
    if worker.dp_rank().is_some() {
        return Some(1);
    }
    if worker.metadata().spec.runtime_type == RuntimeType::Vllm {
        // Multi-frontend vLLM serves a subset of cluster-wide `dp_size` labels,
        // so use only verified `spec.dp_size`; otherwise learn from polls/pushes.
        return worker.dp_size().filter(|&n| n > 0);
    }
    let labels = &worker.metadata().discovered_labels;
    let from_labels = || crate::labels::routing_dp_width_from_labels(labels).ok()?;
    worker.dp_size().or_else(from_labels).filter(|&n| n > 0)
}

/// Polled-width and monotonic invalidation state shared by pre-push tracking and `PushedFile`.
#[derive(Clone, Default)]
struct WidthAnchor {
    /// Vote on the live native snapshot before the first stream record.
    /// Keep poll-only workers out of the stream's replay suppression.
    native_vote: Option<((u64, u64), bool)>,
    coverage: RankCoverage,
    /// Accepted width, poll start, and receipt of that response.
    polled: Option<(usize, Instant, Instant)>,
    /// Latest start and latest receipt contributing to the lower bound.
    /// Overlapping polls can supply different halves of this pair.
    floor_at: Option<(Instant, Instant)>,
    /// Last complete listing. A legacy reply can update these IDs
    /// without certifying a width in `polled`.
    polled_mask: u64,
    /// Time of that exact listing, including unverified legacy replies.
    /// A partial follow-up can advance floor_at without changing the set.
    listed_at: Option<Instant>,
    /// Last listing that excluded each returning rank. A cold listing
    /// can name the rank without dating a queued admission limit.
    excluded_at: Option<Arc<[Option<Instant>; value_bounds::MAX_RANKS]>>,
    /// Last membership confirmed by a poll or unanimous pushes. A
    /// complete but unverified poll cannot by itself retire a voter.
    confirmed_mask: u64,
    /// Oldest sample establishing the confirmed group, including pushes.
    confirmed_at: Option<Instant>,
    /// A previous generation expanded coverage before the first push.
    pending: bool,
    /// A complete listing omitted these members. They may still vote
    /// until confirmed, but rejoining requires a new reading.
    omitted_mask: u64,
    /// A contradiction revoked verification. Keep the last announced
    /// width (zero if unknown) solely to reject overfull unions.
    conflict: Option<usize>,
    /// Ignore older push samples and polls started before this change
    /// when deciding whether a width is current.
    barrier: Option<Instant>,
    /// Retractions and confirmed remaps retire every earlier reading.
    /// A contradictory poll can invalidate verification alone.
    retired_before: Option<Instant>,
    /// Per-rank cutoffs for new members and for ranks whose wider
    /// push floor was cleared before membership could be confirmed.
    rank_cutoffs: Option<Arc<[Option<Instant>; value_bounds::MAX_RANKS]>>,
}

impl WidthAnchor {
    /// Transfer pre-push evidence only within the same worker registration.
    fn take(map: &mut FxHashMap<String, PolledRankWidth>, w: &Arc<dyn Worker>) -> Self {
        let hit = map.remove(w.url()).filter(|(k, _)| same_worker_weak(k, w));
        let mut a = hit.map_or_else(Self::default, |(_, a)| a);
        a.coverage.expected = a.coverage.expected.max(declared_dp_ranks(w).unwrap_or(1));
        a
    }

    fn retire_before(&mut self, at: Instant) {
        self.retired_before = self.retired_before.max(Some(at));
        self.rank_cutoffs = None;
    }

    /// A legacy listing can exclude a rank before the first verified
    /// membership. A later confirmation must date that rank's return.
    fn previous_members(&self) -> u64 {
        if self.confirmed_mask == 0 {
            self.polled_mask
        } else {
            self.confirmed_mask
        }
    }

    fn additions(&self, current: u64) -> u64 {
        let previous = self.previous_members();
        if previous == 0 {
            return 0;
        }
        current & (!previous | self.omitted_mask)
    }

    fn confirm_members(&mut self, current: u64, asked: Instant) {
        let added = self.additions(current);
        self.omitted_mask = 0;
        // Even a temporary unverified expansion dates the readings
        // that a verified shrink must retire on surviving ranks.
        let previous = self.confirmed_mask | self.polled_mask;
        if let Some(at) = self.confirmed_at.filter(|_| self.confirmed_mask != 0) {
            Self::advance_dates(&mut self.excluded_at, current & !self.confirmed_mask, at);
        }
        self.confirmed_at = self.confirmed_at.max(Some(asked));
        self.confirmed_mask = current;
        if previous & !current != 0 {
            self.retire_before(asked);
        } else {
            self.date_ranks(added, asked);
        }
    }

    /// Only a change of membership needs per-rank storage.
    fn note_listing(&mut self, mask: u64, received: Instant) {
        if let Some(at) = self.listed_at.filter(|_| self.polled_mask != 0) {
            Self::advance_dates(&mut self.excluded_at, mask & !self.polled_mask, at);
        }
        self.polled_mask = mask;
        self.listed_at = Some(received);
    }

    /// An intervening placeholder cannot readmit a pre-join limit.
    fn last_exclusion(&self, rank: i32) -> Option<Instant> {
        let bit = rank_bit(rank);
        let latest = self
            .excluded_at
            .as_ref()
            .and_then(|dates| *dates.get(rank as usize)?);
        latest
            .max(
                self.listed_at
                    .filter(|_| self.polled_mask != 0 && self.polled_mask & bit == 0),
            )
            .max(
                self.confirmed_at
                    .filter(|_| self.confirmed_mask != 0 && self.confirmed_mask & bit == 0),
            )
    }

    /// A per-rank cutoff leaves unrelated voters and their dates intact.
    fn date_ranks(&mut self, ranks: u64, asked: Instant) {
        Self::advance_dates(&mut self.rank_cutoffs, ranks, asked);
    }

    /// Save only newer dates for the ranks selected by the mask.
    fn advance_dates(
        cutoffs: &mut Option<Arc<[Option<Instant>; value_bounds::MAX_RANKS]>>,
        mut ranks: u64,
        asked: Instant,
    ) {
        if ranks != 0 {
            let cutoffs = cutoffs.get_or_insert_with(|| Arc::new([None; value_bounds::MAX_RANKS]));
            let dates = Arc::make_mut(cutoffs);
            while ranks != 0 {
                let date = &mut dates[ranks.trailing_zeros() as usize];
                *date = (*date).max(Some(asked));
                ranks &= ranks - 1;
            }
        }
    }

    /// The newest change that invalidated earlier readings of this rank.
    fn cutoff(&self, rank: i32) -> Option<Instant> {
        self.retired_before.max(
            self.rank_cutoffs
                .as_ref()
                .and_then(|dates| *dates.get(rank as usize)?),
        )
    }

    fn retired(&self, rank: i32, at: Instant) -> bool {
        self.cutoff(rank).is_some_and(|start| at < start)
    }

    /// A poll started before a membership change cannot attest the new set.
    fn is_older_poll(&self, asked: Instant) -> bool {
        self.polled.is_some_and(|(_, s, _)| asked < s)
            || self.floor_at.is_some_and(|(s, _)| asked < s)
            || self.barrier.is_some_and(|b| asked < b)
    }

    /// Order overlapping polls by start and superseding pushes by receipt.
    fn note_floor(&mut self, asked: Instant, received: Instant) {
        let (a, r) = self.floor_at.unwrap_or((asked, received));
        self.floor_at = Some((a.max(asked), r.max(received)));
    }

    /// Invalidate pre-change samples. A verified merge covers every kept
    /// legacy row, since splicing an omitted rank revokes verification.
    fn bump(
        &mut self,
        samples: &mut [RankSample],
        at: Instant,
        corroborated: bool,
        listing: Option<(&PolledWidth, &[SchedulerLoadSnapshot])>,
    ) {
        self.barrier = Some(self.barrier.map_or(at, |b| b.max(at)));
        for (i, s) in samples.iter_mut().enumerate() {
            // A partial poll can contradict the union while corroborating
            // the advertised width of individual ranks in its listing.
            s.advertised = s.advertised.filter(|&(n, sampled)| {
                sampled >= at
                    || listing.is_some_and(|(poll, rows)| {
                        poll.attested == Some(n) && poll.mask & rank_bit(rows[i].dp_rank) != 0
                    })
            });
            // Membership changed. A saved slot count belongs to the
            // old membership even if the new set has the same width.
            s.sparse_limit = s.sparse_limit.filter(|l| l.sampled >= at);
            let downgrade = match s.width {
                RowWidth::Unknown(_) => !corroborated,
                RowWidth::Verified { .. } | RowWidth::Unverified(_) => true,
            };
            if downgrade && s.pushed_sample_at.map_or(!corroborated, |t| t < at) {
                s.width = RowWidth::Unverified(s.width.pushed_floor());
            }
        }
    }

    // A partial listing can be the only record of the old membership.
    // A resolved departure dates survivors even at constant width.
    fn dates_departure(&self, poll: &PolledWidth, dropped: bool) -> bool {
        (dropped && (self.conflict.is_some() || self.coverage.expected > poll.polled))
            || (self.floor_at.is_some() && self.coverage.observed & !poll.mask != 0)
    }

    // A measured push can postdate the reply even though its transport
    // margin places capacity before the join. Only active members vote.
    fn current_pressure(&self, rank: i32, at: Instant, margin: Duration) -> bool {
        self.confirmed_mask & self.polled_mask & rank_bit(rank) != 0
            && self.floor_at.is_some_and(|(_, received)| {
                at.checked_add(margin)
                    .is_some_and(|end| end > received && !self.retired(rank, end))
            })
    }

    /// Update width expectations, verified poll anchor, and barrier from one poll.
    fn observe_poll(
        &mut self,
        w: &PolledWidth,
        load: &mut WorkerLoadResponse,
        (asked, received): (Instant, Instant),
        (samples, rows): (&mut [RankSample], &[SchedulerLoadSnapshot]),
        (departed, ranks, floor_before): (bool, u64, usize),
    ) {
        if w.retraction {
            self.retire_before(asked);
            self.confirmed_mask = 0;
            self.omitted_mask = 0;
            self.coverage = RankCoverage {
                expected: w.declared,
                // A retraction covers only rows older than the poll.
                observed: if w.pinned { 0 } else { ranks },
            };
            (self.polled, self.polled_mask, self.floor_at) = (None, 0, None);
            self.conflict = None;
            return self.bump(samples, asked, false, None);
        }
        let date_departure = self.dates_departure(w, departed);
        let previous = self.coverage;
        let full_listing = w.verified.is_some() && ranks == w.mask;
        let reset_width = w.complete || departed;
        if w.complete {
            self.omitted_mask |= (self.confirmed_mask | self.polled_mask) & !w.mask;
        }
        if !w.pinned {
            self.coverage.observe(w, ranks, reset_width, full_listing);
            // Even an empty attestation can conflict with retained rows.
            // Date that floor so fresh unanimous pushes can supersede it.
            if w.mask != 0 || w.attested.is_some() || w.polled > 1 || w.complete {
                self.note_floor(asked, received);
            }
            if let Some(limit) = w
                .attested
                .filter(|&n| self.coverage.observed.count_ones() as usize > n)
            {
                // Retiring an omitted rank cannot validate a contradictory
                // shrink. Restore only independent evidence, not push bounds.
                self.coverage.expected = self.coverage.expected.max(previous.expected);
                // A narrow poll cannot verify a shrink, but its limit
                // still constrains sums of conflicting measurements.
                let advertised = samples
                    .iter()
                    .map(RankSample::advertised_width)
                    .max()
                    .unwrap_or(0);
                let known = advertised.max(self.polled.map_or(0, |(n, ..)| n));
                let prior = self.conflict.filter(|&n| n > 0).unwrap_or(known);
                self.conflict = Some(if prior > 0 {
                    prior.min(limit)
                } else if w.complete || (w.verified.is_some() && self.retired_before.is_some()) {
                    // After a remap, a full attestation also limits delayed
                    // rows before KV profiling. A legacy stream with no
                    // retirement evidence can still be wider than that poll.
                    limit
                } else {
                    0
                });
                load.dp_rank_count_unverified = true;
                // A contradiction revokes width verification but cannot
                // readmit ranks excluded by the last complete listing.
                self.polled = None;
                // A competing push can invalidate the width without
                // making a previously omitted rank's limit current.
                if w.complete {
                    Self::advance_dates(
                        &mut self.excluded_at,
                        self.omitted_mask & !w.mask,
                        received,
                    );
                }
                return self.bump(samples, asked, false, Some((w, rows)));
            }
        }
        let swapped = (w.complete || full_listing) && w.mask != 0 && {
            let remapped = self.polled_mask != 0 && self.polled_mask != w.mask;
            if full_listing {
                // A partial poll may have observed two generations before
                // any complete listing. Retiring the extra IDs dates that swap.
                if date_departure {
                    self.retire_before(asked);
                }
                self.confirm_members(w.mask, asked);
            }
            self.note_listing(w.mask, received);
            self.conflict.take().is_some() || remapped
        };
        // A profiled legacy poll may shrink the width back to a previously
        // attested set. Matching rank IDs do not make that attestation current.
        let changed = departed || swapped || self.coverage.floor() < previous.floor();
        let prev = self.polled.map(|(p, ..)| p);
        let verified = load.verified_dp_rank_count().map(|n| n as usize);
        let floor = self
            .coverage
            .floor()
            .max(if w.complete { 0 } else { floor_before });
        // Spliced pushes cannot complete the original poll's membership.
        let accepted = verified.filter(|&v| {
            w.pinned || (full_listing && (w.complete || prev.is_none_or(|p| v >= p)) && v >= floor)
        });
        if let Some(v) = accepted {
            self.polled = Some((v, asked, received));
            self.note_listing(w.mask, received);
        } else {
            load.dp_rank_count_unverified |= verified.is_some();
            if changed {
                // A legacy poll can replace membership without certifying it.
                self.polled = None;
            }
        }
        if changed || prev.zip(verified).is_some_and(|(p, v)| p != v) {
            self.bump(samples, asked, accepted.is_some(), None);
            // The poll can establish membership while a row spliced into
            // its answer was sampled before that membership took effect.
            load.dp_rank_count_unverified |= samples.iter().any(|s| {
                s.pushed_sample_at.is_some_and(|t| t < asked)
                    && matches!(s.width, RowWidth::Unverified(_))
            });
        }
    }
}

type PolledRankWidth = (Weak<dyn Worker>, WidthAnchor);

/// A row can retain a numeric lower bound without certifying that width.
/// Only a legacy row (`Unknown`) may rely on independent corroboration.
#[derive(Clone, Copy)]
enum RowWidth {
    Unknown(usize),
    Unverified(usize),
    // The anchor owns the poll's width. A poll can corroborate the row
    // without changing the independent bound retained from a push.
    Verified { count: usize, pushed_floor: usize },
}

impl Default for RowWidth {
    fn default() -> Self {
        Self::Unknown(0)
    }
}

impl RowWidth {
    fn pushed_floor(self) -> usize {
        match self {
            Self::Unknown(n) | Self::Unverified(n) => n,
            Self::Verified { pushed_floor, .. } => pushed_floor,
        }
    }
}

/// A fallback union can span successive frontends. Keep it separate from
/// widths learned directly from a declaration or a single poll.
#[derive(Clone, Copy, Default)]
struct RankCoverage {
    expected: usize,
    observed: u64,
}

impl RankCoverage {
    /// Count global rank IDs, including those seen only on a previous poll.
    fn floor(self) -> usize {
        self.expected.max(self.observed.count_ones() as usize)
    }

    /// An attested listing replaces speculative IDs even before KV profiling.
    /// Only a complete poll or a departure can shrink the independent width.
    fn observe(&mut self, poll: &PolledWidth, ranks: u64, reset_width: bool, verified: bool) {
        let expected = poll.declared.max(poll.polled);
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

/// Compare registration identity without reviving a removed worker.
fn same_worker_weak(weak: &Weak<dyn Worker>, worker: &Arc<dyn Worker>) -> bool {
    weak.strong_count() > 0 && std::ptr::addr_eq(weak.as_ptr(), Arc::as_ptr(worker))
}

/// Only unpinned workers track rank sets, each bounded by `MAX_RANKS`.
fn rank_bit(rank: i32) -> u64 {
    const { assert!(value_bounds::MAX_RANKS <= u64::BITS as usize) };
    if value_bounds::considers(None, rank) {
        1_u64 << rank
    } else {
        0
    }
}

/// Distinct managed rank IDs, independent of row order and the lowest ID.
fn rank_mask(load: &WorkerLoadResponse) -> u64 {
    load.loads
        .iter()
        .fold(0, |mask, row| mask | rank_bit(row.dp_rank))
}

/// Both native transports name ranks before KV profiling completes.
fn carries_per_rank_telemetry(worker: &dyn Worker, load: &WorkerLoadResponse) -> bool {
    matches!(
        worker.connection_mode(),
        ConnectionMode::Grpc | ConnectionMode::Zmq
    ) || load.has_absolute_token_data()
}

/// Whether a poll establishes the complete set of managed DP ranks.
///
/// A direct ZMQ cache knows the connected rank table even without token
/// capacity. Remote replies still need absolute capacity so an aggregate
/// scrape or an older servicer cannot retract an omitted rank.
fn confirms_complete_ranks(worker: &dyn Worker, load: &WorkerLoadResponse) -> bool {
    if load.loads.is_empty() {
        load.dp_rank_count <= 0
    } else if *worker.connection_mode() == ConnectionMode::Zmq {
        load.verified_dp_rank_count().is_some()
    } else {
        load.has_absolute_token_data() && load.lists_every_rank()
    }
}

/// Floor a non-empty per-rank poll's `dp_rank_count` at the worker's static
/// declared DP width while leaving aggregated ratio-only `/metrics` scrapes complete.
fn floor_declared_rank_count(worker: &Arc<dyn Worker>, load: &mut WorkerLoadResponse) {
    if !load.loads.is_empty()
        && load.ranks_are_dp_ranks()
        && carries_per_rank_telemetry(worker.as_ref(), load)
    {
        let declared = declared_dp_ranks(worker).unwrap_or(1);
        if declared > 1 {
            let floor = i32::try_from(declared).unwrap_or(i32::MAX);
            if floor > load.dp_rank_count {
                load.dp_rank_count = floor;
                load.dp_rank_count_unverified = true;
            }
        }
    }
}

/// What merging a poll's answer into a pushed file did to the answer.
#[derive(Default)]
struct MergedPoll {
    /// An earlier generation or overlapping poll cannot end confirmation.
    stale: bool,
    pushed: usize,
    replaced_push: bool,
    /// All outgoing limits came from one eligible pushed batch.
    queued_window: bool,
    /// Rows with a polled window but an already judged push's pressure.
    copied_pressure: usize,
    /// Membership changed enough to judge an all-push report again.
    rejudge: bool,
}

/// What one poll says of a worker's DP rank width (captured before splicing).
struct PolledWidth {
    pinned: bool,
    declared: usize,
    polled: usize,
    complete: bool,
    mask: u64,
    verified: Option<usize>,
    retraction: bool,
    attested: Option<usize>,
    unverified: bool,
}

impl PolledWidth {
    fn of(worker: &Arc<dyn Worker>, load: &WorkerLoadResponse) -> Self {
        let pinned = worker.dp_rank().is_some();
        let mask = if pinned { 0 } else { rank_mask(load) };
        let polled = if pinned {
            usize::from(!load.loads.is_empty())
        } else {
            // Native counts include connected ranks without a reading.
            // TokenSpeed uses its ZMQ rank table. HTTP uses the row count.
            let advertised = if matches!(
                worker.connection_mode(),
                ConnectionMode::Grpc | ConnectionMode::Zmq
            ) {
                usize::try_from(load.dp_rank_count).unwrap_or(0)
            } else {
                0
            };
            (mask.count_ones() as usize).max(advertised)
        };
        let unverified =
            load.dp_rank_count_unverified || load.loads.iter().any(|r| r.is_placeholder);
        let attested =
            (!unverified && load.dp_rank_count > 0).then_some(load.dp_rank_count as usize);
        let self_contradicts =
            !pinned && attested.is_some_and(|n| (mask.count_ones() as usize) > n);
        Self {
            pinned,
            declared: declared_dp_ranks(worker).unwrap_or(1),
            polled,
            complete: !self_contradicts && confirms_complete_ranks(worker.as_ref(), load),
            mask: if carries_per_rank_telemetry(worker.as_ref(), load) {
                mask
            } else {
                0
            },
            verified: load.verified_dp_rank_count().map(|n| n as usize),
            retraction: load.loads.is_empty() && load.dp_rank_count <= 0,
            attested,
            unverified: unverified || self_contradicts,
        }
    }
}

/// Cache revisions order local KV changes without redating pressure.
/// For an unversioned tie, clearing the last request still wins.
fn native_order(row: &SchedulerLoadSnapshot) -> (Option<Instant>, u16, bool) {
    let drained = row.num_running_reqs == 0
        && row.num_waiting_reqs == 0
        && row.num_waiting_uncached_tokens == 0
        && row.num_resident_tokens.unwrap_or(0) == 0;
    (row.sampled_at, row.native_revision, drained)
}

impl PushedFile {
    /// Keep native poll-only peers in later stream votes and publications.
    /// They have no stream receipt until their own observation arrives.
    fn seed_native_rows(&mut self, load: &WorkerLoadResponse, version: Option<(u64, u64)>) {
        let width = load
            .verified_dp_rank_count()
            .map_or(RowWidth::Unverified(0), |n| RowWidth::Verified {
                count: n as usize,
                pushed_floor: 0,
            });
        for row in &load.loads {
            let Some(at) = row.sampled_at else {
                continue;
            };
            if !value_bounds::considers(self.pusher.dp_rank(), row.dp_rank) || row.is_placeholder {
                continue;
            }
            if let Err(i) = self
                .report
                .loads
                .binary_search_by_key(&row.dp_rank, |r| r.dp_rank)
            {
                let sample = RankSample::default().polled(
                    (at, at),
                    Duration::ZERO,
                    row,
                    version,
                    width,
                    false,
                );
                self.samples.insert(i, sample);
                self.report.loads.insert(i, row.clone());
            }
        }
    }

    /// A poll-laid row has no push time and blocks push-only confirmation.
    fn oldest_push(&self) -> Option<Instant> {
        self.samples
            .iter()
            .map(|s| s.pushed_sample_at)
            .min()
            .flatten()
    }

    fn note_vote(&mut self, version: Option<(u64, u64)>, vote: Option<bool>) {
        // A veto resets the writer's consecutive clears. Abstentions do
        // not, even when the next poll removes the abstaining row.
        let (Some(_), Some(veto)) = (version, vote) else {
            return;
        };
        for sample in &mut self.samples {
            if sample.belongs_to(version) && (veto || !sample.verdict_excluded) {
                if let Some(counted) = &mut sample.push_clear_counted {
                    *counted = !veto;
                }
            }
        }
    }

    fn pushed_by(&self, worker: &Arc<dyn Worker>) -> bool {
        Arc::ptr_eq(&self.pusher, worker)
    }

    /// An empty report started by `pusher`, seeded with its `WidthAnchor`.
    fn started_by(pusher: &Arc<dyn Worker>, width: WidthAnchor) -> Self {
        let required = width.pending;
        Self {
            report: WorkerLoadResponse {
                dp_rank_count_unverified: true,
                ..WorkerLoadResponse::default()
            },
            width,
            pusher: Arc::clone(pusher),
            last_push_receipt: None,
            next_completion: 0,
            samples: Vec::new(),
            series_held: false,
            queued: false,
            confirmation: Confirmation {
                required,
                ..Default::default()
            },
            pruned: FxHashMap::default(),
        }
    }

    /// When a file spans two frontends, a complete set of matching
    /// push advertisements corroborates the new poll's smaller ID set.
    fn confirms_pushed_set(&self, poll: &PolledWidth) -> bool {
        self.report
            .loads
            .iter()
            .zip(&self.samples)
            .filter(|(row, sample)| {
                poll.mask & rank_bit(row.dp_rank) != 0 && sample.advertised_width() == poll.polled
            })
            .count()
            == poll.polled
    }

    /// A poll can confirm a rank's membership without redating its load.
    /// A retraction or confirmed remap invalidates every earlier reading,
    /// even if a cold placeholder later names the same rank.
    fn invalidated_ranks(&self, rows: usize, include_replays: bool) -> u64 {
        let w = &self.width;
        self.report
            .loads
            .iter()
            .zip(&self.samples)
            .fold(0, |mask, (row, s)| {
                let bit = rank_bit(row.dp_rank);
                // A rejection leaves an independently polled limit intact.
                if (include_replays
                    && s.rejected
                    && (s.pushed_sample_at.is_some()
                        || !matches!(s.width, RowWidth::Verified { count, .. } if count == rows)))
                    || s.explicit_width.is_some_and(|(n, sampled)| {
                        n < rows && s.pushed_sample_at.is_none_or(|at| sampled == at)
                    })
                {
                    return mask | bit;
                }
                let Some(at) = s.pushed_sample_at else {
                    return mask;
                };
                // An unverified listing can rule out counting an old
                // capacity without retiring the rank's overload vote.
                // A rank still outside the listing can be racing the
                // poll itself. Use the original barrier for that case.
                if ((w.polled_mask == 0 || w.polled_mask & bit != 0)
                    && w.last_exclusion(row.dp_rank).is_some_and(|end| at <= end))
                    || (w.polled_mask != 0
                        && w.polled_mask & bit == 0
                        && w.barrier.is_some_and(|barrier| at < barrier))
                {
                    return mask | bit;
                }
                // The newer advertisement still supports remaps. Its
                // timestamp cannot make a superseded reading current.
                let superseded = s.last_pushed_at.is_some_and(|latest| at < latest);
                if superseded || w.retired(row.dp_rank, at) {
                    mask | bit
                } else {
                    mask
                }
            })
    }

    fn exceeds_conflict_width(&self, rows: usize) -> bool {
        self.width.conflict.is_some_and(|n| n > 0 && rows > n)
    }

    fn outside_polled_set(&self) -> bool {
        self.width.polled_mask != 0 && rank_mask(&self.report) & !self.width.polled_mask != 0
    }

    /// Let agreeing pushes clear the freshness cutoff while the oldest
    /// sample advances. Share the decision across groups in the same beat.
    fn defer_confirmation(
        &mut self,
        now: Instant,
        interval: Duration,
        version: Option<(u64, u64)>,
    ) -> bool {
        let Some((asked, received)) = self.width.floor_at else {
            return false;
        };
        let rows = self.samples.len();
        let mut oldest = now;
        let mut latest_receipt = asked;
        for s in &self.samples {
            if !s.belongs_to(version) {
                return false;
            }
            // A late batch can still be catching up to a polled row.
            // Only use it to measure progress, never to replace that row.
            let Some((receipt, width, at)) = s.confirmation_timing() else {
                return false;
            };
            // A receipt-only replay proves stream liveness, but cannot
            // renew the observation that earned this deferral.
            if receipt <= asked
                || width != rows
                || now.saturating_duration_since(receipt) >= interval
            {
                return false;
            }
            oldest = oldest.min(at);
            latest_receipt = latest_receipt.max(receipt);
        }
        if rows == 0
            || oldest.saturating_duration_since(received) > push_margin(self.pusher.as_ref())
        {
            return false;
        }
        let now = now.max(latest_receipt);
        let mut defer = true;
        let mut surplus = Duration::ZERO;
        if let Some(SampleProgress {
            version: previous_version,
            checked_at,
            deferred,
            surplus: previous_surplus,
            oldest: previous,
            last_receipt,
        }) = self.confirmation.progress
        {
            let Some(elapsed) = now.checked_duration_since(checked_at) else {
                return false;
            };
            if latest_receipt == last_receipt {
                return previous_version == version && deferred && elapsed < interval;
            }
            // Different ranks can supply the oldest sample each tick.
            // Require the oldest sample to advance at least half as fast
            // as the monitor clock on average. One catch-up batch can
            // cover several short steps. Bound the credit to four ticks
            // at half speed and discard it immediately on a stall.
            let progress = oldest.saturating_duration_since(previous);
            // An unusable batch cannot move the comparison forward.
            // Charge at most one interval when the stream resumes.
            let elapsed = elapsed.min(interval);
            // The sample clock spans policies, but only progress
            // earned under the current policy can pay for a delay.
            let available = if previous_version == version {
                previous_surplus.saturating_add(progress)
            } else {
                progress
            };
            defer = !progress.is_zero() && available >= elapsed / 2;
            if defer {
                surplus = available
                    .saturating_sub(elapsed / 2)
                    .min(interval.saturating_mul(2));
            }
            oldest = oldest.max(previous);
        }
        self.confirmation.progress = Some(SampleProgress {
            version,
            checked_at: now,
            deferred: defer,
            surplus,
            oldest,
            last_receipt: latest_receipt,
        });
        defer
    }

    /// Recompute `dp_rank_count` and `dp_rank_count_unverified` fail-closed.
    fn refresh_verification(&mut self, fresh_push: bool) {
        let (rows, pinned) = (self.report.loads.len(), self.pusher.dp_rank().is_some());
        let (mut observed, mut unanimous, mut blocked) = (0, rows > 0, false);
        let mut advertised = 0;
        for s in &self.samples {
            advertised = advertised.max(s.advertised_width());
            observed = observed.max(s.width.pushed_floor());
            match s.width {
                RowWidth::Verified { count, .. } => {
                    unanimous &= count == rows;
                    blocked |= count != rows;
                }
                RowWidth::Unknown(_) => unanimous = false,
                RowWidth::Unverified(_) => (unanimous, blocked) = (false, true),
            }
        }
        let w = &mut self.width;
        // The same cardinality can name different ranks after a restart.
        // Only fresh, unanimous explicit widths can replace a polled set.
        let different_members = w.polled_mask != 0 && w.polled_mask != rank_mask(&self.report);
        let supersede = w.conflict.is_some()
            || different_members
            || w.coverage.floor() > rows
            || w.polled.is_some_and(|(p, ..)| p != rows);
        let latest = w.polled.map(|(.., a)| a).max(w.floor_at.map(|(_, r)| r));
        if let Some(at) = latest.filter(|_| unanimous && supersede) {
            let cutoff = at
                .checked_add(push_margin(self.pusher.as_ref()))
                .unwrap_or(at);
            let oldest = self
                .samples
                .iter()
                .map(|s| s.pushed_sample_at)
                .min()
                .flatten();
            if let Some(first) = oldest.filter(|&t| t > cutoff) {
                (w.polled, w.polled_mask, w.floor_at) = (None, 0, None);
                w.conflict = None;
                // Keep overlapping polls eligible to reconcile membership.
                // Earlier push readings cannot rejoin the new set.
                w.bump(&mut [], at, false, None);
                w.retire_before(first);
                w.coverage = RankCoverage {
                    expected: declared_dp_ranks(&self.pusher).unwrap_or(1).max(rows),
                    observed: rank_mask(&self.report),
                };
            }
        }
        let w = &self.width;
        let polled_w = w.polled.map(|(p, ..)| p);
        // Admission also sums unverified listings. Only current advertisements
        // or a polled set establish membership. A stale bound can raise the
        // floor, but cannot limit a declared group or attest a larger set.
        let announced = advertised.max(polled_w.unwrap_or(0));
        if !pinned
            && ((announced > 0 && rows > announced)
                || self.outside_polled_set()
                || self.exceeds_conflict_width(rows)
                || self.invalidated_ranks(rows, true) != 0
                || self.report.loads.iter().any(|row| row.is_placeholder))
        {
            observed = observed.max(rows.saturating_add(1));
        }
        let floor = w.coverage.floor().max(observed).max(polled_w.unwrap_or(0));
        let count = rows.max(if pinned { 1 } else { floor });
        self.report.dp_rank_count = i32::try_from(count).unwrap_or(i32::MAX);
        let ok = rows > 0
            && (*self.pusher.connection_mode() != ConnectionMode::Zmq
                || self.samples.iter().all(|s| !s.verdict_excluded))
            && w.conflict.is_none()
            && !blocked
            && (!different_members || w.polled_mask == 0)
            && rows == count
            // A legacy row needs independent corroboration. A conflicting
            // explicit width always blocks verification.
            && if unanimous {
                polled_w.is_none_or(|w| w == rows)
            } else {
                polled_w.or_else(|| declared_dp_ranks(&self.pusher)) == Some(rows)
            };
        self.report.dp_rank_count_unverified = !ok;
        if ok {
            if rows >= self.confirmation.replay_floor && fresh_push && self.oldest_push().is_some()
            {
                self.confirmation.replay_floor = 0;
            }
            // Poll coverage is decided after merging. Rows retained on
            // file cannot stand in for a missing row in a partial reply.
            if let Some(first) = self.oldest_push() {
                // An older poll can corroborate a legacy width, but
                // cannot satisfy a newer request for confirmation.
                if unanimous {
                    if !pinned {
                        self.width.confirm_members(rank_mask(&self.report), first);
                    }
                    // A partial poll may retain exactly the same rows.
                    // Only new evidence can discharge a pending follow-up.
                    if fresh_push {
                        self.confirmation = Confirmation::default();
                    }
                }
            }
        }
    }

    // A correction can repeat a complete published window, never
    // promote an incomplete one. Apply this to both ways of flushing.
    fn can_publish_batch(
        &self,
        monitor: &WorkerMonitor<impl Generation>,
        version: Option<(u64, u64)>,
        retiring: u64,
        now: Instant,
        interval: Duration,
    ) -> bool {
        let rows = self.samples.len() - retiring.count_ones() as usize;
        let saved = self.samples.iter().any(|s| s.sparse_limit.is_some());
        if saved && self.width.conflict.is_some() {
            return false;
        }
        let has_push = self
            .samples
            .iter()
            .zip(&self.report.loads)
            .any(|(s, r)| s.unpublished && retiring & rank_bit(r.dp_rank) == 0);
        let snapshot = (!has_push).then(|| monitor.load_state.snapshot());
        let prior = snapshot
            .as_ref()
            .and_then(|s| s.report_for_worker(&self.pusher))
            .map(|(p, ..)| p)
            .filter(|p| p.lists_every_rank() && p.loads.len() == rows);
        self.samples.iter().zip(&self.report.loads).all(|(s, row)| {
            if retiring & rank_bit(row.dp_rank) != 0 {
                return true;
            }
            if !s.belongs_to(version) || (!saved && s.pushed_sample_at.is_none()) {
                return false;
            }
            let Some(slots) = s.batch_limit(row, &self.width, rows, now, interval) else {
                return false;
            };
            has_push
                || prior.is_some_and(|p| {
                    p.loads.iter().any(|r| {
                        r.dp_rank == row.dp_rank
                            && r.sampled_at == row.sampled_at
                            && r.max_running_requests == slots
                    })
                })
        })
    }

    fn take_queued(
        &mut self,
        monitor: &WorkerMonitor<impl Generation>,
        timestamp: &mut Option<String>,
    ) -> Option<LoadOutcome> {
        self.queued = false;
        if self.report.loads.is_empty() {
            return None;
        }
        let correction_only = !self.samples.iter().any(|sample| sample.unpublished);
        if self.series_held {
            for at in 0..self.report.loads.len() {
                self.write_rank_series(at, self.pusher.model_id());
            }
            self.series_held = false;
        }
        // A late correction can be newer than the token counts on a
        // copied push. Preserve the poll's queues and pressure clock.
        if correction_only {
            if let Some(published) = monitor
                .load_state
                .snapshot()
                .get(self.pusher.url())
                .filter(|p| rank_mask(p) & !rank_mask(&self.report) != 0)
            {
                let mut load = published.clone();
                for row in &mut load.loads {
                    if let Some(source) = self.report.loads.iter().find(|r| {
                        r.dp_rank == row.dp_rank
                            && r.sampled_at.is_some()
                            && r.sampled_at == row.sampled_at
                    }) {
                        row.num_used_tokens = source.num_used_tokens;
                        row.max_total_num_tokens = source.max_total_num_tokens;
                        row.kept_used_tokens_age_ms = source.kept_used_tokens_age_ms;
                        row.kept_total_tokens_age_ms = source.kept_total_tokens_age_ms;
                    }
                }
                let rows = load.loads.len();
                monitor.floor_rank_count(&self.pusher, Some(self), &mut load, rows, false);
                return Some(LoadOutcome::report(Arc::new(load)));
            }
        }
        let mut load = self.report.clone();
        if let Some(interval) = self
            .samples
            .iter()
            .filter_map(|s| s.sparse_limit.map(|l| l.interval))
            .min()
            .filter(|_| load.lists_every_rank())
        {
            let now = self
                .last_push_receipt
                .unwrap_or_else(Instant::now)
                .max(tokio::time::Instant::now().into_std());
            let version = self.samples[0].version;
            if self.can_publish_batch(monitor, version, 0, now, interval) {
                for (s, row) in self.samples.iter().zip(&mut load.loads) {
                    if let Some(limit) = s.sparse_limit {
                        row.max_running_requests = limit.slots;
                    }
                }
            }
        }
        for sample in &mut self.samples {
            sample.unpublished = false;
        }
        self.stamp(&mut load, timestamp);
        if *self.pusher.connection_mode() == ConnectionMode::Zmq {
            // Retain the width floor but keep omitted queues and their
            // dispatch clocks out of routing after a reconnect.
            let mut samples = self.samples.iter();
            load.loads
                .retain(|_| samples.next().is_some_and(|s| !s.verdict_excluded));
            if load.loads.is_empty() {
                return None;
            }
            load.sampled_at = load.loads.iter().filter_map(|r| r.sampled_at).min();
        }
        Some(LoadOutcome::report(Arc::new(load)))
    }

    fn stamp(&mut self, load: &mut WorkerLoadResponse, timestamp: &mut Option<String>) {
        if self.report.timestamp.is_empty() {
            let at = timestamp.get_or_insert_with(|| chrono::Utc::now().to_rfc3339());
            self.report.timestamp.clone_from(at);
        }
        load.timestamp.clone_from(&self.report.timestamp);
        "pushed".clone_into(&mut load.version);
        load.sampled_at = self.report.sampled_at;
        load.aggregate = None;
    }

    // When a rank leaves, remove its sample at the same index.
    fn retain_rows(
        &mut self,
        mut keep: impl FnMut(&mut SchedulerLoadSnapshot, &mut RankSample) -> bool,
    ) {
        let pusher = &self.pusher;
        let mut models = None;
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
            } else {
                if own.last_pushed_at.is_some() || own.timing_floor.is_some() {
                    self.pruned
                        .insert(row.dp_rank, (own.last_pushed_at, own.timing_floor));
                }
                // The reports lock serializes these writes with pushes and
                // polls. After pruning, eviction can no longer find this ID.
                Metrics::remove_engine_rank_metrics(
                    pusher.url(),
                    models.get_or_insert_with(|| worker_model_ids(pusher)),
                    row.dp_rank,
                    registered_engine_role(*pusher.worker_type()),
                    |_, _| false,
                );
            }
            stays
        });
        stated.truncate(kept);
    }

    /// Liveness follows live queue readings across policy changes. An
    /// omitted rank retained for telemetry cannot make a worker wedged.
    fn live_waiting_reqs(&self) -> i64 {
        self.report
            .loads
            .iter()
            .zip(&self.samples)
            .filter(|(_, s)| !s.verdict_excluded)
            .map(|(row, _)| i64::from(row.num_waiting_reqs))
            .sum()
    }

    // Other consumers still need the telemetry of ranks last seen under an older policy or term.
    fn for_verdict<'a>(
        &self,
        report: &'a WorkerLoadResponse,
        version: Option<(u64, u64)>,
    ) -> Cow<'a, WorkerLoadResponse> {
        if self
            .samples
            .iter()
            .all(|sample| sample.counts_for_verdict(version))
        {
            return Cow::Borrowed(report);
        }
        let current = |row: &&SchedulerLoadSnapshot| {
            self.report
                .loads
                .binary_search_by_key(&row.dp_rank, |r| r.dp_rank)
                .ok()
                .is_none_or(|i| self.samples[i].counts_for_verdict(version))
        };
        Cow::Owned(WorkerLoadResponse {
            loads: report.loads.iter().filter(current).cloned().collect(),
            ..Default::default()
        })
    }

    /// One rank of the report goes to its engine series. A file is reached
    /// through the lock of the reports alone, so every live write of a
    /// pusher's series is made under that lock, where the sentinel is
    /// written too ([`WorkerMonitor::clear_series`]).
    fn write_rank_series(&self, at: usize, model_id: &str) {
        Metrics::record_engine_rank_load(
            self.pusher.as_ref(),
            model_id,
            registered_engine_role(*self.pusher.worker_type()),
            &self.report.loads[at],
        );
    }
}

/// The age exposed to readers cannot start later than the pressure
/// reading. Ordering corrections still requires the actual poll receipt.
#[derive(Clone, Copy)]
struct CountTime {
    published: Instant,
    poll: Option<Instant>,
}

impl CountTime {
    fn pushed(at: Instant) -> Self {
        Self {
            published: at,
            poll: None,
        }
    }

    fn polled(received: Instant, pressure: Instant) -> Self {
        Self {
            published: received.min(pressure),
            poll: Some(received),
        }
    }

    fn measured(self) -> Instant {
        self.poll.unwrap_or(self.published)
    }
}

/// Admission evidence only. Neither a poll nor a correction renews the sample.
#[derive(Clone, Copy)]
struct SparseLimit {
    slots: i32,
    sampled: Instant,
    interval: Duration,
    width: usize,
}

/// A push can omit either fixed token count. Its age then dates back to
/// the push or poll that supplied it, measured from this rank's sample
/// instant regardless of when another rank reported.
#[derive(Clone, Copy, Default)]
struct RankSample {
    version: Option<(u64, u64)>,
    /// The receipt of the rank's last push. A row a poll laid has none.
    received: Option<Instant>,
    /// Sample instant of a live pushed row (`None` for poll-laid rows).
    pushed_sample_at: Option<Instant>,
    /// Monotonic high-water pushed sample instant, preserved across poll-laid
    /// rows so delayed older pushes stay caught by the out-of-order guard.
    last_pushed_at: Option<Instant>,
    /// Verdict ordering starts over on a policy or term change. Width
    /// history in last_pushed_at still spans those changes.
    verdict_floor: Option<Instant>,
    /// A placeholder must postdate the reply, even when the poll
    /// borrowed request counts with an earlier measurement time.
    poll_receipt: Option<Instant>,
    /// Most recent positive width by sample time. The floor may still be
    /// higher until a profiled poll retires the older evidence.
    explicit_width: Option<(usize, Instant)>,
    /// A fallback or delayed push can replace the reading without
    /// replacing the last trusted advertisement or its sample time.
    advertised: Option<(usize, Instant)>,
    /// A sparse reply replaced the pressure but supplied no limit.
    /// Save the pushed limit only until its original sample expires.
    sparse_limit: Option<SparseLimit>,
    /// The rank's last push is in no publication yet.
    unpublished: bool,
    used: Option<CountTime>,
    total: Option<CountTime>,
    /// Oldest boundary a delayed count must clear, even if the
    /// current reading carries no corresponding measurement.
    count_floor: Option<Instant>,
    verdict_excluded: bool,
    /// A retired or out-of-order push left the live reading intact.
    /// Keep unpinned capacity partial until a fresh push or poll confirms it.
    rejected: bool,
    /// Latest timing-only observation, even after a complete poll
    /// consumes the deferral. Never use it to judge a live reading.
    timing_floor: Option<Instant>,
    /// A push newer than the last push but older than a poll can
    /// advance the confirmation clock without voting or counting slots.
    delayed: Option<(Instant, usize, Instant)>, // receipt, width, sample time
    /// Whether this push or native observation contributed to a versioned
    /// clear. Repeated reads carry the value. Remote polls use None.
    push_clear_counted: Option<bool>,
    /// The stream advanced without a new pressure reading. A token
    /// correction can do this without invalidating rank membership.
    receipt_only: bool,
    width: RowWidth,
}

impl RankSample {
    fn limit_for_sparse_poll(
        &self,
        row: &SchedulerLoadSnapshot,
        anchor: &WidthAnchor,
        width: usize,
        interval: Duration,
    ) -> Option<SparseLimit> {
        if let Some(saved) = self.sparse_limit {
            return (saved.width == width).then_some(saved);
        }
        let sampled = self.pushed_sample_at?;
        // A legacy limit can complete a known set without attesting it.
        let legacy = matches!(self.width, RowWidth::Unknown(_))
            && anchor.confirmed_mask & rank_bit(row.dp_rank) != 0
            && anchor.confirmed_mask.count_ones() as usize == width;
        (row.max_running_requests > 0
            && !row.is_placeholder
            && (legacy || self.advertised == Some((width, sampled))))
        .then_some(SparseLimit {
            slots: row.max_running_requests,
            sampled,
            interval,
            width,
        })
    }

    // Polls and flushes can both consume the last push of a batch.
    // A flushed peer must still be fresh, even if its pressure cannot vote.
    fn batch_limit(
        &self,
        row: &SchedulerLoadSnapshot,
        anchor: &WidthAnchor,
        width: usize,
        now: Instant,
        interval: Duration,
    ) -> Option<i32> {
        if row.is_placeholder || self.rejected {
            return None;
        }
        let (slots, at, fresh) = if let Some(saved) = self.sparse_limit {
            if saved.width != width || anchor.retired(row.dp_rank, saved.sampled) {
                return None;
            }
            (
                saved.slots,
                saved.sampled,
                now.saturating_duration_since(saved.sampled) < interval.min(saved.interval),
            )
        } else {
            let at = self.pushed_sample_at.or_else(|| {
                self.poll_receipt
                    .and(row.sampled_at)
                    .filter(|&at| !anchor.retired(row.dp_rank, at))
            })?;
            (
                row.max_running_requests,
                at,
                self.unpublished || now.saturating_duration_since(at) < interval,
            )
        };
        (slots > 0
            && fresh
            && anchor
                .last_exclusion(row.dp_rank)
                .is_none_or(|end| at > end))
        .then_some(slots)
    }

    fn confirmation_timing(&self) -> Option<(Instant, usize, Instant)> {
        self.delayed.or_else(|| {
            let (width, at) = self.explicit_width?;
            (!self.rejected
                && self.pushed_sample_at == Some(at)
                && self.last_pushed_at == Some(at)
                && self.timing_floor.is_none_or(|floor| at > floor))
            .then_some((self.received?, width, at))
        })
    }

    /// A late heartbeat can carry a newer count than a core-only row
    /// inherited. Date each count separately without redating the row.
    fn merge_counts(
        &mut self,
        row: &mut SchedulerLoadSnapshot,
        fresh: &SchedulerLoadSnapshot,
        fields: LoadTelemetry,
        at: Instant,
    ) -> bool {
        if row.is_placeholder || self.count_floor.is_some_and(|floor| at <= floor) {
            return false;
        }
        // A poll can carry pushed pressure without accepting its
        // capacity. Count corrections follow that pressure's clock.
        let Some(current) = self
            .pushed_sample_at
            .or_else(|| self.push_clear_counted.and(row.sampled_at))
        else {
            return false;
        };
        let mut changed = false;
        if fields.contains(LoadTelemetry::USED_TOKENS)
            && row.kept.contains(LoadTelemetry::USED_TOKENS)
            && self.used.is_none_or(|old| old.measured() < at)
        {
            row.num_used_tokens = fresh.num_used_tokens;
            self.used = Some(CountTime::pushed(at));
            changed = true;
            row.kept_used_tokens_age_ms = age_at(&mut self.used, true, current);
        }
        if fields.contains(LoadTelemetry::TOTAL_TOKENS)
            && row.kept.contains(LoadTelemetry::TOTAL_TOKENS)
            && self.total.is_none_or(|old| old.measured() < at)
        {
            row.max_total_num_tokens = fresh.max_total_num_tokens;
            self.total = Some(CountTime::pushed(at));
            changed = true;
            row.kept_total_tokens_age_ms = age_at(&mut self.total, true, current);
        }
        changed
    }

    /// Splice current pressure without losing a measured poll limit
    /// or borrowing counts from an earlier membership.
    fn reconcile_limits(
        &mut self,
        row: &mut SchedulerLoadSnapshot,
        polled: &SchedulerLoadSnapshot,
        (asked, received): (Instant, Instant),
    ) {
        if row.max_running_requests == 0 && polled.max_running_requests > 0 {
            row.max_running_requests = polled.max_running_requests;
        }
        if self.count_floor.is_some_and(|floor| received <= floor) {
            return;
        }
        let at = row.sampled_at.unwrap_or(received);
        // An age cannot encode a time later than this row. Keep the
        // same absolute time the first publication could represent.
        let measured = (polled.max_total_num_tokens > 0).then_some(CountTime::polled(received, at));
        if self.used.is_none_or(|t| t.measured() < asked) {
            row.num_used_tokens = polled.num_used_tokens;
            self.used = measured;
            row.kept.insert(LoadTelemetry::USED_TOKENS);
            row.kept_used_tokens_age_ms = age_at(&mut self.used, true, at);
        }
        if self.total.is_none_or(|t| t.measured() < asked) {
            row.max_total_num_tokens = polled.max_total_num_tokens;
            self.total = measured;
            row.kept.insert(LoadTelemetry::TOTAL_TOKENS);
            row.kept_total_tokens_age_ms = age_at(&mut self.total, true, at);
        }
    }

    /// A poll can corroborate a retained push even after an older
    /// receipt. Its own width and time must both match the new set.
    fn corroborate(&mut self, target: usize, asked: Instant) {
        if self.rejected
            && self.width.pushed_floor() <= target
            && self
                .pushed_sample_at
                .is_some_and(|at| at >= asked && self.advertised == Some((target, at)))
        {
            self.rejected = false;
            self.width = RowWidth::Verified {
                count: target,
                pushed_floor: target,
            };
        }
    }

    fn advertised_width(&self) -> usize {
        self.advertised.map_or(0, |(n, _)| n)
    }

    fn belongs_to(&self, version: Option<(u64, u64)>) -> bool {
        self.version == version
    }

    fn counts_for_verdict(&self, version: Option<(u64, u64)>) -> bool {
        !self.verdict_excluded && (version.is_none() || self.belongs_to(version))
    }

    // A receipt breaks ties only within one term and generation. Either
    // source can finish after a newer version has already updated the rank.
    fn keeps_rank(&self, version: Option<(u64, u64)>, pushed_since: bool) -> bool {
        self.version > version || (pushed_since && self.belongs_to(version))
    }

    /// Replace a reading while preserving the ordering of earlier pushes.
    fn polled(
        self,
        (asked, at): (Instant, Instant),
        margin: Duration,
        row: &SchedulerLoadSnapshot,
        version: Option<(u64, u64)>,
        width: RowWidth,
        clear_floor: bool,
    ) -> Self {
        // The servicer can report handshake capacity before the first
        // scheduler snapshot. Only usage needs a non-placeholder row.
        let measured = (row.max_total_num_tokens > 0
            && self.count_floor.is_none_or(|floor| at > floor))
        .then_some(CountTime::polled(at, row.sampled_at.unwrap_or(at)));
        Self {
            version,
            received: None,
            pushed_sample_at: None,
            last_pushed_at: self.last_pushed_at,
            poll_receipt: Some(at).max(self.poll_receipt.filter(|_| self.belongs_to(version))),
            // A native cache records its exact observation time. Remote
            // pushes allow for the transport margin before the request.
            verdict_floor: (if margin.is_zero() { at } else { asked.min(at) })
                .checked_sub(margin)
                .max(self.verdict_floor.filter(|_| self.belongs_to(version))),
            explicit_width: None,
            advertised: if clear_floor { None } else { self.advertised },
            sparse_limit: None,
            unpublished: false,
            used: measured.filter(|_| !row.is_placeholder),
            total: measured,
            count_floor: self.count_floor.max(row.is_placeholder.then_some(at)),
            verdict_excluded: false,
            rejected: false,
            timing_floor: self.timing_floor,
            delayed: None,
            push_clear_counted: None,
            receipt_only: false,
            width,
        }
    }

    fn date(
        &mut self,
        entry: &mut SchedulerLoadSnapshot,
        (at, received): (Instant, Instant),
        version: Option<(u64, u64)>,
        width: RowWidth,
    ) {
        // Retired telemetry may replace an excluded row, but an old
        // receipt cannot move this generation's verdict time backwards.
        self.poll_receipt = self.poll_receipt.filter(|_| self.belongs_to(version));
        self.verdict_floor = Some(at).max(self.verdict_floor.filter(|_| self.belongs_to(version)));
        self.version = version;
        self.received = Some(received);
        self.pushed_sample_at = Some(at);
        self.last_pushed_at = Some(self.last_pushed_at.map_or(at, |prev| prev.max(at)));
        self.unpublished = true;
        self.sparse_limit = None;
        self.rejected = false;
        self.push_clear_counted = Some(false);
        self.receipt_only = false;
        self.width = width;
        let kept = entry.kept;
        let used = kept.contains(LoadTelemetry::USED_TOKENS);
        let total = kept.contains(LoadTelemetry::TOTAL_TOKENS);
        entry.kept_used_tokens_age_ms = age_at(&mut self.used, used, at);
        entry.kept_total_tokens_age_ms = age_at(&mut self.total, total, at);
        if entry.is_placeholder {
            // Handshake capacity is real. The cold usage zero is not
            // a measurement, and pre-restart counts must stay out.
            self.count_floor = self.count_floor.max(Some(at));
            self.used = None;
            entry.kept.insert(LoadTelemetry::USED_TOKENS);
            entry.kept_used_tokens_age_ms = None;
            if total || entry.max_total_num_tokens <= 0 {
                self.total = None;
                entry.kept_total_tokens_age_ms = None;
            }
        }
    }
}

/// How old a count is at `at`, the sample of the record that wrote its
/// entry, in milliseconds. A count the record states (`kept` is false) is
/// stated at `at` from here on and has no age. A count the entry keeps is
/// as old as the time since its statement, rounded up to a whole
/// millisecond: a reader ends the count by this age, and a count must
/// never read younger than it is. The time is taken whole at each record
/// and never summed, so no rounding adds up over the records between two
/// statements. `None` where no statement is on file.
fn age_at(stated: &mut Option<CountTime>, kept: bool, at: Instant) -> Option<u32> {
    if !kept {
        *stated = Some(CountTime::pushed(at));
        return None;
    }
    let time = stated.as_mut()?;
    // Once readers have seen a poll count on an earlier pressure
    // sample, publishing it again cannot make the count younger.
    if time.poll.is_some() {
        time.published = time.published.min(at);
    }
    let since = at.saturating_duration_since(time.published);
    Some(u32::try_from(since.as_nanos().div_ceil(1_000_000)).unwrap_or(u32::MAX))
}

/// The rank of each entry `report` holds at or past `width`, its worker's
/// own width: a report taken off the file, or the load of a row the batch
/// removed. A rollup's row names a rank once for each downstream worker
/// that holds it, so a rank can come more than once. The sentinel of the
/// worker's series covers the width and each of these ranks once, and no
/// rank between.
fn ranks_past(report: &WorkerLoadResponse, width: usize) -> impl Iterator<Item = i32> + '_ {
    report
        .loads
        .iter()
        .map(|load| load.dp_rank)
        .filter(move |rank| usize::try_from(*rank).is_ok_and(|rank| rank >= width))
}

/// Set `worker`'s `smg_engine_*` series to the sentinel, rank by rank, for
/// its own width and each rank `ended` holds past it: a rank's load series
/// under each of the worker's models, and its pair series, which carry no
/// model. `ended` is the report or the row that ends with the worker's
/// feed, where there is one. A series a live writer writes is left: the
/// writer asks `live` whether a live writer holds an entry of the rank
/// that passes the series' test, under a model's label or, given none,
/// under any ([`Metrics::remove_engine_rank_metrics`]). Its callers hold
/// the lock of the reports, under which every series is written.
#[cold]
fn write_sentinel(
    worker: &Arc<dyn Worker>,
    ended: Option<&WorkerLoadResponse>,
    live: impl Fn(Option<&str>, i32, &LoadTest<'_>) -> bool,
) {
    let url = worker.url();
    let mut width = worker.dp_size().unwrap_or(1).max(1);
    if *worker.connection_mode() == ConnectionMode::Http && worker.dp_rank().is_none() {
        // A grouped HTTP engine reports its full width for routing. Its load
        // series only cover the ranks that an unpinned report can publish.
        width = width.min(value_bounds::MAX_RANKS);
    }
    let mut ranks: Vec<i32> = (0..width)
        .filter_map(|rank| i32::try_from(rank).ok())
        .chain(
            ended
                .into_iter()
                .flat_map(|report| ranks_past(report, width)),
        )
        .collect();
    // An ended row can name a far rank more than once: one pass a rank.
    ranks.sort_unstable();
    ranks.dedup();
    // A worker can serve multiple models (one load group per model),
    // so sentinel every model's series — not just the primary.
    let models = worker_model_ids(worker);
    // The worker's load series carry the role it is registered in.
    let role = registered_engine_role(*worker.worker_type());
    for rank in ranks {
        Metrics::remove_engine_rank_metrics(url, &models, rank, role, |label, test| {
            live(label, rank, test)
        });
    }
}

/// Load monitoring service that subscribes to `WorkerRegistry` events.
pub struct WorkerMonitor<G> {
    worker_registry: Arc<WorkerRegistry<G>>,
    /// Where the monitor's facts go ([`LoadSink`]): the sink [`Self::new`]
    /// builds over the registry and the routing side, or the one a host
    /// hands to [`Self::with_sink`].
    sink: Arc<dyn LoadSink>,
    /// The cache of rank loads that the sink [`Self::new`] builds writes.
    /// Under a host's sink nothing writes it and it stays empty.
    pub worker_load_manager: Arc<WorkerLoadManager>,
    default_interval: Duration,
    /// When set, force load polling even if no load-aware routing policy is
    /// active (`--engine-metrics`). Every successful poll is re-exported.
    engine_metrics: bool,
    /// `--disable-load-monitoring`: restore the conditional poll gate (a
    /// load-aware/dp-rank policy, engine metrics, or overload protection on a
    /// group member still forces the poll) instead of polling every group
    /// unconditionally from registration onward.
    conditional_polling: bool,
    /// Shared immutable load snapshots: group ticks and the eviction flusher
    /// publish here; routing readers grab `Arc` snapshots.
    load_state: Arc<LoadState<G>>,
    /// What each worker's probes established about its native load routes,
    /// so discovery is not repeated every tick. A worker whose routes are
    /// all absent is served from `/metrics`. Cleared by
    /// [`Self::evict_worker_loads`], which also runs on `Replaced` — an
    /// in-place image upgrade that adds or removes an endpoint is
    /// re-discovered. A memo is on file with its worker and the number of
    /// the round that put it ([`NativeLoadsFile`]), so a round of the
    /// replaced worker that started ahead of the first round of the worker
    /// now at the URL, and an older round of that worker itself, leave its
    /// memo as it is, whenever they begin and end.
    native_loads_memo: Arc<DashMap<String, NativeLoadsFile>>,
    group_handles: Mutex<HashMap<WorkerGroupKey, GroupState>>,
    polls: Mutex<PollOrder>,
    delivered: Condvar,
    /// The workers with a fetch open in a loop, with its run ([`FetchClaims`]).
    fetching: Arc<Mutex<FxHashMap<usize, u64>>>,
    event_task: Mutex<Option<JoinHandle<()>>>,
    eviction_flush_task: Mutex<Option<JoinHandle<()>>>,
    liveness_sweep_task: Mutex<Option<JoinHandle<()>>>,
    /// Each worker's report from its pushed records, in the poll's shape with
    /// the ranks sorted, as its stream and the poll last left it: a record
    /// pushed on the KV-event stream replaces its rank's entry in place
    /// ([`Self::apply_pushed_load`]), a poll's entry replaces a rank's that
    /// pushed nothing since the poll began ([`Self::lay_polled`]).
    /// A record's readers borrow it, and the coalesced publish copies it
    /// once per window, so a record builds no report of its own. This map
    /// is keyed by the worker's URL, a string of the gateway's own, and
    /// every record looks its worker up in it: it hashes with FxHash. The
    /// sink is called under this map's lock at a record and at a poll's
    /// answer: the lock rule of [`LoadSink`]. Each report stands with the
    /// incarnation that started it ([`PushedFile`]).
    pushed_reports: Mutex<FxHashMap<String, PushedFile>>,
    /// Pre-push DP rank width and invalidation state learned from polls per URL;
    /// consumed when the incarnation starts its `PushedFile`.
    polled_dp_ranks: Mutex<FxHashMap<String, PolledRankWidth>>,
    /// A join can take its own pending report without flushing other workers.
    /// The queue holds the worker alive while its address is the key.
    pending_pushed: Mutex<FxHashMap<usize, Arc<dyn Worker>>>,
    pushed_notify: Arc<Notify>,
    pushed_flush_task: Mutex<Option<JoinHandle<()>>>,
    /// What the polls did, for a host's read ([`Self::poll_totals`]). A
    /// group's tick adds to it, and nothing else does.
    poll_counts: Arc<PollCounts>,
    /// The sink [`Self::new`] built, to judge a poll while its rows are known.
    classic: Option<Arc<ClassicLoadSink<G>>>,
}

/// Each member gets its own rows, or `None` when the fetch failed.
type MemberAnswer = (Arc<dyn Worker>, Option<WorkerLoadResponse>);
type EngineAnswer = Vec<MemberAnswer>;

struct HostRanks {
    // An empty answer names only departures: each rank's receipt says whether it is newer.
    newer: Option<FxHashSet<i32>>,
    leaving: FxHashSet<i32>,
}

/// Telemetry a record does not carry (an event batch's record is the core
/// only; a heartbeat's and a stream's first carry it all) stays what the
/// last record that carried it said, so the gauges and `GET /loads` keep
/// the engine's figures between heartbeats. Absent is absent: a section the
/// engine never reports stays unset. `previous` is the rank's entry the
/// record replaces; what it keeps moves out of it. `carried` is the
/// record's own word on what it carries. The mark of what the record did
/// not state (`SchedulerLoadSnapshot::kept`) is the fresh snapshot's own,
/// written at its making, and nothing here sets the mark. How old a kept
/// token count is, which the entry offers by name with it, is written
/// behind this call ([`RankSample::date`]).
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
const PUSHED_ONE_WAY_MARGIN: Duration = Duration::from_millis(20);

fn push_margin(worker: &dyn Worker) -> Duration {
    if *worker.connection_mode() == ConnectionMode::Zmq {
        Duration::ZERO
    } else {
        PUSHED_ONE_WAY_MARGIN
    }
}

/// Pushed reports are published into the shared snapshot in one rebuild per
/// window: the rebuild is O(fleet) pointer work, the records arrive per
/// scheduler step from every engine, and a worker's poll-shaped copy is made
/// once per window, not per record. Routing reads the snapshot, so a record
/// steers within a window of its receipt; the policies' dispatch credit
/// covers the gap. Twenty milliseconds is about one scheduler step, and at
/// fifty rebuilds a second a thousand-worker fleet spends well under a
/// percent of a core here.
const PUSHED_PUBLISH_WINDOW: Duration = Duration::from_millis(20);
/// A group's polled answers that come within this window of the first share
/// one publish: the window of the pushed reports, and for its reason. The
/// engines of a group asked at one instant answer together, so their tick is
/// one rebuild and one word to the sink; an engine that answers later is
/// published when it does. The window is kept as well as the loop is
/// scheduled, and a batch ends with its tick: two answers on either side of
/// a tick's end are two publishes.
const POLLED_PUBLISH_WINDOW: Duration = PUSHED_PUBLISH_WINDOW;

/// Debounce window for batching worker evictions into one snapshot rebuild.
/// Registry churn (a rollout, a scale-down) emits removals as a gradual
/// stream; waiting a beat lets the whole wave land in a single publish while
/// staying far below the polling cadence that refreshes live entries.
const EVICTION_DEBOUNCE: Duration = Duration::from_millis(20);

impl<G> Debug for WorkerMonitor<G> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerMonitor")
            .field("default_interval", &self.default_interval)
            .finish_non_exhaustive()
    }
}

impl<G: Generation> WorkerMonitor<G> {
    /// Construct a `WorkerMonitor` without spawning any background work.
    ///
    /// The caller must invoke [`Self::start_event_loop`] once initial
    /// workers have been registered. Until then, `worker_load_manager`
    /// is still safe to read; it just stays empty.
    ///
    /// By default the sink writes overload vetoes on the registry's workers.
    /// Drop skips reset. A host keeping the registry clears them with
    /// [`WorkerRegistry::clear_all_overload_flags`].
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

    /// [`Self::new`] over the sink a host hands: the monitor says its facts
    /// to `sink` ([`LoadSink`]) and keeps the report a worker, the gauges,
    /// liveness and the published snapshot, which it goes on publishing.
    /// `worker_load_manager` stays empty: it is the cache of the sink
    /// [`Self::new`] builds.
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

    /// The monitor's own interval as a duration: what a group polls at where
    /// none of its workers states an interval for itself. [`Self::new`] and
    /// [`Self::with_sink`] take it in whole seconds, raised to one. This
    /// takes any duration and raises one under [`LEAST_POLL_INTERVAL`] to
    /// it. It takes the monitor by value: the interval is said before the
    /// monitor is shared and its loops start.
    #[must_use]
    pub fn with_interval(mut self, interval: Duration) -> Self {
        self.default_interval = interval.max(LEAST_POLL_INTERVAL);
        self
    }

    /// The monitor's own interval: what a group polls at where none of its
    /// workers states one for itself.
    pub fn interval(&self) -> Duration {
        self.default_interval
    }

    /// What the monitor's polls did since it was built, as plain numbers:
    /// for a host that renders series of its own and cannot read the
    /// process recorder's. The monitor's own series are written as before,
    /// and each number here moves in a group's tick alone.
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
    /// no state. Other records mark the stream live, even if the rank exceeds
    /// the report's bounds or the handle cannot start a report. Only the current
    /// handle at the URL can start or replace one. The sink and liveness still
    /// hear a worker outside `Ready`. Its rows and gauges follow when a join
    /// or flush finds it `Ready`.
    pub fn apply_pushed_load<R: LoadRecord>(
        self: &Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &R,
        received_at: Instant,
    ) {
        self.apply_load_observation(worker, dp_rank, record, received_at, None);
    }

    pub(crate) fn apply_load_observation<R: LoadRecord>(
        self: &Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &R,
        received_at: Instant,
        observed_at: Option<LoadObservation>,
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
        let margin = push_margin(worker.as_ref());
        let sampled_at = observed_at.map(|o| o.sampled_at).unwrap_or_else(|| {
            record
                .age()
                .checked_add(margin)
                .and_then(|age| received_at.checked_sub(age))
                .unwrap_or(received_at)
        });
        let url = worker.url();
        // A local change updates pressure without extending fallback deadlines.
        let receipt = observed_at
            .is_none_or(|o| o.revision == 0)
            .then_some(received_at);
        // The stream pushes: silence from this worker is judged by the
        // stream's cadence from now on (`liveness`, the stale rule).
        let runtime = worker.runtime_state();
        if let Some(state) = &runtime {
            if receipt.is_some() {
                state.note_load_record();
            }
            state.enable_load_timeline();
        } else {
            worker.enable_load_timeline();
        }
        if !value_bounds::considers(worker.dp_rank(), dp_rank) {
            return;
        }
        // Only the first record needs to copy the key.
        let mut reports = self.pushed_reports.lock();
        // Eviction writes its sentinel under this lock after changing status.
        // We either see that change or publish the gauges before the sentinel.
        let ready = runtime
            .as_deref()
            .map_or_else(|| worker.status(), |state| state.status())
            == WorkerStatus::Ready;
        let mut on_file = reports.get_mut(url).filter(|file| file.pushed_by(worker));
        if on_file.is_none() {
            // Streams can outlive removal or start before the old report's eviction.
            // The registry's handle identifies which worker can start a report.
            if !self.worker_registry.is_current_handle(worker) {
                return;
            }
            let anchor = WidthAnchor::take(&mut self.polled_dp_ranks.lock(), worker);
            let mut started = PushedFile::started_by(worker, anchor);
            if *worker.connection_mode() == ConnectionMode::Zmq {
                // Only a live snapshot for this registration can seed voters.
                if let Some((load, sampled_at, _)) = self.load_snapshot().report_for_worker(worker)
                {
                    let vote = started.width.native_vote.take();
                    started.seed_native_rows(load, vote.map(|(v, _)| v));
                    for sample in &mut started.samples {
                        sample.push_clear_counted = vote.map(|(_, veto)| !veto);
                    }
                    started.report.sampled_at = Some(sampled_at);
                    started.report.dp_rank_count = load.dp_rank_count;
                    started.report.dp_rank_count_unverified = load.dp_rank_count_unverified;
                }
            }
            if let Some(left) = reports.insert(url.to_string(), started) {
                // The report replaced was a worker's whose eviction is still
                // to come. The sink forgets it here, under this hold, so the
                // receipts are this worker's alone. Its series go with it,
                // every rank it held: this record writes its own rank
                // below, and the others read the sentinel until this
                // worker reports them. A series that a poll of this worker
                // wrote, with the row it published, is not cleared.
                self.unqueue(&left);
                self.sink.forget(&left.pusher);
                self.clear_series(&reports, &left.pusher, Some(&left.report));
            }
            on_file = reports.get_mut(url);
        }
        let Some(file) = on_file else {
            return;
        };
        let report = &mut file.report;
        // A partial push keeps omitted telemetry from the last report that
        // supplied it. The push always replaces the full list of named values.
        let mut fresh = record.snapshot();
        fresh.dp_rank = dp_rank;
        // Each rank keeps its own sample time. The report dates its last push.
        fresh.sampled_at = Some(sampled_at);
        fresh.native_revision = observed_at.map_or(0, |o| o.revision);
        // The values the record named and its snapshot does not hold were
        // dropped at the snapshot's bounds. They are counted here, where
        // the record and its snapshot stand together.
        let dropped = record.values_sent().saturating_sub(fresh.values.len());
        if dropped != 0 {
            Metrics::record_engine_load_values_dropped(url, dropped);
        }
        let slot = report
            .loads
            .binary_search_by_key(&dp_rank, |load| load.dp_rank);
        let mut retired = file.width.retired(dp_rank, sampled_at);
        let mut native_width = None;
        if observed_at.is_some() && *worker.connection_mode() == ConnectionMode::Zmq {
            if let Ok(i) = slot {
                let current = &report.loads[i];
                // A new policy can judge the same reading again. It cannot
                // make an older observation newer than a cache correction.
                let order = native_order(&fresh).cmp(&native_order(current));
                if order.is_lt() || (order.is_eq() && file.samples[i].belongs_to(version)) {
                    if receipt.is_none() {
                        return;
                    }
                    file.last_push_receipt = file.last_push_receipt.max(receipt);
                    if let Some(classic) = &self.classic {
                        classic.record_receipt(url, dp_rank, received_at);
                    }
                    liveness::on_load_report(
                        worker,
                        runtime.as_deref(),
                        file.live_waiting_reqs(),
                        record.engine_silence(),
                        record.reports_every_step(),
                        record.prefill_pending(),
                    );
                    return;
                }
                // Native cache times can precede the poll that confirms
                // a shrink. The surviving rank has its own pressure clock.
                if (worker.dp_rank().is_some()
                    || file.width.confirmed_mask & file.width.polled_mask & rank_bit(dp_rank) != 0)
                    && current.sampled_at.is_some()
                    && !current.is_placeholder
                {
                    retired = false;
                    native_width = file
                        .width
                        .polled
                        .map(|(n, ..)| n)
                        .filter(|&n| record.dp_rank_count().map(|v| v as usize) == Some(n));
                }
            }
        }
        // Out-of-order pushes prove liveness but cannot replace a newer
        // push or vote down its veto. A cold placeholder must also postdate
        // the receipt of the last live poll row.
        let exclude = retired
            && (record.dp_rank_count() == Some(0)
                || !file.width.current_pressure(dp_rank, sampled_at, margin));
        let superseded = !exclude
            && slot.is_ok_and(|i| {
                let sample = &file.samples[i];
                let latest = if record.dp_rank_count() == Some(0) {
                    sample.poll_receipt.max(sample.verdict_floor)
                } else {
                    sample.verdict_floor
                };
                sample.belongs_to(version) && latest.is_some_and(|at| sampled_at < at)
            });
        let keep_live = superseded
            || (exclude && slot.is_ok_and(|i| file.samples[i].counts_for_verdict(version)));
        let mut corrected = false;
        let at = match slot {
            Ok(at) if file.samples[at].keeps_rank(version, false) => return,
            Ok(at) if keep_live => {
                if !retired && record.dp_rank_count() != Some(0) {
                    corrected = file.samples[at].merge_counts(
                        &mut report.loads[at],
                        &fresh,
                        record.telemetry(),
                        sampled_at,
                    );
                }
                at
            }
            Ok(at) => {
                let previous = std::mem::replace(&mut report.loads[at], fresh);
                keep_telemetry(&mut report.loads[at], previous, record.telemetry());
                at
            }
            Err(at) => {
                report.loads.insert(at, fresh);
                // A returning rank needs a newer sample to defer a poll.
                let (last_pushed_at, timing_floor) =
                    file.pruned.remove(&dp_rank).unwrap_or_default();
                file.samples.insert(
                    at,
                    RankSample {
                        last_pushed_at,
                        timing_floor,
                        ..Default::default()
                    },
                );
                at
            }
        };
        let pinned = worker.dp_rank().is_some();
        let stated = record.dp_rank_count().map(|n| {
            if pinned {
                usize::from(n > 0)
            } else {
                n as usize
            }
        });
        // Discarding an older measurement must not lose independent
        // evidence about width sampled after a poll began.
        if !retired {
            let s = &mut file.samples[at];
            if let Some(n) = stated.filter(|&n| n > 0) {
                // A late smaller width must not redate the inherited floor.
                if s.explicit_width
                    .is_none_or(|(old, at)| (sampled_at, n) >= (at, old))
                {
                    s.explicit_width = Some((n, sampled_at));
                }
            }
        }
        // A lagging member can be catching up even when every poll
        // retires its measurements. Keep only its clock for confirmation.
        // Joining ranks count too. Deferral still requires every rank
        // to agree on the width and the oldest sample to advance.
        let sample = &file.samples[at];
        // Compare with the generation before date() can replace it.
        let previous = sample.delayed.filter(|&(_, _, old)| {
            (retired || keep_live) && sample.belongs_to(version) && sampled_at <= old
        });
        // Replaying a receipt cannot discharge a pending confirmation.
        let advanced = sample
            .last_pushed_at
            .max(sample.timing_floor)
            .is_none_or(|last| sampled_at > last);
        let delayed = stated
            .filter(|&n| {
                n > 0
                    && advanced
                    && (retired
                        || (keep_live
                            && sample.pushed_sample_at.is_none()
                            && sample.explicit_width == Some((n, sampled_at))))
            })
            .map(|n| (received_at, n, sampled_at));
        let s = &mut file.samples[at];
        let count_only =
            corrected && stated.is_none_or(|n| n > 0 && n == report.dp_rank_count as usize);
        if let Some(n) = stated.filter(|_| count_only) {
            // A matching count is still independent evidence when the
            // accepted readings had no explicit width of their own.
            let floor = match &mut s.width {
                RowWidth::Unknown(n) | RowWidth::Unverified(n) => n,
                RowWidth::Verified { pushed_floor, .. } => pushed_floor,
            };
            *floor = (*floor).max(n);
        }
        s.receipt_only |= keep_live;
        if keep_live && !count_only {
            // Ordering pressure against a poll must not discard the
            // first usable width advertisement after a cold start.
            if !retired
                && s.pushed_sample_at.is_none()
                && s.last_pushed_at.is_none_or(|last| sampled_at > last)
                && s.explicit_width.is_some_and(|(_, at)| at == sampled_at)
                && s.advertised.is_none_or(|(_, at)| at <= sampled_at)
                && file.width.barrier.is_none_or(|at| sampled_at >= at)
            {
                s.advertised = s.explicit_width;
                if let RowWidth::Verified {
                    count,
                    pushed_floor,
                } = &mut s.width
                {
                    if stated == Some(*count) {
                        *pushed_floor = (*pushed_floor).max(*count);
                    }
                }
            }
            s.rejected = true;
            let corroborated = !retired
                && s.pushed_sample_at.is_none()
                && matches!(s.width, RowWidth::Verified { count, .. }
                    if stated.is_none_or(|n| n == count));
            if !corroborated {
                let floor = s.width.pushed_floor();
                s.width = RowWidth::Unverified(if retired {
                    floor
                } else {
                    floor.max(stated.unwrap_or(0))
                });
                // A widthless successor can refresh pressure without
                // covering this floor, even after a failed fallback.
                let floor = s.width.pushed_floor();
                if floor > report.loads.len() {
                    file.confirmation.replay_floor = file.confirmation.replay_floor.max(floor);
                }
            }
        } else if !keep_live {
            let stale = retired
                || file.width.barrier.is_some_and(|b| sampled_at < b)
                || s.last_pushed_at.is_some_and(|p| sampled_at < p);
            let prev = if pinned { 0 } else { s.width.pushed_floor() };
            // A shrink racing a contradictory poll cannot retire a wider
            // bound until its sample clears the same margin as a new set.
            let racing_shrink = file.width.conflict.is_some()
                && stated.is_some_and(|n| n < prev)
                && file.width.floor_at.is_some_and(|(_, received)| {
                    sampled_at.saturating_duration_since(received) <= margin
                });
            let width = match (stale || racing_shrink, stated) {
                (_, Some(0)) => RowWidth::Unverified(prev),
                (true, _) => RowWidth::Unverified(stated.unwrap_or(0).max(prev)),
                (false, None) => RowWidth::Unknown(prev),
                (false, Some(n)) => RowWidth::Verified {
                    count: n,
                    pushed_floor: n,
                },
            };
            if !pinned && !retired {
                file.width.coverage.observed |= rank_bit(dp_rank);
            }
            if !stale && !racing_shrink {
                s.advertised = stated.filter(|&n| n > 0).map(|n| (n, sampled_at));
            }
            let row = &mut report.loads[at];
            row.is_placeholder = stated == Some(0);
            // Ties can correct pressure without advancing the rejected
            // rank's clock. Another rank cannot supply that progress.
            let replay = s.rejected
                && !advanced
                && s.belongs_to(version)
                && file.confirmation.replay_floor > 0;
            let accepted = s.received;
            s.date(row, (sampled_at, received_at), version, width);
            if replay {
                s.width = match stated {
                    Some(n) => RowWidth::Unverified(prev.max(n)),
                    None => RowWidth::Unknown(prev),
                };
                s.received = accepted;
                s.rejected = true;
            }
            s.verdict_excluded = exclude;
            // A native cache correction updates the reading, not the
            // membership certified by the poll or its peers' sample times.
            if let Some(count) = native_width.filter(|_| stale) {
                s.width = RowWidth::Verified {
                    count,
                    pushed_floor: 0,
                };
                s.pushed_sample_at = None;
            }
            report.sampled_at = if observed_at.is_some() {
                report.loads.iter().filter_map(|r| r.sampled_at).min()
            } else {
                Some(sampled_at)
            };
        }
        // A late receipt cannot rewind a per-rank clock and make a
        // replay of the same sample look like another advance.
        let sample = &mut file.samples[at];
        sample.delayed = previous.or(delayed);
        if delayed.is_some() {
            sample.timing_floor = Some(sampled_at);
        }
        report.timestamp.clear();
        // One new push cannot discharge a follow-up with peers that
        // last reported under an earlier policy.
        file.refresh_verification(
            advanced
                && !keep_live
                && !retired
                && self.classic.as_ref().and_then(|sink| sink.version()) == version
                && file
                    .samples
                    .iter()
                    .all(|s| s.belongs_to(version) && !s.rejected),
        );
        file.next_completion = NEXT_POLL_COMPLETION.load(Ordering::Relaxed);
        file.last_push_receipt = file.last_push_receipt.max(receipt);
        let report = &file.report;
        // Keep the receipt and its row under the same lock. Skip `for_verdict`
        // cloning when overload protection is disabled on this worker.
        if let Some(classic) = &self.classic {
            if exclude || superseded {
                if let Some(at) = receipt {
                    classic.record_receipt(worker.url(), dp_rank, at);
                }
            } else {
                let reading = if worker.metadata().overload.is_enabled() {
                    file.for_verdict(&file.report, version)
                } else {
                    Cow::Borrowed(&file.report)
                };
                let vote = classic.record_at(worker, dp_rank, &reading, receipt, version);
                file.note_vote(version, vote);
            }
        } else {
            self.sink
                .record(worker, dp_rank, report, received_at, sampled_at);
        }
        if receipt.is_some() {
            liveness::on_load_report(
                worker,
                runtime.as_deref(),
                file.live_waiting_reqs(),
                record.engine_silence(),
                record.reports_every_step(),
                record.prefill_pending(),
            );
        } else if let Some(state) = &runtime {
            state.swap_waiting_reqs(file.live_waiting_reqs());
        }
        // The record feeds its own rank's `smg_engine_*` series through the
        // handles kept for it; a poll's report feeds every rank's. The
        // series is held back with the rows: a worker that is not `Ready`
        // keeps the sentinel its eviction wrote, so a stream that ends
        // there leaves no load that reads as live. Its file is marked, and
        // the first publication after it turns `Ready` writes the series.
        if ready {
            file.write_rank_series(at, worker.model_id());
        } else {
            file.series_held = true;
        }
        // A record feeds the DP-rank token cache nothing. The cache's one
        // reader is the HTTP pair router's rank pick, and a stream is opened
        // for a gRPC worker alone: no pick reads a pushing worker's entry. A
        // poll feeds the cache (`poll_group`).
        //
        // The window's publish takes the report once, under the incarnation
        // that pushed last: the file's pusher, queued once a window.
        // A receipt alone cannot replace a newer snapshot containing
        // queues on ranks that have never pushed into this file.
        if keep_live
            && !corrected
            && !file.queued
            && self
                .load_snapshot()
                .get(url)
                .is_some_and(|published| rank_mask(published) & !rank_mask(&file.report) != 0)
        {
            return;
        }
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

    /// Whether `workers`, the members of one group, are to have live load
    /// state: always by default; under `--disable-load-monitoring` only when
    /// a load-aware or dp-rank policy, the engine-metrics export or overload
    /// protection on a member needs it. Never where the host asks none of
    /// them for its load ([`LoadConsumer::polls`]), and a member it leaves
    /// out counts for nothing: its overload protection asks for no load.
    /// The poll tick and the decision to open a worker's load stream read
    /// the same answer.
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
        let Some(classic) = &self.classic else {
            return self.sink.poll_mode(worker, now, interval);
        };
        // A group can wait on this lock after its tick was sampled.
        // Check the receipts and confirmation against the same clock.
        let mut reports = self.pushed_reports.lock();
        let now = now.max(tokio::time::Instant::now().into_std());
        let mode = classic.poll_mode_of(worker.url(), now, interval);
        if mode == PollMode::Poll {
            return mode;
        }
        // A replacement can be polled before eviction drops its predecessor's receipts.
        let Some(file) = reports
            .get_mut(worker.url())
            .filter(|file| file.pushed_by(worker))
        else {
            return PollMode::Poll;
        };
        // Fresh pushes can name an entirely different frontend. Ask for
        // membership until a poll reconciles the historical rank IDs.
        let advertised = file
            .samples
            .iter()
            .map(RankSample::advertised_width)
            .max()
            .unwrap_or(0);
        let rows = file.report.loads.len();
        let observed = file.width.coverage.observed.count_ones() as usize;
        let excess_ids = advertised > 0 && rows >= advertised && observed.max(rows) > advertised;
        // Widthless streams can grow too. Do not suppress the only poll
        // that can reconcile ranks outside the last complete listing.
        // A width dispute survives a failed fetch or a generation
        // change. A rejected receipt alone lasts only until replaced.
        if file.report.dp_rank_count_unverified
            && (excess_ids
                || file.outside_polled_set()
                || file.exceeds_conflict_width(observed.max(rows))
                || file.invalidated_ranks(rows, false) != 0)
        {
            file.confirmation.required = true;
        }
        if mode == PollMode::Fallback
            || ((file.confirmation.required
                || file.confirmation.replay_floor > 0
                || file.samples.iter().any(|s| s.rejected))
                && !file.defer_confirmation(now, interval, classic.version()))
        {
            // Silence or contradictory evidence ends a deferral even
            // if the next RPC fails. Preserve the sample baseline.
            if let Some(progress) = &mut file.confirmation.progress {
                progress.surplus = Duration::ZERO;
                progress.deferred = false;
            }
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

    /// Record a pre-push poll's width and invalidation barrier before any `PushedFile` exists.
    fn note_polled_width(
        &self,
        worker: &Arc<dyn Worker>,
        load: &mut WorkerLoadResponse,
        (asked, received): (Instant, Instant),
        stale: bool,
    ) {
        if !self.worker_registry.is_current_handle(worker) {
            return;
        }
        let mut polled = self.polled_dp_ranks.lock();
        let mut anchor = WidthAnchor::take(&mut polled, worker);
        let width = PolledWidth::of(worker, load);
        if stale || anchor.is_older_poll(asked) {
            load.dp_rank_count_unverified = true;
            if stale && !width.pinned {
                let previous = anchor.coverage;
                anchor.coverage.observe(&width, width.mask, false, false);
                if anchor.coverage.expected > previous.expected
                    || width.mask & !previous.observed != 0
                {
                    anchor.pending = true;
                    anchor.note_floor(asked, received);
                }
            }
        } else {
            anchor.observe_poll(
                &width,
                load,
                (asked, received),
                (&mut [], &[]),
                (false, width.mask, anchor.coverage.expected),
            );
            // A full current listing can corroborate an earlier expansion
            // before KV profiling. Only a complete poll can retract it.
            let placeholder = load.loads.iter().any(|row| row.is_placeholder);
            if width.retraction
                || (!placeholder
                    && load.lists_every_rank()
                    && load.loads.len() >= anchor.coverage.floor())
            {
                anchor.pending = false;
            } else if !width.pinned && (placeholder || width.polled > load.loads.len()) {
                // The first stream receipt must not suppress a follow-up
                // for a rank missing since the initial poll.
                anchor.pending = true;
            }
        }
        let a = &anchor;
        if a.coverage.expected > 1
            || a.coverage.observed != 0
            || a.polled.is_some()
            || a.floor_at.is_some()
            || a.polled_mask != 0
            || a.barrier.is_some()
            // Even an unverified pinned cache read can cast a vote.
            // Keep its owner until the stream can claim that observation.
            || (worker.dp_rank().is_some() && *worker.connection_mode() == ConnectionMode::Zmq)
        {
            polled.insert(worker.url().to_string(), (Arc::downgrade(worker), anchor));
        }
    }

    /// Floor the merged count at the expanded row count, retained rows, learned
    /// width (including fallback unions) and widest outstanding push. An outgoing
    /// placeholder keeps the report partial even if all limits are known.
    /// That extra slot is temporary and never becomes a learned rank.
    fn floor_rank_count(
        &self,
        worker: &Arc<dyn Worker>,
        file: Option<&PushedFile>,
        load: &mut WorkerLoadResponse,
        polled_rows: usize,
        queued_window: bool,
    ) {
        let mut min_count = if load.loads.len() > polled_rows {
            load.loads.len()
        } else {
            0
        };
        if worker.dp_rank().is_none()
            && load.ranks_are_dp_ranks()
            && carries_per_rank_telemetry(worker.as_ref(), load)
        {
            let learned = match file {
                Some(f) => f.samples.iter().fold(
                    f.report
                        .loads
                        .len()
                        .max(f.width.coverage.floor())
                        .max(f.width.polled.map_or(0, |(n, ..)| n)),
                    |floor, s| floor.max(s.width.pushed_floor()),
                ),
                None => self
                    .polled_dp_ranks
                    .lock()
                    .get(worker.url())
                    .filter(|(w, _)| same_worker_weak(w, worker))
                    .map_or(0, |(_, a)| a.coverage.floor()),
            };
            min_count = min_count.max(learned);
            // Splicing can exceed the poll's stated width. A newer poll
            // may already corroborate that exact set of ranks.
            let overfull = load.dp_rank_count > 0
                && load.loads.len() > load.dp_rank_count as usize
                && file.is_none_or(|f| {
                    f.width.conflict.is_some() || f.width.polled_mask != rank_mask(load)
                });
            let invalidated = file.is_some_and(|f| {
                f.exceeds_conflict_width(load.loads.len())
                    || f.invalidated_ranks(load.loads.len(), true) & rank_mask(load) != 0
            });
            let placeholder = load.loads.iter().any(|row| row.is_placeholder);
            // Admission can consume all the queued limits, but routing
            // must still see that this poll lacks a pressure reading.
            if placeholder
                && queued_window
                && !invalidated
                && !overfull
                && min_count <= load.loads.len()
                && self.load_state.is_current_incarnation(worker)
            {
                worker.record_running_window(load);
            }
            if overfull || invalidated || placeholder {
                min_count = min_count.max(load.loads.len().saturating_add(1));
            }
        }
        if min_count > 0 {
            let floor = i32::try_from(min_count).unwrap_or(i32::MAX);
            if floor > load.dp_rank_count {
                load.dp_rank_count = floor;
                load.dp_rank_count_unverified = true;
            }
        }
    }

    /// As in a tick, the sink and the file reconcile under one lock. Returns
    /// the rows the file carried into the poll.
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
                self.lay_polled(
                    self.interval(),
                    file,
                    &mut load,
                    None,
                    (polled_at, polled_at),
                    None,
                )
                .pushed
            }
            (None, Some(worker)) => {
                self.note_polled_width(worker, &mut load, (polled_at, polled_at), false);
                0
            }
            (None, None) => 0,
        }
    }

    /// Merge each rank once for both the file and the poll. An omitted row is
    /// published with the poll only if its push is newer than the poll, or
    /// is unpublished and its rank does not leave. The poll takes the place
    /// of the queued flush. The file's expected rank width shrinks only on a
    /// confirmed membership change.
    fn lay_polled(
        &self,
        interval: Duration,
        file: &mut PushedFile,
        load: &mut WorkerLoadResponse,
        host: Option<&HostRanks>,
        (asked, received): (Instant, Instant),
        version: Option<(u64, u64)>,
    ) -> MergedPoll {
        let mut local = PolledRanks::default();
        if let Some(classic) = &self.classic {
            classic.merge(&file.pusher, load, Some(&file.report), asked, &mut local);
        }
        let margin = push_margin(file.pusher.as_ref());
        let native = *file.pusher.connection_mode() == ConnectionMode::Zmq;
        let width = PolledWidth::of(&file.pusher, load);
        // A policy can advance during the RPC, before the first
        // heartbeat carrying its new generation reaches this file.
        let stale_version = self.classic.as_ref().and_then(|sink| sink.version()) > version
            || file.samples.iter().any(|sample| sample.version > version);
        let older_poll = file.width.is_older_poll(asked);
        let stale = stale_version || older_poll;
        let mut floor_before = file.width.coverage.expected;
        for s in &file.samples {
            floor_before = floor_before.max(s.width.pushed_floor());
        }
        let polled_verified = width.verified;
        let ok = |&w: &usize| width.pinned || width.complete || w >= floor_before;
        load.dp_rank_count_unverified |=
            stale || width.unverified || polled_verified.is_some_and(|w| !ok(&w));
        let clear_floor = width.pinned || (!stale && polled_verified.is_some() && width.complete);
        let row_width = |prev: RowWidth| {
            let floor = if clear_floor { 0 } else { prev.pushed_floor() };
            match (stale || width.unverified, polled_verified) {
                (false, Some(w)) if ok(&w) => RowWidth::Verified {
                    count: if width.pinned { 1 } else { w },
                    pushed_floor: floor,
                },
                (true, _) | (false, Some(_)) => RowWidth::Unverified(floor),
                (false, None) => RowWidth::Unknown(floor),
            }
        };
        let on_file = file.report.loads.len();
        // Inspect push evidence before the poll can replace those rows.
        let can_remap = !stale
            && !width.pinned
            && !width.complete
            && *file.pusher.connection_mode() == ConnectionMode::Grpc
            && width.verified.is_some_and(|n| {
                n >= floor_before && (n >= on_file || file.confirms_pushed_set(&width))
            });
        // A replacement retires the old membership. A pure expansion
        // still needs to reconcile a narrower concurrent advertisement.
        let anchor = file.width.clone();
        // Project the same coverage as observe_poll before discarding
        // any push. An unprofiled listing can confirm a new member while
        // keeping a wider push floor, but not if historical IDs contradict it.
        let status = |rank: &i32, sample: &RankSample| {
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
            // A late heartbeat dates stream liveness only. Classify
            // both freshness and departure using the accepted reading.
            let receipt_only = sample.rejected || sample.receipt_only;
            let consumed_receipt = newer && receipt_only;
            if (receipt_only || native) && host.is_none() {
                let fresh = sample.received.is_some_and(|at| at >= asked);
                return (
                    fresh,
                    !fresh && width.complete && width.mask & rank_bit(*rank) == 0,
                    consumed_receipt,
                );
            }
            (
                newer && (!receipt_only || sample.received.is_some_and(|at| at >= asked)),
                leaving,
                consumed_receipt,
            )
        };
        let previous = anchor.confirmed_mask | anchor.polled_mask;
        let replaces_member = previous & !width.mask != 0;
        // A swap can put a different engine behind the same surviving
        // ID. Only pressure newer than the reply crosses that boundary.
        // The union can hide a swap when a temporary listing already
        // named the incoming member.
        let swap = |mask: u64| mask & !width.mask != 0 && width.mask & !mask != 0;
        let pressure_cutoff = if swap(anchor.confirmed_mask) || swap(anchor.polled_mask) {
            received
        } else {
            asked
        };
        let obsolete_omission = |rank: i32, sample: &RankSample| {
            sample
                .pushed_sample_at
                .is_some_and(|at| anchor.retired(rank, at) || (replaces_member && at < asked))
                && sample.last_pushed_at.is_none_or(|at| at < asked)
        };
        let omitted = rank_mask(&file.report) & !width.mask;
        let mut projected = anchor.coverage;
        projected.observe(
            &width,
            width.mask,
            width.complete || (can_remap && omitted != 0),
            true,
        );
        let confirming = !stale
            && polled_verified.is_some_and(|n| projected.observed.count_ones() as usize <= n)
            && (width.complete || can_remap || omitted == 0);
        // A racing omission can prevent the poll from confirming its
        // own membership. Decide before replacing any listed readings.
        let confirming = confirming
            && (omitted == 0
                || !file
                    .report
                    .loads
                    .iter()
                    .zip(&file.samples)
                    .any(|(row, sample)| {
                        if omitted & rank_bit(row.dp_rank) == 0
                            || obsolete_omission(row.dp_rank, sample)
                        {
                            return false;
                        }
                        let (newer, leaving, _) = status(&row.dp_rank, sample);
                        sample.keeps_rank(version, newer)
                            || (!leaving && (sample.unpublished || !can_remap))
                    }));
        let poll_target = usize::try_from(load.dp_rank_count).unwrap_or(0);
        // Decide all retirement cutoffs before splicing. Otherwise a
        // pre-change push can replace the poll's only live voter and
        // then be retired when the width evidence is applied.
        // A racing omission may prevent membership confirmation even
        // though the poll still clears a listed row's wider push floor.
        let mut dropped_floors = 0;
        if clear_floor && !width.pinned {
            for (row, s) in file.report.loads.iter().zip(&file.samples) {
                if width.mask & rank_bit(row.dp_rank) != 0
                    && s.width.pushed_floor() > poll_target
                    && s.pushed_sample_at.is_some_and(|at| at < asked)
                    && (matches!(s.width, RowWidth::Unknown(_))
                        || !s.keeps_rank(version, status(&row.dp_rank, s).0))
                    && !s
                        .explicit_width
                        .is_some_and(|(n, at)| at >= asked && n >= s.width.pushed_floor())
                {
                    dropped_floors |= rank_bit(row.dp_rank);
                }
            }
        }
        let dated = if !confirming {
            dropped_floors
        } else if dropped_floors != 0
            || replaces_member
            || anchor.dates_departure(&width, omitted != 0)
            || (omitted != 0
                && file.report.loads.iter().zip(&file.samples).any(|(row, s)| {
                    omitted & rank_bit(row.dp_rank) != 0
                        && (s.advertised_width() > 0
                            || s.explicit_width
                                .is_some_and(|(_, at)| !anchor.retired(row.dp_rank, at)))
                }))
        {
            width.mask
        } else {
            anchor.additions(width.mask)
        };
        let partial = !load.lists_every_rank() || load.loads.iter().any(|row| row.is_placeholder);
        // The poll consumes the pending flush. Let a complete push
        // batch supply the outgoing window when a partial reply has
        // none. Do not turn the pushed slots into a new poll reading.
        // A reply can list its own advertised width while omitting
        // a live peer. Without profiling it cannot establish a shrink.
        let unprofiled_omission = omitted != 0
            && !width.complete
            && !load.has_absolute_token_data()
            && !can_remap
            && !width.retraction;
        // A partial poll can name the new total before its membership
        // is verified. Keep the floor checks on the outgoing report.
        // Use the same surviving set for batch size, freshness and
        // invalidation. A rejected replay cannot keep a departing rank.
        let mut retiring = 0;
        if file.queued && omitted != 0 && (partial || unprofiled_omission) {
            for (s, row) in file.samples.iter().zip(&file.report.loads) {
                let bit = rank_bit(row.dp_rank);
                if omitted & bit == 0 {
                    continue;
                }
                let (newer, leaving, _) = status(&row.dp_rank, s);
                if (confirming && obsolete_omission(row.dp_rank, s))
                    || (leaving && !newer && !s.keeps_rank(version, false))
                {
                    retiring |= bit;
                }
            }
        }
        let queued_width = file.samples.len() - retiring.count_ones() as usize;
        let matches_listing = poll_target == queued_width
            || (unprofiled_omission && file.report.verified_dp_rank_count().is_some())
            || (unprofiled_omission
                // The pushed IDs themselves contribute to observed.
                // Only a separately declared width can corroborate them.
                && anchor.coverage.expected == queued_width
                && anchor.coverage.observed & !rank_mask(&file.report) == 0);
        // A zero-capacity reply can understate the width. Keep a
        // staggered limit only for the independently corroborated set.
        let limit_width = if unprofiled_omission && matches_listing {
            queued_width
        } else {
            poll_target
        };
        // A different engine in the group can hold this reply past
        // the lifetime of a flushed peer. Only freshness uses this clock.
        let batch_at = file
            .last_push_receipt
            .unwrap_or(asked)
            .max(received)
            .max(asked)
            .max(tokio::time::Instant::now().into_std());
        // A shorter polling interval also applies to omitted peers. Once
        // expired, a saved limit cannot return when the interval grows.
        if !stale {
            for sample in &mut file.samples {
                if let Some(saved) = &mut sample.sparse_limit {
                    saved.interval = saved.interval.min(interval);
                    if batch_at.saturating_duration_since(saved.sampled) >= saved.interval {
                        sample.sparse_limit = None;
                    }
                }
            }
        }
        let queued_window = (partial || unprofiled_omission)
            && width.mask != 0
            && !stale
            && file.queued
            && (file.report.lists_every_rank() || matches_listing)
            && rank_mask(load) & !rank_mask(&file.report) == 0
            && file.can_publish_batch(self, version, retiring, batch_at, interval)
            && file.invalidated_ranks(queued_width, true) & !retiring == 0
            && load.loads.iter().all(|r| r.max_running_requests == 0);
        let listed = load.loads.len();
        let mut pushed = 0;
        let mut replaced_push = false;
        let mut native_covered = 0;
        let mut copied_pressure = 0;
        let mut copied_ranks = 0;
        let mut native_survivors = 0;
        let mut oldest_copied = received;
        let mut refreshed = false;
        let mut excluded = false;
        let mut restored_voter = false;
        // A versioned writer must not count the same pushes twice. Keep
        // the previous decision across pruning so we can detect a change.
        let thresholds = file.pusher.metadata().overload;
        let prior_verdict = (version.is_some() && !stale && thresholds.is_enabled()).then(|| {
            classic_sink::overload_vote(thresholds, &file.for_verdict(&file.report, version))
        });
        file.retain_rows(|row, sample| {
            let rank = &row.dp_rank;
            let (newer, leaving, consumed_receipt) = status(rank, sample);
            let batch_slots = sample
                .sparse_limit
                .map_or(row.max_running_requests, |l| l.slots);
            let slot = load.loads.iter().position(|r| r.dp_rank == row.dp_rank);
            // A delayed receipt cannot add a retired rank back into a
            // verified listing. A newer push can still contradict the poll.
            if slot.is_none() && confirming && obsolete_omission(*rank, sample) {
                return false;
            }
            replaced_push |= consumed_receipt;
            // A queued stream copy can arrive after the cache read.
            // Compare native times before the poll-start cutoff. A
            // cancellation can advance the clear without changing time.
            let cache =
                slot.filter(|&i| native && host.is_none() && load.loads[i].sampled_at.is_some());
            let newer = cache.map_or(newer, |i| native_order(row) > native_order(&load.loads[i]));
            if width.pinned
                && newer
                && cache.is_some_and(|i| {
                    row.sampled_at == load.loads[i].sampled_at
                        && row.native_revision > load.loads[i].native_revision
                })
                && sample.belongs_to(version)
            {
                restored_voter |= sample.verdict_excluded;
                sample.verdict_excluded = false;
                sample.width = row_width(sample.width);
            }
            let current_native = cache.is_some()
                && newer
                && !row.is_placeholder
                && sample.counts_for_verdict(version)
                && (sample.advertised_width() == poll_target
                    || matches!(sample.width,RowWidth::Verified{count,..} if count==poll_target));
            if newer && slot.is_some() && dated & rank_bit(*rank) != 0 {
                sample.corroborate(poll_target, asked);
            }
            // A push received during the RPC can carry a reading older
            // than the request. Respect explicit host ordering otherwise.
            let stale_pressure = !stale
                && sample.received.is_some_and(|at| at >= asked)
                && slot.is_some()
                && !width.pinned
                && polled_verified.is_some_and(|n| projected.observed.count_ones() as usize > n)
                && sample
                    .pushed_sample_at
                    .is_some_and(|at| at.checked_add(margin).is_some_and(|end| end < asked));
            // Prefer a current poll row over an older membership's reading.
            let obsolete = stale_pressure
                || !stale
                    && slot.is_some_and(|i| {
                        (row.is_placeholder
                            && !load.loads[i].is_placeholder
                            && sample.pushed_sample_at.is_none_or(|at| at < received))
                            || sample.pushed_sample_at.is_some_and(|at| {
                                anchor.retired(*rank, at)
                                    || ((at < pressure_cutoff || sample.rejected)
                                        && dated & rank_bit(*rank) != 0)
                            })
                    });
            if current_native {
                native_survivors |= rank_bit(*rank);
            }
            if !sample.keeps_rank(version, newer && (!obsolete || current_native)) {
                if let Some(i) = slot {
                    let polled_row = &mut load.loads[i];
                    // Capture the cached row's time before splicing pressure.
                    let poll_at = polled_row.sampled_at.unwrap_or(received);
                    // A surviving engine can state a current limit while a
                    // swap is in flight. Its pressure still has to postdate
                    // the reply before it may replace the poll's reading.
                    if newer
                        && obsolete
                        && !sample.rejected
                        && sample.belongs_to(version)
                        && !row.is_placeholder
                        && !polled_row.is_placeholder
                        && row.max_running_requests > 0
                        && sample.pushed_sample_at.is_some_and(|at| {
                            at >= asked
                                && at < pressure_cutoff
                                && sample.advertised == Some((poll_target, at))
                        })
                    {
                        polled_row.max_running_requests = row.max_running_requests;
                    }
                    // A zero-age push during the RPC can postdate the
                    // poll snapshot despite its transport margin. Keep
                    // request counts together and use the polled limits.
                    let keep_pressure = newer
                        && obsolete
                        && sample.counts_for_verdict(version)
                        && !row.is_placeholder
                        && !polled_row.is_placeholder
                        && sample.belongs_to(version)
                        && sample.pushed_sample_at.is_some_and(|at| {
                            sample.last_pushed_at == Some(at)
                                && at
                                    .checked_add(margin)
                                    .is_some_and(|end| end > pressure_cutoff)
                        });
                    // A cache read can repeat the stream's exact verdict.
                    // Keep the poll's membership evidence but do not count
                    // the observation twice toward consecutive clears.
                    // A poll-only worker needs consecutive votes even when
                    // an idle engine stops publishing new observations.
                    let repeated = cache.is_some()
                        && version.is_some()
                        && sample.counts_for_verdict(version)
                        && native_order(row) == native_order(polled_row);
                    if keep_pressure || repeated {
                        copied_pressure += 1;
                        copied_ranks |= rank_bit(*rank);
                    }
                    if keep_pressure {
                        polled_row.native_revision = row.native_revision;
                        // Dispatch credit and resident-token scoring must
                        // use the same measurement as the request counts.
                        polled_row.sampled_at = sample.pushed_sample_at;
                        oldest_copied =
                            oldest_copied.min(polled_row.sampled_at.unwrap_or(received));
                        polled_row.num_resident_tokens = row.num_resident_tokens;
                        polled_row.estimated_running_prefill_tokens =
                            row.estimated_running_prefill_tokens;
                        polled_row.estimated_prefill_token_rate = row.estimated_prefill_token_rate;
                        polled_row.num_running_reqs = row.num_running_reqs;
                        polled_row.num_waiting_reqs = row.num_waiting_reqs;
                        polled_row.num_waiting_uncached_tokens = row.num_waiting_uncached_tokens;
                        polled_row.num_total_reqs = row.num_total_reqs;
                        polled_row.token_usage = row.token_usage;
                        polled_row.active_token_usage = row.active_token_usage;
                    }
                    // Replacing obsolete telemetry cannot erase a different
                    // width sampled after this poll started.
                    let racing = sample
                        .explicit_width
                        .filter(|&(n, at)| !width.pinned && at >= asked && n != poll_target);
                    refreshed = true;
                    let mut next = sample.polled(
                        (asked, poll_at),
                        margin,
                        polled_row,
                        version,
                        row_width(sample.width),
                        clear_floor,
                    );
                    // Alternate partial polls can replace one row per tick.
                    // Preserve progress only, never its load or width vote.
                    if sample.belongs_to(version) {
                        if stale_pressure {
                            // A conflicting shrink can displace old pressure
                            // while its stream is still catching up.
                            next.delayed = sample.confirmation_timing();
                        } else if partial || unprofiled_omission {
                            next.delayed = sample.delayed;
                        }
                    }
                    if sample.count_floor.is_some_and(|floor| poll_at <= floor) {
                        polled_row.num_used_tokens = 0;
                        polled_row.max_total_num_tokens = 0;
                        polled_row
                            .kept
                            .insert(LoadTelemetry::USED_TOKENS | LoadTelemetry::TOTAL_TOKENS);
                        polled_row.kept_used_tokens_age_ms = None;
                        polled_row.kept_total_tokens_age_ms = None;
                    }
                    if keep_pressure || repeated {
                        next.push_clear_counted = sample.push_clear_counted;
                    }
                    if keep_pressure {
                        next.count_floor =
                            next.count_floor.max(pressure_cutoff.checked_sub(margin));
                        // The pressure and the two token counts can come
                        // from different records. Check each sample against
                        // the same cutoff before copying it across a swap.
                        let current = |date: Option<CountTime>| {
                            date.is_some_and(|time| match time.poll {
                                Some(receipt) => receipt > pressure_cutoff,
                                None => time
                                    .published
                                    .checked_add(margin)
                                    .is_some_and(|end| end > pressure_cutoff),
                            })
                        };
                        let at = polled_row.sampled_at.unwrap_or(received);
                        if current(sample.used) {
                            polled_row.num_used_tokens = row.num_used_tokens;
                            polled_row.kept.set(
                                LoadTelemetry::USED_TOKENS,
                                row.kept.contains(LoadTelemetry::USED_TOKENS),
                            );
                            polled_row.kept_used_tokens_age_ms = row.kept_used_tokens_age_ms;
                            next.used = sample.used;
                        } else if next.used.is_none() || at > poll_at {
                            polled_row.kept.insert(LoadTelemetry::USED_TOKENS);
                            polled_row.kept_used_tokens_age_ms = age_at(&mut next.used, true, at);
                        }
                        if current(sample.total) {
                            polled_row.max_total_num_tokens = row.max_total_num_tokens;
                            polled_row.kept.set(
                                LoadTelemetry::TOTAL_TOKENS,
                                row.kept.contains(LoadTelemetry::TOTAL_TOKENS),
                            );
                            polled_row.kept_total_tokens_age_ms = row.kept_total_tokens_age_ms;
                            next.total = sample.total;
                        } else if next.total.is_none() || at > poll_at {
                            polled_row.kept.insert(LoadTelemetry::TOTAL_TOKENS);
                            polled_row.kept_total_tokens_age_ms = age_at(&mut next.total, true, at);
                        }
                    }
                    if (partial || unprofiled_omission)
                        && !stale
                        && !sample.rejected
                        && !polled_row.is_placeholder
                        && polled_row.max_running_requests == 0
                        && sample.belongs_to(version)
                    {
                        next.sparse_limit = sample
                            .limit_for_sparse_poll(row, &anchor, limit_width, interval)
                            .filter(|l| batch_at.saturating_duration_since(l.sampled) < l.interval);
                    }
                    row.clone_from(polled_row);
                    row.sampled_at.get_or_insert(received);
                    if queued_window {
                        polled_row.max_running_requests = batch_slots;
                    }
                    replaced_push |= newer || sample.rejected;
                    // Even a matching advertisement can corroborate a
                    // later remap before KV profiling completes.
                    if clear_floor {
                        // Leave matching evidence for bump to reconcile
                        // if an omitted rank contradicts the listing.
                        next.advertised = sample
                            .advertised
                            .filter(|&(n, t)| t >= asked || (omitted != 0 && n == poll_target));
                        if let RowWidth::Verified { pushed_floor, .. } = &mut next.width {
                            if sample
                                .explicit_width
                                .is_some_and(|(n, t)| t >= asked && n == poll_target)
                            {
                                *pushed_floor = poll_target;
                            }
                        }
                    }
                    if let Some((n, _)) = racing {
                        next.explicit_width = racing;
                        next.width = RowWidth::Unverified(n.max(next.width.pushed_floor()));
                        load.dp_rank_count_unverified = true;
                    }
                    *sample = next;
                    return true;
                }
                // An omitted pre-poll row stays out of overload verdicts until
                // refreshed, unless the poll listed no row on an
                // `OverloadWriter` host (an empty poll is no reading there).
                if !newer && !leaving && (version.is_none() || listed > 0) {
                    excluded |= !sample.verdict_excluded;
                    sample.verdict_excluded = true;
                }
                if !newer && (leaving || (!sample.unpublished && !queued_window)) {
                    return !leaving;
                }
            }
            sample.unpublished = false;
            // Keep the verified cache's membership independently of
            // a newer pressure observation from the same engine.
            if current_native && clear_floor && !stale {
                sample.width = row_width(sample.width);
                if sample.pushed_sample_at.is_some_and(|at| at < asked) {
                    sample.pushed_sample_at = None;
                }
                native_covered += 1;
            }
            // A full listing corroborates a matching live advertisement.
            // An older count correction cannot keep the former width alive.
            if confirming
                && clear_floor
                && slot.is_some()
                && polled_verified == Some(poll_target)
                && sample
                    .explicit_width
                    .is_some_and(|(n, at)| n == poll_target && at >= asked)
                && matches!(sample.width, RowWidth::Verified { count, pushed_floor }
                    if count == poll_target && pushed_floor > count)
            {
                sample.width = RowWidth::Verified {
                    count: poll_target,
                    pushed_floor: poll_target,
                };
            }
            if clear_floor
                && slot.is_some()
                && polled_verified.is_some()
                && matches!(sample.width, RowWidth::Unknown(_))
            {
                // Only evidence sampled during or after this poll can
                // contradict its shrink, even if delivered out of order.
                let retained = sample
                    .explicit_width
                    .filter(|&(_, at)| at >= asked)
                    .map_or(0, |(n, _)| n);
                sample.width = RowWidth::Unknown(retained);
            }
            load.dp_rank_count_unverified |= slot.is_none()
                || !match sample.width {
                    RowWidth::Verified { count, .. } => count == poll_target,
                    RowWidth::Unknown(f) => polled_verified.is_some() && f <= poll_target,
                    RowWidth::Unverified(_) => false,
                };
            if let Some(i) = slot {
                // Splicing a live row must not let an older placeholder
                // erase a measurement that the poll also confirmed.
                if !stale && sample.belongs_to(version) && !load.loads[i].is_placeholder {
                    sample.poll_receipt = sample
                        .poll_receipt
                        .max(Some(load.loads[i].sampled_at.unwrap_or(received)));
                }
                if !stale
                    && sample.belongs_to(version)
                    && !row.is_placeholder
                    && !load.loads[i].is_placeholder
                {
                    if dated & rank_bit(*rank) != 0 {
                        let poll_at = load.loads[i].sampled_at.unwrap_or(received);
                        sample.reconcile_limits(row, &load.loads[i], (asked, poll_at));
                    } else if row.max_running_requests == 0
                        && load.loads[i].max_running_requests > 0
                    {
                        row.max_running_requests = load.loads[i].max_running_requests;
                    }
                }
                load.loads[i].clone_from(row);
            } else {
                let at = load.loads.iter().position(|r| r.dp_rank > row.dp_rank);
                let mut outgoing = row.clone();
                if queued_window {
                    outgoing.max_running_requests = batch_slots;
                }
                load.loads.insert(at.unwrap_or(load.loads.len()), outgoing);
            }
            pushed += 1;
            true
        });
        self.unqueue(file);
        file.queued = false;
        if dropped_floors != 0 {
            if confirming {
                file.width.retire_before(asked);
            } else {
                file.width.date_ranks(dropped_floors, asked);
            }
        }
        if queued_window
            && unprofiled_omission
            && load.loads.len() == queued_width
            && queued_width > poll_target
            && matches_listing
        {
            // The partial reply consumed all the pending slots. Publish
            // their count without treating it as a verified membership.
            load.dp_rank_count = i32::try_from(queued_width).unwrap_or(i32::MAX);
            load.dp_rank_count_unverified = true;
        }
        let same_members = load.loads.len() == listed;
        let ranks = if same_members {
            width.mask
        } else {
            rank_mask(load)
        };
        // Check before retiring old IDs. A racing push may have been
        // sampled under the previous membership.
        if !width.pinned && pushed > 0 && rank_mask(&file.report) & !ranks != 0 {
            load.dp_rank_count_unverified = true;
        }
        if can_remap && same_members {
            // An attested remap at the same or greater width can retire old
            // IDs before KV profiling. Otherwise the next push republishes
            // ranks from the previous frontend alongside the new ones.
            file.retain_rows(|row, _| width.mask & rank_bit(row.dp_rank) != 0);
        }
        let departed = file.report.loads.len() < on_file;
        if confirming && departed && dated != 0 && dated == width.mask {
            // A push-only departure can predate the first poll anchor.
            file.width.retire_before(asked);
        }
        // An undersized poll can attest its own rows without retiring the
        // omitted ones. Include only ranks still on file after remapping.
        let ranks = ranks | rank_mask(&file.report);
        if stale {
            if !width.pinned {
                let previous = file.width.coverage;
                file.width.coverage.observe(&width, ranks, false, false);
                // A stale listing can add poll-only ranks or prune
                // rows needed to cover the existing width.
                let coverage = file.width.coverage;
                if coverage.floor() > file.samples.len()
                    && (departed
                        || coverage.floor() > previous.floor()
                        || coverage.observed & !previous.observed & !rank_mask(&file.report) != 0)
                {
                    file.confirmation.required = true;
                }
                if !older_poll && (width.mask != 0 || width.polled > 1) {
                    file.width.note_floor(asked, received);
                }
            }
        } else {
            // A complete retraction leaves no partial membership to
            // confirm. A later push starts its own confirmation history.
            if width.retraction && file.samples.is_empty() {
                file.confirmation = Confirmation::default();
            }
            let ctx = (departed, ranks, floor_before);
            file.width.observe_poll(
                &width,
                load,
                (asked, received),
                (&mut file.samples, &file.report.loads),
                ctx,
            );
        }
        // An ordinary replay is not another reading for a versioned
        // writer. A poll retiring a push that just voted changes its verdict.
        let mut retired_voter = false;
        for (row, sample) in file.report.loads.iter().zip(&mut file.samples) {
            // A previous poll can have copied the pressure and its
            // timestamp while replacing the original push's limits.
            let pressure = sample.pushed_sample_at.or_else(|| {
                sample
                    .push_clear_counted
                    .filter(|_| copied_ranks & rank_bit(row.dp_rank) == 0)
                    .and(row.sampled_at)
            });
            if native_survivors & rank_bit(row.dp_rank) == 0
                && pressure.is_some_and(|at| {
                    // The transport allowance can leave pressure live after
                    // capacity expires. Only a newer cutoff can retire it.
                    file.width.cutoff(row.dp_rank) > anchor.cutoff(row.dp_rank)
                        && file.width.retired(row.dp_rank, at)
                })
            {
                retired_voter |= sample.counts_for_verdict(version);
                sample.verdict_excluded = true;
            }
        }
        let rejudge = if version.is_none() {
            excluded || restored_voter || retired_voter || departed
        } else {
            (restored_voter || retired_voter || departed)
                && pushed + copied_pressure == load.loads.len()
                && prior_verdict.is_some_and(|before| {
                    before
                        != classic_sink::overload_vote(thresholds, &file.for_verdict(load, version))
                })
        };
        if native && !stale && (width.pinned || width.mask & !rank_mask(&file.report) != 0) {
            file.seed_native_rows(load, version);
        }
        if native && !stale && version.is_some() {
            for sample in &mut file.samples {
                if sample.counts_for_verdict(version) {
                    sample.push_clear_counted.get_or_insert(false);
                }
            }
        }
        file.refresh_verification(false);
        let report = &file.report;
        if departed {
            if let Some(classic) = &self.classic {
                classic.retain_receipts(file.pusher.url(), report);
            }
        }
        if pushed > 0 {
            // Only the exact native listing independently verified each
            // retained pressure row against the same connection.
            load.dp_rank_count_unverified |= native && (native_covered != pushed || !same_members);
            load.sampled_at = Some(report.sampled_at.map_or(received, |at| at.min(received)));
        }
        if copied_pressure > 0 {
            load.sampled_at = Some(load.sampled_at.unwrap_or(received).min(oldest_copied));
        }
        if pushed > 0 || copied_pressure > 0 {
            // A pushed timestamp cannot backdate the poll's other rows.
            for row in &mut load.loads {
                row.sampled_at.get_or_insert(received);
            }
        }
        // A discarded push cannot date the surviving pressure rows.
        // Replaying the same gRPC pushes keeps their publication cutoff.
        let retained = pushed + copied_pressure;
        let replay = !native && retained > 0 && retained == on_file && retained == load.loads.len();
        if replay {
            load.sampled_at = report.sampled_at;
        } else if pushed > 0 || copied_pressure > 0 {
            load.sampled_at = load.loads.iter().filter_map(|row| row.sampled_at).min();
        }
        // A rejected receipt can flush the file again. An omitted,
        // already published push does not date the new poll.
        if !stale && (refreshed || pushed > 0) {
            // A replay of a mixed file must retain the oldest part of
            // the publication, even when a push arrived during the RPC.
            file.report.sampled_at = if pushed == 0 && !native && !replay {
                Some(oldest_copied)
            } else {
                load.sampled_at
            };
        }
        MergedPoll {
            stale,
            pushed,
            replaced_push,
            queued_window: queued_window && (load.loads.len() == queued_width || width.complete),
            copied_pressure,
            rejudge,
        }
    }

    /// The sink can call back into the monitor here. Every Ready member
    /// takes part even when no fetch succeeded. Reports carry the merged
    /// rows and whether the poll itself supplied rank capacity.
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
            answer.engine.retain(|(worker, response)| {
                if !self.load_state.is_current_incarnation(worker) {
                    // Failures still name the workers asked.
                    return response.is_none();
                }
                let key = Arc::as_ptr(worker).addr();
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
        let mut outcomes = Vec::with_capacity(engines.len());
        let mut group_loads = Vec::new();
        let mut timestamp = None;
        for answer in engines {
            let mut engine = answer.engine;
            engine.retain(|(worker, response)| {
                if !self.load_state.is_current_incarnation(worker) {
                    return false;
                }
                let key = Arc::as_ptr(worker).addr();
                let Some(&failed) = failures.get(&key) else {
                    return true;
                };
                let file = reports.get(worker.url()).filter(|f| f.pushed_by(worker));
                if file.is_some_and(|f| f.next_completion > failed) {
                    failures.remove(&key);
                    return response.is_some();
                }
                true
            });
            let times = (answer.asked, answer.received);
            let capacity = self.merge_poll(
                answer.interval,
                &mut reports,
                &mut engine,
                times,
                answer.version,
                &failures,
            );
            for ((worker, response), carries_capacity) in engine.into_iter().zip(capacity) {
                let Some(load) = response else {
                    let push = self.queued_report(&mut reports, &worker, &mut timestamp);
                    let outcome = push.map_or(LoadOutcome::Failed, LoadOutcome::retired);
                    outcomes.push((worker, outcome));
                    continue;
                };
                if load.loads.is_empty() {
                    outcomes.push((worker, LoadOutcome::Empty));
                    continue;
                }
                if self.load_state.is_current_incarnation(&worker) {
                    let role = registered_engine_role(*worker.worker_type());
                    let record =
                        |id: &str| Metrics::record_engine_load(worker.as_ref(), id, role, &load);
                    if worker.any_model(&mut |card| card.id != model_id) {
                        for model in worker_model_ids(&worker) {
                            record(&model);
                        }
                    } else {
                        record(model_id);
                    }
                }
                let load = Arc::new(load);
                let mut report = LoadOutcome::report(Arc::clone(&load));
                if failures.contains_key(&Arc::as_ptr(&worker).addr()) {
                    report = report.retired();
                }
                outcomes.push((Arc::clone(&worker), report));
                group_loads.push((worker, load, carries_capacity));
            }
        }
        debug!(
            "Fetched loads from {}/{} polled workers for {model_id}",
            group_loads.len(),
            outcomes.len()
        );
        if !outcomes.is_empty() {
            self.clear_replaced(&reports, self.load_state.publish(outcomes));
        }
        drop(reports);
        if !group_loads.is_empty() {
            let rows = group_loads.iter().map(|(_, load, _)| load.loads.len());
            self.poll_counts.published(rows.sum());
        }
        self.end_tick(workers, &group_loads);
        true
    }

    /// A successor can displace a row ahead of its eviction. End the old
    /// series here while the row still names all its ranks, except those
    /// a live writer writes ([`Self::clear_series`]).
    fn clear_replaced(&self, reports: &FxHashMap<String, PushedFile>, replaced: Vec<Replaced>) {
        for (worker, row) in replaced {
            self.clear_series(reports, &worker, Some(&row));
        }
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
        self.merge_poll(
            self.interval(),
            &mut reports,
            engine,
            times,
            version,
            &FxHashMap::default(),
        )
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

    fn merge_poll(
        &self,
        interval: Duration,
        reports: &mut FxHashMap<String, PushedFile>,
        engine: &mut [MemberAnswer],
        (asked, received): (Instant, Instant),
        version: Option<(u64, u64)>,
        retired: &FxHashMap<usize, u64>,
    ) -> Vec<bool> {
        if self.classic.is_none() && engine.iter().all(|(_, response)| response.is_none()) {
            return vec![false; engine.len()];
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
            if let Some(load) = response {
                // A gateway rollup repeats rank numbers across downstream workers.
                let ranks = load.ranks_are_dp_ranks();
                capacity.push(ranks && load.has_absolute_token_data());
                let sampled_at = *load.sampled_at.get_or_insert(received);
                if ranks {
                    let polled_rows = load.loads.len();
                    let missing = load.loads.iter().any(|row| row.is_placeholder)
                        || (load.dp_rank_count > 0 && load.dp_rank_count as usize > polled_rows);
                    let listed_all = !missing && polled_rows > 0;
                    match file.as_deref_mut() {
                        Some(file) => {
                            merged = self.lay_polled(
                                interval,
                                file,
                                load,
                                host.as_ref(),
                                (asked, sampled_at),
                                version,
                            );
                            if merged.pushed > 0 && merged.pushed == load.loads.len() {
                                file.stamp(load, &mut timestamp);
                                load.dp_rank_count_unverified |=
                                    file.report.dp_rank_count_unverified;
                            }
                        }
                        // Before the first push there is no file to fence an
                        // RPC started under the previous overload policy.
                        None => self.note_polled_width(
                            worker,
                            load,
                            (asked, received),
                            self.classic.as_ref().and_then(|sink| sink.version()) > version,
                        ),
                    }
                    if !load.loads.is_empty() {
                        self.floor_rank_count(
                            worker,
                            file.as_deref(),
                            load,
                            polled_rows,
                            merged.queued_window,
                        );
                    }
                    // A zero-row partial reply can still consume the
                    // only racing receipt. A zero-width retraction cannot.
                    if !load.loads.is_empty() || load.dp_rank_count > 0 {
                        if let Some(file) = file.as_deref_mut() {
                            // A full legacy listing satisfies the one-shot
                            // follow-up without certifying a width. Preserve
                            // any active sample history across such replies.
                            let complete = listed_all
                                && load.loads.len() == polled_rows
                                && load.lists_every_rank();
                            if complete && !merged.stale {
                                file.confirmation.required = false;
                                file.confirmation.replay_floor = 0;
                                if load.verified_dp_rank_count().is_some() {
                                    file.confirmation.progress = None;
                                }
                            } else if !merged.stale
                                && (missing || merged.pushed > 0 || merged.replaced_push)
                            {
                                file.confirmation.required = true;
                            }
                        }
                    }
                }
            } else {
                capacity.push(false);
            }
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
            // Replaying a push is no new evidence of engine progress.
            if merged.pushed < load.loads.len() {
                let state = worker.runtime_state();
                // Preserve a newer engine stall, but still check the
                // merged queue when a healthy push covers just one rank.
                let stalled = state.as_deref().is_some_and(|s| s.engine_stalled())
                    && file
                        .as_deref()
                        .and_then(|f| f.last_push_receipt)
                        .is_some_and(|at| at >= asked);
                if !stalled {
                    // A queued limit can outlive the rank's last live queue.
                    let waiting = file.as_deref().map_or_else(
                        || load.total_waiting_reqs(),
                        |f| f.for_verdict(load, None).total_waiting_reqs(),
                    );
                    liveness::on_load_report(worker, state.as_deref(), waiting, None, false, None);
                }
            }
            if let Some(classic) = &self.classic {
                if version.is_some() || !retired.contains_key(&Arc::as_ptr(worker).addr()) {
                    let vote = classic.judge_poll(worker, load, file.as_deref(), &merged, version);
                    if file.is_none() && *worker.connection_mode() == ConnectionMode::Zmq {
                        if let Some((owner, anchor)) =
                            self.polled_dp_ranks.lock().get_mut(worker.url())
                        {
                            if same_worker_weak(owner, worker) {
                                anchor.native_vote = version.zip(vote);
                            }
                        }
                    }
                    if let Some(file) = file.filter(|_| {
                        vote == Some(true)
                            || merged.pushed > 0
                            || merged.copied_pressure > 0
                            || *worker.connection_mode() == ConnectionMode::Zmq
                    }) {
                        file.note_vote(version, vote);
                    }
                }
            }
        }
        capacity
    }

    /// The coalescing publisher of pushed reports, started on the first one:
    /// every window it moves what accumulated into the shared snapshot in one
    /// rebuild. Holds the monitor weakly, like the eviction flusher.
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
    ) -> Option<LoadOutcome> {
        let file = reports
            .get_mut(worker.url())
            .filter(|f| f.queued && f.pushed_by(worker))?;
        self.unqueue(file);
        file.take_queued(self, timestamp)
    }

    /// A join takes its own queued push under the same lock as the flusher.
    fn publish_ready(&self, workers: impl IntoIterator<Item = Arc<dyn Worker>>, rebuild: bool) {
        let mut reports = self.pushed_reports.lock();
        let mut timestamp = None;
        let starts = workers
            .into_iter()
            .filter(|worker| self.load_state.is_current_incarnation(worker))
            .map(|worker| {
                let report = self.queued_report(&mut reports, &worker, &mut timestamp);
                (worker, report.unwrap_or(LoadOutcome::Start))
            })
            .collect();
        let replaced = if rebuild {
            self.load_state.recover(starts)
        } else {
            self.load_state.publish(starts)
        };
        self.clear_replaced(&reports, replaced);
    }

    /// Keep a held report queued until its worker is Ready. A poll may
    /// have emptied the file, or a successor may have taken its URL.
    pub(crate) fn flush_pushed(&self) {
        let mut reports = self.pushed_reports.lock();
        let mut pending = self.pending_pushed.lock();
        if pending.is_empty() {
            return;
        }
        let mut timestamp = None;
        let mut fresh = Vec::with_capacity(pending.len());
        pending.retain(|_, worker| {
            let Some(file) = reports
                .get_mut(worker.url())
                .filter(|file| file.pushed_by(worker))
            else {
                return false;
            };
            if file.series_held && !self.load_state.is_current_incarnation(worker) {
                return true;
            }
            if let Some(report) = file.take_queued(self, &mut timestamp) {
                fresh.push((Arc::clone(worker), report));
            }
            false
        });
        drop(pending);
        if !fresh.is_empty() {
            self.clear_replaced(&reports, self.load_state.publish(fresh));
        }
    }

    /// `flush_pushed` for a host's tests: the publish of the pushed reports
    /// without the window's wait.
    #[cfg(any(test, feature = "test-util"))]
    pub fn flush_pushed_for_test(&self) {
        self.flush_pushed();
    }

    /// Pushed reports waiting to be published (tests).
    #[cfg(test)]
    pub(crate) fn pending_pushed_len(&self) -> usize {
        self.pending_pushed.lock().len()
    }

    /// The current published load snapshot — what routing is acting on, and
    /// what `GET /loads` serves.
    pub fn load_snapshot(&self) -> Arc<LoadSnapshot> {
        self.load_state.snapshot()
    }

    /// Subscribe to the shared per-worker load snapshots.
    ///
    /// Each received value is an immutable `Arc<LoadSnapshot>`: clone the
    /// `Arc` out of `borrow()` and scan without holding the watch guard.
    /// Stale entries are pruned on each tick of the relevant group and by
    /// the batched eviction flusher.
    pub fn subscribe(&self) -> LoadReceiver {
        self.load_state.subscribe()
    }

    /// Subscribe to registry events, run a synchronous bootstrap
    /// reconcile, and spawn the background event task.
    ///
    /// Subscribing **before** the bootstrap reconcile guarantees the
    /// "registered between subscribe and reconcile" race resolves
    /// idempotently: any registration that lands after this call either
    /// is already in the snapshot (because it ran on this thread) or
    /// arrives as a `Registered` event that the loop applies on top of
    /// the snapshot.
    ///
    /// A start ends what it replaces. Where a slot still holds the handle
    /// of an earlier start's event task or liveness sweep, that task is
    /// told to end and the new task's handle takes the slot. The groups'
    /// loops end at the rebuild from the registry. An eviction flusher
    /// that still stands is kept: it may have taken the wakeup of an
    /// eviction it has not applied yet. A start from a sink's callback
    /// resets the snapshot and the sink as that callback's delivery ends.
    pub fn start_event_loop(self: &Arc<Self>) {
        // Capture the receiver before reconciling so events that fire
        // during reconcile are buffered, not lost.
        let events_rx = self.worker_registry.subscribe_events();

        // Synchronous bootstrap: build initial group set from the
        // registry snapshot and start polling loops.
        self.reconcile_from_registry();

        // Hand the spawned task a `Weak<Self>` so it does not pin the
        // monitor in memory across drops. If we passed an `Arc<Self>`
        // the spawned task would form a cycle: the monitor stores the
        // task's `JoinHandle`, and the task closure holds an `Arc`
        // back to the monitor. The strong count would never reach
        // zero, `Drop` would never run, and the abort calls would be
        // unreachable outside of full runtime shutdown.
        let monitor = Arc::downgrade(self);
        #[expect(
            clippy::disallowed_methods,
            reason = "WorkerMonitor event loop runs for the lifetime of the registry; the JoinHandle is stored on the monitor and aborted at its stop or in Drop"
        )]
        let handle = tokio::spawn(async move {
            run_event_loop(monitor, events_rx).await;
        });

        replace(&self.event_task, handle);

        // The debounced eviction flusher: holds the load state strongly (it
        // is cheap and monitor-independent) and the monitor weakly, for the
        // same cycle-breaking reason as the event loop. One that still
        // stands is kept, by the rule of the pushed flusher's start: it
        // holds nothing a start changes, and ended in its debounce it
        // would leave the eviction that woke it queued.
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

        // The liveness sweep: vetoes a worker that stayed silent for the stall
        // threshold after a transport failure (see `health::liveness::sweep`).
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

    /// End what [`Self::start_event_loop`] started. End the event task
    /// first so it cannot start another group, then abort and await the
    /// remaining loops, flushers and sweep whose handles we still own.
    /// A replaced loop can finish a fetch later. The reset rejects its
    /// results and lets any ongoing sink calls finish before [`LoadSink::reset`].
    /// It clears the probe memo, the snapshot and, by default, overload vetoes.
    /// Receivers stay subscribed across the empty snapshot and the next
    /// start, which reads the registry anew.
    ///
    /// Dropping the host's handle need not stop polling. Each group holds
    /// the monitor across a poll. Overlapping polls can keep it alive forever.
    ///
    /// A rebuild keeps a Ready pusher's file because its stream continues.
    /// A stop may interrupt that stream. Evict every pusher before reset
    /// ([`LoadSink::forget`]), including queued and held records, so neither
    /// a flush nor the next push can republish ranks from the previous run.
    /// As for polled workers, engine series keep their values while their
    /// worker remains the registry's Ready worker at its URL. Others get
    /// the sentinel.
    ///
    /// Clear every registered worker's stream mark, even without a file.
    /// Silence during a stop says nothing about reachability. Keeping the
    /// mark could veto the worker from the first sweep until contact.
    /// An eviction alone keeps it because a registered worker that leaves
    /// Ready is still judged by its stream. The next push marks it again.
    ///
    /// A stopped or never-started monitor still accepts pushes
    /// ([`Self::apply_pushed_load`]). Without one the next start polls the
    /// worker as one that never pushed. With one the worker can carry an
    /// overload veto until the next start resets the sink.
    ///
    /// A stop dropped at its first wait puts the event task's handle back.
    /// That task was told to end, and a poll of it that still runs can
    /// start a group: the next stop waits for the task's end ahead of the
    /// groups it takes. A stop dropped at a later wait has told every other
    /// task to end. It has reset nothing: a later stop does.
    ///
    /// A host makes its stops and starts in turn. A start behind a stop
    /// that was dropped ends the event task and the liveness sweep that
    /// stop left standing, and keeps its eviction flusher
    /// ([`Self::start_event_loop`]): no task is left with no handle. A
    /// start beside a stop that still waits is no turn: that stop ends the
    /// start's other tasks and leaves its event task, with its handle in
    /// the slot.
    ///
    /// Called by no task of the monitor: the call waits for each of them.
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
        // The mark of a stream that pushes goes off every registered worker,
        // with a report on file or without: the next start's sweep judges
        // a worker by its stream's silence from that stream's next record.
        for worker in self.worker_registry.global_generation().members().iter() {
            if let Some(state) = worker.runtime_state() {
                state.forget_load_records();
            }
        }
        // Every pusher goes ahead of the reset, which by itself keeps the
        // file of a worker that stays `Ready`: no file outlives the stop.
        // The reset's flush takes the evictions queued here, so a stopped
        // monitor holds none of its pushers.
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

    /// End the run, including its admission records.
    pub(crate) fn stop_all_groups(&self) {
        self.reset_groups(None);
    }

    /// A stop clears admission too. On startup and lag recovery, preserve
    /// surviving registrations and seed new ones before polling resumes.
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

        // Invalidate open fetches. Another thread's batch in the sink finishes
        // first; a callback of this thread's batch resets as its turn ends.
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

    /// Clear what the run left, behind its last delivery.
    fn reset_state(&self, ready: Option<Vec<Arc<dyn Worker>>>) {
        self.evict_lost_pushers();
        self.flush_pending_evictions();

        // Pushes can populate the caches even when no loop ran. Drop the
        // probe memo too, since missed removals would leak entries.
        match ready {
            Some(workers) => self.publish_ready(workers, true),
            None => self.load_state.clear(),
        }
        self.native_loads_memo.clear();
        self.polled_dp_ranks.lock().retain(|_, (w, _)| {
            w.upgrade()
                .is_some_and(|w| self.load_state.is_current_incarnation(&w))
        });
        self.sink.reset();
    }

    /// Recompute the polling state for every currently-known group.
    ///
    /// Used as the synchronous bootstrap path and as the lag-recovery
    /// rebuild after `RecvError::Lagged`. Stops every existing loop,
    /// seeds new registrations, then starts fresh loops for each group.
    fn reconcile_from_registry(self: &Arc<Self>) {
        let mut workers = self.worker_registry.get_all();
        let groups: FxHashSet<_> = workers.iter().flat_map(group_keys_for_worker).collect();
        workers.retain(|worker| {
            worker.status() == WorkerStatus::Ready
                && self.loads_wanted(std::slice::from_ref(worker))
        });
        self.reset_groups(Some(workers));
        for key in groups {
            self.reconcile_group(&key);
        }
    }

    /// Bring a single group's polling state into sync with the registry.
    ///
    /// - Empty group: stop the loop (if any), evict the group's cached
    ///   loads from the watch channel and DP cache.
    /// - Non-empty group, no current loop: spawn one with the group's
    ///   desired interval.
    /// - Non-empty group, loop exists with a stale interval: stop and
    ///   restart so the new interval takes effect.
    /// - Non-empty group, loop exists with the correct interval: no-op.
    fn reconcile_group(self: &Arc<Self>, key: &WorkerGroupKey) {
        let workers = self.worker_registry.get_workers_filtered(
            Some(&key.model_id),
            Some(key.worker_type),
            Some(key.connection_mode),
            None,
            false,
        );

        if workers.is_empty() {
            self.stop_group(key);
            return;
        }

        let desired_interval = group_interval(&workers, self.default_interval);

        let needs_start = {
            let mut handles = self.group_handles.lock();
            match handles.get(key) {
                Some(state) if state.interval == desired_interval => false,
                Some(_) => {
                    // Interval changed — stop the old loop and fall
                    // through to start a fresh one below.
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

    /// Stop a single group's polling loop.
    ///
    /// Does **not** evict per-worker cached loads from the watch
    /// channel or DP cache. Callers that know the affected URLs (e.g.
    /// the event loop on `Removed` / `Replaced` / `StatusChanged`)
    /// must invoke [`Self::evict_worker_loads`] separately. The
    /// per-group polling loop itself prunes URLs on the next tick when
    /// the worker is gone, but a stopped loop never gets a next tick.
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

    /// Apply evictions lost with registry events. The stream survives a
    /// rebuild, including a push held for a still `Pending` registration.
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

    /// Evict a single worker's cached loads. Used by the event loop on
    /// `Removed`, `Replaced`, and `StatusChanged` away from `Ready`, by a
    /// reset for a pusher whose event was lost, and by a stop for every
    /// pusher.
    ///
    /// The probe memo, the pushed report and what the sink holds of the
    /// worker (its overload flag, its receipts, its cached rank loads) are
    /// cleared synchronously; the shared snapshot removal is queued so a
    /// removal wave costs one batched rebuild instead of one per worker (see
    /// [`Self::flush_pending_evictions`]). The probe memo goes when the
    /// file at the URL is the worker's own: one that the probe of another
    /// worker began stays, as that worker's. The report and the sink's part
    /// go when the report at the URL is the worker's own, or none is there,
    /// and the series the report fed are set to the sentinel with it
    /// ([`Self::clear_series`]). A report another worker started ahead of
    /// this eviction stays, with what the sink holds at the URL: the flag
    /// and the receipts are that worker's; rank loads a poll of the worker
    /// that left laid stay too, and name their worker. The worker's mark of
    /// a stream that pushes stays too: the stale rule still judges a worker
    /// that stays registered, and the stop alone takes the mark off
    /// ([`Self::stop`]).
    fn evict_worker_loads(&self, worker: &Arc<dyn Worker>) {
        // A worker that stays registered keeps the order of its answers.
        if !self.worker_registry.is_current_handle(worker) {
            self.polls.lock().last.remove(&Arc::as_ptr(worker).addr());
        }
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
            if reports.get(url).is_none_or(|file| file.pushed_by(worker)) {
                // The pushed report goes with the worker that pushed it: a
                // replacement is polled until its own stream pushes. The
                // sink forgets under this hold, so a record of the next
                // worker at the URL lands behind it and keeps its receipt.
                let report = reports.remove(url);
                self.sink.forget(worker);
                // The series go with the report, under this hold and with
                // or without a published row: a record ahead of the first
                // publish wrote them too.
                if let Some(file) = report {
                    self.unqueue(&file);
                    self.clear_series(&reports, worker, Some(&file.report));
                }
            }
        }
        self.load_state.enqueue_eviction(Arc::clone(worker));
    }

    /// Apply every queued eviction in one snapshot rebuild, and sentinel the
    /// `smg_engine_*` series of workers whose own entry the batch removed
    /// (every rank that entry held), or whose entry had gone under another
    /// worker's ahead of the batch. The sentinel matters for a worker that
    /// stays registered (its status left `Ready`, or a same-URL replacement
    /// has not published yet), whose series would otherwise read its last
    /// load as live. For a removed worker it is a no-op: the worker series
    /// store dropped the series with the registration. A same-URL
    /// replacement that already republished keeps its entry, and its series
    /// continues uninterrupted. So does a worker that left `Ready` and came
    /// back ahead of the flush: the batch does not evict it, and no sentinel
    /// lands over what it wrote since. The sentinel is written under the
    /// lock of the reports, and not where the series has a live owner
    /// ([`Self::clear_series`]).
    pub(crate) fn flush_pending_evictions(&self) {
        for (worker, row) in self.load_state.apply_pending_evictions() {
            // One hold a worker: a removal wave does not keep the records
            // waiting behind every sentinel of the batch at once.
            let reports = self.pushed_reports.lock();
            self.clear_series(&reports, &worker, row.as_deref());
        }
    }

    /// Set a worker's `smg_engine_*` series to the sentinel, one by one,
    /// unless a live writer writes the series. The worker itself is one,
    /// where it is the registry's `Ready` worker again: none is set.
    /// Another `Ready` worker whose row stands at the URL is one for what
    /// the row's load carries, under each of its models: a poll writes a
    /// worker's series with the row it publishes. Another worker whose
    /// report stands at the URL with no record held is one for what that
    /// report carries, under its own model. A series is a live writer's
    /// where an entry of the rank in its load carries the series' figure,
    /// and a load can name a rank more than once: every entry is asked.
    /// The pair series carry the engine's role and no model: one is a live
    /// writer's under the role such an entry reports, whatever its model.
    /// A load series carries its model's label, and two models share one
    /// past the label cap: a writer's model is matched by that label.
    /// A report with a held record is no live writer: its worker was not
    /// `Ready` at that record, and the flush that finds it `Ready` writes
    /// its series. `reports` is the locked map of the pushed reports, and
    /// every series is written under that lock, so a sentinel and a live
    /// write do not cross. `ended` is what ends with the worker's feed,
    /// where there is one: the report an eviction or a successor's first
    /// record took off the file, or the load of the row the batch removed
    /// or a publish took away. The sentinel covers the worker's own width
    /// and each rank it held past that.
    fn clear_series(
        &self,
        reports: &FxHashMap<String, PushedFile>,
        worker: &Arc<dyn Worker>,
        ended: Option<&WorkerLoadResponse>,
    ) {
        if self.load_state.is_current_incarnation(worker) {
            return;
        }
        let row = self
            .load_state
            .another_live_workers_row(worker)
            .map(|(source, load)| {
                (
                    worker_model_ids(&source),
                    registered_engine_role(*source.worker_type()),
                    load,
                )
            });
        // Each live writer's labels are read once, and the guard compares
        // texts alone. The read is the intern the writers use, so it gives
        // the label a writer's series carry, and it admits at most the
        // label that writer's own first write admits. A second kind of
        // read of the label map would stop the compiler inlining the
        // map's lookup into the intern, a cost to every record that
        // builds its own keys.
        let row = row.as_ref().map(|(models, registered, load)| {
            let labels: Vec<Arc<str>> = models
                .iter()
                .map(|model| intern_model_label(model))
                .collect();
            (labels, *registered, load)
        });
        let other = reports
            .get(worker.url())
            .filter(|other| !other.pushed_by(worker) && !other.series_held)
            .map(|other| {
                (
                    intern_model_label(other.pusher.model_id()),
                    registered_engine_role(*other.pusher.worker_type()),
                    other,
                )
            });
        write_sentinel(worker, ended, |label, rank, carries| {
            // An entry is tested with its own writer's registered role,
            // the one that writer's load series carry.
            let holds = |loads: &[SchedulerLoadSnapshot], registered: &'static str| {
                loads
                    .iter()
                    .any(|load| load.dp_rank == rank && carries(load, registered))
            };
            row.as_ref().is_some_and(|(labels, registered, load)| {
                label.is_none_or(|label| labels.iter().any(|own| **own == *label))
                    && holds(&load.loads, registered)
            }) || other.as_ref().is_some_and(|(own, registered, other)| {
                label.is_none_or(|label| **own == *label) && holds(&other.report.loads, registered)
            })
        });
    }

    /// Spawn the polling loop for a single group. A loop of the group
    /// that still stands is told to end: its handle is written over.
    fn spawn_group_loop(self: &Arc<Self>, key: WorkerGroupKey, interval: Duration) {
        info!("Starting load monitor for group {key} with interval {interval:?}");

        // Same `Weak<Self>` rationale as `start_event_loop`: the
        // group loop is owned by `group_handles` on the monitor, so
        // it must not own a strong reference back to the monitor.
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
        // Two reconciles of one group can each find no loop and each spawn
        // one: the loop written over is told to end, so none polls on
        // with no handle.
        let state = GroupState {
            handle,
            interval,
            joins,
        };
        if let Some(replaced) = handles.insert(key, state) {
            replaced.handle.abort();
        }
    }

    /// A registration, replacement or turn from `Pending` can come between
    /// ticks. Publish its queued push or start before waking existing loops.
    /// A new loop asks its workers at its first tick.
    fn ask_joined(&self, worker: &Arc<dyn Worker>) {
        if worker.status() != WorkerStatus::Ready {
            return;
        }
        if self.loads_wanted(std::slice::from_ref(worker)) {
            self.publish_ready([Arc::clone(worker)], false);
        }
        let handles = self.group_handles.lock();
        for key in group_keys_for_worker(worker) {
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

    /// Take `worker` out of what the loops of its groups have yet to ask:
    /// it left them, by its removal or for its successor. A successor that
    /// joined at its URL since stays.
    fn forget_joined(&self, worker: &Arc<dyn Worker>) {
        let handles = self.group_handles.lock();
        for key in group_keys_for_worker(worker) {
            if let Some(state) = handles.get(&key) {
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

    /// Fetch load over HTTP, preferring a native load endpoint over the
    /// runtime's Prometheus gauges.
    ///
    /// The native schema reports the same scheduler state the `/metrics` arms
    /// reconstruct from gauges, in two orders of magnitude fewer bytes, and
    /// carries fields — queued tokens, generation throughput, the disagg
    /// section — that no gauge exposes. Preferring it is both cheaper and
    /// more informative wherever it exists.
    ///
    /// Two routes serve that schema: `/loads` on an SMG gateway registered as
    /// a worker, and `/v1/loads` on an engine. Which one a worker answered on
    /// is memoized, so the extra attempt costs one 404 per worker, once.
    ///
    /// Engine responses are scoped to the virtual worker's DP rank, if any.
    /// Gateway fleet rollups retain their worker annotations. An empty response
    /// means a successful poll omitted this rank; an error means a failed
    /// poll, with the reason the gauges' read ended on, or the native read's
    /// for a worker with no gauges to read.
    ///
    /// `native_loads_memo` is the shared probe memo, or `None` for callers
    /// with no monitor to borrow it from (they simply always discover).
    /// `started` is the number the caller's round of probes took where it
    /// started ([`NativeLoadsFile::next_round`]).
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

    /// The whole answer of the first native load route that has one (an
    /// engine's every rank, or a gateway's fleet rollup) with the route it
    /// came from, before it is scoped to a worker. An error is a failed poll:
    /// with the reason the last read that failed ended on, or with none
    /// where no route is there.
    async fn fetch_native_loads(
        worker: &Arc<dyn Worker>,
        native_loads_memo: Option<&DashMap<String, NativeLoadsFile>>,
        started: u64,
    ) -> Result<(NativeLoadsPath, WorkerLoadResponse), Option<FetchFailure>> {
        // Only workers already `Ready` are polled, so a definitive "no such
        // endpoint" cannot be a warm-up artifact and is safe to memoize.
        // The worker's own file is read back, with its number. What a
        // worker registered at the URL before was answered says nothing of
        // the routes of this one: its file, put by a round that started
        // ahead of this one, gives way to an empty one of this worker, as
        // no file does.
        let on_file = native_loads_memo.and_then(|store| {
            let found = store
                .get(worker.url())
                .map(|file| (file.is_of(worker), file.memo, file.number));
            match found {
                Some((true, memo, number)) => Some((memo, number)),
                // Another worker's file, put by a round that started
                // behind this one: that worker is the newer one at the
                // URL, and this round keeps nothing on file.
                Some((false, _, number)) if number > started => None,
                // The put is made under the entry's lock, where the file is
                // judged once more: another round may have put one since
                // the read above. Rounds of one worker so begin with one
                // file, and the file of a round that started behind this
                // one is left as it is.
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
                // On a route that had answered, a body that is no load
                // response is one bad answer: the memo keeps the route and
                // the next tick asks it again. On a route that never answered
                // it means something else is mounted here, as definitive as
                // a 404.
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
        // Write back only what a probe actually settled, and only into the
        // file this round began with. A tick that learned nothing writes
        // nothing here and retries next time; at most its begin put an
        // empty file of its own, above. Where an eviction took the file
        // away, or a round of another worker put one at the URL meanwhile,
        // what this round settled is not on file.
        if let (true, Some((_, number))) = (memo != known, on_file) {
            let file = native_loads_memo.and_then(|store| store.get_mut(worker.url()));
            if let Some(mut file) = file.filter(|file| file.number == number) {
                file.memo = memo;
            }
        }
        response
    }

    /// A native answer as one worker's report. An engine's is scoped to the
    /// worker's DP rank, if any: a missing rank is unavailable, not a reason
    /// to substitute the backend-wide Prometheus average. A gateway's fleet
    /// rollup keeps its worker annotations.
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

    /// One engine's answer as each member's report, in the members' order:
    /// a member ahead of the last copies its own rank of the answer, and the
    /// last takes the answer itself.
    fn scope_to_members(
        reports: &mut Vec<Option<WorkerLoadResponse>>,
        members: &[Arc<dyn Worker>],
        answer: WorkerLoadResponse,
    ) {
        let Some((last, ahead)) = members.split_last() else {
            return;
        };
        let managed = answer.dp_rank_count;
        let missing = |member: &Arc<dyn Worker>| {
            let mut empty = WorkerLoadResponse::default();
            // A connected ZMQ rank can still be waiting for its first
            // cache update. Its absence is not a membership retraction.
            if *member.connection_mode() == ConnectionMode::Zmq
                && member
                    .dp_rank()
                    .is_some_and(|rank| i32::try_from(rank).is_ok_and(|r| r < managed))
            {
                empty.dp_rank_count = 1;
                empty.dp_rank_count_unverified = true;
            }
            empty
        };
        for member in ahead {
            reports.push(Some(
                Self::copy_for_dp_rank(&answer, member.dp_rank())
                    .unwrap_or_else(|| missing(member)),
            ));
        }
        reports.push(Some(
            answer
                .for_dp_rank(last.dp_rank())
                .unwrap_or_else(|| missing(last)),
        ));
    }

    /// [`WorkerLoadResponse::for_dp_rank`] of a copy, for a member that
    /// leaves the answer to the members after it: the entries of its own
    /// rank alone are copied, not every rank's.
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
        })
    }

    /// The backend-wide gauges of a worker whose native load routes brought
    /// no answer (`native`: why, or none where no route is there). A worker
    /// with no gauges to read fails as its native read did, and has no load
    /// read where no route is there.
    async fn fetch_http_gauges(
        worker: &Arc<dyn Worker>,
        native: Option<FetchFailure>,
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        let no_gauges = native.unwrap_or(FetchFailure::Unsupported);
        // Backend-wide gauges cannot be attributed to a virtual DP worker.
        if worker.dp_rank().is_some() {
            return Err(no_gauges);
        }

        match worker.metadata().spec.runtime_type {
            RuntimeType::Vllm => Self::fetch_http_load_vllm(worker).await,
            RuntimeType::Sglang => Self::fetch_http_load_sglang(worker).await,
            // Custom engines expose no gauge schema we can parse; the native
            // routes above were their only path.
            _ => Err(no_gauges),
        }
    }

    /// Probe one native load route.
    ///
    /// Distinguishing [`NativeLoads::Absent`] from [`NativeLoads::Inconclusive`]
    /// is what makes the memo safe. Collapsing both into "unsupported" would
    /// let one timeout demote a healthy backend to the expensive `/metrics`
    /// path permanently.
    async fn probe_native_loads(worker: &Arc<dyn Worker>, path: NativeLoadsPath) -> NativeLoads {
        let url = path.probe_url(worker);
        match Self::authed_request(worker, &url) {
            Ok(request) => Self::read_native_loads(request).await,
            // The host's own failure says nothing about the route.
            Err(no_client) => NativeLoads::Inconclusive(no_client),
        }
    }

    /// One read of the engine-native load route of the HTTP engine of
    /// `runtime` at `base`, as a poll reads it, for a registration. It has
    /// no worker yet, so it lends the read its own client and key. The read
    /// ends within the poll's request timeout.
    ///
    /// `None` where the host's connector keeps a load source for the engine:
    /// a poll reads such an engine through its source alone, and the engine
    /// is asked nothing. The connector is asked under the poll's deadline,
    /// and one that does not say in time keeps none here.
    ///
    /// Its one caller is a registration's step, so it builds under that
    /// step's feature.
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

    /// What a native load route answers `request`.
    async fn read_native_loads(request: reqwest::RequestBuilder) -> NativeLoads {
        let resp = match request.send().await {
            Ok(resp) => resp,
            // Transport error or timeout: says nothing about the route.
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
            // 5xx and auth failures are conditions, not routing facts.
            return NativeLoads::Inconclusive(FetchFailure::Answer);
        }

        // WorkerLoadResponse defaults missing fields for compatibility. Native
        // route discovery must require an explicit loads array so an unrelated
        // JSON response is not mistaken for an authoritative empty snapshot.
        #[derive(serde::Deserialize)]
        struct NativeResponse {
            #[serde(deserialize_with = "value_bounds::rows")]
            loads: Vec<SchedulerLoadSnapshot>,
            #[serde(flatten)]
            response: WorkerLoadResponse,
        }

        // The body's read and its parse are two steps, so each failure has
        // its own reason. A read that failed is the transport's or the
        // deadline's and says nothing about the route, as a request that
        // failed ahead of its headers. A body that is no load response is
        // the engine's answer, and whether its route is absent is the
        // caller's to say: it knows if the route ever answered.
        let body = match Self::load_answer(resp, MAX_LOAD_ANSWER_BYTES).await {
            Ok(Some(body)) => body,
            // An answer past the size is a condition, no fact about the
            // route, as an answer of 5xx is.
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
                // Native HTTP `/v1/loads` and `/loads` JSON responses do not carry
                // a `dp_rank_count_verified` field, so keep them unverified.
                response.dp_rank_count_unverified = true;
                NativeLoads::Available(response)
            }
            // Not a load response.
            Err(_) => NativeLoads::Unreadable(FetchFailure::Answer),
        }
    }

    /// The first family over HTTP: the load from the Prometheus `/metrics`
    /// endpoint, read by its gauge table in [`scrape`].
    async fn fetch_http_load_vllm(
        worker: &Arc<dyn Worker>,
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        let url = worker.endpoint_url("/metrics");
        let body = Self::authed_text(worker, &url).await?;
        scrape::vllm(&body)
            .map(Self::single_rank)
            .ok_or(FetchFailure::NoLoad)
    }

    /// The second family over HTTP: the load from the Prometheus `/metrics`
    /// gauges, read by its gauge table in [`scrape`] (either metric
    /// prefix).
    async fn fetch_http_load_sglang(
        worker: &Arc<dyn Worker>,
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        let url = worker.endpoint_url("/metrics");
        let body = Self::authed_text(worker, &url).await?;
        scrape::sglang(&body)
            .map(Self::single_rank)
            .ok_or(FetchFailure::NoLoad)
    }

    /// Shared authenticated GET builder with the standard timeout. A worker
    /// the host built no client for has none: the read is the host's failure
    /// ([`FetchFailure::Client`]), counted as any other, and the tick goes on
    /// to the next worker.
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

    /// The body of a shared authenticated GET with the standard timeout. A
    /// status that is no success, or a body past [`MAX_LOAD_ANSWER_BYTES`],
    /// is the engine's answer. A request the timeout ended is a deadline, at
    /// the send or in the body. A worker with no client is the host's
    /// failure. Any other failure is the transport's.
    async fn authed_text(worker: &Arc<dyn Worker>, url: &str) -> Result<String, FetchFailure> {
        let failed = |error: reqwest::Error| Self::request_failure(&error);
        let response = Self::authed_request(worker, url)?
            .send()
            .await
            .map_err(failed)?;
        if !response.status().is_success() {
            return Err(FetchFailure::Answer);
        }
        // Bytes that are no UTF-8 read as the replacement character, as in
        // the client's own text read.
        let Some(body) = Self::load_answer(response, MAX_LOAD_ANSWER_BYTES)
            .await
            .map_err(failed)?
        else {
            return Err(FetchFailure::Answer);
        };
        Ok(String::from_utf8(body)
            .unwrap_or_else(|error| String::from_utf8_lossy(error.as_bytes()).into_owned()))
    }

    /// The body of a load answer, read in pieces up to `size` bytes, or none
    /// for a longer one. The length an answer declares is judged ahead of its
    /// read, and an answer with no length piece by piece. A read that fails
    /// ends on its own error.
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
        // A declared length reserves a first piece at most: the rest grows
        // as its bytes arrive.
        let mut body = Vec::with_capacity(declared.min(64 * 1024));
        while let Some(piece) = response.chunk().await? {
            if piece.len() > size - body.len() {
                return Ok(None);
            }
            body.extend_from_slice(&piece);
        }
        Ok(Some(body))
    }

    /// Why a request brought no answer: the deadline's where its timeout
    /// ended it, the transport's otherwise.
    fn request_failure(error: &reqwest::Error) -> FetchFailure {
        if error.is_timeout() {
            FetchFailure::Deadline
        } else {
            FetchFailure::Transport
        }
    }

    /// A single scheduler snapshot as a one-rank report: the wrapper of
    /// [`scrape`], kept under this name for the readers here.
    fn single_rank(snapshot: SchedulerLoadSnapshot) -> WorkerLoadResponse {
        scrape::single_rank(snapshot)
    }

    /// Fetch load via the backend client's `GetLoads` (gRPC RPC or the ZMQ
    /// engine's pushed scheduler stats) for the workers of one engine: one
    /// worker, or the rank workers of a data-parallel engine (one address,
    /// one answer naming every rank). The first
    /// member asks; the outcome is every member's, as each one's own poll
    /// would have had it: the whole answer (the caller scopes it to each
    /// member's rank), the contact that ends an unreachable veto, a
    /// transport failure. A failure names its reason: the host's own where
    /// there is no member or no client, the transport's for a connect that
    /// failed and for a status that is a connection's, the deadline's for a
    /// connect or a call the poll's deadline ended, and the engine's answer
    /// for any other status, but for a call the engine does not implement.
    pub(crate) async fn fetch_backend_load(
        members: &[Arc<dyn Worker>],
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        let worker = members.first().ok_or(FetchFailure::Client)?;
        // A first use connects through the host's connector. The connect
        // stands under the deadline as the call below does, and for its
        // reason: a connector that never returns must not stall the group's
        // poll. A connect the deadline ends is a missing report for this
        // tick. The next tick connects again, and the worker's health
        // check, its event stream and its requests drive a slow connect to
        // its end.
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

        // A deadline, so one half-open connection cannot stall the whole
        // group's poll (the group awaits every worker's poll together). A
        // poll that times out is a slow worker, not a dead one: the keepalive
        // on the connection is what reports those.
        match tokio::time::timeout(LOAD_POLL_DEADLINE, backend_client.get_loads()).await {
            Ok(Ok(load)) => {
                for member in members {
                    liveness::on_contact(member);
                }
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

    /// One call of a host's load source for the HTTP workers of one engine,
    /// under the poll's deadline. A failure or a late answer is a missing
    /// report: the source's answer, or the deadline's. Nothing here speaks
    /// to the worker, so no contact is noted and none is failed: an HTTP
    /// worker's health stays its health check's.
    async fn fetch_source_load(
        worker: &Arc<dyn Worker>,
        source: &dyn LoadSource,
    ) -> Result<WorkerLoadResponse, FetchFailure> {
        match tokio::time::timeout(LOAD_POLL_DEADLINE, source.get_loads()).await {
            Ok(Ok(load)) => Ok(load),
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

    /// One tick's fetch for the polled workers of one engine: one worker, or
    /// the rank workers of a data-parallel engine, which share it. The
    /// engine answers once; each member's report is that
    /// answer scoped to its own rank, as its own poll would have had it (a
    /// rank the answer omits is an empty report). The last member takes the
    /// answer itself and each member ahead of it a copy of its own rank's
    /// rows (of the whole of a gateway's rollup, which every member keeps),
    /// so an engine of one worker copies none. A report's ranks and its
    /// named values stand under the report's bounds, and the values that
    /// left them are counted for its member.
    ///
    /// Where the host keeps a load source for an HTTP worker
    /// ([`Worker::load_source`]), the source answers for the engine in the
    /// worker's place: no load request goes to the worker, and its entry in
    /// the native loads memo is never written. The connector's word on the
    /// source and the source's call each stand under the poll's deadline.
    ///
    /// Each fetch made here is counted once in `counts` by how it ended
    /// ([`PollCounts::fetched`]): one for the engine, its ranks' shared read
    /// among them.
    async fn fetch_engine_loads(
        members: Vec<Arc<dyn Worker>>,
        connection_mode: ConnectionMode,
        native_loads_memo: &DashMap<String, NativeLoadsFile>,
        counts: &PollCounts,
    ) -> Vec<(Arc<dyn Worker>, Option<WorkerLoadResponse>)> {
        let over_http = connection_mode == ConnectionMode::Http;
        let mut reports = Vec::with_capacity(members.len());
        // The round starts here, ahead of the wait on the connector, and
        // takes its number: the memo file of a round another worker starts
        // during that wait is newer than this round, whichever puts first.
        let started = NativeLoadsFile::next_round();
        // The first member asks for the engine, as it does on every wire.
        // The connector's answer stands under the poll's deadline, as its
        // source's call does, so a host that is slow to say stalls no poll
        // of the group. A late answer is a missing report for this tick,
        // never a poll over HTTP in the source's place: the next tick asks
        // again.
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
                                // A gateway's rollup is every member's whole:
                                // it keeps its worker annotations.
                                NativeLoadsPath::Gateway => {
                                    reports.extend(std::iter::repeat_n(Some(load), members.len()));
                                }
                            }
                        }
                        // The members are one engine's ranks, and a rank
                        // has no gauges of its own: the engine's one read is
                        // the one count, by the reason it ended on, or as
                        // no load read where no route is there.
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
        // A polled list is held to the bounds a pushed record's is read
        // under, here: ahead of the sink and of every reader.
        for (member, report) in &mut answers {
            // The rows first. A rollup lists one row a downstream worker,
            // so it may state a rank more than once. Keep an unpinned engine's
            // advertised `dp_rank_count` intact even when `bound_ranks` drops
            // ranks >= `MAX_RANKS` so completeness checks (`lists_every_rank()`)
            // never mistake a truncated report for a full listing.
            if let Some(answer) = report {
                let one_engine = answer.ranks_are_dp_ranks();
                let before = answer.loads.len();
                value_bounds::bound_ranks(&mut answer.loads, member.dp_rank(), one_engine);
                if member.dp_rank().is_some() {
                    // `for_dp_rank` counted the scoped rows, a repeated one
                    // among them: a pinned member's count is its rows kept.
                    if before != 0 || *member.connection_mode() != ConnectionMode::Zmq {
                        answer.dp_rank_count =
                            i32::try_from(answer.loads.len()).unwrap_or(i32::MAX);
                    }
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
        // The tasks are aborted and the sink is told nothing: no reset is
        // said here. A sink's code inside a drop would run on whatever
        // thread lets the last handle go, under the locks that thread
        // holds. `LoadSink::reset` says what a host does instead.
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

/// A task's handle, out of its slot while [`WorkerMonitor::stop`] waits for
/// the task's end. Dropped ahead of that end, it puts the handle back: the
/// stop behind a dropped one waits for the task too. It puts it back into
/// an empty slot alone. A handle a start wrote there meanwhile stays: that
/// start's task is the one a later stop ends.
struct Awaited<'a> {
    slot: &'a Mutex<Option<JoinHandle<()>>>,
    handle: Option<JoinHandle<()>>,
}

impl<'a> Awaited<'a> {
    fn out_of(slot: &'a Mutex<Option<JoinHandle<()>>>) -> Self {
        let handle = slot.lock().take();
        Self { slot, handle }
    }

    /// Tell the task to end and wait for its end ([`ended`]).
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

/// Write a task's handle into its slot, and tell the task the slot still
/// held to end: a start ends the event task and the liveness sweep it
/// replaces ([`WorkerMonitor::start_event_loop`]).
fn replace(slot: &Mutex<Option<JoinHandle<()>>>, handle: JoinHandle<()>) {
    if let Some(replaced) = slot.lock().replace(handle) {
        replaced.abort();
    }
}

/// Abort a task of the monitor and wait for its end ([`WorkerMonitor::stop`]).
/// An aborted task ends at its next wait, and a cancelled join is its end.
async fn ended(handle: &mut JoinHandle<()>) {
    handle.abort();
    let _ = handle.await;
}

/// Debounced eviction flusher: waits for the first queued eviction, lets a
/// gradual removal stream accumulate for [`EVICTION_DEBOUNCE`], then applies
/// the whole backlog in one snapshot rebuild.
///
/// Holds the monitor weakly (same cycle-breaking rationale as the other
/// loops); holding the `LoadState` strongly is fine — it owns no task
/// handles back into the monitor.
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

/// The polled workers as the fetches of one tick: one per worker, except the
/// rank workers of one data-parallel engine, which share one. An engine
/// of N ranks is N workers at one address, and each
/// one's poll asked the engine for the same answer (N `GetLoads`, or N reads
/// of the native load route, per engine per tick) and kept its own rank of
/// it. One member asks, the lowest rank, so the native-route memo of an
/// engine is one worker's tick after tick; the answer is scoped to each.
fn polled_engines(polled: &[Arc<dyn Worker>]) -> Vec<Vec<Arc<dyn Worker>>> {
    let mut engines: Vec<Vec<Arc<dyn Worker>>> = Vec::with_capacity(polled.len());
    let mut by_address: HashMap<&str, usize> = HashMap::new();
    for worker in polled {
        if worker.dp_rank().is_some() {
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

/// Compute the set of `WorkerGroupKey`s a worker participates in.
///
/// A worker can serve multiple models (multimodel deployments), so it
/// can belong to multiple groups simultaneously. Each `(model, type,
/// connection)` triple is one group.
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

/// The least interval a group polls at. A tick asks every polled engine of
/// the group whose last fetch has answered for its load, and the engines
/// that answer together are one published snapshot, so at this interval an
/// engine is asked ten times a second. A load that has to be newer than
/// that is pushed on the worker's event stream.
pub const LEAST_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Compute the polling interval for a group from per-worker overrides.
///
/// Uses the smallest `load_monitor_interval_secs` across the group so
/// the fastest worker's polling cadence wins: a worker's override is whole
/// seconds, raised to one. Falls back to `default_interval` when no worker
/// sets an override. Always floored to [`LEAST_POLL_INTERVAL`] to prevent
/// tight-loop DoS.
fn group_interval(workers: &[Arc<dyn Worker>], default_interval: Duration) -> Duration {
    let override_secs = workers
        .iter()
        .filter_map(|w| w.metadata().spec.load_monitor_interval_secs)
        .min();

    let interval = override_secs
        .map(|s| Duration::from_secs(s.max(1)))
        .unwrap_or(default_interval);
    interval.max(LEAST_POLL_INTERVAL)
}

/// Background event handler. Lives as long as the `WorkerMonitor`.
///
/// Holds a `Weak<WorkerMonitor>` rather than an `Arc<WorkerMonitor>`
/// so the spawned task does not pin the monitor in memory after every
/// strong reference has been dropped. Each iteration upgrades the
/// `Weak` only for the duration of the work and drops the temporary
/// `Arc` before the next `recv().await`, so the monitor's `Drop` can
/// fire as soon as its owner, the gateway's `AppContext`, goes away.
async fn run_event_loop<G: Generation>(
    monitor: Weak<WorkerMonitor<G>>,
    mut events_rx: broadcast::Receiver<WorkerEvent>,
) {
    loop {
        let event = events_rx.recv().await;
        let Some(monitor) = monitor.upgrade() else {
            debug!("WorkerMonitor was dropped; exiting event loop");
            return;
        };
        match event {
            Ok(WorkerEvent::Registered { worker, .. }) => {
                // A loop that stands is told of the worker ahead of the
                // reconcile: a loop the reconcile starts asks the worker
                // at its own first beat.
                monitor.ask_joined(&worker);
                for key in group_keys_for_worker(&worker) {
                    monitor.reconcile_group(&key);
                }
            }
            Ok(WorkerEvent::Removed { worker, .. }) => {
                // Evict the worker from both caches BEFORE reconciling
                // the group. If this was the last worker in its group,
                // `reconcile_group` will stop the polling loop, and a
                // stopped loop cannot prune the stale entry on a later
                // tick — it would persist forever otherwise.
                monitor.evict_worker_loads(&worker);
                monitor.forget_joined(&worker);
                for key in group_keys_for_worker(&worker) {
                    monitor.reconcile_group(&key);
                }
            }
            Ok(WorkerEvent::Replaced { old, new, .. }) => {
                // Registry guarantees `old.url() == new.url()` (replace
                // rejects URL changes), but the model list may have
                // shrunk so some old groups disappear. Evict the URL
                // from caches before reconciling so the disappearing
                // groups do not leak the entry. A surviving group asks the
                // successor at once and repopulates it, a new group at
                // its first beat.
                monitor.evict_worker_loads(&old);
                monitor.forget_joined(&old);
                monitor.ask_joined(&new);
                let mut keys = group_keys_for_worker(&old);
                keys.extend(group_keys_for_worker(&new));
                keys.sort_by(|a, b| {
                    a.model_id
                        .cmp(&b.model_id)
                        .then_with(|| (a.worker_type as u8).cmp(&(b.worker_type as u8)))
                        .then_with(|| (a.connection_mode as u8).cmp(&(b.connection_mode as u8)))
                });
                keys.dedup();
                for key in keys {
                    monitor.reconcile_group(&key);
                }
            }
            Ok(WorkerEvent::StatusChanged {
                worker,
                old_status,
                new_status,
                ..
            }) => {
                // The event can be handled behind the worker's return. A
                // worker that is the registry's `Ready` worker again keeps
                // its loads: its feed has carried on since.
                if new_status == WorkerStatus::Ready {
                    // A returning worker waits for the next tick. Wake the
                    // flusher for any held push the join did not take.
                    if old_status == WorkerStatus::Pending {
                        monitor.ask_joined(&worker);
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
        // Drop the temporary strong reference so we do not keep the
        // monitor alive while parked on the next `recv().await`.
        drop(monitor);
    }
}

/// Polling loop body for a single worker group.
///
/// Holds a `Weak<WorkerMonitor>` for the same cycle-breaking reason
/// as `run_event_loop`. The temporary `Arc` is upgraded after the
/// timer tick and dropped before the next tick so the monitor's
/// `Drop` is reachable.
/// How long a backend load poll may take before the tick moves on without it.
const LOAD_POLL_DEADLINE: Duration = Duration::from_secs(3);

/// How long the last report of a worker whose load fetch fails is kept
/// beside the snapshot's entries ([`LoadSnapshot::report_or_kept`]), from
/// the report's own sample, as the ticks of its group judge it: ten
/// deadlines of a load poll.
pub(super) const KEPT_REPORT_LIFE: Duration =
    Duration::from_secs(10 * LOAD_POLL_DEADLINE.as_secs());

/// Run [`liveness::sweep`] over every registered worker every quarter second.
///
/// A tick reads the registry's immutable membership snapshot: one pointer
/// load while the fleet is stable, rebuilt once after a membership change,
/// so a worker registered after this loop started is swept on the next
/// tick. Walking the worker map instead took a read lock and boxed its guard
/// for every shard of the map on every tick, whether or not the shard held a
/// worker (the map has four shards per CPU the process sees, rounded up to a
/// power of two: 1,024 on a 192-CPU host, 4,096 small allocations a second
/// with the gateway idle).
async fn liveness_sweep_loop<G: Generation>(monitor: Weak<WorkerMonitor<G>>) {
    let mut ticker = tokio::time::interval(liveness::SWEEP_INTERVAL);
    loop {
        ticker.tick().await;
        let Some(monitor) = monitor.upgrade() else {
            return;
        };
        for worker in monitor.worker_registry.global_generation().members().iter() {
            liveness::sweep(worker);
        }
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
    // A tick ends at the next one at the latest, so no fetch overruns one.
    // A tick that the loop's own work overran is skipped: the timer's own
    // default fires every such tick one behind another, with no interval
    // between them.
    interval_timer.set_missed_tick_behavior(MissedTickBehavior::Skip);

    // The timer's next beat: its first comes at once, ahead of any join.
    let mut next = tokio::time::Instant::now();
    loop {
        // A beat asks the group. A worker that joins the group between two
        // beats is asked by a tick of its own, so it holds a report ahead
        // of the next beat. A beat that is due goes first: it asks the
        // workers that joined with the rest.
        let on_beat = tokio::select! {
            biased;
            at = interval_timer.tick() => {
                next = at + interval;
                true
            }
            () = joins.wake.notified() => false,
        };
        // One tick takes every worker said by now: a beat asks them with
        // the rest of the group.
        let joined: Vec<Arc<dyn Worker>> = std::mem::take(&mut *joins.workers.lock())
            .into_values()
            .collect();
        let now = tokio::time::Instant::now();
        if on_beat {
            // The tick ends at the timer's next beat: the first one past
            // now, since the timer skips a beat the loop came late to.
            while next <= now {
                next += interval;
            }
        } else if joined.is_empty() || next <= now {
            // A beat took them behind the wake, or the beat is due and
            // takes them: no tick of a join holds a beat up.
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
            Instant::now(),
            &mut open,
            Some(next),
            (!on_beat).then_some(joined.as_slice()),
        )
        .await;
        // Drop the temporary strong reference so we do not keep the
        // monitor alive across the next `interval_timer.tick().await`.
        drop(monitor);
    }
}

struct PollAnswer {
    asked: Instant,
    /// A worker can belong to groups with different polling cadences.
    interval: Duration,
    received: Instant,
    version: Option<(u64, u64)>,
    engine: EngineAnswer,
    completed: u64,
}

static NEXT_POLL_COMPLETION: AtomicU64 = AtomicU64::new(1);

impl PollAnswer {
    fn new(
        asked: Instant,
        interval: Duration,
        version: Option<(u64, u64)>,
        engine: EngineAnswer,
    ) -> Self {
        Self {
            asked,
            interval,
            received: tokio::time::Instant::now().into_std(),
            version,
            engine,
            completed: NEXT_POLL_COMPLETION.fetch_add(1, Ordering::Relaxed),
        }
    }
}

#[derive(Default)]
struct PollCompletions {
    answered: u64,
    failed: u64,
}

#[derive(Default)]
struct PollOrder {
    run: u64,
    last: FxHashMap<usize, PollCompletions>,
    /// The thread whose delivery or reset holds the turn.
    delivering: Option<ThreadId>,
    /// Resets that callbacks in the turn asked for, each with the workers it seeds.
    resets_behind: Vec<Option<Vec<Arc<dyn Worker>>>>,
}

/// The turn of one delivery or reset. Callbacks can reenter the collector,
/// a restart included: hold no locks there. The sink hears nothing of a run
/// after its reset, so a reset asked for in the turn runs as the turn ends.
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

/// Fetches outlive their tick. No tick waits past its end or asks an engine twice.
struct OpenFetches {
    answers: FuturesUnordered<BoxFuture<'static, PollAnswer>>,
    /// The first member of each of those fetches: its engine is asked no
    /// second time while the fetch is open.
    asked: Vec<Arc<dyn Worker>>,
    claims: FetchClaims,
}

/// One fetch of a worker is open at a time in a run, from the ask to the
/// delivery of its answer, so a worker in two groups has its answers
/// delivered in the order they complete. A loop claims an engine's free
/// members in one step, and a claim binds no later run.
struct FetchClaims {
    fetching: Arc<Mutex<FxHashMap<usize, u64>>>,
    run: u64,
    /// Each claimed worker by its address, held so no other takes that address.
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
/// worker's own URL otherwise.
fn engine_of(worker: &dyn Worker) -> (bool, &str) {
    match worker.dp_rank() {
        Some(_) => (true, worker.base_url()),
        None => (false, worker.url()),
    }
}

/// The workers of `workers` whose engine is one of `engines`' (`among`), or
/// is none of theirs.
fn of_engines(
    workers: &[Arc<dyn Worker>],
    engines: &[Arc<dyn Worker>],
    among: bool,
) -> Vec<Arc<dyn Worker>> {
    let engines: FxHashSet<(bool, &str)> = engines
        .iter()
        .map(|worker| engine_of(worker.as_ref()))
        .collect();
    workers
        .iter()
        .filter(|worker| engines.contains(&engine_of(worker.as_ref())) == among)
        .cloned()
        .collect()
}

/// What `wait` ends with: none where it has not ended by `until`.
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

    /// A loop whose run ended drops what it holds open and polls on in the current run.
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

    /// Asks the engines of `workers` at `now`: the poll decision per worker,
    /// and one fetch an engine for its members that their stream does not
    /// serve.
    fn ask<G: Generation>(
        &mut self,
        monitor: &Arc<WorkerMonitor<G>>,
        group_key: &WorkerGroupKey,
        interval: Duration,
        now: Instant,
        workers: &[Arc<dyn Worker>],
    ) {
        let on_connection = group_key.connection_mode != ConnectionMode::Http;
        let version = monitor.classic.as_ref().and_then(|sink| sink.version());
        for engine in polled_engines(workers) {
            // A member asked in another group is asked behind that answer.
            let mut members = self.claims.claim(engine);
            members.retain(|worker| {
                let mode = monitor.poll_mode_for(worker, now, interval);
                monitor
                    .poll_counts
                    .decided(worker.url(), mode, on_connection);
                if mode == PollMode::Suppressed {
                    self.claims.release([Arc::as_ptr(worker).addr()]);
                }
                mode != PollMode::Suppressed
            });
            let Some(first) = members.first() else {
                continue;
            };
            self.asked.push(Arc::clone(first));
            let native_loads_memo = Arc::clone(&monitor.native_loads_memo);
            let counts = Arc::clone(&monitor.poll_counts);
            let connection_mode = group_key.connection_mode;
            self.answers.push(Box::pin(async move {
                let answer = WorkerMonitor::<G>::fetch_engine_loads(
                    members,
                    connection_mode,
                    &native_loads_memo,
                    &counts,
                )
                .await;
                PollAnswer::new(now, interval, version, answer)
            }));
        }
    }
}

/// One whole tick of a group at `now`: every engine it asks is awaited, and
/// their answers are one publish.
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

/// One tick of a group at `now`: the poll decision per worker, the polls of
/// those not served by their stream, and the publish of what the engines
/// answer. The answers that come within [`POLLED_PUBLISH_WINDOW`] of the
/// first are one batch: the sink is told the batch and the batch is
/// published, so an engine's report is published when the engine answers.
/// The tick ends at its last answer, or at `ends` with the fetches still
/// open left in `open` for a later tick; with no `ends` it awaits every
/// answer as one batch.
///
/// A beat's tick asks the group (`joined` is none). The tick of the workers
/// that joined the group since asks their engines alone, each for the
/// members a beat asks it for, and publishes what they answer as a beat's
/// tick does. One that finds nobody to ask is no tick: a worker that is not
/// `Ready` by now, or that its stream serves.
async fn poll_group<G: Generation>(
    monitor: &Arc<WorkerMonitor<G>>,
    group_key: &WorkerGroupKey,
    interval: Duration,
    now: Instant,
    open: &mut OpenFetches,
    ends: Option<tokio::time::Instant>,
    joined: Option<&[Arc<dyn Worker>]>,
) {
    // Only poll Ready workers — Pending/NotReady/Failed do not
    // serve traffic and should not contribute load samples. A worker its
    // host asks for no load is no member of the tick.
    let listed = || -> Vec<Arc<dyn Worker>> {
        monitor
            .worker_registry
            .get_workers_filtered(
                Some(&group_key.model_id),
                Some(group_key.worker_type),
                Some(group_key.connection_mode),
                None,
                false,
            )
            .into_iter()
            .filter(|w| w.status() == WorkerStatus::Ready && monitor.sink.polls(w.as_ref()))
            .collect()
    };
    let mut workers = listed();

    // Polling is unconditional by default so registration alone gives a
    // worker live load state. `--disable-load-monitoring` restores the
    // conditional gate: a load-aware policy, engine-metrics re-export, or
    // overload protection on any group member still forces the poll —
    // never "never poll".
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

    // A worker whose stream pushed a load record on every pushing rank
    // within the interval is served by that stream: its report, verdicts
    // and gauges are already current from `apply_pushed_load`, and nothing
    // here touches its entry. The others are polled: no record ever
    // (`poll`) or records gone quiet (`fallback`). A worker whose engine
    // has not answered an earlier tick has no decision at this one, nor
    // has a worker that took its URL since. The answer that comes is
    // published for a worker that holds its URL still, and the engine is
    // asked again behind it.
    if asks {
        // A beat's tick asks the group. A join's asks the engines of the
        // workers that joined and are members of the tick, alone, and is no
        // tick where it asks nobody.
        let joiners = joined.map(|joined| {
            let members: Vec<Arc<dyn Worker>> = workers
                .iter()
                .filter(|worker| joined.iter().any(|joined| Arc::ptr_eq(worker, joined)))
                .cloned()
                .collect();
            of_engines(&workers, &members, true)
        });
        let to_ask = joiners.as_deref().unwrap_or(&workers);
        for worker in to_ask {
            worker.enable_load_timeline();
        }
        if open.asked.is_empty() {
            open.ask(monitor, group_key, interval, now, to_ask);
        } else {
            let free = of_engines(to_ask, &open.asked, false);
            open.ask(monitor, group_key, interval, now, &free);
        }
        if open.answers.is_empty() {
            if joined.is_some() {
                return;
            }
            debug!(
                "Every worker in group {group_key} pushed its load within {interval:?}; no poll"
            );
        }
    }

    // Whether the sink was told at this tick: it is told every batch, and
    // a tick that asks is told at its end where no answer came.
    let mut told = false;
    while let Some(first) = by(ends, futures::StreamExt::next(&mut open.answers))
        .await
        .flatten()
    {
        // The batch closes at its window, at the end of the tick, or at
        // the last open fetch's answer, whichever is first.
        let closes = ends.map(|ends| ends.min(tokio::time::Instant::now() + POLLED_PUBLISH_WINDOW));
        let mut engines = Vec::with_capacity(open.answers.len() + 1);
        engines.push(first);
        by(closes, async {
            while let Some(engine) = futures::StreamExt::next(&mut open.answers).await {
                engines.push(engine);
            }
        })
        .await;
        // The engines whose answer comes behind the tick that asked them.
        let late: Vec<Arc<dyn Worker>> = engines
            .iter()
            .filter(|answer| answer.asked < now)
            .filter_map(|answer| answer.engine.first())
            .map(|(worker, _)| Arc::clone(worker))
            .collect();
        if open.answers.is_empty() {
            open.asked.clear();
        } else {
            let answered: FxHashSet<(bool, &str)> = engines
                .iter()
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

        // An engine whose answer came behind the tick that asked it is
        // asked again at once, as a tick of its own would ask it: the
        // group's workers and its need for loads are read anew, and the
        // sink is told those workers from here on. At the end of a tick
        // the next tick asks.
        if !late.is_empty() && ends.is_some_and(|ends| tokio::time::Instant::now() < ends) {
            workers = listed();
            asks = !workers.is_empty() && monitor.loads_wanted(&workers);
            if asks {
                let again = of_engines(&workers, &late, true);
                open.ask(monitor, group_key, interval, Instant::now(), &again);
            }
        }
    }

    if asks && !told {
        open.publish(monitor, &group_key.model_id, &workers, Vec::new());
    }
}

/// `poll_group_once` for a host's tests: one tick over engines the host's own
/// connector reaches.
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
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{tests::PushedRecord, *};

    #[path = "tests/poll_counts.rs"]
    mod poll_counts;
    use crate::{
        connection::engine::{EngineConnection, EngineConnector, ZmqLink},
        identity::basic::{ConnectionMode, WorkerLoadGuard, WorkerType},
        model_card::ModelCard,
        runtime::StallReason,
        test_support::{
            assert_metric, render_with_recorder, BasicWorkerBuilder, LoadReaders, WorkerMonitor,
            WorkerRegistry,
        },
        worker::{HealthCheckConfig, NamedValue, OverloadUpdate, WorkerSpec},
    };

    const ENGINE_METRICS: &str = "vllm:num_requests_running{m=\"a\"} 7.0\n\
         vllm:num_requests_waiting{m=\"a\"} 11.0\n\
         vllm:kv_cache_usage_perc{m=\"a\"} 0.5\n";

    /// Carries `num_waiting_uncached_tokens`, which the `/metrics` arm has no
    /// gauge for — so its presence identifies which path answered.
    const NATIVE_BODY: &str = r#"{"loads":[{"dp_rank":0,"num_running_reqs":3,
        "num_waiting_reqs":4,"num_waiting_uncached_tokens":900,"token_usage":0.25}]}"#;

    /// A native response but for one value: a bare token no JSON reader takes.
    const UNREADABLE_NATIVE_BODY: &str = r#"{"loads":[{"dp_rank":0,"num_running_reqs":NaN}]}"#;

    const NATIVE_DP_BODY: &str = r#"{"dp_rank_count":2,"loads":[
        {"dp_rank":0,"num_running_reqs":3,"token_usage":0.25},
        {"dp_rank":1,"num_running_reqs":9,"token_usage":0.75}]}"#;

    const GATEWAY_FLEET_BODY: &str = r#"{"dp_rank_count":2,"loads":[
        {"worker":"http://engine-a","dp_rank":0,"num_running_reqs":3},
        {"worker":"http://engine-b","dp_rank":0,"num_running_reqs":9}]}"#;

    struct Stub {
        url: String,
        /// `/v1/loads` hits.
        probes: Arc<AtomicUsize>,
        /// `/loads` hits.
        gateway_probes: Arc<AtomicUsize>,
        /// Query string of the last `/loads` hit.
        gateway_query: Arc<Mutex<Option<String>>>,
    }

    /// Loopback backend stub. Each native route answers with the statuses and
    /// bodies it was given, in order, the last one repeating, and counts its
    /// hits; `/metrics` always serves the first family's gauges.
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

    /// An engine: serves `/v1/loads`, 404s the gateway route.
    async fn spawn_engine(status: StatusCode, body: &'static str) -> Stub {
        spawn_backend(&[(StatusCode::NOT_FOUND, "")], &[(status, body)]).await
    }

    /// A gateway registered as a worker: serves `/loads` only.
    async fn spawn_gateway(body: &'static str) -> Stub {
        spawn_backend(&[(StatusCode::OK, body)], &[(StatusCode::NOT_FOUND, "")]).await
    }

    fn gauge_worker(url: &str) -> Arc<dyn Worker> {
        gauge_worker_with_overload(url, OverloadUpdate::default())
    }

    /// Build an HTTP virtual rank whose probes must use the base endpoint.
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

    /// Worker carrying a per-worker overload block — protection for it is
    /// enabled by the spec alone, with no gateway thresholds anywhere.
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

    /// Poll `condition` until it holds or the timeout expires. The group loop
    /// writes the flag out of band, so there is nothing to await directly.
    async fn wait_until(label: &str, mut condition: impl FnMut() -> bool) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while !condition() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {label}"));
    }

    /// A routing side that records the reconciliation ticks it receives:
    /// the worker's URL and the requests the router holds on it.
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

    /// What the routing side is told by a tick whose engine's answer is under
    /// way while another handle comes to hold its worker's URL, one request
    /// under way on the handle that came: the URL, and what that tick's
    /// reconcile calls were handed. `replaced` says how the handle came: by
    /// `replace()`, or by a removal, its eviction and a registration.
    async fn told_by_a_tick_across_a_swap(replaced: bool) -> (String, Vec<(String, usize)>) {
        // The engine holds its answer until it is let go.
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

        // Another handle comes to hold the URL, with one request under way
        // on it: by `replace()`, or the worker leaves, its eviction is said
        // and another worker is registered there.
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

    /// A worker can leave, and another be registered at its URL, while its
    /// engine's answer is under way. The batch of that answer names the
    /// handle that left, and what is booked at the URL belongs to the worker
    /// that came: the routing side is told nothing there by the count of the
    /// handle that left.
    #[tokio::test]
    async fn a_handle_that_left_trims_nothing_of_the_worker_at_its_url() {
        let (_, told) = told_by_a_tick_across_a_swap(false).await;
        assert!(
            told.is_empty(),
            "the handle that left trimmed what is booked on the worker at its URL: {told:?}"
        );
    }

    /// A `replace()` hands the worker that comes the runtime of the handle
    /// that leaves. The batch of an answer that was under way names the
    /// handle that left, and its count is the live one at the URL: the
    /// routing side is told the URL with it, as before.
    #[tokio::test]
    async fn a_replaced_handle_trims_by_the_count_it_shares() {
        let (url, told) = told_by_a_tick_across_a_swap(true).await;
        assert_eq!(told, vec![(url, 1)]);
    }

    /// Every poll hands the routing side each polled worker, with the
    /// router's live in-flight count on it: the safety net for a completion
    /// the routing side never saw.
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

    /// A group asks on its beat, and a worker that joins it behind a beat
    /// holds no report until it is asked. Each kind of join is asked at
    /// once: a worker registered `Ready`, one put in another's place and one
    /// that turns `Ready` from `Pending` hold a report ahead of the next
    /// beat, an hour away here. The join asks the worker that joined alone:
    /// the engine of the worker that stood is asked at the first beat and no
    /// second time. A worker that comes back into the ready set is no join:
    /// its engine is not asked ahead of the beat. A worker that joins many
    /// times while a tick is at work stands once in what the loop has yet to
    /// ask.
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
        // Registered ahead of the monitor's start and `Pending`: the
        // monitor hears of this worker by its turn to `Ready` alone.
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

        // A return: the worker leaves the ready set and comes back. The
        // monitor hears the events in their order: once it has asked the
        // worker registered behind the return, it has heard the return.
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

        // A tick at work: the engine of the worker that joins takes the
        // request and never answers.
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
        // The monitor hears the events in their order: once it has heard
        // this worker, it has heard every replacement above.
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

    /// `NATIVE_BODY` reports 4 waiting requests, so a threshold of 4 vetoes and
    /// a threshold of 5 does not — the ingestion path must latch the verdict on
    /// the worker itself, beside a routing side that reads no loads at
    /// all. The threshold rides the worker's spec block, so this also proves a
    /// spec block alone enables protection with no gateway flags anywhere.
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

    /// A worker with real queueing that stays under the threshold must keep
    /// serving: the veto is absolute, not comparative.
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

        // Wait for the feed to actually land, then assert the verdict.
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

    /// Overload protection alone must open the poll gate even under
    /// `--disable-load-monitoring`: without it the feature would silently
    /// never engage under a load-blind policy.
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

    /// With protection off and no spec block the feature is off: an engine
    /// reporting a load that would trip either signal must still leave the
    /// flag, the counters and every routing verdict exactly where they were.
    #[tokio::test]
    async fn unconfigured_thresholds_never_write_the_flag() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        // A load-aware reader, so loads are polled and ingested for reasons
        // unrelated to overload protection.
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
        // A second tick, so this is not just "the first poll had not landed".
        tokio::time::sleep(Duration::from_millis(1200)).await;

        assert!(!worker.is_overloaded());
        assert!(worker.is_available());
        assert_eq!(registry.overloaded_worker_count("a"), 0);
    }

    /// A worker whose feed goes away has no verdict at all, so it must be
    /// re-admitted rather than stranded out of routing forever.
    #[tokio::test]
    async fn losing_the_load_feed_clears_the_veto() {
        let (registry, monitor) = monitor_with(LoadReaders::Blind, false);
        // Never-registered address: every fetch fails, so the report is absent.
        let worker = gauge_worker_with_overload(
            "http://127.0.0.1:1",
            OverloadUpdate {
                waiting_requests: Some(1),
                token_usage: None,
            },
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();

        // The loop's start resets every flag, so this one is set after it
        // and the failed fetch alone is left to clear it.
        monitor.start_event_loop();
        registry.set_worker_overloaded(&worker, true);
        assert_eq!(registry.overloaded_worker_count("a"), 1);

        wait_until("the absent feed to clear the veto", || {
            !worker.is_overloaded()
        })
        .await;
        assert_eq!(registry.overloaded_worker_count("a"), 0);
    }

    /// `stop_all_groups` tears down the only writer that could clear the flag,
    /// so it must clear it itself — same rule the load snapshot follows.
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

    /// A load-aware reader must still be fed with the opt-out set — the
    /// conditional gate is "poll when needed", never "never poll".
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

    /// The one predicate behind the poll tick and the load stream: wanted
    /// by default; under `--disable-load-monitoring` only for a reason.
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

    /// Load monitoring is on by default: a load-blind policy with no flags and
    /// no spec blocks still gets its workers polled from registration onward.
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
        // Polling alone must not write the overload flag.
        assert!(!worker.is_overloaded());
    }

    /// `--disable-load-monitoring` restores the old conditional gate: a
    /// load-blind policy with nothing needing the data is never polled.
    #[tokio::test]
    async fn disable_load_monitoring_restores_the_conditional_gate() {
        let stub = spawn_engine(StatusCode::OK, NATIVE_BODY).await;
        let (registry, monitor) = monitor_with(LoadReaders::Blind, true);
        let worker = gauge_worker(&stub.url);
        worker.set_status(WorkerStatus::Ready);
        registry.register(worker).unwrap();
        monitor.start_event_loop();

        // Covers the immediate first tick plus one full 1s interval.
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

        // `/metrics` cannot report queued tokens; only the native path can.
        assert_eq!(resp.loads[0].num_waiting_uncached_tokens, 900);
        assert_eq!(resp.loads[0].num_running_reqs, 3);
        assert_eq!(
            memo.get(worker.url()).and_then(|hit| hit.memo.answered()),
            Some(NativeLoadsPath::Engine)
        );
    }

    /// The report a worker keeps until its next poll holds room for the
    /// rows it read: one row for one rank, and for more ranks the room of
    /// a list grown row by row.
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

    /// Seventy named values for rank 0, and for rank 1 a `values` key of
    /// the engine's own shape.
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

    /// One tick's fetch: each member with its report.
    type Answers = Vec<(Arc<dyn Worker>, Option<WorkerLoadResponse>)>;

    /// One tick's fetch for `members` of the engine behind `body`, with
    /// the scrape its counters wrote.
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

    /// A host's load source that answers what it was made with, or fails
    /// where it was made with nothing, and counts its calls.
    #[derive(Debug, Default)]
    struct HostLoads {
        answer: Option<WorkerLoadResponse>,
        calls: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl LoadSource for HostLoads {
        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.answer
                .clone()
                .ok_or_else(|| tonic::Status::unavailable("the host's service is down"))
        }
    }

    /// A host's connector for HTTP workers: it keeps the source it was made
    /// with, or none, and notes each address it is asked a source for.
    #[derive(Debug, Default)]
    struct SourceConnector {
        source: Option<Arc<HostLoads>>,
        asked: Mutex<Vec<String>>,
        /// The runtime each ask named.
        asked_as: Mutex<Vec<RuntimeType>>,
        /// How many of the next asks never answer.
        silent_asks: AtomicUsize,
    }

    impl SourceConnector {
        fn keeping(answer: Option<WorkerLoadResponse>) -> Arc<Self> {
            Arc::new(Self {
                source: Some(Arc::new(HostLoads {
                    answer,
                    calls: AtomicUsize::new(0),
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
        ) -> Result<Arc<dyn EngineConnection>, String> {
            Err("an HTTP worker connects no engine".to_string())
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
            // One poll asks at a time in these cases: a read, then a write.
            if self.silent_asks.load(Ordering::Relaxed) > 0 {
                self.silent_asks.fetch_sub(1, Ordering::Relaxed);
                std::future::pending::<()>().await;
            }
            let source = self.source.clone()?;
            Some(source)
        }
    }

    /// An HTTP worker, or one rank of an HTTP engine, built with a host's
    /// connector.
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

    /// What a host's service answers for an engine of `ranks` ranks: rank
    /// `k` runs `41 + 2k` requests and states one named value, beside an
    /// entry with no name that the report's bounds drop.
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

    /// An HTTP worker whose host keeps a load source reports the source's
    /// answer, its named values under the report's bounds, and no load
    /// request reaches the worker. The connector is asked once, for the
    /// worker's address, and the native loads memo stays empty.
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

    /// A report considers the ranks 0 to 63 of a worker registered for no
    /// rank, by either path: the rows its poll's answer states and the
    /// records its stream pushes. Rank 64 is dropped on both, and of a rank
    /// an answer states twice the first row stands: the bound is by rank,
    /// not by place, while an unpinned poll preserves the engine's
    /// advertised rank count so truncated listings remain incomplete. The
    /// worker registered for rank 64 keeps it by either path, counted once
    /// where the engine states it twice.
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

        // First push advertising width 2 on an unpinned worker without declared width
        // must floor `dp_rank_count` to 2 so `lists_every_rank()` stays false.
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
        // Decreasing advertised width 2 -> 1 lowers the pushed floor so rank 0 publishes 1/1.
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
        // Pinned rank workers ignore servicer-wide `dp_rank_count = Some(2)` and stay 1/1.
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
        // 4 -> 2 transition with retained sibling rank 3 must keep `[0, 3]` partial
        // (`!lists_every_rank()`) until rank 3 departs or is refreshed, whether
        // rank 3 pushed `Some(4)` (`2/4`) or a `Some(0)` placeholder (`2/3`).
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

        // A placeholder-only `Some(0)` push before any positive width arrives must
        // stay partial (`1/2`, `!lists_every_rank()`) rather than publishing `1/1`.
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
        // Reconnecting that rank to a legacy servicer (`dp_rank_count: None`) must
        // clear the superseded placeholder flag instead of sticking at `1/2`.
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

        // Duplicate-only removal (no out-of-range rank) must also invalidate verification.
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

        // Synthetic `Starting` placeholder (`idle_load`, even on a 65-rank worker
        // capped at 64) and native HTTP JSON responses must remain unverified.
        let mut starting_spec = WorkerSpec::new("http://starting-dp65.invalid:8000");
        starting_spec.dp_size = Some(65);
        let starting_worker: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::from_spec(starting_spec).build());
        starting_worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&starting_worker)).unwrap();
        let _ = monitor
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
        // Neither a copied nor a moved row gains verification when its sibling is missing.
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

    /// The rank workers of one engine share one call of their source: the
    /// first member asks, for the engine's own address, and each member's
    /// report is its own rank of the answer.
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

    /// A member's copy of its rank is the whole answer scoped to that rank,
    /// field for field: a rank of its own, one the answer states twice, one
    /// it leaves out, one past the entries' type, a rollup by worker, and
    /// no rank at all.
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
        // Its list has room for its own row alone: a copy of the whole
        // answer keeps room for every rank's.
        let own = WorkerMonitor::copy_for_dp_rank(&host_answer(3), Some(1));
        assert_eq!(own.map(|own| own.loads.capacity()), Some(1));
    }

    /// The last member takes the engine's answer itself: the report of an
    /// engine of one worker is the answer, moved, and its text and its rows
    /// are the answer's own.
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

    /// A connector that keeps no source is asked once, and its worker is
    /// then polled over HTTP as a worker with no connector is: one request
    /// a poll, the engine's own answer, the same memo.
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

    /// A source that fails is a missing report. No request goes to the
    /// worker in its place, and nothing is said of the worker's health: no
    /// contact is noted and none is failed.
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

    /// A host's connector whose gRPC connect never returns.
    #[derive(Debug)]
    struct SilentConnect;

    #[async_trait::async_trait]
    impl EngineConnector for SilentConnect {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            std::future::pending().await
        }

        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("a gRPC worker runs no handshake".to_string())
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    /// A gRPC worker of `model` whose connect never returns.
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

    /// A drop alone does not end a monitor whose polls outlast its period.
    /// Each of two groups polls a worker whose connect never returns, so
    /// each poll lasts the poll's deadline, three periods. Each group's
    /// loop takes the monitor again while the other's poll holds it, and
    /// the monitor polls on with no host. A stop ends every loop, and the
    /// monitor then ends with its host's handle.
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
        // Each group's first poll is out.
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

    /// A stop dropped at a wait leaves no task of the monitor running: each
    /// was told to end ahead of that wait. Each group's poll is in flight
    /// and holds the monitor. The stop is polled until it has taken the
    /// groups' loops, and is dropped at its wait for the tasks' ends.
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
        // Each group's first poll is out, and holds the monitor.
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
        // A task told to end is gone at its next turn.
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

    /// A stop evicts every pusher ahead of its reset, so no rank of a file
    /// outlives it. A worker's two ranks pushed and were published. Behind
    /// the stop and the next start, one record of rank 0 publishes that
    /// rank alone: the other rank's record went with the file. The reset
    /// alone would keep the file, and the window would publish both ranks.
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

    /// A stop evicts the publish a pusher queued or held. One worker's
    /// report is held, taken while the worker was not `Ready`, which it is
    /// again by the stop. Another's record comes inside the last window.
    /// The reset alone would keep both files, queued. The next start's
    /// first window, which a third worker's record opens, publishes that
    /// worker alone.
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
        // Held: a flush that finds its worker not `Ready` keeps its place.
        monitor.flush_pushed();
        assert_eq!(monitor.pending_pushed_len(), 1, "the held report");
        held.set_status(WorkerStatus::Ready);
        monitor.apply_pushed_load(&queued, 0, &record, Instant::now());
        assert_eq!(monitor.pending_pushed_len(), 2);

        // Inside the second record's window: no flush has published it.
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

    /// A stop evicts what the sink keeps of a pusher with its file: a
    /// worker that pushed ahead of the stop is polled at the next start, as
    /// one that never pushed. Its receipt, kept as the reset alone keeps
    /// it, would leave the worker to its stream for that start's first
    /// interval.
    #[tokio::test(start_paused = true)]
    async fn a_worker_that_pushed_ahead_of_a_stop_is_polled_at_the_next_start() {
        let (connector, monitor) = polled_every(Duration::from_secs(1), &[None]);
        monitor.start_event_loop();
        // Between the start's poll and the next tick.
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

    /// A stop takes the mark of a stream that pushes off every registered
    /// worker: the next start's sweep reads a worker that pushed ahead of
    /// the stop as one that never pushed, and judges no silence of it. The
    /// worker here is heard from on no channel for longer than the stale
    /// threshold its sweep is given. Left marked, it would read unreachable
    /// until its first contact. Its stream's next record marks it again,
    /// and the same silence is a verdict then.
    #[tokio::test(start_paused = true)]
    async fn a_worker_that_pushed_ahead_of_a_stop_is_judged_by_no_silence_at_the_next_start() {
        let stale = Duration::from_millis(20);
        // A sweep behind a silence longer than `stale`, by the stale rule
        // alone: the other two are out of reach and off.
        let swept = |worker: &Arc<dyn Worker>| {
            std::thread::sleep(stale * 2);
            liveness::sweep_with(worker, Duration::MAX, Duration::ZERO, stale);
            worker.stall_reason()
        };
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        let worker = silent_worker("grpc://engine-a.invalid:50051", "a");
        registry.register(Arc::clone(&worker)).unwrap();
        let record = PushedRecord::requests(8, 0);
        monitor.start_event_loop();
        monitor.apply_pushed_load(&worker, 0, &record, Instant::now());

        monitor.stop().await;
        monitor.start_event_loop();
        assert_eq!(swept(&worker), None, "judged by its stream's silence");

        monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
        assert_eq!(
            swept(&worker),
            Some(StallReason::Unreachable),
            "the next record's mark"
        );
        monitor.stop().await;
    }

    /// A host's connector whose gRPC connect never returns, and that runs a
    /// case's step where the connect is dropped unanswered, as a stop drops
    /// a poll in flight.
    #[derive(Default)]
    struct CutConnect {
        at_cut: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
    }

    impl Debug for CutConnect {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("CutConnect")
        }
    }

    /// A connect in flight: dropped, it runs its connector's step.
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
        ) -> Result<Arc<dyn EngineConnection>, String> {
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

    /// A stop takes what a record leaves that comes inside its wait for the
    /// tasks' end: the eviction and the mark's clearing stand behind that
    /// wait. A poll is in flight where the stop begins, and the record
    /// comes where the stop drops it. Behind the stop its worker has no
    /// report on file, no publish queued and no mark of a stream that
    /// pushes.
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
        // The start's poll is in flight.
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

    /// A stop takes the mark off a registered worker that has no report on
    /// file. This worker pushed and then left `Ready`: the eviction took
    /// its file and kept its mark, since a worker that stays registered is
    /// still judged by its stream's silence. The stop reads the registry's
    /// workers, not the files.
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

    /// A rebuild from the registry keeps the mark of a stream that pushes:
    /// the stop alone takes it off. The rebuild keeps the file of a pusher
    /// that stays `Ready`, whose stream serves it still, and the stale rule
    /// judges that stream's silence still.
    #[tokio::test(start_paused = true)]
    async fn a_rebuild_from_the_registry_keeps_the_mark_of_a_pusher_that_stays() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        let worker = silent_worker("grpc://engine-a.invalid:50051", "a");
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.start_event_loop();
        monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(8, 0), Instant::now());

        // The lag recovery's own call.
        monitor.reconcile_from_registry();
        let runtime = worker.runtime_state().expect("the worker's running state");
        assert!(
            monitor.pushed_reports.lock().contains_key(worker.url()),
            "the rebuild took the file of a pusher that stays"
        );
        assert!(runtime.pushes_load_records(), "the rebuild took the mark");
        monitor.stop().await;
    }

    /// A stopped monitor holds none of its pushers. The stop evicts each
    /// one ahead of its reset, and the reset's flush takes the evictions
    /// queued there. With the reset ahead of them, each pusher would stay
    /// queued until the next start.
    #[tokio::test(start_paused = true)]
    async fn a_stopped_monitor_holds_none_of_its_pushers() {
        let (registry, monitor) = monitor_with_readers(LoadReaders::Aware);
        let worker = silent_worker("grpc://engine-a.invalid:50051", "a");
        registry.register(Arc::clone(&worker)).unwrap();
        // The registry's own handles, with the generation it publishes for
        // its first reader: the stop is one.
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

    /// A monitor told `interval` as its own, over one group of HTTP workers
    /// whose host keeps one load source for them all. Each entry of `own`
    /// is a worker: the whole seconds it states for itself, or nothing. The
    /// source's calls are the polls that reached it.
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

    /// A monitor told an interval under a second polls at it: once at its
    /// start, then four times a second at a quarter second.
    #[tokio::test(start_paused = true)]
    async fn a_monitor_told_a_quarter_second_polls_four_times_a_second() {
        let (connector, monitor) = polled_every(Duration::from_millis(250), &[None]);
        assert_eq!(monitor.interval(), Duration::from_millis(250));
        monitor.start_event_loop();
        // Between the first poll and the second.
        tokio::time::sleep(Duration::from_millis(125)).await;
        assert_eq!(connector.calls(), 1);
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert_eq!(connector.calls(), 5);
    }

    /// An interval under the least is raised to it: told ten milliseconds,
    /// a monitor polls ten times a second.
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

    /// A worker's own interval stands over the monitor's. One worker of a
    /// group states one second and the other states nothing: a monitor told
    /// a quarter second polls the two each second.
    #[tokio::test(start_paused = true)]
    async fn a_workers_own_second_stands_over_the_monitors_quarter_second() {
        let (connector, monitor) = polled_every(Duration::from_millis(250), &[Some(1), None]);
        monitor.start_event_loop();
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(connector.calls(), 2);
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert_eq!(connector.calls(), 6);
    }

    /// An engine whose ask is open is asked no second time, at every
    /// interval. The first ask of the host's connector never answers, so
    /// it lasts the poll's deadline: thirty ticks at the least interval,
    /// three at one second. One poll follows it at once and the next comes
    /// one interval later: no poll for every tick the ask was open, one
    /// behind another.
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

    /// An engine that answers is published beside one whose ask is open.
    /// The first ask of the host's connector never answers, so one engine
    /// of two has its fetch open for the poll's deadline. The other is
    /// published at the tick that asked it and asked again at the next,
    /// and the first is asked again once its fetch ended.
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
        // Between the first tick and the second.
        tokio::time::sleep(interval / 2).await;
        assert_eq!(
            (connector.calls(), published(&monitor)),
            (1, 1),
            "the engine that answered, behind the first tick"
        );
        tokio::time::sleep(interval).await;
        assert_eq!(connector.calls(), 2, "the second tick asks it again");
        // Behind the deadline of the open fetch: the third tick asked one
        // engine, the fourth both.
        tokio::time::sleep(LOAD_POLL_DEADLINE - interval).await;
        assert_eq!(
            (connector.calls(), published(&monitor)),
            (5, 2),
            "both engines, behind the open fetch's end"
        );
        monitor.stop().await;
    }

    /// What polling costs at the least interval, for a group of eight
    /// workers and of sixty-four. A tick asks every worker's engine once
    /// and publishes one snapshot: each worker is asked ten times a second,
    /// and the group publishes ten snapshots a second whatever its size.
    #[tokio::test(start_paused = true)]
    async fn a_group_at_the_least_interval_asks_each_worker_ten_times_a_second() {
        for workers in [8, 64] {
            let (connector, monitor) = polled_every(LEAST_POLL_INTERVAL, &vec![None; workers]);
            monitor.start_event_loop();
            // Between the first tick and the second.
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

    /// A routing side that asks the worker at one URL for no load, and reads
    /// no load itself.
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

    /// A worker its host asks for no load is no member of a tick: no poll
    /// goes to it, it has no published report, and no load stream is
    /// wanted for it. The group's other worker is polled as before. Under
    /// polling by need its overload protection asks for no load of its
    /// group.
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

        // Under polling by need a member left out counts for nothing: its
        // overload protection asks for no load of its group. Asked, it does.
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

    /// A gRPC worker whose connect never returns stalls no poll. Its engine
    /// has a missing report for the tick and holds no connection, and an
    /// engine fetched beside it has its report.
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

    /// A connector that does not say in time whether it keeps a source
    /// stalls no poll. Its engine has a missing report for the tick, no
    /// load request goes to the worker in the source's place, and another
    /// engine fetched beside it has its report. The next poll asks again
    /// and takes the source's answer.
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

    /// A registration's one read of an engine's load route asks the host's
    /// connector first, with the engine's address and its runtime. While
    /// the connector may still say, the engine is asked nothing. A
    /// connector that has not said at the poll's deadline keeps no source
    /// for this read: the engine's route is asked once, its answer by rank
    /// is the read's, and the source is never called.
    ///
    /// The read builds under its step's feature, and so does this case.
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

    /// A polled answer's named values stand under the bounds a pushed
    /// record's do, and what left them is counted for the worker. A
    /// `values` key of another shape is the engine's own: its rank is
    /// read, with no list.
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

    /// The rank workers of one engine share its answer. Each one's report
    /// is bound, and what left a rank's list is counted for that rank's
    /// worker alone.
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

    /// A `values` key of another shape fails no native answer: the
    /// engine's route stays the worker's load source.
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

    /// A load answer is read up to a size: one of that size is read, and one
    /// a byte longer is none, whether the answer declares its length or not.
    /// On the native route and on the gauges' route an answer that declares
    /// a length past [`MAX_LOAD_ANSWER_BYTES`] is a failed fetch ahead of
    /// its body.
    #[tokio::test]
    async fn a_load_answer_past_the_size_is_a_failed_fetch() {
        const SIZE: usize = 64;
        // An answer of blanks that declares its length or sends them with
        // none, in two pieces: the size, then the rest. Past the size it
        // withholds what its reader must not wait for: its body where it
        // declares its length, else its end.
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

    /// The load probe of a dp-aware HTTP worker goes to its engine's address:
    /// the `@rank` suffix of the worker's URL is the router's, not a host. The
    /// test checks the address (one probe, the engine's native report read);
    /// which entry of that report is the worker's rank is a separate question.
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
    /// A backend-wide native response only updates the selected virtual rank.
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
    /// Missing native telemetry must not fall back to backend-wide averages.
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
    /// Gateway rollups retain their independent downstream worker identities.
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
        // 503 says the backend is unwell, not that the route is missing.
        // Memoizing it would demote a healthy engine to `/metrics` forever.
        // The gateway route's 404 next to it is a fact, though, and tracking
        // absence per route is what lets the dead one be dropped while the
        // unwell one keeps being asked.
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
    /// Unrelated JSON and malformed load fields cannot suppress metrics fallback.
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
    /// An empty native response stays unavailable while future polls retry it.
    async fn empty_loads_array_keeps_probing() {
        // Our schema, no ranks yet — the endpoint exists, so keep asking.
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
        // A gateway registered as a worker: `/loads` is the only route it
        // has, and it must be tried before the engine one.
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
        // An engine-only stub with the gateway route memoized: the stale
        // memo must be dropped, not treated as "serves neither".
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
        /// One poll of `worker`, its round started at the call: the running
        /// count it reads, 3 by its native route and 7 by its gauges.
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
        // A row an order: what three polls of the worker now at the URL
        // read, and the asks its backend counted on the gateway route and on
        // the engine route. Behind the first of the three the engine route
        // answers one body that does not read: a worker whose memo stands
        // loses that tick alone, and one whose memo was taken loses the
        // route.
        let mut rows = Vec::new();

        // A probe of the worker before, begun ahead of that first poll, ends
        // behind it. The gateway route says nothing once (a 503) and the
        // engine route answers the worker before a 404, so its late probe
        // has a route left to settle.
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

        // A probe of the worker before, its round started ahead of that
        // first poll, begins behind it.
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

        // A round of the worker before and the round of that first poll
        // start in that order, and the round of the worker before begins
        // and ends ahead of that poll: it puts the first file at the URL.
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

        // A round of the worker itself, open across its eviction, ends
        // behind its next round. The engine route answers the open round a
        // 404: the round is polled until that answer is made, and not again
        // before the next round ended.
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

        // The eviction of the worker before comes behind that first poll.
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
        // A gateway fronts many models; the load of the one this worker was
        // registered for is the only load that belongs to it.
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

    /// An omitted virtual rank is evicted; another cached rank and failed polls survive.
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
            // Simulate a previously cached backend-wide snapshot under this URL.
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

    /// An engine can answer, or fail, after its worker left and another
    /// worker took the URL, of another model or of the same. What comes late
    /// says nothing at that URL: the worker that came keeps the row and the
    /// rank counts its own poll wrote.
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
                // The engine holds its first answer until it is let go, gives
                // it with the status `late`, and gives every later one at once.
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

    /// An engine can answer after its worker left with no worker at its URL.
    /// The eviction cleared what the worker had there and the late answer
    /// lays nothing behind it: a worker registered at the URL afterwards is
    /// given no rank until its own poll.
    #[tokio::test]
    async fn an_answer_for_a_worker_that_left_lays_nothing_at_its_url() {
        const LEFT: &str = r#"{"dp_rank_count":2,"loads":[
            {"dp_rank":0,"num_used_tokens":900,"max_total_num_tokens":1000},
            {"dp_rank":1,"num_used_tokens":100,"max_total_num_tokens":1000}]}"#;
        // The engine holds its answer until it is let go.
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

        // The worker leaves and its eviction is said, as at any removal.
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

    /// A worker that comes at the URL of one that left can push its first
    /// record before the removal's eviction is said. The eviction then finds
    /// the report of the worker that came and leaves the sink alone, and a
    /// worker its stream serves is asked by no poll: the counts a poll of
    /// the worker that left laid are not the ones it is given a rank by.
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

        // The worker leaves, the next one registers at its URL and its first
        // record lands; the eviction of the removal is said behind it.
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

    /// Empty polls retract old ranks without discarding concurrent stream records.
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

    /// Two HTTP rank workers of one engine share one read of its native load
    /// route per tick, and each one's published report is its own rank's
    /// entry of the engine's two-rank answer: the shared snapshot, the DP
    /// token cache and the overload verdict read the rank.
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
        // A transport failure noted on each rank worker: the one read's
        // contact must clear it on both.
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

    /// The tick's fallback poll of a worker whose stream went quiet on one
    /// rank refreshes that rank's entry in the pushed report: the report
    /// the next record publishes carries the poll's figure for it, not
    /// the rank's last pushed record.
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

        // One interval later rank 1's record is older than the interval:
        // the tick polls the worker.
        poll_group_once(&monitor, &key, interval, t0 + interval).await;
        assert_eq!(stub.probes.load(Ordering::SeqCst), 1, "one fallback poll");

        // The stream's next record names rank 0 only.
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

    /// The records of one window publish one report per worker, in the
    /// poll's shape: every rank on file in rank order, the `pushed` version,
    /// an RFC 3339 timestamp, the rank count and the last record's sample
    /// instant, built at the publish and not per record; a window with no
    /// record publishes nothing.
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

        // The row was measured after the oldest member of the cached
        // report. A replay just before this row cannot replace it.
        let mut poll = dp_poll(1, &[0], 1000);
        poll.sampled_at = Some(at + Duration::from_millis(50));
        let measured = at + Duration::from_millis(60);
        poll.loads[0].sampled_at = Some(measured);
        poll.loads[0].num_waiting_reqs = 8;
        monitor.reconcile_engine(
            &mut [(Arc::clone(&worker), Some(poll))],
            at + Duration::from_millis(80),
        );
        let replay = PushedRecord {
            age: Duration::from_millis(41),
            ..PushedRecord::requests(0, 0)
        };
        monitor.apply_pushed_load(&worker, 0, &replay, at + Duration::from_millis(100));
        let reports = monitor.pushed_reports.lock();
        let row = &reports[worker.url()].report.loads[0];
        assert_eq!(row.sampled_at, Some(measured));
        assert_eq!(row.num_waiting_reqs, 8);
    }

    /// A record's age is the engine's word. One the one-way margin overflows,
    /// or one older than the clock, keeps its record and reads as sampled at
    /// the receipt. No wire message carries such an age, so the case states
    /// both on a plain record.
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

    /// A record for a rank on file replaces the rank's entry in place: the
    /// figures are the record's, the telemetry it left out stays what the
    /// last record that carried it said, and the report keeps one entry per
    /// rank.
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

    /// What a fallback poll leaves of a worker whose rank 0 pushed a record
    /// after the tick began: the published rows (rank, running requests),
    /// the published rank count and sample instant, the instant of the push,
    /// the overload verdict, the worker's two entries in the rank cache
    /// (`None` when the cache holds nothing of the worker), and the rows the
    /// worker's next pushed record publishes from the report on file.
    struct AfterFallbackPoll {
        rows: Vec<(i32, i32)>,
        rank_count: i32,
        sampled_at: Option<Instant>,
        pushed_at: Instant,
        overloaded: bool,
        cached: Option<(Option<isize>, Option<isize>)>,
        next_rows: Vec<(i32, i32)>,
    }

    /// Two ranks with a pushed record on file, rank 1's aged by the tick so
    /// the worker is polled. Rank 0 pushes a record after the tick's
    /// instant, before the poll's response is read: ten running and eight
    /// waiting, over the worker's threshold. Then the tick's fallback poll
    /// reads `answer`, and rank 1 pushes its next record.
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
        // The tick lies a second back, so the record pushed just after it
        // was sampled before the poll's response is read.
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
        // What an earlier poll left in the rank cache. No record writes
        // there, so the tick's poll is what replaces this entry or takes it
        // away.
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
        // The worker's next record publishes the report on file.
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

    /// A rank that pushed a record after the tick began keeps the stream's
    /// row in what the tick's fallback poll publishes, as the report on file
    /// keeps it: the poll's figure for that rank is the older one. The
    /// overload verdict and the DP-rank token cache read the same rows, and
    /// the report carries the earlier of the two sample instants.
    #[tokio::test]
    async fn a_row_pushed_during_a_fallback_poll_is_in_what_the_poll_publishes() {
        // The poll's answer: rank 0 idle, as it was before its record.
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

    /// The same push where the poll's answer does not name the rank at all.
    /// The stream's row is still that rank's row in everything the poll
    /// writes: it is published at its rank's place under a rank count that
    /// covers it, and the verdict and the rank cache read it. Without it the
    /// worker lost its overload verdict on an answer older than its newest
    /// record. The row stays on file too: the worker's next pushed record
    /// publishes it again.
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

    /// What the worker's next pushed record publishes after a fallback poll
    /// whose answer does not name a rank that pushed nothing since the tick
    /// began: the published rows (rank, running requests), the published
    /// rank count, the overload verdict, and the poll decision after that
    /// record. Before them, the sample instant of the poll's own report and
    /// an instant taken just before the poll. Last, the worker's entries in
    /// the rank cache (rank, token count; `None` when the cache holds
    /// nothing of the worker) right after the poll and after that record.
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

    /// Ranks 0 and 1 with a pushed record on file, both aged by the tick:
    /// rank 0 with ten running and eight waiting, over the worker's
    /// threshold. Each rank of `also_quiet` is on file the same way, three
    /// running. The tick's fallback poll reads `answer`, which has no entry
    /// for this worker's rank 0; then rank 1 alone pushes its next record
    /// and the window publishes.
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
        // What an earlier poll left in the rank cache: a count of its own
        // for every rank on file, none of them a record's.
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

    /// A rank on file that pushed nothing since the tick began and that the
    /// fallback poll's answer omits leaves the file with its receipt, as
    /// after an empty answer. The worker's next pushed record does not
    /// publish the old row again: the report, its count and the overload
    /// verdict read the ranks the engine still names, and the stream serves
    /// the worker again. No rank pushed since the tick began, so the poll's
    /// own report goes out under the poll's instant, not the file's.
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

    /// Neither a backend gauge nor an incomplete listing proves a quiet rank left.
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

    /// A retraction takes the retracted rank's receipt alone. Three ranks
    /// on file, each aged by the tick: the answer omits rank 0 and names
    /// ranks 1 and 2, counting the two it lists as an engine's answer does,
    /// then rank 1 alone pushes its next record. Rank 2 pushed nothing, and
    /// its receipt, kept, holds the worker in the fallback poll. Had the
    /// retraction cleared the worker's receipts, the stream would seem to
    /// serve every rank left, and rank 2's row would stay as the poll left
    /// it.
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

    /// An answer whose entries are annotated with their workers is a
    /// gateway's rollup: it carries token capacity, and its entries are not
    /// this worker's ranks. The rank cache takes none of them: the worker's
    /// entry, an earlier poll's, leaves the cache with the poll. The answer
    /// changes and retracts no rank on file.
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

    /// A poll's row without token capacity is no token count of the rank it
    /// names. The answer feeds the rank cache nothing and takes the earlier
    /// poll's entry away. On file the row is its rank's, beside rows that
    /// carry capacity, and the worker's next record feeds the cache nothing
    /// either.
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

    /// The poll's feed reads its report row by row: beside a row that
    /// carries token capacity, an answer's row without it is no token
    /// count. The row with capacity is an idle rank's: its zero is a count,
    /// and it is fed. The worker's next record writes nothing over the
    /// poll's entry.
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

    /// A pushed record feeds the rank cache nothing, whatever it carries:
    /// the worker's last entry, a poll's, stays. A record's token count
    /// reaches the worker's report, which routing reads, and no cache
    /// entry: the cache's one reader picks a rank of a worker that has no
    /// stream.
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

        // A core-only record, then one that carries a token count and its
        // capacity for a rank the entry names.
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

    /// Scoring keeps recent work through failures until expiry, an answer or departure.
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
        // A runtime with no gauge table: the native route is its one load
        // read, so an answer of 500 fails the fetch.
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
        // The running requests and the sample instant of the worker's
        // report: by the snapshot's own read, and by the read that reaches
        // a kept report.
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
        let _ = monitor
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

        // Non-vLLM grouped worker uses discovered `dp_size` until all 4 ranks push.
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

        // Multi-frontend vLLM ignores cluster-wide `dp_size` so 2-of-4 frontends report complete,
        // including when records stamp `dp_rank_count = Some(2)` on global ranks `[2, 3]`.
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

        // Verified `zmq_engine_group(4)` survives short 1-row poll; absolute-token short poll is floored.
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

        // Aggregated ratio-only HTTP `/metrics` scrape stays 1/1 complete despite `dp_size=4`.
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

        // Matrix: {poll-first, push-first} x {full 4/4, partial 1/4, empty 0/4} preserves width 4.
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

        // Partial 1/4 vLLM fallback via `reconcile_engine` stays incomplete and keeps 4 pushed rows.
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

        // Empty 0/4 poll survives scoping and retains pushed receipts & rows.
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

        // Profiled (`max_tokens=1000`) complete polls shrink learned width (active & pre-push),
        // while incomplete polls preserve it.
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

        // Zero-capacity gRPC replies (`max_tokens=0`, e.g. unprofiled or older-servicer partial
        // 1/1) must NOT shrink an established 4-rank width, retract pushed ranks, or emit 1/1.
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

        // Partial 1-of-4 zero-capacity gRPC on declared-4 SGLang is floored and retains rank 0.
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

        // Single-row pushed width survives an incomplete zero-capacity 1/1 fallback
        // poll, while a complete profiled poll clears or drops superseded widths.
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

        // Merging a zero-capacity `[0, 1]` poll with an unpublished `Some(0)`
        // placeholder rank 3 produces `[0, 1, 3]` and must floor to `3/4`
        // (`!lists_every_rank()`) using the outgoing report's row count.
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

        // A verified zero-capacity `[0, 1]` poll superseding a `Some(0)` placeholder
        // clears the placeholder flag so the verified `2/2` poll stays verified `2/2`.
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

        // A flushed placeholder rank 3 omitted from a verified remap
        // must not invalidate an outgoing verified zero-capacity `[0, 1]` poll.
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

        // A complete-by-capacity but unverified poll (e.g. Rust servicer GetLoads
        // while rank 1 is still zero-filled) must not clear rank 1's placeholder flag.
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

        // An unverified zero-capacity `1/1` poll for rank 0 while rank 1 is
        // retained on file must floor to the distinct union width (`1/2`).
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

        // Mixed-snapshot unverified poll: rank 0 stays unreported (idle) while
        // rank 1 reports real running requests. The poll itself stays unverified
        // partial (`2/3`), rank 1's placeholder flag clears, and a subsequent
        // `Some(2)` push from rank 0 publishes complete `2/2`.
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
    }

    /// A verified poll establishes membership even if a push updates one reading.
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

    /// Unprofiled fallback polls cannot prove that a previously seen rank left.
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

    /// A reported idle rank can carry explicit zero gauges on a legacy wire.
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

    /// An older servicer cannot distinguish a zero-filled row from a real idle rank.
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

    /// The same number of rows may name different ranks on consecutive polls.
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
            let mut engine = [(w, Some(dp_poll(2, &[1, 2], 0)))];
            mon.reconcile_engine(&mut engine, at + Duration::from_secs(1));
        });
        for (rank, value) in [(2, " 7"), (3, " -1")] {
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

    /// An attested membership replaces a speculative union without KV capacity.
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
        // The verified set also replaces the old IDs for later fallback polls.
        let mut fallback = dp_poll(2, &[0, 1], 0);
        fallback.dp_rank_count_unverified = true;
        for row in &mut fallback.loads {
            row.num_running_reqs = 1;
        }
        let mut engine = [(Arc::clone(&w), Some(fallback))];
        mon.reconcile_engine(&mut engine, at + Duration::from_secs(3));
        assert_eq!(shape(engine[0].1.as_ref().unwrap()), (2, 2, true));
        // Neither old rank can reappear when the new frontend begins pushing.
        let idle = PushedRecord::requests(0, 0);
        let snap = push_snap(&mon, &w, &[0], &idle, at + Duration::from_secs(4));
        assert_eq!(shape(&snap), (1, 2, false));
        let snap = push_snap(&mon, &w, &[1], &idle, at + Duration::from_secs(5));
        assert_eq!(shape(&snap), (2, 2, true));
    }

    /// A cold rank may have no push receipt when its first poll arrives.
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

        // Default sink: empty 0/2 poll clears veto and excludes stale pre-poll rank 0 until refresh.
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
        assert_eq!(
            shape(&push_snap(
                &mon,
                &w,
                &[1],
                &idle,
                t0 + Duration::from_secs(2)
            )),
            (2, 2, true)
        );
        assert!(
            !w.is_overloaded(),
            "idle sibling must not resurrect stale pre-poll veto"
        );
        mon.apply_pushed_load(&w, 0, &hot, t0 + Duration::from_secs(3));
        assert!(w.is_overloaded(), "fresh rank 0 restores veto");

        // Concurrent push during an empty 0/2 poll (`received_at > polled_at`) stays unexcluded.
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

        // `OverloadWriter` host writes no verdict on empty polls so omitted rank 0 stays active.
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
}

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_overload_rows;

#[cfg(test)]
#[expect(clippy::print_stdout, reason = "a recorder says where its sheet went")]
mod classic_minimum_tokens_rows;
