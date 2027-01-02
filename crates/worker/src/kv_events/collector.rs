//! The lifecycle of the workers' KV event subscriptions: one task a slot,
//! started by an add and ended by a removal, each under the slot lock. What
//! an events subscription feeds is the host's ([`KvEventHost`]).
//! Ranked gRPC workers share an engine slot; direct-ZMQ workers use their URL.
//! - Carrier and roster hold only non-refused registry-held members.
//! - Non-carrier leaves keep an `Events` stream (`Events` ones clear off-path); others stop it.
//! - Freeing a slot starts its members' stream; ended tasks restart on join.

use std::sync::{
    atomic::{fence, AtomicBool, AtomicU64, Ordering},
    Arc, OnceLock, Weak,
};

use arc_swap::ArcSwap;
use futures::FutureExt as _;
use tokio::{
    runtime::Handle,
    sync::{broadcast, oneshot, watch, Mutex},
    task::JoinHandle,
};
use tracing::{debug, error, info};

use super::{
    port::KvEventSink,
    roster::EngineRoster,
    slots::{DrainedActive, DrainedMember, JoinGens, Member, MemberConn, Slots},
    subscription::{Backoff, KvEventFeed, PushedLoadSink, Rounds, SubscriptionKind},
};
use crate::{
    common_proto::KvEventBatch,
    connection::transport::TransportProfile,
    health::liveness,
    identity::{basic::Worker, endpoint::Endpoint},
    metrics::writers::Metrics,
    registry::{Generation, WorkerRegistry},
    runtime::WorkerRuntime,
    UNKNOWN_MODEL_ID,
};

/// Outcome of [`KvEventHost::open_stream`].
pub enum KvEventOpen<S: KvEventSink> {
    Feed(KvEventFeed<S>),
    /// Current worker that the sink has no place for: run a loads-only
    /// stream, and ask for it again as places of its model free.
    LoadsOnly,
    /// Start no stream for this registration, stepping down to other slot members if any remain.
    Skip,
}

/// Outcome of [`KvEventHost::enroll_member_checked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberEnroll {
    /// Attached cleanly, or queued on a pending open (dropped if carrier open fails; re-enroll on reopen).
    Attached,
    /// Attached, but earlier batches for this rank already passed: restart to resync.
    Resync,
    /// Refused because the model's index is at worker capacity: retry when a place frees.
    Full,
    /// Not attached (no open shared engine row, or missing/invalid DP rank): do not retry on freed places.
    Unavailable,
}

/// What the collector asks of the side its events subscriptions feed.
pub trait KvEventHost: Send + Sync + 'static {
    /// The sink a worker's events subscription feeds.
    type Sink: KvEventSink<Batch = KvEventBatch> + 'static;
    /// What an add hands the task it starts.
    type Ticket: Send + 'static;

    /// An events subscription of `model` is added for `worker`, reopened
    /// after a relay failure once the task has called `removed` on the old
    /// feed, or asked for again behind a `LoadsOnly` answer.
    ///
    /// Called under the slot lock, which orders it against
    /// [`model_left`](Self::model_left): it must not wait, and it must not
    /// call the collector.
    fn enroll(&self, worker: &Arc<dyn Worker>, model: &str) -> Self::Ticket;

    /// Opens the worker's place in the sink ahead of its first round and behind
    /// each later [`Self::enroll`] (reopen or retry), unless stopped or dropped.
    /// Through the default [`Self::open_stream`], `None` marks this registration
    /// refused and restarts the slot for remaining members, or leaves it taken
    /// until removal or re-registration.
    fn open(
        &self,
        ticket: Self::Ticket,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> Option<KvEventFeed<Self::Sink>>;

    /// Opens the worker's place in the sink like [`Self::open`], but can answer
    /// [`KvEventOpen::LoadsOnly`] as well as [`KvEventOpen::Skip`].
    fn open_stream(
        &self,
        ticket: Self::Ticket,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> KvEventOpen<Self::Sink> {
        self.open(ticket, worker, model)
            .map_or(KvEventOpen::Skip, KvEventOpen::Feed)
    }

    /// Called under the slot lock: must not do I/O or call the collector. Returns `true` when the
    /// host needs the engine stream restarted to resync.
    fn enroll_member(&self, _engine: &str, _worker: &Arc<dyn Worker>, _model: &str) -> bool {
        false
    }

    /// Like [`Self::enroll_member`], also reporting [`MemberEnroll::Full`] and
    /// [`MemberEnroll::Unavailable`]. Default calls `enroll_member`; override this if delegating back.
    fn enroll_member_checked(
        &self,
        engine: &str,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> MemberEnroll {
        if self.enroll_member(engine, worker, model) {
            MemberEnroll::Resync
        } else {
            MemberEnroll::Attached
        }
    }

    /// Drains member URLs refused for capacity when `engine`'s carrier opened; a failed carrier
    /// open drops queued members so the caller must re-enroll them after reopen. Called under the
    /// slot lock while the opener still holds the slot: it must not wait or call the collector,
    /// and undrained refusals must clear when the feed is removed.
    fn take_refused_members(&self, _engine: &str) -> Vec<String> {
        Vec::new()
    }

    /// Runs on the blocking pool under the sink removal concurrency bound.
    fn remove_member(&self, _engine: &str, _worker_url: &str) {}

    /// Like [`Self::remove_member`], returning freed index worker IDs. Default calls `remove_member`
    /// and returns `0`; hosts freeing IDs must override this, and must not delegate back without doing so.
    fn remove_member_count(&self, engine: &str, worker_url: &str) -> usize {
        self.remove_member(engine, worker_url);
        0
    }
    /// Called under the slot lock by whoever frees the last slot of the model: it must not wait or
    /// call the collector. Neither a stop nor a dropped collector calls it.
    fn model_left(&self, _model: &str) {}
}

/// The lifecycle of the workers' KV event subscriptions: one task a slot,
/// started by an add and ended by a removal, each under the slot lock. What
/// an events subscription feeds is the host's.
pub struct KvEventCollector<H: KvEventHost> {
    host: Arc<H>,
    /// The subscription slots by [`Self::slot_key`]: the live subscription, or
    /// the reservation a removal leaves until the old task has cleaned up.
    /// A slot holds its members too, the worker objects its stream is for.
    /// One mutex over the map, so a slot is read and replaced on one turn;
    /// tasks hold a `Weak` reference so dropping the collector drops the map
    /// and closes their shutdown channels even if `Drop::try_lock` contends.
    worker_handles: Arc<Mutex<Slots<Slot>>>,
    /// Shared with [`Slots::join_gens`] so `arm_retire` can snapshot a handle's generation before
    /// awaiting `worker_handles`; mutated only under `worker_handles`.
    join_gens: Arc<parking_lot::Mutex<JoinGens>>,
    /// Where the load records on the event streams go (`KvEventBatch.load`):
    /// the load monitor, which treats them as polls. Weak: the two are
    /// peers in their host, neither owns the other.
    load_sink: Arc<OnceLock<Weak<dyn PushedLoadSink>>>,
    /// The registry whose object under a URL an add starts a stream for:
    /// `on_worker_added` reads it under the slot lock. Weak like the load
    /// sink, a peer in the host. Unset in a collector built alone (the
    /// tests), which holds every object.
    worker_registry: Arc<OnceLock<Weak<dyn WorkerLookup>>>,
    /// Set by [`Self::stop`] under the slot lock and never cleared: a stopped
    /// collector starts no subscription. `Drop` sets it and fences before
    /// `try_lock`, and a task fences and reads it behind its enroll turn, so a
    /// task holding the lock at that try reads it set and opens no stream.
    stopped: Arc<AtomicBool>,
    avail_lock: Arc<parking_lot::Mutex<()>>,
    /// Fast-path gate so `retry_waiting_turn` skips slot locks when no member awaits capacity.
    has_waiting: Arc<AtomicBool>,
    /// Says each place the sink has let go: its model, and a mark. A task
    /// whose open the host answered `LoadsOnly` listens, and the one that
    /// sets the mark of a place of its model asks the host again.
    freed_places: broadcast::Sender<(Arc<str>, Arc<AtomicBool>)>,
    /// Captured runtime handle so contended `Drop` cleanup outside an entered runtime can spawn.
    runtime: OnceLock<Handle>,
    #[cfg(test)]
    after_done_open: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    #[cfg(test)]
    before_roster_store: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    #[cfg(test)]
    before_roster_count: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    #[cfg(test)]
    before_lift_turn: LiftGate,
    #[cfg(test)]
    deferred_retires: Arc<watch::Sender<usize>>,
    #[cfg(test)]
    deferred_retires_queued: AtomicU64,
}

#[cfg(test)]
type LiftGate = Arc<parking_lot::Mutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>>;

/// The freed places a listener may fall behind before it is told only that
/// it lagged: it then asks the host again whatever the places were.
const FREED_PLACES_KEPT: usize = 64;
type FreedRx = broadcast::Receiver<(Arc<str>, Arc<AtomicBool>)>;

/// The registry as the collector holds it: it asks one thing of it, the
/// worker registered under a URL. Such a holder reads no generation, so it
/// names no value of the registry's host.
trait WorkerLookup: Send + Sync {
    fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>>;
}

impl<G: Generation> WorkerLookup for WorkerRegistry<G> {
    fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
        Self::get_by_url(self, url)
    }
}

enum Slot {
    Active(WorkerSubscription),
    /// A sink may hand a URL its existing place until the old task's cleanup releases it, so a
    /// subscription opened now would lose its blocks to that cleanup.
    Removing(Reservation),
}

impl Slot {
    /// Whether this slot holds a started, non-ended active task whose stream may still push
    /// records (never-started, ended, and `Removing` slots return `false`).
    fn is_live_active(&self) -> bool {
        let Self::Active(sub) = self else {
            return false;
        };
        !sub.ended && sub.started.load(Ordering::SeqCst) && sub.roster.strong_count() > 0
    }
}

struct PendingRetire {
    worker: Weak<dyn Worker>,
    url: String,
    done: Arc<AtomicBool>,
    cancel: Arc<AtomicBool>,
    join_gen: u64,
    load_seq: u64,
}

/// The task lifts it itself, since the registry's removal runs under a timeout and a reservation
/// only the remover could lift would block every later add of the URL.
struct Reservation {
    id: u64,
    done: watch::Receiver<()>,
    model_id: String,
    kind: SubscriptionKind,
    /// Shared runtime whose KV subscription flags clear when this slot retires.
    runtime: Option<Weak<WorkerRuntime>>,
    /// The URL of the worker that carried the stream.
    worker_url: String,
    unavailable: metrics::Gauge,
    /// Non-carrier `Events` members that left while this removal ran.
    departing: Vec<(String, Member)>,
    /// Workers whose no-stream reconciliation completes when this removal ends.
    retiring: Vec<PendingRetire>,
    /// Previous `Events` roster retained until `removed_count` finishes and lifts this reservation.
    _retained: Option<Arc<EngineRoster>>,
    /// Restart joiner kept out of the old roster; retained strongly through sink purge.
    pending_upgrade: Option<Arc<dyn Worker>>,
    /// Members and their `load_record_seq` saved at drain so later cleanup still retires
    /// inherited stalls of unconnected memberships without clearing newer deliveries.
    drained_members: Vec<DrainedMember>,
}

/// Tracks the state of a slot's live subscription.
struct WorkerSubscription {
    id: u64,
    handle: JoinHandle<()>,
    model_id: String,
    kind: SubscriptionKind,
    /// The URL of the worker that carried the stream.
    worker_url: String,
    /// The workers the stream's records reach: gone once the stream is over.
    roster: Weak<ArcSwap<EngineRoster>>,
    /// Shared runtime whose KV subscription flags clear when this slot retires.
    runtime: Option<Weak<WorkerRuntime>>,
    /// Signals the subscription task to shut down gracefully. On exit the
    /// task tells the sink the worker left, and the sink drops what it
    /// holds of the worker.
    shutdown_tx: oneshot::Sender<()>,
    done: watch::Receiver<()>,
    /// Pre-captured at spawn so off-path reaping never recreates a forgotten series.
    join_error: metrics::Counter,
    unavailable: metrics::Gauge,
    /// Set with `SeqCst` when the task starts its open turn, pairing with `stopped` in `stop`/`Drop`.
    started: Arc<AtomicBool>,
    /// Live members, `load_record_seq`, and per-membership `connected` flags when `stop`/`Drop`
    /// drained this slot as `Active`.
    drained_members: Arc<OnceLock<Vec<DrainedMember>>>,
    /// Set under the slot lock, where a removal's first turn reads it.
    ended: bool,
    /// Waiting for index capacity with no live loads fallback stream.
    streamless: bool,
}

#[cfg(test)]
impl WorkerSubscription {
    fn mark_connected(&self) {
        if let Some(roster) = self.roster.upgrade() {
            roster.load().mark_connected();
        }
    }
}

/// Ids for [`WorkerSubscription`]s, unique within the process.
static NEXT_SUBSCRIPTION_ID: AtomicU64 = AtomicU64::new(1);

/// What [`KvEventCollector::spawn_slot_task`] reads of the collector.
struct Start<'a, H: KvEventHost> {
    slots: &'a Arc<Mutex<Slots<Slot>>>,
    host: &'a Arc<H>,
    load_sink: &'a Arc<OnceLock<Weak<dyn PushedLoadSink>>>,
    registry: &'a Arc<OnceLock<Weak<dyn WorkerLookup>>>,
    freed_places: &'a broadcast::Sender<(Arc<str>, Arc<AtomicBool>)>,
    stopped: &'a Arc<AtomicBool>,
    avail_lock: &'a Arc<parking_lot::Mutex<()>>,
    has_waiting: &'a Arc<AtomicBool>,
    #[cfg(test)]
    before_lift_turn: &'a LiftGate,
}

enum Settled {
    Done,
    /// The stream taken out of the slot: it is told to stop and awaited.
    Stop(WorkerSubscription),
    /// A stream of the slot is ending: the channel closes at its end.
    Leaving(watch::Receiver<()>),
}

type LoadSinkSlot = OnceLock<Weak<dyn PushedLoadSink>>;
type RetireTarget = (Arc<dyn Worker>, Option<u64>, Option<u64>);

fn notify_stream_retired(
    load_sink: &LoadSinkSlot,
    worker: &Arc<dyn Worker>,
    expected_seq: Option<u64>,
) {
    if let Some(sink) = load_sink.get().and_then(Weak::upgrade) {
        let call = std::panic::AssertUnwindSafe(|| sink.stream_retired_if(worker, expected_seq));
        if let Err(p) = std::panic::catch_unwind(call) {
            let msg = p
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| p.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("(non-string panic)");
            let u = Endpoint::redacted_str(worker.url());
            error!(worker_url = %u, panic.message = %msg, "Pushed load sink panicked in stream_retired");
        }
    }
}

fn worker_load_seq(worker: &Arc<dyn Worker>) -> u64 {
    worker.runtime_state().map_or(0, |s| s.load_record_seq())
}

fn snapshot_load_seqs(members: Vec<MemberConn>) -> Vec<DrainedMember> {
    members
        .into_iter()
        .map(|(worker, connected)| {
            let seq = worker_load_seq(&worker);
            (worker, seq, connected)
        })
        .collect()
}

fn retire_worker_if_unjoined(
    handles: &Slots<Slot>,
    registry: &OnceLock<Weak<dyn WorkerLookup>>,
    worker: &Arc<dyn Worker>,
    expected_gen: Option<u64>,
    expected_load_seq: Option<u64>,
    detached_sink: Option<&LoadSinkSlot>,
) {
    let held = registry.get().is_none_or(|reg| {
        reg.upgrade()
            .and_then(|reg| reg.get_by_url(worker.url()))
            .is_some_and(|w| std::ptr::addr_eq(Arc::as_ptr(&w), Arc::as_ptr(worker)))
    });
    let joined = handles
        .key_of(worker.url())
        .is_some_and(|key| handles.holds(key, worker));
    if held
        && !joined
        && !handles.is_draining(worker)
        && !handles.is_connected_drained(worker)
        && expected_gen.is_none_or(|g| handles.join_gen(worker) == g)
    {
        #[cfg(test)]
        if let Some(hook) = handles.before_retire_stall.lock().take() {
            hook();
        }
        if liveness::retire_engine_stall_if(
            worker,
            expected_load_seq,
            detached_sink.is_some(),
            "load stream not started",
        ) {
            handles.clear_retrying_gen(worker);
            if let Some(load_sink) = detached_sink {
                notify_stream_retired(load_sink, worker, expected_load_seq);
            }
        }
    }
}

fn retire_drained_unjoined(
    handles: &Slots<Slot>,
    registry: &OnceLock<Weak<dyn WorkerLookup>>,
    members: &[DrainedMember],
) {
    for (worker, load_seq, connected) in members {
        if !connected.load(Ordering::SeqCst) {
            retire_worker_if_unjoined(handles, registry, worker, None, Some(*load_seq), None);
        }
    }
}

struct RetireOnDrop<'a, H: KvEventHost> {
    collector: &'a KvEventCollector<H>,
    runtime: Option<Handle>,
    worker: Option<&'a Arc<dyn Worker>>,
    join_gen: Option<u64>,
    load_seq: Option<u64>,
    detached: bool,
}
struct PreTurn<'a, H: KvEventHost, F: FnMut(&Arc<dyn Worker>) -> Option<SubscriptionKind>>(
    Option<(RetireOnDrop<'a, H>, &'a Arc<dyn Worker>)>,
    F,
);
impl<H: KvEventHost, F: FnMut(&Arc<dyn Worker>) -> Option<SubscriptionKind>> Drop
    for PreTurn<'_, H, F>
{
    fn drop(&mut self) {
        if let Some((mut r, w)) = self.0.take() {
            let none = (self.1)(w).is_none_or(|k| !KvEventCollector::<H>::supports_kind(w, k));
            if none || r.detached {
                (r.worker, r.detached, r.load_seq) = (Some(w), none, r.load_seq.filter(|_| none));
            }
        }
    }
}

impl<H: KvEventHost> Drop for RetireOnDrop<'_, H> {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            if let Ok(handles) = self.collector.worker_handles.try_lock() {
                retire_worker_if_unjoined(
                    &handles,
                    &self.collector.worker_registry,
                    worker,
                    self.join_gen,
                    self.load_seq,
                    self.detached.then_some(self.collector.load_sink.as_ref()),
                );
                return;
            }
            self.collector.defer_retire_targets(
                self.runtime.as_ref(),
                vec![(Arc::clone(worker), self.join_gen, self.load_seq)],
                self.detached,
            );
        }
    }
}

impl<H: KvEventHost> KvEventCollector<H> {
    /// A collector with no subscription, for the host given.
    pub fn new(host: Arc<H>) -> Self {
        let runtime = Handle::try_current()
            .ok()
            .map(OnceLock::from)
            .unwrap_or_default();
        let slots = Slots::default();
        let join_gens = Arc::clone(&slots.join_gens);
        Self {
            host,
            worker_handles: Arc::new(Mutex::new(slots)),
            join_gens,
            load_sink: Arc::new(OnceLock::new()),
            worker_registry: Arc::new(OnceLock::new()),
            stopped: Arc::default(),
            avail_lock: Arc::default(),
            has_waiting: Arc::default(),
            freed_places: broadcast::channel(FREED_PLACES_KEPT).0,
            runtime,
            #[cfg(test)]
            after_done_open: parking_lot::Mutex::new(None),
            #[cfg(test)]
            before_roster_store: parking_lot::Mutex::new(None),
            #[cfg(test)]
            before_roster_count: parking_lot::Mutex::new(None),
            #[cfg(test)]
            before_lift_turn: Arc::default(),
            #[cfg(test)]
            deferred_retires: Arc::new(watch::channel(0usize).0),
            #[cfg(test)]
            deferred_retires_queued: AtomicU64::new(0),
        }
    }

    fn arm_retire<'a>(
        &'a self,
        worker: &'a Arc<dyn Worker>,
        retire_on_drop: bool,
    ) -> RetireOnDrop<'a, H> {
        let runtime = Handle::try_current().ok();
        if let Some(handle) = &runtime {
            let _ = self.runtime.set(handle.clone());
        }
        RetireOnDrop {
            collector: self,
            runtime: runtime.or_else(|| self.runtime.get().cloned()),
            worker: retire_on_drop.then_some(worker),
            join_gen: Some(self.join_gens.lock().get(worker)),
            load_seq: None,
            detached: false,
        }
    }

    fn defer_retire_targets(
        &self,
        runtime: Option<&Handle>,
        targets: Vec<RetireTarget>,
        detached: bool,
    ) {
        if targets.is_empty() {
            return;
        }
        if let Some(handle) = Handle::try_current()
            .ok()
            .or_else(|| runtime.or_else(|| self.runtime.get()).cloned())
        {
            let (slots, registry) = (
                Arc::clone(&self.worker_handles),
                Arc::clone(&self.worker_registry),
            );
            let detached_sink = detached.then(|| Arc::clone(&self.load_sink));
            #[cfg(test)]
            self.deferred_retires_queued.fetch_add(1, Ordering::Relaxed);
            #[cfg(test)]
            let done = Arc::clone(&self.deferred_retires);
            handle.spawn(async move {
                let handles = slots.lock().await;
                let sink = detached_sink.as_deref();
                for (worker, join_gen, load_seq) in &targets {
                    retire_worker_if_unjoined(
                        &handles, &registry, worker, *join_gen, *load_seq, sink,
                    );
                }
                drop(handles);
                #[cfg(test)]
                done.send_modify(|n| *n += 1);
            });
        }
    }

    fn start(&self) -> Start<'_, H> {
        Start {
            slots: &self.worker_handles,
            host: &self.host,
            load_sink: &self.load_sink,
            registry: &self.worker_registry,
            freed_places: &self.freed_places,
            stopped: &self.stopped,
            avail_lock: &self.avail_lock,
            has_waiting: &self.has_waiting,
            #[cfg(test)]
            before_lift_turn: &self.before_lift_turn,
        }
    }

    /// The slot a worker's stream is filed under: its engine's address for
    /// gRPC workers (sharing one stream across ranks), or its own URL for ZMQ.
    fn slot_key(worker: &Arc<dyn Worker>) -> &str {
        if TransportProfile::of(*worker.connection_mode()).shares_kv_slot_across_ranks() {
            worker.base_url()
        } else {
            worker.url()
        }
    }

    /// Route the load records on every worker's event stream to `sink`
    /// (once; a later call is ignored): the worker monitor, or a sink of
    /// the host's own. The collector holds it weakly, and the caller keeps
    /// it alive ([`PushedLoadSink`]).
    pub fn set_load_sink<S: PushedLoadSink + 'static>(&self, sink: &Arc<S>) {
        let sink: Weak<S> = Arc::downgrade(sink);
        let _ = self.load_sink.set(sink);
    }

    /// Makes [`Self::on_worker_added`] check `registry` before it stops or starts a stream, so a
    /// worker no longer registered under its URL gets none; a later call is ignored.
    pub fn set_worker_registry<G: Generation>(&self, registry: &Arc<WorkerRegistry<G>>) {
        let registry = Arc::downgrade(registry);
        let _ = self.worker_registry.set(registry);
    }

    fn still_held(start: &Start<'_, H>, worker: &Arc<dyn Worker>) -> bool {
        Self::held_in(start.registry, worker)
    }

    fn held_in(registry: &OnceLock<Weak<dyn WorkerLookup>>, worker: &Arc<dyn Worker>) -> bool {
        let Some(registry) = registry.get().and_then(Weak::upgrade) else {
            return true;
        };
        registry
            .get_by_url(worker.url())
            .is_some_and(|held| std::ptr::addr_eq(Arc::as_ptr(&held), Arc::as_ptr(worker)))
    }

    fn held_under(&self, url: &str) -> Option<Arc<dyn Worker>> {
        self.worker_registry
            .get()
            .and_then(Weak::upgrade)?
            .get_by_url(url)
    }

    /// Start a worker's stream: its KV events into the host's sink
    /// (`Events`), or its load records alone (`Loads`), on a background task
    /// that subscribes over server-streaming gRPC. Either way the records on
    /// the stream reach the load sink. A second call for the object already
    /// streaming is a no-op. A call with another object under an active URL
    /// restarts the stream for it: a re-registration replaced the worker in
    /// place (an upsert of a changed spec, a replacement by id, a label
    /// refresh; the host calls this at each, for the object the registry
    /// holds), and the records on the stream must reach that object, since
    /// the load snapshot fences the pushed loads of any other object out and
    /// its receipts suppress the poll of the URL. The restart waits for the
    /// old task to end; a caller whose timeout drops this call in that wait
    /// leaves the removal to the old task's own exit path and the URL
    /// without a stream until the next add, the worker's next registration
    /// or label refresh.
    ///
    /// The add reads the registry it was given (`set_worker_registry`)
    /// under the slot lock on every turn, before it stops a stream for
    /// another object and before it inserts the new one, so a worker the
    /// registry no longer holds (removed, or replaced again while the add
    /// waited for an old task to end) gets no stream, and a stream another
    /// object has under the URL is left to it. The registry's removal
    /// changes the registry before it reaches this lock: a read here sees
    /// the removal, or the removal finds the slot this add inserts. A
    /// collector without a registry holds every object. A stopped
    /// collector starts nothing: the add reads that on the same turns.
    pub async fn on_worker_added(&self, worker: &Arc<dyn Worker>, kind: SubscriptionKind) {
        self.add_worker(worker, kind, true).await;
    }

    /// Like [`Self::on_worker_added`], for retryable callers that retire stalls on terminal end.
    pub async fn on_worker_added_retrying(&self, worker: &Arc<dyn Worker>, kind: SubscriptionKind) {
        self.add_worker(worker, kind, false).await;
    }

    async fn add_worker(
        &self,
        worker: &Arc<dyn Worker>,
        kind: SubscriptionKind,
        retire_on_drop: bool,
    ) {
        if !Self::supports_kind(worker, kind) {
            debug!(worker_url = %Endpoint::redacted_str(worker.url()), mode = %worker.connection_mode(), "non-gRPC worker, skipping KV event subscription");
            return;
        }
        self.apply_worker_stream(worker, false, retire_on_drop, |_| Some(kind))
            .await;
    }

    /// Reconciles `worker`'s stream against `desired(worker)`, restarting or ending active streams
    /// on kind changes. `desired` runs under the slot lock on each turn without waiting or calling
    /// the collector. Unlike [`Self::on_worker_added`], unsupported kinds count as `None`; `None`
    /// ends any stream, clears push/stall markers, and calls `stream_retired`. On drop before the
    /// first turn, `desired` runs unlocked: streamless forgets pushes and calls sink; else as added.
    pub async fn reconcile_worker(
        &self,
        worker: &Arc<dyn Worker>,
        desired: impl FnMut(&Arc<dyn Worker>) -> Option<SubscriptionKind>,
    ) {
        self.apply_worker_stream(worker, true, true, desired).await;
    }

    /// Like [`Self::reconcile_worker`], for retryable callers; only pre-turn streamless drops retire.
    pub async fn reconcile_worker_retrying(
        &self,
        worker: &Arc<dyn Worker>,
        desired: impl FnMut(&Arc<dyn Worker>) -> Option<SubscriptionKind>,
    ) {
        self.apply_worker_stream(worker, true, false, desired).await;
    }

    /// Restarts an active or ended `kind` subscription held by `worker`, or reconciles `worker` to
    /// `kind` if absent or filed under another kind or slot. The slot's task is shared by every
    /// rank of the engine, so restarting any member replaces the stream (and any `Events` index)
    /// for all ranks while keeping `worker` in its slot; a dropped call still respawns unless
    /// [`Self::reconcile_worker`] to `None` or [`Self::on_worker_removed`] intervenes.
    pub async fn restart_worker_stream(&self, worker: &Arc<dyn Worker>, kind: SubscriptionKind) {
        if !Self::supports_kind(worker, kind) {
            debug!(worker_url = %Endpoint::redacted_str(worker.url()), mode = %worker.connection_mode(), "non-gRPC worker, skipping KV event subscription");
            return;
        }
        let url = worker.url().to_string();
        let slot_key = Self::slot_key(worker);
        let (key, settled) = loop {
            let mut handles = self.worker_handles.lock().await;
            let start = self.start();
            if self.stopped.load(Ordering::Relaxed) || !Self::still_held(&start, worker) {
                return;
            }
            if let Some(mut done) = Self::take_live_leaving(&mut handles, &url) {
                drop(handles);
                let _ = done.changed().await;
                continue;
            }
            if handles.key_of(&url) == Some(slot_key)
                && handles.member_kind(slot_key, worker) == Some(kind)
            {
                handles.clear_refused(slot_key, &url);
                let settled = Self::settle(&mut handles, &start, slot_key, None);
                break (slot_key.to_owned(), settled);
            }
            drop(handles);
            self.reconcile_worker(worker, |_| Some(kind)).await;
            return;
        };
        if let Settled::Stop(sub) = &settled {
            if kind == SubscriptionKind::Events {
                info!(worker_url = %Endpoint::redacted_str(&url), slot_kind = ?sub.kind, "Restarting KV event subscription for a fresh snapshot");
            } else {
                info!(worker_url = %Endpoint::redacted_str(&url), ?kind, slot_kind = ?sub.kind, "Restarting KV event subscription");
            }
        }
        self.finish_removal(&key, settled).await;
    }

    fn take_live_leaving(handles: &mut Slots<Slot>, url: &str) -> Option<watch::Receiver<()>> {
        let (_, done) = handles.leaving.get(url)?;
        if done.has_changed().is_ok() {
            return Some(done.clone());
        }
        handles.leaving.remove(url);
        None
    }

    /// Worker URLs currently filed in any subscription slot.
    pub async fn subscribed_urls(&self) -> Vec<String> {
        self.worker_handles.lock().await.urls()
    }

    fn supports_kind(worker: &Arc<dyn Worker>, kind: SubscriptionKind) -> bool {
        let profile = TransportProfile::of(*worker.connection_mode());
        match kind {
            SubscriptionKind::Events => profile.supports_kv_events(),
            SubscriptionKind::Loads => profile.supports_pushed_loads(),
        }
    }

    async fn apply_worker_stream(
        &self,
        worker: &Arc<dyn Worker>,
        reconcile_kind: bool,
        retire_on_drop: bool,
        desired: impl FnMut(&Arc<dyn Worker>) -> Option<SubscriptionKind>,
    ) {
        let url = worker.url().to_string();
        let model_id = Self::normalize_model_id(worker.model_id());
        let mut retired = None::<Arc<AtomicBool>>;

        let arm = retire_on_drop;
        let mut retire_on_drop = self.arm_retire(worker, !reconcile_kind && arm);
        let mut r = self.arm_retire(worker, false);
        (r.join_gen, r.detached, r.load_seq) =
            (retire_on_drop.join_gen, arm, Some(worker_load_seq(worker)));
        let mut probe = PreTurn(reconcile_kind.then_some((r, worker)), desired);
        loop {
            let mut handles = self.worker_handles.lock().await;
            // Under the slot lock, on every turn: a stopped collector starts
            // nothing, so no task begins behind the stop that would have
            // ended it.
            if self.stopped.load(Ordering::Relaxed) {
                debug!(worker_url = %Endpoint::redacted_str(&url), "no KV event stream from a stopped collector");
                probe.0 = None;
                retire_on_drop.worker = None;
                retire_worker_if_unjoined(
                    &handles,
                    &self.worker_registry,
                    worker,
                    retire_on_drop.join_gen,
                    retire_on_drop.load_seq,
                    retire_on_drop.detached.then_some(self.load_sink.as_ref()),
                );
                return;
            }
            if !Self::still_held(&self.start(), worker) {
                debug!(worker_url = %Endpoint::redacted_str(&url), "no KV event stream for a worker the registry no longer holds");
                probe.0 = None;
                retire_on_drop.worker = None;
                return;
            }
            if let Some(mut done) = Self::take_live_leaving(&mut handles, &url) {
                drop(handles);
                let _ = done.changed().await;
                continue;
            }
            let filed = handles.key_of(&url).map(str::to_owned);
            let same_kind = filed
                .as_deref()
                .and_then(|k| handles.member_kind(k, worker));
            if probe.0.take().is_some() {
                retire_on_drop.worker = arm.then_some(worker);
            }
            let desired_kind = (probe.1)(worker).filter(|&k| Self::supports_kind(worker, k));
            let (slot_key, rank) = (Self::slot_key(worker), worker.dp_rank());
            let again = same_kind.is_some()
                && desired_kind.is_some_and(|kind| {
                    !reconcile_kind
                        || (filed.as_deref() == Some(slot_key) && same_kind == Some(kind))
                });
            let swap = !again
                && desired_kind == Some(SubscriptionKind::Events)
                && filed.as_deref() == Some(slot_key)
                && handles.member(slot_key, &url).is_some_and(|m| {
                    m.kind == SubscriptionKind::Events
                        && !m.refused
                        && m.model_id == model_id
                        && m.worker.upgrade().is_none_or(|w| w.dp_rank() == rank)
                })
                && matches!(
                    handles.get(slot_key),
                    Some(Slot::Active(s)) if s.kind == SubscriptionKind::Events && s.worker_url != url && s.roster.strong_count() > 0
                );
            // The member that the registry has replaced leaves as at its
            // removal, and the object given joins on a later turn.
            if let Some(old) = filed.as_ref().filter(|_| !again && !swap) {
                retired = None;
                let left = handles.leave(old, &url).map(|m| (url.as_str(), m));
                retire_on_drop.join_gen = Some(handles.join_gen(worker));
                let left = Self::settle(&mut handles, &self.start(), old, left);
                retire_on_drop.load_seq = Some(worker_load_seq(worker));
                retire_on_drop.detached = desired_kind.is_some();
                if desired_kind.is_none() {
                    let s = self.start();
                    Self::retire_or_defer(&mut handles, &s, worker, Some(old), &mut retired);
                }
                drop(handles);
                if desired_kind.is_some() || matches!(left, Settled::Stop(_)) {
                    let msg = match (desired_kind.is_some(), same_kind.is_some()) {
                        (true, true) => "Restarting KV event subscription for updated subscription kind",
                        (true, false) => "Restarting KV event subscription for a re-registered worker",
                        (false, true) => "Ending KV event subscription: worker no longer requires a stream",
                        (false, false) => "Ending the KV event subscription of a replaced worker: its successor streams nothing",
                    };
                    info!(worker_url = %Endpoint::redacted_str(&url), "{msg}");
                }
                self.finish_removal(old, left).await;
                continue;
            }
            let Some(kind) = desired_kind else {
                if retired.as_ref().is_some_and(|d| d.load(Ordering::Relaxed)) {
                    retire_on_drop.worker = None;
                    return;
                }
                if let Some(mut done) =
                    Self::retire_or_defer(&mut handles, &self.start(), worker, None, &mut retired)
                {
                    retire_on_drop.detached = false;
                    retire_on_drop.load_seq = Some(worker_load_seq(worker));
                    drop(handles);
                    let _ = done.changed().await;
                    continue;
                }
                retire_on_drop.worker = None;
                return;
            };
            let key = filed.unwrap_or_else(|| slot_key.to_string());
            let mut confirmed_gen = None;
            if again {
                let g = handles.join_gen(worker);
                confirmed_gen = Some(g);
                retire_on_drop.join_gen = Some(g);
                retire_on_drop.load_seq = None;
                retire_on_drop.detached = false;
            }
            let (roster, join_result) = match handles.get_mut(&key) {
                Some(Slot::Active(_)) if again => {
                    debug!(worker_url = %Endpoint::redacted_str(&url), "KV event subscription already active, skipping");
                    handles.clear_retrying_gen(worker);
                    retire_on_drop.worker = None;
                    return;
                }
                Some(Slot::Active(sub)) => match sub.roster.upgrade() {
                    Some(r) => (
                        Some((r, sub.kind, sub.runtime.clone(), sub.streamless)),
                        None,
                    ),
                    None if sub.done.has_changed().is_ok() => {
                        #[cfg(test)]
                        if let Some(hook) = self.after_done_open.lock().take() {
                            hook();
                        }
                        let mut done = sub.done.clone();
                        drop(handles);
                        let _ = done.changed().await;
                        continue;
                    }
                    None => match (&mut sub.handle).now_or_never() {
                        Some(result) => (None, Some(result)),
                        None => {
                            drop(handles);
                            tokio::task::yield_now().await;
                            continue;
                        }
                    },
                },
                Some(Slot::Removing(held)) if held.done.has_changed().is_ok() => {
                    let mut done = held.done.clone();
                    if let Some(g) = confirmed_gen.filter(|_| retire_on_drop.worker.is_none()) {
                        handles.record_retrying_gen(worker, g);
                    }
                    drop(handles);
                    let _ = done.changed().await;
                    continue;
                }
                Some(Slot::Removing(held)) => {
                    let id = held.id;
                    Self::lift_reservation(&mut handles, &self.start(), &key, id);
                    continue;
                }
                None => (None, None),
            };
            let mut replaced = None;
            if again {
                handles.clear_retrying_gen(worker);
            } else {
                replaced = handles.join(&key, worker, model_id.clone(), kind);
                // Ahead of the first record a running stream brings the worker.
                if self.load_sink.get().and_then(Weak::upgrade).is_some() {
                    worker.enable_load_timeline();
                }
            }
            retire_on_drop.worker = None;
            if let Some(old) = &replaced {
                Self::clear_flags(&handles, &self.avail_lock, &url, None, old.runtime.as_ref());
            }
            if let Some((roster, active_kind, carrier_rt, streamless)) = roster {
                let mut restart =
                    kind == SubscriptionKind::Events && active_kind == SubscriptionKind::Loads;
                if kind == SubscriptionKind::Events && active_kind == SubscriptionKind::Events {
                    if !swap {
                        Metrics::init_kv_event_series(&url);
                    }
                    self.has_waiting.store(true, Ordering::SeqCst);
                    // Hold `avail_lock` across enrollment and roster publish so an in-place
                    // resync signalled by `enroll_member_checked` cannot reconnect before the
                    // newcomer enters `roster`.
                    let _g = self.avail_lock.lock();
                    let enroll = self.host.enroll_member_checked(&key, worker, &model_id);
                    restart = enroll == MemberEnroll::Resync;
                    handles.set_waiting(&key, &url, enroll == MemberEnroll::Full);
                    self.has_waiting
                        .store(handles.any_waiting(), Ordering::Release);
                    #[cfg(test)]
                    if let Some(hook) = self.before_roster_store.lock().take() {
                        hook();
                    }
                    if !restart {
                        roster.store(Arc::new(Self::roster(&handles, &self.start(), &key)));
                        let rt = carrier_rt.as_ref().and_then(Weak::upgrade);
                        Self::init_events_member(&url, worker, Self::unavail(rt.as_deref()), false);
                    }
                    drop(_g);
                } else if !restart {
                    let _g = self.avail_lock.lock();
                    roster.store(Arc::new(Self::roster(&handles, &self.start(), &key)));
                    drop(_g);
                }
                #[cfg(test)]
                if let Some(hook) = self.before_roster_count.lock().take() {
                    hook();
                }
                if !restart && Arc::strong_count(&roster) > 1 {
                    // Read behind the publish: a reader that connected ahead of it marked the
                    // replaced flag under `avail_lock`, and a later one marks the successor's.
                    if replaced.is_some_and(|old| swap && old.connected.load(Ordering::SeqCst)) {
                        if let Some(cur) = handles.member(&key, &url) {
                            cur.connected.store(true, Ordering::SeqCst);
                        }
                    }
                    if streamless {
                        liveness::retire_engine_stall(worker, "load stream disabled");
                    }
                    return;
                }
                // Upgrade, resync, or lost reader: retire and reap off-path.
                drop(roster);
                if let Some(sub) = Self::begin_removal_with(
                    &mut handles,
                    &self.start(),
                    &key,
                    Some(Arc::clone(worker)),
                ) {
                    if let Some(Slot::Removing(res)) = handles.get_mut(&key) {
                        res.pending_upgrade = Some(Arc::clone(worker));
                    }
                    Self::reap_retired(&self.start(), key, sub);
                }
                return;
            }
            let settled = Self::settle(&mut handles, &self.start(), &key, None);
            drop(handles);
            if let (Settled::Stop(sub), Some(Err(e))) = (settled, join_result) {
                let url = Endpoint::redacted_str(&sub.worker_url);
                error!(worker_url = %url, error = %e, "KV event subscription task failed");
                sub.join_error.increment(1);
            }
            return;
        }
    }

    /// Under the slot lock, behind a change of the slot's members, the module's
    /// rule: a running stream ends when its carrier leaves (any member for
    /// `Loads`), and a free or ended slot gets the stream its members want.
    fn settle(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        key: &str,
        left: Option<(&str, Member)>,
    ) -> Settled {
        let settled = Self::settle_slot(handles, start, key, left.as_ref().map(|(u, m)| (*u, m)));
        if let Some((url, m)) = left.filter(|(u, m)| {
            m.kind == SubscriptionKind::Events && !handles.leaving.contains_key(*u)
        }) {
            if let Some(Slot::Removing(res)) = handles.get_mut(key) {
                if res.worker_url != url {
                    res.departing.push((url.to_owned(), m));
                }
            } else {
                let (gauge, rt) = (m.unavailable.as_ref(), m.runtime.as_ref());
                Self::clear_flags(handles, start.avail_lock, url, gauge, rt);
            }
        }
        settled
    }

    fn settle_slot(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        key: &str,
        left: Option<(&str, &Member)>,
    ) -> Settled {
        match handles.get(key) {
            Some(Slot::Active(sub)) => {
                let held = |w: &Arc<dyn Worker>| Self::still_held(start, w);
                let (roster, kind, sub_url) =
                    (sub.roster.upgrade(), sub.kind, sub.worker_url.clone());
                let stay = match kind {
                    SubscriptionKind::Events => !handles.events_members(key, &held).is_empty(),
                    SubscriptionKind::Loads => !handles.workers(key, &|_| true).is_empty(),
                };
                if left.is_some() && roster.is_none() && stay {
                    return Settled::Done;
                }
                if let (Some(roster), Some((url, m))) = (roster, left) {
                    if m.refused {
                        return Settled::Done;
                    }
                    let keep = kind == SubscriptionKind::Events
                        && sub_url != url
                        && handles.member(key, &sub_url).is_some_and(|c| {
                            !c.refused
                                && c.kind == SubscriptionKind::Events
                                && c.worker.upgrade().as_ref().is_some_and(&held)
                        });
                    if keep {
                        let writer = m.worker.upgrade();
                        let _g = start.avail_lock.lock();
                        roster.store(Arc::new(Self::roster(handles, start, key)));
                        drop(_g);
                        if m.kind == SubscriptionKind::Events {
                            return Self::leave_one(handles, start, key, url, m, writer);
                        }
                        return Settled::Done;
                    }
                }
                let taken = Self::begin_removal(handles, start, key);
                return taken.map_or(Settled::Done, Settled::Stop);
            }
            Some(Slot::Removing(held)) => {
                if held.done.has_changed().is_ok() {
                    return Settled::Leaving(held.done.clone());
                }
                // Its task is gone: aborted, or panicked past its guard.
                let id = held.id;
                Self::lift_reservation(handles, start, key, id);
            }
            None => Self::spawn_slot_task(handles, start, key),
        }
        Settled::Done
    }

    fn unavail(rt: Option<&WorkerRuntime>) -> bool {
        rt.and_then(WorkerRuntime::kv_event_totals)
            .is_some_and(|t| t.events_subscribed && t.unavailable)
    }

    /// Caller holds `avail_lock` (or runs before spawn), serializing with `set_unavailable`.
    fn init_events_member(url: &str, w: &Arc<dyn Worker>, unavailable: bool, reset_degraded: bool) {
        if reset_degraded {
            Metrics::init_kv_event_series(url);
        } else {
            Metrics::init_kv_event_counters(url);
        }
        let keep = |s: &Arc<WorkerRuntime>| !(unavailable && Self::unavail(Some(s)));
        if let Some(s) = w.runtime_state().filter(keep) {
            s.init_kv_event_stats(true);
            if unavailable {
                Metrics::set_kv_events_unavailable(url, true);
                s.set_kv_events_unavailable(true);
            }
        }
    }

    fn leave_one(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        key: &str,
        url: &str,
        left: &Member,
        writer: Option<Arc<dyn Worker>>,
    ) -> Settled {
        let (done_tx, done_rx) = watch::channel(());
        let id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let (target, engine) = (url.to_owned(), key.to_owned());
        let model: Arc<str> = left.model_id.as_str().into();
        handles
            .leaving
            .insert(target.clone(), (id, done_rx.clone()));
        let (gauge, runtime) = (left.unavailable.clone(), left.runtime.clone());
        let (slots, host) = (Arc::downgrade(start.slots), Arc::clone(start.host));
        let (freed, avail) = (start.freed_places.clone(), Arc::clone(start.avail_lock));
        #[expect(clippy::disallowed_methods, reason = "off-path member cleanup")]
        tokio::spawn(async move {
            let _done = done_tx;
            let _writer = writer;
            let bg = target.clone();
            let rm = move || host.remove_member_count(&engine, &bg);
            for _ in 0..Rounds::run_sink_removal(&target, rm).await {
                let _ = freed.send((Arc::clone(&model), Arc::default()));
            }
            if let Some(slots) = slots.upgrade() {
                let mut guard = slots.lock().await;
                if matches!(guard.leaving.get(&target), Some((cur, _)) if *cur == id) {
                    guard.leaving.remove(&target);
                }
                Self::clear_flags(&guard, &avail, &target, gauge.as_ref(), runtime.as_ref());
            }
        });
        Settled::Leaving(done_rx)
    }

    fn clear_flags(
        handles: &Slots<Slot>,
        lock: &parking_lot::Mutex<()>,
        url: &str,
        gauge: Option<&metrics::Gauge>,
        rt: Option<&Weak<WorkerRuntime>>,
    ) {
        let _g = lock.lock();
        let events = handles
            .key_of(url)
            .and_then(|k| handles.member(k, url))
            .filter(|m| !m.refused && m.kind == SubscriptionKind::Events);
        if let Some(gauge) = gauge.filter(|_| events.is_none()) {
            gauge.set(0.0);
        }
        let cur = events.and_then(|m| m.runtime.as_ref()?.upgrade());
        let same = |r: &Arc<WorkerRuntime>| cur.as_ref().is_some_and(|c| Arc::ptr_eq(r, c));
        if let Some(s) = rt.and_then(Weak::upgrade).filter(|r| !same(r)) {
            s.clear_kv_event_subscription();
        }
    }

    fn enroll_slot(
        handles: &mut Slots<Slot>,
        env: (&H, &OnceLock<Weak<dyn WorkerLookup>>, &AtomicBool),
        key: &str,
        carrier: &Arc<dyn Worker>,
        model: &str,
    ) -> H::Ticket {
        let (host, reg, waiting) = env;
        let ticket = host.enroll(carrier, model);
        handles.set_waiting(key, carrier.url(), false);
        for m in handles.events_members(key, &|w| Self::held_in(reg, w)) {
            if m.url() == carrier.url() {
                continue;
            }
            let mm = handles.member(key, m.url()).map_or(model, |e| &e.model_id);
            let full = host.enroll_member_checked(key, &m, mm) == MemberEnroll::Full;
            handles.set_waiting(key, m.url(), full);
        }
        waiting.store(handles.any_waiting(), Ordering::Release);
        ticket
    }

    /// Who a stream of the slot reaches: its members that the registry holds.
    fn roster(handles: &Slots<Slot>, start: &Start<'_, H>, key: &str) -> EngineRoster {
        let workers = handles.workers(key, &|worker| Self::still_held(start, worker));
        EngineRoster::from_entries(workers.iter().map(|w| {
            let member = handles.member(key, w.url());
            let g = member.and_then(|m| m.unavailable.clone());
            let gate = member.map_or_else(
                || Arc::new(parking_lot::RwLock::new(true)),
                |m| Arc::clone(&m.live),
            );
            let connected = member.map_or_else(
                || Arc::new(AtomicBool::new(false)),
                |m| Arc::clone(&m.connected),
            );
            (w, g, gate, connected)
        }))
        .with_retained(handles.events_members(key, &|w| !Self::still_held(start, w)))
    }

    /// Start the stream that the slot under `key` wants ([`Slots::wants`])
    /// and put its task in the slot, which has none, under the slot lock the
    /// caller holds. The arguments are what a subscription's task holds too:
    /// nothing else of the collector is read.
    fn spawn_slot_task(handles: &mut Slots<Slot>, start: &Start<'_, H>, key: &str) {
        debug_assert!(handles.get(key).is_none(), "the slot has a task already");
        if start.stopped.load(Ordering::Relaxed) {
            return;
        }
        let wanted = handles.wants(key, &|worker| Self::still_held(start, worker));
        let Some((kind, worker, model_id)) = wanted else {
            return;
        };
        let url = worker.url().to_string();
        // A loads-only stream feeds nothing of the host's: the host hears of
        // the model with its first events subscription.
        let ticket = match kind {
            SubscriptionKind::Events => {
                let env = (&**start.host, &**start.registry, &**start.has_waiting);
                Some(Self::enroll_slot(handles, env, key, &worker, &model_id))
            }
            SubscriptionKind::Loads => None,
        };
        Metrics::init_kv_event_series(&url);
        let join_error = Metrics::kv_event_join_error_counter(&url);
        let unavailable = Metrics::kv_events_unavailable_gauge(&url);
        let runtime = worker.runtime_state();
        if kind == SubscriptionKind::Events {
            let ms = handles.events_members(key, &|w| Self::still_held(start, w));
            let u = ms
                .iter()
                .any(|m| Self::unavail(m.runtime_state().as_deref()));
            ms.iter()
                .for_each(|m| Self::init_events_member(m.url(), m, u, true));
        } else if let Some(state) = &runtime {
            state.init_kv_event_stats(false);
        }
        let runtime = runtime.as_ref().map(Arc::downgrade);

        let worker_url = url.clone();
        let host = Arc::clone(start.host);

        info!(
            worker_url = %Endpoint::redacted_str(&url),
            model_id = %model_id,
            ?kind,
            "Starting KV event subscription"
        );

        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let (done_tx, done) = watch::channel(());
        let id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let loop_model_id = model_id.clone();
        let slots = Arc::downgrade(start.slots);
        let (sinks, load_sink) = (Arc::clone(start.load_sink), start.load_sink.get().cloned());
        let (slot_key, registry) = (key.to_string(), Arc::clone(start.registry));
        let (freed_places, stopped) = (start.freed_places.clone(), Arc::clone(start.stopped));
        let (avail_lock, has_waiting) =
            (Arc::clone(start.avail_lock), Arc::clone(start.has_waiting));
        #[cfg(test)]
        let before_lift_turn = Arc::clone(start.before_lift_turn);
        handles.reset_connected(key);
        let initial = Self::roster(handles, start, key);
        for member in initial.all() {
            handles.clear_retrying_gen(member);
        }
        let roster = Arc::new(ArcSwap::from_pointee(initial));
        let reached = Arc::downgrade(&roster);
        let started = Arc::new(AtomicBool::new(false));
        let task_started = Arc::clone(&started);
        let drained_members = Arc::new(OnceLock::new());
        let task_drained = Arc::clone(&drained_members);

        #[expect(
            clippy::disallowed_methods,
            reason = "KV event collector: runs for the lifetime of the worker, \
                      handle is stored and graceful shutdown is sent on removal"
        )]
        let handle = tokio::spawn(async move {
            // The task holds the worker through its late writes: the series store forgets a removed
            // address once no handle on its workers is left, and a write by name would recreate it.
            let writer = Arc::clone(&worker);
            // Catch panics here so they surface when they happen — a bare
            // JoinError would only be observed at worker removal, leaving the
            // sink silently without this worker's events until then.
            let opener = &host;
            let (task_slots, key, task_avail) = (&slots, &slot_key, &avail_lock);
            let (task_sinks, task_reg) = (&sinks, &registry);
            let (task_freed, task_stopped, task_waiting) = (&freed_places, &stopped, &has_waiting);
            let (skipped, mut shutdown_rx) = (AtomicBool::new(false), shutdown_rx);
            let task_skipped = &skipped;
            let task_roster = &roster;
            #[cfg(test)]
            let task_before_lift_turn = &before_lift_turn;
            let result = std::panic::AssertUnwindSafe(async move {
                let mut next_ticket = ticket;
                let mut feed = None;
                let mut retry_freed = None;
                let mut backoff = Backoff::new();
                let say_freed = |count: usize| {
                    let model: Arc<str> = Arc::from(loop_model_id.as_str());
                    for _ in 0..count {
                        let _ = task_freed.send((Arc::clone(&model), Arc::default()));
                    }
                };
                // Pairs with `stop`/`Drop`: either `drain` sees `started` and bumps
                // `JoinGens`, or this task sees `stopped` and exits before opening.
                task_started.store(true, Ordering::SeqCst);
                if task_stopped.load(Ordering::SeqCst) {
                    return;
                }
                loop {
                    // A refused task listens from ahead of its open: a place
                    // that frees behind the host's answer is not missed.
                    let mut refused = None;
                    if let Some(ticket) = next_ticket.take() {
                        let freed = task_freed.subscribe();
                        // Pairs with the fence in the drop, behind its store of the flag.
                        fence(Ordering::SeqCst);
                        if task_stopped.load(Ordering::Relaxed) {
                            return;
                        }
                        match opener.open_stream(ticket, &worker, &loop_model_id) {
                            KvEventOpen::Feed(opened) => {
                                feed = Some(opened);
                                retry_freed = Some(freed);
                            }
                            KvEventOpen::LoadsOnly => refused = Some(freed),
                            KvEventOpen::Skip => {
                                task_skipped.store(true, Ordering::Relaxed);
                                return;
                            }
                        }
                    }
                    if let Some(slots) = feed.as_ref().and_then(|_| task_slots.upgrade()) {
                        tokio::select! {
                            biased;
                            _ = &mut shutdown_rx => shutdown_rx = oneshot::channel().1,
                            mut h = slots.lock() => if matches!(h.get(key), Some(Slot::Active(s)) if s.id == id) {
                                if let Some(Slot::Active(s)) = h.get_mut(key) {
                                    s.streamless = false;
                                }
                                for u in opener.take_refused_members(key) {
                                    if h.set_waiting(key, &u, true) {
                                        task_waiting.store(true, Ordering::Release);
                                    }
                                }
                            }
                        }
                    }
                    let rounds = Rounds::subscription_loop(
                        Arc::clone(&worker),
                        worker_url.clone(),
                        Arc::clone(task_roster),
                        feed.take(),
                        loop_model_id.clone(),
                        &mut shutdown_rx,
                        load_sink.clone(),
                        &mut backoff,
                        say_freed,
                        task_avail.as_ref(),
                    );
                    if let Some(freed) = refused {
                        let place = Self::open_at_a_freed_place(
                            freed,
                            say_freed,
                            task_slots,
                            key,
                            task_reg,
                            task_waiting,
                            task_stopped,
                            opener,
                            &worker,
                            &loop_model_id,
                            id,
                        );
                        tokio::pin!(place);
                        // Its loads alone until the host opens its place.
                        let mut opened = tokio::select! {
                            biased;
                            _ = rounds => None,
                            opened = &mut place => Some(opened),
                        };
                        // The rounds ended by themselves: the engine streams no
                        // loads alone, and the place is waited for with no stream.
                        if opened.is_none() && !shutdown_rx.is_terminated() {
                            let Some(slots) = task_slots.upgrade() else { return };
                            let live = tokio::select! {
                                biased;
                                _ = &mut shutdown_rx => false,
                                got = &mut place => {
                                    opened = Some(got);
                                    true
                                }
                                mut h = slots.lock() => match h.get_mut(key) {
                                    Some(Slot::Active(s)) if s.id == id => {
                                        s.streamless = true;
                                        liveness::retire_stream_stalls(task_roster.load().all());
                                        true
                                    }
                                    _ => false,
                                }
                            };
                            drop(slots);
                            if !live {
                                return;
                            }
                        }
                        if opened.is_none() && !shutdown_rx.is_terminated() {
                            opened = tokio::select! {
                                biased;
                                _ = &mut shutdown_rx => None,
                                opened = place => Some(opened),
                            };
                        }
                        match opened {
                            Some((Some(opened), freed)) => {
                                feed = Some(opened);
                                retry_freed = Some(freed);
                                continue;
                            }
                            Some((None, _)) => {
                                task_skipped.store(true, Ordering::Relaxed);
                                return;
                            }
                            None => return,
                        }
                    }
                    let reopen = if let Some(mut freed) = retry_freed.take() {
                        let retry = async {
                            use broadcast::error::RecvError;
                            loop {
                                let asked = match freed.recv().await {
                                    Ok((m, _)) if *m != *loop_model_id => continue,
                                    Ok((_, asked)) => Some(asked),
                                    Err(RecvError::Lagged(_)) => None,
                                    Err(RecvError::Closed) => break,
                                };
                                if !task_waiting.load(Ordering::Acquire) {
                                    continue;
                                }
                                let Some(slots) = task_slots.upgrade() else {
                                    break;
                                };
                                let start = Start {
                                    slots: &slots,
                                    host: opener,
                                    load_sink: task_sinks,
                                    registry: task_reg,
                                    freed_places: task_freed,
                                    stopped: task_stopped,
                                    avail_lock: task_avail,
                                    has_waiting: task_waiting,
                                    #[cfg(test)]
                                    before_lift_turn: task_before_lift_turn,
                                };
                                let (mut h, a) = (slots.lock().await, asked.as_deref());
                                let slot = (key.as_str(), loop_model_id.as_str(), id);
                                if !Self::retry_waiting_turn(&mut h, &start, slot, a) {
                                    break;
                                }
                            }
                            std::future::pending::<()>().await;
                        };
                        tokio::select! {
                            biased;
                            reopen = rounds => reopen,
                            () = retry => false,
                        }
                    } else {
                        rounds.await
                    };
                    if !reopen {
                        return;
                    }
                    let Some(slots) = task_slots.upgrade() else {
                        return;
                    };
                    next_ticket = {
                        let mut handles = slots.lock().await;
                        if !matches!(
                            handles.get(key),
                            Some(Slot::Active(sub)) if sub.id == id
                        ) {
                            return;
                        }
                        let env = (&**opener, &**task_reg, &**task_waiting);
                        let m = loop_model_id.as_str();
                        Some(Self::enroll_slot(&mut handles, env, key, &worker, m))
                    };
                    drop(slots);
                    if !matches!(
                        shutdown_rx.try_recv(),
                        Err(oneshot::error::TryRecvError::Empty)
                    ) {
                        return;
                    }
                }
            })
            .catch_unwind()
            .await;
            drop(roster);
            let panicked = result.is_err();
            if let Err(payload) = result {
                let msg = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .map(String::from)
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "(non-string panic)".into());
                error!(
                    worker_url = %Endpoint::redacted_str(writer.url()),
                    panic.message = %msg,
                    ?kind,
                    "KV event subscription task panicked; this worker's stream \
                     no longer feeds routing"
                );
                Metrics::record_kv_event_subscription_failure(writer.url(), "panic");
            }
            if let Some(slots) = slots.upgrade() {
                #[cfg(test)]
                {
                    let gate = before_lift_turn.lock().take();
                    if let Some((entered, release)) = gate {
                        let _ = entered.send(());
                        let _ = release.await;
                    }
                }
                let start = Start {
                    slots: &slots,
                    host: &host,
                    load_sink: &sinks,
                    registry: &registry,
                    freed_places: &freed_places,
                    stopped: &stopped,
                    avail_lock: &avail_lock,
                    has_waiting: &has_waiting,
                    #[cfg(test)]
                    before_lift_turn: &before_lift_turn,
                };
                let refused = skipped.into_inner().then_some(&writer);
                Self::lift_turn(&start, key, id, panicked, &task_drained, refused).await;
            }
            // The task's last write is made: the worker may go.
            drop(writer);
            // Closes `done` last: an add waiting on it finds the slot lifted.
            drop(done_tx);
        });

        handles.insert(
            key.to_string(),
            Slot::Active(WorkerSubscription {
                id,
                handle,
                model_id,
                kind,
                worker_url: url,
                roster: reached,
                runtime,
                shutdown_tx,
                done,
                join_error,
                unavailable,
                started,
                drained_members,
                ended: false,
                streamless: false,
            }),
        );
    }

    /// Waits for a freed place of `model` no other listener has marked, enrolls
    /// under the slot lock, and asks the host to open: `Some(feed)` on open,
    /// waits on `LoadsOnly`, says the place again and returns `None` on `Skip`,
    /// or waits for shutdown once stopped or the slot is gone.
    #[expect(clippy::too_many_arguments, reason = "what the task's loop holds")]
    async fn open_at_a_freed_place(
        mut freed: FreedRx,
        say_freed: impl FnOnce(usize),
        slots: &Weak<Mutex<Slots<Slot>>>,
        key: &str,
        registry: &OnceLock<Weak<dyn WorkerLookup>>,
        has_waiting: &AtomicBool,
        stopped: &AtomicBool,
        host: &H,
        worker: &Arc<dyn Worker>,
        model: &str,
        id: u64,
    ) -> (Option<KvEventFeed<H::Sink>>, FreedRx) {
        loop {
            let asked = match freed.recv().await {
                Ok((of_model, _)) if *of_model != *model => continue,
                Ok((_, asked)) => Some(asked),
                // A listener that lagged cannot name the places it missed.
                Err(broadcast::error::RecvError::Lagged(_)) => None,
                Err(broadcast::error::RecvError::Closed) => break,
            };
            let ticket = {
                let Some(slots) = slots.upgrade() else { break };
                let mut handles = slots.lock().await;
                if !matches!(handles.get(key), Some(Slot::Active(sub)) if sub.id == id) {
                    break;
                }
                // One listener asks for a place, and the one that marks it asks.
                if asked.is_some_and(|asked| asked.swap(true, Ordering::Relaxed)) {
                    continue;
                }
                let env = (host, registry, has_waiting);
                Self::enroll_slot(&mut handles, env, key, worker, model)
            };
            // Pairs with the fence in the drop: stopped or dropped under the enroll, open nothing.
            fence(Ordering::SeqCst);
            if stopped.load(Ordering::Relaxed) {
                break;
            }
            match host.open_stream(ticket, worker, model) {
                KvEventOpen::Feed(feed) => return (Some(feed), freed),
                KvEventOpen::LoadsOnly => {}
                KvEventOpen::Skip => {
                    say_freed(1);
                    return (None, freed);
                }
            }
        }
        std::future::pending().await
    }

    fn retry_waiting_turn(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        (key, model, id): (&str, &str, u64),
        asked: Option<&AtomicBool>,
    ) -> bool {
        if !matches!(handles.get(key), Some(Slot::Active(sub)) if sub.id == id) {
            return false;
        }
        let hw = start.has_waiting;
        let mut waiting = handles.events_members(key, &|w| Self::still_held(start, w));
        waiting.retain(|m| {
            handles
                .member(key, m.url())
                .is_some_and(|e| e.waiting_for_place)
        });
        if waiting.is_empty() || asked.is_some_and(|a| a.swap(true, Ordering::Relaxed)) {
            hw.store(handles.any_waiting(), Ordering::Release);
            return true;
        }
        fence(Ordering::SeqCst);
        if start.stopped.load(Ordering::Relaxed) {
            return false;
        }
        let (mut consumed, mut full) = (false, false);
        for m in waiting {
            let mm = handles.member(key, m.url()).map_or(model, |e| &e.model_id);
            let out = start.host.enroll_member_checked(key, &m, mm);
            if out == MemberEnroll::Full {
                full = true;
                break;
            }
            handles.set_waiting(key, m.url(), false);
            if out == MemberEnroll::Resync {
                if let Some(sub) = Self::begin_removal(handles, start, key) {
                    Self::reap_retired(start, key.to_string(), sub);
                }
                return false;
            }
            consumed |= out == MemberEnroll::Attached;
            if consumed && asked.is_some() {
                break;
            }
        }
        hw.store(handles.any_waiting(), Ordering::Release);
        if asked.is_some() && !consumed && !full {
            let _ = start.freed_places.send((Arc::from(model), Arc::default()));
        }
        true
    }

    /// The task's own lift turn at the end of its exit path. Behind a removal
    /// or mid-join retirement, it lifts the slot's reservation if it is this
    /// task's, telling the host when the model's last events subscription goes
    /// and starting any stream its members want. A self-ended task that finds
    /// its slot still `Active` marks it ended; a refused carrier asks no more.
    async fn lift_turn(
        start: &Start<'_, H>,
        key: &str,
        id: u64,
        panicked: bool,
        drained: &OnceLock<Vec<DrainedMember>>,
        refused: Option<&Arc<dyn Worker>>,
    ) {
        let mut handles = start.slots.lock().await;
        match handles.get_mut(key) {
            Some(Slot::Active(sub)) if sub.id == id => {
                sub.ended = true;
                let before = Self::roster(&handles, start, key);
                let refused_worker = refused.and_then(|c| {
                    handles.refuse(key, c.url());
                    start
                        .has_waiting
                        .store(handles.any_waiting(), Ordering::Release);
                    before
                        .all()
                        .iter()
                        .find(|w| std::ptr::addr_eq(Arc::as_ptr(w), Arc::as_ptr(c)))
                });
                if let Some(w) = refused_worker {
                    if liveness::retire_engine_stall_if(w, None, true, "load stream disabled") {
                        notify_stream_retired(start.load_sink, w, None);
                    }
                }
                let wants = handles.wants(key, &|w| Self::still_held(start, w));
                if refused.is_some() && wants.is_some() {
                    Self::begin_removal(&mut handles, start, key);
                } else {
                    liveness::retire_stream_stalls(before.all());
                }
            }
            Some(Slot::Removing(held)) if held.id == id => {
                if panicked {
                    liveness::retire_stream_stalls(Self::roster(&handles, start, key).all());
                }
                Self::lift_reservation(&mut handles, start, key, id);
            }
            _ => {
                handles.finish_draining(id);
                // Retire inherited stalls of memberships that never connected on this drained
                // task unless a newer load delivery arrived since drain.
                if start.stopped.load(Ordering::Relaxed) {
                    if let Some(members) = drained.get() {
                        retire_drained_unjoined(&handles, start.registry, members);
                    }
                }
            }
        }
    }

    fn reap_retired(start: &Start<'_, H>, key: String, sub: WorkerSubscription) {
        let _ = sub.shutdown_tx.send(());
        let (slots, host) = (Arc::downgrade(start.slots), Arc::clone(start.host));
        let (sinks, registry) = (Arc::clone(start.load_sink), Arc::clone(start.registry));
        let (freed_places, stopped) = (start.freed_places.clone(), Arc::clone(start.stopped));
        let (avail_lock, has_waiting) =
            (Arc::clone(start.avail_lock), Arc::clone(start.has_waiting));
        #[cfg(test)]
        let before_lift_turn = Arc::clone(start.before_lift_turn);
        #[expect(
            clippy::disallowed_methods,
            reason = "reaps a mid-join retired task so JoinError and fallback lift run without suspending the add"
        )]
        tokio::spawn(async move {
            let id = sub.id;
            if let Err(e) = sub.handle.await {
                let url = Endpoint::redacted_str(&sub.worker_url);
                error!(worker_url = %url, error = %e, "KV event subscription task failed");
                sub.join_error.increment(1);
            }
            if let Some(slots) = slots.upgrade() {
                let start = Start {
                    slots: &slots,
                    host: &host,
                    load_sink: &sinks,
                    registry: &registry,
                    freed_places: &freed_places,
                    stopped: &stopped,
                    avail_lock: &avail_lock,
                    has_waiting: &has_waiting,
                    #[cfg(test)]
                    before_lift_turn: &before_lift_turn,
                };
                let mut handles = slots.lock().await;
                Self::lift_reservation(&mut handles, &start, &key, id);
            }
        });
    }

    /// Lift the reservation `id` under `key`, if it still stands
    /// there: free the slot, lower the worker's gauge, and tell the host
    /// when the model's last events subscription went with it
    /// ([`KvEventHost::model_left`]). The caller holds the slot lock.
    /// Whoever finds the subscription's task ended behind its reservation
    /// calls it: the task at its own end, the remover after its wait (an
    /// aborted task, or one that panicked past its guard, lifted nothing),
    /// and an add that finds the reservation's task gone.
    fn lift_reservation(handles: &mut Slots<Slot>, start: &Start<'_, H>, key: &str, id: u64) {
        if !matches!(handles.get(key), Some(Slot::Removing(held)) if held.id == id) {
            return;
        }
        // The slot was read as this reservation just above, under the lock
        // the caller holds: the `else` is never taken.
        let Some(Slot::Removing(held)) = handles.remove(key) else {
            return;
        };
        Self::clear_slot_flags(
            handles,
            start,
            key,
            &held.worker_url,
            held.kind,
            held.runtime.as_ref(),
            &held.unavailable,
        );
        for (url, m) in held.departing {
            let (gauge, rt) = (m.unavailable.as_ref(), m.runtime.as_ref());
            Self::clear_flags(handles, start.avail_lock, &url, gauge, rt);
        }
        if start.stopped.load(Ordering::Relaxed) {
            Self::complete_retiring(handles, start, held.retiring);
            let mut members = held.drained_members;
            if members.is_empty() {
                let unconnected: Vec<_> = handles
                    .workers_with_connected(key, &|w| Self::still_held(start, w))
                    .into_iter()
                    .filter(|(_, c)| !c.load(Ordering::SeqCst))
                    .collect();
                for (w, _) in &unconnected {
                    handles.leave(key, w.url());
                }
                members = snapshot_load_seqs(unconnected);
            }
            retire_drained_unjoined(handles, start.registry, &members);
            return;
        }
        // Before the respawn: `Self::roster` retains any unheld filed member still alive.
        drop((held._retained, held.pending_upgrade));
        Self::spawn_slot_task(handles, start, key);
        Self::notify_model_left(handles, start, &held.model_id, held.kind);
        Self::complete_retiring(handles, start, held.retiring);
    }

    fn complete_retiring(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        retiring: Vec<PendingRetire>,
    ) {
        for item in retiring {
            if item.cancel.load(Ordering::Relaxed) {
                continue;
            }
            if let Some(worker) = item.worker.upgrade() {
                Self::retire_or_defer_with(
                    handles,
                    start,
                    &worker,
                    None,
                    &mut Some(item.done),
                    true,
                    Some((item.join_gen, item.load_seq)),
                );
            }
            // Held only here and by `retire_cancels`: no retirement of the URL is pending.
            if handles
                .retire_cancels
                .get(&item.url)
                .is_some_and(|e| Arc::ptr_eq(&e.0, &item.cancel))
                && Arc::strong_count(&item.cancel) == 2
            {
                handles.retire_cancels.remove(&item.url);
            }
        }
    }

    fn retire_or_defer(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        worker: &Arc<dyn Worker>,
        extra_key: Option<&str>,
        done: &mut Option<Arc<AtomicBool>>,
    ) -> Option<watch::Receiver<()>> {
        Self::retire_or_defer_with(handles, start, worker, extra_key, done, false, None)
    }

    fn retire_or_defer_with(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        worker: &Arc<dyn Worker>,
        extra_key: Option<&str>,
        done: &mut Option<Arc<AtomicBool>>,
        allow_stopped: bool,
        expected: Option<(u64, u64)>,
    ) -> Option<watch::Receiver<()>> {
        let url = worker.url();
        let current_load_seq = || worker.runtime_state().map_or(0, |s| s.load_record_seq());
        let can_retire = |h: &Slots<Slot>| {
            let stopped = start.stopped.load(Ordering::Relaxed);
            let delivery_ok = expected.is_none_or(|(_, seq)| current_load_seq() == seq);
            (!stopped || allow_stopped)
                && delivery_ok
                && Self::still_held(start, worker)
                && h.key_of(url).is_none()
                && !h.is_draining(worker)
                && expected.is_none_or(|(g, _)| h.join_gen(worker) == g)
        };
        if !can_retire(handles) {
            return None;
        }
        let (queued_gen, queued_load_seq) =
            expected.unwrap_or_else(|| (handles.join_gen(worker), current_load_seq()));
        let base = worker.base_url();
        let stored = handles.retire_cancels.get(url).and_then(|e| e.1.as_deref());
        let extra = extra_key.or(stored).map(str::to_owned);
        let same = |e: &PendingRetire| {
            !e.cancel.load(Ordering::Relaxed)
                && std::ptr::addr_eq(e.worker.as_ptr(), Arc::as_ptr(worker))
                && e.join_gen == queued_gen
                && e.load_seq == queued_load_seq
        };
        for key in extra.as_deref().into_iter().chain([url, base]) {
            let Some(Slot::Removing(res)) = handles.get_mut(key) else {
                continue;
            };
            if res.done.has_changed().is_ok() {
                let watch = res.done.clone();
                res.retiring.retain(|e| !e.cancel.load(Ordering::Relaxed));
                if let Some(e) = res.retiring.iter().find(|e| same(e)) {
                    *done = Some(Arc::clone(&e.done));
                } else {
                    let slot = handles.retire_cancels.entry(url.to_string()).or_default();
                    slot.1 = (key != url).then(|| key.to_string());
                    let cancel = Arc::clone(&slot.0);
                    if let Some(Slot::Removing(res)) = handles.get_mut(key) {
                        let f = Arc::clone(done.get_or_insert_default());
                        res.retiring.push(PendingRetire {
                            worker: Arc::downgrade(worker),
                            url: url.to_string(),
                            done: f,
                            cancel,
                            join_gen: queued_gen,
                            load_seq: queued_load_seq,
                        });
                    }
                }
                return Some(watch);
            }
            let id = res.id;
            if let Some(pos) = res.retiring.iter().position(same) {
                let item = res.retiring.swap_remove(pos);
                done.get_or_insert(item.done);
                // Held only here and by `retire_cancels`: no retirement of the URL is pending.
                if handles
                    .retire_cancels
                    .get(&item.url)
                    .is_some_and(|e| Arc::ptr_eq(&e.0, &item.cancel))
                    && Arc::strong_count(&item.cancel) == 2
                {
                    handles.retire_cancels.remove(&item.url);
                }
            }
            Self::lift_reservation(handles, start, key, id);
            if !can_retire(handles) {
                return None;
            }
        }
        let expected_seq = expected.map(|(_, seq)| seq);
        if liveness::retire_engine_stall_if(worker, expected_seq, true, "load stream disabled") {
            notify_stream_retired(start.load_sink, worker, expected_seq);
            done.get_or_insert_default().store(true, Ordering::Relaxed);
        }
        None
    }

    /// A subscription's task has ended and its slot is free: lower the
    /// worker's gauge and clear its runtime subscription flags. The caller
    /// holds the slot lock.
    fn clear_slot_flags(
        handles: &Slots<Slot>,
        start: &Start<'_, H>,
        key: &str,
        worker_url: &str,
        kind: SubscriptionKind,
        runtime: Option<&Weak<WorkerRuntime>>,
        unavailable: &metrics::Gauge,
    ) {
        // Lowered under the slot lock only by whoever freed the slot: a stale caller cannot reset
        // a re-add's fresh gauge, and a dropped `on_worker_removed` does not leave it raised.
        if kind == SubscriptionKind::Events || key == worker_url {
            Self::clear_flags(
                handles,
                start.avail_lock,
                worker_url,
                Some(unavailable),
                runtime,
            );
        }
    }

    /// Tell the host when the model's last events subscription went, after any replacement task for
    /// its slot has already spawned under the slot lock.
    fn notify_model_left(
        handles: &Slots<Slot>,
        start: &Start<'_, H>,
        model_id: &str,
        kind: SubscriptionKind,
    ) {
        if kind != SubscriptionKind::Events || start.stopped.load(Ordering::Relaxed) {
            return;
        }
        // `on_worker_added` holds the slot lock from `enroll` to insert: a racing add is either
        // counted below or enrolls after the host hears the model left. A reservation counts until
        // it is lifted: its task may feed the sink. An upgrade from `Loads` counts at its enroll.
        let last_of_model = !handles.values().any(|slot| {
            let (other_kind, other_model) = match slot {
                Slot::Active(other) => (other.kind, &other.model_id),
                Slot::Removing(other) => (other.kind, &other.model_id),
            };
            other_kind == SubscriptionKind::Events && other_model == model_id
        });
        if last_of_model {
            start.host.model_left(model_id);
        }
    }

    /// Stop the KV event subscription for a worker.
    ///
    /// Sends a graceful shutdown signal. The subscription task tells the
    /// sink the worker left, and the sink drops what it holds of the worker;
    /// that cleanup can be CPU-bound, so it runs on the bounded blocking pool
    /// rather than a Tokio runtime worker. A write made here once the task is
    /// gone (the join error, the gauge of a task that ended before the
    /// removal) is made under the caller's handle on the removed worker,
    /// which the host's removal holds through this call.
    ///
    /// A host calls it after the registry let the worker go. A registration
    /// under the same URL in between holds a new object, and its add may
    /// have restarted the stream for it: that stream is the new object's
    /// and stays, read under the slot lock as the add side reads the
    /// registry; its own removal ends it. The stream of any other object,
    /// the removed one's or an older one's, ends here.
    pub async fn on_worker_removed(&self, worker_url: &str) {
        let (key, settled) = {
            let mut handles = self.worker_handles.lock().await;
            let Some(key) = handles.key_of(worker_url).map(str::to_owned) else {
                return;
            };
            let held = self.held_under(worker_url);
            if held.is_some_and(|held| handles.holds(&key, &held)) {
                debug!(worker_url = %Endpoint::redacted_str(worker_url), "KV event stream left to the worker the registry holds under the URL");
                return;
            }
            let left = handles.leave(&key, worker_url).map(|m| (worker_url, m));
            let settled = Self::settle(&mut handles, &self.start(), &key, left);
            (key, settled)
        };
        self.finish_removal(&key, settled).await;
    }

    /// Ends the stream a former worker object has under the URL of `worker`, which streams nothing,
    /// and forgets what a stream pushed for it: the load sink hears `stream_retired`, whether there
    /// was a stream or not.
    pub async fn on_worker_added_without_stream(&self, worker: &Arc<dyn Worker>) {
        let url = worker.url();
        let mut retire_on_drop = self.arm_retire(worker, true);
        retire_on_drop.detached = true;
        retire_on_drop.load_seq = Some(worker_load_seq(worker));
        let (key, settled) = {
            let mut handles = self.worker_handles.lock().await;
            retire_on_drop.worker = None;
            if !Self::still_held(&self.start(), worker) {
                debug!(worker_url = %Endpoint::redacted_str(url), "no KV event stream to end for a worker the registry no longer holds");
                return;
            }
            let filed = handles.key_of(url).map(str::to_owned);
            let Some(key) = filed else {
                self.retire_loads(&handles, worker);
                return;
            };
            if handles.holds(&key, worker) {
                return;
            }
            let left = handles.leave(&key, url).map(|m| (url, m));
            let settled = Self::settle(&mut handles, &self.start(), &key, left);
            self.retire_loads(&handles, worker);
            (key, settled)
        };
        if matches!(settled, Settled::Stop(_)) {
            info!(worker_url = %Endpoint::redacted_str(url), "Ending the KV event subscription of a replaced worker: its successor streams nothing");
        }
        self.finish_removal(&key, settled).await;
    }

    /// Forgets what a stream pushed for `worker`, unless a stop ends or has ended one of its own.
    fn retire_loads(&self, handles: &Slots<Slot>, worker: &Arc<dyn Worker>) {
        let sink = Some(self.load_sink.as_ref());
        retire_worker_if_unjoined(handles, &self.worker_registry, worker, None, None, sink);
    }

    /// Retire inherited engine-reported stalls for registered unjoined handles that never joined a
    /// stream slot or whose retrying add parked behind removal, skipping connected active drains
    /// and newer accepted load reports; defers under the slot lock if contended.
    pub fn retire_unstarted_stalls(&self, workers: &[Arc<dyn Worker>]) {
        if workers.is_empty() {
            return;
        }
        if let Ok(handles) = self.worker_handles.try_lock() {
            for worker in workers {
                if let Some(expected_gen) = handles.unstarted_gen(worker) {
                    let load_seq = worker_load_seq(worker);
                    retire_worker_if_unjoined(
                        &handles,
                        &self.worker_registry,
                        worker,
                        Some(expected_gen),
                        Some(load_seq),
                        None,
                    );
                }
            }
            return;
        }
        let targets: Vec<RetireTarget> = {
            let gens = self.join_gens.lock();
            workers
                .iter()
                .filter_map(|w| {
                    Some((
                        Arc::clone(w),
                        Some(gens.unstarted_gen(w)?),
                        Some(worker_load_seq(w)),
                    ))
                })
                .collect()
        };
        self.defer_retire_targets(self.runtime.get(), targets, false);
    }

    /// Async counterpart to [`Self::retire_unstarted_stalls`]: retires inherited stalls under the
    /// slot lock for never-joined handles or retrying adds parked behind removal, skipping
    /// connected active drains and newer accepted load reports.
    pub async fn retire_unstarted_stalls_async(&self, workers: &[Arc<dyn Worker>]) {
        let targets: Vec<(&Arc<dyn Worker>, u64, u64)> = {
            let gens = self.join_gens.lock();
            workers
                .iter()
                .filter_map(|w| Some((w, gens.unstarted_gen(w)?, worker_load_seq(w))))
                .collect()
        };
        if targets.is_empty() {
            return;
        }
        let handles = self.worker_handles.lock().await;
        for (worker, expected_gen, load_seq) in targets {
            retire_worker_if_unjoined(
                &handles,
                &self.worker_registry,
                worker,
                Some(expected_gen),
                Some(load_seq),
                None,
            );
        }
    }

    fn begin_removal(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        key: &str,
    ) -> Option<WorkerSubscription> {
        Self::begin_removal_with(handles, start, key, None)
    }

    fn begin_removal_with(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        key: &str,
        extra_retained: Option<Arc<dyn Worker>>,
    ) -> Option<WorkerSubscription> {
        match handles.remove(key) {
            Some(Slot::Active(sub)) => {
                let retained = sub.roster.upgrade().map(|roster| {
                    let _g = start.avail_lock.lock();
                    let next = if sub.kind == SubscriptionKind::Events {
                        roster.load().purge_retained(extra_retained)
                    } else {
                        EngineRoster::default()
                    };
                    roster.swap(Arc::new(next))
                });
                if sub.ended || sub.done.has_changed().is_err() {
                    Self::clear_slot_flags(
                        handles,
                        start,
                        key,
                        &sub.worker_url,
                        sub.kind,
                        sub.runtime.as_ref(),
                        &sub.unavailable,
                    );
                    Self::spawn_slot_task(handles, start, key);
                    Self::notify_model_left(handles, start, &sub.model_id, sub.kind);
                    return Some(sub);
                }
                handles.insert(
                    key.to_string(),
                    Slot::Removing(Reservation {
                        id: sub.id,
                        done: sub.done.clone(),
                        model_id: sub.model_id.clone(),
                        kind: sub.kind,
                        runtime: sub.runtime.clone(),
                        worker_url: sub.worker_url.clone(),
                        unavailable: sub.unavailable.clone(),
                        departing: Vec::new(),
                        retiring: Vec::new(),
                        _retained: retained.filter(|_| sub.kind == SubscriptionKind::Events),
                        pending_upgrade: None,
                        drained_members: Vec::new(),
                    }),
                );
                Some(sub)
            }
            Some(removing @ Slot::Removing(_)) => {
                // Another removal of the slot's stream is already under way.
                handles.insert(key.to_string(), removing);
                None
            }
            None => None,
        }
    }

    /// Outside the lock: the taken subscription told to stop and awaited to
    /// its end, then its reservation lifted where it still stands. A stream
    /// that was ending before the turn is awaited to its end too.
    async fn finish_removal(&self, key: &str, settled: Settled) {
        let sub = match settled {
            Settled::Stop(sub) => sub,
            Settled::Leaving(mut done) => {
                // Nothing is ever sent on the channel; this returns at its close.
                let _ = done.changed().await;
                return;
            }
            Settled::Done => return,
        };
        let worker_url = sub.worker_url.as_str();
        info!(worker_url = %Endpoint::redacted_str(worker_url), "Stopping KV event subscription");
        // Signal graceful shutdown: the task tells the sink the worker left.
        let _ = sub.shutdown_tx.send(());
        // A JoinError here (abort or a panic that escaped the guard) must still be surfaced, not
        // discarded.
        let id = sub.id;
        if let Err(e) = sub.handle.await {
            error!(
                worker_url = %Endpoint::redacted_str(worker_url),
                error = %e,
                "KV event subscription task failed"
            );
            sub.join_error.increment(1);
        }
        // A task that ends on the shutdown signal lifts its reservation in
        // its own cleanup (`lift_turn`). One that did not reach
        // that step (an abort, a panic past its guard) left the
        // reservation in place: lifted here, under the slot lock and only
        // while the reservation is still this subscription's. A caller
        // dropped at this lock leaves it to the URL's next add. Behind a
        // task that had made its own lift turn before the removal began
        // nothing is left to lift: the first turn freed the slot. A
        // successor under the URL owns the gauge from its add on.
        let mut handles = self.worker_handles.lock().await;
        Self::lift_reservation(&mut handles, &self.start(), key, id);
    }

    #[cfg(test)]
    fn drain_slots(handles: &mut Slots<Slot>) -> Vec<(String, Slot)> {
        Self::drain_slots_with(handles, true)
            .into_iter()
            .map(|(key, slot, _)| (key, slot))
            .collect()
    }

    fn drain_slots_with(
        handles: &mut Slots<Slot>,
        track_draining: bool,
    ) -> Vec<(String, Slot, bool)> {
        let mut drained = Vec::new();
        for (key, mut slot, members, was_live) in handles.drain(Slot::is_live_active) {
            if let Slot::Active(sub) = &slot {
                if track_draining && !sub.ended {
                    let tracked = if was_live { members.as_slice() } else { &[] };
                    handles.mark_draining(
                        sub.id,
                        tracked,
                        DrainedActive {
                            abort: sub.handle.abort_handle(),
                            kind: sub.kind,
                            roster: sub.roster.clone(),
                            drained_members: Arc::clone(&sub.drained_members),
                            done: sub.done.clone(),
                        },
                    );
                }
                let _ = sub.drained_members.set(snapshot_load_seqs(members));
            } else if let Slot::Removing(res) = &mut slot {
                res.drained_members.extend(snapshot_load_seqs(members));
            }
            drained.push((key, slot, was_live));
        }
        drained
    }

    fn clear_roster(kind: SubscriptionKind, roster: &Weak<ArcSwap<EngineRoster>>) {
        if let Some(roster) = roster.upgrade() {
            let next = if kind == SubscriptionKind::Events {
                roster.load().purge_retained(None)
            } else {
                EngineRoster::default()
            };
            roster.store(Arc::new(next));
        }
        fence(Ordering::SeqCst);
    }

    fn abort_and_clear_roster(
        abort: &tokio::task::AbortHandle,
        kind: SubscriptionKind,
        roster: &Weak<ArcSwap<EngineRoster>>,
    ) {
        abort.abort(); // Can't await in Drop, abort as fallback
        Self::clear_roster(kind, roster);
    }

    fn finish_dead_draining(
        handles: &mut Slots<Slot>,
        registry: &OnceLock<Weak<dyn WorkerLookup>>,
        id: u64,
    ) {
        if let Some(active) = handles.finish_draining(id) {
            if let Some(members) = active.drained_members.get() {
                retire_drained_unjoined(handles, registry, members);
            }
        }
    }

    fn drop_slots(
        handles: &mut Slots<Slot>,
        registry: &OnceLock<Weak<dyn WorkerLookup>>,
        load_sink: &OnceLock<Weak<dyn PushedLoadSink>>,
    ) {
        let mut drained_sets = Vec::new();
        for id in handles.draining_ids() {
            {
                let Some(active) = handles.draining_active(id) else {
                    continue;
                };
                // Already-signalled `Events` tasks must finish `sink.removed_count` rather than
                // aborting and leaking blocks in a retained index.
                if active.kind == SubscriptionKind::Events {
                    Self::clear_roster(active.kind, &active.roster);
                } else {
                    Self::abort_and_clear_roster(&active.abort, active.kind, &active.roster);
                }
            }
            if let Some(active) = handles.finish_draining(id) {
                drained_sets.push(active.drained_members);
            }
        }
        for drained in drained_sets {
            if let Some(members) = drained.get() {
                retire_drained_unjoined(handles, registry, members);
            }
        }
        for (_, slot, _) in Self::drain_slots_with(handles, false) {
            match slot {
                Slot::Active(sub) => {
                    let _ = sub.shutdown_tx.send(());
                    Self::abort_and_clear_roster(&sub.handle.abort_handle(), sub.kind, &sub.roster);
                    if let Some(members) = sub.drained_members.get() {
                        if !sub.ended {
                            for (worker, _, connected) in members {
                                if connected.load(Ordering::SeqCst) {
                                    handles.mark_connected_drained(worker);
                                }
                            }
                        }
                        retire_drained_unjoined(handles, registry, members);
                    }
                }
                Slot::Removing(res) => {
                    for item in res.retiring {
                        if item.cancel.load(Ordering::Relaxed) {
                            continue;
                        }
                        if let Some(worker) = item.worker.upgrade().filter(|w| {
                            Self::held_in(registry, w) && handles.join_gen(w) == item.join_gen
                        }) {
                            if liveness::retire_engine_stall_if(
                                &worker,
                                Some(item.load_seq),
                                true,
                                "load stream disabled",
                            ) {
                                notify_stream_retired(load_sink, &worker, Some(item.load_seq));
                                item.done.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                    retire_drained_unjoined(handles, registry, &res.drained_members);
                }
            }
        }
    }

    /// Stop every subscription, for good.
    pub async fn stop(&self) {
        let (subscriptions, leaving) = {
            let mut handles = self.worker_handles.lock().await;
            self.stopped.store(true, Ordering::SeqCst);
            let mut active = Vec::new();
            let mut leaving: Vec<_> = handles.leaving.drain().map(|(_, (_, done))| done).collect();
            let mut dead_draining = Vec::new();
            for id in handles.draining_ids() {
                if let Some(draining) = handles.draining_active(id) {
                    if draining.done.has_changed().is_ok() {
                        leaving.push(draining.done.clone());
                    } else {
                        dead_draining.push(id);
                    }
                }
            }
            for id in dead_draining {
                Self::finish_dead_draining(&mut handles, &self.worker_registry, id);
            }
            let mut dead_removing = Vec::new();
            for (key, slot, was_live) in Self::drain_slots_with(&mut handles, true) {
                match slot {
                    Slot::Active(sub) => active.push((sub.worker_url.clone(), sub, was_live)),
                    Slot::Removing(reserved) if reserved.done.has_changed().is_err() => {
                        dead_removing.push(reserved);
                    }
                    // The task behind a removal under way lifts its own
                    // reservation: the stop waits for its end below.
                    Slot::Removing(reserved) => {
                        leaving.push(reserved.done.clone());
                        handles.insert(key, Slot::Removing(reserved));
                    }
                }
            }
            let start = self.start();
            for reserved in dead_removing {
                Self::complete_retiring(&mut handles, &start, reserved.retiring);
                retire_drained_unjoined(&handles, &self.worker_registry, &reserved.drained_members);
            }
            (active, leaving)
        };

        if !subscriptions.is_empty() {
            info!(
                count = subscriptions.len(),
                "Stopping all KV event subscriptions"
            );
            for (url, sub, was_live) in subscriptions {
                debug!(worker_url = %Endpoint::redacted_str(&url), "Stopping KV event subscription");
                let _ = sub.shutdown_tx.send(());
                let join_err = if let Err(e) = sub.handle.await {
                    error!(
                        worker_url = %Endpoint::redacted_str(&url),
                        error = %e,
                        "KV event subscription task failed"
                    );
                    sub.join_error.increment(1);
                    true
                } else {
                    false
                };
                if was_live || join_err {
                    let mut handles = self.worker_handles.lock().await;
                    handles.finish_draining(sub.id);
                    if join_err {
                        if let Some(members) = sub.drained_members.get() {
                            retire_drained_unjoined(&handles, &self.worker_registry, members);
                        }
                    }
                }
            }
        }
        let waited_leaving = !leaving.is_empty();
        for mut done in leaving {
            let _ = done.changed().await;
        }
        if waited_leaving {
            let mut handles = self.worker_handles.lock().await;
            let dead: Vec<u64> = handles
                .draining_ids()
                .into_iter()
                .filter(|&id| {
                    handles
                        .draining_active(id)
                        .is_some_and(|a| a.done.has_changed().is_err())
                })
                .collect();
            for id in dead {
                Self::finish_dead_draining(&mut handles, &self.worker_registry, id);
            }
        }
    }

    /// The id of the URL's active subscription and the id of its reservation while a removal is
    /// under way, each `None` when absent.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn slot_ids(&self, worker_url: &str) -> (Option<u64>, Option<u64>) {
        let handles = self.worker_handles.lock().await;
        Self::ids_under(&handles, worker_url)
    }

    /// Whether the task under a URL's slot has ended: `true` too for an empty slot, `false` while a
    /// removal is under way.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn task_ended(&self, worker_url: &str) -> bool {
        let handles = self.worker_handles.lock().await;
        match handles.get(handles.key_of(worker_url).unwrap_or(worker_url)) {
            Some(Slot::Active(sub)) => sub.handle.is_finished(),
            Some(Slot::Removing(_)) => false,
            None => true,
        }
    }

    /// Turns the URL's active slot into a reservation and aborts its task, so no task lifts
    /// that reservation.
    #[cfg(any(test, feature = "test-util"))]
    pub async fn strand_reservation(&self, worker_url: &str) {
        let taken = {
            let mut handles = self.worker_handles.lock().await;
            let key = handles.key_of(worker_url).unwrap_or(worker_url).to_string();
            handles.leave(&key, worker_url);
            Self::begin_removal(&mut handles, &self.start(), &key)
        };
        if let Some(sub) = taken {
            sub.handle.abort();
            let _ = sub.handle.await;
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub async fn hold_reservation(&self, worker_url: &str) -> watch::Sender<()> {
        let key = {
            let handles = self.worker_handles.lock().await;
            handles.key_of(worker_url).unwrap_or(worker_url).to_string()
        };
        self.strand_reservation(worker_url).await;
        let (done_tx, done_rx) = watch::channel(());
        if let Some(Slot::Removing(held)) = self.worker_handles.lock().await.get_mut(&key) {
            held.done = done_rx;
        }
        done_tx
    }

    #[cfg(any(test, feature = "test-util"))]
    fn ids_under(handles: &Slots<Slot>, worker_url: &str) -> (Option<u64>, Option<u64>) {
        match handles.get(handles.key_of(worker_url).unwrap_or(worker_url)) {
            Some(Slot::Active(sub)) => (Some(sub.id), None),
            Some(Slot::Removing(held)) => (None, Some(held.id)),
            None => (None, None),
        }
    }

    fn normalize_model_id(model_id: &str) -> String {
        if model_id.is_empty() {
            UNKNOWN_MODEL_ID.to_string()
        } else {
            model_id.to_string()
        }
    }
}

impl<H: KvEventHost> Drop for KvEventCollector<H> {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::SeqCst);
        // Pairs with the fence ahead of a task's read of the flag.
        fence(Ordering::SeqCst);
        if let Ok(mut handles) = self.worker_handles.try_lock() {
            Self::drop_slots(&mut handles, &self.worker_registry, &self.load_sink);
        } else if let Some(handle) = Handle::try_current()
            .ok()
            .or_else(|| self.runtime.get().cloned())
        {
            let slots = Arc::clone(&self.worker_handles);
            let registry = Arc::clone(&self.worker_registry);
            let load_sink = Arc::clone(&self.load_sink);
            handle.spawn(async move {
                let mut handles = slots.lock().await;
                Self::drop_slots(&mut handles, &registry, &load_sink);
            });
        }
    }
}

#[cfg(test)]
mod tests {
    mod refusal_tests;
    mod shared_stream_tests;

    use std::{
        sync::{atomic::AtomicUsize, mpsc as sync_mpsc},
        time::Duration,
    };

    use tracing_test::traced_test;

    use super::*;
    use crate::{
        kv_events::{
            port::{BatchFacts, BatchOutcome, KvCursor, ResyncReason},
            MAX_CONCURRENT_SINK_REMOVALS, SINK_REMOVAL_PERMITS,
        },
        test_support::{BasicWorkerBuilder, WorkerRegistry},
        worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerType},
    };

    type RemoveGate = (oneshot::Sender<()>, sync_mpsc::Receiver<()>);

    #[derive(Default)]
    struct RecordingHost {
        calls: parking_lot::Mutex<Vec<String>>,
        refuses_open: bool,
        loads_only_open: bool,
        resync_on_member: AtomicBool,
        full_on_member: AtomicBool,
        refused_at_open: parking_lot::Mutex<Vec<String>>,
        remove_count: AtomicUsize,
        panic_on_remove: AtomicBool,
        remove_gate: parking_lot::Mutex<Option<RemoveGate>>,
        opened: tokio::sync::Notify,
    }

    impl RecordingHost {
        fn calls(&self) -> Vec<String> {
            self.calls.lock().clone()
        }
    }

    impl KvEventHost for RecordingHost {
        type Sink = NullSink;
        type Ticket = ();

        fn enroll(&self, worker: &Arc<dyn Worker>, model: &str) {
            self.calls
                .lock()
                .push(format!("enroll {model} {}", worker.url()));
        }

        fn open(
            &self,
            (): (),
            worker: &Arc<dyn Worker>,
            model: &str,
        ) -> Option<KvEventFeed<NullSink>> {
            self.calls
                .lock()
                .push(format!("open {model} {}", worker.url()));
            let feed = (!self.refuses_open).then(|| (Arc::new(NullSink), ()));
            self.opened.notify_waiters();
            feed
        }

        fn open_stream(
            &self,
            (): (),
            worker: &Arc<dyn Worker>,
            model: &str,
        ) -> KvEventOpen<NullSink> {
            if self.loads_only_open && !self.refuses_open {
                self.calls
                    .lock()
                    .push(format!("open {model} {}", worker.url()));
                self.opened.notify_waiters();
                return KvEventOpen::LoadsOnly;
            }
            match self.open((), worker, model) {
                Some(feed) => KvEventOpen::Feed(feed),
                None => KvEventOpen::Skip,
            }
        }

        fn enroll_member_checked(
            &self,
            engine: &str,
            worker: &Arc<dyn Worker>,
            model: &str,
        ) -> MemberEnroll {
            self.calls
                .lock()
                .push(format!("enroll_member {model} {engine} {}", worker.url()));
            if self.full_on_member.load(Ordering::Relaxed) {
                MemberEnroll::Full
            } else if self.resync_on_member.load(Ordering::Relaxed) {
                MemberEnroll::Resync
            } else {
                MemberEnroll::Attached
            }
        }

        fn take_refused_members(&self, _engine: &str) -> Vec<String> {
            std::mem::take(&mut *self.refused_at_open.lock())
        }

        fn remove_member_count(&self, engine: &str, worker_url: &str) -> usize {
            self.calls
                .lock()
                .push(format!("remove_member {engine} {worker_url}"));
            if let Some((entered, release)) = self.remove_gate.lock().take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            assert!(
                !self.panic_on_remove.load(Ordering::Relaxed),
                "simulated remove_member_count panic"
            );
            self.remove_count.load(Ordering::Relaxed)
        }

        fn model_left(&self, model: &str) {
            self.calls.lock().push(format!("model_left {model}"));
        }
    }

    struct NullSink;

    impl KvEventSink for NullSink {
        type Batch = KvEventBatch;
        type Id = ();

        fn admit(&self, (): (), _: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
            BatchOutcome::Skipped
        }

        fn reconnected(&self, (): ()) {}

        fn resync(&self, (): (), _: Option<u16>, _: ResyncReason) {}

        fn cursor(&self, (): (), _: u16) -> Option<KvCursor> {
            None
        }

        fn removed(&self, (): ()) {}

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn set_block_size(&self, _: &str, _: u32) {}
    }

    fn new_collector() -> KvEventCollector<RecordingHost> {
        KvEventCollector::new(Arc::new(RecordingHost::default()))
    }

    #[tokio::test]
    async fn an_events_subscription_asks_the_host_and_a_loads_only_one_does_not() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let loads = unconnected_grpc_worker_at("grpc://127.0.0.1:4");
        collector
            .on_worker_added(&loads, SubscriptionKind::Loads)
            .await;
        assert!(host.calls().is_empty(), "a loads-only one asks nothing");

        let events = unconnected_grpc_worker_at("grpc://127.0.0.1:5");
        collector
            .on_worker_added(&events, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        collector.on_worker_removed(events.url()).await;
        let asked = [
            "enroll unknown grpc://127.0.0.1:5",
            "open unknown grpc://127.0.0.1:5",
            "model_left unknown",
        ];
        assert_eq!(host.calls(), asked, "the loads-only one keeps no model");
        collector.on_worker_removed(loads.url()).await;
        assert_eq!(host.calls(), asked, "its removal asks nothing");
    }

    async fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
        for _ in 0..200 {
            if condition() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("timed out waiting until {what}");
    }

    /// An address no other test of this binary registers: the series store is the process's, and
    /// another test's registration would clear its retirement mid-assertion.
    const LATE_WRITE_URL: &str = "grpc://127.0.0.1:2";

    fn unconnected_grpc_worker() -> Arc<dyn Worker> {
        unconnected_grpc_worker_at(LATE_WRITE_URL)
    }

    const REPLACED_URL: &str = "grpc://127.0.0.1:3";

    fn unconnected_grpc_worker_at(url: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    }

    #[test]
    fn a_removals_late_write_recreates_no_series_for_the_address() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

        let series = worker_series::installed_or_default();
        let recorder = WorkerSeriesRecorder::new(
            PrometheusBuilder::new().build_recorder(),
            Arc::clone(series),
        );
        let listed = || {
            let mut rendered = String::new();
            series.render_into(&mut rendered);
            rendered
                .lines()
                .any(|line| line.contains(&format!("worker=\"{LATE_WRITE_URL}\"")))
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let collector = new_collector();
                let worker = unconnected_grpc_worker();
                let url = worker.url().to_string();
                let witness = Arc::downgrade(&worker);
                collector
                    .on_worker_added(&worker, SubscriptionKind::Events)
                    .await;
                // The task holds the worker twice, in its loop and in the handle it keeps for the
                // removal writes: three strong counts with this test's.
                wait_until("the task holds the worker", || witness.strong_count() >= 3).await;
                assert!(listed(), "the subscription publishes the worker's series");

                Metrics::remove_worker_metrics(&url, Arc::downgrade(&worker));
                drop(worker);
                // The removal up to its shutdown signal, as `on_worker_removed`
                // does it, under a slot lock this test keeps: the task's
                // cleanup waits at that lock once its loop has returned.
                let mut handles = collector.worker_handles.lock().await;
                handles.leave(&url, &url);
                let Some(Slot::Active(sub)) = handles.remove(&url) else {
                    panic!("an active subscription");
                };
                let mut done = sub.done.clone();
                handles.insert(
                    url.clone(),
                    Slot::Removing(Reservation {
                        id: sub.id,
                        done: sub.done.clone(),
                        model_id: sub.model_id.clone(),
                        kind: sub.kind,
                        runtime: sub.runtime.clone(),
                        worker_url: sub.worker_url.clone(),
                        unavailable: sub.unavailable.clone(),
                        departing: Vec::new(),
                        retiring: Vec::new(),
                        _retained: None,
                        pending_upgrade: None,
                        drained_members: Vec::new(),
                    }),
                );
                let _ = sub.shutdown_tx.send(());
                wait_until("the loop has returned its worker", || {
                    witness.strong_count() <= 1
                })
                .await;
                assert_eq!(
                    witness.strong_count(),
                    1,
                    "the task holds the worker through its removal writes"
                );
                series.run_upkeep();
                assert!(
                    series.is_retired(&url),
                    "the address stays retired while the task can still write"
                );

                drop(handles);
                let _ = done.changed().await;
                assert_eq!(
                    witness.strong_count(),
                    0,
                    "the task is gone with its handle"
                );
                series.run_upkeep();
                assert!(
                    !series.is_retired(&url),
                    "the address is forgotten once the task is gone"
                );
                assert!(!listed(), "the removal's late write recreated no series");
            });
        });
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_re_registration_under_the_url_restarts_the_stream_for_the_new_object() {
        let collector = Arc::new(new_collector());
        let first = unconnected_grpc_worker();
        let second = unconnected_grpc_worker();
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        assert!(
            !logs_contain("Restarting KV event subscription"),
            "the same object's second add keeps its stream"
        );

        let old = Arc::downgrade(&first);
        drop(first);
        collector
            .on_worker_added(&second, SubscriptionKind::Loads)
            .await;
        assert!(logs_contain(
            "Restarting KV event subscription for a re-registered worker"
        ));
        assert!(
            old.upgrade().is_none(),
            "the old stream's task has ended and released the old object"
        );
        logs_assert(|lines: &[&str]| {
            match lines
                .iter()
                .filter(|line| line.contains("Starting KV event subscription"))
                .count()
            {
                2 => Ok(()),
                n => Err(format!("{n} starts for two objects under one URL")),
            }
        });
        collector.stop().await;
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_replacement_that_streams_nothing_ends_the_stream_of_the_object_it_replaced() {
        let collector = Arc::new(new_collector());
        let first = unconnected_grpc_worker();
        let url = first.url().to_string();
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        let old = Arc::downgrade(&first);
        drop(first);

        let second = unconnected_grpc_worker();
        collector.on_worker_added_without_stream(&second).await;
        assert!(logs_contain(
            "Ending the KV event subscription of a replaced worker"
        ));
        assert!(
            old.upgrade().is_none(),
            "the old stream's task has ended and released the old object"
        );
        assert_eq!(
            collector.slot_ids(&url).await,
            (None, None),
            "the URL's slot is empty: nothing streams and nothing is reserved"
        );
        logs_assert(|lines: &[&str]| {
            match lines
                .iter()
                .filter(|line| line.contains("Starting KV event subscription"))
                .count()
            {
                1 => Ok(()),
                n => Err(format!("{n} starts: the replacement streams nothing")),
            }
        });
        collector.stop().await;
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_replacement_that_streams_nothing_leaves_the_stream_the_registry_holds() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = REPLACED_URL;
        let first = unconnected_grpc_worker_at(url);
        registry
            .register(Arc::clone(&first))
            .expect("the first registration under the address");
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        drop(first);

        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        let third = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&third));
        collector
            .on_worker_added(&third, SubscriptionKind::Loads)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        let held = active.expect("the add of the third restarted the stream");
        assert_eq!(removing, None);

        collector.on_worker_added_without_stream(&second).await;
        assert_eq!(
            collector.slot_ids(url).await,
            (Some(held), None),
            "the stream of the object the registry holds stays"
        );
        assert!(logs_contain(
            "no KV event stream to end for a worker the registry no longer holds"
        ));
        collector.stop().await;
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_worker_that_streams_nothing_keeps_the_stream_started_for_it() {
        let collector = Arc::new(new_collector());
        let worker = unconnected_grpc_worker();
        let url = worker.url().to_string();
        collector
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        let (active, removing) = collector.slot_ids(&url).await;
        let started = active.expect("the add started a stream");
        assert_eq!(removing, None);

        collector.on_worker_added_without_stream(&worker).await;
        assert_eq!(
            collector.slot_ids(&url).await,
            (Some(started), None),
            "the stream started for the object stays"
        );
        assert!(!logs_contain("Ending the KV event subscription"));
        collector.stop().await;
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_removal_leaves_the_stream_of_the_object_the_registry_holds() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = REPLACED_URL;
        let first = unconnected_grpc_worker_at(url);
        let id = registry
            .register(Arc::clone(&first))
            .expect("the first registration under the address");
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;

        assert!(
            registry.remove(&id).is_some(),
            "the first leaves the registry"
        );
        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        collector
            .on_worker_added(&second, SubscriptionKind::Loads)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        let held = active.expect("the add of the second restarted the stream");
        assert_eq!(removing, None);

        collector.on_worker_removed(url).await;
        assert_eq!(
            collector.slot_ids(url).await,
            (Some(held), None),
            "the stream of the object the registry holds stays"
        );
        assert!(logs_contain(
            "KV event stream left to the worker the registry holds under the URL"
        ));
        collector.stop().await;
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_removal_ends_an_old_stream_under_an_object_not_yet_added() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = REPLACED_URL;
        let first = unconnected_grpc_worker_at(url);
        let id = registry
            .register(Arc::clone(&first))
            .expect("the first registration under the address");
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        assert!(
            registry.remove(&id).is_some(),
            "the first leaves the registry"
        );
        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));

        collector.on_worker_removed(url).await;
        assert_eq!(
            collector.slot_ids(url).await,
            (None, None),
            "the first's stream ended and its reservation was lifted"
        );
        assert!(logs_contain("Stopping KV event subscription"));
        collector.stop().await;
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_removal_with_nobody_under_the_url_ends_the_stream() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = REPLACED_URL;
        let worker = unconnected_grpc_worker_at(url);
        let id = registry
            .register(Arc::clone(&worker))
            .expect("the registration under the address");
        collector
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        assert!(
            registry.remove(&id).is_some(),
            "the worker leaves the registry"
        );

        collector.on_worker_removed(url).await;
        assert_eq!(
            collector.slot_ids(url).await,
            (None, None),
            "the stream ended and its reservation was lifted"
        );
        assert!(!logs_contain("left to the worker the registry holds"));
        collector.stop().await;
    }

    /// The lock is fair, so a read queued behind the restart runs the moment that turn ends and
    /// finds the reservation.
    #[traced_test]
    #[tokio::test]
    async fn a_restart_reserves_the_slot_on_its_own_lock_turn() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = REPLACED_URL;
        let first = unconnected_grpc_worker_at(url);
        registry
            .register(Arc::clone(&first))
            .expect("the first registration under the address");
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        let stopped = active.expect("the first add started a stream");
        assert_eq!(removing, None);
        drop(first);

        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        let mut restart =
            std::pin::pin!(collector.on_worker_added(&second, SubscriptionKind::Loads));
        let mut read = std::pin::pin!(collector.worker_handles.lock());
        let held = collector.worker_handles.lock().await;
        assert!(
            std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
            "the restart queues for the held lock"
        );
        assert!(
            std::future::Future::poll(read.as_mut(), &mut cx).is_pending(),
            "the read queues behind the restart"
        );
        drop(held);
        assert!(
            std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
            "the restart's first turn ends in its wait for the old task"
        );
        {
            let handles = read.await;
            assert_eq!(
                KvEventCollector::<RecordingHost>::ids_under(&handles, url),
                (None, Some(stopped)),
                "the turn that found the stream left its reservation"
            );
        }
        assert!(logs_contain(
            "Restarting KV event subscription for a re-registered worker"
        ));

        let third = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&third));
        tokio::time::timeout(
            Duration::from_secs(30),
            collector.on_worker_added(&third, SubscriptionKind::Loads),
        )
        .await
        .expect("the third add ends once the old task has");
        let (active, removing) = collector.slot_ids(url).await;
        let started = active.expect("the third add started a stream");
        assert_ne!(started, stopped);
        assert_eq!(removing, None);

        tokio::time::timeout(Duration::from_secs(30), restart)
            .await
            .expect("the restart ends behind the ended task");
        assert_eq!(
            collector.slot_ids(url).await,
            (Some(started), None),
            "the stream of the object the registry holds stays"
        );
        assert!(logs_contain(
            "no KV event stream for a worker the registry no longer holds"
        ));
        tokio::time::timeout(Duration::from_secs(30), collector.stop())
            .await
            .expect("the stop ends the stream left");
    }

    #[tokio::test]
    async fn a_removal_behind_an_ended_task_frees_the_slot_on_its_own_lock_turn() {
        let host = Arc::new(RecordingHost {
            refuses_open: true,
            ..Default::default()
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:6");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let mut ended = false;
        for _ in 0..200 {
            ended = collector.task_ended(url).await;
            if ended {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(ended, "the task ends behind the refused open");
        let (active, removing) = collector.slot_ids(url).await;
        assert!(
            active.is_some(),
            "a task that ended by itself keeps its slot"
        );
        assert_eq!(removing, None);

        {
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            let mut removal = std::pin::pin!(collector.on_worker_removed(url));
            let mut read = std::pin::pin!(collector.worker_handles.lock());
            let held = collector.worker_handles.lock().await;
            assert!(
                std::future::Future::poll(removal.as_mut(), &mut cx).is_pending(),
                "the removal queues for the held lock"
            );
            assert!(
                std::future::Future::poll(read.as_mut(), &mut cx).is_pending(),
                "the read queues behind the removal"
            );
            drop(held);
            assert!(
                std::future::Future::poll(removal.as_mut(), &mut cx).is_pending(),
                "the removal's first turn ends in its wait for the lock the read has"
            );
            let handles = read.await;
            assert_eq!(
                KvEventCollector::<RecordingHost>::ids_under(&handles, url),
                (None, None),
                "the turn that found the ended task freed the slot"
            );
        }
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:6",
                "open unknown grpc://127.0.0.1:6",
                "model_left unknown",
            ]
        );
        assert_eq!(collector.slot_ids(url).await, (None, None));

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        assert!(active.is_some(), "the next add starts a stream at once");
        assert_eq!(removing, None);
        collector.stop().await;
    }

    #[traced_test]
    #[tokio::test]
    async fn an_add_dropped_while_it_waits_for_the_old_task_leaves_the_next_add_a_fresh_start() {
        let collector = Arc::new(new_collector());
        let first = unconnected_grpc_worker();
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        let old = Arc::downgrade(&first);
        drop(first);

        let second = unconnected_grpc_worker();
        {
            let mut add =
                std::pin::pin!(collector.on_worker_added(&second, SubscriptionKind::Loads));
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                std::future::Future::poll(add.as_mut(), &mut cx).is_pending(),
                "the restart waits for the old task to end"
            );
        }
        assert!(logs_contain(
            "Restarting KV event subscription for a re-registered worker"
        ));
        wait_until(
            "the old task ends on its own and releases its object",
            || old.upgrade().is_none(),
        )
        .await;

        collector
            .on_worker_added(&second, SubscriptionKind::Loads)
            .await;
        logs_assert(|lines: &[&str]| {
            let count = |needle: &str| lines.iter().filter(|line| line.contains(needle)).count();
            match (
                count("Restarting KV event subscription"),
                count("Starting KV event subscription"),
            ) {
                (1, 2) => Ok(()),
                other => Err(format!(
                    "{other:?} restarts and starts; one restart and two starts expected"
                )),
            }
        });
        collector.stop().await;
    }

    /// The removal permits are the process's: held here, they hold the old task at its last word to
    /// the sink.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_same_url_re_add_waits_for_the_old_tasks_end() {
        let host = Arc::new(RecordingHost::default());
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:10");
        let url = worker.url().to_string();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;

        let permits = SINK_REMOVAL_PERMITS
            .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
            .await
            .expect("the removal semaphore is open");
        #[expect(
            clippy::disallowed_methods,
            reason = "the removal and the re-add are awaited below"
        )]
        let removal = tokio::spawn({
            let collector = Arc::clone(&collector);
            let url = url.clone();
            async move { collector.on_worker_removed(&url).await }
        });
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!removal.is_finished(), "the removal waits for the old task");
        #[expect(
            clippy::disallowed_methods,
            reason = "the removal and the re-add are awaited below"
        )]
        let re_add = tokio::spawn({
            let collector = Arc::clone(&collector);
            let worker = Arc::clone(&worker);
            async move {
                collector
                    .on_worker_added(&worker, SubscriptionKind::Events)
                    .await;
            }
        });
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!re_add.is_finished(), "the re-add waits for the old task");
        assert_eq!(host.calls().len(), 2, "the host hears nothing meanwhile");

        drop(permits);
        removal.await.expect("removal task");
        re_add.await.expect("re-add task");
        assert_eq!(
            host.calls()[..4],
            [
                "enroll unknown grpc://127.0.0.1:10",
                "open unknown grpc://127.0.0.1:10",
                "model_left unknown",
                "enroll unknown grpc://127.0.0.1:10",
            ]
        );
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_dropped_removal_leaves_its_reservation_to_the_task() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:11");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        let (reserved, _) = collector.slot_ids(url).await;

        let permits = SINK_REMOVAL_PERMITS
            .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
            .await
            .expect("the removal semaphore is open");
        let removal =
            tokio::time::timeout(Duration::from_millis(200), collector.on_worker_removed(url))
                .await;
        assert!(
            removal.is_err(),
            "the removal was still waiting for the old task"
        );
        assert_eq!(
            collector.slot_ids(url).await,
            (None, reserved),
            "the reservation stands while the old task has not ended"
        );
        assert_eq!(host.calls().len(), 2, "the host hears nothing meanwhile");

        drop(permits);
        wait_until("the old task lifts its reservation", || {
            host.calls().len() == 3
        })
        .await;
        assert_eq!(host.calls()[2], "model_left unknown");
        assert_eq!(collector.slot_ids(url).await, (None, None));
    }

    #[tokio::test]
    async fn an_add_behind_a_dead_reservation_tells_the_host_the_model_left() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:7");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        let (stranded, _) = collector.slot_ids(url).await;
        collector.strand_reservation(url).await;
        assert_eq!(collector.slot_ids(url).await, (None, stranded));

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        assert!(
            active.is_some_and(|id| Some(id) != stranded),
            "the add starts a stream of its own"
        );
        assert_eq!(removing, None, "the add lifted the dead reservation");
        assert_eq!(
            host.calls()[..4],
            [
                "enroll unknown grpc://127.0.0.1:7",
                "open unknown grpc://127.0.0.1:7",
                "model_left unknown",
                "enroll unknown grpc://127.0.0.1:7",
            ]
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn an_add_behind_a_dead_reservation_keeps_a_model_another_worker_feeds() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let stays = unconnected_grpc_worker_at("grpc://127.0.0.1:8");
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:9");
        let url = worker.url();
        collector
            .on_worker_added(&stays, SubscriptionKind::Events)
            .await;
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("both tasks open their places", || host.calls().len() == 4).await;
        collector.strand_reservation(url).await;

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let (active, removing) = collector.slot_ids(url).await;
        assert!(active.is_some(), "the add starts a stream of its own");
        assert_eq!(removing, None, "the add lifted the dead reservation");
        let calls = host.calls();
        assert!(
            !calls.iter().any(|call| call.starts_with("model_left")),
            "another worker still feeds the model: {calls:?}"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn a_task_that_ends_by_itself_marks_its_slot_ended() {
        let host = Arc::new(RecordingHost {
            refuses_open: true,
            ..Default::default()
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:15");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let mut marked = false;
        for _ in 0..200 {
            marked = matches!(
                collector.worker_handles.lock().await.get(url),
                Some(Slot::Active(sub)) if sub.ended
            );
            if marked {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            marked,
            "the task marks its active slot on its own lift turn"
        );
        collector.on_worker_removed(url).await;
        assert_eq!(collector.slot_ids(url).await, (None, None));
    }

    #[tokio::test]
    async fn a_removal_behind_a_task_past_its_lift_frees_the_slot_on_its_first_turn() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:16");
        let url = worker.url();
        let (shutdown_tx, _shutdown_rx) = oneshot::channel();
        // The sender is held to the case's end: the channel stays open.
        let (_done_tx, done) = watch::channel(());
        #[expect(
            clippy::disallowed_methods,
            reason = "the case's stand-in for a subscription's task ends at once"
        )]
        let handle = tokio::spawn(async {});
        let mut handles = collector.worker_handles.lock().await;
        handles.join(url, &worker, "m".to_string(), SubscriptionKind::Events);
        handles.insert(
            url.to_string(),
            Slot::Active(WorkerSubscription {
                id: NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed),
                handle,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Events,
                worker_url: url.to_string(),
                roster: Weak::new(),
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
                unavailable: metrics::Gauge::noop(),
                started: Arc::new(AtomicBool::new(true)),
                drained_members: Arc::default(),
                ended: true,
                streamless: false,
            }),
        );
        handles.leave(url, url);
        let start = collector.start();
        let taken = KvEventCollector::<RecordingHost>::begin_removal(&mut handles, &start, url);
        assert!(taken.is_some(), "the removal takes the subscription out");
        assert!(
            handles.get(url).is_none(),
            "no reservation is left behind a task past its lift"
        );
        assert!(
            !handles.holds(url, &worker),
            "the member left with its stream"
        );
        assert_eq!(host.calls(), ["model_left m"]);
    }

    #[tokio::test]
    async fn a_removal_behind_a_task_short_of_its_lift_lifts_after_its_wait() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:20");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;

        let sub = {
            let mut handles = collector.worker_handles.lock().await;
            handles.leave(url, url);
            KvEventCollector::<RecordingHost>::begin_removal(&mut handles, &collector.start(), url)
        }
        .expect("the removal takes the subscription out");
        assert_eq!(collector.slot_ids(url).await, (None, Some(sub.id)));
        sub.handle.abort();
        collector.finish_removal(url, Settled::Stop(sub)).await;

        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert_eq!(
            host.calls().last().map(String::as_str),
            Some("model_left unknown"),
            "the remover's lift tells the host"
        );
    }

    #[tokio::test]
    async fn a_model_leaves_with_its_last_reservation() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let urls = ["grpc://127.0.0.1:21", "grpc://127.0.0.1:22"];
        let (_first_tx, first_done) = watch::channel(());
        let (_second_tx, second_done) = watch::channel(());
        let mut handles = collector.worker_handles.lock().await;
        let mut ids = Vec::new();
        for (url, done) in urls.into_iter().zip([first_done, second_done]) {
            let id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
            ids.push(id);
            handles.insert(
                url.to_string(),
                Slot::Removing(Reservation {
                    id,
                    done,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Events,
                    runtime: None,
                    worker_url: url.to_string(),
                    unavailable: metrics::Gauge::noop(),
                    departing: Vec::new(),
                    retiring: Vec::new(),
                    _retained: None,
                    pending_upgrade: None,
                    drained_members: Vec::new(),
                }),
            );
        }

        let start = collector.start();
        KvEventCollector::<RecordingHost>::lift_reservation(&mut handles, &start, urls[0], ids[0]);
        assert!(
            host.calls().is_empty(),
            "the model keeps a subscription that is still leaving"
        );
        KvEventCollector::<RecordingHost>::lift_reservation(&mut handles, &start, urls[1], ids[1]);
        assert_eq!(host.calls(), ["model_left m"]);
    }

    #[tokio::test]
    async fn a_lift_turn_behind_a_later_subscription_marks_nothing() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:23");
        let url = worker.url();
        let old = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        collector
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        let (later, _) = collector.slot_ids(url).await;
        assert!(later.is_some(), "the later subscription is active");

        KvEventCollector::<RecordingHost>::lift_turn(
            &collector.start(),
            url,
            old,
            false,
            &OnceLock::new(),
            None,
        )
        .await;

        assert!(
            matches!(
                collector.worker_handles.lock().await.get(url),
                Some(Slot::Active(sub)) if !sub.ended
            ),
            "the old task leaves the later subscription unmarked"
        );
        assert_eq!(collector.slot_ids(url).await, (later, None));
        collector.on_worker_removed(url).await;
    }

    #[tokio::test]
    async fn a_slot_holds_its_worker_from_the_add_to_the_removals_first_turn() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:32");
        let url = worker.url();
        collector
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        let mut handles = collector.worker_handles.lock().await;
        assert!(handles.holds(url, &worker), "the add files its worker");
        assert!(
            !handles.holds(url, &unconnected_grpc_worker_at(url)),
            "another object under the URL is not the member"
        );

        let left = handles.leave(url, url).map(|m| (url, m));
        let start = collector.start();
        let settled = KvEventCollector::<RecordingHost>::settle(&mut handles, &start, url, left);
        let Settled::Stop(sub) = settled else {
            panic!("the removal takes the subscription out");
        };
        assert!(
            !handles.holds(url, &worker),
            "the member left with its stream"
        );
        assert!(
            matches!(handles.get(url), Some(Slot::Removing(held)) if held.id == sub.id),
            "the reservation stands alone"
        );
        drop(handles);
        collector.finish_removal(url, Settled::Stop(sub)).await;
        assert_eq!(collector.slot_ids(url).await, (None, None));
    }

    /// The one place that starts a slot's task reads the slot's member for
    /// what to stream, and takes nothing of the collector but what a task
    /// holds: the slots, the host, the load sink, the registry, the channel
    /// of freed places and the stopped flag. A slot with no member, or with
    /// one whose object is gone, starts nothing.
    #[tokio::test]
    async fn a_slots_task_starts_from_its_member_alone() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:33");
        let url = worker.url();
        let start = |handles: &mut Slots<Slot>| {
            KvEventCollector::<RecordingHost>::spawn_slot_task(handles, &collector.start(), url);
        };
        {
            let mut handles = collector.worker_handles.lock().await;
            start(&mut handles);
            assert!(handles.get(url).is_none(), "no member, no task");

            let gone = unconnected_grpc_worker_at(url);
            handles.join(url, &gone, "m".to_string(), SubscriptionKind::Events);
            drop(gone);
            start(&mut handles);
            assert!(handles.get(url).is_none(), "no object, no task");
            assert!(host.calls().is_empty(), "the host hears of no stream");

            handles.join(url, &worker, "m".to_string(), SubscriptionKind::Events);
            start(&mut handles);
            assert!(
                matches!(
                    handles.get(url),
                    Some(Slot::Active(sub)) if sub.model_id == "m" && sub.kind == SubscriptionKind::Events
                ),
                "the member's stream is in the slot"
            );
        }
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        collector.on_worker_removed(url).await;
        assert_eq!(
            host.calls(),
            [
                "enroll m grpc://127.0.0.1:33",
                "open m grpc://127.0.0.1:33",
                "model_left m",
            ],
            "the task lives and ends as one an add started"
        );
        assert_eq!(collector.slot_ids(url).await, (None, None));
    }

    /// The rank workers of a data-parallel gRPC engine share one slot and one
    /// stream, whether they ask for load records or KV events: four ranks get
    /// one subscribe call.
    #[tokio::test(start_paused = true)]
    async fn a_data_parallel_engine_gets_one_stream() {
        use crate::test_support::{Script, ScriptedEngine};

        for (kind, address) in [
            (SubscriptionKind::Loads, "grpc://127.0.0.1:34"),
            (SubscriptionKind::Events, "grpc://127.0.0.1:35"),
        ] {
            let engine = ScriptedEngine::new(Script::Open);
            let collector = new_collector();
            let ranks: Vec<_> = (0..4)
                .map(|rank| engine.rank_worker(address, rank, 4))
                .collect();
            for worker in &ranks {
                collector.on_worker_added(worker, kind).await;
            }
            tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
                .await
                .expect("the engine's task subscribes");
            // The stream stays open: no task subscribes a second time. The wait
            // is past any reconnect delay, and costs no time on a paused clock.
            tokio::time::sleep(Duration::from_secs(10)).await;
            assert_eq!(
                engine.calls().len(),
                1,
                "{kind:?}: subscribe calls for the engine's four ranks"
            );
            let mut ids = std::collections::HashSet::new();
            for worker in &ranks {
                let (active, removing) = collector.slot_ids(worker.url()).await;
                ids.insert(active.expect("each rank reads the stream of its slot"));
                assert_eq!(removing, None);
                assert!(
                    !collector.task_ended(worker.url()).await,
                    "{kind:?}: each rank's task still runs"
                );
            }
            assert_eq!(ids.len(), 1, "{kind:?}: one slot for the four ranks");
            collector.stop().await;
        }
    }

    #[tokio::test]
    async fn a_stop_tells_the_host_of_no_model() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:12");
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        collector.stop().await;
        assert_eq!(collector.slot_ids(worker.url()).await, (None, None));
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:12",
                "open unknown grpc://127.0.0.1:12",
            ],
            "a stop asks the host nothing"
        );
    }

    #[tokio::test]
    async fn an_add_after_a_stop_starts_nothing() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.stop().await;
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:17");
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        assert_eq!(collector.slot_ids(worker.url()).await, (None, None));
        assert!(
            host.calls().is_empty(),
            "a stopped collector asks the host nothing"
        );
    }

    #[tokio::test]
    async fn an_add_that_waited_through_a_stop_starts_nothing() {
        let collector = new_collector();
        let url = "grpc://127.0.0.1:18";
        let first = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&first, SubscriptionKind::Loads)
            .await;
        let (old, _) = collector.slot_ids(url).await;
        assert!(old.is_some(), "the first object's stream is active");

        let second = unconnected_grpc_worker_at(url);
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        let mut restart =
            std::pin::pin!(collector.on_worker_added(&second, SubscriptionKind::Loads));
        assert!(
            std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
            "the restart's first turn ends in its wait for the old task"
        );
        assert_eq!(collector.slot_ids(url).await, (None, old));

        collector.stop().await;
        restart.await;
        assert_eq!(
            collector.slot_ids(url).await,
            (None, None),
            "the add starts nothing behind the stop"
        );
    }

    #[tokio::test]
    async fn a_stop_waits_for_the_task_of_a_removal_under_way() {
        let collector = new_collector();
        let (done_tx, done) = watch::channel(());
        collector.worker_handles.lock().await.insert(
            "grpc://127.0.0.1:19".to_string(),
            Slot::Removing(Reservation {
                id: NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed),
                done,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Loads,
                runtime: None,
                worker_url: "grpc://127.0.0.1:19".to_string(),
                unavailable: metrics::Gauge::noop(),
                departing: Vec::new(),
                retiring: Vec::new(),
                _retained: None,
                pending_upgrade: None,
                drained_members: Vec::new(),
            }),
        );

        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        let mut stop = std::pin::pin!(collector.stop());
        assert!(
            std::future::Future::poll(stop.as_mut(), &mut cx).is_pending(),
            "the stop waits for the task of the removal under way"
        );
        drop(done_tx);
        stop.await;
    }

    #[tokio::test]
    async fn a_dropped_collector_tells_the_host_of_no_model() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:13");
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("the task opens its place", || host.calls().len() == 2).await;
        drop(collector);
        wait_until("the aborted task lets go of the host", || {
            Arc::strong_count(&host) == 1
        })
        .await;
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:13",
                "open unknown grpc://127.0.0.1:13",
            ],
            "a drop asks the host nothing"
        );
    }

    /// An open the host skips is final for the worker object: the slot stays
    /// taken and a second add of the same object asks the host nothing. A new
    /// object under the URL is a new registration: the model leaves with
    /// the old subscription, then the new one enrolls and asks to open.
    #[tokio::test]
    async fn a_skipped_open_is_final_for_the_worker_object() {
        let host = Arc::new(RecordingHost {
            refuses_open: true,
            ..Default::default()
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        let url = "grpc://127.0.0.1:14";
        let refused = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&refused, SubscriptionKind::Events)
            .await;
        wait_until("the host skips the open", || host.calls().len() == 2).await;
        collector
            .on_worker_added(&refused, SubscriptionKind::Events)
            .await;
        assert_eq!(
            host.calls().len(),
            2,
            "the same object is not offered again"
        );

        let next = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&next, SubscriptionKind::Events)
            .await;
        wait_until("the new object asks to open", || host.calls().len() == 5).await;
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:14",
                "open unknown grpc://127.0.0.1:14",
                "model_left unknown",
                "enroll unknown grpc://127.0.0.1:14",
                "open unknown grpc://127.0.0.1:14",
            ]
        );
    }

    #[tokio::test]
    async fn stopping_an_empty_collector_is_a_no_op() {
        let collector = new_collector();
        collector.stop().await;
    }

    #[tokio::test]
    async fn removing_an_unknown_worker_is_a_no_op() {
        let collector = new_collector();
        collector.on_worker_removed("http://nonexistent:8000").await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_non_streaming_http_replacement_clears_runtime_kv_subscription_flags() {
        for (url, refuses_open) in [
            ("grpc://127.0.0.1:24", true),
            ("grpc://127.0.0.1:25", false),
        ] {
            let host = Arc::new(RecordingHost {
                refuses_open,
                ..RecordingHost::default()
            });
            let collector = Arc::new(KvEventCollector::new(host));
            let registry = Arc::new(WorkerRegistry::new());
            collector.set_worker_registry(&registry);

            let grpc = unconnected_grpc_worker_at(url);
            registry
                .register(Arc::clone(&grpc))
                .expect("first registration");
            collector
                .on_worker_added(&grpc, SubscriptionKind::Events)
                .await;
            if refuses_open {
                for _ in 0..200 {
                    if collector.task_ended(url).await {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                assert!(collector.task_ended(url).await, "task should have ended");
            }
            let grpc_rt = grpc.runtime_state().expect("runtime");
            grpc_rt.set_kv_events_unavailable(true);

            let http: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Http)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            );
            registry.register_or_replace(Arc::clone(&http));
            let http_rt = http.runtime_state().expect("runtime");
            assert!(
                Arc::ptr_eq(&grpc_rt, &http_rt),
                "same-URL replacement shares WorkerRuntime"
            );

            collector.on_worker_added_without_stream(&http).await;
            let totals = http_rt.kv_event_totals().expect("stats initialized");
            assert!(
                !totals.events_subscribed,
                "refuses_open={refuses_open}: non-streaming replacement must clear events_subscribed"
            );
            assert!(
                !totals.unavailable,
                "refuses_open={refuses_open}: non-streaming replacement must clear unavailable"
            );
            collector.stop().await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn open_loads_only_streams_pushed_loads_and_skip_starts_no_stream() {
        use std::time::Instant;

        use tokio::sync::mpsc;

        use crate::{
            common_proto::EngineLoad,
            test_support::{Script, ScriptedEngine},
        };

        struct HeardLoads(mpsc::UnboundedSender<u32>);

        impl PushedLoadSink for HeardLoads {
            fn push_load(
                self: Arc<Self>,
                _worker: &Arc<dyn Worker>,
                _dp_rank: i32,
                record: &EngineLoad,
                _received_at: Instant,
            ) {
                let _ = self.0.send(record.running_requests);
            }

            fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
        }

        let load_batch = KvEventBatch {
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: 9,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let loads_engine = Arc::new(ScriptedEngine::new(Script::StreamOpen(vec![Ok(
            load_batch,
        )])));
        let loads_worker = loads_engine.worker("grpc://127.0.0.1:26");
        let (tx, mut rx) = mpsc::unbounded_channel();
        let sink = Arc::new(HeardLoads(tx));

        let host = Arc::new(RecordingHost {
            loads_only_open: true,
            ..RecordingHost::default()
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_load_sink(&sink);
        collector
            .on_worker_added(&loads_worker, SubscriptionKind::Events)
            .await;

        let running = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("LoadsOnly starts a loads-only stream")
            .expect("channel stays open");
        assert_eq!(running, 9);
        let calls: Vec<bool> = loads_engine
            .calls()
            .into_iter()
            .map(|(request, _)| request.loads_only)
            .collect();
        assert_eq!(calls, [true], "only a loads_only stream is requested");
        collector.on_worker_removed(loads_worker.url()).await;
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:26",
                "open unknown grpc://127.0.0.1:26",
                "model_left unknown",
            ]
        );

        let skip_engine = Arc::new(ScriptedEngine::new(Script::Open));
        let skip_worker = skip_engine.worker("grpc://127.0.0.1:27");
        let skip_host = Arc::new(RecordingHost {
            refuses_open: true,
            ..RecordingHost::default()
        });
        let skip_collector = KvEventCollector::new(Arc::clone(&skip_host));
        skip_collector.set_load_sink(&sink);
        let opened = skip_host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        skip_collector
            .on_worker_added(&skip_worker, SubscriptionKind::Events)
            .await;
        tokio::time::timeout(Duration::from_secs(2), opened)
            .await
            .expect("Skip host open called");
        skip_collector.on_worker_removed(skip_worker.url()).await;
        assert!(
            skip_engine.calls().is_empty(),
            "Skip must not start any gRPC stream"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_relay_reopens_events_and_clears_unavailable_after_loads_stream_reconnects() {
        use std::{
            sync::atomic::{AtomicUsize, Ordering},
            time::Instant,
        };

        use tokio::sync::mpsc;
        use tonic::Status;

        use crate::{
            common_proto::{kv_cache_event, EngineLoad, KvBlock, KvBlocksStored, KvCacheEvent},
            test_support::{Script, ScriptedEngine},
        };

        struct HeardLoads(mpsc::UnboundedSender<u32>);

        impl PushedLoadSink for HeardLoads {
            fn push_load(
                self: Arc<Self>,
                _worker: &Arc<dyn Worker>,
                _dp_rank: i32,
                record: &EngineLoad,
                _received_at: Instant,
            ) {
                let _ = self.0.send(record.running_requests);
            }

            fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
        }

        struct RecordingSink {
            admitted: mpsc::UnboundedSender<(usize, u64)>,
            removed: mpsc::UnboundedSender<usize>,
        }

        impl KvEventSink for RecordingSink {
            type Batch = KvEventBatch;
            type Id = usize;

            fn admit(
                &self,
                id: usize,
                _rank: u16,
                facts: BatchFacts,
                _batch: &KvEventBatch,
            ) -> BatchOutcome {
                let _ = self.admitted.send((id, facts.sequence));
                BatchOutcome::Applied
            }

            fn reconnected(&self, _id: usize) {}
            fn resync(&self, _id: usize, _rank: Option<u16>, _reason: ResyncReason) {}
            fn cursor(&self, _id: usize, _rank: u16) -> Option<KvCursor> {
                None
            }
            fn removed(&self, id: usize) {
                let _ = self.removed.send(id);
            }
            fn block_size(&self, _model: &str) -> Option<u32> {
                None
            }
            fn set_block_size(&self, _model: &str, _size: u32) {}
        }

        struct ReopeningHost {
            next_id: AtomicUsize,
            sink: Arc<RecordingSink>,
        }

        impl KvEventHost for ReopeningHost {
            type Sink = RecordingSink;
            type Ticket = ();

            fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) {}

            fn open(
                &self,
                (): (),
                _worker: &Arc<dyn Worker>,
                _model: &str,
            ) -> Option<KvEventFeed<RecordingSink>> {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
                Some((Arc::clone(&self.sink), id))
            }
        }

        let load_batch = KvEventBatch {
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: 11,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let event_batch = KvEventBatch {
            sequence_number: 1,
            events: vec![KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                    blocks: vec![KvBlock {
                        block_hash: 1,
                        token_ids: vec![0, 1, 2, 3],
                        block_size: 4,
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
            }],
            ..Default::default()
        };
        let engine = Arc::new(ScriptedEngine::new(Script::Sequence(vec![
            Script::Refuse(Status::failed_precondition(
                "SubscribeKvEvents: the relay for tcp://127.0.0.1:5557 is down",
            )),
            Script::Stream(vec![
                Ok(load_batch),
                Err(Status::unavailable("servicer restarting")),
            ]),
            Script::StreamOpen(vec![Ok(event_batch)]),
        ])));
        let worker = engine.worker("grpc://127.0.0.1:28");

        let (load_tx, mut load_rx) = mpsc::unbounded_channel();
        let (admit_tx, mut admit_rx) = mpsc::unbounded_channel();
        let (removed_tx, mut removed_rx) = mpsc::unbounded_channel();
        let host = Arc::new(ReopeningHost {
            next_id: AtomicUsize::new(0),
            sink: Arc::new(RecordingSink {
                admitted: admit_tx,
                removed: removed_tx,
            }),
        });
        let collector = KvEventCollector::new(host);
        let load_sink = Arc::new(HeardLoads(load_tx));
        collector.set_load_sink(&load_sink);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;

        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), load_rx.recv())
                .await
                .expect("loads-only fallback delivers load while relay is down")
                .expect("load channel open"),
            11
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), removed_rx.recv())
                .await
                .expect("initial failed feed removed from sink")
                .expect("removed channel open"),
            1
        );

        let (feed_id, seq) = tokio::time::timeout(Duration::from_secs(5), admit_rx.recv())
            .await
            .expect("restarted servicer reopens events feed and admits batches")
            .expect("admit channel open");
        assert_eq!(feed_id, 2, "fresh event feed opened after servicer restart");
        assert_eq!(seq, 1);

        let calls: Vec<bool> = engine
            .calls()
            .into_iter()
            .map(|(request, _)| request.loads_only)
            .collect();
        assert_eq!(
            calls,
            [false, true, false],
            "events failed -> loads_only -> events reopened on reconnect"
        );
        assert!(
            worker
                .runtime_state()
                .and_then(|state| state.kv_event_totals())
                .is_some_and(|totals| !totals.unavailable),
            "unavailable flag clears once events reconnect"
        );

        collector.on_worker_removed(worker.url()).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unimplemented_stays_on_loads_only_across_reconnects() {
        use std::time::Instant;

        use tokio::sync::mpsc;
        use tonic::Status;

        use crate::{
            common_proto::EngineLoad,
            test_support::{Script, ScriptedEngine},
        };

        struct HeardLoads(mpsc::UnboundedSender<u32>);

        impl PushedLoadSink for HeardLoads {
            fn push_load(
                self: Arc<Self>,
                _worker: &Arc<dyn Worker>,
                _dp_rank: i32,
                record: &EngineLoad,
                _received_at: Instant,
            ) {
                let _ = self.0.send(record.running_requests);
            }

            fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
        }

        let load = |running| KvEventBatch {
            dp_rank: Some(0),
            load: Some(EngineLoad {
                running_requests: running,
                load_only: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let engine = Arc::new(ScriptedEngine::new(Script::Sequence(vec![
            Script::Refuse(Status::unimplemented("KV cache events not enabled")),
            Script::Stream(vec![
                Ok(load(17)),
                Err(Status::unavailable("transient disconnect")),
            ]),
            Script::StreamOpen(vec![Ok(load(23))]),
        ])));
        let worker = engine.worker("grpc://127.0.0.1:29");
        let (tx, mut rx) = mpsc::unbounded_channel();
        let sink = Arc::new(HeardLoads(tx));

        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_load_sink(&sink);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;

        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), rx.recv())
                .await
                .expect("first loads-only stream delivers load")
                .expect("channel open"),
            17
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .expect("reconnected loads-only stream delivers load")
                .expect("channel open"),
            23
        );
        let calls: Vec<bool> = engine
            .calls()
            .into_iter()
            .map(|(request, _)| request.loads_only)
            .collect();
        assert_eq!(
            calls,
            [false, true, true],
            "UNIMPLEMENTED stays on loads_only across reconnects without re-probing events"
        );
        assert!(
            worker
                .runtime_state()
                .and_then(|state| state.kv_event_totals())
                .is_some_and(|totals| totals.unavailable),
            "UNIMPLEMENTED leaves unavailable raised"
        );
        collector.on_worker_removed(worker.url()).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropping_collector_during_re_enroll_stops_the_task_without_reopening() {
        use std::{
            sync::{
                atomic::{AtomicUsize, Ordering},
                mpsc as std_mpsc,
            },
            time::Instant,
        };

        use tonic::Status;

        use crate::{
            common_proto::EngineLoad,
            test_support::{Script, ScriptedEngine},
        };

        struct IgnoredLoads;

        impl PushedLoadSink for IgnoredLoads {
            fn push_load(
                self: Arc<Self>,
                _worker: &Arc<dyn Worker>,
                _dp_rank: i32,
                _record: &EngineLoad,
                _received_at: Instant,
            ) {
            }

            fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
        }

        struct BlockingReEnrollHost {
            enroll_calls: AtomicUsize,
            open_calls: Arc<AtomicUsize>,
            re_enroll_entered: parking_lot::Mutex<Option<oneshot::Sender<()>>>,
            re_enroll_release: parking_lot::Mutex<Option<std_mpsc::Receiver<()>>>,
            _host_dropped: watch::Sender<()>,
        }

        impl KvEventHost for BlockingReEnrollHost {
            type Sink = NullSink;
            type Ticket = ();

            fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) {
                if self.enroll_calls.fetch_add(1, Ordering::SeqCst) == 1 {
                    if let Some(entered) = self.re_enroll_entered.lock().take() {
                        let _ = entered.send(());
                    }
                    if let Some(release) = self.re_enroll_release.lock().take() {
                        let _ = release.recv();
                    }
                }
            }

            fn open(
                &self,
                (): (),
                _worker: &Arc<dyn Worker>,
                _model: &str,
            ) -> Option<KvEventFeed<NullSink>> {
                self.open_calls.fetch_add(1, Ordering::SeqCst);
                Some((Arc::new(NullSink), ()))
            }
        }

        let engine = Arc::new(ScriptedEngine::new(Script::Sequence(vec![
            Script::Refuse(Status::failed_precondition("relay down")),
            Script::Stream(vec![Err(Status::unavailable("servicer restarting"))]),
            Script::StreamOpen(Vec::new()),
        ])));
        let worker = engine.worker("grpc://127.0.0.1:30");

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = std_mpsc::channel();
        let (dropped_tx, mut dropped_rx) = watch::channel(());
        let open_calls = Arc::new(AtomicUsize::new(0));
        let host = Arc::new(BlockingReEnrollHost {
            enroll_calls: AtomicUsize::new(0),
            open_calls: Arc::clone(&open_calls),
            re_enroll_entered: parking_lot::Mutex::new(Some(entered_tx)),
            re_enroll_release: parking_lot::Mutex::new(Some(release_rx)),
            _host_dropped: dropped_tx,
        });
        let collector = KvEventCollector::new(host);
        let load_sink = Arc::new(IgnoredLoads);
        collector.set_load_sink(&load_sink);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;

        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("task enters re-enroll under slot lock")
            .expect("re-enroll signal sent");

        // Drop runs while the task holds the slot lock inside `enroll`, so `try_lock` fails.
        drop(collector);
        let _ = release_tx.send(());

        tokio::time::timeout(Duration::from_secs(2), dropped_rx.changed())
            .await
            .expect("task exits after collector drops during re-enroll")
            .expect_err("host drops once task exits");

        assert_eq!(
            open_calls.load(Ordering::SeqCst),
            1,
            "task must not open a second feed after collector drop"
        );
        assert_eq!(
            engine.calls().len(),
            2,
            "task must not reopen a third stream after collector drop"
        );
        drop(load_sink);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_failed_relay_without_load_sink_reopens_events_until_recovery() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use tokio::sync::mpsc;
        use tonic::Status;

        use crate::{
            common_proto::{kv_cache_event, KvBlock, KvBlocksStored, KvCacheEvent},
            test_support::{Script, ScriptedEngine},
        };

        struct RecordingSink {
            admitted: mpsc::UnboundedSender<(usize, u64)>,
            removed: mpsc::UnboundedSender<usize>,
        }

        impl KvEventSink for RecordingSink {
            type Batch = KvEventBatch;
            type Id = usize;

            fn admit(
                &self,
                id: usize,
                _rank: u16,
                facts: BatchFacts,
                _batch: &KvEventBatch,
            ) -> BatchOutcome {
                let _ = self.admitted.send((id, facts.sequence));
                BatchOutcome::Applied
            }

            fn reconnected(&self, _id: usize) {}
            fn resync(&self, _id: usize, _rank: Option<u16>, _reason: ResyncReason) {}
            fn cursor(&self, _id: usize, _rank: u16) -> Option<KvCursor> {
                None
            }
            fn removed(&self, id: usize) {
                let _ = self.removed.send(id);
            }
            fn block_size(&self, _model: &str) -> Option<u32> {
                None
            }
            fn set_block_size(&self, _model: &str, _size: u32) {}
        }

        struct ReopeningHost {
            next_id: AtomicUsize,
            sink: Arc<RecordingSink>,
        }

        impl KvEventHost for ReopeningHost {
            type Sink = RecordingSink;
            type Ticket = ();

            fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) {}

            fn open(
                &self,
                (): (),
                _worker: &Arc<dyn Worker>,
                _model: &str,
            ) -> Option<KvEventFeed<RecordingSink>> {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
                Some((Arc::clone(&self.sink), id))
            }
        }

        let event_batch = KvEventBatch {
            sequence_number: 1,
            events: vec![KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                    blocks: vec![KvBlock {
                        block_hash: 1,
                        token_ids: vec![0, 1, 2, 3],
                        block_size: 4,
                        ..Default::default()
                    }],
                    ..Default::default()
                })),
            }],
            ..Default::default()
        };
        let engine = Arc::new(ScriptedEngine::new(Script::Sequence(vec![
            Script::Refuse(Status::failed_precondition("relay down 1")),
            Script::Refuse(Status::failed_precondition("relay down 2")),
            Script::StreamOpen(vec![Ok(event_batch)]),
        ])));
        let worker = engine.worker("grpc://127.0.0.1:31");

        let (admit_tx, mut admit_rx) = mpsc::unbounded_channel();
        let (removed_tx, mut removed_rx) = mpsc::unbounded_channel();
        let host = Arc::new(ReopeningHost {
            next_id: AtomicUsize::new(0),
            sink: Arc::new(RecordingSink {
                admitted: admit_tx,
                removed: removed_tx,
            }),
        });
        let collector = KvEventCollector::new(host);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;

        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), removed_rx.recv())
                .await
                .expect("first failed feed removed")
                .expect("removed channel open"),
            1
        );
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), removed_rx.recv())
                .await
                .expect("second failed feed removed")
                .expect("removed channel open"),
            2
        );
        let (feed_id, seq) = tokio::time::timeout(Duration::from_secs(5), admit_rx.recv())
            .await
            .expect("third reopened feed admits batch")
            .expect("admit channel open");
        assert_eq!((feed_id, seq), (3, 1));
        assert!(
            worker
                .runtime_state()
                .and_then(|state| state.kv_event_totals())
                .is_some_and(|totals| !totals.unavailable),
            "unavailable clears once events reconnect"
        );
        collector.on_worker_removed(worker.url()).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn on_worker_added_without_stream_retires_an_inherited_engine_wedge() {
        use crate::{health::liveness, identity::basic::StallReason};

        for had_stream in [true, false] {
            let url = if had_stream {
                "grpc://no-stream-had.invalid:9000"
            } else {
                "grpc://no-stream-none.invalid:9000"
            };
            let host = Arc::new(RecordingHost::default());
            let collector = Arc::new(KvEventCollector::new(host));
            let registry = Arc::new(WorkerRegistry::new());
            collector.set_worker_registry(&registry);

            let first = unconnected_grpc_worker_at(url);
            registry.register(Arc::clone(&first)).expect("registered");
            if had_stream {
                collector
                    .on_worker_added(&first, SubscriptionKind::Events)
                    .await;
            }
            let rt = first.runtime_state().expect("runtime");
            liveness::on_load_report(
                &first,
                Some(rt.as_ref()),
                0,
                Some(Duration::from_secs(5)),
                true,
                None,
            );
            assert_eq!(first.stall_reason(), Some(StallReason::Wedged));
            assert!(rt.engine_stalled());

            let second = unconnected_grpc_worker_at(url);
            registry.register_or_replace(Arc::clone(&second));
            collector.on_worker_added_without_stream(&second).await;
            assert_eq!(
                second.stall_reason(),
                None,
                "had_stream={had_stream}: disabling the stream lifts an idle engine wedge"
            );
            assert!(
                !rt.engine_stalled(),
                "had_stream={had_stream}: disabling the stream clears engine_stalled"
            );
            collector.stop().await;
        }
    }

    #[tokio::test]
    async fn an_add_without_a_stream_retires_the_pushed_loads_of_the_stream_it_ends() {
        use crate::health::liveness;

        // A removal that comes in behind the replacement ends the stream ahead of the add.
        for removed_first in [false, true] {
            let registry = Arc::new(WorkerRegistry::new());
            let sink = Arc::new(CountingRetireSink(parking_lot::Mutex::new(Vec::new())));
            let collector = new_collector();
            collector.set_worker_registry(&registry);
            collector.set_load_sink(&sink);

            let url = "grpc://no-stream-pushed.invalid:9000";
            let first = unconnected_grpc_worker_at(url);
            registry.register(Arc::clone(&first)).expect("registered");
            collector
                .on_worker_added(&first, SubscriptionKind::Loads)
                .await;
            let runtime = first.runtime_state().expect("runtime");
            runtime.note_load_record();

            let second = unconnected_grpc_worker_at(url);
            registry.register_or_replace(Arc::clone(&second));
            assert!(
                Arc::ptr_eq(&runtime, &second.runtime_state().expect("runtime")),
                "the replacement takes over the state of the worker it replaces"
            );
            if removed_first {
                collector.on_worker_removed(url).await;
                assert!(collector.subscribed_urls().await.is_empty());
                assert!(runtime.pushes_load_records());
            }
            collector.on_worker_added_without_stream(&second).await;
            tokio::time::sleep(Duration::from_millis(5)).await;
            let (stall, stale) = (Duration::from_secs(60), Duration::from_millis(1));
            liveness::sweep_with(&second, stall, Duration::ZERO, stale);
            assert_eq!(
                second.stall_reason(),
                None,
                "a worker with no stream is not judged by the records of the one it replaced"
            );
            assert_eq!(sink.0.lock().as_slice(), [url]);
            collector.stop().await;
        }
    }

    #[tokio::test]
    async fn a_dropped_add_without_a_stream_keeps_a_report_that_came_in_behind_its_start() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, test_support::LoadReaders,
            worker::WorkerStatus,
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = new_collector();
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);
        let load = EngineLoad {
            running_requests: 1,
            load_only: true,
            ..Default::default()
        };
        let push = |worker: &Arc<dyn Worker>| {
            monitor.apply_pushed_load(worker, 0, &load, Instant::now());
            monitor.flush_pushed_for_test();
        };
        let kept = |worker: &Arc<dyn Worker>| {
            (
                worker.runtime_state().unwrap().pushes_load_records(),
                monitor.load_snapshot().get(worker.url()).is_some(),
                monitor.has_receipt(worker.url(), 0),
            )
        };

        for (url, newer) in [
            ("grpc://dropped-add-old.invalid:9000", false),
            ("grpc://dropped-add-newer.invalid:9000", true),
        ] {
            let worker = unconnected_grpc_worker_at(url);
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&worker)).expect("registered");
            push(&worker);
            assert_eq!(kept(&worker), (true, true, true));

            let mut retired = collector.deferred_retires.subscribe();
            let slot_guard = collector.worker_handles.lock().await;
            let mut add = Box::pin(collector.on_worker_added_without_stream(&worker));
            let mut cx = Context::from_waker(Waker::noop());
            assert!(add.as_mut().poll(&mut cx).is_pending());
            drop(add);
            if newer {
                push(&worker);
            }
            drop(slot_guard);
            tokio::time::timeout(Duration::from_secs(5), retired.changed())
                .await
                .expect("the deferred cleanup ran")
                .expect("its channel is open");
            assert_eq!(
                kept(&worker),
                (newer, newer, newer),
                "a newer report: {newer}"
            );

            collector.on_worker_added_without_stream(&worker).await;
            assert_eq!(kept(&worker), (false, false, false), "an add that ends");
        }
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn panicking_subscription_task_retires_engine_wedge() {
        use crate::{health::liveness, identity::basic::StallReason};

        struct PanickingHost;

        impl KvEventHost for PanickingHost {
            type Sink = NullSink;
            type Ticket = ();

            fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) {}

            fn open(
                &self,
                _ticket: (),
                _worker: &Arc<dyn Worker>,
                _model: &str,
            ) -> Option<KvEventFeed<NullSink>> {
                panic!("boom");
            }
        }

        let url = "grpc://panic-retire.invalid:9000";
        let collector = Arc::new(KvEventCollector::new(Arc::new(PanickingHost)));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let worker = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&worker)).expect("registered");
        let rt = worker.runtime_state().expect("runtime");
        liveness::on_load_report(
            &worker,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        for _ in 0..200 {
            if collector.task_ended(url).await {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(collector.task_ended(url).await, "panicked task ended");
        assert_eq!(
            worker.stall_reason(),
            None,
            "a panicked stream task must not leave an idle worker wedged"
        );
        assert!(!rt.engine_stalled());
        collector.stop().await;
    }

    struct BlockingSink {
        entered: parking_lot::Mutex<Option<oneshot::Sender<()>>>,
        release: parking_lot::Mutex<Option<sync_mpsc::Receiver<()>>>,
    }

    impl KvEventSink for BlockingSink {
        type Batch = KvEventBatch;
        type Id = ();

        fn admit(&self, (): (), _: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
            BatchOutcome::Skipped
        }

        fn reconnected(&self, (): ()) {}

        fn resync(&self, (): (), _: Option<u16>, _: ResyncReason) {}

        fn cursor(&self, (): (), _: u16) -> Option<KvCursor> {
            None
        }

        fn removed(&self, (): ()) {
            if let Some(tx) = self.entered.lock().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.release.lock().take() {
                let _ = rx.recv_timeout(Duration::from_secs(5));
            }
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn set_block_size(&self, _: &str, _: u32) {}
    }

    struct BlockingHost {
        opened: Arc<AtomicUsize>,
        sink: Arc<BlockingSink>,
    }

    impl KvEventHost for BlockingHost {
        type Sink = BlockingSink;
        type Ticket = ();

        fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) {}

        fn open(
            &self,
            _ticket: (),
            _worker: &Arc<dyn Worker>,
            _model: &str,
        ) -> Option<KvEventFeed<BlockingSink>> {
            self.opened.fetch_add(1, Ordering::AcqRel);
            Some((Arc::clone(&self.sink), ()))
        }
    }

    struct NotifySink {
        entered: tokio::sync::Notify,
        release: parking_lot::Mutex<Option<sync_mpsc::Receiver<()>>>,
        urls: parking_lot::Mutex<Vec<String>>,
        removed_urls: parking_lot::Mutex<Vec<String>>,
    }

    impl KvEventSink for NotifySink {
        type Batch = KvEventBatch;
        type Id = usize;

        fn admit(&self, _: usize, _: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
            BatchOutcome::Skipped
        }

        fn reconnected(&self, _: usize) {}

        fn resync(&self, _: usize, _: Option<u16>, _: ResyncReason) {}

        fn cursor(&self, _: usize, _: u16) -> Option<KvCursor> {
            None
        }

        fn removed(&self, id: usize) {
            if let Some(url) = self.urls.lock().get(id).cloned() {
                self.removed_urls.lock().push(url);
            }
            self.entered.notify_one();
            if let Some(rx) = self.release.lock().take() {
                let _ = rx.recv();
            }
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn set_block_size(&self, _: &str, _: u32) {}
    }

    struct NotifyHost {
        sink: Arc<NotifySink>,
        opened: tokio::sync::Notify,
    }

    impl NotifyHost {
        fn pair() -> (Arc<NotifySink>, Arc<Self>) {
            let sink = Arc::new(NotifySink {
                entered: tokio::sync::Notify::new(),
                release: parking_lot::Mutex::new(None),
                urls: parking_lot::Mutex::new(Vec::new()),
                removed_urls: parking_lot::Mutex::new(Vec::new()),
            });
            let host = Arc::new(Self {
                sink: Arc::clone(&sink),
                opened: tokio::sync::Notify::new(),
            });
            (sink, host)
        }
    }

    impl KvEventHost for NotifyHost {
        type Sink = NotifySink;
        type Ticket = ();

        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}

        fn open(
            &self,
            (): (),
            worker: &Arc<dyn Worker>,
            _: &str,
        ) -> Option<KvEventFeed<NotifySink>> {
            let id = {
                let mut urls = self.sink.urls.lock();
                let id = urls.len();
                urls.push(worker.url().to_string());
                id
            };
            self.opened.notify_waiters();
            Some((Arc::clone(&self.sink), id))
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn canceling_on_worker_added_without_stream_still_retires_engine_wedge() {
        use crate::{health::liveness, identity::basic::StallReason};

        let url = "grpc://cancel-no-stream.invalid:9000";
        let opened = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = Arc::new(BlockingHost {
            opened: Arc::clone(&opened),
            sink: Arc::new(BlockingSink {
                entered: parking_lot::Mutex::new(Some(entered_tx)),
                release: parking_lot::Mutex::new(Some(release_rx)),
            }),
        });
        let collector = Arc::new(KvEventCollector::new(host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);

        let first = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&first)).expect("registered");
        collector
            .on_worker_added(&first, SubscriptionKind::Events)
            .await;
        wait_until("first stream opened", || {
            opened.load(Ordering::Acquire) == 1
        })
        .await;

        let rt = first.runtime_state().expect("runtime");
        liveness::on_load_report(
            &first,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(first.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        assert_eq!(second.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        tokio::select! {
            () = collector.on_worker_added_without_stream(&second) => {
                panic!("teardown should stay blocked in BlockingSink::removed");
            }
            res = entered_rx => {
                res.expect("teardown entered BlockingSink::removed");
            }
        }

        let _ = release_tx.send(());
        for _ in 0..200 {
            if collector.slot_ids(url).await == (None, None) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert_eq!(
            second.stall_reason(),
            None,
            "canceling on_worker_added_without_stream must not leave an idle engine wedge"
        );
        assert!(
            !rt.engine_stalled(),
            "canceling on_worker_added_without_stream must clear engine_stalled"
        );
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn canceling_on_worker_added_restart_still_retires_engine_wedge() {
        use crate::{health::liveness, identity::basic::StallReason};

        let url = "grpc://cancel-restart.invalid:9000";
        let opened = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = Arc::new(BlockingHost {
            opened: Arc::clone(&opened),
            sink: Arc::new(BlockingSink {
                entered: parking_lot::Mutex::new(Some(entered_tx)),
                release: parking_lot::Mutex::new(Some(release_rx)),
            }),
        });
        let collector = Arc::new(KvEventCollector::new(host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);

        let first = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&first)).expect("registered");
        collector
            .on_worker_added(&first, SubscriptionKind::Events)
            .await;
        wait_until("first stream opened", || {
            opened.load(Ordering::Acquire) == 1
        })
        .await;

        let rt = first.runtime_state().expect("runtime");
        liveness::on_load_report(
            &first,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(first.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        assert_eq!(second.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        tokio::select! {
            () = collector.on_worker_added(&second, SubscriptionKind::Events) => {
                panic!("restart teardown should stay blocked in BlockingSink::removed");
            }
            res = entered_rx => {
                res.expect("teardown entered BlockingSink::removed");
            }
        }

        let _ = release_tx.send(());
        for _ in 0..200 {
            if collector.slot_ids(url).await == (None, None) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert_eq!(
            second.stall_reason(),
            None,
            "canceling on_worker_added restart must not leave an idle engine wedge"
        );
        assert!(
            !rt.engine_stalled(),
            "canceling on_worker_added restart must clear engine_stalled"
        );

        collector
            .on_worker_added(&second, SubscriptionKind::Events)
            .await;
        wait_until("second stream opened", || {
            opened.load(Ordering::Acquire) == 2
        })
        .await;
        liveness::on_load_report(
            &second,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(second.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        let third = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&third));
        collector
            .on_worker_added(&third, SubscriptionKind::Events)
            .await;
        wait_until("third stream opened", || {
            opened.load(Ordering::Acquire) == 3
        })
        .await;
        assert_eq!(
            third.stall_reason(),
            Some(StallReason::Wedged),
            "a completed same-backend restart keeps the inherited engine wedge"
        );
        assert!(rt.engine_stalled());
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn canceling_an_add_under_slot_contention_keeps_a_live_streams_wedge() {
        use crate::{health::liveness, identity::basic::StallReason};

        let url = "grpc://cancel-contended.invalid:9000";
        let opened = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = Arc::new(BlockingHost {
            opened: Arc::clone(&opened),
            sink: Arc::new(BlockingSink {
                entered: parking_lot::Mutex::new(Some(entered_tx)),
                release: parking_lot::Mutex::new(Some(release_rx)),
            }),
        });
        let collector = Arc::new(KvEventCollector::new(host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);

        let first = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&first)).expect("registered");
        collector
            .on_worker_added(&first, SubscriptionKind::Events)
            .await;
        wait_until("first stream opened", || {
            opened.load(Ordering::Acquire) == 1
        })
        .await;

        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        let rt = second.runtime_state().expect("runtime");

        let mut add1 = Box::pin(collector.on_worker_added(&second, SubscriptionKind::Events));
        tokio::select! {
            () = &mut add1 => panic!("first restart should wait in BlockingSink::removed"),
            res = entered_rx => res.expect("teardown entered BlockingSink::removed"),
        }

        let _ = release_tx.send(());
        wait_until("first stream reservation lifted", || {
            collector
                .worker_handles
                .try_lock()
                .ok()
                .is_some_and(|handles| {
                    KvEventCollector::<BlockingHost>::ids_under(&handles, url) == (None, None)
                })
        })
        .await;

        collector
            .on_worker_added(&second, SubscriptionKind::Events)
            .await;
        wait_until("second stream opened", || {
            opened.load(Ordering::Acquire) == 2
        })
        .await;

        liveness::on_load_report(
            &second,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(second.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        let mut done = collector.deferred_retires.subscribe();
        let slot_guard = collector.worker_handles.lock().await;
        drop(add1);
        assert_eq!(
            second.stall_reason(),
            Some(StallReason::Wedged),
            "contended drop must not erase a live stream's Wedged veto"
        );
        assert!(rt.engine_stalled());
        drop(slot_guard);
        tokio::time::timeout(Duration::from_secs(5), done.changed())
            .await
            .expect("deferred cleanup finished")
            .expect("deferred retire channel open");

        assert_eq!(
            second.stall_reason(),
            Some(StallReason::Wedged),
            "deferred cleanup must keep a live stream's Wedged veto"
        );
        assert!(
            rt.engine_stalled(),
            "deferred cleanup must keep a live stream's engine_stalled flag"
        );
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn canceling_on_worker_added_during_initial_slot_lock_retires_engine_wedge() {
        use std::{future::Future as _, task::Poll};

        use crate::{health::liveness, identity::basic::StallReason};

        let url = "grpc://cancel-initial-lock.invalid:9000";
        let host = Arc::new(RecordingHost::default());
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);

        let first = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&first)).expect("registered");
        collector
            .on_worker_added(&first, SubscriptionKind::Events)
            .await;
        let rt = first.runtime_state().expect("runtime");
        liveness::on_load_report(
            &first,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(first.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        assert_eq!(second.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        let slot_guard = collector.worker_handles.lock().await;
        let mut add = Box::pin(collector.on_worker_added(&second, SubscriptionKind::Events));
        std::future::poll_fn(|cx| {
            assert!(
                add.as_mut().poll(cx).is_pending(),
                "add suspends on the initial slot lock"
            );
            Poll::Ready(())
        })
        .await;
        drop(add);
        assert_eq!(
            second.stall_reason(),
            Some(StallReason::Wedged),
            "cleanup waits for the slot lock rather than bypassing contention"
        );
        drop(slot_guard);

        wait_until("deferred initial-lock cancellation retires wedge", || {
            second.stall_reason().is_none() && !rt.engine_stalled()
        })
        .await;

        collector
            .on_worker_added(&second, SubscriptionKind::Events)
            .await;
        liveness::on_load_report(
            &second,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        rt.note_load_record();
        let third = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&third));
        let slot_guard = collector.worker_handles.lock().await;
        let mut without = Box::pin(collector.on_worker_added_without_stream(&third));
        std::future::poll_fn(|cx| {
            assert!(without.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(without);
        drop(slot_guard);
        wait_until(
            "deferred without-stream initial-lock cancellation retires wedge",
            || third.stall_reason().is_none() && !rt.engine_stalled(),
        )
        .await;
        assert!(!rt.pushes_load_records());

        collector
            .on_worker_added(&third, SubscriptionKind::Events)
            .await;
        liveness::on_load_report(
            &third,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        let fourth = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&fourth));
        let mut done = collector.deferred_retires.subscribe();
        let slot_guard = collector.worker_handles.lock().await;
        let mut stale = Box::pin(collector.on_worker_added(&fourth, SubscriptionKind::Events));
        std::future::poll_fn(|cx| {
            assert!(stale.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(stale);
        let fifth = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&fifth));
        drop(slot_guard);
        tokio::time::timeout(Duration::from_secs(5), done.wait_for(|&count| count >= 3))
            .await
            .expect("superseded add's deferred cleanup finished")
            .expect("deferred retire channel open");
        assert_eq!(
            fifth.stall_reason(),
            Some(StallReason::Wedged),
            "a superseded add's deferred cleanup must not retire its successor's stall"
        );
        assert!(rt.engine_stalled());
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn canceling_streamless_reconcile_during_initial_slot_lock_retires_pushed_loads() {
        use std::{future::Future as _, task::Poll, time::Instant};

        use crate::{
            common_proto::EngineLoad, health::liveness, identity::basic::StallReason,
            load::monitor::WorkerMonitor, test_support::LoadReaders, worker::WorkerStatus,
        };

        let url = "grpc://cancel-reconcile-initial-lock.invalid:9000";
        let host = Arc::new(RecordingHost::default());
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        let first = unconnected_grpc_worker_at(url);
        first.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&first)).expect("registered");
        collector
            .on_worker_added(&first, SubscriptionKind::Events)
            .await;
        monitor.apply_pushed_load(&first, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = first.runtime_state().expect("runtime");
        assert!(rt.pushes_load_records() && rt.engine_stalled());
        assert_eq!(first.stall_reason(), Some(StallReason::Wedged));
        assert!(monitor.load_snapshot().get(url).is_some());

        let mut done = collector.deferred_retires.subscribe();

        // 1. reconcile_worker(None) canceled on the initial lock retires pushed loads and wedge.
        let second = unconnected_grpc_worker_at(url);
        second.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::clone(&second));
        let before = *done.borrow();
        let queued = collector.deferred_retires_queued.load(Ordering::Relaxed);
        let slot_guard = collector.worker_handles.lock().await;
        let mut fut = Box::pin(collector.reconcile_worker(&second, |_| None));
        std::future::poll_fn(|cx| {
            assert!(fut.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(fut);
        assert_eq!(
            collector.deferred_retires_queued.load(Ordering::Relaxed),
            queued + 1
        );
        drop(slot_guard);
        tokio::time::timeout(Duration::from_secs(2), done.wait_for(|&c| c > before))
            .await
            .expect("reconcile_worker(None) deferred cleanup ran")
            .expect("channel open");
        assert!(
            !rt.pushes_load_records(),
            "canceled reconcile_worker(None) must clear inherited pushes_load_records"
        );
        assert!(!rt.engine_stalled() && second.stall_reason().is_none());
        tokio::time::sleep(Duration::from_millis(2)).await;
        liveness::sweep_with(
            &second,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_nanos(1),
        );
        assert_eq!(
            second.stall_reason(),
            None,
            "idle worker after canceled reconcile_worker(None) must not become Unreachable"
        );

        // 2. reconcile_worker_retrying(None) canceled on the initial lock also retires them.
        collector
            .on_worker_added(&second, SubscriptionKind::Events)
            .await;
        monitor.apply_pushed_load(&second, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let third = unconnected_grpc_worker_at(url);
        third.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::clone(&third));
        let before = *done.borrow();
        let slot_guard = collector.worker_handles.lock().await;
        let mut fut = Box::pin(collector.reconcile_worker_retrying(&third, |_| None));
        std::future::poll_fn(|cx| {
            assert!(fut.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(fut);
        drop(slot_guard);
        tokio::time::timeout(Duration::from_secs(2), done.wait_for(|&c| c > before))
            .await
            .expect("reconcile_worker_retrying(None) deferred cleanup ran")
            .expect("channel open");
        assert!(
            !rt.pushes_load_records(),
            "canceled reconcile_worker_retrying(None) must clear inherited pushes_load_records"
        );
        assert!(!rt.engine_stalled() && third.stall_reason().is_none());
        tokio::time::sleep(Duration::from_millis(2)).await;
        liveness::sweep_with(
            &third,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_nanos(1),
        );
        assert_eq!(
            third.stall_reason(),
            None,
            "idle worker after canceled reconcile_worker_retrying(None) must not become Unreachable"
        );

        // 3. A newer load record arriving before deferred cleanup runs is kept (sequence check).
        collector
            .on_worker_added(&third, SubscriptionKind::Events)
            .await;
        monitor.apply_pushed_load(&third, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let fourth = unconnected_grpc_worker_at(url);
        fourth.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::clone(&fourth));
        let before = *done.borrow();
        let slot_guard = collector.worker_handles.lock().await;
        let mut fut = Box::pin(collector.reconcile_worker_retrying(&fourth, |_| None));
        std::future::poll_fn(|cx| {
            assert!(fut.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(fut);
        monitor.apply_pushed_load(&fourth, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        drop(slot_guard);
        tokio::time::timeout(Duration::from_secs(2), done.wait_for(|&c| c > before))
            .await
            .expect("sequence-checked deferred cleanup ran")
            .expect("channel open");
        assert!(
            rt.pushes_load_records() && rt.engine_stalled(),
            "sequence-checked cleanup must keep a newer load record"
        );

        // 4. Streamed reconcile_worker_retrying canceled at initial lock queues no cleanup.
        let fifth = unconnected_grpc_worker_at(url);
        fifth.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::clone(&fifth));
        let queued = collector.deferred_retires_queued.load(Ordering::Relaxed);
        let slot_guard = collector.worker_handles.lock().await;
        let mut fut = Box::pin(
            collector.reconcile_worker_retrying(&fifth, |_| Some(SubscriptionKind::Loads)),
        );
        std::future::poll_fn(|cx| {
            assert!(fut.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(fut);
        assert_eq!(
            collector.deferred_retires_queued.load(Ordering::Relaxed),
            queued,
            "streamed reconcile_worker_retrying drop must queue no deferred cleanup"
        );
        drop(slot_guard);
        assert_eq!(
            fifth.stall_reason(),
            Some(StallReason::Wedged),
            "streamed reconcile_worker_retrying must keep inherited wedge before retry"
        );
        assert!(rt.engine_stalled());

        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn canceling_duplicate_loads_reconcile_during_non_carrier_leave_preserves_pushed_load() {
        use std::{future::Future as _, task::Poll, time::Instant};

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, test_support::LoadReaders,
            worker::WorkerStatus,
        };

        let base = "grpc://cancel-dup-loads-switch.invalid:9000";
        let host = Arc::new(RecordingHost::default());
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let build_rank = |rank: usize| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(base)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .dp_config(rank, 2)
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };
        let (rank0, rank1) = (build_rank(0), build_rank(1));
        registry.register(Arc::clone(&rank0)).expect("rank0");
        registry.register(Arc::clone(&rank1)).expect("rank1");

        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
            .await;
        wait_until("carrier rank0 opened Events slot", || {
            host.calls().iter().any(|c| c.starts_with("enroll "))
        })
        .await;
        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Events))
            .await;

        let load = EngineLoad {
            running_requests: 3,
            waiting_requests: 2,
            load_only: true,
            ..Default::default()
        };
        monitor.apply_pushed_load(&rank1, 1, &load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt1 = rank1.runtime_state().expect("rank1 runtime");
        assert!(rt1.pushes_load_records());
        assert!(monitor.load_snapshot().get(rank1.url()).is_some());
        assert!(monitor.has_receipt(rank1.url(), 1));

        // 1. Canceling a duplicate Some(Loads) call during leave_one preserves pushed loads.
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        *host.remove_gate.lock() = Some((entered_tx, release_rx));
        let mut switch =
            Box::pin(collector.reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads)));
        std::future::poll_fn(|cx| {
            assert!(switch.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        tokio::time::timeout(Duration::from_secs(2), entered_rx)
            .await
            .expect("leave_one entered")
            .expect("entered channel open");

        let mut dup =
            Box::pin(collector.reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads)));
        std::future::poll_fn(|cx| {
            assert!(dup.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(dup);

        assert!(
            rt1.pushes_load_records(),
            "canceled duplicate Loads reconcile must not clear pushes_load_records"
        );
        assert!(
            monitor.load_snapshot().get(rank1.url()).is_some(),
            "canceled duplicate Loads reconcile must not withdraw pushed load report"
        );
        assert!(
            monitor.has_receipt(rank1.url(), 1),
            "canceled duplicate Loads reconcile must not withdraw pushed receipts"
        );

        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(2), switch)
            .await
            .expect("original switch finished");
        {
            let handles = collector.worker_handles.lock().await;
            let key = handles.key_of(rank1.url()).expect("rank1 rejoined");
            assert_eq!(
                handles.member_kind(key, &rank1),
                Some(SubscriptionKind::Loads)
            );
        }
        assert!(rt1.pushes_load_records());
        assert!(monitor.load_snapshot().get(rank1.url()).is_some());
        assert!(monitor.has_receipt(rank1.url(), 1));

        // 2. Canceling the call that actually detached the rank still performs handoff cleanup.
        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Events))
            .await;
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        *host.remove_gate.lock() = Some((entered_tx, release_rx));
        let mut detacher =
            Box::pin(collector.reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads)));
        std::future::poll_fn(|cx| {
            assert!(detacher.as_mut().poll(cx).is_pending());
            Poll::Ready(())
        })
        .await;
        tokio::time::timeout(Duration::from_secs(2), entered_rx)
            .await
            .expect("second leave_one entered")
            .expect("entered channel open");
        drop(detacher);
        let _ = release_tx.send(());
        assert!(
            !rt1.pushes_load_records(),
            "canceling the detaching reconcile must still clear pushes_load_records"
        );
        assert!(
            monitor.load_snapshot().get(rank1.url()).is_none(),
            "canceling the detaching reconcile must still withdraw pushed load report"
        );

        collector.stop().await;
    }

    #[test]
    fn dropping_contended_add_outside_tokio_runtime_still_retires_engine_wedge() {
        use crate::{health::liveness, identity::basic::StallReason};

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio runtime");
        let url = "grpc://cancel-outside-rt.invalid:9000";
        let opened = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = Arc::new(BlockingHost {
            opened: Arc::clone(&opened),
            sink: Arc::new(BlockingSink {
                entered: parking_lot::Mutex::new(Some(entered_tx)),
                release: parking_lot::Mutex::new(Some(release_rx)),
            }),
        });
        let collector = Arc::new(KvEventCollector::new(host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);

        let (second, rt_state) = rt.block_on(async {
            let first = unconnected_grpc_worker_at(url);
            registry.register(Arc::clone(&first)).expect("registered");
            collector
                .on_worker_added(&first, SubscriptionKind::Events)
                .await;
            wait_until("first stream opened", || {
                opened.load(Ordering::Acquire) == 1
            })
            .await;
            let rt_state = first.runtime_state().expect("runtime");
            liveness::on_load_report(
                &first,
                Some(rt_state.as_ref()),
                0,
                Some(Duration::from_secs(5)),
                true,
                None,
            );
            assert_eq!(first.stall_reason(), Some(StallReason::Wedged));
            assert!(rt_state.engine_stalled());

            let second = unconnected_grpc_worker_at(url);
            registry.register_or_replace(Arc::clone(&second));
            assert_eq!(second.stall_reason(), Some(StallReason::Wedged));
            assert!(rt_state.engine_stalled());
            (second, rt_state)
        });

        let mut add = Box::pin(collector.on_worker_added(&second, SubscriptionKind::Events));
        let (locked_tx, locked_rx) = oneshot::channel();
        let (unlock_tx, unlock_rx) = oneshot::channel();
        rt.block_on(async {
            let timed_out = tokio::time::timeout(Duration::from_millis(20), &mut add).await;
            assert!(timed_out.is_err(), "add suspends in finish_removal");
            entered_rx
                .await
                .expect("teardown entered BlockingSink::removed");
        });
        let slots = Arc::clone(&collector.worker_handles);
        let holder = rt.spawn(async move {
            let _guard = slots.lock().await;
            let _ = locked_tx.send(());
            let _ = unlock_rx.await;
        });
        rt.block_on(async {
            locked_rx.await.expect("holder acquired slot lock");
        });

        let mut done = collector.deferred_retires.subscribe();
        assert!(
            Handle::try_current().is_err(),
            "drop runs outside an entered Tokio runtime"
        );
        drop(add);
        let _ = unlock_tx.send(());
        let _ = release_tx.send(());

        rt.block_on(async {
            holder.await.expect("holder finished");
            tokio::time::timeout(Duration::from_secs(5), done.changed())
                .await
                .expect("contended drop outside runtime ran deferred cleanup")
                .expect("deferred retire channel open");
            assert_eq!(second.stall_reason(), None);
            assert!(!rt_state.engine_stalled());
            collector.stop().await;
        });
    }

    #[test]
    fn on_worker_removed_for_ended_subscription_after_upkeep_does_not_recreate_series() {
        use metrics_exporter_prometheus::PrometheusBuilder;

        use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

        const ENDED_CLEANUP_URL: &str = "grpc://127.0.0.1:45";
        let series = worker_series::installed_or_default();
        let recorder = WorkerSeriesRecorder::new(
            PrometheusBuilder::new().build_recorder(),
            Arc::clone(series),
        );
        let listed = || {
            let mut rendered = String::new();
            series.render_into(&mut rendered);
            rendered
                .lines()
                .any(|line| line.contains(&format!("worker=\"{ENDED_CLEANUP_URL}\"")))
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let host = Arc::new(RecordingHost {
                    refuses_open: true,
                    ..Default::default()
                });
                let collector = KvEventCollector::new(host);
                let worker = unconnected_grpc_worker_at(ENDED_CLEANUP_URL);
                let url = worker.url().to_string();
                let witness = Arc::downgrade(&worker);
                collector
                    .on_worker_added(&worker, SubscriptionKind::Events)
                    .await;
                wait_until("refused task ends and drops its worker handle", || {
                    witness.strong_count() == 1
                })
                .await;
                assert!(collector.task_ended(&url).await);

                Metrics::remove_worker_metrics(&url, Arc::downgrade(&worker));
                drop(worker);
                series.run_upkeep();
                assert!(!series.is_retired(&url));
                assert!(!listed());

                collector.on_worker_removed(&url).await;
                assert!(
                    !listed(),
                    "URL-only cleanup of an ended subscription must not recreate retired series"
                );
                collector.stop().await;
            });
        });
    }

    #[tokio::test]
    async fn reconcile_worker_transitions_same_object_between_none_loads_and_events() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:41");
        let url = worker.url().to_string();

        collector.reconcile_worker(&worker, |_| None).await;
        assert_eq!(collector.slot_ids(&url).await, (None, None));
        assert!(collector.subscribed_urls().await.is_empty());

        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads))
            .await;
        let (loads_id, _) = collector.slot_ids(&url).await;
        assert!(loads_id.is_some());
        assert_eq!(collector.subscribed_urls().await, [url.as_str()]);
        assert!(host.calls().is_empty());

        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads))
            .await;
        assert_eq!(collector.slot_ids(&url).await, (loads_id, None));

        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Events))
            .await;
        let (events_id, _) = collector.slot_ids(&url).await;
        assert!(events_id.is_some() && events_id != loads_id);
        assert!(host
            .calls()
            .iter()
            .any(|c| c == "enroll unknown grpc://127.0.0.1:41"));

        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads))
            .await;
        let (back_to_loads, _) = collector.slot_ids(&url).await;
        assert!(back_to_loads.is_some() && back_to_loads != events_id);
        assert!(host.calls().iter().any(|c| c == "model_left unknown"));

        collector.reconcile_worker(&worker, |_| None).await;
        assert_eq!(collector.slot_ids(&url).await, (None, None));
        assert!(collector.subscribed_urls().await.is_empty());
        collector.stop().await;
    }

    #[tokio::test]
    async fn reconcile_worker_upgrades_and_downgrades_ranked_shared_engine_slot() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let rank0: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:42")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .dp_config(0, 2)
                .build(),
        );
        let rank1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:42")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .dp_config(1, 2)
                .build(),
        );

        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Loads))
            .await;
        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
            .await;
        let (shared, _) = collector.slot_ids(rank0.url()).await;
        assert!(shared.is_some());
        assert_eq!(collector.slot_ids(rank1.url()).await, (shared, None));

        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events))
            .await;
        wait_until("off-path upgrade spawns Events stream", || {
            host.calls().iter().any(|c| c.starts_with("enroll "))
        })
        .await;
        let (upgraded, _) = collector.slot_ids(rank0.url()).await;
        assert!(upgraded.is_some() && upgraded != shared);
        assert_eq!(collector.slot_ids(rank1.url()).await, (upgraded, None));

        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Loads))
            .await;
        let (downgraded, _) = collector.slot_ids(rank0.url()).await;
        assert!(downgraded.is_some() && downgraded != upgraded);
        assert_eq!(collector.slot_ids(rank1.url()).await, (downgraded, None));
        assert!(host.calls().iter().any(|c| c.starts_with("model_left ")));
        collector.stop().await;
    }

    #[tokio::test]
    async fn reconcile_worker_retirement_clears_push_marker_and_guards_replacement() {
        use crate::health::liveness;

        let registry = Arc::new(WorkerRegistry::new());
        let collector = KvEventCollector::new(Arc::new(RecordingHost::default()));
        collector.set_worker_registry(&registry);
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:43");
        registry.register(Arc::clone(&worker)).expect("register");

        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads))
            .await;
        let runtime = worker.runtime_state().expect("runtime");
        runtime.note_load_record();
        assert!(runtime.pushes_load_records());

        collector.reconcile_worker(&worker, |_| None).await;
        assert!(
            !runtime.pushes_load_records(),
            "retiring the worker's stream must clear the pushed-load marker"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_millis(1),
        );
        assert_eq!(worker.stall_reason(), None);

        let successor = unconnected_grpc_worker_at("grpc://127.0.0.1:43");
        registry.register_or_replace(Arc::clone(&successor));
        let successor_rt = successor.runtime_state().expect("successor runtime");
        assert!(Arc::ptr_eq(&runtime, &successor_rt));
        successor_rt.note_load_record();
        collector.reconcile_worker(&worker, |_| None).await;
        assert!(
            successor_rt.pushes_load_records(),
            "stale retire for replaced worker must not clear successor push marker"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn reconcile_worker_retirement_withdraws_pushed_report_queued_push_and_receipts() {
        use std::time::Instant;

        use crate::{
            common_proto::EngineLoad, health::manager::WorkerManager, load::monitor::WorkerMonitor,
            test_support::LoadReaders, worker::WorkerStatus,
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::new(RecordingHost::default()));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:44");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");

        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads))
            .await;
        let load = EngineLoad {
            running_requests: 7,
            load_only: true,
            ..Default::default()
        };
        monitor.apply_pushed_load(&worker, 0, &load, Instant::now());
        monitor.flush_pushed_for_test();
        monitor.apply_pushed_load(&worker, 0, &load, Instant::now());
        assert!(monitor.load_snapshot().get(worker.url()).is_some());
        assert!(monitor.has_receipt(worker.url(), 0));
        assert_eq!(monitor.pending_pushed_len(), 1);

        collector.reconcile_worker(&worker, |_| None).await;
        assert!(
            monitor.load_snapshot().get(worker.url()).is_none(),
            "retiring load stream must withdraw published report"
        );
        let fleet = WorkerManager::fleet_loads(&registry, &monitor.load_snapshot(), None, "test");
        assert!(fleet.loads.is_empty());
        assert!(!monitor.has_receipt(worker.url(), 0));
        assert_eq!(monitor.pending_pushed_len(), 0);
        assert!(!worker.runtime_state().unwrap().pushes_load_records());

        let successor = unconnected_grpc_worker_at("grpc://127.0.0.1:44");
        successor.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::clone(&successor));
        monitor.apply_pushed_load(&successor, 0, &load, Instant::now());
        monitor.flush_pushed_for_test();
        collector.reconcile_worker(&worker, |_| None).await;
        assert!(
            monitor.load_snapshot().get(successor.url()).is_some(),
            "stale retire must not withdraw successor load report"
        );
        assert!(monitor.has_receipt(successor.url(), 0));
        collector.stop().await;
    }

    #[tokio::test]
    async fn reconcile_worker_retirement_clears_engine_stall_so_drained_worker_readmits() {
        use std::time::Instant;

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::new(RecordingHost::default()));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:46");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");

        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads))
            .await;
        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };
        monitor.apply_pushed_load(&worker, 0, &stalled_load, Instant::now());
        let runtime = worker.runtime_state().expect("runtime");
        assert!(runtime.engine_stalled());
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));

        collector.reconcile_worker(&worker, |_| None).await;
        assert!(
            !runtime.engine_stalled(),
            "retiring the stream must clear engine-stall evidence"
        );
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::from_secs(30),
            Duration::from_secs(15),
        );
        assert_eq!(
            worker.stall_reason(),
            None,
            "drained worker must readmit after load-stream retirement"
        );

        let successor = unconnected_grpc_worker_at("grpc://127.0.0.1:46");
        successor.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::clone(&successor));
        monitor.apply_pushed_load(&successor, 0, &stalled_load, Instant::now());
        let successor_rt = successor.runtime_state().expect("successor runtime");
        assert!(successor_rt.engine_stalled());
        collector.reconcile_worker(&worker, |_| None).await;
        assert!(
            successor_rt.engine_stalled(),
            "stale retire for replaced worker must not clear successor engine stall"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn reconcile_worker_cancelled_mid_shutdown_still_retires_and_guards_replacement_and_resubscribe(
    ) {
        use std::time::Instant;

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            test_support::LoadReaders, worker::WorkerStatus,
        };

        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let stalled_load = EngineLoad {
            running_requests: 3,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:47");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");
        let opened = host.opened.notified();
        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor.apply_pushed_load(&worker, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let runtime = worker.runtime_state().expect("runtime");
        assert!(runtime.pushes_load_records());
        assert!(runtime.engine_stalled());
        assert!(monitor.load_snapshot().get(worker.url()).is_some());

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = collector.reconcile_worker(&worker, |_| None) => {
                panic!("reconcile_worker must block on shutdown until sink removal completes");
            }
        }
        assert!(collector.subscribed_urls().await.is_empty());
        let mut done = match collector.worker_handles.lock().await.get(worker.url()) {
            Some(Slot::Removing(res)) => res.done.clone(),
            _ => panic!("expected Removing reservation"),
        };
        let _ = release_tx.send(());
        let _ = done.changed().await;
        assert_eq!(collector.slot_ids(worker.url()).await, (None, None));
        assert!(
            !runtime.pushes_load_records(),
            "cancelled no-stream reconcile must still clear pushed_loads on shutdown"
        );
        assert!(
            !runtime.engine_stalled(),
            "cancelled no-stream reconcile must still clear engine_stalled on shutdown"
        );
        assert!(
            monitor.load_snapshot().get(worker.url()).is_none(),
            "cancelled no-stream reconcile must still withdraw pushed report"
        );
        assert!(!monitor.has_receipt(worker.url(), 0));
        tokio::time::sleep(Duration::from_millis(5)).await;
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_millis(1),
        );
        assert_eq!(worker.stall_reason(), None);

        let old = unconnected_grpc_worker_at("grpc://127.0.0.1:48");
        old.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&old)).expect("register");
        let opened = host.opened.notified();
        collector
            .reconcile_worker(&old, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = collector.reconcile_worker(&old, |_| None) => {
                panic!("reconcile_worker must block on shutdown");
            }
        }
        let mut done = match collector.worker_handles.lock().await.get(old.url()) {
            Some(Slot::Removing(res)) => res.done.clone(),
            _ => panic!("expected Removing reservation"),
        };
        let successor = unconnected_grpc_worker_at("grpc://127.0.0.1:48");
        successor.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::clone(&successor));
        monitor.apply_pushed_load(&successor, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let _ = release_tx.send(());
        let _ = done.changed().await;
        assert_eq!(collector.slot_ids(old.url()).await, (None, None));
        let successor_rt = successor.runtime_state().expect("successor runtime");
        assert!(
            successor_rt.pushes_load_records() && successor_rt.engine_stalled(),
            "deferred retirement of replaced worker must not clear successor runtime markers"
        );
        assert!(
            monitor.load_snapshot().get(successor.url()).is_some(),
            "deferred retirement of replaced worker must not withdraw successor report"
        );
        assert!(monitor.has_receipt(successor.url(), 0));

        let ranked: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:49")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .dp_config(0, 2)
                .build(),
        );
        ranked.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&ranked)).expect("register");
        let (url_done_tx, mut url_done) = watch::channel(());
        let url_res_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        collector.worker_handles.lock().await.insert(
            ranked.url().to_string(),
            Slot::Removing(Reservation {
                id: url_res_id,
                done: url_done.clone(),
                model_id: "m".to_string(),
                kind: SubscriptionKind::Loads,
                runtime: None,
                worker_url: ranked.url().to_string(),
                unavailable: metrics::Gauge::noop(),
                departing: Vec::new(),
                retiring: Vec::new(),
                _retained: None,
                pending_upgrade: None,
                drained_members: Vec::new(),
            }),
        );
        {
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            let mut retire = std::pin::pin!(collector.reconcile_worker(&ranked, |_| None));
            assert!(std::future::Future::poll(retire.as_mut(), &mut cx).is_pending());
        }
        collector
            .reconcile_worker(&ranked, |_| Some(SubscriptionKind::Loads))
            .await;
        monitor.apply_pushed_load(&ranked, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        {
            let mut handles = collector.worker_handles.lock().await;
            KvEventCollector::<NotifyHost>::lift_reservation(
                &mut handles,
                &collector.start(),
                ranked.url(),
                url_res_id,
            );
        }
        drop(url_done_tx);
        let _ = url_done.changed().await;
        assert!(collector.slot_ids(ranked.url()).await.1.is_none());
        let ranked_rt = ranked.runtime_state().expect("ranked runtime");
        assert!(
            ranked_rt.pushes_load_records() && ranked_rt.engine_stalled(),
            "deferred retirement must not clear markers after resubscription"
        );
        assert!(
            monitor.load_snapshot().get(ranked.url()).is_some(),
            "deferred retirement must not withdraw report after resubscription"
        );
        assert!(monitor.has_receipt(ranked.url(), 0));

        let bounce: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:54")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .dp_config(0, 2)
                .build(),
        );
        bounce.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&bounce)).expect("register");
        let (url_done_tx, url_done) = watch::channel(());
        let url_res_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        collector.worker_handles.lock().await.insert(
            bounce.url().to_string(),
            Slot::Removing(Reservation {
                id: url_res_id,
                done: url_done,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Loads,
                runtime: None,
                worker_url: bounce.url().to_string(),
                unavailable: metrics::Gauge::noop(),
                departing: Vec::new(),
                retiring: Vec::new(),
                _retained: None,
                pending_upgrade: None,
                drained_members: Vec::new(),
            }),
        );
        {
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            let mut retire = std::pin::pin!(collector.reconcile_worker(&bounce, |_| None));
            assert!(std::future::Future::poll(retire.as_mut(), &mut cx).is_pending());
        }
        let opened = host.opened.notified();
        collector
            .reconcile_worker(&bounce, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor.apply_pushed_load(&bounce, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        let to_loads = collector.reconcile_worker(&bounce, |_| Some(SubscriptionKind::Loads));
        let release_while_unfiled = async {
            sink.entered.notified().await;
            assert!(
                !collector
                    .subscribed_urls()
                    .await
                    .iter()
                    .any(|u| u == bounce.url()),
                "bounce must be unfiled while Events -> Loads waits on sink removal"
            );
            {
                let mut handles = collector.worker_handles.lock().await;
                KvEventCollector::<NotifyHost>::lift_reservation(
                    &mut handles,
                    &collector.start(),
                    bounce.url(),
                    url_res_id,
                );
            }
            drop(url_done_tx);
            let _ = release_tx.send(());
        };
        tokio::join!(to_loads, release_while_unfiled);
        assert!(collector.slot_ids(bounce.url()).await.0.is_some());
        let bounce_rt = bounce.runtime_state().expect("bounce runtime");
        assert!(
            bounce_rt.pushes_load_records() && bounce_rt.engine_stalled(),
            "stale deferred retirement must not clear newer stream markers during Events -> Loads"
        );
        assert!(
            monitor.load_snapshot().get(bounce.url()).is_some(),
            "stale deferred retirement must not withdraw newer stream report during Events -> Loads"
        );
        assert!(monitor.has_receipt(bounce.url(), 0));
        collector.stop().await;
    }

    #[tokio::test]
    async fn reconcile_worker_none_lifts_stranded_removing_reservation() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:50");
        let url = worker.url().to_string();
        let (done_tx, done) = watch::channel(());
        drop(done_tx);
        {
            let mut handles = collector.worker_handles.lock().await;
            handles.insert(
                url.clone(),
                Slot::Removing(Reservation {
                    id: NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed),
                    done,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Events,
                    runtime: worker.runtime_state().as_ref().map(Arc::downgrade),
                    worker_url: url.clone(),
                    unavailable: metrics::Gauge::noop(),
                    departing: Vec::new(),
                    retiring: Vec::new(),
                    _retained: None,
                    pending_upgrade: None,
                    drained_members: Vec::new(),
                }),
            );
        }

        collector.reconcile_worker(&worker, |_| None).await;
        assert_eq!(
            collector.slot_ids(&url).await,
            (None, None),
            "retirement branch must lift a stranded Removing reservation"
        );
        assert!(
            host.calls().iter().any(|c| c == "model_left m"),
            "lifting stranded Events reservation must notify model_left"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn reconcile_worker_none_waits_on_live_removing_slot_before_retiring() {
        use std::{future::Future, pin::pin, task::Context};

        use futures::task::noop_waker_ref;

        struct CountingSink(parking_lot::Mutex<Vec<String>>);

        impl PushedLoadSink for CountingSink {
            fn push_load(
                self: Arc<Self>,
                _: &Arc<dyn Worker>,
                _: i32,
                _: &crate::common_proto::EngineLoad,
                _: std::time::Instant,
            ) {
            }
            fn stream_connected(&self, _: &Arc<dyn Worker>) {}
            fn stream_retired(&self, worker: &Arc<dyn Worker>) {
                self.0.lock().push(worker.url().to_string());
            }
        }

        let host = Arc::new(RecordingHost::default());
        let sink = Arc::new(CountingSink(parking_lot::Mutex::new(Vec::new())));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_load_sink(&sink);
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:51");
        let url = worker.url().to_string();
        let runtime = worker.runtime_state().expect("runtime");
        runtime.note_load_record();
        runtime.note_engine_stall(true);

        let (done_tx, done) = watch::channel(());
        let id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        {
            let mut handles = collector.worker_handles.lock().await;
            handles.insert(
                url.clone(),
                Slot::Removing(Reservation {
                    id,
                    done,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Loads,
                    runtime: Some(Arc::downgrade(&runtime)),
                    worker_url: url.clone(),
                    unavailable: metrics::Gauge::noop(),
                    departing: Vec::new(),
                    retiring: Vec::new(),
                    _retained: None,
                    pending_upgrade: None,
                    drained_members: Vec::new(),
                }),
            );
        }

        let mut cx = Context::from_waker(noop_waker_ref());
        let mut retire = pin!(collector.reconcile_worker(&worker, |_| None));
        assert!(
            retire.as_mut().poll(&mut cx).is_pending(),
            "retirement must wait while a live Removing reservation stands"
        );
        assert!(
            runtime.pushes_load_records() && runtime.engine_stalled(),
            "runtime markers must stay set until the Removing slot finishes"
        );
        assert!(
            sink.0.lock().is_empty(),
            "stream_retired must not run while the Removing slot is live"
        );

        {
            let mut handles = collector.worker_handles.lock().await;
            KvEventCollector::<RecordingHost>::lift_reservation(
                &mut handles,
                &collector.start(),
                &url,
                id,
            );
        }
        drop(done_tx);
        retire.await;

        assert!(!runtime.pushes_load_records() && !runtime.engine_stalled());
        assert_eq!(
            sink.0.lock().as_slice(),
            [url.as_str()],
            "stream_retired must run exactly once when the Removing slot completes"
        );

        sink.0.lock().clear();
        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads))
            .await;
        collector.reconcile_worker(&worker, |_| None).await;
        assert_eq!(
            sink.0.lock().as_slice(),
            [url.as_str()],
            "active-stream no-stream reconcile must deliver stream_retired once"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn reconcile_worker_treats_unsupported_kind_as_none_and_retires_stream() {
        struct CountingSink(parking_lot::Mutex<Vec<String>>);

        impl PushedLoadSink for CountingSink {
            fn push_load(
                self: Arc<Self>,
                _: &Arc<dyn Worker>,
                _: i32,
                _: &crate::common_proto::EngineLoad,
                _: std::time::Instant,
            ) {
            }
            fn stream_connected(&self, _: &Arc<dyn Worker>) {}
            fn stream_retired(&self, worker: &Arc<dyn Worker>) {
                self.0.lock().push(worker.url().to_string());
            }
        }

        let registry = Arc::new(WorkerRegistry::new());
        let sink = Arc::new(CountingSink(parking_lot::Mutex::new(Vec::new())));
        let collector = KvEventCollector::new(Arc::new(RecordingHost::default()));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        let http: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:52")
                .connection_mode(ConnectionMode::Http)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        registry.register(Arc::clone(&http)).expect("register");
        let runtime = http.runtime_state().expect("runtime");
        runtime.note_load_record();
        runtime.note_engine_stall(true);

        collector
            .reconcile_worker(&http, |_| Some(SubscriptionKind::Loads))
            .await;

        assert_eq!(collector.slot_ids(http.url()).await, (None, None));
        assert!(collector.subscribed_urls().await.is_empty());
        assert!(
            !runtime.pushes_load_records() && !runtime.engine_stalled(),
            "unsupported kind must behave as None and clear runtime load/stall markers"
        );
        assert_eq!(
            sink.0.lock().as_slice(),
            [http.url()],
            "unsupported kind must call stream_retired"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn panicking_retirement_callback_still_retires_others_and_restarts_shared_loads() {
        use std::{future::Future, pin::pin, task::Context, time::Instant};

        use futures::task::noop_waker_ref;

        use crate::{common_proto::EngineLoad, worker::WorkerStatus};

        struct PanickingRetireSink {
            panic_url: String,
            retired: parking_lot::Mutex<Vec<String>>,
        }

        impl PushedLoadSink for PanickingRetireSink {
            fn push_load(self: Arc<Self>, _: &Arc<dyn Worker>, _: i32, _: &EngineLoad, _: Instant) {
            }
            fn stream_connected(&self, _: &Arc<dyn Worker>) {}
            fn stream_retired(&self, worker: &Arc<dyn Worker>) {
                assert!(worker.url() != self.panic_url, "boom in stream_retired");
                self.retired.lock().push(worker.url().to_string());
            }
        }

        let make_rank = |rank: usize| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new("grpc://127.0.0.1:53")
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .dp_config(rank, 3)
                    .build(),
            )
        };
        let (rank0, rank1, rank2) = (make_rank(0), make_rank(1), make_rank(2));
        let registry = Arc::new(WorkerRegistry::new());
        for w in [&rank0, &rank1, &rank2] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("register");
        }
        let sink = Arc::new(PanickingRetireSink {
            panic_url: rank0.url().to_string(),
            retired: parking_lot::Mutex::new(Vec::new()),
        });
        let collector = KvEventCollector::new(Arc::new(RecordingHost::default()));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&sink);

        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Loads))
            .await;
        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
            .await;
        let shared = KvEventCollector::<RecordingHost>::slot_key(&rank0).to_string();
        let (Some(before_id), None) = collector.slot_ids(&shared).await else {
            panic!("expected active shared Loads slot");
        };
        let rank0_rt = rank0.runtime_state().expect("rank0 runtime");
        rank0_rt.note_load_record();
        rank0_rt.note_engine_stall(true);

        collector.reconcile_worker(&rank0, |_| None).await;
        assert!(!rank0_rt.pushes_load_records() && !rank0_rt.engine_stalled());
        let (after_id, removing_id) = collector.slot_ids(&shared).await;
        assert!(
            after_id.is_some_and(|id| id != before_id) && removing_id.is_none(),
            "panicking retirement callback must still restart shared Loads stream for remaining ranks"
        );

        let old_sub = {
            let mut handles = collector.worker_handles.lock().await;
            match handles.remove(&shared) {
                Some(Slot::Active(sub)) => sub,
                _ => panic!("expected active shared Loads slot to replace"),
            }
        };
        let _ = old_sub.shutdown_tx.send(());
        let _ = old_sub.handle.await;

        let (done_tx, done) = watch::channel(());
        let id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        {
            let mut handles = collector.worker_handles.lock().await;
            handles.insert(
                shared.clone(),
                Slot::Removing(Reservation {
                    id,
                    done,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Loads,
                    runtime: None,
                    worker_url: rank1.url().to_string(),
                    unavailable: metrics::Gauge::noop(),
                    departing: Vec::new(),
                    retiring: Vec::new(),
                    _retained: None,
                    pending_upgrade: None,
                    drained_members: Vec::new(),
                }),
            );
        }
        let mut cx = Context::from_waker(noop_waker_ref());
        let mut retire0 = pin!(collector.reconcile_worker(&rank0, |_| None));
        let mut retire2 = pin!(collector.reconcile_worker(&rank2, |_| None));
        assert!(retire0.as_mut().poll(&mut cx).is_pending());
        assert!(retire2.as_mut().poll(&mut cx).is_pending());

        {
            let mut handles = collector.worker_handles.lock().await;
            KvEventCollector::<RecordingHost>::lift_reservation(
                &mut handles,
                &collector.start(),
                &shared,
                id,
            );
        }
        assert_eq!(
            sink.retired.lock().as_slice(),
            [rank2.url()],
            "lift_reservation must retire rank 2 immediately after rank 0 panics"
        );
        drop(done_tx);
        retire0.await;
        retire2.await;

        assert_eq!(
            sink.retired.lock().as_slice(),
            [rank2.url()],
            "panic on first retiring worker must still retire remaining workers once"
        );
        assert!(
            collector.slot_ids(&shared).await.0.is_some(),
            "panic on retiring worker must still restart shared Loads stream for remaining member"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn reconcile_worker_cancelled_events_to_loads_retires_unstarted_stall() {
        use std::time::Instant;

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        let joined = unconnected_grpc_worker_at("grpc://127.0.0.1:55");
        joined.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&joined)).expect("register");
        let opened = host.opened.notified();
        collector
            .reconcile_worker(&joined, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor.apply_pushed_load(&joined, 0, &stalled_load, Instant::now());
        let joined_rt = joined.runtime_state().expect("joined runtime");
        assert!(joined_rt.engine_stalled());
        assert_eq!(joined.stall_reason(), Some(StallReason::Wedged));
        collector
            .reconcile_worker(&joined, |_| Some(SubscriptionKind::Loads))
            .await;
        sink.entered.notified().await;
        assert!(
            joined_rt.engine_stalled() && joined.stall_reason() == Some(StallReason::Wedged),
            "completed Events -> Loads join must disarm RetireOnDrop and keep engine stall"
        );

        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:56");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");
        let opened = host.opened.notified();
        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor.apply_pushed_load(&worker, 0, &stalled_load, Instant::now());
        let rt = worker.runtime_state().expect("runtime");
        assert!(rt.engine_stalled());
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = collector.reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads)) => {
                panic!("reconcile_worker must block on Events shutdown");
            }
        }
        let mut done = match collector.worker_handles.lock().await.get(worker.url()) {
            Some(Slot::Removing(res)) => res.done.clone(),
            _ => panic!("expected Removing reservation"),
        };
        let _ = release_tx.send(());
        let _ = done.changed().await;

        assert!(
            !rt.engine_stalled(),
            "cancelling Events -> Loads during shutdown must retire unstarted engine stall"
        );
        liveness::on_load_poll(&worker, Some(&rt), 0);
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            worker.stall_reason(),
            None,
            "drained worker must not remain Wedged after cancelled Events -> Loads"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn reconcile_worker_none_http_successor_waits_for_url_and_engine_slots() {
        use std::time::Instant;

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, test_support::LoadReaders,
            worker::WorkerStatus,
        };

        let (_, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let load = EngineLoad {
            running_requests: 2,
            load_only: true,
            ..Default::default()
        };

        for (base_url, url_first) in [
            ("grpc://127.0.0.1:57", true),
            ("grpc://127.0.0.1:58", false),
        ] {
            let w_grpc: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(base_url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .dp_config(0, 2)
                    .build(),
            );
            w_grpc.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&w_grpc)).expect("register");

            let (url_done_tx, mut url_done) = watch::channel(());
            let (url_release_tx, url_release_rx) = oneshot::channel::<()>();
            let url_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
            let url_key = w_grpc.url().to_string();
            let collector_url = Arc::clone(&collector);
            collector.worker_handles.lock().await.insert(
                url_key.clone(),
                Slot::Removing(Reservation {
                    id: url_id,
                    done: url_done.clone(),
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Loads,
                    runtime: None,
                    worker_url: url_key.clone(),
                    unavailable: metrics::Gauge::noop(),
                    departing: Vec::new(),
                    retiring: Vec::new(),
                    _retained: None,
                    pending_upgrade: None,
                    drained_members: Vec::new(),
                }),
            );
            #[expect(
                clippy::disallowed_methods,
                reason = "test reservation releaser awaited before test exit"
            )]
            let url_handle = tokio::spawn(async move {
                let _ = url_release_rx.await;
                let mut handles = collector_url.worker_handles.lock().await;
                KvEventCollector::<NotifyHost>::lift_reservation(
                    &mut handles,
                    &collector_url.start(),
                    &url_key,
                    url_id,
                );
                drop(url_done_tx);
            });

            collector
                .reconcile_worker(&w_grpc, |_| Some(SubscriptionKind::Loads))
                .await;
            let shared = KvEventCollector::<NotifyHost>::slot_key(&w_grpc).to_string();
            let old_sub = match collector.worker_handles.lock().await.remove(&shared) {
                Some(Slot::Active(sub)) => sub,
                _ => panic!("expected active shared Loads slot"),
            };
            let _ = old_sub.shutdown_tx.send(());
            let _ = old_sub.handle.await;

            let (loads_shutdown_tx, loads_shutdown_rx) = oneshot::channel();
            let (loads_done_tx, mut loads_done_rx) = watch::channel(());
            let (loads_entered_tx, loads_entered_rx) = oneshot::channel();
            let (loads_release_tx, loads_release_rx) = oneshot::channel::<()>();
            let loads_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
            let loads_roster = Arc::new(ArcSwap::from_pointee(EngineRoster::default()));
            let loads_roster_weak = Arc::downgrade(&loads_roster);
            let loads_key_task = shared.clone();
            let collector_task = Arc::clone(&collector);
            #[expect(
                clippy::disallowed_methods,
                reason = "test subscription task awaited before test exit"
            )]
            let loads_handle = tokio::spawn(async move {
                let _roster = loads_roster;
                let _ = loads_shutdown_rx.await;
                let _ = loads_entered_tx.send(());
                let _ = loads_release_rx.await;
                let start = collector_task.start();
                KvEventCollector::<NotifyHost>::lift_turn(
                    &start,
                    &loads_key_task,
                    loads_id,
                    false,
                    &OnceLock::new(),
                    None,
                )
                .await;
                drop(loads_done_tx);
            });
            {
                let mut handles = collector.worker_handles.lock().await;
                handles.insert(
                    shared.clone(),
                    Slot::Active(WorkerSubscription {
                        id: loads_id,
                        handle: loads_handle,
                        model_id: "m".to_string(),
                        kind: SubscriptionKind::Loads,
                        worker_url: w_grpc.url().to_string(),
                        roster: loads_roster_weak,
                        runtime: w_grpc.runtime_state().as_ref().map(Arc::downgrade),
                        shutdown_tx: loads_shutdown_tx,
                        done: loads_done_rx.clone(),
                        join_error: metrics::Counter::noop(),
                        unavailable: metrics::Gauge::noop(),
                        started: Arc::new(AtomicBool::new(true)),
                        drained_members: Arc::default(),
                        ended: false,
                        streamless: false,
                    }),
                );
            }

            let w_http: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(base_url)
                    .connection_mode(ConnectionMode::Http)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .dp_config(0, 2)
                    .build(),
            );
            assert_eq!(w_http.url(), w_grpc.url());
            w_http.set_status(WorkerStatus::Ready);
            registry.register_or_replace(Arc::clone(&w_http));
            let http_rt = w_http.runtime_state().expect("http runtime");
            assert!(Arc::ptr_eq(
                &http_rt,
                &w_grpc.runtime_state().expect("grpc runtime")
            ));

            let reconcile = collector.reconcile_worker(&w_http, |_| None);
            let drive = async {
                loads_entered_rx
                    .await
                    .expect("shared Loads entered shutdown");
                assert!(collector.slot_ids(w_http.url()).await.1.is_some());
                assert!(collector.slot_ids(&shared).await.1.is_some());

                if url_first {
                    let _ = url_release_tx.send(());
                    let _ = url_done.changed().await;
                    assert_eq!(collector.slot_ids(w_http.url()).await, (None, None));
                    assert!(collector.slot_ids(&shared).await.1.is_some());
                    monitor.apply_pushed_load(&w_grpc, 0, &load, Instant::now());
                    assert!(!http_rt.pushes_load_records());
                    http_rt.note_load_record();
                    let _ = loads_release_tx.send(());
                } else {
                    let _ = loads_release_tx.send(());
                    let _ = loads_done_rx.changed().await;
                    assert_eq!(collector.slot_ids(&shared).await, (None, None));
                    assert!(collector.slot_ids(w_http.url()).await.1.is_some());
                    monitor.apply_pushed_load(&w_grpc, 0, &load, Instant::now());
                    assert!(!http_rt.pushes_load_records());
                    http_rt.note_load_record();
                    let _ = url_release_tx.send(());
                }
            };
            tokio::join!(reconcile, drive);
            url_handle.await.expect("url reservation task joined");

            assert_eq!(collector.slot_ids(w_http.url()).await, (None, None));
            assert_eq!(collector.slot_ids(&shared).await, (None, None));
            assert!(
                collector
                    .worker_handles
                    .lock()
                    .await
                    .retire_cancels
                    .is_empty(),
                "completed retirement must prune per-URL cancel entry (url_first={url_first})"
            );
            assert!(
                !http_rt.pushes_load_records(),
                "HTTP successor must wait for both draining slots before retiring (url_first={url_first})"
            );
        }
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropping_stale_none_during_events_to_loads_preserves_newer_wedged_veto() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, runtime::StallReason,
            test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        for (base_url, contend_drop) in [
            ("grpc://127.0.0.1:59", false),
            ("grpc://127.0.0.1:60", true),
        ] {
            let (sink, host) = NotifyHost::pair();
            let registry = Arc::new(WorkerRegistry::new());
            let monitor = Arc::new(WorkerMonitor::new(
                Arc::clone(&registry),
                Arc::new(LoadReaders::Blind),
                60,
                false,
                true,
            ));
            let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
            collector.set_worker_registry(&registry);
            collector.set_load_sink(&monitor);

            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(base_url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .dp_config(0, 2)
                    .build(),
            );
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&worker)).expect("register");

            let (url_done_tx, url_done) = watch::channel(());
            let url_res_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
            collector.worker_handles.lock().await.insert(
                worker.url().to_string(),
                Slot::Removing(Reservation {
                    id: url_res_id,
                    done: url_done,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Loads,
                    runtime: None,
                    worker_url: worker.url().to_string(),
                    unavailable: metrics::Gauge::noop(),
                    departing: Vec::new(),
                    retiring: Vec::new(),
                    _retained: None,
                    pending_upgrade: None,
                    drained_members: Vec::new(),
                }),
            );
            let mut stale_none = Box::pin(collector.reconcile_worker(&worker, |_| None));
            let mut cx = Context::from_waker(Waker::noop());
            assert!(
                stale_none.as_mut().poll(&mut cx).is_pending(),
                "older reconcile_worker(None) must park on live URL Removing reservation"
            );

            let opened = host.opened.notified();
            collector
                .reconcile_worker(&worker, |_| Some(SubscriptionKind::Events))
                .await;
            opened.await;
            monitor.apply_pushed_load(&worker, 0, &stalled_load, Instant::now());
            monitor.flush_pushed_for_test();
            let rt = worker.runtime_state().expect("runtime");
            assert!(rt.pushes_load_records() && rt.engine_stalled());
            assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));

            let (release_tx, release_rx) = sync_mpsc::channel();
            *sink.release.lock() = Some(release_rx);
            let to_loads = collector.reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads));
            let drive = async {
                sink.entered.notified().await;
                assert!(
                    !collector
                        .subscribed_urls()
                        .await
                        .iter()
                        .any(|u| u == worker.url()),
                    "worker must be unfiled while Events -> Loads waits on sink removal"
                );
                if contend_drop {
                    let mut done = collector.deferred_retires.subscribe();
                    let slot_guard = collector.worker_handles.lock().await;
                    drop(stale_none);
                    drop(slot_guard);
                    tokio::time::timeout(Duration::from_secs(5), done.changed())
                        .await
                        .expect("deferred cleanup finished")
                        .expect("deferred retire channel open");
                } else {
                    drop(stale_none);
                }
                assert!(
                    rt.engine_stalled(),
                    "dropping older None reconcile must keep newer engine_stalled (contend_drop={contend_drop})"
                );
                assert_eq!(
                    worker.stall_reason(),
                    Some(StallReason::Wedged),
                    "dropping older None reconcile must keep newer Wedged veto (contend_drop={contend_drop})"
                );
                let _ = release_tx.send(());
            };
            tokio::join!(to_loads, drive);

            {
                let mut handles = collector.worker_handles.lock().await;
                KvEventCollector::<NotifyHost>::lift_reservation(
                    &mut handles,
                    &collector.start(),
                    worker.url(),
                    url_res_id,
                );
            }
            drop(url_done_tx);
            assert!(collector.slot_ids(worker.url()).await.0.is_some());
            assert!(rt.pushes_load_records() && rt.engine_stalled());
            assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
            assert!(monitor.load_snapshot().get(worker.url()).is_some());
            assert!(monitor.has_receipt(worker.url(), 0));
            collector.stop().await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn repeated_retire_and_rejoin_on_blocked_reservation_prunes_cancelled_retiring_entries() {
        let (_, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);

        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:61")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .dp_config(0, 2)
                .build(),
        );
        registry.register(Arc::clone(&worker)).expect("register");

        let (url_done_tx, url_done) = watch::channel(());
        let url_res_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        collector.worker_handles.lock().await.insert(
            worker.url().to_string(),
            Slot::Removing(Reservation {
                id: url_res_id,
                done: url_done,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Loads,
                runtime: None,
                worker_url: worker.url().to_string(),
                unavailable: metrics::Gauge::noop(),
                departing: Vec::new(),
                retiring: Vec::new(),
                _retained: None,
                pending_upgrade: None,
                drained_members: Vec::new(),
            }),
        );

        let loads_key = KvEventCollector::<NotifyHost>::slot_key(&worker).to_string();
        for _ in 0..5 {
            collector
                .reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads))
                .await;
            let mut retire = Box::pin(collector.reconcile_worker(&worker, |_| None));
            let queued = async {
                loop {
                    let ready = {
                        let handles = collector.worker_handles.lock().await;
                        handles.key_of(worker.url()).is_none()
                            && KvEventCollector::<NotifyHost>::ids_under(&handles, &loads_key)
                                == (None, None)
                            && handles.retire_cancels.contains_key(worker.url())
                    };
                    if ready {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            };
            tokio::select! {
                biased;
                () = queued => {}
                () = &mut retire => {
                    panic!("retire must keep waiting while URL reservation is blocked");
                }
            }
            drop(retire);
        }

        let retiring_len = match collector.worker_handles.lock().await.get(worker.url()) {
            Some(Slot::Removing(res)) => res.retiring.len(),
            _ => panic!("expected live URL Removing reservation"),
        };
        assert_eq!(
            retiring_len, 1,
            "cancelled retirement entries must be pruned before inserting another retirement"
        );

        {
            let mut handles = collector.worker_handles.lock().await;
            KvEventCollector::<NotifyHost>::lift_reservation(
                &mut handles,
                &collector.start(),
                worker.url(),
                url_res_id,
            );
        }
        drop(url_done_tx);
        assert_eq!(collector.slot_ids(worker.url()).await, (None, None));
        assert!(collector
            .worker_handles
            .lock()
            .await
            .retire_cancels
            .is_empty());
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn superseded_workers_late_join_does_not_block_replacements_cancelled_stall_retirement() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, runtime::StallReason,
            test_support::LoadReaders, worker::WorkerStatus,
        };

        let (_, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let build_worker = || -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://127.0.0.1:62")
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .dp_config(0, 2)
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };

        let worker_a = build_worker();
        registry
            .register(Arc::clone(&worker_a))
            .expect("register A");
        let opened = host.opened.notified();
        collector
            .reconcile_worker(&worker_a, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };
        monitor.apply_pushed_load(&worker_a, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt_a = worker_a.runtime_state().expect("runtime A");
        assert!(rt_a.engine_stalled());
        assert_eq!(worker_a.stall_reason(), Some(StallReason::Wedged));

        let (passed_tx, passed_rx) = oneshot::channel();
        let (proceed_tx, proceed_rx) = sync_mpsc::channel();
        let collector_a = Arc::clone(&collector);
        let a_handle = Arc::clone(&worker_a);
        let mut passed_tx = Some(passed_tx);
        let mut turn = 0usize;
        #[expect(
            clippy::disallowed_methods,
            reason = "test: pause superseded worker under slot lock on rejoining turn"
        )]
        let task_a = tokio::spawn(async move {
            collector_a
                .reconcile_worker(&a_handle, move |_| {
                    turn += 1;
                    if turn == 2 {
                        if let Some(tx) = passed_tx.take() {
                            let _ = tx.send(());
                        }
                        let _ = proceed_rx.recv();
                    }
                    Some(SubscriptionKind::Loads)
                })
                .await;
        });

        tokio::time::timeout(Duration::from_secs(5), passed_rx)
            .await
            .expect("A reached rejoining turn")
            .expect("A signalled");

        let worker_b = build_worker();
        registry.register_or_replace(Arc::clone(&worker_b));
        let rt_b = worker_b.runtime_state().expect("runtime B");
        assert!(
            Arc::ptr_eq(&rt_a, &rt_b),
            "same-backend replace shares runtime"
        );
        assert!(rt_b.engine_stalled());
        assert_eq!(worker_b.stall_reason(), Some(StallReason::Wedged));

        let mut deferred = collector.deferred_retires.subscribe();
        let mut b_reconcile =
            Box::pin(collector.reconcile_worker(&worker_b, |_| Some(SubscriptionKind::Loads)));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(
            b_reconcile.as_mut().poll(&mut cx).is_pending(),
            "B must block waiting on the slot lock held by A"
        );
        drop(b_reconcile);

        let _ = proceed_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), task_a)
            .await
            .expect("A reconcile finished")
            .expect("A task joined");
        tokio::time::timeout(Duration::from_secs(5), deferred.changed())
            .await
            .expect("B deferred retire finished")
            .expect("deferred retire channel open");

        let slot_key = KvEventCollector::<NotifyHost>::slot_key(&worker_b).to_string();
        {
            let handles = collector.worker_handles.lock().await;
            assert!(
                handles.get(&slot_key).is_none(),
                "engine slot must have no active task or stranded reservation"
            );
            assert!(
                handles.get(worker_b.url()).is_none(),
                "worker URL slot must have no active task or stranded reservation"
            );
        }
        assert!(
            !rt_b.engine_stalled(),
            "superseded A's late join must not prevent B's cancelled guard from clearing engine_stalled"
        );
        assert_eq!(
            worker_b.stall_reason(),
            None,
            "superseded A's late join must not leave replacement B Wedged without a stream"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn cancelling_kind_switch_after_stop_drain_still_retires_engine_stall() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:63");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");
        let opened = host.opened.notified();
        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };
        monitor.apply_pushed_load(&worker, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = worker.runtime_state().expect("runtime");
        assert!(rt.engine_stalled());
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        let mut switch =
            Box::pin(collector.reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads)));
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = &mut switch => {
                panic!("reconcile_worker must block on Events shutdown");
            }
        }

        let mut stop = Box::pin(collector.stop());
        let mut cx = Context::from_waker(Waker::noop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must wait for blocked Removing reservation"
        );
        assert!(
            collector.stopped.load(Ordering::Relaxed),
            "stop() must have run handles.drain()"
        );

        drop(switch);
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() must finish once Events shutdown unblocks");

        assert!(
            !rt.engine_stalled(),
            "cancelling Events -> Loads after stop() drain must retire unstarted engine stall"
        );
        liveness::on_load_poll(&worker, Some(&rt), 0);
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            worker.stall_reason(),
            None,
            "registered worker must not remain Wedged after stop() followed by cancelled kind switch"
        );
    }

    #[tokio::test]
    async fn cancelled_duplicate_reconcile_behind_stop_preserves_still_running_streams_wedged_veto()
    {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, runtime::StallReason,
            test_support::LoadReaders, worker::WorkerStatus,
        };

        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let worker_a = unconnected_grpc_worker_at("grpc://127.0.0.1:64");
        let worker_b = unconnected_grpc_worker_at("grpc://127.0.0.1:65");
        for worker in [&worker_a, &worker_b] {
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(worker)).expect("register");
            let opened = host.opened.notified();
            tokio::pin!(opened);
            opened.as_mut().enable();
            collector
                .reconcile_worker(worker, |_| Some(SubscriptionKind::Events))
                .await;
            opened.await;
        }

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);

        let lock_guard = collector.worker_handles.lock().await;
        let mut stop = Box::pin(collector.stop());
        let mut cx = Context::from_waker(Waker::noop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must queue on the held slot lock"
        );
        let want_events = |_: &Arc<dyn Worker>| Some(SubscriptionKind::Events);
        let mut dup_a = Box::pin(collector.reconcile_worker(&worker_a, want_events));
        let mut dup_b = Box::pin(collector.reconcile_worker(&worker_b, want_events));
        assert!(
            dup_a.as_mut().poll(&mut cx).is_pending(),
            "duplicate reconcile for A must queue behind stop()"
        );
        assert!(
            dup_b.as_mut().poll(&mut cx).is_pending(),
            "duplicate reconcile for B must queue behind stop()"
        );
        drop(lock_guard);

        let entered = sink.entered.notified();
        tokio::pin!(entered);
        entered.as_mut().enable();
        tokio::select! {
            biased;
            () = &mut entered => {}
            () = &mut stop => {
                panic!("stop() must block while the first subscription's teardown is held");
            }
        }

        let removed = sink.removed_urls.lock().clone();
        assert_eq!(
            removed.len(),
            1,
            "stop() drains subscriptions sequentially; only one subscription may be tearing down"
        );
        let (still_running, dup_still_running, dup_stopping) = if removed[0] == worker_a.url() {
            (&worker_b, dup_b, dup_a)
        } else {
            assert_eq!(removed[0], worker_b.url());
            (&worker_a, dup_a, dup_b)
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };
        monitor.apply_pushed_load(still_running, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = still_running.runtime_state().expect("runtime");
        assert!(rt.engine_stalled());
        assert_eq!(still_running.stall_reason(), Some(StallReason::Wedged));

        let mut deferred = collector.deferred_retires.subscribe();
        drop(dup_stopping);
        drop(dup_still_running);
        tokio::time::timeout(Duration::from_secs(5), deferred.changed())
            .await
            .expect("deferred cleanup finished")
            .expect("deferred channel open");
        assert_eq!(
            sink.removed_urls.lock().len(),
            1,
            "second subscription must still be running when the duplicate reconcile drops"
        );
        assert!(
            rt.engine_stalled(),
            "cancelled duplicate reconcile behind stop() must not clear a still-running stream's engine_stalled"
        );
        assert_eq!(
            still_running.stall_reason(),
            Some(StallReason::Wedged),
            "cancelled duplicate reconcile behind stop() must not clear a still-running stream's Wedged veto"
        );

        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() must finish once first subscription teardown unblocks");
        assert_eq!(sink.removed_urls.lock().len(), 2);
    }

    #[tokio::test]
    async fn completed_duplicate_reconcile_behind_stop_preserves_still_running_streams_wedged_veto()
    {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let worker_a = unconnected_grpc_worker_at("grpc://127.0.0.1:66");
        let worker_b = unconnected_grpc_worker_at("grpc://127.0.0.1:67");
        let worker_c = unconnected_grpc_worker_at("grpc://127.0.0.1:68");
        for worker in [&worker_a, &worker_b] {
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(worker)).expect("register");
            let opened = host.opened.notified();
            tokio::pin!(opened);
            opened.as_mut().enable();
            collector
                .reconcile_worker(worker, |_| Some(SubscriptionKind::Events))
                .await;
            opened.await;
        }
        worker_c.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker_c)).expect("register");
        monitor.apply_pushed_load(&worker_c, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt_c = worker_c.runtime_state().expect("runtime c");
        assert!(rt_c.engine_stalled());
        assert_eq!(worker_c.stall_reason(), Some(StallReason::Wedged));

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);

        let lock_guard = collector.worker_handles.lock().await;
        let mut stop = Box::pin(collector.stop());
        let mut cx = Context::from_waker(Waker::noop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must queue on the held slot lock"
        );
        let want_events = |_: &Arc<dyn Worker>| Some(SubscriptionKind::Events);
        let mut dup_a = Box::pin(collector.reconcile_worker(&worker_a, want_events));
        let mut dup_b = Box::pin(collector.reconcile_worker(&worker_b, want_events));
        let mut add_c = Box::pin(collector.reconcile_worker(&worker_c, want_events));
        assert!(
            dup_a.as_mut().poll(&mut cx).is_pending(),
            "duplicate reconcile for A must queue behind stop()"
        );
        assert!(
            dup_b.as_mut().poll(&mut cx).is_pending(),
            "duplicate reconcile for B must queue behind stop()"
        );
        assert!(
            add_c.as_mut().poll(&mut cx).is_pending(),
            "non-member reconcile for C must queue behind stop()"
        );
        drop(lock_guard);

        let entered = sink.entered.notified();
        tokio::pin!(entered);
        entered.as_mut().enable();
        tokio::select! {
            biased;
            () = &mut entered => {}
            () = &mut stop => {
                panic!("stop() must block while the first subscription's teardown is held");
            }
        }

        let removed = sink.removed_urls.lock().clone();
        assert_eq!(
            removed.len(),
            1,
            "stop() drains subscriptions sequentially; only one subscription may be tearing down"
        );
        let still_running = if removed[0] == worker_a.url() {
            &worker_b
        } else {
            assert_eq!(removed[0], worker_b.url());
            &worker_a
        };

        monitor.apply_pushed_load(still_running, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = still_running.runtime_state().expect("runtime");
        assert!(rt.engine_stalled());
        assert_eq!(still_running.stall_reason(), Some(StallReason::Wedged));

        tokio::time::timeout(Duration::from_secs(5), dup_a)
            .await
            .expect("dup_a completed behind stop()");
        tokio::time::timeout(Duration::from_secs(5), dup_b)
            .await
            .expect("dup_b completed behind stop()");
        tokio::time::timeout(Duration::from_secs(5), add_c)
            .await
            .expect("add_c completed behind stop()");

        assert_eq!(
            sink.removed_urls.lock().len(),
            1,
            "second subscription must still be running when the duplicate reconcile completes"
        );
        assert!(
            rt.engine_stalled(),
            "completed duplicate reconcile behind stop() must not clear a still-running stream's engine_stalled"
        );
        assert_eq!(
            still_running.stall_reason(),
            Some(StallReason::Wedged),
            "completed duplicate reconcile behind stop() must not clear a still-running stream's Wedged veto"
        );
        assert!(
            !rt_c.engine_stalled(),
            "non-member worker completing behind stop() must still retire unstarted engine_stalled"
        );
        liveness::on_load_poll(&worker_c, Some(&rt_c), 0);
        liveness::sweep_with(
            &worker_c,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            worker_c.stall_reason(),
            None,
            "non-member worker must not stay Wedged after completing behind stop()"
        );

        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() must finish once first subscription teardown unblocks");
        assert_eq!(sink.removed_urls.lock().len(), 2);

        let (sink2, host2) = NotifyHost::pair();
        let registry2 = Arc::new(WorkerRegistry::new());
        let monitor2 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry2),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector2 = KvEventCollector::new(Arc::clone(&host2));
        collector2.set_worker_registry(&registry2);
        collector2.set_load_sink(&monitor2);

        let worker_d = unconnected_grpc_worker_at("grpc://127.0.0.1:69");
        worker_d.set_status(WorkerStatus::Ready);
        registry2.register(Arc::clone(&worker_d)).expect("register");
        let opened = host2.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector2
            .reconcile_worker(&worker_d, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;

        monitor2.apply_pushed_load(&worker_d, 0, &stalled_load, Instant::now());
        monitor2.flush_pushed_for_test();
        let rt_d = worker_d.runtime_state().expect("runtime d");
        assert!(rt_d.engine_stalled());
        assert_eq!(worker_d.stall_reason(), Some(StallReason::Wedged));

        let (release_tx2, release_rx2) = sync_mpsc::channel();
        *sink2.release.lock() = Some(release_rx2);
        let mut switch =
            Box::pin(collector2.reconcile_worker(&worker_d, |_| Some(SubscriptionKind::Loads)));
        tokio::select! {
            biased;
            () = sink2.entered.notified() => {}
            () = &mut switch => {
                panic!("reconcile_worker must block on Events shutdown");
            }
        }

        let mut stop2 = Box::pin(collector2.stop());
        assert!(
            stop2.as_mut().poll(&mut cx).is_pending(),
            "stop() must wait for blocked Removing reservation"
        );
        assert!(collector2.stopped.load(Ordering::Relaxed));

        let _ = release_tx2.send(());
        tokio::time::timeout(Duration::from_secs(5), stop2)
            .await
            .expect("stop() must finish once Events shutdown unblocks");
        tokio::time::timeout(Duration::from_secs(5), switch)
            .await
            .expect("detached kind-switch reconcile must complete after stop()");

        assert!(
            !rt_d.engine_stalled(),
            "detached kind-switch worker completing after stop() drain must retire engine_stalled"
        );
        liveness::on_load_poll(&worker_d, Some(&rt_d), 0);
        liveness::sweep_with(
            &worker_d,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            worker_d.stall_reason(),
            None,
            "detached kind-switch worker must not stay Wedged after completing behind stop()"
        );
    }

    #[tokio::test]
    async fn draining_removing_slot_after_stop_still_retires_stranded_rank_stall() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let (_, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base_url = "grpc://127.0.0.1:70";
        let make_rank = |rank: usize| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(base_url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .dp_config(rank, 3)
                    .build(),
            )
        };
        let (rank0, rank1, rank2) = (make_rank(0), make_rank(1), make_rank(2));
        for worker in [&rank0, &rank1, &rank2] {
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(worker)).expect("register");
            collector
                .reconcile_worker(worker, |_| Some(SubscriptionKind::Loads))
                .await;
        }

        let shared = KvEventCollector::<NotifyHost>::slot_key(&rank0).to_string();
        let old_sub = match collector.worker_handles.lock().await.remove(&shared) {
            Some(Slot::Active(sub)) => sub,
            _ => panic!("expected active shared Loads slot"),
        };
        let _ = old_sub.shutdown_tx.send(());
        let _ = old_sub.handle.await;

        let (loads_shutdown_tx, loads_shutdown_rx) = oneshot::channel();
        let (loads_done_tx, loads_done_rx) = watch::channel(());
        let (loads_entered_tx, mut loads_entered_rx) = oneshot::channel();
        let (loads_release_tx, loads_release_rx) = oneshot::channel::<()>();
        let loads_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let loads_roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers([
            &rank0, &rank1, &rank2,
        ])));
        let loads_roster_obs = Arc::clone(&loads_roster);
        let loads_roster_weak = Arc::downgrade(&loads_roster);
        let loads_key_task = shared.clone();
        let collector_task = Arc::clone(&collector);
        #[expect(
            clippy::disallowed_methods,
            reason = "test subscription task awaited before test exit"
        )]
        let loads_handle = tokio::spawn(async move {
            let _roster = loads_roster;
            let _ = loads_shutdown_rx.await;
            let _ = loads_entered_tx.send(());
            let _ = loads_release_rx.await;
            drop(_roster);
            let start = collector_task.start();
            KvEventCollector::<NotifyHost>::lift_turn(
                &start,
                &loads_key_task,
                loads_id,
                false,
                &OnceLock::new(),
                None,
            )
            .await;
            drop(loads_done_tx);
        });
        {
            let mut handles = collector.worker_handles.lock().await;
            handles.insert(
                shared.clone(),
                Slot::Active(WorkerSubscription {
                    id: loads_id,
                    handle: loads_handle,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Loads,
                    worker_url: rank0.url().to_string(),
                    roster: loads_roster_weak,
                    runtime: rank0.runtime_state().as_ref().map(Arc::downgrade),
                    shutdown_tx: loads_shutdown_tx,
                    done: loads_done_rx,
                    join_error: metrics::Counter::noop(),
                    unavailable: metrics::Gauge::noop(),
                    started: Arc::new(AtomicBool::new(true)),
                    drained_members: Arc::default(),
                    ended: false,
                    streamless: false,
                }),
            );
        }

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };
        for (rank, worker) in [(1i32, &rank1), (2i32, &rank2)] {
            monitor.apply_pushed_load(worker, rank, &stalled_load, Instant::now());
        }
        monitor.flush_pushed_for_test();
        let rt1 = rank1.runtime_state().expect("runtime 1");
        let rt2 = rank2.runtime_state().expect("runtime 2");
        assert!(rt1.engine_stalled() && rt2.engine_stalled());
        assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
        assert_eq!(rank2.stall_reason(), Some(StallReason::Wedged));

        let mut rank0_switch =
            Box::pin(collector.reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events)));
        tokio::select! {
            biased;
            res = &mut loads_entered_rx => res.expect("shared Loads entered shutdown"),
            () = &mut rank0_switch => {
                panic!("rank 0 switch must block on shared Loads shutdown");
            }
        }
        assert!(
            loads_roster_obs.load().all().is_empty(),
            "begin_removal must empty the shared Loads roster"
        );
        {
            let handles = collector.worker_handles.lock().await;
            assert!(matches!(handles.get(&shared), Some(Slot::Removing(_))));
            assert_eq!(handles.key_of(rank1.url()), Some(shared.as_str()));
            assert_eq!(handles.key_of(rank2.url()), Some(shared.as_str()));
        }

        let mut cx = Context::from_waker(Waker::noop());
        let mut rank1_waiter =
            Box::pin(collector.reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads)));
        let mut rank2_waiter =
            Box::pin(collector.reconcile_worker(&rank2, |_| Some(SubscriptionKind::Loads)));
        assert!(
            rank1_waiter.as_mut().poll(&mut cx).is_pending(),
            "rank 1 Loads reconcile must park on Removing reservation"
        );
        assert!(
            rank2_waiter.as_mut().poll(&mut cx).is_pending(),
            "rank 2 Loads reconcile must park on Removing reservation"
        );
        assert!(
            collector.worker_handles.try_lock().is_ok(),
            "waiters must release slot lock before awaiting Removing reservation"
        );

        let mut stop = Box::pin(collector.stop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must wait for blocked Removing reservation"
        );
        assert!(collector.stopped.load(Ordering::Relaxed));

        let _ = loads_release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() must finish once shared Loads shutdown unblocks");
        tokio::time::timeout(Duration::from_secs(5), rank0_switch)
            .await
            .expect("rank 0 switch must complete after stop()");

        drop(rank1_waiter);
        assert!(
            !rt1.engine_stalled(),
            "dropping rank 1's Loads waiter after stop() drained a Removing slot must retire engine_stalled"
        );
        liveness::on_load_poll(&rank1, Some(&rt1), 0);
        liveness::sweep_with(
            &rank1,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            rank1.stall_reason(),
            None,
            "fallback polls must not preserve Wedged after stranded rank 1's waiter drops"
        );

        tokio::time::timeout(Duration::from_secs(5), rank2_waiter)
            .await
            .expect("rank 2 waiter must complete after stop()");
        assert!(
            !rt2.engine_stalled(),
            "completing rank 2's Loads waiter after stop() drained a Removing slot must retire engine_stalled"
        );
        liveness::on_load_poll(&rank2, Some(&rt2), 0);
        liveness::sweep_with(
            &rank2,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            rank2.stall_reason(),
            None,
            "fallback polls must not preserve Wedged after stranded rank 2's waiter completes"
        );
    }

    #[tokio::test]
    async fn never_started_events_task_behind_stop_retires_inherited_stall() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let worker_a = unconnected_grpc_worker_at("grpc://127.0.0.1:71");
        let worker_b = unconnected_grpc_worker_at("grpc://127.0.0.1:72");
        let worker_c = unconnected_grpc_worker_at("grpc://127.0.0.1:73");
        for worker in [&worker_a, &worker_b, &worker_c] {
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(worker)).expect("register");
            monitor.apply_pushed_load(worker, 0, &stalled_load, Instant::now());
        }
        monitor.flush_pushed_for_test();
        let rt_a = worker_a.runtime_state().expect("runtime a");
        let rt_b = worker_b.runtime_state().expect("runtime b");
        let rt_c = worker_c.runtime_state().expect("runtime c");
        for (worker, rt) in [(&worker_a, &rt_a), (&worker_b, &rt_b), (&worker_c, &rt_c)] {
            assert!(rt.engine_stalled());
            assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
        }

        let mut cx = Context::from_waker(Waker::noop());
        let want_events = |_: &Arc<dyn Worker>| Some(SubscriptionKind::Events);
        for worker in [&worker_a, &worker_b, &worker_c] {
            let mut add = Box::pin(collector.reconcile_worker(worker, want_events));
            assert!(
                add.as_mut().poll(&mut cx).is_ready(),
                "initial Events reconcile must spawn task synchronously before first poll"
            );
        }
        assert!(
            sink.urls.lock().is_empty(),
            "spawned Events tasks must not have been polled yet"
        );

        let lock_guard = collector
            .worker_handles
            .try_lock()
            .expect("slot lock must be uncontended");
        assert_eq!(lock_guard.join_gen(&worker_a), 1);
        assert_eq!(lock_guard.join_gen(&worker_b), 1);
        assert_eq!(lock_guard.join_gen(&worker_c), 1);

        let mut stop = Box::pin(collector.stop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must queue on the held slot lock"
        );
        let mut dup_a = Box::pin(collector.reconcile_worker(&worker_a, want_events));
        let mut dup_b = Box::pin(collector.reconcile_worker(&worker_b, want_events));
        assert!(
            dup_a.as_mut().poll(&mut cx).is_pending(),
            "duplicate reconcile for A must queue behind stop()"
        );
        assert!(
            dup_b.as_mut().poll(&mut cx).is_pending(),
            "duplicate reconcile for B must queue behind stop()"
        );
        drop(lock_guard);

        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must drain slots and park awaiting never-started tasks"
        );
        assert!(collector.stopped.load(Ordering::Relaxed));
        assert!(
            sink.urls.lock().is_empty(),
            "Events tasks must still be unpolled right after stop() drains"
        );

        assert!(
            dup_a.as_mut().poll(&mut cx).is_ready(),
            "completed duplicate reconcile for A must finish synchronously behind stop()"
        );
        drop(dup_b);

        assert!(
            !rt_a.engine_stalled(),
            "completed duplicate behind stop() for never-started Events task must retire inherited engine_stalled"
        );
        assert!(
            !rt_b.engine_stalled(),
            "cancelled duplicate behind stop() for never-started Events task must retire inherited engine_stalled"
        );

        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() must finish once never-started tasks exit");
        assert!(
            sink.urls.lock().is_empty(),
            "never-started Events tasks must exit before opening any stream"
        );
        assert!(
            !rt_c.engine_stalled(),
            "never-started Events task exiting after stop() drain must retire inherited engine_stalled without a duplicate"
        );
        for (worker, rt) in [(&worker_a, &rt_a), (&worker_b, &rt_b), (&worker_c, &rt_c)] {
            liveness::on_load_poll(worker, Some(rt), 0);
            liveness::sweep_with(
                worker,
                Duration::from_secs(60),
                Duration::ZERO,
                Duration::from_secs(60),
            );
            assert_eq!(
                worker.stall_reason(),
                None,
                "fallback polls must not preserve Wedged after never-started Events task exited"
            );
        }

        struct StopInOpenHost {
            collector: OnceLock<Weak<KvEventCollector<Self>>>,
            opened: AtomicUsize,
            drained_done: parking_lot::Mutex<Option<watch::Receiver<()>>>,
            done_ready: tokio::sync::Notify,
        }

        impl KvEventHost for StopInOpenHost {
            type Sink = NotifySink;
            type Ticket = ();

            fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}

            fn open(
                &self,
                (): (),
                _: &Arc<dyn Worker>,
                _: &str,
            ) -> Option<KvEventFeed<NotifySink>> {
                self.opened.fetch_add(1, Ordering::AcqRel);
                if let Some(collector) = self.collector.get().and_then(Weak::upgrade) {
                    collector.stopped.store(true, Ordering::SeqCst);
                    if let Ok(mut handles) = collector.worker_handles.try_lock() {
                        for (_, slot) in KvEventCollector::<Self>::drain_slots(&mut handles) {
                            if let Slot::Active(sub) = slot {
                                *self.drained_done.lock() = Some(sub.done);
                            }
                        }
                    }
                }
                self.done_ready.notify_one();
                None
            }
        }

        let skip_host = Arc::new(StopInOpenHost {
            collector: OnceLock::new(),
            opened: AtomicUsize::new(0),
            drained_done: parking_lot::Mutex::new(None),
            done_ready: tokio::sync::Notify::new(),
        });
        let skip_registry = Arc::new(WorkerRegistry::new());
        let skip_monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&skip_registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let skip_collector = Arc::new(KvEventCollector::new(Arc::clone(&skip_host)));
        let _ = skip_host.collector.set(Arc::downgrade(&skip_collector));
        skip_collector.set_worker_registry(&skip_registry);
        skip_collector.set_load_sink(&skip_monitor);

        let worker_skip = unconnected_grpc_worker_at("grpc://127.0.0.1:74");
        worker_skip.set_status(WorkerStatus::Ready);
        skip_registry
            .register(Arc::clone(&worker_skip))
            .expect("register");
        skip_monitor.apply_pushed_load(&worker_skip, 0, &stalled_load, Instant::now());
        skip_monitor.flush_pushed_for_test();
        let rt_skip = worker_skip.runtime_state().expect("runtime skip");
        assert!(rt_skip.engine_stalled());
        assert_eq!(worker_skip.stall_reason(), Some(StallReason::Wedged));

        let ready = skip_host.done_ready.notified();
        tokio::pin!(ready);
        ready.as_mut().enable();
        skip_collector
            .reconcile_worker(&worker_skip, want_events)
            .await;
        tokio::time::timeout(Duration::from_secs(5), ready)
            .await
            .expect("open_stream ran");
        let mut drained_done = skip_host
            .drained_done
            .lock()
            .take()
            .expect("drained subscription done watch");
        assert!(
            tokio::time::timeout(Duration::from_secs(5), drained_done.changed())
                .await
                .expect("task exited after Skip")
                .is_err(),
            "done watch closes when task exits"
        );
        assert_eq!(skip_host.opened.load(Ordering::Acquire), 1);
        assert_eq!(
            skip_collector
                .worker_handles
                .lock()
                .await
                .join_gen(&worker_skip),
            2,
            "drain during open_stream must observe started task and bump join_gen"
        );
        assert!(
            !rt_skip.engine_stalled(),
            "task returning Skip after stop() drained must retire inherited engine_stalled on exit"
        );
        liveness::on_load_poll(&worker_skip, Some(&rt_skip), 0);
        liveness::sweep_with(
            &worker_skip,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            worker_skip.stall_reason(),
            None,
            "fallback polls must not preserve Wedged after Skip exit behind stop() drain"
        );
    }

    #[tokio::test]
    async fn stale_duplicate_shared_loads_waiter_refreshes_join_gen_and_retires_after_stop() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let (_, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base_url = "grpc://127.0.0.1:75";
        let make_rank = |rank: usize| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(base_url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .dp_config(rank, 3)
                    .build(),
            )
        };
        let (rank0, rank1, rank2) = (make_rank(0), make_rank(1), make_rank(2));
        for worker in [&rank0, &rank1, &rank2] {
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(worker)).expect("register");
        }
        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Loads))
            .await;

        let shared = KvEventCollector::<NotifyHost>::slot_key(&rank0).to_string();
        let old_sub = match collector.worker_handles.lock().await.remove(&shared) {
            Some(Slot::Active(sub)) => sub,
            _ => panic!("expected active shared Loads slot"),
        };
        let _ = old_sub.shutdown_tx.send(());
        let _ = old_sub.handle.await;

        let (loads_shutdown_tx, loads_shutdown_rx) = oneshot::channel();
        let (loads_done_tx, loads_done_rx) = watch::channel(());
        let (loads_entered_tx, loads_entered_rx) = oneshot::channel();
        let (loads_release_tx, loads_release_rx) = oneshot::channel::<()>();
        let loads_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let loads_roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers([&rank0])));
        let loads_roster_obs = Arc::clone(&loads_roster);
        let loads_roster_weak = Arc::downgrade(&loads_roster);
        let loads_key_task = shared.clone();
        let collector_task = Arc::clone(&collector);
        #[expect(
            clippy::disallowed_methods,
            reason = "test subscription task awaited before test exit"
        )]
        let loads_handle = tokio::spawn(async move {
            let _roster = loads_roster;
            let _ = loads_shutdown_rx.await;
            let _ = loads_entered_tx.send(());
            let _ = loads_release_rx.await;
            drop(_roster);
            let start = collector_task.start();
            KvEventCollector::<NotifyHost>::lift_turn(
                &start,
                &loads_key_task,
                loads_id,
                false,
                &OnceLock::new(),
                None,
            )
            .await;
            drop(loads_done_tx);
        });
        {
            let mut handles = collector.worker_handles.lock().await;
            if let Some(m) = handles.member(&shared, rank0.url()) {
                m.connected.store(true, Ordering::SeqCst);
            }
            handles.insert(
                shared.clone(),
                Slot::Active(WorkerSubscription {
                    id: loads_id,
                    handle: loads_handle,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Loads,
                    worker_url: rank0.url().to_string(),
                    roster: loads_roster_weak,
                    runtime: rank0.runtime_state().as_ref().map(Arc::downgrade),
                    shutdown_tx: loads_shutdown_tx,
                    done: loads_done_rx,
                    join_error: metrics::Counter::noop(),
                    unavailable: metrics::Gauge::noop(),
                    started: Arc::new(AtomicBool::new(true)),
                    drained_members: Arc::default(),
                    ended: false,
                    streamless: false,
                }),
            );
            assert_eq!(handles.join_gen(&rank1), 0);
            assert_eq!(handles.join_gen(&rank2), 0);
        }

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        let lock_guard = collector.worker_handles.lock().await;
        let mut cx = Context::from_waker(Waker::noop());
        let want_loads = |_: &Arc<dyn Worker>| Some(SubscriptionKind::Loads);
        let mut rank1_join = Box::pin(collector.reconcile_worker(&rank1, want_loads));
        let mut rank2_join = Box::pin(collector.reconcile_worker(&rank2, want_loads));
        let mut rank0_switch =
            Box::pin(collector.reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events)));
        let mut rank1_dup = Box::pin(collector.reconcile_worker(&rank1, want_loads));
        let mut rank2_dup = Box::pin(collector.reconcile_worker(&rank2, want_loads));
        assert!(rank1_join.as_mut().poll(&mut cx).is_pending());
        assert!(rank2_join.as_mut().poll(&mut cx).is_pending());
        assert!(rank0_switch.as_mut().poll(&mut cx).is_pending());
        assert!(rank1_dup.as_mut().poll(&mut cx).is_pending());
        assert!(rank2_dup.as_mut().poll(&mut cx).is_pending());
        drop(lock_guard);

        assert!(
            rank1_join.as_mut().poll(&mut cx).is_ready(),
            "rank 1 initial join must succeed and advance join_gen to 1"
        );
        assert!(
            rank2_join.as_mut().poll(&mut cx).is_ready(),
            "rank 2 initial join must succeed and advance join_gen to 1"
        );
        loads_roster_obs.load().mark_connected();

        for (rank, worker) in [(1i32, &rank1), (2i32, &rank2)] {
            monitor.apply_pushed_load(worker, rank, &stalled_load, Instant::now());
        }
        monitor.flush_pushed_for_test();
        let rt1 = rank1.runtime_state().expect("runtime 1");
        let rt2 = rank2.runtime_state().expect("runtime 2");
        assert!(rt1.engine_stalled() && rt2.engine_stalled());
        assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
        assert_eq!(rank2.stall_reason(), Some(StallReason::Wedged));

        assert!(
            rank0_switch.as_mut().poll(&mut cx).is_pending(),
            "rank 0 switch must leave shared Loads and park on shutdown"
        );
        assert!(
            loads_roster_obs.load().all().is_empty(),
            "begin_removal must empty the shared Loads roster"
        );
        assert!(
            rank1_dup.as_mut().poll(&mut cx).is_pending(),
            "duplicate rank 1 waiter must park on Removing reservation"
        );
        assert!(
            rank2_dup.as_mut().poll(&mut cx).is_pending(),
            "duplicate rank 2 waiter must park on Removing reservation"
        );
        {
            let handles = collector
                .worker_handles
                .try_lock()
                .expect("waiters must release slot lock before awaiting Removing");
            assert!(matches!(handles.get(&shared), Some(Slot::Removing(_))));
            assert_eq!(handles.key_of(rank1.url()), Some(shared.as_str()));
            assert_eq!(handles.key_of(rank2.url()), Some(shared.as_str()));
            assert_eq!(handles.join_gen(&rank1), 1);
            assert_eq!(handles.join_gen(&rank2), 1);
        }

        tokio::time::timeout(Duration::from_secs(5), loads_entered_rx)
            .await
            .expect("stand-in Loads task received shutdown")
            .expect("entered channel open");

        let mut stop = Box::pin(collector.stop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must wait for blocked Removing reservation"
        );
        assert!(collector.stopped.load(Ordering::Relaxed));
        {
            let handles = collector
                .worker_handles
                .try_lock()
                .expect("stop() releases slot lock while awaiting Removing");
            assert_eq!(handles.join_gen(&rank1), 1);
            assert_eq!(handles.join_gen(&rank2), 1);
        }

        assert!(
            rt1.engine_stalled() && rt2.engine_stalled(),
            "connected Removing reservation must not retire stalls before duplicate waiters act"
        );
        drop(rank2_dup);
        assert!(
            !rt2.engine_stalled(),
            "dropped stale-armed duplicate rank 2 waiter must retire engine_stalled before task exit"
        );
        liveness::on_load_poll(&rank2, Some(&rt2), 0);
        liveness::sweep_with(
            &rank2,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            rank2.stall_reason(),
            None,
            "fallback polls must not preserve Wedged after dropped duplicate rank 2 waiter retires"
        );
        assert!(
            rt1.engine_stalled(),
            "dropping rank 2 duplicate must leave rank 1 stalled until rank 1 duplicate runs"
        );

        let _ = loads_release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() must finish once shared Loads shutdown unblocks");
        tokio::time::timeout(Duration::from_secs(5), rank0_switch)
            .await
            .expect("rank 0 switch must complete after stop()");
        assert!(
            rt1.engine_stalled(),
            "lift_reservation must not mask rank 1 duplicate waiter cleanup on a connected stream"
        );

        tokio::time::timeout(Duration::from_secs(5), rank1_dup)
            .await
            .expect("rank 1 duplicate waiter must complete after stop()");
        assert!(
            !rt1.engine_stalled(),
            "completed stale-armed duplicate rank 1 waiter must retire engine_stalled after stop()"
        );
        liveness::on_load_poll(&rank1, Some(&rt1), 0);
        liveness::sweep_with(
            &rank1,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            rank1.stall_reason(),
            None,
            "fallback polls must not preserve Wedged after completed duplicate rank 1 waiter retires"
        );
    }

    #[tokio::test]
    async fn post_drain_duplicate_reconcile_during_stop_preserves_still_running_streams_wedged_veto(
    ) {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let worker_a = unconnected_grpc_worker_at("grpc://127.0.0.1:81");
        let worker_b = unconnected_grpc_worker_at("grpc://127.0.0.1:82");
        let worker_c = unconnected_grpc_worker_at("grpc://127.0.0.1:83");
        for worker in [&worker_a, &worker_b] {
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(worker)).expect("register");
            let opened = host.opened.notified();
            tokio::pin!(opened);
            opened.as_mut().enable();
            collector
                .reconcile_worker(worker, |_| Some(SubscriptionKind::Events))
                .await;
            opened.await;
            if let Some(Slot::Active(sub)) = collector.worker_handles.lock().await.get(worker.url())
            {
                sub.mark_connected();
            }
        }
        worker_c.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker_c)).expect("register");
        monitor.apply_pushed_load(&worker_c, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt_c = worker_c.runtime_state().expect("runtime c");
        assert!(rt_c.engine_stalled());
        assert_eq!(worker_c.stall_reason(), Some(StallReason::Wedged));

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);

        let entered = sink.entered.notified();
        tokio::pin!(entered);
        entered.as_mut().enable();
        let mut stop = Box::pin(collector.stop());
        tokio::select! {
            biased;
            () = &mut entered => {}
            () = &mut stop => {
                panic!("stop() must block while the first subscription's teardown is held");
            }
        }
        let removed = sink.removed_urls.lock().clone();
        assert_eq!(removed.len(), 1);
        let still_running = if removed[0] == worker_a.url() {
            &worker_b
        } else {
            assert_eq!(removed[0], worker_b.url());
            &worker_a
        };

        monitor.apply_pushed_load(still_running, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = still_running.runtime_state().expect("runtime");
        assert!(rt.engine_stalled());
        assert_eq!(still_running.stall_reason(), Some(StallReason::Wedged));

        let want_events = |_: &Arc<dyn Worker>| Some(SubscriptionKind::Events);
        // Armed AFTER drain_slots, so arm_retire snapshots the already-bumped join_gen.
        collector.reconcile_worker(still_running, want_events).await;
        collector
            .on_worker_added_without_stream(still_running)
            .await;
        let mut cancelled_dup = Box::pin(collector.reconcile_worker(still_running, want_events));
        let mut cx = Context::from_waker(Waker::noop());
        {
            let _lock = collector.worker_handles.lock().await;
            assert!(cancelled_dup.as_mut().poll(&mut cx).is_pending());
        }
        drop(cancelled_dup);

        // Armed AFTER drain_slots while still_running is live, dropped after stop() completes.
        let post_exit_guard = collector.arm_retire(still_running, true);

        collector
            .retire_unstarted_stalls_async(&[Arc::clone(still_running), Arc::clone(&worker_c)])
            .await;

        assert_eq!(
            sink.removed_urls.lock().len(),
            1,
            "second subscription must still be running during post-drain checks"
        );
        assert!(
            rt.pushes_load_records() && monitor.load_snapshot().get(still_running.url()).is_some(),
            "a post-drain add without a stream must not withdraw a still-running stream's loads"
        );
        assert!(
            rt.engine_stalled(),
            "post-drain duplicate reconcile must not clear a still-running stream's engine_stalled"
        );
        assert_eq!(
            still_running.stall_reason(),
            Some(StallReason::Wedged),
            "post-drain duplicate reconcile must not clear a still-running stream's Wedged veto"
        );
        assert!(
            !rt_c.engine_stalled(),
            "unjoined non-member worker must still retire engine_stalled during stop()"
        );

        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() must finish once first subscription unblocks");
        assert_eq!(sink.removed_urls.lock().len(), 2);

        drop(post_exit_guard);
        collector
            .on_worker_added_without_stream(still_running)
            .await;
        assert!(rt.pushes_load_records());
        assert!(
            rt.engine_stalled(),
            "duplicate armed while draining producer ran must not clear its Wedged stall after exit"
        );
        liveness::on_load_poll(still_running, Some(&rt), 0);
        liveness::sweep_with(
            still_running,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            still_running.stall_reason(),
            Some(StallReason::Wedged),
            "connected stream's fresh Wedged veto must survive stop() and post-drain duplicates"
        );
    }

    #[tokio::test]
    async fn cancelling_kind_switch_retires_detached_push_state_without_false_unreachable() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let healthy_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            ..Default::default()
        };
        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        // 1. Cancel Events -> Loads during shutdown wait after a healthy push: no stale push
        //    state or false Unreachable on sweep.
        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:84");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");
        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor.apply_pushed_load(&worker, 0, &healthy_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = worker.runtime_state().expect("runtime");
        assert!(rt.pushes_load_records());
        assert!(monitor.load_snapshot().get(worker.url()).is_some());
        assert!(monitor.has_receipt(worker.url(), 0));

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = collector.reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads)) => {
                panic!("Events -> Loads must block on Events shutdown");
            }
        }
        let mut done = match collector.worker_handles.lock().await.get(worker.url()) {
            Some(Slot::Removing(res)) => res.done.clone(),
            _ => panic!("expected Removing reservation"),
        };
        let _ = release_tx.send(());
        let _ = done.changed().await;

        assert!(
            !rt.pushes_load_records(),
            "cancelling Events -> Loads must clear pushed_loads on detached worker"
        );
        assert!(
            monitor.load_snapshot().get(worker.url()).is_none(),
            "cancelling Events -> Loads must withdraw detached pushed report"
        );
        assert!(
            !monitor.has_receipt(worker.url(), 0),
            "cancelling Events -> Loads must clear detached push receipts"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_millis(1),
        );
        assert_eq!(
            worker.stall_reason(),
            None,
            "silence after cancelled Events -> Loads must not falsely mark worker Unreachable"
        );

        // 2. Contended cancellation must not retire if the worker rejoined before cleanup runs.
        let rejoined = unconnected_grpc_worker_at("grpc://127.0.0.1:85");
        rejoined.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&rejoined)).expect("register");
        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .reconcile_worker(&rejoined, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor.apply_pushed_load(&rejoined, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rejoined_rt = rejoined.runtime_state().expect("rejoined runtime");

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        let mut switch =
            Box::pin(collector.reconcile_worker(&rejoined, |_| Some(SubscriptionKind::Loads)));
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = &mut switch => {
                panic!("Events -> Loads must block on Events shutdown");
            }
        }
        let mut deferred_done = collector.deferred_retires.subscribe();
        let slot_guard = collector.worker_handles.lock().await;
        drop(switch);
        drop(slot_guard);
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), deferred_done.changed())
            .await
            .expect("deferred cleanup finished")
            .expect("deferred channel open");
        assert!(!rejoined_rt.pushes_load_records() && !rejoined_rt.engine_stalled());

        // Rejoin, push again, then confirm cancelling while contended behind a newer join preserves state.
        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .reconcile_worker(&rejoined, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor.apply_pushed_load(&rejoined, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        let mut switch2 =
            Box::pin(collector.reconcile_worker(&rejoined, |_| Some(SubscriptionKind::Loads)));
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = &mut switch2 => {
                panic!("Events -> Loads must block on Events shutdown");
            }
        }
        let mut deferred_done = collector.deferred_retires.subscribe();
        let mut slot_guard = collector.worker_handles.lock().await;
        drop(switch2);
        // Simulate a newer join before the deferred cleanup acquires the lock.
        slot_guard.join(
            rejoined.url(),
            &rejoined,
            "m".to_string(),
            SubscriptionKind::Loads,
        );
        drop(slot_guard);
        tokio::time::timeout(Duration::from_secs(5), deferred_done.changed())
            .await
            .expect("deferred cleanup finished")
            .expect("deferred channel open");
        assert!(
            rejoined_rt.pushes_load_records() && rejoined_rt.engine_stalled(),
            "stale cancelled kind switch must not clear push state after a newer join"
        );
        assert_eq!(rejoined.stall_reason(), Some(StallReason::Wedged));
        assert!(monitor.load_snapshot().get(rejoined.url()).is_some());
        let _ = release_tx.send(());

        // 3. Kind switch overtaken by stop() also clears detached push state.
        let overtaken = unconnected_grpc_worker_at("grpc://127.0.0.1:86");
        overtaken.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&overtaken)).expect("register");
        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .reconcile_worker(&overtaken, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor.apply_pushed_load(&overtaken, 0, &healthy_load, Instant::now());
        monitor.flush_pushed_for_test();
        let overtaken_rt = overtaken.runtime_state().expect("overtaken runtime");

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        let mut switch3 =
            Box::pin(collector.reconcile_worker(&overtaken, |_| Some(SubscriptionKind::Loads)));
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = &mut switch3 => {
                panic!("Events -> Loads must block on Events shutdown");
            }
        }
        let mut cx = Context::from_waker(Waker::noop());
        let mut stop = Box::pin(collector.stop());
        assert!(stop.as_mut().poll(&mut cx).is_pending());
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop finished");
        tokio::time::timeout(Duration::from_secs(5), switch3)
            .await
            .expect("switch finished behind stop");
        assert!(
            !overtaken_rt.pushes_load_records(),
            "kind switch overtaken by stop() must clear detached pushed_loads"
        );
        assert!(monitor.load_snapshot().get(overtaken.url()).is_none());
        assert!(!monitor.has_receipt(overtaken.url(), 0));
    }

    #[tokio::test]
    async fn accepted_events_to_none_overtaken_by_stop_completes_queued_retirement_with_guards() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        // 1. Accepted Events -> None overtaken by stop() must complete queued retirement.
        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:87");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");
        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor.apply_pushed_load(&worker, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = worker.runtime_state().expect("runtime");
        assert!(rt.pushes_load_records() && rt.engine_stalled());
        assert!(monitor.load_snapshot().get(worker.url()).is_some());
        assert!(monitor.has_receipt(worker.url(), 0));

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        let mut to_none = Box::pin(collector.reconcile_worker(&worker, |_| None));
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = &mut to_none => {
                panic!("Events -> None must block on sink removal");
            }
        }
        let mut cx = Context::from_waker(Waker::noop());
        let mut stop = Box::pin(collector.stop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must wait for blocked Events Removing reservation"
        );
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop() completed");
        tokio::time::timeout(Duration::from_secs(5), to_none)
            .await
            .expect("Events -> None completed");

        assert!(
            !rt.pushes_load_records(),
            "accepted Events -> None overtaken by stop() must clear pushed_loads"
        );
        assert!(
            !rt.engine_stalled(),
            "accepted Events -> None overtaken by stop() must clear engine_stalled"
        );
        assert!(
            monitor.load_snapshot().get(worker.url()).is_none(),
            "accepted Events -> None overtaken by stop() must withdraw pushed report"
        );
        assert!(
            !monitor.has_receipt(worker.url(), 0),
            "accepted Events -> None overtaken by stop() must clear receipts"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_millis(1),
        );
        assert_eq!(worker.stall_reason(), None);

        // 2. Replacement before lift during stop() must preserve successor's push state.
        let (sink2, host2) = NotifyHost::pair();
        let registry2 = Arc::new(WorkerRegistry::new());
        let monitor2 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry2),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector2 = KvEventCollector::new(Arc::clone(&host2));
        collector2.set_worker_registry(&registry2);
        collector2.set_load_sink(&monitor2);

        let old = unconnected_grpc_worker_at("grpc://127.0.0.1:88");
        old.set_status(WorkerStatus::Ready);
        registry2.register(Arc::clone(&old)).expect("register");
        let opened = host2.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector2
            .reconcile_worker(&old, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink2.release.lock() = Some(release_rx);
        let mut old_none = Box::pin(collector2.reconcile_worker(&old, |_| None));
        tokio::select! {
            biased;
            () = sink2.entered.notified() => {}
            () = &mut old_none => panic!("old Events -> None must block"),
        }
        let successor = unconnected_grpc_worker_at("grpc://127.0.0.1:88");
        successor.set_status(WorkerStatus::Ready);
        registry2.register_or_replace(Arc::clone(&successor));
        monitor2.apply_pushed_load(&successor, 0, &stalled_load, Instant::now());
        monitor2.flush_pushed_for_test();

        let mut stop2 = Box::pin(collector2.stop());
        assert!(stop2.as_mut().poll(&mut cx).is_pending());
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop2)
            .await
            .expect("stop2 completed");
        tokio::time::timeout(Duration::from_secs(5), old_none)
            .await
            .expect("old_none completed");
        let succ_rt = successor.runtime_state().expect("successor runtime");
        assert!(
            succ_rt.pushes_load_records() && succ_rt.engine_stalled(),
            "shutdown completion of replaced worker's retirement must preserve successor markers"
        );
        assert!(monitor2.load_snapshot().get(successor.url()).is_some());
        assert!(monitor2.has_receipt(successor.url(), 0));

        // 3. Resubscription + newer delivery before stop() must not be cleared by older queued
        //    retirement lifting during stop().
        let (_, host3) = NotifyHost::pair();
        let registry3 = Arc::new(WorkerRegistry::new());
        let monitor3 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry3),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector3 = Arc::new(KvEventCollector::new(Arc::clone(&host3)));
        collector3.set_worker_registry(&registry3);
        collector3.set_load_sink(&monitor3);

        let ranked: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:89")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .dp_config(0, 2)
                .build(),
        );
        ranked.set_status(WorkerStatus::Ready);
        registry3.register(Arc::clone(&ranked)).expect("register");
        let (url_done_tx, url_done) = watch::channel(());
        let url_res_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        collector3.worker_handles.lock().await.insert(
            ranked.url().to_string(),
            Slot::Removing(Reservation {
                id: url_res_id,
                done: url_done,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Loads,
                runtime: None,
                worker_url: ranked.url().to_string(),
                unavailable: metrics::Gauge::noop(),
                departing: Vec::new(),
                retiring: Vec::new(),
                _retained: None,
                pending_upgrade: None,
                drained_members: Vec::new(),
            }),
        );
        {
            let mut retire = std::pin::pin!(collector3.reconcile_worker(&ranked, |_| None));
            assert!(retire.as_mut().poll(&mut cx).is_pending());
        }
        let opened = host3.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector3
            .reconcile_worker(&ranked, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        if let Some(Slot::Active(sub)) = collector3
            .worker_handles
            .lock()
            .await
            .get(KvEventCollector::<NotifyHost>::slot_key(&ranked))
        {
            sub.mark_connected();
        }
        monitor3.apply_pushed_load(&ranked, 0, &stalled_load, Instant::now());
        monitor3.flush_pushed_for_test();

        let mut stop3 = Box::pin(collector3.stop());
        assert!(stop3.as_mut().poll(&mut cx).is_pending());
        {
            let mut handles = collector3.worker_handles.lock().await;
            KvEventCollector::<NotifyHost>::lift_reservation(
                &mut handles,
                &collector3.start(),
                ranked.url(),
                url_res_id,
            );
        }
        drop(url_done_tx);
        tokio::time::timeout(Duration::from_secs(5), stop3)
            .await
            .expect("stop3 completed");
        let ranked_rt = ranked.runtime_state().expect("ranked runtime");
        assert!(
            ranked_rt.pushes_load_records() && ranked_rt.engine_stalled(),
            "stale queued retirement lifting during stop() must not clear resubscribed worker's markers"
        );
        assert_eq!(ranked.stall_reason(), Some(StallReason::Wedged));
        assert!(monitor3.load_snapshot().get(ranked.url()).is_some());
        assert!(monitor3.has_receipt(ranked.url(), 0));

        // 4. Newer delivery arriving after Events -> None queued retirement must not be erased
        //    when stop() lifts the reservation.
        let (sink4, host4) = NotifyHost::pair();
        let registry4 = Arc::new(WorkerRegistry::new());
        let monitor4 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry4),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector4 = KvEventCollector::new(Arc::clone(&host4));
        collector4.set_worker_registry(&registry4);
        collector4.set_load_sink(&monitor4);

        let newer = unconnected_grpc_worker_at("grpc://127.0.0.1:94");
        newer.set_status(WorkerStatus::Ready);
        registry4.register(Arc::clone(&newer)).expect("register");
        let opened = host4.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector4
            .reconcile_worker(&newer, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink4.release.lock() = Some(release_rx);
        let mut to_none4 = Box::pin(collector4.reconcile_worker(&newer, |_| None));
        tokio::select! {
            biased;
            () = sink4.entered.notified() => {}
            () = &mut to_none4 => panic!("Events -> None must block on sink removal"),
        }
        // Newer delivery lands AFTER Events -> None queued retirement.
        monitor4.apply_pushed_load(&newer, 0, &stalled_load, Instant::now());
        monitor4.flush_pushed_for_test();
        let mut stop4 = Box::pin(collector4.stop());
        assert!(stop4.as_mut().poll(&mut cx).is_pending());
        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop4)
            .await
            .expect("stop4 completed");
        tokio::time::timeout(Duration::from_secs(5), to_none4)
            .await
            .expect("to_none4 completed");
        let newer_rt = newer.runtime_state().expect("newer runtime");
        assert!(
            newer_rt.pushes_load_records() && newer_rt.engine_stalled(),
            "shutdown completion of queued retirement must preserve a newer pushed delivery"
        );
        assert!(monitor4.load_snapshot().get(newer.url()).is_some());
        assert!(monitor4.has_receipt(newer.url(), 0));
    }

    #[tokio::test]
    async fn dropping_collector_retires_unconnected_active_stalls_and_preserves_connected_ones() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        // 1. Uncontended Drop before spawned task first runs retires inherited stall.
        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let worker = unconnected_grpc_worker_at("grpc://127.0.0.1:90");
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");
        monitor.apply_pushed_load(&worker, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = worker.runtime_state().expect("runtime");
        assert!(rt.engine_stalled());
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));

        let mut cx = Context::from_waker(Waker::noop());
        {
            let mut add =
                Box::pin(collector.reconcile_worker(&worker, |_| Some(SubscriptionKind::Events)));
            assert!(
                add.as_mut().poll(&mut cx).is_ready(),
                "reconcile_worker must spawn task synchronously before first poll"
            );
        }
        assert!(sink.urls.lock().is_empty());

        drop(collector);
        assert!(
            !rt.engine_stalled(),
            "dropping collector before task first runs must retire unconnected active engine_stalled"
        );
        liveness::on_load_poll(&worker, Some(&rt), 0);
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            worker.stall_reason(),
            None,
            "fallback polls must not preserve Wedged after dropping collector with unconnected active task"
        );

        // 2. Contended Drop while slot lock is held also retires unconnected active stall.
        let (_, host2) = NotifyHost::pair();
        let registry2 = Arc::new(WorkerRegistry::new());
        let monitor2 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry2),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector2 = KvEventCollector::new(Arc::clone(&host2));
        collector2.set_worker_registry(&registry2);
        collector2.set_load_sink(&monitor2);

        let contended = unconnected_grpc_worker_at("grpc://127.0.0.1:91");
        contended.set_status(WorkerStatus::Ready);
        registry2
            .register(Arc::clone(&contended))
            .expect("register");
        monitor2.apply_pushed_load(&contended, 0, &stalled_load, Instant::now());
        monitor2.flush_pushed_for_test();
        let contended_rt = contended.runtime_state().expect("contended runtime");
        assert!(contended_rt.engine_stalled());

        {
            let mut add2 = Box::pin(
                collector2.reconcile_worker(&contended, |_| Some(SubscriptionKind::Events)),
            );
            assert!(add2.as_mut().poll(&mut cx).is_ready());
        }
        let held_slots = Arc::clone(&collector2.worker_handles);
        let guard = held_slots.lock().await;
        let mut aborted_done = match guard.get(contended.url()) {
            Some(Slot::Active(sub)) => {
                sub.handle.abort();
                sub.done.clone()
            }
            _ => panic!("expected active slot for contended drop test"),
        };
        // Wait for the aborted task to exit under the held lock so `lift_turn` cannot run
        // and only deferred `drop_slots` cleanup can retire the stall.
        let _ = tokio::time::timeout(Duration::from_secs(5), aborted_done.changed())
            .await
            .expect("aborted task finished");
        assert!(
            contended_rt.engine_stalled(),
            "aborted task must not retire stall before deferred drop cleanup runs"
        );
        drop(collector2);
        assert!(
            contended_rt.engine_stalled(),
            "deferred drop cleanup must wait for the held slot lock"
        );
        drop(guard);
        drop(held_slots);
        for _ in 0..64 {
            if !contended_rt.engine_stalled() {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            !contended_rt.engine_stalled(),
            "contended collector drop must retire unconnected active engine_stalled once lock frees"
        );
        liveness::on_load_poll(&contended, Some(&contended_rt), 0);
        liveness::sweep_with(
            &contended,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(contended.stall_reason(), None);

        // 3. Connected active subscription preserves real Wedged veto on Drop; superseded
        //    unconnected active subscription leaves successor untouched.
        let (_, host3) = NotifyHost::pair();
        let registry3 = Arc::new(WorkerRegistry::new());
        let monitor3 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry3),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector3 = KvEventCollector::new(Arc::clone(&host3));
        collector3.set_worker_registry(&registry3);
        collector3.set_load_sink(&monitor3);

        let connected_w = unconnected_grpc_worker_at("grpc://127.0.0.1:92");
        connected_w.set_status(WorkerStatus::Ready);
        registry3
            .register(Arc::clone(&connected_w))
            .expect("register");
        let opened = host3.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector3
            .reconcile_worker(&connected_w, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        if let Some(Slot::Active(sub)) = collector3
            .worker_handles
            .lock()
            .await
            .get(connected_w.url())
        {
            sub.mark_connected();
        }
        monitor3.apply_pushed_load(&connected_w, 0, &stalled_load, Instant::now());
        monitor3.flush_pushed_for_test();
        let conn_rt = connected_w.runtime_state().expect("connected runtime");

        let old = unconnected_grpc_worker_at("grpc://127.0.0.1:93");
        old.set_status(WorkerStatus::Ready);
        registry3.register(Arc::clone(&old)).expect("register");
        {
            let mut add_old =
                Box::pin(collector3.reconcile_worker(&old, |_| Some(SubscriptionKind::Events)));
            assert!(add_old.as_mut().poll(&mut cx).is_ready());
        }
        let successor = unconnected_grpc_worker_at("grpc://127.0.0.1:93");
        successor.set_status(WorkerStatus::Ready);
        assert!(successor.inherit_shared_state_from(&*old));
        registry3.register_or_replace(Arc::clone(&successor));
        monitor3.apply_pushed_load(&successor, 0, &stalled_load, Instant::now());
        monitor3.flush_pushed_for_test();
        let succ_rt = successor.runtime_state().expect("successor runtime");

        drop(collector3);
        assert!(
            conn_rt.engine_stalled() && connected_w.stall_reason() == Some(StallReason::Wedged),
            "dropping collector must preserve real Wedged veto of a connected active subscription"
        );
        assert!(
            succ_rt.engine_stalled() && successor.stall_reason() == Some(StallReason::Wedged),
            "dropping collector must not retire stall of a superseded worker's successor"
        );
    }

    #[tokio::test]
    async fn stale_kind_switch_after_retry_join_preserves_newer_pushed_report() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, test_support::LoadReaders,
            worker::WorkerStatus,
        };

        let healthy_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            ..Default::default()
        };
        let retry_load = EngineLoad {
            running_requests: 7,
            load_only: true,
            ..Default::default()
        };

        // 1. Stale Events -> Loads switch resumes after a retry joined Loads and pushed, sees
        //    `again` while rank 0's upgrade holds `Removing`, then cancels after `stop()`.
        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let base_url = "grpc://127.0.0.1:94";
        let make_rank = |rank: usize| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(base_url)
                    .connection_mode(ConnectionMode::Grpc)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .dp_config(rank, 2)
                    .build(),
            )
        };
        let (rank0, rank1) = (make_rank(0), make_rank(1));
        for worker in [&rank0, &rank1] {
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(worker)).expect("register");
        }
        collector
            .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Loads))
            .await;
        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;

        monitor.apply_pushed_load(&rank1, 1, &healthy_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt1 = rank1.runtime_state().expect("rank 1 runtime");
        assert!(rt1.pushes_load_records());

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        let mut stale_switch =
            Box::pin(collector.reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads)));
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = &mut stale_switch => {
                panic!("rank 1 Events -> Loads must block on Events shutdown");
            }
        }
        let shared = KvEventCollector::<NotifyHost>::slot_key(&rank0).to_string();
        let mut old_done = match collector.worker_handles.lock().await.get(&shared) {
            Some(Slot::Removing(res)) => res.done.clone(),
            _ => panic!("expected Removing reservation for shared Events shutdown"),
        };
        let _ = release_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(5), old_done.changed())
            .await
            .expect("Events shutdown completed");

        // Retry joins Loads while the original switch remains parked.
        collector
            .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
            .await;

        let old_sub = match collector.worker_handles.lock().await.remove(&shared) {
            Some(Slot::Active(sub)) => sub,
            _ => panic!("expected active shared Loads slot"),
        };
        let _ = old_sub.shutdown_tx.send(());
        let _ = old_sub.handle.await;

        let (loads_shutdown_tx, loads_shutdown_rx) = oneshot::channel();
        let (loads_done_tx, loads_done_rx) = watch::channel(());
        let (loads_entered_tx, loads_entered_rx) = oneshot::channel();
        let (loads_release_tx, loads_release_rx) = oneshot::channel::<()>();
        let loads_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let loads_roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers([
            &rank0, &rank1,
        ])));
        let loads_roster_weak = Arc::downgrade(&loads_roster);
        let loads_key_task = shared.clone();
        let collector_task = Arc::clone(&collector);
        #[expect(
            clippy::disallowed_methods,
            reason = "test subscription task awaited before test exit"
        )]
        let loads_handle = tokio::spawn(async move {
            let _roster = loads_roster;
            let _ = loads_shutdown_rx.await;
            let _ = loads_entered_tx.send(());
            let _ = loads_release_rx.await;
            drop(_roster);
            let start = collector_task.start();
            KvEventCollector::<NotifyHost>::lift_turn(
                &start,
                &loads_key_task,
                loads_id,
                false,
                &OnceLock::new(),
                None,
            )
            .await;
            drop(loads_done_tx);
        });
        {
            let mut handles = collector.worker_handles.lock().await;
            for url in [rank0.url(), rank1.url()] {
                if let Some(m) = handles.member(&shared, url) {
                    m.connected.store(true, Ordering::SeqCst);
                }
            }
            handles.insert(
                shared.clone(),
                Slot::Active(WorkerSubscription {
                    id: loads_id,
                    handle: loads_handle,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Loads,
                    worker_url: rank0.url().to_string(),
                    roster: loads_roster_weak,
                    runtime: rank0.runtime_state().as_ref().map(Arc::downgrade),
                    shutdown_tx: loads_shutdown_tx,
                    done: loads_done_rx,
                    join_error: metrics::Counter::noop(),
                    unavailable: metrics::Gauge::noop(),
                    started: Arc::new(AtomicBool::new(true)),
                    drained_members: Arc::default(),
                    ended: false,
                    streamless: false,
                }),
            );
        }

        monitor.apply_pushed_load(&rank1, 1, &retry_load, Instant::now());
        monitor.flush_pushed_for_test();
        assert!(rt1.pushes_load_records());
        assert!(monitor.load_snapshot().get(rank1.url()).is_some());
        assert!(monitor.has_receipt(rank1.url(), 1));

        let mut cx = Context::from_waker(Waker::noop());
        let mut rank0_upgrade =
            Box::pin(collector.reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events)));
        assert!(
            rank0_upgrade.as_mut().poll(&mut cx).is_pending(),
            "rank 0 upgrade must put shared Loads into Removing"
        );
        tokio::time::timeout(Duration::from_secs(5), loads_entered_rx)
            .await
            .expect("stand-in Loads task received shutdown")
            .expect("entered channel open");

        assert!(
            stale_switch.as_mut().poll(&mut cx).is_pending(),
            "resumed stale switch must see `again` and park on Removing"
        );
        let mut stop = Box::pin(collector.stop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must drain keys and wait on Removing"
        );

        drop(stale_switch);
        assert!(
            rt1.pushes_load_records(),
            "stale cancelled kind switch must not clear newer subscription's pushed_loads"
        );
        assert!(
            monitor.load_snapshot().get(rank1.url()).is_some(),
            "stale cancelled kind switch must not withdraw newer subscription's pushed report"
        );
        assert!(
            monitor.has_receipt(rank1.url(), 1),
            "stale cancelled kind switch must not clear newer subscription's push receipts"
        );

        let _ = loads_release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop)
            .await
            .expect("stop completed");
        tokio::time::timeout(Duration::from_secs(5), rank0_upgrade)
            .await
            .expect("rank 0 upgrade completed");

        // 2. Newer delivery at the same generation blocks retirement via load_seq.
        let (sink2, host2) = NotifyHost::pair();
        let registry2 = Arc::new(WorkerRegistry::new());
        let monitor2 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry2),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector2 = KvEventCollector::new(Arc::clone(&host2));
        collector2.set_worker_registry(&registry2);
        collector2.set_load_sink(&monitor2);

        let w2 = unconnected_grpc_worker_at("grpc://127.0.0.1:95");
        w2.set_status(WorkerStatus::Ready);
        registry2.register(Arc::clone(&w2)).expect("register");
        let opened = host2.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector2
            .reconcile_worker(&w2, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor2.apply_pushed_load(&w2, 0, &healthy_load, Instant::now());
        monitor2.flush_pushed_for_test();
        let rt2 = w2.runtime_state().expect("worker 2 runtime");

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink2.release.lock() = Some(release_rx);
        let mut switch2 =
            Box::pin(collector2.reconcile_worker(&w2, |_| Some(SubscriptionKind::Loads)));
        tokio::select! {
            biased;
            () = sink2.entered.notified() => {}
            () = &mut switch2 => {
                panic!("Events -> Loads must block on Events shutdown");
            }
        }
        let mut done2 = match collector2.worker_handles.lock().await.get(w2.url()) {
            Some(Slot::Removing(res)) => res.done.clone(),
            _ => panic!("expected Removing reservation"),
        };
        // A newer load delivery advances load_record_seq while join_gen stays unchanged.
        monitor2.apply_pushed_load(&w2, 0, &retry_load, Instant::now());
        monitor2.flush_pushed_for_test();
        drop(switch2);
        let _ = release_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(5), done2.changed())
            .await
            .expect("Events shutdown completed");
        assert!(
            rt2.pushes_load_records(),
            "cancelled kind switch must not clear pushed_loads after a newer delivery"
        );
        assert!(
            monitor2.load_snapshot().get(w2.url()).is_some(),
            "cancelled kind switch must not withdraw report after a newer delivery"
        );
        assert!(
            monitor2.has_receipt(w2.url(), 0),
            "cancelled kind switch must not clear receipts after a newer delivery"
        );
    }

    #[tokio::test]
    async fn cancelling_stop_then_dropping_collector_retires_unconnected_and_preserves_connected_stalls(
    ) {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use async_trait::async_trait;

        use crate::{
            common_proto::EngineLoad,
            connection::engine::{EngineConnection, EngineConnector, ZmqLink},
            health::liveness,
            load::monitor::WorkerMonitor,
            runtime::StallReason,
            test_support::LoadReaders,
            worker::WorkerStatus,
        };

        #[derive(Debug, Default)]
        struct BlockingConnectEngine {
            entered: tokio::sync::Notify,
        }

        #[async_trait]
        impl EngineConnector for BlockingConnectEngine {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
                self.entered.notify_waiters();
                std::future::pending().await
            }

            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                self.entered.notify_waiters();
                std::future::pending().await
            }

            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        let make_blocking_worker =
            |url: &str, engine: Arc<BlockingConnectEngine>| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(url)
                        .worker_type(WorkerType::Regular)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::TokenSpeed)
                        .engine_connector(engine)
                        .health_config(HealthCheckConfig {
                            disable_health_check: true,
                            ..Default::default()
                        })
                        .build(),
                )
            };

        // 1. Loads blocked in engine_connection(): cancel stop() after drain, call
        //    retire_unstarted_stalls, then drop collector before task resumes.
        let (_, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let blocking = Arc::new(BlockingConnectEngine::default());
        let worker = make_blocking_worker("grpc://127.0.0.1:96", Arc::clone(&blocking));
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");
        monitor.apply_pushed_load(&worker, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = worker.runtime_state().expect("runtime");
        assert!(rt.engine_stalled());
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));

        let entered = blocking.entered.notified();
        tokio::pin!(entered);
        entered.as_mut().enable();
        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered)
            .await
            .expect("Loads task entered engine_connection");

        let mut cx = Context::from_waker(Waker::noop());
        let mut stop = Box::pin(collector.stop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must drain slot and wait on blocked Loads task"
        );
        drop(stop);

        collector.retire_unstarted_stalls(&[Arc::clone(&worker)]);
        assert!(
            rt.engine_stalled(),
            "draining check suppresses retirement while drained task has not exited"
        );
        drop(collector);
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            !rt.engine_stalled(),
            "dropping collector after cancelled stop() must retire never-connected worker's stall"
        );
        liveness::on_load_poll(&worker, Some(&rt), 0);
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            worker.stall_reason(),
            None,
            "fallback polls must not preserve Wedged after cancelled stop() + collector drop"
        );

        // 2. Connected active subscription preserves real Wedged veto across cancelled stop() + Drop.
        let (sink2, host2) = NotifyHost::pair();
        let registry2 = Arc::new(WorkerRegistry::new());
        let monitor2 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry2),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector2 = KvEventCollector::new(Arc::clone(&host2));
        collector2.set_worker_registry(&registry2);
        collector2.set_load_sink(&monitor2);

        let w2 = unconnected_grpc_worker_at("grpc://127.0.0.1:97");
        w2.set_status(WorkerStatus::Ready);
        registry2.register(Arc::clone(&w2)).expect("register");
        let opened = host2.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector2
            .reconcile_worker(&w2, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        if let Some(Slot::Active(sub)) = collector2.worker_handles.lock().await.get(w2.url()) {
            sub.mark_connected();
        }
        monitor2.apply_pushed_load(&w2, 0, &stalled_load, Instant::now());
        monitor2.flush_pushed_for_test();
        let rt2 = w2.runtime_state().expect("runtime 2");

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink2.release.lock() = Some(release_rx);
        let entered2 = sink2.entered.notified();
        tokio::pin!(entered2);
        entered2.as_mut().enable();
        let mut stop2 = Box::pin(collector2.stop());
        tokio::select! {
            biased;
            () = &mut entered2 => {}
            () = &mut stop2 => panic!("stop() must block in sink teardown"),
        }
        drop(stop2);
        drop(collector2);
        let _ = release_tx.send(());
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            rt2.engine_stalled() && w2.stall_reason() == Some(StallReason::Wedged),
            "dropping collector after cancelled stop() must preserve connected stream's Wedged veto"
        );

        // 3. Contended Drop after cancelled stop() also retires never-connected worker's stall.
        let (_, host3) = NotifyHost::pair();
        let registry3 = Arc::new(WorkerRegistry::new());
        let monitor3 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry3),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector3 = KvEventCollector::new(Arc::clone(&host3));
        collector3.set_worker_registry(&registry3);
        collector3.set_load_sink(&monitor3);

        let blocking3 = Arc::new(BlockingConnectEngine::default());
        let w3 = make_blocking_worker("grpc://127.0.0.1:98", Arc::clone(&blocking3));
        w3.set_status(WorkerStatus::Ready);
        registry3.register(Arc::clone(&w3)).expect("register");
        monitor3.apply_pushed_load(&w3, 0, &stalled_load, Instant::now());
        monitor3.flush_pushed_for_test();
        let rt3 = w3.runtime_state().expect("runtime 3");

        let entered3 = blocking3.entered.notified();
        tokio::pin!(entered3);
        entered3.as_mut().enable();
        collector3
            .reconcile_worker(&w3, |_| Some(SubscriptionKind::Loads))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered3)
            .await
            .expect("Loads task 3 entered engine_connection");

        let (lift3_entered_tx, lift3_entered_rx) = oneshot::channel();
        let (lift3_release_tx, lift3_release_rx) = oneshot::channel();
        *collector3.before_lift_turn.lock() = Some((lift3_entered_tx, lift3_release_rx));

        let mut stop3 = Box::pin(collector3.stop());
        assert!(stop3.as_mut().poll(&mut cx).is_pending());
        drop(stop3);
        tokio::time::timeout(Duration::from_secs(5), lift3_entered_rx)
            .await
            .expect("drained task 3 reached before_lift_turn")
            .expect("gate 3 open");

        let held_slots3 = Arc::clone(&collector3.worker_handles);
        let guard3 = held_slots3.lock().await;
        drop(collector3);
        drop(guard3);
        drop(held_slots3);
        for _ in 0..64 {
            if !rt3.engine_stalled() {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            !rt3.engine_stalled(),
            "contended collector drop after cancelled stop() must retire unconnected stall"
        );
        let _ = lift3_release_tx.send(());

        // 4. A second stop() after a cancelled stop() waits for the drained task to finish.
        let (_, host4) = NotifyHost::pair();
        let registry4 = Arc::new(WorkerRegistry::new());
        let monitor4 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry4),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector4 = KvEventCollector::new(Arc::clone(&host4));
        collector4.set_worker_registry(&registry4);
        collector4.set_load_sink(&monitor4);

        let blocking4 = Arc::new(BlockingConnectEngine::default());
        let w4 = make_blocking_worker("grpc://127.0.0.1:99", Arc::clone(&blocking4));
        w4.set_status(WorkerStatus::Ready);
        registry4.register(Arc::clone(&w4)).expect("register");
        monitor4.apply_pushed_load(&w4, 0, &stalled_load, Instant::now());
        monitor4.flush_pushed_for_test();
        let rt4 = w4.runtime_state().expect("runtime 4");

        let entered4 = blocking4.entered.notified();
        tokio::pin!(entered4);
        entered4.as_mut().enable();
        collector4
            .reconcile_worker(&w4, |_| Some(SubscriptionKind::Loads))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered4)
            .await
            .expect("Loads task 4 entered engine_connection");

        let (lift_entered_tx, lift_entered_rx) = oneshot::channel();
        let (lift_release_tx, lift_release_rx) = oneshot::channel();
        *collector4.before_lift_turn.lock() = Some((lift_entered_tx, lift_release_rx));

        let mut stop4a = Box::pin(collector4.stop());
        assert!(stop4a.as_mut().poll(&mut cx).is_pending());
        drop(stop4a);

        tokio::time::timeout(Duration::from_secs(5), lift_entered_rx)
            .await
            .expect("drained task reached before_lift_turn")
            .expect("gate open");

        let mut stop4b = Box::pin(collector4.stop());
        assert!(
            stop4b.as_mut().poll(&mut cx).is_pending(),
            "second stop() must wait for active task drained by cancelled first stop()"
        );
        let _ = lift_release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), stop4b)
            .await
            .expect("second stop() finished once drained task exited");
        assert!(
            !rt4.engine_stalled(),
            "second stop() must finish with never-connected worker's stall retired"
        );
    }

    #[tokio::test]
    async fn dropping_collector_after_cancelled_stop_runs_events_sink_cleanup() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, runtime::StallReason,
            test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        // 1. Open Events feed: poll stop() once, drop both future and collector before yielding.
        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let w = unconnected_grpc_worker_at("grpc://127.0.0.1:100");
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).expect("register");
        monitor.apply_pushed_load(&w, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = w.runtime_state().expect("runtime");
        assert!(rt.engine_stalled());

        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .reconcile_worker(&w, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        let mut done = match collector.worker_handles.lock().await.get(w.url()) {
            Some(Slot::Active(sub)) => sub.done.clone(),
            _ => panic!("expected active Events slot"),
        };

        let mut cx = Context::from_waker(Waker::noop());
        let mut stop = Box::pin(collector.stop());
        assert!(
            stop.as_mut().poll(&mut cx).is_pending(),
            "stop() must drain Events slot and wait on task"
        );
        drop(stop);
        drop(collector);

        let _ = tokio::time::timeout(Duration::from_secs(5), done.changed())
            .await
            .expect("Events task exited after cancelled stop() + Drop");
        assert_eq!(
            sink.removed_urls.lock().as_slice(),
            &[w.url().to_string()],
            "dropping collector after cancelled stop() must still run Events sink removed_count"
        );
        assert!(
            !rt.engine_stalled(),
            "unconnected Events worker must still retire inherited stall on drop after cancelled stop()"
        );

        // 2. Two open Events feeds (one signalled via send, one via dropped sender) + connected veto.
        let (sink2, host2) = NotifyHost::pair();
        let registry2 = Arc::new(WorkerRegistry::new());
        let monitor2 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry2),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector2 = KvEventCollector::new(Arc::clone(&host2));
        collector2.set_worker_registry(&registry2);
        collector2.set_load_sink(&monitor2);

        let wa = unconnected_grpc_worker_at("grpc://127.0.0.1:101");
        let wb = unconnected_grpc_worker_at("grpc://127.0.0.1:102");
        for worker in [&wa, &wb] {
            worker.set_status(WorkerStatus::Ready);
            registry2.register(Arc::clone(worker)).expect("register");
            let opened = host2.opened.notified();
            tokio::pin!(opened);
            opened.as_mut().enable();
            collector2
                .reconcile_worker(worker, |_| Some(SubscriptionKind::Events))
                .await;
            opened.await;
        }
        let (mut done_a, mut done_b) = {
            let handles = collector2.worker_handles.lock().await;
            let da = match handles.get(wa.url()) {
                Some(Slot::Active(sub)) => {
                    sub.mark_connected();
                    sub.done.clone()
                }
                _ => panic!("expected active Events slot for wa"),
            };
            let db = match handles.get(wb.url()) {
                Some(Slot::Active(sub)) => {
                    sub.mark_connected();
                    sub.done.clone()
                }
                _ => panic!("expected active Events slot for wb"),
            };
            (da, db)
        };
        monitor2.apply_pushed_load(&wa, 0, &stalled_load, Instant::now());
        monitor2.apply_pushed_load(&wb, 0, &stalled_load, Instant::now());
        monitor2.flush_pushed_for_test();
        let (rta, rtb) = (
            wa.runtime_state().expect("rta"),
            wb.runtime_state().expect("rtb"),
        );

        let mut stop2 = Box::pin(collector2.stop());
        assert!(stop2.as_mut().poll(&mut cx).is_pending());
        drop(stop2);
        drop(collector2);

        let _ = tokio::time::timeout(Duration::from_secs(5), done_a.changed())
            .await
            .expect("wa Events task exited");
        let _ = tokio::time::timeout(Duration::from_secs(5), done_b.changed())
            .await
            .expect("wb Events task exited");
        let mut removed = sink2.removed_urls.lock().clone();
        removed.sort();
        assert_eq!(
            removed,
            vec![wa.url().to_string(), wb.url().to_string()],
            "both already-signalled Events feeds must run sink cleanup after cancelled stop() + Drop"
        );
        assert!(
            rta.engine_stalled() && wa.stall_reason() == Some(StallReason::Wedged),
            "connected wa must keep Wedged veto while running sink cleanup"
        );
        assert!(
            rtb.engine_stalled() && wb.stall_reason() == Some(StallReason::Wedged),
            "connected wb must keep Wedged veto while running sink cleanup"
        );
    }

    #[tokio::test]
    async fn deferred_retire_unstarted_stalls_preserves_connected_wedged_veto() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, runtime::StallReason,
            test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        // 1. Contended retire_unstarted_stalls queued before collector drop must not erase
        //    a connected worker's Wedged veto after drop_slots clears draining and bumps gen.
        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let w_conn = unconnected_grpc_worker_at("grpc://127.0.0.1:103");
        let w_unstarted = unconnected_grpc_worker_at("grpc://127.0.0.1:104");
        for worker in [&w_conn, &w_unstarted] {
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(worker)).expect("register");
        }
        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .reconcile_worker(&w_conn, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        if let Some(Slot::Active(sub)) = collector.worker_handles.lock().await.get(w_conn.url()) {
            sub.mark_connected();
        }
        monitor.apply_pushed_load(&w_conn, 0, &stalled_load, Instant::now());
        monitor.apply_pushed_load(&w_unstarted, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt_conn = w_conn.runtime_state().expect("conn runtime");
        let rt_unstarted = w_unstarted.runtime_state().expect("unstarted runtime");

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        let entered = sink.entered.notified();
        tokio::pin!(entered);
        entered.as_mut().enable();
        let mut stop = Box::pin(collector.stop());
        tokio::select! {
            biased;
            () = &mut entered => {}
            () = &mut stop => panic!("stop() must block in sink teardown"),
        }
        drop(stop);

        let mut deferred_rx = collector.deferred_retires.subscribe();
        let guard = collector.worker_handles.lock().await;
        collector.retire_unstarted_stalls(&[Arc::clone(&w_conn), Arc::clone(&w_unstarted)]);
        drop(guard);
        drop(collector);

        tokio::time::timeout(Duration::from_secs(5), deferred_rx.changed())
            .await
            .expect("deferred retire_unstarted_stalls ran")
            .expect("deferred_retires open");
        let _ = release_tx.send(());

        assert!(
            rt_conn.engine_stalled() && w_conn.stall_reason() == Some(StallReason::Wedged),
            "deferred retire_unstarted_stalls must not clear connected worker's Wedged veto"
        );
        assert!(
            !rt_unstarted.engine_stalled(),
            "deferred retire_unstarted_stalls must still retire genuinely unstarted worker"
        );

        // 2. retire_unstarted_stalls_async queued behind slot lock and fresh delivery on unstarted.
        let (sink2, host2) = NotifyHost::pair();
        let registry2 = Arc::new(WorkerRegistry::new());
        let monitor2 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry2),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector2 = KvEventCollector::new(Arc::clone(&host2));
        collector2.set_worker_registry(&registry2);
        collector2.set_load_sink(&monitor2);

        let w2 = unconnected_grpc_worker_at("grpc://127.0.0.1:105");
        let w_fresh = unconnected_grpc_worker_at("grpc://127.0.0.1:106");
        for worker in [&w2, &w_fresh] {
            worker.set_status(WorkerStatus::Ready);
            registry2.register(Arc::clone(worker)).expect("register");
        }
        let opened2 = host2.opened.notified();
        tokio::pin!(opened2);
        opened2.as_mut().enable();
        collector2
            .reconcile_worker(&w2, |_| Some(SubscriptionKind::Events))
            .await;
        opened2.await;
        if let Some(Slot::Active(sub)) = collector2.worker_handles.lock().await.get(w2.url()) {
            sub.mark_connected();
        }
        monitor2.apply_pushed_load(&w2, 0, &stalled_load, Instant::now());
        monitor2.apply_pushed_load(&w_fresh, 0, &stalled_load, Instant::now());
        monitor2.flush_pushed_for_test();
        let rt2 = w2.runtime_state().expect("rt2");
        let rt_fresh = w_fresh.runtime_state().expect("rt_fresh");

        let (release_tx2, release_rx2) = sync_mpsc::channel();
        *sink2.release.lock() = Some(release_rx2);
        let entered2 = sink2.entered.notified();
        tokio::pin!(entered2);
        entered2.as_mut().enable();
        let mut stop2 = Box::pin(collector2.stop());
        tokio::select! {
            biased;
            () = &mut entered2 => {}
            () = &mut stop2 => panic!("stop2 must block in sink teardown"),
        }
        drop(stop2);

        let mut cx = Context::from_waker(Waker::noop());
        let guard2 = collector2.worker_handles.lock().await;
        let retire_workers = [Arc::clone(&w2), Arc::clone(&w_fresh)];
        let mut async_retire = Box::pin(collector2.retire_unstarted_stalls_async(&retire_workers));
        assert!(async_retire.as_mut().poll(&mut cx).is_pending());
        // Fresh pushed load arrives on w_fresh while async retire waits for the slot lock.
        monitor2.apply_pushed_load(&w_fresh, 0, &stalled_load, Instant::now());
        monitor2.flush_pushed_for_test();
        drop(guard2);
        let _ = release_tx2.send(());
        tokio::time::timeout(Duration::from_secs(5), async_retire)
            .await
            .expect("async retire completed");
        collector2.stop().await;
        collector2.retire_unstarted_stalls(&[Arc::clone(&w2)]);

        assert!(
            rt2.engine_stalled() && w2.stall_reason() == Some(StallReason::Wedged),
            "retire_unstarted_stalls must not clear connected worker's Wedged veto during or after stop()"
        );
        assert!(
            rt_fresh.engine_stalled() && w_fresh.stall_reason() == Some(StallReason::Wedged),
            "retire_unstarted_stalls_async must not clear a fresh stalled delivery that arrived while waiting"
        );
    }

    #[tokio::test]
    async fn unconnected_drain_cleanup_preserves_newer_pushed_stall_evidence() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use async_trait::async_trait;

        use crate::{
            common_proto::EngineLoad,
            connection::engine::{EngineConnection, EngineConnector, ZmqLink},
            health::liveness,
            load::monitor::WorkerMonitor,
            runtime::StallReason,
            test_support::LoadReaders,
            worker::WorkerStatus,
        };

        #[derive(Debug, Default)]
        struct BlockingConnectEngine {
            entered: tokio::sync::Notify,
        }

        #[async_trait]
        impl EngineConnector for BlockingConnectEngine {
            async fn connect_grpc(
                &self,
                _: &str,
                _: RuntimeType,
            ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
                self.entered.notify_waiters();
                std::future::pending().await
            }

            async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
                self.entered.notify_waiters();
                std::future::pending().await
            }

            async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
                Ok(())
            }
        }

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        let make_blocking_worker =
            |url: &str, engine: Arc<BlockingConnectEngine>| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(url)
                        .worker_type(WorkerType::Regular)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::TokenSpeed)
                        .engine_connector(engine)
                        .health_config(HealthCheckConfig {
                            disable_health_check: true,
                            ..Default::default()
                        })
                        .build(),
                )
            };

        let mut cx = Context::from_waker(Waker::noop());

        // 1. drop_slots fallback after cancelled stop() must not erase a fresh stalled report.
        let (_, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let blocking = Arc::new(BlockingConnectEngine::default());
        let worker = make_blocking_worker("grpc://127.0.0.1:107", Arc::clone(&blocking));
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");
        monitor.apply_pushed_load(&worker, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = worker.runtime_state().expect("runtime");
        assert!(rt.engine_stalled());

        let entered = blocking.entered.notified();
        tokio::pin!(entered);
        entered.as_mut().enable();
        collector
            .reconcile_worker(&worker, |_| Some(SubscriptionKind::Loads))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered)
            .await
            .expect("Loads task entered engine_connection");

        let mut stop = Box::pin(collector.stop());
        assert!(stop.as_mut().poll(&mut cx).is_pending());
        drop(stop);

        monitor.apply_pushed_load(&worker, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        drop(collector);
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            rt.engine_stalled(),
            "drop_slots fallback for unconnected task must not clear newer pushed stall evidence"
        );
        liveness::on_load_poll(&worker, Some(&rt), 0);
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Wedged),
            "fresh stalled report must remain Wedged after old collector drop"
        );

        // 2. finish_dead_draining in a second stop() must also reject changed load_record_seq.
        let (_, host2) = NotifyHost::pair();
        let registry2 = Arc::new(WorkerRegistry::new());
        let monitor2 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry2),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector2 = KvEventCollector::new(Arc::clone(&host2));
        collector2.set_worker_registry(&registry2);
        collector2.set_load_sink(&monitor2);

        let blocking2 = Arc::new(BlockingConnectEngine::default());
        let w2 = make_blocking_worker("grpc://127.0.0.1:108", Arc::clone(&blocking2));
        w2.set_status(WorkerStatus::Ready);
        registry2.register(Arc::clone(&w2)).expect("register");
        monitor2.apply_pushed_load(&w2, 0, &stalled_load, Instant::now());
        monitor2.flush_pushed_for_test();
        let rt2 = w2.runtime_state().expect("runtime 2");

        let entered2 = blocking2.entered.notified();
        tokio::pin!(entered2);
        entered2.as_mut().enable();
        collector2
            .reconcile_worker(&w2, |_| Some(SubscriptionKind::Loads))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered2)
            .await
            .expect("Loads task 2 entered engine_connection");

        let mut stop2 = Box::pin(collector2.stop());
        assert!(stop2.as_mut().poll(&mut cx).is_pending());
        drop(stop2);

        // Abort the drained task while holding the slot lock so `done` closes with the task still
        // in `draining_by_task`, forcing the second `stop()` through `finish_dead_draining`.
        let mut dead_done = {
            let handles = collector2.worker_handles.lock().await;
            let id = handles
                .draining_ids()
                .into_iter()
                .next()
                .expect("expected draining task");
            let active = handles
                .draining_active(id)
                .expect("expected draining active entry");
            active.abort.abort();
            active.done.clone()
        };
        let _ = tokio::time::timeout(Duration::from_secs(5), dead_done.changed())
            .await
            .expect("aborted drained task closed done");
        assert!(rt2.engine_stalled());

        monitor2.apply_pushed_load(&w2, 0, &stalled_load, Instant::now());
        monitor2.flush_pushed_for_test();
        collector2.stop().await;

        assert!(
            rt2.engine_stalled() && w2.stall_reason() == Some(StallReason::Wedged),
            "finish_dead_draining must not clear newer pushed stall evidence"
        );

        // 3. Normal lift_turn exit after cancelled stop() must also reject changed load_record_seq.
        let (_, host3) = NotifyHost::pair();
        let registry3 = Arc::new(WorkerRegistry::new());
        let monitor3 = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry3),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector3 = KvEventCollector::new(Arc::clone(&host3));
        collector3.set_worker_registry(&registry3);
        collector3.set_load_sink(&monitor3);

        let blocking3 = Arc::new(BlockingConnectEngine::default());
        let w3 = make_blocking_worker("grpc://127.0.0.1:109", Arc::clone(&blocking3));
        w3.set_status(WorkerStatus::Ready);
        registry3.register(Arc::clone(&w3)).expect("register");
        monitor3.apply_pushed_load(&w3, 0, &stalled_load, Instant::now());
        monitor3.flush_pushed_for_test();
        let rt3 = w3.runtime_state().expect("runtime 3");

        let entered3 = blocking3.entered.notified();
        tokio::pin!(entered3);
        entered3.as_mut().enable();
        collector3
            .reconcile_worker(&w3, |_| Some(SubscriptionKind::Loads))
            .await;
        tokio::time::timeout(Duration::from_secs(5), entered3)
            .await
            .expect("Loads task 3 entered engine_connection");

        let (lift_entered_tx, lift_entered_rx) = oneshot::channel();
        let (lift_release_tx, lift_release_rx) = oneshot::channel();
        *collector3.before_lift_turn.lock() = Some((lift_entered_tx, lift_release_rx));

        let mut stop3 = Box::pin(collector3.stop());
        assert!(stop3.as_mut().poll(&mut cx).is_pending());
        drop(stop3);
        tokio::time::timeout(Duration::from_secs(5), lift_entered_rx)
            .await
            .expect("task 3 reached before_lift_turn")
            .expect("gate open");

        monitor3.apply_pushed_load(&w3, 0, &stalled_load, Instant::now());
        monitor3.flush_pushed_for_test();
        let _ = lift_release_tx.send(());
        collector3.stop().await;

        assert!(
            rt3.engine_stalled() && w3.stall_reason() == Some(StallReason::Wedged),
            "lift_turn for drained unconnected task must not clear newer pushed stall evidence"
        );
    }

    #[tokio::test]
    async fn superseded_late_push_does_not_block_replacement_unstarted_stall_retirement() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        // 1. Deferred retire_unstarted_stalls: superseded A still has a pushed file in monitor
        //    (rejected by liveness::on_load_report's is_superseded check).
        let (_, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let a = unconnected_grpc_worker_at("grpc://127.0.0.1:110");
        a.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&a)).expect("register A");
        monitor.apply_pushed_load(&a, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();

        let b = unconnected_grpc_worker_at("grpc://127.0.0.1:110");
        b.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::clone(&b));
        let rt_a = a.runtime_state().expect("rt A");
        let rt_b = b.runtime_state().expect("rt B");
        assert!(Arc::ptr_eq(&rt_a, &rt_b), "same-backend shares runtime");
        assert!(rt_b.engine_stalled() && b.stall_reason() == Some(StallReason::Wedged));

        let mut deferred = collector.deferred_retires.subscribe();
        let guard = collector.worker_handles.lock().await;
        collector.retire_unstarted_stalls(&[Arc::clone(&b)]);
        monitor.apply_pushed_load(&a, 0, &stalled_load, Instant::now());
        drop(guard);

        tokio::time::timeout(Duration::from_secs(5), deferred.changed())
            .await
            .expect("deferred retire ran")
            .expect("deferred channel open");
        assert!(
            !rt_b.engine_stalled(),
            "superseded A's late push must not block deferred retire_unstarted_stalls for B"
        );
        liveness::on_load_poll(&b, Some(&rt_b), 0);
        liveness::sweep_with(
            &b,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            b.stall_reason(),
            None,
            "replacement B must not stay Wedged after superseded A's late push"
        );

        // 2. retire_unstarted_stalls_async: superseded A2 has no pushed file (rejected by
        //    is_current_handle in apply_pushed_load).
        let a2 = unconnected_grpc_worker_at("grpc://127.0.0.1:111");
        a2.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&a2)).expect("register A2");
        let rt_a2 = a2.runtime_state().expect("rt A2");
        liveness::on_load_report(
            &a2,
            Some(&rt_a2),
            0,
            Some(Duration::from_secs(120)),
            true,
            None,
        );
        assert!(rt_a2.engine_stalled() && a2.stall_reason() == Some(StallReason::Wedged));

        let b2 = unconnected_grpc_worker_at("grpc://127.0.0.1:111");
        b2.set_status(WorkerStatus::Ready);
        registry.register_or_replace(Arc::clone(&b2));
        let rt_b2 = b2.runtime_state().expect("rt B2");
        assert!(Arc::ptr_eq(&rt_a2, &rt_b2));

        let mut cx = Context::from_waker(Waker::noop());
        let guard2 = collector.worker_handles.lock().await;
        let targets = [Arc::clone(&b2)];
        let mut async_retire = Box::pin(collector.retire_unstarted_stalls_async(&targets));
        assert!(async_retire.as_mut().poll(&mut cx).is_pending());
        monitor.apply_pushed_load(&a2, 0, &stalled_load, Instant::now());
        drop(guard2);

        tokio::time::timeout(Duration::from_secs(5), async_retire)
            .await
            .expect("async retire completed");
        assert!(
            !rt_b2.engine_stalled(),
            "superseded A2's fenced push must not block retire_unstarted_stalls_async for B2"
        );
        liveness::on_load_poll(&b2, Some(&rt_b2), 0);
        liveness::sweep_with(
            &b2,
            Duration::from_secs(60),
            Duration::ZERO,
            Duration::from_secs(60),
        );
        assert_eq!(
            b2.stall_reason(),
            None,
            "replacement B2 must not stay Wedged after superseded A2's fenced push"
        );
    }

    #[tokio::test]
    async fn retrying_waiter_stranded_behind_shared_removal_retires_via_unstarted_stalls() {
        use std::{
            future::Future,
            task::{Context, Waker},
            time::Instant,
        };

        use crate::{
            common_proto::EngineLoad, health::liveness, load::monitor::WorkerMonitor,
            runtime::StallReason, test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        let setup_shared = |base_url: &'static str| async move {
            let (_, host) = NotifyHost::pair();
            let registry = Arc::new(WorkerRegistry::new());
            let monitor = Arc::new(WorkerMonitor::new(
                Arc::clone(&registry),
                Arc::new(LoadReaders::Blind),
                60,
                false,
                true,
            ));
            let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
            collector.set_worker_registry(&registry);
            collector.set_load_sink(&monitor);

            let make_rank = |rank: usize| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(base_url)
                        .connection_mode(ConnectionMode::Grpc)
                        .health_config(HealthCheckConfig {
                            disable_health_check: true,
                            ..Default::default()
                        })
                        .dp_config(rank, 3)
                        .build(),
                )
            };
            let (rank0, rank1, rank2) = (make_rank(0), make_rank(1), make_rank(2));
            for worker in [&rank0, &rank1, &rank2] {
                worker.set_status(WorkerStatus::Ready);
                registry.register(Arc::clone(worker)).expect("register");
            }
            collector
                .reconcile_worker(&rank0, |_| Some(SubscriptionKind::Loads))
                .await;

            let shared = KvEventCollector::<NotifyHost>::slot_key(&rank0).to_string();
            let old_sub = match collector.worker_handles.lock().await.remove(&shared) {
                Some(Slot::Active(sub)) => sub,
                _ => panic!("expected active shared Loads slot"),
            };
            let _ = old_sub.shutdown_tx.send(());
            let _ = old_sub.handle.await;

            let (loads_shutdown_tx, loads_shutdown_rx) = oneshot::channel();
            let (loads_done_tx, loads_done_rx) = watch::channel(());
            let (loads_entered_tx, loads_entered_rx) = oneshot::channel();
            let (loads_release_tx, loads_release_rx) = oneshot::channel::<()>();
            let loads_id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
            let loads_roster =
                Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers([&rank0])));
            let loads_roster_obs = Arc::clone(&loads_roster);
            let loads_roster_weak = Arc::downgrade(&loads_roster);
            let loads_key_task = shared.clone();
            let collector_task = Arc::clone(&collector);
            #[expect(
                clippy::disallowed_methods,
                reason = "test subscription task awaited before test exit"
            )]
            let loads_handle = tokio::spawn(async move {
                let _roster = loads_roster;
                let _ = loads_shutdown_rx.await;
                let _ = loads_entered_tx.send(());
                let _ = loads_release_rx.await;
                drop(_roster);
                let start = collector_task.start();
                KvEventCollector::<NotifyHost>::lift_turn(
                    &start,
                    &loads_key_task,
                    loads_id,
                    false,
                    &OnceLock::new(),
                    None,
                )
                .await;
                drop(loads_done_tx);
            });
            {
                let mut handles = collector.worker_handles.lock().await;
                if let Some(m) = handles.member(&shared, rank0.url()) {
                    m.connected.store(true, Ordering::SeqCst);
                }
                handles.insert(
                    shared.clone(),
                    Slot::Active(WorkerSubscription {
                        id: loads_id,
                        handle: loads_handle,
                        model_id: "m".to_string(),
                        kind: SubscriptionKind::Loads,
                        worker_url: rank0.url().to_string(),
                        roster: loads_roster_weak,
                        runtime: rank0.runtime_state().as_ref().map(Arc::downgrade),
                        shutdown_tx: loads_shutdown_tx,
                        done: loads_done_rx,
                        join_error: metrics::Counter::noop(),
                        unavailable: metrics::Gauge::noop(),
                        started: Arc::new(AtomicBool::new(true)),
                        drained_members: Arc::default(),
                        ended: false,
                        streamless: false,
                    }),
                );
            }
            (
                host,
                collector,
                monitor,
                shared,
                rank0,
                rank1,
                rank2,
                loads_roster_obs,
                loads_entered_rx,
                loads_release_tx,
            )
        };

        let mut cx = Context::from_waker(Waker::noop());

        // 1. Retrying waiter on rank2 cancelled after stop() drains Removing must retire via
        //    retire_unstarted_stalls_async while rank1 (no retrying waiter) stays protected.
        {
            let (
                _host,
                collector,
                monitor,
                _shared,
                rank0,
                rank1,
                rank2,
                loads_roster_obs,
                loads_entered_rx,
                loads_release_tx,
            ) = setup_shared("grpc://127.0.0.1:112").await;
            collector
                .reconcile_worker(&rank1, |_| Some(SubscriptionKind::Loads))
                .await;
            collector
                .reconcile_worker(&rank2, |_| Some(SubscriptionKind::Loads))
                .await;
            loads_roster_obs.load().mark_connected();
            monitor.apply_pushed_load(&rank1, 1, &stalled_load, Instant::now());
            monitor.apply_pushed_load(&rank2, 2, &stalled_load, Instant::now());
            monitor.flush_pushed_for_test();
            let rt1 = rank1.runtime_state().expect("rt1");
            let rt2 = rank2.runtime_state().expect("rt2");

            let mut rank0_switch =
                Box::pin(collector.reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events)));
            assert!(rank0_switch.as_mut().poll(&mut cx).is_pending());
            let mut rank2_retrying =
                Box::pin(collector.on_worker_added_retrying(&rank2, SubscriptionKind::Loads));
            assert!(rank2_retrying.as_mut().poll(&mut cx).is_pending());

            tokio::time::timeout(Duration::from_secs(5), loads_entered_rx)
                .await
                .expect("stand-in Loads task received shutdown")
                .expect("entered open");

            let mut stop = Box::pin(collector.stop());
            assert!(stop.as_mut().poll(&mut cx).is_pending());

            drop(rank2_retrying);
            assert!(
                rt2.engine_stalled(),
                "on_worker_added_retrying must not retire stalls on drop before terminal cleanup"
            );

            collector
                .retire_unstarted_stalls_async(&[Arc::clone(&rank1), Arc::clone(&rank2)])
                .await;
            assert!(
                !rt2.engine_stalled(),
                "terminal retire_unstarted_stalls_async must retire retrying rank2 stranded behind Removing"
            );
            liveness::on_load_poll(&rank2, Some(&rt2), 0);
            liveness::sweep_with(
                &rank2,
                Duration::from_secs(60),
                Duration::ZERO,
                Duration::from_secs(60),
            );
            assert_eq!(rank2.stall_reason(), None);
            assert!(
                rt1.engine_stalled() && rank1.stall_reason() == Some(StallReason::Wedged),
                "rank1 without a retrying waiter must keep its connected reservation's Wedged veto"
            );

            let _ = loads_release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), stop)
                .await
                .expect("stop finished");
            tokio::time::timeout(Duration::from_secs(5), rank0_switch)
                .await
                .expect("rank0 switch finished");
            assert!(
                rt1.engine_stalled() && rank1.stall_reason() == Some(StallReason::Wedged),
                "rank1 without a retrying waiter must keep its connected reservation's Wedged veto after stop()"
            );
            liveness::on_load_poll(&rank1, Some(&rt1), 0);
            liveness::sweep_with(
                &rank1,
                Duration::from_secs(60),
                Duration::ZERO,
                Duration::from_secs(60),
            );
            assert_eq!(rank1.stall_reason(), Some(StallReason::Wedged));
        }

        // 2. Cancelled retrying waiter followed by Removal lift + respawned connected active stream
        //    + stop() must preserve the new connected stream's Wedged veto.
        {
            let (
                host,
                collector,
                monitor,
                shared,
                rank0,
                _rank1,
                rank2,
                _loads_roster_obs,
                loads_entered_rx,
                loads_release_tx,
            ) = setup_shared("grpc://127.0.0.1:113").await;
            collector
                .reconcile_worker(&rank2, |_| Some(SubscriptionKind::Loads))
                .await;

            let mut rank0_switch =
                Box::pin(collector.reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events)));
            assert!(rank0_switch.as_mut().poll(&mut cx).is_pending());
            let mut rank2_retrying =
                Box::pin(collector.on_worker_added_retrying(&rank2, SubscriptionKind::Loads));
            assert!(rank2_retrying.as_mut().poll(&mut cx).is_pending());
            tokio::time::timeout(Duration::from_secs(5), loads_entered_rx)
                .await
                .expect("stand-in Loads task received shutdown")
                .expect("entered open");

            drop(rank2_retrying);
            let opened = host.opened.notified();
            tokio::pin!(opened);
            opened.as_mut().enable();
            let _ = loads_release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), rank0_switch)
                .await
                .expect("rank0 switch finished and respawned slot");
            tokio::time::timeout(Duration::from_secs(5), opened)
                .await
                .expect("respawned Events slot opened");

            if let Some(Slot::Active(sub)) = collector.worker_handles.lock().await.get(&shared) {
                sub.started.store(true, Ordering::SeqCst);
                sub.mark_connected();
            } else {
                panic!("expected respawned active slot");
            }
            monitor.apply_pushed_load(&rank2, 2, &stalled_load, Instant::now());
            monitor.flush_pushed_for_test();
            let rt2 = rank2.runtime_state().expect("rt2");
            assert!(rt2.engine_stalled() && rank2.stall_reason() == Some(StallReason::Wedged));

            collector.stop().await;
            collector
                .retire_unstarted_stalls_async(&[Arc::clone(&rank2)])
                .await;
            collector.retire_unstarted_stalls(&[Arc::clone(&rank2)]);
            assert!(
                rt2.engine_stalled() && rank2.stall_reason() == Some(StallReason::Wedged),
                "connected active drain after respawn must stay protected from unstarted stall cleanup"
            );
        }

        // 3. Deferred sync retire_unstarted_stalls also retires a stranded retrying rank2.
        {
            let (
                _host,
                collector,
                monitor,
                _shared,
                rank0,
                _rank1,
                rank2,
                loads_roster_obs,
                loads_entered_rx,
                loads_release_tx,
            ) = setup_shared("grpc://127.0.0.1:114").await;
            collector
                .reconcile_worker(&rank2, |_| Some(SubscriptionKind::Loads))
                .await;
            loads_roster_obs.load().mark_connected();
            monitor.apply_pushed_load(&rank2, 2, &stalled_load, Instant::now());
            monitor.flush_pushed_for_test();
            let rt2 = rank2.runtime_state().expect("rt2");

            let mut rank0_switch =
                Box::pin(collector.reconcile_worker(&rank0, |_| Some(SubscriptionKind::Events)));
            assert!(rank0_switch.as_mut().poll(&mut cx).is_pending());
            let mut rank2_retrying =
                Box::pin(collector.on_worker_added_retrying(&rank2, SubscriptionKind::Loads));
            assert!(rank2_retrying.as_mut().poll(&mut cx).is_pending());
            tokio::time::timeout(Duration::from_secs(5), loads_entered_rx)
                .await
                .expect("entered")
                .expect("open");

            let mut stop = Box::pin(collector.stop());
            assert!(stop.as_mut().poll(&mut cx).is_pending());
            drop(rank2_retrying);

            let mut deferred = collector.deferred_retires.subscribe();
            let guard = collector.worker_handles.lock().await;
            collector.retire_unstarted_stalls(&[Arc::clone(&rank2)]);
            drop(guard);
            tokio::time::timeout(Duration::from_secs(5), deferred.changed())
                .await
                .expect("deferred retire ran")
                .expect("channel open");
            assert!(
                !rt2.engine_stalled(),
                "deferred retire_unstarted_stalls must retire stranded retrying rank2"
            );

            let _ = loads_release_tx.send(());
            tokio::time::timeout(Duration::from_secs(5), stop)
                .await
                .expect("stop finished");
            tokio::time::timeout(Duration::from_secs(5), rank0_switch)
                .await
                .expect("rank0 switch finished");
        }
    }

    #[tokio::test]
    async fn concurrent_stalled_push_before_liveness_lock_is_not_cleared_by_retire() {
        use std::time::Instant;

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, runtime::StallReason,
            test_support::LoadReaders, worker::WorkerStatus,
        };

        let stalled_load = EngineLoad {
            running_requests: 1,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };

        // 1. retire_unstarted_stalls_async racing with a concurrent stalled push right before
        //    retire_engine_stall acquires liveness_lock.
        let (sink, host) = NotifyHost::pair();
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let w = unconnected_grpc_worker_at("grpc://127.0.0.1:115");
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).expect("register");
        monitor.apply_pushed_load(&w, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = w.runtime_state().expect("runtime");

        let mon_cb = Arc::clone(&monitor);
        let w_cb = Arc::clone(&w);
        let load_cb = stalled_load.clone();
        *collector
            .worker_handles
            .lock()
            .await
            .before_retire_stall
            .lock() = Some(Box::new(move || {
            mon_cb.apply_pushed_load(&w_cb, 0, &load_cb, Instant::now());
        }));

        collector
            .retire_unstarted_stalls_async(&[Arc::clone(&w)])
            .await;
        assert!(
            rt.engine_stalled() && w.stall_reason() == Some(StallReason::Wedged),
            "concurrent stalled push right before liveness_lock must not be cleared by retire_unstarted_stalls_async"
        );

        // 2. Cancelled detached kind switch racing with a concurrent stalled push before
        //    liveness_lock must preserve both Wedged veto and pushed load report.
        let w2 = unconnected_grpc_worker_at("grpc://127.0.0.1:116");
        w2.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w2)).expect("register w2");
        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .reconcile_worker(&w2, |_| Some(SubscriptionKind::Events))
            .await;
        opened.await;
        monitor.apply_pushed_load(&w2, 0, &stalled_load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt2 = w2.runtime_state().expect("rt2");

        let (release_tx, release_rx) = sync_mpsc::channel();
        *sink.release.lock() = Some(release_rx);
        let mut switch =
            Box::pin(collector.reconcile_worker(&w2, |_| Some(SubscriptionKind::Loads)));
        tokio::select! {
            biased;
            () = sink.entered.notified() => {}
            () = &mut switch => panic!("Events -> Loads must block on sink removal"),
        }

        let mon_cb2 = Arc::clone(&monitor);
        let w2_cb = Arc::clone(&w2);
        let load_cb2 = stalled_load.clone();
        *collector
            .worker_handles
            .lock()
            .await
            .before_retire_stall
            .lock() = Some(Box::new(move || {
            mon_cb2.apply_pushed_load(&w2_cb, 0, &load_cb2, Instant::now());
        }));
        drop(switch);
        let _ = release_tx.send(());
        monitor.flush_pushed_for_test();
        assert!(
            rt2.engine_stalled() && w2.stall_reason() == Some(StallReason::Wedged),
            "concurrent stalled push right before liveness_lock must not be cleared by cancelled kind switch"
        );
        assert!(
            rt2.pushes_load_records() && monitor.load_snapshot().get(w2.url()).is_some(),
            "concurrent stalled push must keep pushed_loads and pushed report intact"
        );
        let stale_seq = rt2.load_record_seq().saturating_sub(1);
        monitor.retire_pushed_loads_if(&w2, Some(stale_seq));
        assert!(
            rt2.engine_stalled()
                && rt2.pushes_load_records()
                && monitor.load_snapshot().get(w2.url()).is_some(),
            "retire_pushed_loads_if with stale seq must preserve fresh report and stall state"
        );
        collector.stop().await;
    }

    struct GatedRestartSink {
        gate: parking_lot::Mutex<Option<RemoveGate>>,
    }

    impl KvEventSink for GatedRestartSink {
        type Batch = KvEventBatch;
        type Id = ();

        fn admit(&self, (): (), _: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
            BatchOutcome::Skipped
        }

        fn reconnected(&self, (): ()) {}

        fn resync(&self, (): (), _: Option<u16>, _: ResyncReason) {}

        fn cursor(&self, (): (), _: u16) -> Option<KvCursor> {
            None
        }

        fn removed(&self, (): ()) {}

        fn removed_count(&self, (): ()) -> usize {
            if let Some((entered, release)) = self.gate.lock().take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            0
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }

        fn set_block_size(&self, _: &str, _: u32) {}
    }

    struct GatedRestartHost {
        sink: Arc<GatedRestartSink>,
        opens: AtomicUsize,
        model_lefts: AtomicUsize,
        opened: tokio::sync::Notify,
    }

    impl GatedRestartHost {
        fn new(gate: RemoveGate) -> Arc<Self> {
            Arc::new(Self {
                sink: Arc::new(GatedRestartSink {
                    gate: parking_lot::Mutex::new(Some(gate)),
                }),
                opens: AtomicUsize::new(0),
                model_lefts: AtomicUsize::new(0),
                opened: tokio::sync::Notify::new(),
            })
        }
    }

    impl KvEventHost for GatedRestartHost {
        type Sink = GatedRestartSink;
        type Ticket = ();

        fn enroll(&self, _: &Arc<dyn Worker>, _: &str) {}

        fn open(
            &self,
            (): (),
            _: &Arc<dyn Worker>,
            _: &str,
        ) -> Option<KvEventFeed<GatedRestartSink>> {
            self.opens.fetch_add(1, Ordering::Relaxed);
            self.opened.notify_waiters();
            Some((Arc::clone(&self.sink), ()))
        }

        fn model_left(&self, _: &str) {
            self.model_lefts.fetch_add(1, Ordering::Relaxed);
        }
    }

    struct ScriptedLookup {
        worker: Arc<dyn Worker>,
        answers: parking_lot::Mutex<Option<std::collections::VecDeque<bool>>>,
    }

    impl WorkerLookup for ScriptedLookup {
        fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
            if url != self.worker.url() {
                return None;
            }
            let held = match self.answers.lock().as_mut() {
                None => true,
                Some(queue) => queue.pop_front().unwrap_or(false),
            };
            held.then(|| Arc::clone(&self.worker))
        }
    }

    struct CountingRetireSink(parking_lot::Mutex<Vec<String>>);

    impl PushedLoadSink for CountingRetireSink {
        fn push_load(
            self: Arc<Self>,
            _: &Arc<dyn Worker>,
            _: i32,
            _: &crate::common_proto::EngineLoad,
            _: std::time::Instant,
        ) {
        }

        fn stream_connected(&self, _: &Arc<dyn Worker>) {}

        fn stream_retired(&self, worker: &Arc<dyn Worker>) {
            self.0.lock().push(worker.url().to_string());
        }
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn restart_worker_stream_logs_fresh_snapshot_and_checks_registry() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);

        let zmq_url = "grpc://restart-zmq.invalid:9001";
        let zmq: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(zmq_url)
                .connection_mode(ConnectionMode::Zmq)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        registry.register(Arc::clone(&zmq)).expect("register zmq");
        collector
            .on_worker_added(&zmq, SubscriptionKind::Loads)
            .await;
        let zmq_slot = collector.slot_ids(zmq_url).await.0.expect("zmq loads");
        collector
            .restart_worker_stream(&zmq, SubscriptionKind::Events)
            .await;
        assert_eq!(
            collector.slot_ids(zmq_url).await.0,
            Some(zmq_slot),
            "unsupported Events restart must not stop active ZMQ Loads stream"
        );

        let http: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://restart-http.invalid:9001")
                .connection_mode(ConnectionMode::Http)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        registry.register(Arc::clone(&http)).expect("register http");
        collector
            .restart_worker_stream(&http, SubscriptionKind::Loads)
            .await;
        assert_eq!(collector.slot_ids(http.url()).await, (None, None));

        let url = "grpc://restart-logs.invalid:9002";
        let worker = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&worker)).expect("register");

        collector
            .restart_worker_stream(&worker, SubscriptionKind::Events)
            .await;
        let started = collector.slot_ids(url).await.0.expect("started stream");
        assert!(!logs_contain("for a fresh snapshot"));

        collector
            .restart_worker_stream(&worker, SubscriptionKind::Events)
            .await;
        let restarted = collector.slot_ids(url).await.0.expect("restarted stream");
        assert_ne!(restarted, started);
        assert!(logs_contain(
            "Restarting KV event subscription for a fresh snapshot"
        ));

        collector
            .restart_worker_stream(&worker, SubscriptionKind::Loads)
            .await;
        let switched = collector.slot_ids(url).await.0.expect("switched stream");
        assert_ne!(switched, restarted);
        assert!(logs_contain("updated subscription kind"));

        collector
            .restart_worker_stream(&worker, SubscriptionKind::Loads)
            .await;
        let loads_restarted = collector
            .slot_ids(url)
            .await
            .0
            .expect("restarted loads stream");
        assert_ne!(loads_restarted, switched);
        logs_assert(|lines: &[&str]| {
            let snapshots = lines
                .iter()
                .filter(|line| line.contains("for a fresh snapshot"))
                .count();
            let loads = lines
                .iter()
                .filter(|line| {
                    line.contains("Restarting KV event subscription")
                        && line.contains("Loads")
                        && !line.contains("updated subscription kind")
                })
                .count();
            match (snapshots, loads) {
                (1, 1) => Ok(()),
                other => Err(format!(
                    "{other:?} snapshot/loads restart logs; expected (1, 1)"
                )),
            }
        });

        let moved_url = "grpc://restart-moved.invalid:9003";
        let moved = unconnected_grpc_worker_at(moved_url);
        registry.register(Arc::clone(&moved)).expect("register");
        {
            let mut handles = collector.worker_handles.lock().await;
            handles.join(
                "grpc://wrong-slot.invalid:9003",
                &moved,
                "m".to_string(),
                SubscriptionKind::Loads,
            );
        }
        collector
            .restart_worker_stream(&moved, SubscriptionKind::Loads)
            .await;
        assert_eq!(
            collector.worker_handles.lock().await.key_of(moved_url),
            Some(moved_url),
            "mismatched slot key must delegate to reconcile_worker and move to slot_key"
        );

        let replacement = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&replacement));
        collector
            .restart_worker_stream(&worker, SubscriptionKind::Loads)
            .await;
        assert_eq!(
            collector.slot_ids(url).await.0,
            Some(loads_restarted),
            "stale worker replaced in registry must not restart active stream"
        );

        let rep_rt = replacement.runtime_state().expect("runtime");
        rep_rt.note_engine_stall(true);
        collector.stop().await;
        collector
            .restart_worker_stream(&replacement, SubscriptionKind::Events)
            .await;
        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert!(
            rep_rt.engine_stalled(),
            "stopped collector must return before delegating to reconcile_worker"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_restart_worker_stream_still_starts_replacement_stream() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let url = "grpc://restart-drop.invalid:9004";
        let worker = unconnected_grpc_worker_at(url);

        let opened1 = host.opened.notified();
        tokio::pin!(opened1);
        opened1.as_mut().enable();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        tokio::time::timeout(Duration::from_secs(5), opened1)
            .await
            .expect("initial events stream opens");
        let before = collector.slot_ids(url).await.0.expect("events stream");

        tokio::select! {
            biased;
            res = tokio::time::timeout(Duration::from_secs(5), entered_rx) => {
                res.expect("old task enters sink removal").expect("entered channel");
            }
            () = collector.restart_worker_stream(&worker, SubscriptionKind::Events) => {
                panic!("restart waits for old task cleanup");
            }
        }
        assert_eq!(collector.slot_ids(url).await, (None, Some(before)));
        let mut done = match collector.worker_handles.lock().await.get(url) {
            Some(Slot::Removing(res)) => res.done.clone(),
            _ => panic!("expected Removing reservation"),
        };

        let opened2 = host.opened.notified();
        tokio::pin!(opened2);
        opened2.as_mut().enable();
        let _ = release_tx.send(());
        let _ = done.changed().await;
        let (after, removing) = collector.slot_ids(url).await;
        assert!(
            after.is_some() && after != Some(before),
            "dropped restart must still start replacement stream: ({after:?}, {removing:?})"
        );
        assert_eq!(removing, None);
        tokio::time::timeout(Duration::from_secs(5), opened2)
            .await
            .expect("replacement stream opens");
        assert_eq!(host.model_lefts.load(Ordering::Relaxed), 0);
        assert!(worker
            .runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.events_subscribed));
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn intervening_reconcile_none_prevents_restart_from_restarting_stream() {
        use std::{future::Future, pin::pin, task::Context, time::Instant};

        use crate::{
            common_proto::EngineLoad, load::monitor::WorkerMonitor, test_support::LoadReaders,
            worker::WorkerStatus,
        };

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            60,
            false,
            true,
        ));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);
        collector.set_load_sink(&monitor);

        let url = "grpc://restart-stop.invalid:9005";
        let worker = unconnected_grpc_worker_at(url);
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("register");

        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        tokio::time::timeout(Duration::from_secs(5), opened)
            .await
            .expect("initial events stream opens");
        let load = EngineLoad {
            running_requests: 2,
            load_only: true,
            engine_silence_ms: Some(120_000),
            engine_reports_steps: Some(true),
            ..Default::default()
        };
        monitor.apply_pushed_load(&worker, 0, &load, Instant::now());
        monitor.flush_pushed_for_test();
        let rt = worker.runtime_state().expect("runtime");
        assert!(rt.pushes_load_records() && rt.engine_stalled());

        let mut restart = pin!(collector.restart_worker_stream(&worker, SubscriptionKind::Events));
        tokio::select! {
            biased;
            res = tokio::time::timeout(Duration::from_secs(5), entered_rx) => {
                res.expect("old task enters sink removal").expect("entered channel");
            }
            () = &mut restart => {
                panic!("restart waits for old task cleanup");
            }
        }

        let mut stop = pin!(collector.reconcile_worker(&worker, |_| None));
        {
            let mut cx = Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                stop.as_mut().poll(&mut cx).is_pending(),
                "intervening reconcile(None) waits on Removing reservation"
            );
        }

        let _ = release_tx.send(());
        stop.await;
        restart.await;

        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert_eq!(host.opens.load(Ordering::Relaxed), 1);
        assert_eq!(host.model_lefts.load(Ordering::Relaxed), 1);
        assert!(!rt.pushes_load_records() && !rt.engine_stalled());
        assert!(monitor.load_snapshot().get(url).is_none());
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn removing_last_events_worker_during_restart_still_notifies_model_left() {
        use std::{collections::VecDeque, pin::pin};

        let cases: [(&str, Vec<bool>, bool); 3] = [
            ("grpc://restart-ml-1.invalid:9006", vec![true, false], false),
            ("grpc://restart-ml-0.invalid:9007", vec![false], true),
            (
                "grpc://restart-ml-toctou.invalid:9008",
                vec![false, true],
                true,
            ),
        ];

        for (url, answers, immediate) in cases {
            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = sync_mpsc::channel();
            let host = GatedRestartHost::new((entered_tx, release_rx));
            let collector = KvEventCollector::new(Arc::clone(&host));
            let worker = unconnected_grpc_worker_at(url);
            let lookup = Arc::new(ScriptedLookup {
                worker: Arc::clone(&worker),
                answers: parking_lot::Mutex::new(None),
            });
            let lookup_weak = Arc::downgrade(&lookup) as Weak<dyn WorkerLookup>;
            assert!(collector.worker_registry.set(lookup_weak).is_ok());

            let opened = host.opened.notified();
            tokio::pin!(opened);
            opened.as_mut().enable();
            collector
                .on_worker_added(&worker, SubscriptionKind::Events)
                .await;
            tokio::time::timeout(Duration::from_secs(5), opened)
                .await
                .expect("initial events stream opens");

            let mut restart =
                pin!(collector.restart_worker_stream(&worker, SubscriptionKind::Events));
            tokio::select! {
                biased;
                res = tokio::time::timeout(Duration::from_secs(5), entered_rx) => {
                    res.expect("old task enters sink removal").expect("entered channel");
                }
                () = &mut restart => {
                    panic!("restart waits for old task cleanup");
                }
            }

            *lookup.answers.lock() = Some(VecDeque::from(answers.clone()));
            let _ = release_tx.send(());
            restart.await;
            if immediate {
                assert_eq!(host.opens.load(Ordering::Relaxed), 1);
                assert_eq!(
                    host.model_lefts.load(Ordering::Relaxed),
                    1,
                    "model_left must fire immediately when replacement does not spawn ({answers:?})"
                );
            }

            *lookup.answers.lock() = Some(VecDeque::new());
            collector.on_worker_removed(url).await;
            assert_eq!(collector.slot_ids(url).await, (None, None));
            assert_eq!(
                host.model_lefts.load(Ordering::Relaxed),
                1,
                "model_left must fire exactly once ({answers:?})"
            );
            collector.stop().await;
        }
    }

    #[tokio::test]
    async fn an_upgrade_to_events_on_another_engine_does_not_hold_model_left_back() {
        let engine1 = "grpc://upgrade-e1.invalid:9009";
        let engine2 = "grpc://upgrade-e2.invalid:9010";
        for cancelled in [true, false] {
            let host = Arc::new(RecordingHost::default());
            let collector = KvEventCollector::new(Arc::clone(&host));
            let w2 = unconnected_grpc_worker_at(engine2);
            let (_running, done) = watch::channel(());
            let removing = |engine: &str, kind| {
                let id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
                let slot = Slot::Removing(Reservation {
                    id,
                    done: done.clone(),
                    model_id: "m".to_string(),
                    kind,
                    runtime: None,
                    worker_url: engine.to_string(),
                    unavailable: metrics::Gauge::noop(),
                    departing: Vec::new(),
                    retiring: Vec::new(),
                    _retained: None,
                    pending_upgrade: None,
                    drained_members: Vec::new(),
                });
                (id, slot)
            };
            let (id1, slot1) = removing(engine1, SubscriptionKind::Events);
            let (id2, slot2) = removing(engine2, SubscriptionKind::Loads);
            {
                let mut handles = collector.worker_handles.lock().await;
                let lift = KvEventCollector::<RecordingHost>::lift_reservation;
                let start = collector.start();
                handles.insert(engine1.to_string(), slot1);
                handles.join(engine2, &w2, "m".to_string(), SubscriptionKind::Events);
                handles.insert(engine2.to_string(), slot2);

                lift(&mut handles, &start, engine1, id1);
                assert_eq!(host.calls(), ["model_left m"], "cancelled: {cancelled}");
                if cancelled {
                    handles.leave(engine2, w2.url());
                }
                lift(&mut handles, &start, engine2, id2);
            }
            let enrolled = format!("enroll m {engine2}");
            let expected: &[&str] = if cancelled {
                &["model_left m"]
            } else {
                &["model_left m", &enrolled]
            };
            assert_eq!(host.calls(), expected, "cancelled: {cancelled}");
            collector.stop().await;
        }
    }

    #[tokio::test]
    async fn lift_reservation_with_chained_dead_events_reservation_notifies_model_left_once() {
        let host = Arc::new(RecordingHost::default());
        let sink = Arc::new(CountingRetireSink(parking_lot::Mutex::new(Vec::new())));
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_load_sink(&sink);

        let base = "grpc://chained-ml.invalid:9011";
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(base)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .dp_config(0, 2)
                .build(),
        );
        let url = worker.url().to_string();
        let rt = worker.runtime_state().expect("runtime");
        rt.note_load_record();

        let (dead_tx, dead_done) = watch::channel(());
        drop(dead_tx);
        let (_live_tx, live_done) = watch::channel(());
        let id_url = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let id_base = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let done_flag = Arc::new(AtomicBool::new(false));
        let cancel_flag = Arc::new(AtomicBool::new(false));

        {
            let mut handles = collector.worker_handles.lock().await;
            let join_gen = handles.join_gen(&worker);
            let load_seq = rt.load_record_seq();
            handles.insert(
                url.clone(),
                Slot::Removing(Reservation {
                    id: id_url,
                    done: dead_done,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Events,
                    runtime: None,
                    worker_url: url.clone(),
                    unavailable: metrics::Gauge::noop(),
                    departing: Vec::new(),
                    retiring: Vec::new(),
                    _retained: None,
                    pending_upgrade: None,
                    drained_members: Vec::new(),
                }),
            );
            handles.insert(
                base.to_string(),
                Slot::Removing(Reservation {
                    id: id_base,
                    done: live_done,
                    model_id: "m".to_string(),
                    kind: SubscriptionKind::Events,
                    runtime: None,
                    worker_url: url.clone(),
                    unavailable: metrics::Gauge::noop(),
                    departing: Vec::new(),
                    retiring: vec![PendingRetire {
                        worker: Arc::downgrade(&worker),
                        url: url.clone(),
                        done: Arc::clone(&done_flag),
                        cancel: cancel_flag,
                        join_gen,
                        load_seq,
                    }],
                    _retained: None,
                    pending_upgrade: None,
                    drained_members: Vec::new(),
                }),
            );
            let start = collector.start();
            KvEventCollector::<RecordingHost>::lift_reservation(
                &mut handles,
                &start,
                base,
                id_base,
            );
        }

        assert_eq!(host.calls(), ["model_left m"]);
        assert!(!rt.pushes_load_records());
        assert!(done_flag.load(Ordering::Relaxed));
        assert_eq!(sink.0.lock().as_slice(), [url.as_str()]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stop_during_restart_skips_respawn_and_model_left() {
        use std::{future::Future, pin::pin, task::Context};

        use crate::{health::liveness, identity::basic::StallReason};

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let url = "grpc://restart-stopped.invalid:9012";
        let worker = unconnected_grpc_worker_at(url);
        let rt = worker.runtime_state().expect("runtime");
        liveness::on_load_report(
            &worker,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));

        let opened = host.opened.notified();
        tokio::pin!(opened);
        opened.as_mut().enable();
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        tokio::time::timeout(Duration::from_secs(5), opened)
            .await
            .expect("initial events stream opens");

        let mut restart = pin!(collector.restart_worker_stream(&worker, SubscriptionKind::Events));
        tokio::select! {
            biased;
            res = tokio::time::timeout(Duration::from_secs(5), entered_rx) => {
                res.expect("old task enters sink removal").expect("entered channel");
            }
            () = &mut restart => {
                panic!("restart waits for old task cleanup");
            }
        }

        let mut stop = pin!(collector.stop());
        {
            let mut cx = Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                stop.as_mut().poll(&mut cx).is_pending(),
                "stop waits for Removing reservation to finish"
            );
        }
        assert!(collector.stopped.load(Ordering::Acquire));

        let _ = release_tx.send(());
        stop.await;
        restart.await;

        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert_eq!(host.opens.load(Ordering::Relaxed), 1);
        assert_eq!(
            host.model_lefts.load(Ordering::Relaxed),
            0,
            "stop() must not invoke model_left when a Removing reservation lifts"
        );
        assert!(!rt.engine_stalled());
        assert_eq!(worker.stall_reason(), None);

        let ended_host = Arc::new(RecordingHost::default());
        let ended_collector = KvEventCollector::new(Arc::clone(&ended_host));
        ended_collector.stopped.store(true, Ordering::SeqCst);
        let ended_url = "grpc://ended-stopped.invalid:9013";
        let (shutdown_tx, _shutdown_rx) = oneshot::channel();
        let (_done_tx, done) = watch::channel(());
        #[expect(
            clippy::disallowed_methods,
            reason = "stand-in ended subscription task for stopped begin_removal test"
        )]
        let handle = tokio::spawn(async {});
        let mut handles = ended_collector.worker_handles.lock().await;
        handles.insert(
            ended_url.to_string(),
            Slot::Active(WorkerSubscription {
                id: NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed),
                handle,
                model_id: "m".to_string(),
                kind: SubscriptionKind::Events,
                worker_url: ended_url.to_string(),
                roster: Weak::new(),
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
                unavailable: metrics::Gauge::noop(),
                started: Arc::new(AtomicBool::new(true)),
                drained_members: Arc::default(),
                ended: true,
                streamless: false,
            }),
        );
        let start = ended_collector.start();
        assert!(
            KvEventCollector::<RecordingHost>::begin_removal(&mut handles, &start, ended_url)
                .is_some()
        );
        assert!(
            ended_host.calls().is_empty(),
            "stopped collector must skip model_left in begin_removal_with"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn restart_worker_stream_waits_for_leaving_cleanup_before_restarting() {
        use std::{future::Future, pin::pin, task::Context};

        use crate::test_support::{Script, ScriptedEngine};

        let base = "grpc://restart-leaving.invalid:9014";
        let engine = ScriptedEngine::new(Script::Open);
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = Arc::new(RecordingHost {
            remove_gate: parking_lot::Mutex::new(Some((entered_tx, release_rx))),
            ..Default::default()
        });
        let registry = Arc::new(WorkerRegistry::new());
        let collector = KvEventCollector::new(Arc::clone(&host));
        collector.set_worker_registry(&registry);

        let rank0 = engine.rank_worker(base, 0, 2);
        let rank1 = engine.rank_worker(base, 1, 2);
        registry.register(Arc::clone(&rank0)).expect("register r0");
        registry.register(Arc::clone(&rank1)).expect("register r1");
        collector
            .on_worker_added(&rank0, SubscriptionKind::Events)
            .await;
        tokio::time::timeout(Duration::from_secs(5), engine.wait_calls(1))
            .await
            .expect("carrier subscribes");
        collector
            .on_worker_added(&rank1, SubscriptionKind::Events)
            .await;

        registry.remove_by_url(rank1.url());
        let mut remove = pin!(collector.on_worker_removed(rank1.url()));
        tokio::select! {
            biased;
            res = tokio::time::timeout(Duration::from_secs(5), entered_rx) => {
                res.expect("non-carrier enters remove_member_count").expect("entered channel");
            }
            () = &mut remove => {
                panic!("non-carrier removal must wait on remove_member_count");
            }
        }

        registry.register(Arc::clone(&rank1)).expect("re-register");
        let mut restart = pin!(collector.restart_worker_stream(&rank1, SubscriptionKind::Events));
        {
            let mut cx = Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                restart.as_mut().poll(&mut cx).is_pending(),
                "restart must wait on handles.leaving"
            );
        }

        let _ = release_tx.send(());
        remove.await;

        collector
            .on_worker_added(&rank1, SubscriptionKind::Events)
            .await;
        let before = collector.slot_ids(rank1.url()).await.0.expect("active");

        restart.await;
        let after = collector.slot_ids(rank1.url()).await.0.expect("restarted");
        assert_ne!(
            after, before,
            "restart waiting on handles.leaving must restart stream rejoined in between"
        );

        let (closed_tx, closed_rx) = watch::channel(());
        drop(closed_tx);
        collector
            .worker_handles
            .lock()
            .await
            .leaving
            .insert(rank1.url().to_string(), (0, closed_rx));
        collector
            .restart_worker_stream(&rank1, SubscriptionKind::Events)
            .await;
        assert!(
            !collector
                .worker_handles
                .lock()
                .await
                .leaving
                .contains_key(rank1.url()),
            "closed leaving entry must be pruned"
        );
        collector.stop().await;
    }
}
