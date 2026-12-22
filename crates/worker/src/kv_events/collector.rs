//! The lifecycle of the workers' KV event subscriptions: one task a slot,
//! started by an add and ended by a removal, each under the slot lock. What
//! an events subscription feeds is the host's ([`KvEventHost`]).
//! Ranked gRPC workers share an engine slot; direct-ZMQ workers use their URL.
//! - Carrier and roster hold only non-refused registry-held members.
//! - Non-carrier leaves keep an `Events` stream (`Events` ones clear off-path); others stop it.
//! - Freeing a slot starts its members' stream; ended tasks restart on join.

use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{fence, AtomicBool, AtomicU64, AtomicU8, Ordering},
        Arc, OnceLock, Weak,
    },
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
    slots::{Leaving, Member, Slots},
    subscription::{Backoff, KvEventFeed, PushedLoadSink, Rounds, SubscriptionKind},
};
use crate::{
    common_proto::KvEventBatch,
    health::liveness,
    identity::{basic::Worker, endpoint::Endpoint},
    metrics::writers::Metrics,
    registry::{Generation, WorkerRegistry},
    runtime::WorkerRuntime,
    worker::ConnectionMode,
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
    /// Per-worker lifecycle generation and in-flight add count indexed by URL.
    worker_generations: Arc<parking_lot::Mutex<WorkerGenerations>>,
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
    before_roster_count: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    #[cfg(test)]
    after_add_unlock: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    #[cfg(test)]
    deferred_retires: Arc<watch::Sender<usize>>,
}

/// The freed places a listener may fall behind before it is told only that
/// it lagged: it then asks the host again whatever the places were.
const FREED_PLACES_KEPT: usize = 64;
type FreedRx = broadcast::Receiver<(Arc<str>, Arc<AtomicBool>)>;

/// The registry as the collector holds it: it asks for the worker registered
/// under a URL and handle-superseded checks serialized against replacement.
pub(super) trait WorkerLookup: Send + Sync {
    fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>>;

    fn is_superseded_handle(&self, worker: &Arc<dyn Worker>) -> bool {
        self.get_by_url(worker.url())
            .is_some_and(|current| !Arc::ptr_eq(&current, worker))
    }

    fn if_not_superseded(&self, worker: &Arc<dyn Worker>, f: &mut dyn FnMut()) -> bool {
        if liveness::is_superseded(worker) || self.is_superseded_handle(worker) {
            return false;
        }
        f();
        true
    }
}

impl<G: Generation> WorkerLookup for WorkerRegistry<G> {
    fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
        Self::get_by_url(self, url)
    }

    fn is_superseded_handle(&self, worker: &Arc<dyn Worker>) -> bool {
        Self::is_superseded_handle(self, worker)
    }

    fn if_not_superseded(&self, worker: &Arc<dyn Worker>, f: &mut dyn FnMut()) -> bool {
        Self::if_not_superseded(self, worker, f)
    }
}

enum Slot {
    Active(WorkerSubscription),
    /// A sink may hand a URL its existing place until the old task's cleanup releases it, so a
    /// subscription opened now would lose its blocks to that cleanup.
    Removing(Reservation),
}

const PENDING_LOADS_WAITING: u8 = 0;
const PENDING_LOADS_CANCELED: u8 = 1;
const PENDING_LOADS_PROMOTED: u8 = 2;

struct PendingLoads {
    worker: Weak<dyn Worker>,
    model_id: String,
    state: Arc<AtomicU8>,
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
    /// Worker URLs ever placed on this subscription's roster (plus its carrier).
    served: HashSet<String>,
    /// Non-carrier `Events` members that left while this removal ran.
    departing: Vec<(String, Member)>,
    /// Workers whose pushed-load (and optionally engine-stall) flags clear if unfiled on lift.
    forget_loads: Vec<(String, Weak<dyn Worker>, bool)>,
    /// Same-slot `Events`->`Loads` switchers waiting to join the successor roster before connect.
    pending_loads: Vec<PendingLoads>,
    /// Previous `Events` roster retained until `removed_count` finishes and lifts this reservation.
    _retained: Option<Arc<EngineRoster>>,
}

/// Tracks the state of a slot's live subscription.
struct WorkerSubscription {
    id: u64,
    handle: JoinHandle<()>,
    model_id: String,
    kind: SubscriptionKind,
    /// The URL of the worker that carries the stream.
    worker_url: String,
    /// Worker URLs ever placed on this subscription's roster (plus its carrier).
    served: HashSet<String>,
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
    /// Set under the slot lock, where a removal's first turn reads it.
    ended: bool,
    /// Waiting for index capacity with no live loads fallback stream.
    streamless: bool,
}

/// Ids for [`WorkerSubscription`]s, unique within the process.
static NEXT_SUBSCRIPTION_ID: AtomicU64 = AtomicU64::new(1);

/// What [`KvEventCollector::spawn_slot_task`] reads of the collector.
struct Start<'a, H: KvEventHost> {
    slots: &'a Arc<Mutex<Slots<Slot>>>,
    host: &'a Arc<H>,
    load_sink: &'a Arc<OnceLock<Weak<dyn PushedLoadSink>>>,
    registry: &'a Arc<OnceLock<Weak<dyn WorkerLookup>>>,
    gens: &'a Arc<parking_lot::Mutex<WorkerGenerations>>,
    freed_places: &'a broadcast::Sender<(Arc<str>, Arc<AtomicBool>)>,
    stopped: &'a Arc<AtomicBool>,
    avail_lock: &'a Arc<parking_lot::Mutex<()>>,
    has_waiting: &'a Arc<AtomicBool>,
}

enum Settled {
    Done,
    /// The stream taken out of the slot: it is told to stop and awaited.
    Stop(WorkerSubscription),
    /// A stream of the slot is ending: the channel closes at its end.
    Leaving(watch::Receiver<()>),
}

const PRUNE_MIN: usize = 64;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PendingForget {
    at_exit: bool,
    while_stream: Option<u64>,
}

impl PendingForget {
    const AT_EXIT: Self = Self {
        at_exit: true,
        while_stream: None,
    };

    const fn while_stream(stream_id: u64) -> Self {
        Self {
            at_exit: false,
            while_stream: Some(stream_id),
        }
    }

    fn is_pending(self) -> bool {
        self.at_exit || self.while_stream.is_some()
    }

    fn merge(&mut self, other: Self) {
        self.at_exit |= other.at_exit;
        if let Some(id) = other.while_stream {
            self.while_stream = Some(id);
        }
    }
}

struct WorkerGenEntry {
    addr: usize,
    worker: Weak<dyn Worker>,
    generation: u64,
    adds_in_flight: usize,
    retire_pending: bool,
    forget_pushed_pending: PendingForget,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ExitAdd {
    remaining: usize,
    retire_stall: Option<u64>,
    forget_pushed: Option<u64>,
}

#[derive(Clone, Copy)]
enum RetireMode {
    Full { clear_pushed: bool },
    PushOnly { clear_pushed: bool },
}

#[derive(Clone, Copy)]
enum RetireAction {
    Full,
    PushOnlyAll,
    PushOnlyInFlight,
}

#[derive(Clone, Copy)]
enum DeferPushed<'a> {
    SameStream(&'a str, u64),
    AfterLift,
}

#[derive(Clone, Copy)]
enum LeavingState {
    None,
    ActiveStream(u64),
    Unrelated,
}

#[derive(Default)]
struct WorkerGenerations {
    next: u64,
    by_url: HashMap<Box<str>, Vec<WorkerGenEntry>>,
    prune_at: usize,
}

impl WorkerGenerations {
    fn addr(ptr: *const dyn Worker) -> usize {
        ptr.cast::<()>().addr()
    }

    fn generation(&self, w: &Arc<dyn Worker>) -> u64 {
        let addr = Self::addr(Arc::as_ptr(w));
        let live = |e: &&WorkerGenEntry| e.addr == addr && e.worker.strong_count() > 0;
        self.by_url
            .get(w.url())
            .and_then(|v| v.iter().find(live))
            .map_or(0, |e| e.generation)
    }

    fn snapshot(&self, workers: &[Arc<dyn Worker>]) -> Vec<u64> {
        workers.iter().map(|w| self.generation(w)).collect()
    }

    fn entry_mut(&mut self, w: &Arc<dyn Worker>) -> &mut WorkerGenEntry {
        let (addr, url) = (Self::addr(Arc::as_ptr(w)), w.url());
        if !self.by_url.contains_key(url) && self.by_url.len() >= self.prune_at.max(PRUNE_MIN) {
            self.prune_dead();
        }
        let v = self.by_url.entry(url.into()).or_default();
        v.retain(|e| e.worker.strong_count() > 0);
        let pos = v.iter().position(|e| e.addr == addr).unwrap_or_else(|| {
            v.push(WorkerGenEntry {
                addr,
                worker: Arc::downgrade(w),
                generation: 0,
                adds_in_flight: 0,
                retire_pending: false,
                forget_pushed_pending: PendingForget::default(),
            });
            v.len() - 1
        });
        &mut v[pos]
    }

    fn enter_add(&mut self, w: &Arc<dyn Worker>) -> u64 {
        let e = self.entry_mut(w);
        e.adds_in_flight += 1;
        e.generation
    }

    fn advance(&mut self, w: &Arc<dyn Worker>) -> u64 {
        self.next = self.next.wrapping_add(1).max(1);
        let next = self.next;
        let e = self.entry_mut(w);
        (e.generation, e.retire_pending, e.forget_pushed_pending) =
            (next, false, PendingForget::default());
        next
    }

    fn exit_add(&mut self, w: &Arc<dyn Worker>, left_slot_gen: Option<u64>) -> ExitAdd {
        let (addr, mut out) = (Self::addr(Arc::as_ptr(w)), ExitAdd::default());
        self.retain_url(w.url(), |e| {
            if e.addr == addr {
                e.adds_in_flight = e.adds_in_flight.saturating_sub(1);
                if e.adds_in_flight > 0 && left_slot_gen == Some(e.generation) {
                    e.forget_pushed_pending.at_exit = true;
                }
                let retire = e.adds_in_flight == 0 && std::mem::take(&mut e.retire_pending);
                let forget = e.adds_in_flight == 0
                    && std::mem::take(&mut e.forget_pushed_pending).is_pending();
                out = ExitAdd {
                    remaining: e.adds_in_flight,
                    retire_stall: retire.then_some(e.generation),
                    forget_pushed: forget.then_some(e.generation),
                };
            }
            e.addr != addr || e.adds_in_flight > 0 || e.generation > 0
        });
        out
    }

    fn plan_retire(
        &mut self,
        w: &Arc<dyn Worker>,
        exp: Option<u64>,
        mode: RetireMode,
    ) -> Option<RetireAction> {
        let addr = Self::addr(Arc::as_ptr(w));
        let when_idle = match mode {
            RetireMode::Full { .. } => RetireAction::Full,
            RetireMode::PushOnly { .. } => RetireAction::PushOnlyAll,
        };
        let mut action = exp.is_none_or(|g| g == 0).then_some(when_idle);
        self.retain_url(w.url(), |e| {
            if e.addr == addr {
                let ok = exp.is_none_or(|g| g == e.generation);
                if !ok {
                    action = None;
                } else if e.adds_in_flight == 0 {
                    action = Some(when_idle);
                } else {
                    match mode {
                        RetireMode::Full { clear_pushed } => {
                            e.retire_pending = true;
                            action = clear_pushed.then_some(RetireAction::PushOnlyInFlight);
                        }
                        RetireMode::PushOnly { clear_pushed } => {
                            e.forget_pushed_pending.at_exit = true;
                            action = clear_pushed.then_some(RetireAction::PushOnlyInFlight);
                        }
                    }
                }
            }
            true
        });
        action
    }

    fn defer_stall_retire(&mut self, w: &Arc<dyn Worker>) -> bool {
        let (addr, mut deferred) = (Self::addr(Arc::as_ptr(w)), false);
        self.retain_url(w.url(), |e| {
            if e.addr == addr && e.adds_in_flight > 0 {
                e.retire_pending = true;
                deferred = true;
            }
            true
        });
        deferred
    }

    fn defer_forget_pushed(&mut self, w: &Arc<dyn Worker>, pending: PendingForget) -> bool {
        let (addr, mut deferred) = (Self::addr(Arc::as_ptr(w)), false);
        self.retain_url(w.url(), |e| {
            if e.addr == addr && e.adds_in_flight > 0 {
                e.forget_pushed_pending.merge(pending);
                deferred = true;
            }
            true
        });
        deferred
    }

    fn take_deferred_pushed(&mut self, w: &Arc<dyn Worker>, keep_stream: Option<u64>) -> bool {
        let (addr, mut had) = (Self::addr(Arc::as_ptr(w)), false);
        self.retain_url(w.url(), |e| {
            if e.addr == addr {
                match (keep_stream, e.forget_pushed_pending) {
                    (Some(id), p) if p.while_stream == Some(id) => {}
                    (Some(id), p) if p.is_pending() => {
                        e.forget_pushed_pending.while_stream = Some(id);
                        had = true;
                    }
                    (None, _) => {
                        had = std::mem::take(&mut e.forget_pushed_pending).is_pending();
                    }
                    _ => {}
                }
            }
            true
        });
        had
    }

    fn take_deferred_pushed_for_stream(
        &mut self,
        url: &str,
        stream_id: u64,
    ) -> Vec<Arc<dyn Worker>> {
        let mut out = Vec::new();
        self.retain_url(url, |e| {
            if e.forget_pushed_pending.while_stream == Some(stream_id) {
                e.forget_pushed_pending.while_stream = None;
                if let Some(w) = e.worker.upgrade() {
                    out.push(w);
                }
            }
            true
        });
        out
    }

    fn retain_url(&mut self, url: &str, mut keep: impl FnMut(&mut WorkerGenEntry) -> bool) {
        if let Some(v) = self.by_url.get_mut(url) {
            v.retain_mut(|e| e.worker.strong_count() > 0 && keep(e));
            if v.is_empty() {
                self.by_url.remove(url);
            }
        }
    }

    fn remove(&mut self, url: &str, worker: &Weak<dyn Worker>) {
        let addr = Self::addr(worker.as_ptr());
        self.retain_url(url, |e| e.addr != addr || e.adds_in_flight > 0);
    }

    fn remove_url(&mut self, url: &str, held: Option<&Arc<dyn Worker>>) {
        let keep = held.map(|w| Self::addr(Arc::as_ptr(w)));
        self.retain_url(url, |e| keep == Some(e.addr) || e.adds_in_flight > 0);
    }

    fn prune_dead(&mut self) {
        self.by_url.retain(|_, v| {
            v.retain(|e| e.worker.strong_count() > 0);
            !v.is_empty()
        });
        self.prune_at = self.by_url.len().saturating_mul(2).max(PRUNE_MIN);
    }
}

type RetireGuard<'a> = (
    &'a parking_lot::Mutex<WorkerGenerations>,
    Option<&'a [u64]>,
    RetireMode,
);

fn roster_covers(handles: &Slots<Slot>, url: &str) -> bool {
    let Some(key) = handles.key_of(url) else {
        return false;
    };
    let Some(Slot::Active(sub)) = handles.get(key) else {
        return false;
    };
    !sub.ended
        && !sub.streamless
        && sub
            .roster
            .upgrade()
            .is_some_and(|r| r.load().contains_url(url))
}

fn push_forget(list: &mut Vec<(Weak<dyn Worker>, bool)>, w: Weak<dyn Worker>, retire_stall: bool) {
    if let Some((_, existing)) = list
        .iter_mut()
        .find(|(p, _)| std::ptr::addr_eq(p.as_ptr(), w.as_ptr()))
    {
        *existing |= retire_stall;
        return;
    }
    list.push((w, retire_stall));
}

fn take_leaving(handles: &mut Slots<Slot>, url: &str, id: u64) -> Vec<(Weak<dyn Worker>, bool)> {
    let mut forgets = Vec::new();
    if let Some(list) = handles.leaving.get_mut(url) {
        if let Some(pos) = list.iter().position(|e| e.id == id) {
            forgets = list.swap_remove(pos).forget_loads;
        }
        if list.is_empty() {
            handles.leaving.remove(url);
        }
    }
    forgets
}

fn slot_key(worker: &Arc<dyn Worker>) -> &str {
    match worker.connection_mode() {
        ConnectionMode::Grpc => worker.base_url(),
        _ => worker.url(),
    }
}

fn leaving_defer_state(handles: &Slots<Slot>, key: &str, url: &str) -> LeavingState {
    let Some(list) = handles.leaving.get(url) else {
        return LeavingState::None;
    };
    let mut live = list
        .iter()
        .filter(|e| e.done.has_changed().is_ok())
        .peekable();
    if live.peek().is_none() {
        return LeavingState::None;
    }
    let Some(Slot::Active(sub)) = handles.get(key) else {
        return LeavingState::Unrelated;
    };
    if sub.ended || sub.streamless || sub.roster.strong_count() == 0 || !sub.served.contains(url) {
        return LeavingState::Unrelated;
    }
    if live.all(|e| e.slot_key == key && e.stream_id == sub.id) {
        LeavingState::ActiveStream(sub.id)
    } else {
        LeavingState::Unrelated
    }
}

fn retire_if_unjoined(
    handles: &mut Slots<Slot>,
    registry: &OnceLock<Weak<dyn WorkerLookup>>,
    gens: Option<RetireGuard<'_>>,
    workers: &[Arc<dyn Worker>],
) {
    for (idx, worker) in workers.iter().enumerate() {
        let held = registry.get().is_none_or(|reg| {
            reg.upgrade()
                .and_then(|reg| reg.get_by_url(worker.url()))
                .is_some_and(|w| std::ptr::addr_eq(Arc::as_ptr(&w), Arc::as_ptr(worker)))
        });
        let filed = handles.key_of(worker.url());
        let joined = filed.is_some_and(|key| handles.holds(key, worker));
        if held && !joined {
            if let Some(action) = gens.map_or(Some(RetireAction::Full), |(gs, e, mode)| {
                gs.lock()
                    .plan_retire(worker, e.and_then(|s| s.get(idx).copied()), mode)
            }) {
                let full = matches!(action, RetireAction::Full);
                if !roster_covers(handles, worker.url()) {
                    let keep_stream = matches!(action, RetireAction::PushOnlyInFlight)
                        .then(|| {
                            match leaving_defer_state(handles, slot_key(worker), worker.url()) {
                                LeavingState::ActiveStream(stream_id) => Some(stream_id),
                                LeavingState::None | LeavingState::Unrelated => None,
                            }
                        })
                        .flatten();
                    if let (Some(stream_id), Some((gs, _, _))) = (keep_stream, gens) {
                        let _ = gs
                            .lock()
                            .defer_forget_pushed(worker, PendingForget::while_stream(stream_id));
                    }
                    let _ = worker.runtime_state().inspect(|s| match keep_stream {
                        Some(stream_id) => s.forget_load_records_unless_stream(stream_id),
                        None => s.forget_load_records(),
                    });
                    let _ = queue_forget(handles, worker, full);
                }
                if full {
                    liveness::retire_engine_stall(worker, "load stream not started");
                }
            }
        }
    }
}

fn record_forget(
    handles: &mut Slots<Slot>,
    key: &str,
    url: &str,
    w: Weak<dyn Worker>,
    retire_stall: bool,
) {
    if let Some(Slot::Removing(res)) = handles.get_mut(key) {
        let same = |p: &Weak<dyn Worker>| std::ptr::addr_eq(p.as_ptr(), w.as_ptr());
        if let Some((_, _, existing)) = res
            .forget_loads
            .iter_mut()
            .find(|(u, p, _)| u == url && same(p))
        {
            *existing |= retire_stall;
        } else {
            res.forget_loads.push((url.to_owned(), w, retire_stall));
        }
        let slots = handles.forget_slots.entry(url.to_owned()).or_default();
        slots.insert(key.to_owned());
    }
}

fn unindex_forget(handles: &mut Slots<Slot>, url: &str, key: &str) {
    let empty = |s: &mut HashSet<String>| s.remove(key) && s.is_empty();
    if handles.forget_slots.get_mut(url).is_some_and(empty) {
        handles.forget_slots.remove(url);
    }
}

fn queue_forget(
    handles: &mut Slots<Slot>,
    w: &Arc<dyn Worker>,
    retire_stall: bool,
) -> Vec<watch::Receiver<()>> {
    let (url, mut pending, mut keys) = (w.url(), Vec::new(), Vec::new());
    for (key, slot) in handles.iter() {
        let Slot::Removing(res) = slot else { continue };
        if res.served.contains(url) && res.done.has_changed().is_ok() {
            keys.push(key.to_owned());
            pending.push(res.done.clone());
        }
    }
    for key in &keys {
        record_forget(handles, key, url, Arc::downgrade(w), retire_stall);
    }
    if let Some(list) = handles.leaving.get_mut(url) {
        for entry in list.iter_mut().filter(|e| e.done.has_changed().is_ok()) {
            push_forget(&mut entry.forget_loads, Arc::downgrade(w), retire_stall);
            pending.push(entry.done.clone());
        }
    }
    pending
}

struct RetireOnDrop<'a, H: KvEventHost> {
    collector: &'a KvEventCollector<H>,
    runtime: Option<Handle>,
    worker: Option<&'a Arc<dyn Worker>>,
    tracked_add: Option<&'a Arc<dyn Worker>>,
    generation: u64,
    left_slot: bool,
    pending_state: Option<Arc<AtomicU8>>,
}

impl<'a, H: KvEventHost> RetireOnDrop<'a, H> {
    fn track_add(mut self, worker: &'a Arc<dyn Worker>) -> Self {
        self.generation = self.collector.worker_generations.lock().enter_add(worker);
        self.tracked_add = Some(worker);
        self
    }

    fn sync(&mut self, worker: &Arc<dyn Worker>) {
        let generation = self.collector.worker_generations.lock().generation(worker);
        if self.generation != generation {
            self.generation = generation;
            self.left_slot = false;
        }
    }

    fn advance(&mut self, worker: &Arc<dyn Worker>, left_slot: bool) {
        self.generation = self.collector.worker_generations.lock().advance(worker);
        self.left_slot = left_slot;
    }

    fn set_pending_state(&mut self, state: Arc<AtomicU8>) {
        if let Some(old) = self.pending_state.replace(state) {
            let _ = old.compare_exchange(
                PENDING_LOADS_WAITING,
                PENDING_LOADS_CANCELED,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }

    fn take_if_promoted(&mut self) -> bool {
        let Some(state) = self.pending_state.as_ref() else {
            return false;
        };
        if state.load(Ordering::Acquire) == PENDING_LOADS_PROMOTED {
            self.pending_state = None;
            self.worker = None;
            self.tracked_add = None;
            return true;
        }
        false
    }

    fn cancel_pending(&mut self) -> bool {
        let Some(state) = self.pending_state.take() else {
            return false;
        };
        match state.compare_exchange(
            PENDING_LOADS_WAITING,
            PENDING_LOADS_CANCELED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => false,
            Err(PENDING_LOADS_PROMOTED) => {
                self.worker = None;
                self.tracked_add = None;
                true
            }
            Err(_) => false,
        }
    }

    fn finish(&mut self) {
        if self.cancel_pending() {
            return;
        }
        self.worker = None;
        if let Some(worker) = self.tracked_add.take() {
            let _ = self
                .collector
                .worker_generations
                .lock()
                .exit_add(worker, None);
        }
    }
}

impl<H: KvEventHost> Drop for RetireOnDrop<'_, H> {
    fn drop(&mut self) {
        if self.cancel_pending() {
            return;
        }
        let (tracked, gs) = (self.tracked_add.take(), &self.collector.worker_generations);
        let left_gen = self.left_slot.then_some(self.generation);
        let exit = tracked.map_or_else(ExitAdd::default, |w| gs.lock().exit_add(w, left_gen));
        if let Some(worker) = self.worker.take() {
            let (rt, w) = (self.runtime.as_ref(), std::slice::from_ref(worker));
            if let Some(generation) = exit.retire_stall {
                self.generation = generation;
            }
            let (generation, mode) = match exit.forget_pushed {
                Some(gen) if gen != self.generation => (
                    gen,
                    RetireMode::PushOnly {
                        clear_pushed: false,
                    },
                ),
                _ => (
                    self.generation,
                    RetireMode::Full {
                        clear_pushed: exit.remaining == 0 || self.left_slot,
                    },
                ),
            };
            self.collector
                .retire_if_unjoined_or_defer(rt, w, Some(&[generation]), mode);
        } else if let Some(worker) = tracked {
            if self.left_slot || (exit.remaining == 0 && exit.forget_pushed.is_some()) {
                let generation = if exit.remaining == 0 {
                    exit.forget_pushed.unwrap_or(self.generation)
                } else {
                    self.generation
                };
                let (rt, w) = (self.runtime.as_ref(), std::slice::from_ref(worker));
                self.collector.retire_if_unjoined_or_defer(
                    rt,
                    w,
                    Some(&[generation]),
                    RetireMode::PushOnly {
                        clear_pushed: self.left_slot,
                    },
                );
            }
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
        Self {
            host,
            worker_handles: Arc::new(Mutex::new(Slots::default())),
            load_sink: Arc::new(OnceLock::new()),
            worker_registry: Arc::new(OnceLock::new()),
            stopped: Arc::default(),
            avail_lock: Arc::default(),
            worker_generations: Arc::default(),
            has_waiting: Arc::default(),
            freed_places: broadcast::channel(FREED_PLACES_KEPT).0,
            runtime,
            #[cfg(test)]
            after_done_open: parking_lot::Mutex::new(None),
            #[cfg(test)]
            before_roster_count: parking_lot::Mutex::new(None),
            #[cfg(test)]
            after_add_unlock: parking_lot::Mutex::new(None),
            #[cfg(test)]
            deferred_retires: Arc::new(watch::channel(0usize).0),
        }
    }

    fn arm_retire<'a>(&'a self, worker: Option<&'a Arc<dyn Worker>>) -> RetireOnDrop<'a, H> {
        let runtime = Handle::try_current().ok();
        if let Some(handle) = &runtime {
            let _ = self.runtime.set(handle.clone());
        }
        let generation = worker.map_or(0, |w| self.worker_generations.lock().generation(w));
        RetireOnDrop {
            collector: self,
            runtime: runtime.or_else(|| self.runtime.get().cloned()),
            worker,
            tracked_add: None,
            generation,
            left_slot: false,
            pending_state: None,
        }
    }

    fn retire_if_unjoined_or_defer(
        &self,
        runtime: Option<&Handle>,
        workers: &[Arc<dyn Worker>],
        expected: Option<&[u64]>,
        mode: RetireMode,
    ) {
        if workers.is_empty() {
            return;
        }
        if let Ok(mut handles) = self.worker_handles.try_lock() {
            let guard = Some((&*self.worker_generations, expected, mode));
            retire_if_unjoined(&mut handles, &self.worker_registry, guard, workers);
        } else if let Some(handle) = Handle::try_current()
            .ok()
            .or_else(|| runtime.or_else(|| self.runtime.get()).cloned())
        {
            let snapshot = expected.map_or_else(
                || self.worker_generations.lock().snapshot(workers),
                <[u64]>::to_vec,
            );
            let (slots, registry, gens, workers) = (
                Arc::clone(&self.worker_handles),
                Arc::clone(&self.worker_registry),
                Arc::clone(&self.worker_generations),
                workers.to_vec(),
            );
            #[cfg(test)]
            let done = Arc::clone(&self.deferred_retires);
            handle.spawn(async move {
                let mut handles = slots.lock().await;
                let guard = Some((&*gens, Some(snapshot.as_slice()), mode));
                retire_if_unjoined(&mut handles, &registry, guard, &workers);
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
            gens: &self.worker_generations,
            freed_places: &self.freed_places,
            stopped: &self.stopped,
            avail_lock: &self.avail_lock,
            has_waiting: &self.has_waiting,
        }
    }

    #[cfg(test)]
    fn slot_key(worker: &Arc<dyn Worker>) -> &str {
        slot_key(worker)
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
    /// the stream reach the load sink. A second call for the same object and
    /// kind is a no-op; another kind or another object under an active URL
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
        let url = worker.url().to_string();
        let model_id = Self::normalize_model_id(worker.model_id());

        // Direct ZMQ supplies load records only.
        if *worker.connection_mode() == ConnectionMode::Http
            || (*worker.connection_mode() == ConnectionMode::Zmq
                && kind == SubscriptionKind::Events)
        {
            debug!(worker_url = %Endpoint::redacted_str(&url), mode = %worker.connection_mode(), "non-gRPC worker, skipping KV event subscription");
            return;
        }

        let mut retire_on_drop = self
            .arm_retire(retire_on_drop.then_some(worker))
            .track_add(worker);
        loop {
            let mut handles = self.worker_handles.lock().await;
            if retire_on_drop.take_if_promoted() {
                return;
            }
            // Under the slot lock, on every turn: a stopped collector starts
            // nothing, so no task begins behind the stop that would have
            // ended it.
            if self.stopped.load(Ordering::Relaxed) {
                debug!(worker_url = %Endpoint::redacted_str(&url), "no KV event stream from a stopped collector");
                retire_on_drop.finish();
                retire_if_unjoined(
                    &mut handles,
                    &self.worker_registry,
                    None,
                    std::slice::from_ref(worker),
                );
                return;
            }
            if !Self::still_held(&self.start(), worker) {
                debug!(worker_url = %Endpoint::redacted_str(&url), "no KV event stream for a worker the registry no longer holds");
                retire_on_drop.finish();
                return;
            }
            let filed = handles.key_of(&url).map(str::to_owned);
            let again = filed
                .as_deref()
                .is_some_and(|k| handles.holds_kind(k, worker, kind));
            let (slot_key, rank) = (slot_key(worker), worker.dp_rank());
            let swap = !again
                && kind == SubscriptionKind::Events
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
            let skip_delivery_only = swap
                || (again
                    && filed
                        .as_deref()
                        .is_some_and(|k| matches!(handles.get(k), Some(Slot::Active(_)))));
            if let Some(mut done) = Self::claim_leaving(&mut handles, worker, skip_delivery_only) {
                retire_on_drop.sync(worker);
                let keep_stream = match leaving_defer_state(&handles, slot_key, &url) {
                    LeavingState::ActiveStream(stream_id) => Some(stream_id),
                    LeavingState::None | LeavingState::Unrelated => None,
                };
                Self::flush_worker_deferred_pushed(
                    &mut handles,
                    &self.worker_generations,
                    worker,
                    keep_stream,
                );
                drop(handles);
                let _ = done.changed().await;
                continue;
            }
            // Another object took the URL or this object switched stream kind; leave and rejoin.
            if let Some(old) = filed.as_ref().filter(|_| !again && !swap) {
                let _ = retire_on_drop.cancel_pending();
                let same = handles.holds(old, worker);
                retire_on_drop.advance(worker, true);
                let left = handles.leave(old, &url).map(|m| (url.as_str(), m));
                if let Some((_, m)) = left.as_ref().filter(|_| !same) {
                    self.worker_generations.lock().remove(&url, &m.worker);
                }
                let left = Self::settle(&mut handles, &self.start(), old, left, None);
                if old == slot_key && kind == SubscriptionKind::Loads {
                    if let Some(Slot::Removing(res)) = handles.get_mut(old) {
                        Self::register_pending_loads(res, worker, &model_id, &mut retire_on_drop);
                    }
                }
                drop(handles);
                if same {
                    info!(worker_url = %Endpoint::redacted_str(&url), ?kind, "Restarting KV event subscription for a worker switching stream kind");
                } else {
                    info!(worker_url = %Endpoint::redacted_str(&url), "Restarting KV event subscription for a re-registered worker");
                }
                self.finish_removal(old, left).await;
                if retire_on_drop.take_if_promoted() {
                    return;
                }
                continue;
            }
            let key = filed.unwrap_or_else(|| slot_key.to_string());
            let (roster, join_result) = match handles.get_mut(&key) {
                Some(Slot::Active(_)) if again => {
                    debug!(worker_url = %Endpoint::redacted_str(&url), "KV event subscription already active, skipping");
                    retire_on_drop.finish();
                    return;
                }
                Some(Slot::Active(sub)) => match sub.roster.upgrade() {
                    Some(r) => (
                        Some((r, sub.id, sub.kind, sub.runtime.clone(), sub.streamless)),
                        None,
                    ),
                    None if sub.done.has_changed().is_ok() => {
                        #[cfg(test)]
                        if let Some(hook) = self.after_done_open.lock().take() {
                            hook();
                        }
                        let mut done = sub.done.clone();
                        Self::flush_worker_deferred_pushed(
                            &mut handles,
                            &self.worker_generations,
                            worker,
                            None,
                        );
                        drop(handles);
                        let _ = done.changed().await;
                        continue;
                    }
                    None => match (&mut sub.handle).now_or_never() {
                        Some(result) => (None, Some(result)),
                        None => {
                            Self::flush_worker_deferred_pushed(
                                &mut handles,
                                &self.worker_generations,
                                worker,
                                None,
                            );
                            drop(handles);
                            tokio::task::yield_now().await;
                            continue;
                        }
                    },
                },
                Some(Slot::Removing(held)) if held.done.has_changed().is_ok() => {
                    let mut done = held.done.clone();
                    if !again && kind == SubscriptionKind::Loads {
                        Self::register_pending_loads(held, worker, &model_id, &mut retire_on_drop);
                    }
                    // Demote this slot's reset to push-only while waiting: an unjoined drop
                    // requeues stall retirement, or terminal `retire_unstarted_stalls` does.
                    Self::take_forget(&mut handles, &key, worker);
                    retire_on_drop.sync(worker);
                    Self::flush_worker_deferred_pushed(
                        &mut handles,
                        &self.worker_generations,
                        worker,
                        None,
                    );
                    drop(handles);
                    let _ = done.changed().await;
                    if retire_on_drop.take_if_promoted() {
                        return;
                    }
                    continue;
                }
                Some(Slot::Removing(held)) => {
                    let id = held.id;
                    if !again && kind == SubscriptionKind::Loads {
                        Self::register_pending_loads(held, worker, &model_id, &mut retire_on_drop);
                    }
                    Self::take_forget(&mut handles, &key, worker);
                    retire_on_drop.sync(worker);
                    Self::flush_worker_deferred_pushed(
                        &mut handles,
                        &self.worker_generations,
                        worker,
                        None,
                    );
                    Self::lift_reservation(&mut handles, &self.start(), &key, id);
                    if retire_on_drop.cancel_pending() {
                        return;
                    }
                    continue;
                }
                None => (None, None),
            };
            let mut replaced = None;
            if !again {
                replaced = handles.join(&key, worker, model_id.clone(), kind);
                retire_on_drop.advance(worker, false);
                Self::cancel_forget(&mut handles, &url);
                // Ahead of the first record a running stream brings the worker.
                if self.load_sink.get().and_then(Weak::upgrade).is_some() {
                    worker.enable_load_timeline();
                }
            }
            retire_on_drop.finish();
            if let Some(old) = replaced {
                self.worker_generations.lock().remove(&url, &old.worker);
                Self::clear_flags(&handles, &self.avail_lock, &url, None, old.runtime.as_ref());
            }
            if let Some((roster, sub_id, active_kind, carrier_rt, streamless)) = roster {
                let updated = Self::roster(&handles, &self.start(), &key);
                if let Some(Slot::Active(sub)) = handles.get_mut(&key) {
                    sub.served
                        .extend(updated.all().iter().map(|w| w.url().to_owned()));
                }
                let prev = {
                    let _g = self.avail_lock.lock();
                    let prev = roster.swap(Arc::new(updated));
                    if kind == SubscriptionKind::Events && active_kind == SubscriptionKind::Events {
                        let rt = carrier_rt.as_ref().and_then(Weak::upgrade);
                        Self::init_events_member(&url, worker, Self::unavail(rt.as_deref()), !swap);
                    }
                    prev
                };
                let cur = roster.load();
                Self::drain_dropped_gates(
                    &mut handles,
                    &self.start(),
                    (&key, sub_id),
                    &prev,
                    &cur,
                    None,
                );
                let mut restart =
                    kind == SubscriptionKind::Events && active_kind == SubscriptionKind::Loads;
                if kind == SubscriptionKind::Events && active_kind == SubscriptionKind::Events {
                    self.has_waiting.store(true, Ordering::SeqCst);
                    let enroll = self.host.enroll_member_checked(&key, worker, &model_id);
                    restart = enroll == MemberEnroll::Resync;
                    handles.set_waiting(&key, &url, enroll == MemberEnroll::Full);
                    self.has_waiting
                        .store(handles.any_waiting(), Ordering::Release);
                }
                #[cfg(test)]
                if let Some(hook) = self.before_roster_count.lock().take() {
                    hook();
                }
                if !restart && Arc::strong_count(&roster) > 1 {
                    if streamless {
                        liveness::retire_engine_stall(worker, "load stream disabled");
                    }
                    return;
                }
                // Upgrade, resync, or lost reader: retire and reap off-path.
                drop(roster);
                if let Some(sub) = Self::begin_removal(&mut handles, &self.start(), &key) {
                    Self::reap_retired(&self.start(), key, sub);
                }
                return;
            }
            let settled = Self::settle(&mut handles, &self.start(), &key, None, None);
            drop(handles);
            #[cfg(test)]
            if let Some(hook) = self.after_add_unlock.lock().take() {
                hook();
            }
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
        forget: Option<Weak<dyn Worker>>,
    ) -> Settled {
        let left_ref = left.as_ref().map(|(u, m)| (*u, m));
        let settled = Self::settle_slot(handles, start, key, left_ref, forget.clone());
        let left_off_path = matches!(settled, Settled::Leaving(_))
            && !matches!(handles.get(key), Some(Slot::Removing(_)));
        if let Some(((url, _), w)) = left.as_ref().zip(forget).filter(|_| !left_off_path) {
            if matches!(handles.get(key), Some(Slot::Removing(_))) {
                record_forget(handles, key, url, w, true);
            } else {
                let mut queued = false;
                if let Some(list) = handles.leaving.get_mut(*url) {
                    list.retain(|e| e.done.has_changed().is_ok());
                    for entry in list.iter_mut() {
                        push_forget(&mut entry.forget_loads, w.clone(), true);
                        queued = true;
                    }
                    if list.is_empty() {
                        handles.leaving.remove(*url);
                    }
                }
                if !queued {
                    Self::forget_loads_if_unfiled(
                        handles,
                        start.registry,
                        start.gens,
                        url,
                        &w,
                        true,
                        None,
                    );
                }
            }
        }
        if let Some((url, m)) =
            left.filter(|(_, m)| m.kind == SubscriptionKind::Events && !left_off_path)
        {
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
        forget: Option<Weak<dyn Worker>>,
    ) -> Settled {
        match handles.get(key) {
            Some(Slot::Active(sub)) => {
                let held = |w: &Arc<dyn Worker>| Self::still_held(start, w);
                let (roster, sub_id, kind, sub_url) = (
                    sub.roster.upgrade(),
                    sub.id,
                    sub.kind,
                    sub.worker_url.clone(),
                );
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
                        let drained = m.delivery.close();
                        if let Some(rt) = writer.as_ref().and_then(|w| w.runtime_state()) {
                            rt.demote_load_record_stream(sub_id);
                        }
                        let updated = Self::roster(handles, start, key);
                        let prev = {
                            let _g = start.avail_lock.lock();
                            roster.swap(Arc::new(updated))
                        };
                        let cur = roster.load();
                        Self::drain_dropped_gates(
                            handles,
                            start,
                            (key, sub_id),
                            &prev,
                            &cur,
                            Some(url),
                        );
                        if m.kind == SubscriptionKind::Events || drained.is_some() {
                            let events = (m.kind == SubscriptionKind::Events).then_some(m);
                            return Self::leave_one(
                                handles,
                                start,
                                (key, sub_id, url),
                                events,
                                writer,
                                forget,
                                drained,
                            );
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

    fn register_pending_loads(
        res: &mut Reservation,
        worker: &Arc<dyn Worker>,
        model_id: &str,
        retire_on_drop: &mut RetireOnDrop<'_, H>,
    ) {
        if !res.pending_loads.is_empty() {
            let mut seen_canceled = HashSet::new();
            res.pending_loads.retain_mut(|p| {
                if p.worker.strong_count() == 0 {
                    return false;
                }
                if p.state.load(Ordering::Acquire) == PENDING_LOADS_WAITING {
                    return true;
                }
                let addr = WorkerGenerations::addr(p.worker.as_ptr());
                if seen_canceled.insert(addr) {
                    p.model_id = String::new();
                    true
                } else {
                    false
                }
            });
        }
        if retire_on_drop.pending_state.as_ref().is_some_and(|cur| {
            cur.load(Ordering::Acquire) == PENDING_LOADS_WAITING
                && res.pending_loads.iter().any(|p| Arc::ptr_eq(&p.state, cur))
        }) {
            return;
        }
        let state = Arc::new(AtomicU8::new(PENDING_LOADS_WAITING));
        res.pending_loads.push(PendingLoads {
            worker: Arc::downgrade(worker),
            model_id: model_id.to_owned(),
            state: Arc::clone(&state),
        });
        retire_on_drop.set_pending_state(state);
    }

    fn claim_leaving(
        handles: &mut Slots<Slot>,
        worker: &Arc<dyn Worker>,
        skip_delivery_only: bool,
    ) -> Option<watch::Receiver<()>> {
        let url = worker.url();
        let list = handles.leaving.get_mut(url)?;
        list.retain(|e| e.done.has_changed().is_ok());
        if list.is_empty() {
            handles.leaving.remove(url);
            return None;
        }
        let mut wait = None;
        for entry in list.iter_mut() {
            if skip_delivery_only && entry.delivery_only {
                continue;
            }
            if wait.is_none() {
                wait = Some(entry.done.clone());
            }
            if !entry.forget_loads.is_empty() {
                for (_, retire_stall) in &mut entry.forget_loads {
                    *retire_stall = false;
                }
                push_forget(&mut entry.forget_loads, Arc::downgrade(worker), false);
            }
        }
        wait
    }

    fn drain_dropped_gates(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        slot: (&str, u64),
        prev: &EngineRoster,
        cur: &EngineRoster,
        skip_url: Option<&str>,
    ) {
        for (w, gate) in prev.gates() {
            let url = w.url();
            if skip_url == Some(url) || cur.contains_gate(gate) {
                continue;
            }
            if let Some(drained) = gate.close() {
                if !cur.contains_url(url) {
                    if let Some(rt) = w.runtime_state() {
                        rt.demote_load_record_stream(slot.1);
                    }
                }
                Self::leave_one(
                    handles,
                    start,
                    (slot.0, slot.1, url),
                    None,
                    Some(Arc::clone(w)),
                    None,
                    Some(drained),
                );
            }
        }
    }

    fn leave_one(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        target_slot: (&str, u64, &str),
        events: Option<&Member>,
        writer: Option<Arc<dyn Worker>>,
        forget: Option<Weak<dyn Worker>>,
        drained: Option<watch::Receiver<()>>,
    ) -> Settled {
        let (done_tx, done_rx) = watch::channel(());
        let id = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let (slot_key, stream_id, target) = (
            target_slot.0.to_owned(),
            target_slot.1,
            target_slot.2.to_owned(),
        );
        let ev = events.map(|m| {
            (
                Arc::<str>::from(m.model_id.as_str()),
                m.unavailable.clone(),
                m.runtime.clone(),
            )
        });
        handles
            .leaving
            .entry(target.clone())
            .or_default()
            .push(Leaving {
                id,
                slot_key: slot_key.clone(),
                stream_id,
                done: done_rx.clone(),
                forget_loads: forget.into_iter().map(|w| (w, true)).collect(),
                delivery_only: ev.is_none(),
            });
        let (slots, host) = (Arc::downgrade(start.slots), Arc::clone(start.host));
        let (freed, avail) = (start.freed_places.clone(), Arc::clone(start.avail_lock));
        let (registry, gens) = (Arc::clone(start.registry), Arc::clone(start.gens));
        #[expect(clippy::disallowed_methods, reason = "off-path member cleanup")]
        tokio::spawn(async move {
            let _done = done_tx;
            let _writer = writer;
            if let Some((model, _, _)) = &ev {
                let (bg, engine) = (target.clone(), slot_key.clone());
                let rm = move || host.remove_member_count(&engine, &bg);
                for _ in 0..Rounds::run_sink_removal(&target, rm).await {
                    let _ = freed.send((Arc::clone(model), Arc::default()));
                }
            }
            if let Some(mut drained) = drained {
                let _ = drained.changed().await;
            }
            if let Some(slots) = slots.upgrade() {
                let mut guard = slots.lock().await;
                let forgets = take_leaving(&mut guard, &target, id);
                if let Some((_, gauge, runtime)) = &ev {
                    Self::clear_flags(&guard, &avail, &target, gauge.as_ref(), runtime.as_ref());
                }
                let defer = Some(DeferPushed::SameStream(slot_key.as_str(), stream_id));
                for (w, retire_stall) in &forgets {
                    Self::forget_loads_if_unfiled(
                        &mut guard,
                        &registry,
                        &gens,
                        &target,
                        w,
                        *retire_stall,
                        defer,
                    );
                }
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
            let m = handles.member(key, w.url());
            let g = m.and_then(|m| m.unavailable.clone());
            let d = m.map_or_else(Arc::default, |m| Arc::clone(&m.delivery));
            (w, g, d)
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
        let gens = Arc::clone(start.gens);
        let (freed_places, stopped) = (start.freed_places.clone(), Arc::clone(start.stopped));
        let (avail_lock, has_waiting) =
            (Arc::clone(start.avail_lock), Arc::clone(start.has_waiting));
        let initial = Self::roster(handles, start, key);
        let mut served: HashSet<_> = initial.all().iter().map(|w| w.url().to_owned()).collect();
        served.insert(url.clone());
        let roster = Arc::new(ArcSwap::from_pointee(initial));
        let reached = Arc::downgrade(&roster);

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
            let (task_sinks, task_reg, task_gens) = (&sinks, &registry, &gens);
            let (task_freed, task_stopped, task_waiting) = (&freed_places, &stopped, &has_waiting);
            let (skipped, mut shutdown_rx) = (AtomicBool::new(false), shutdown_rx);
            let task_skipped = &skipped;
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
                        id,
                        Arc::clone(&worker),
                        worker_url.clone(),
                        Arc::clone(&roster),
                        feed.take(),
                        loop_model_id.clone(),
                        &mut shutdown_rx,
                        load_sink.clone(),
                        Some(task_reg.as_ref()),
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
                                        liveness::retire_stream_stalls(roster.load().all());
                                        let pending = Self::take_stream_deferred_pushed(
                                            task_gens, id, &s.served,
                                        );
                                        Self::flush_pending_pushed(
                                            &mut h, task_reg, task_gens, pending,
                                        );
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
                                    gens: task_gens,
                                    freed_places: task_freed,
                                    stopped: task_stopped,
                                    avail_lock: task_avail,
                                    has_waiting: task_waiting,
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
                let start = Start {
                    slots: &slots,
                    host: &host,
                    load_sink: &sinks,
                    registry: &registry,
                    gens: &gens,
                    freed_places: &freed_places,
                    stopped: &stopped,
                    avail_lock: &avail_lock,
                    has_waiting: &has_waiting,
                };
                let refused = skipped.into_inner().then(|| writer.url());
                Self::lift_turn(&start, key, id, panicked, refused).await;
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
                served,
                roster: reached,
                runtime,
                shutdown_tx,
                done,
                join_error,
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
        refused: Option<&str>,
    ) {
        let mut handles = start.slots.lock().await;
        match handles.get_mut(key) {
            Some(Slot::Active(sub)) if sub.id == id => {
                sub.ended = true;
                let pending = Self::take_stream_deferred_pushed(start.gens, id, &sub.served);
                Self::flush_pending_pushed(&mut handles, start.registry, start.gens, pending);
                let before = Self::roster(&handles, start, key);
                if let Some(c) = refused {
                    handles.refuse(key, c);
                    start
                        .has_waiting
                        .store(handles.any_waiting(), Ordering::Release);
                }
                let wants = handles.wants(key, &|w| Self::still_held(start, w));
                if let Some(c) = refused.filter(|_| wants.is_some()) {
                    if let Some(w) = before.all().iter().find(|w| w.url() == c) {
                        liveness::retire_stream_stalls(std::slice::from_ref(w));
                    }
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
            _ => {}
        }
    }

    fn reap_retired(start: &Start<'_, H>, key: String, sub: WorkerSubscription) {
        let _ = sub.shutdown_tx.send(());
        let (slots, host) = (Arc::downgrade(start.slots), Arc::clone(start.host));
        let (sinks, registry) = (Arc::clone(start.load_sink), Arc::clone(start.registry));
        let gens = Arc::clone(start.gens);
        let (freed_places, stopped) = (start.freed_places.clone(), Arc::clone(start.stopped));
        let (avail_lock, has_waiting) =
            (Arc::clone(start.avail_lock), Arc::clone(start.has_waiting));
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
                    gens: &gens,
                    freed_places: &freed_places,
                    stopped: &stopped,
                    avail_lock: &avail_lock,
                    has_waiting: &has_waiting,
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
        let mut unpromoted = Vec::new();
        if !held.pending_loads.is_empty() {
            type PendingGroup = (Arc<dyn Worker>, String, Vec<Arc<AtomicU8>>);
            let mut by_worker: Vec<PendingGroup> = Vec::new();
            let mut dead: Vec<Arc<dyn Worker>> = Vec::new();
            let push_unique = |list: &mut Vec<Arc<dyn Worker>>, w: Arc<dyn Worker>| {
                if !list
                    .iter()
                    .any(|u| std::ptr::addr_eq(Arc::as_ptr(u), Arc::as_ptr(&w)))
                {
                    list.push(w);
                }
            };
            for p in held.pending_loads {
                let Some(w) = p.worker.upgrade() else {
                    continue;
                };
                if p.state.load(Ordering::Acquire) != PENDING_LOADS_WAITING {
                    push_unique(&mut dead, w);
                    continue;
                }
                if let Some((_, model, tokens)) = by_worker
                    .iter_mut()
                    .find(|(e, _, _)| std::ptr::addr_eq(Arc::as_ptr(e), Arc::as_ptr(&w)))
                {
                    *model = p.model_id;
                    tokens.push(p.state);
                } else {
                    by_worker.push((w, p.model_id, vec![p.state]));
                }
            }
            if start.stopped.load(Ordering::Relaxed) {
                for (w, _, _) in by_worker {
                    push_unique(&mut unpromoted, w);
                }
            } else {
                let mut live = Vec::new();
                for (w, model_id, tokens) in by_worker {
                    if Self::still_held(start, &w) && handles.key_of(w.url()).is_none() {
                        live.push((w, model_id, tokens));
                    } else {
                        push_unique(&mut unpromoted, w);
                    }
                }
                let has_sibling = handles
                    .wants(key, &|w| Self::still_held(start, w))
                    .is_some();
                let multi_url = live.first().is_some_and(|(first, ..)| {
                    live[1..].iter().any(|(w, ..)| w.url() != first.url())
                });
                if has_sibling || multi_url {
                    let claim = |s: &&Arc<AtomicU8>| {
                        s.compare_exchange(
                            PENDING_LOADS_WAITING,
                            PENDING_LOADS_PROMOTED,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    };
                    for (w, model_id, tokens) in live {
                        let promoted = tokens.iter().filter(claim).count();
                        if promoted == 0 {
                            push_unique(&mut unpromoted, w);
                            continue;
                        }
                        if let Some(old) = handles.join(key, &w, model_id, SubscriptionKind::Loads)
                        {
                            start.gens.lock().remove(w.url(), &old.worker);
                            Self::clear_flags(
                                handles,
                                start.avail_lock,
                                w.url(),
                                None,
                                old.runtime.as_ref(),
                            );
                        }
                        {
                            let mut gs = start.gens.lock();
                            gs.advance(&w);
                            for _ in 0..promoted {
                                let _ = gs.exit_add(&w, None);
                            }
                        }
                        Self::cancel_forget(handles, w.url());
                        if start.load_sink.get().and_then(Weak::upgrade).is_some() {
                            w.enable_load_timeline();
                        }
                    }
                } else {
                    for (w, _, _) in live {
                        push_unique(&mut unpromoted, w);
                    }
                }
            }
            for w in dead {
                push_unique(&mut unpromoted, w);
            }
        }
        Self::subscription_gone(
            handles,
            start,
            key,
            &held.worker_url,
            &held.model_id,
            held.kind,
            held.runtime.as_ref(),
        );
        for (url, m) in held.departing {
            let (gauge, rt) = (m.unavailable.as_ref(), m.runtime.as_ref());
            Self::clear_flags(handles, start.avail_lock, &url, gauge, rt);
        }
        for (url, w, retire_stall) in held.forget_loads {
            unindex_forget(handles, &url, key);
            Self::forget_loads_if_unfiled(
                handles,
                start.registry,
                start.gens,
                &url,
                &w,
                retire_stall,
                Some(DeferPushed::AfterLift),
            );
        }
        for w in unpromoted {
            let weak = Arc::downgrade(&w);
            Self::forget_loads_if_unfiled(
                handles,
                start.registry,
                start.gens,
                w.url(),
                &weak,
                false,
                Some(DeferPushed::AfterLift),
            );
        }
    }

    /// A subscription's task has ended and its slot is free: lower the
    /// worker's gauge, clear its runtime subscription flags, and tell the host
    /// when the model's last events subscription went with it. The caller
    /// holds the slot lock.
    fn subscription_gone(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        key: &str,
        worker_url: &str,
        model_id: &str,
        kind: SubscriptionKind,
        runtime: Option<&Weak<WorkerRuntime>>,
    ) {
        // A backend without KV events is no longer a blind spot once its
        // worker has left: lowered here, under the slot lock and only by
        // whoever freed this subscription's slot, so a re-add of the URL
        // that follows the removal cannot see its fresh gauge reset by a
        // stale caller, and a caller that dropped `on_worker_removed` early
        // does not leave it raised.
        if kind == SubscriptionKind::Events || key == worker_url {
            let gauge = Metrics::kv_events_unavailable_gauge(worker_url);
            Self::clear_flags(handles, start.avail_lock, worker_url, Some(&gauge), runtime);
        }
        Self::spawn_slot_task(handles, start, key);
        // Runs under the slot lock, which `on_worker_added` holds from its `enroll` to its insert:
        // a racing add is either counted below or enrolls after the host hears the model left.
        if kind != SubscriptionKind::Events {
            return;
        }
        // A reservation counts until it is lifted: its task may still feed the sink.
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
            let held = self.held_under(worker_url);
            self.worker_generations
                .lock()
                .remove_url(worker_url, held.as_ref());
            let Some(key) = handles.key_of(worker_url).map(str::to_owned) else {
                return;
            };
            if held.is_some_and(|held| handles.holds(&key, &held)) {
                debug!(worker_url = %Endpoint::redacted_str(worker_url), "KV event stream left to the worker the registry holds under the URL");
                return;
            }
            let left = handles.leave(&key, worker_url).map(|m| (worker_url, m));
            let settled = Self::settle(&mut handles, &self.start(), &key, left, None);
            (key, settled)
        };
        self.finish_removal(&key, settled).await;
    }

    /// Ends the stream a former worker object has under the URL of `worker`, which streams nothing.
    /// Also waits for every still-draining stream that served the URL; a dropped call leaves the
    /// reset of `worker`'s pushed-load and engine-stall flags to those streams' exits.
    pub async fn on_worker_added_without_stream(&self, worker: &Arc<dyn Worker>) {
        let url = worker.url();
        let mut retire_on_drop = self.arm_retire(Some(worker));
        let (key, settled, pending) = {
            let mut handles = self.worker_handles.lock().await;
            retire_on_drop.worker = None;
            if !Self::still_held(&self.start(), worker) {
                debug!(worker_url = %Endpoint::redacted_str(url), "no KV event stream to end for a worker the registry no longer holds");
                return;
            }
            let filed = handles.key_of(url).map(str::to_owned);
            let Some(key) = filed else {
                let pending = queue_forget(&mut handles, worker, true);
                let _ = worker.runtime_state().inspect(|s| s.forget_load_records());
                liveness::retire_engine_stall(worker, "load stream disabled");
                drop(handles);
                Self::wait_all(pending).await;
                return;
            };
            if handles.holds(&key, worker) {
                return;
            }
            let left = handles.leave(&key, url).map(|m| (url, m));
            if let Some((_, m)) = &left {
                self.worker_generations.lock().remove(url, &m.worker);
            }
            let w = Some(Arc::downgrade(worker));
            let settled = Self::settle(&mut handles, &self.start(), &key, left, w);
            let pending = queue_forget(&mut handles, worker, true);
            liveness::retire_engine_stall(worker, "load stream disabled");
            (key, settled, pending)
        };
        if matches!(settled, Settled::Stop(_)) {
            info!(worker_url = %Endpoint::redacted_str(url), "Ending the KV event subscription of a replaced worker: its successor streams nothing");
        }
        self.finish_removal(&key, settled).await;
        Self::wait_all(pending).await;
    }

    async fn wait_all(pending: Vec<watch::Receiver<()>>) {
        for mut done in pending {
            let _ = done.changed().await;
        }
    }

    fn take_forget(handles: &mut Slots<Slot>, key: &str, worker: &Arc<dyn Worker>) {
        let url = worker.url();
        let mut had = false;
        if let Some(Slot::Removing(res)) = handles.get_mut(key) {
            for (u, _, retire_stall) in &mut res.forget_loads {
                if u == url {
                    *retire_stall = false;
                    had = true;
                }
            }
        }
        if had {
            record_forget(handles, key, url, Arc::downgrade(worker), false);
        }
    }

    fn cancel_forget(handles: &mut Slots<Slot>, url: &str) {
        for key in handles.forget_slots.remove(url).into_iter().flatten() {
            if let Some(Slot::Removing(res)) = handles.get_mut(&key) {
                res.forget_loads.retain(|(u, _, _)| u != url);
            }
        }
        if let Some(list) = handles.leaving.get_mut(url) {
            for entry in list {
                entry.forget_loads.clear();
            }
        }
    }

    /// Ends an active subscription held by `worker` while it remains registered. Also waits for
    /// every still-draining stream that served the URL; a dropped call leaves the reset of
    /// `worker`'s pushed-load and engine-stall flags to those streams' exits.
    pub async fn stop_worker_stream(&self, worker: &Arc<dyn Worker>) {
        let url = worker.url();
        let (key, settled, pending) = {
            let mut handles = self.worker_handles.lock().await;
            let Some(key) = handles.key_of(url).filter(|k| handles.holds(k, worker)) else {
                return;
            };
            let key = key.to_owned();
            self.worker_generations.lock().advance(worker);
            let left = handles.leave(&key, url).map(|m| (url, m));
            let w = Some(Arc::downgrade(worker));
            let settled = Self::settle(&mut handles, &self.start(), &key, left, w);
            // Restore resets a rejoin's `cancel_forget` removed from older draining slots.
            let pending = queue_forget(&mut handles, worker, true);
            (key, settled, pending)
        };
        if matches!(settled, Settled::Stop(_)) {
            info!(worker_url = %Endpoint::redacted_str(url), "Ending the KV event subscription of a worker whose stream was turned off");
        }
        self.finish_removal(&key, settled).await;
        Self::wait_all(pending).await;
    }

    fn forget_loads_if_unfiled(
        handles: &mut Slots<Slot>,
        registry: &OnceLock<Weak<dyn WorkerLookup>>,
        gens: &parking_lot::Mutex<WorkerGenerations>,
        url: &str,
        worker: &Weak<dyn Worker>,
        retire_stall: bool,
        defer: Option<DeferPushed<'_>>,
    ) {
        let Some(w) = worker.upgrade() else {
            return;
        };
        if handles.key_of(url).is_some_and(|k| handles.holds(k, &w)) || roster_covers(handles, url)
        {
            return;
        }
        let same = |h: Arc<dyn Worker>| std::ptr::addr_eq(Arc::as_ptr(&h), Arc::as_ptr(&w));
        let held = |r: &Weak<dyn WorkerLookup>| r.upgrade().and_then(|r| r.get_by_url(url));
        if registry.get().is_none_or(|r| held(r).is_some_and(same)) {
            if retire_stall {
                let _ = w.runtime_state().inspect(|s| s.forget_load_records());
                if !gens.lock().defer_stall_retire(&w) {
                    liveness::retire_engine_stall(&w, "load stream disabled");
                }
            } else {
                let defer_state = match defer {
                    Some(DeferPushed::SameStream(key, stream_id)) => matches!(
                        handles.get(key),
                        Some(Slot::Active(sub))
                            if sub.id == stream_id
                                && !sub.ended
                                && !sub.streamless
                                && sub.roster.strong_count() > 0
                    )
                    .then_some(PendingForget::while_stream(stream_id)),
                    Some(DeferPushed::AfterLift) => {
                        let slot_key = slot_key(&w);
                        if matches!(handles.get(slot_key), Some(Slot::Removing(_))) {
                            None
                        } else {
                            match leaving_defer_state(handles, slot_key, url) {
                                LeavingState::None => Some(PendingForget::AT_EXIT),
                                LeavingState::ActiveStream(stream_id) => {
                                    Some(PendingForget::while_stream(stream_id))
                                }
                                LeavingState::Unrelated => None,
                            }
                        }
                    }
                    None => None,
                };
                if let Some(pending) =
                    defer_state.filter(|&p| gens.lock().defer_forget_pushed(&w, p))
                {
                    if let Some(stream_id) = pending.while_stream {
                        let _ = w
                            .runtime_state()
                            .inspect(|s| s.forget_load_records_unless_stream(stream_id));
                    }
                } else {
                    let _ = w.runtime_state().inspect(|s| s.forget_load_records());
                    let _ = queue_forget(handles, &w, false);
                }
            }
        }
    }

    fn flush_worker_deferred_pushed(
        handles: &mut Slots<Slot>,
        gens: &parking_lot::Mutex<WorkerGenerations>,
        worker: &Arc<dyn Worker>,
        keep_stream: Option<u64>,
    ) {
        if gens.lock().take_deferred_pushed(worker, keep_stream)
            && !roster_covers(handles, worker.url())
        {
            let _ = worker.runtime_state().inspect(|s| match keep_stream {
                Some(stream_id) => s.forget_load_records_unless_stream(stream_id),
                None => s.forget_load_records(),
            });
            let _ = queue_forget(handles, worker, false);
        }
    }

    fn take_stream_deferred_pushed(
        gens: &parking_lot::Mutex<WorkerGenerations>,
        stream_id: u64,
        served: &HashSet<String>,
    ) -> Vec<Arc<dyn Worker>> {
        let mut gs = gens.lock();
        served
            .iter()
            .flat_map(|url| gs.take_deferred_pushed_for_stream(url, stream_id))
            .collect()
    }

    fn flush_pending_pushed(
        handles: &mut Slots<Slot>,
        registry: &OnceLock<Weak<dyn WorkerLookup>>,
        gens: &parking_lot::Mutex<WorkerGenerations>,
        pending: Vec<Arc<dyn Worker>>,
    ) {
        for w in pending {
            let weak = Arc::downgrade(&w);
            Self::forget_loads_if_unfiled(handles, registry, gens, w.url(), &weak, false, None);
        }
    }

    /// Restarts an active `kind` subscription held by `worker`, or starts one if none runs.
    /// Same-kind restarts keep `worker` in its slot while replacing the task, so a dropped call
    /// still starts the replacement and an intervening [`Self::stop_worker_stream`] prevents it.
    /// Absent or kind-switching calls delegate to [`Self::on_worker_added`] (separate lock turns;
    /// do not overlap lifecycle calls for the same worker).
    pub async fn restart_worker_stream(&self, worker: &Arc<dyn Worker>, kind: SubscriptionKind) {
        let url = worker.url();
        let (key, settled) = {
            let mut handles = self.worker_handles.lock().await;
            let start = self.start();
            if self.stopped.load(Ordering::Relaxed) || !Self::still_held(&start, worker) {
                return;
            }
            let Some(key) = handles
                .key_of(url)
                .filter(|k| handles.holds_kind(k, worker, kind))
            else {
                drop(handles);
                self.on_worker_added(worker, kind).await;
                return;
            };
            let key = key.to_owned();
            handles.clear_refused(&key, url);
            self.worker_generations.lock().advance(worker);
            let settled = Self::settle(&mut handles, &start, &key, None, None);
            (key, settled)
        };
        if let Settled::Stop(sub) = &settled {
            if sub.kind == SubscriptionKind::Events {
                info!(worker_url = %Endpoint::redacted_str(url), "Restarting KV event subscription for a fresh snapshot");
            } else {
                info!(worker_url = %Endpoint::redacted_str(url), kind = ?sub.kind, "Restarting KV event subscription");
            }
        }
        self.finish_removal(&key, settled).await;
    }

    /// Retire inherited engine-reported stalls for registered workers that have not joined a
    /// stream slot, deferring under the slot lock if it is contended. One not covered by a live
    /// roster also loses its pushed-load mark, and each stream still draining that served its URL
    /// clears both again at its exit, unless the worker joins a slot first.
    pub fn retire_unstarted_stalls(&self, workers: &[Arc<dyn Worker>]) {
        self.retire_if_unjoined_or_defer(
            self.runtime.get(),
            workers,
            None,
            RetireMode::Full { clear_pushed: true },
        );
    }

    /// Retire inherited engine-reported stalls for registered unjoined workers under the slot lock.
    /// One not covered by a live roster also loses its pushed-load mark, and each stream still
    /// draining that served its URL clears both again at its exit, unless the worker joins first.
    pub async fn retire_unstarted_stalls_async(&self, workers: &[Arc<dyn Worker>]) {
        let exp = self.worker_generations.lock().snapshot(workers);
        let mut handles = self.worker_handles.lock().await;
        let mode = RetireMode::Full { clear_pushed: true };
        let guard = Some((&*self.worker_generations, Some(exp.as_slice()), mode));
        retire_if_unjoined(&mut handles, &self.worker_registry, guard, workers);
    }

    fn begin_removal(
        handles: &mut Slots<Slot>,
        start: &Start<'_, H>,
        key: &str,
    ) -> Option<WorkerSubscription> {
        match handles.remove(key) {
            Some(Slot::Active(mut sub)) => {
                let retained = sub.roster.upgrade().map(|roster| {
                    let _g = start.avail_lock.lock();
                    roster.swap(Arc::new(EngineRoster::default()))
                });
                let pending = Self::take_stream_deferred_pushed(start.gens, sub.id, &sub.served);
                if sub.ended || sub.done.has_changed().is_err() {
                    Self::subscription_gone(
                        handles,
                        start,
                        key,
                        &sub.worker_url,
                        &sub.model_id,
                        sub.kind,
                        sub.runtime.as_ref(),
                    );
                    Self::flush_pending_pushed(handles, start.registry, start.gens, pending);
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
                        served: std::mem::take(&mut sub.served),
                        departing: Vec::new(),
                        forget_loads: Vec::new(),
                        pending_loads: Vec::new(),
                        _retained: retained.filter(|_| sub.kind == SubscriptionKind::Events),
                    }),
                );
                Self::flush_pending_pushed(handles, start.registry, start.gens, pending);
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
            Metrics::record_kv_event_subscription_failure(worker_url, "join_error");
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

    /// Stop every subscription, for good.
    pub async fn stop(&self) {
        let (subscriptions, leaving) = {
            let mut handles = self.worker_handles.lock().await;
            self.stopped.store(true, Ordering::Relaxed);
            self.worker_generations.lock().prune_dead();
            let mut active = Vec::new();
            handles.leaving.retain(|_, list| {
                list.retain(|e| e.done.has_changed().is_ok());
                !list.is_empty()
            });
            let mut leaving: Vec<_> = handles
                .leaving
                .values()
                .flatten()
                .map(|e| e.done.clone())
                .collect();
            for (key, slot) in handles.drain() {
                match slot {
                    Slot::Active(sub) => active.push((sub.worker_url.clone(), sub)),
                    // The task behind a removal under way lifts its own
                    // reservation: the stop waits for its end below.
                    Slot::Removing(reserved) => {
                        leaving.push(reserved.done.clone());
                        handles.insert(key, Slot::Removing(reserved));
                    }
                }
            }
            (active, leaving)
        };

        if !subscriptions.is_empty() {
            info!(
                count = subscriptions.len(),
                "Stopping all KV event subscriptions"
            );
            for (url, sub) in subscriptions {
                debug!(worker_url = %Endpoint::redacted_str(&url), "Stopping KV event subscription");
                let _ = sub.shutdown_tx.send(());
                if let Err(e) = sub.handle.await {
                    error!(
                        worker_url = %Endpoint::redacted_str(&url),
                        error = %e,
                        "KV event subscription task failed"
                    );
                    Metrics::record_kv_event_subscription_failure(&url, "join_error");
                }
            }
        }
        for mut done in leaving {
            let _ = done.changed().await;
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
        self.stopped.store(true, Ordering::Relaxed);
        // Pairs with the fence ahead of a task's read of the flag.
        fence(Ordering::SeqCst);
        if let Ok(mut handles) = self.worker_handles.try_lock() {
            for (_, slot) in handles.drain() {
                if let Slot::Active(sub) = slot {
                    let _ = sub.shutdown_tx.send(());
                    sub.handle.abort(); // Can't await in Drop, abort as fallback
                }
            }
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
        runtime::StallReason,
        test_support::{BasicWorkerBuilder, WorkerRegistry},
        worker::{HealthCheckConfig, RuntimeType, WorkerType},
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
                let Some(Slot::Active(mut sub)) = handles.remove(&url) else {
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
                        served: std::mem::take(&mut sub.served),
                        departing: Vec::new(),
                        forget_loads: Vec::new(),
                        pending_loads: Vec::new(),
                        _retained: None,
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
    async fn on_worker_added_switches_subscription_kind_for_same_worker() {
        let host = Arc::new(RecordingHost::default());
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        let url = "grpc://127.0.0.1:80";
        let worker = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        let loads_id = collector.slot_ids(url).await.0.expect("loads stream");
        assert!(host.calls().is_empty(), "loads stream does not enroll");

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let events_id = collector.slot_ids(url).await.0.expect("events stream");
        assert_ne!(events_id, loads_id, "kind change restarts subscription");
        assert!(logs_contain("switching stream kind"));
        assert!(!logs_contain("re-registered worker"));
        wait_until("events stream opens", || host.calls().len() >= 2).await;
        assert_eq!(
            host.calls(),
            [
                format!("enroll unknown {url}"),
                format!("open unknown {url}"),
            ]
        );

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        assert_eq!(
            collector.slot_ids(url).await.0,
            Some(events_id),
            "same kind keeps subscription"
        );

        collector
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        let loads_again = collector.slot_ids(url).await.0.expect("loads stream again");
        assert_ne!(
            loads_again, events_id,
            "events-to-loads restarts subscription"
        );
        assert_eq!(
            host.calls(),
            [
                format!("enroll unknown {url}"),
                format!("open unknown {url}"),
                "model_left unknown".to_string(),
            ]
        );
        assert!(
            !worker
                .runtime_state()
                .and_then(|s| s.kv_event_totals())
                .is_some_and(|t| t.events_subscribed),
            "events-to-loads clears events_subscribed"
        );
        collector.stop().await;
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stop_worker_stream_ends_only_the_held_worker_stream() {
        let host = Arc::new(RecordingHost::default());
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        let url = "grpc://127.0.0.1:81";
        let worker = unconnected_grpc_worker_at(url);
        let other = unconnected_grpc_worker_at(url);

        collector.stop_worker_stream(&worker).await;
        assert!(!logs_contain("whose stream was turned off"));

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        let events_id = collector.slot_ids(url).await.0.expect("events stream");
        wait_until("events stream opens", || host.calls().len() >= 2).await;
        let rt = worker.runtime_state().expect("runtime");
        rt.note_load_record();

        collector.stop_worker_stream(&other).await;
        assert_eq!(
            collector.slot_ids(url).await.0,
            Some(events_id),
            "different worker object does not stop active stream"
        );
        assert!(rt.pushes_load_records());
        assert!(!logs_contain("whose stream was turned off"));

        collector.stop_worker_stream(&worker).await;
        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert!(logs_contain("whose stream was turned off"));
        assert!(host.calls().contains(&"model_left unknown".to_string()));
        assert!(
            !rt.kv_event_totals().is_some_and(|t| t.events_subscribed),
            "stop_worker_stream clears events_subscribed"
        );
        assert!(
            !rt.pushes_load_records(),
            "stop_worker_stream clears pushed-loads mark"
        );

        collector.stop_worker_stream(&worker).await;
        assert_eq!(collector.slot_ids(url).await, (None, None));
        collector.stop().await;
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn restart_worker_stream_logs_fresh_snapshot_and_checks_registry() {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = "grpc://127.0.0.1:82";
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
        assert!(!logs_contain("whose stream was turned off"));

        collector
            .restart_worker_stream(&worker, SubscriptionKind::Loads)
            .await;
        let switched = collector.slot_ids(url).await.0.expect("switched stream");
        assert_ne!(switched, restarted);
        assert!(logs_contain("switching stream kind"));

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
                        && !line.contains("switching stream kind")
                })
                .count();
            match (snapshots, loads) {
                (1, 1) => Ok(()),
                other => Err(format!(
                    "{other:?} snapshot/loads restart logs; expected (1, 1)"
                )),
            }
        });

        let replacement = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&replacement));
        collector
            .restart_worker_stream(&worker, SubscriptionKind::Loads)
            .await;
        assert_eq!(
            collector.slot_ids(url).await.0,
            Some(loads_restarted),
            "stale worker replaced in registry must not leave or restart active stream"
        );

        collector.stop().await;
        collector
            .restart_worker_stream(&replacement, SubscriptionKind::Events)
            .await;
        assert_eq!(collector.slot_ids(url).await, (None, None));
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
    }

    impl GatedRestartHost {
        fn new(gate: RemoveGate) -> Arc<Self> {
            Arc::new(Self {
                sink: Arc::new(GatedRestartSink {
                    gate: parking_lot::Mutex::new(Some(gate)),
                }),
                opens: AtomicUsize::new(0),
                model_lefts: AtomicUsize::new(0),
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
            Some((Arc::clone(&self.sink), ()))
        }

        fn model_left(&self, _: &str) {
            self.model_lefts.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[tokio::test]
    async fn dropped_restart_worker_stream_still_starts_replacement_stream() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let url = "grpc://127.0.0.1:83";
        let worker = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("initial events stream opens", || {
            host.opens.load(Ordering::Relaxed) == 1
        })
        .await;
        let before = collector.slot_ids(url).await.0.expect("events stream");

        {
            let mut restart =
                std::pin::pin!(collector.restart_worker_stream(&worker, SubscriptionKind::Events));
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
                "restart waits for old task cleanup"
            );
            tokio::time::timeout(Duration::from_secs(5), entered_rx)
                .await
                .expect("old task enters sink removal")
                .expect("entered channel");
        }
        assert_eq!(collector.slot_ids(url).await, (None, Some(before)));

        let _ = release_tx.send(());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while collector.slot_ids(url).await.1.is_some() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for restart reservation to lift"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let (after, removing) = collector.slot_ids(url).await;
        assert!(
            after.is_some() && after != Some(before),
            "dropped restart must still start a replacement stream: ({after:?}, {removing:?})"
        );
        wait_until("replacement stream opens", || {
            host.opens.load(Ordering::Relaxed) == 2
        })
        .await;
        assert_eq!(host.model_lefts.load(Ordering::Relaxed), 0);
        assert!(worker
            .runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.events_subscribed));
        collector.stop().await;
    }

    #[tokio::test]
    async fn intervening_stop_worker_stream_prevents_restart_from_restarting_stream() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let url = "grpc://127.0.0.1:84";
        let worker = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("initial events stream opens", || {
            host.opens.load(Ordering::Relaxed) == 1
        })
        .await;

        let mut restart =
            std::pin::pin!(collector.restart_worker_stream(&worker, SubscriptionKind::Events));
        {
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
                "restart waits for old task cleanup"
            );
        }
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("old task enters sink removal")
            .expect("entered channel");

        let mut stop = std::pin::pin!(collector.stop_worker_stream(&worker));
        let stop_done = {
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            std::future::Future::poll(stop.as_mut(), &mut cx).is_ready()
        };
        let _ = release_tx.send(());
        if !stop_done {
            stop.await;
        }
        restart.await;

        assert_eq!(
            collector.slot_ids(url).await,
            (None, None),
            "intervening stop must not be undone by in-flight restart"
        );
        assert_eq!(host.opens.load(Ordering::Relaxed), 1);
        assert_eq!(host.model_lefts.load(Ordering::Relaxed), 1);
        assert!(!worker
            .runtime_state()
            .and_then(|s| s.kv_event_totals())
            .is_some_and(|t| t.events_subscribed));
        collector.stop().await;
    }

    #[tokio::test]
    async fn stopping_stream_clears_engine_stalled_so_wedged_replacement_drains() {
        let host = Arc::new(RecordingHost::default());
        let collector = KvEventCollector::new(Arc::clone(&host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = "grpc://127.0.0.1:85";
        let first = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&first)).expect("register");
        collector
            .on_worker_added(&first, SubscriptionKind::Events)
            .await;
        let rt = first.runtime_state().expect("runtime");
        rt.note_load_record();
        rt.note_engine_stall(true);
        rt.note_tracked_started();
        first.set_stall(Some(StallReason::Wedged));

        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        assert!(Arc::ptr_eq(&rt, &second.runtime_state().expect("runtime")));
        assert_eq!(second.stall_reason(), Some(StallReason::Wedged));

        collector.on_worker_added_without_stream(&second).await;
        assert!(!rt.pushes_load_records());
        assert!(
            !rt.engine_stalled(),
            "on_worker_added_without_stream clears engine_stalled alongside pushed_loads"
        );
        rt.note_tracked_ended();
        liveness::sweep_with(
            &second,
            Duration::from_secs(30),
            Duration::from_secs(30),
            Duration::from_secs(15),
        );
        assert_eq!(
            second.stall_reason(),
            None,
            "drained non-streaming replacement must recover from Wedged"
        );

        collector
            .on_worker_added(&second, SubscriptionKind::Events)
            .await;
        rt.note_load_record();
        rt.note_engine_stall(true);
        rt.note_tracked_started();
        second.set_stall(Some(StallReason::Wedged));
        collector.stop_worker_stream(&second).await;
        assert!(!rt.pushes_load_records());
        assert!(
            !rt.engine_stalled(),
            "stop_worker_stream clears engine_stalled alongside pushed_loads"
        );
        rt.note_tracked_ended();
        liveness::sweep_with(
            &second,
            Duration::from_secs(30),
            Duration::from_secs(30),
            Duration::from_secs(15),
        );
        assert_eq!(
            second.stall_reason(),
            None,
            "drained worker must recover from Wedged after stop_worker_stream"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn dropped_intervening_stop_clears_pushed_loads_and_engine_stall_on_task_exit() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let url = "grpc://127.0.0.1:86";
        let worker = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("initial events stream opens", || {
            host.opens.load(Ordering::Relaxed) == 1
        })
        .await;
        let rt = worker.runtime_state().expect("runtime");
        rt.note_load_record();
        rt.note_engine_stall(true);

        let mut restart =
            std::pin::pin!(collector.restart_worker_stream(&worker, SubscriptionKind::Events));
        {
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
                "restart waits for old task cleanup"
            );
        }
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("old task enters sink removal")
            .expect("entered channel");

        {
            let mut stop = std::pin::pin!(collector.stop_worker_stream(&worker));
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                std::future::Future::poll(stop.as_mut(), &mut cx).is_pending(),
                "intervening stop waits for in-flight removal"
            );
        }
        let _ = release_tx.send(());
        restart.await;

        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert_eq!(host.opens.load(Ordering::Relaxed), 1);
        assert_eq!(host.model_lefts.load(Ordering::Relaxed), 1);
        assert!(
            !rt.pushes_load_records(),
            "dropped intervening stop must clear pushed_loads when old task exits"
        );
        assert!(
            !rt.engine_stalled(),
            "dropped intervening stop must clear engine_stalled when old task exits"
        );
        assert!(!rt.kv_event_totals().is_some_and(|t| t.events_subscribed));
        collector.stop().await;

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = "grpc://127.0.0.1:87";
        let first = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&first)).expect("register");
        collector
            .on_worker_added(&first, SubscriptionKind::Events)
            .await;
        wait_until("initial events stream opens", || {
            host.opens.load(Ordering::Relaxed) == 1
        })
        .await;
        let rt = first.runtime_state().expect("runtime");
        rt.note_load_record();
        rt.note_engine_stall(true);

        let second = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&second));
        {
            let mut stop = std::pin::pin!(collector.on_worker_added_without_stream(&second));
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                std::future::Future::poll(stop.as_mut(), &mut cx).is_pending(),
                "non-streaming replacement waits for old task cleanup"
            );
            tokio::time::timeout(Duration::from_secs(5), entered_rx)
                .await
                .expect("old task enters sink removal")
                .expect("entered channel");
        }
        let _ = release_tx.send(());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while collector.slot_ids(url).await != (None, None) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for replacement removal to lift"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            !rt.pushes_load_records(),
            "dropped on_worker_added_without_stream must clear pushed_loads on task exit"
        );
        assert!(
            !rt.engine_stalled(),
            "dropped on_worker_added_without_stream must clear engine_stalled on task exit"
        );
        collector.stop().await;
    }

    struct CountdownLookup {
        worker: Arc<dyn Worker>,
        remaining: parking_lot::Mutex<Option<usize>>,
    }

    impl WorkerLookup for CountdownLookup {
        fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
            if url != self.worker.url() {
                return None;
            }
            let mut rem = self.remaining.lock();
            match &mut *rem {
                None => Some(Arc::clone(&self.worker)),
                Some(0) => None,
                Some(n) => {
                    *n -= 1;
                    Some(Arc::clone(&self.worker))
                }
            }
        }
    }

    #[tokio::test]
    async fn removing_last_events_worker_during_restart_still_notifies_model_left() {
        for (reads_left, url) in [(1usize, "grpc://127.0.0.1:88"), (0, "grpc://127.0.0.1:89")] {
            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = sync_mpsc::channel();
            let host = GatedRestartHost::new((entered_tx, release_rx));
            let collector = KvEventCollector::new(Arc::clone(&host));
            let worker = unconnected_grpc_worker_at(url);
            let lookup = Arc::new(CountdownLookup {
                worker: Arc::clone(&worker),
                remaining: parking_lot::Mutex::new(None),
            });
            let lookup_weak = Arc::downgrade(&lookup) as Weak<dyn WorkerLookup>;
            assert!(collector.worker_registry.set(lookup_weak).is_ok());

            collector
                .on_worker_added(&worker, SubscriptionKind::Events)
                .await;
            wait_until("initial events stream opens", || {
                host.opens.load(Ordering::Relaxed) == 1
            })
            .await;

            let mut restart =
                std::pin::pin!(collector.restart_worker_stream(&worker, SubscriptionKind::Events));
            {
                let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
                assert!(
                    std::future::Future::poll(restart.as_mut(), &mut cx).is_pending(),
                    "restart waits for old task cleanup"
                );
            }
            tokio::time::timeout(Duration::from_secs(5), entered_rx)
                .await
                .expect("old task enters sink removal")
                .expect("entered channel");

            *lookup.remaining.lock() = Some(reads_left);
            let _ = release_tx.send(());
            restart.await;
            if reads_left == 0 {
                assert_eq!(host.opens.load(Ordering::Relaxed), 1);
                assert_eq!(
                    host.model_lefts.load(Ordering::Relaxed),
                    1,
                    "model_left fires immediately when replacement does not start"
                );
            }

            collector.on_worker_removed(url).await;
            assert_eq!(collector.slot_ids(url).await, (None, None));
            assert_eq!(
                host.model_lefts.load(Ordering::Relaxed),
                1,
                "removing the last Events worker during restart must call model_left once (reads_left={reads_left})"
            );
            collector.stop().await;
        }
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
                served: HashSet::from([url.to_string()]),
                roster: Weak::new(),
                runtime: None,
                shutdown_tx,
                done,
                join_error: metrics::Counter::noop(),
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
                    served: HashSet::from([url.to_string()]),
                    departing: Vec::new(),
                    forget_loads: Vec::new(),
                    pending_loads: Vec::new(),
                    _retained: None,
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

        KvEventCollector::<RecordingHost>::lift_turn(&collector.start(), url, old, false, None)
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
        let settled =
            KvEventCollector::<RecordingHost>::settle(&mut handles, &start, url, left, None);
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
            let mut ids = HashSet::new();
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
                served: HashSet::from(["grpc://127.0.0.1:19".to_string()]),
                departing: Vec::new(),
                forget_loads: Vec::new(),
                pending_loads: Vec::new(),
                _retained: None,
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
    async fn restart_worker_stream_restarts_an_ended_skipped_slot() {
        let host = Arc::new(RecordingHost {
            refuses_open: true,
            ..Default::default()
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        let url = "grpc://127.0.0.1:85";
        let refused = unconnected_grpc_worker_at(url);
        collector
            .on_worker_added(&refused, SubscriptionKind::Events)
            .await;
        wait_until("the host skips the open", || host.calls().len() == 2).await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !collector.task_ended(url).await {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for skipped task to end"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let before = collector.slot_ids(url).await.0.expect("ended slot");

        collector
            .restart_worker_stream(&refused, SubscriptionKind::Events)
            .await;
        let after = collector.slot_ids(url).await.0.expect("restarted slot");
        assert_ne!(after, before);
        wait_until("restarted skipped slot asks to open again", || {
            host.calls().len() == 4
        })
        .await;
        assert_eq!(
            host.calls(),
            [
                "enroll unknown grpc://127.0.0.1:85",
                "open unknown grpc://127.0.0.1:85",
                "enroll unknown grpc://127.0.0.1:85",
                "open unknown grpc://127.0.0.1:85",
            ]
        );
        collector.stop().await;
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn worker_generations_cleans_up_departed_and_prunes_dropped_workers() {
        let url = "grpc://gen-cleanup.invalid:9000";
        let host = Arc::new(RecordingHost::default());
        let collector = Arc::new(KvEventCollector::new(host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);

        let w1 = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&w1)).expect("registered w1");
        collector
            .on_worker_added(&w1, SubscriptionKind::Events)
            .await;
        assert_eq!(collector.worker_generations.lock().by_url.len(), 1);
        assert!(collector.worker_generations.lock().generation(&w1) > 0);

        let w2 = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&w2));
        collector
            .on_worker_added(&w2, SubscriptionKind::Events)
            .await;
        assert_eq!(collector.worker_generations.lock().by_url.len(), 1);
        assert_eq!(collector.worker_generations.lock().generation(&w1), 0);
        let w2_gen = collector.worker_generations.lock().generation(&w2);
        assert!(w2_gen > 0);

        collector.on_worker_removed(url).await;
        assert_eq!(collector.worker_generations.lock().generation(&w2), w2_gen);

        let w3 = unconnected_grpc_worker_at(url);
        registry.register_or_replace(Arc::clone(&w3));
        collector.on_worker_added_without_stream(&w3).await;
        assert_eq!(collector.worker_generations.lock().by_url.len(), 0);
        assert_eq!(collector.worker_generations.lock().generation(&w2), 0);

        collector
            .on_worker_added(&w3, SubscriptionKind::Events)
            .await;
        collector.stop_worker_stream(&w3).await;
        registry.remove_by_url(url);
        collector.on_worker_removed(url).await;
        assert_eq!(
            collector.worker_generations.lock().by_url.len(),
            0,
            "on_worker_removed removes departed worker even after stop_worker_stream"
        );

        let w4 = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&w4)).expect("registered w4");
        collector
            .on_worker_added(&w4, SubscriptionKind::Events)
            .await;
        assert_eq!(collector.worker_generations.lock().by_url.len(), 1);
        registry.remove_by_url(url);
        collector.on_worker_removed(url).await;
        assert_eq!(
            collector.worker_generations.lock().by_url.len(),
            0,
            "on_worker_removed removes active departed worker even while Arc is held"
        );
        collector.stop().await;

        let mut gens = WorkerGenerations::default();
        let keeper = unconnected_grpc_worker_at("grpc://gen-keeper.invalid:9000");
        let keeper_gen = gens.advance(&keeper);
        for i in 0..(PRUNE_MIN + 16) {
            let tmp = unconnected_grpc_worker_at(&format!("grpc://gen-tmp-{i}.invalid:9000"));
            gens.advance(&tmp);
        }
        assert!(
            gens.by_url.len() < PRUNE_MIN,
            "dropped workers must be pruned automatically; len={}",
            gens.by_url.len()
        );
        assert_eq!(gens.generation(&keeper), keeper_gen);
    }

    #[tokio::test]
    async fn passive_retry_wait_preserves_canceled_switch_pushed_loads_reset() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = "grpc://127.0.0.1:90";
        let worker = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&worker)).expect("register");

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("initial events stream opens", || {
            host.opens.load(Ordering::Relaxed) == 1
        })
        .await;
        let rt = worker.runtime_state().expect("runtime");
        rt.note_load_record();
        assert!(rt.pushes_load_records());
        assert_eq!(worker.stall_reason(), None);

        let mut switch = Box::pin(collector.on_worker_added(&worker, SubscriptionKind::Loads));
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(switch.as_mut(), cx).is_pending(),
                "Events->Loads switch waits on gated sink teardown"
            );
            std::task::Poll::Ready(())
        })
        .await;
        tokio::time::timeout(Duration::from_secs(5), entered_rx)
            .await
            .expect("events teardown entered GatedRestartSink")
            .expect("entered channel");
        assert!(collector.worker_handles.lock().await.key_of(url).is_none());
        assert!(collector.slot_ids(url).await.1.is_some());

        let mut deferred_done = collector.deferred_retires.subscribe();
        let slot_guard = collector.worker_handles.lock().await;
        drop(switch);
        let mut retry = Box::pin(collector.on_worker_added(&worker, SubscriptionKind::Loads));
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(retry.as_mut(), cx).is_pending(),
                "retry suspends on contended slot lock ahead of deferred cleanup"
            );
            std::task::Poll::Ready(())
        })
        .await;
        drop(slot_guard);

        tokio::select! {
            biased;
            () = &mut retry => panic!("retry must wait on gated Events teardown"),
            res = tokio::time::timeout(Duration::from_secs(5), deferred_done.changed()) => {
                res.expect("canceled switch deferred cleanup ran")
                    .expect("deferred retire channel open");
            }
        }
        assert!(collector.worker_handles.lock().await.key_of(url).is_none());
        assert!(collector.slot_ids(url).await.1.is_some());
        assert!(
            !rt.pushes_load_records(),
            "passive retry wait must not suppress canceled switch pushed_loads reset"
        );

        let stale = Duration::from_millis(1);
        wait_until("contact ages past stale threshold", || {
            rt.contact_age() >= stale
        })
        .await;
        liveness::sweep_with(
            &worker,
            Duration::from_secs(60),
            Duration::from_secs(60),
            stale,
        );
        drop(retry);
        assert_eq!(
            worker.stall_reason(),
            None,
            "stale sweep during passive retry wait must not leave worker Unreachable after canceling retry"
        );
        assert!(!rt.pushes_load_records());

        let _ = release_tx.send(());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while collector.slot_ids(url).await != (None, None) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for gated teardown to lift"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(worker.stall_reason(), None);
        assert!(!rt.pushes_load_records());
        collector.stop().await;
    }

    #[test]
    fn worker_generations_remove_url_is_targeted_and_keeps_unrelated_urls() {
        let entries = |g: &WorkerGenerations| g.by_url.values().map(Vec::len).sum::<usize>();
        let mut gens = WorkerGenerations::default();
        let u1 = "grpc://gen-target-1.invalid:9000";
        let u2 = "grpc://gen-target-2.invalid:9000";
        let u3 = "grpc://gen-target-3.invalid:9000";
        let w1 = unconnected_grpc_worker_at(u1);
        let w2_old = unconnected_grpc_worker_at(u2);
        let w2_held = unconnected_grpc_worker_at(u2);
        let w3 = unconnected_grpc_worker_at(u3);

        let g1 = gens.advance(&w1);
        let _g2_old = gens.advance(&w2_old);
        let g2_held = gens.advance(&w2_held);
        let g3 = gens.advance(&w3);
        let dead_url = "grpc://gen-dead-unrelated.invalid:9000";
        {
            let dead = unconnected_grpc_worker_at(dead_url);
            gens.advance(&dead);
        }
        assert_eq!(entries(&gens), 5);
        assert_eq!(gens.by_url.len(), 4);
        assert_eq!(gens.generation(&w1), g1);

        gens.remove_url(u1, None);
        assert_eq!(gens.generation(&w1), 0);
        assert!(!gens.by_url.contains_key(u1));
        assert!(
            gens.by_url.contains_key(dead_url),
            "targeted remove_url must not scan unrelated entries (dead entry remains until amortized prune)"
        );
        assert_eq!(entries(&gens), 4);

        gens.remove_url(u2, Some(&w2_held));
        assert_eq!(gens.generation(&w2_old), 0);
        assert_eq!(gens.generation(&w2_held), g2_held);
        assert_eq!(gens.by_url.get(u2).map(Vec::len), Some(1));
        assert_eq!(gens.generation(&w3), g3);
        assert_eq!(entries(&gens), 3);

        let w2_inflight = unconnected_grpc_worker_at(u2);
        gens.enter_add(&w2_inflight);
        gens.remove_url(u2, Some(&w2_held));
        assert_eq!(gens.by_url.get(u2).map(Vec::len), Some(2));
        gens.remove_url(u2, None);
        assert_eq!(gens.generation(&w2_held), 0);
        assert_eq!(gens.by_url.get(u2).map(Vec::len), Some(1));
        assert_eq!(gens.exit_add(&w2_inflight, None), ExitAdd::default());
        assert!(!gens.by_url.contains_key(u2));
        assert_eq!(entries(&gens), 2);

        gens.remove_url("grpc://gen-missing.invalid:9000", None);
        assert_eq!(entries(&gens), 2);
        assert_eq!(gens.by_url.len(), 2);
        assert_eq!(gens.generation(&w3), g3);

        for i in 0..(PRUNE_MIN + 16) {
            let tmp = unconnected_grpc_worker_at(&format!("grpc://gen-batch-{i}.invalid:9000"));
            gens.advance(&tmp);
        }
        assert!(gens.by_url.len() < PRUNE_MIN);
        assert!(!gens.by_url.contains_key(dead_url));
        assert_eq!(gens.generation(&w3), g3);
    }

    #[tokio::test]
    async fn canceling_two_overlapping_loads_adds_retires_wedged_unranked_events_worker() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = "grpc://127.0.0.1:91";
        let worker = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&worker)).expect("register");

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("initial events stream opens", || {
            host.opens.load(Ordering::Relaxed) == 1
        })
        .await;
        let rt = worker.runtime_state().expect("runtime");
        rt.note_load_record();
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
        assert!(rt.pushes_load_records());

        let slot_guard = collector.worker_handles.lock().await;
        let mut add1 = Box::pin(collector.on_worker_added(&worker, SubscriptionKind::Loads));
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(add1.as_mut(), cx).is_pending(),
                "add1 suspends behind slot lock"
            );
            std::task::Poll::Ready(())
        })
        .await;
        let mut add2 = Box::pin(collector.on_worker_added(&worker, SubscriptionKind::Loads));
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(add2.as_mut(), cx).is_pending(),
                "add2 suspends behind slot lock with same captured generation"
            );
            std::task::Poll::Ready(())
        })
        .await;
        drop(slot_guard);

        tokio::select! {
            biased;
            () = &mut add1 => panic!("add1 must wait on gated Events teardown"),
            () = &mut add2 => panic!("add2 must wait on gated Events teardown"),
            res = tokio::time::timeout(Duration::from_secs(5), entered_rx) => {
                res.expect("teardown entered GatedRestartSink")
                    .expect("entered channel");
            }
        }
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(add2.as_mut(), cx).is_pending(),
                "add2 waits passively on gated teardown"
            );
            std::task::Poll::Ready(())
        })
        .await;
        assert!(collector.worker_handles.lock().await.key_of(url).is_none());
        assert!(collector.slot_ids(url).await.1.is_some());

        drop(add1);
        assert!(!rt.pushes_load_records());
        assert_eq!(
            worker.stall_reason(),
            Some(StallReason::Wedged),
            "dropping first overlapping add keeps Wedged while second add is still waiting"
        );
        assert!(rt.engine_stalled());

        drop(add2);
        assert_eq!(
            worker.stall_reason(),
            None,
            "dropping last overlapping add must retire Wedged veto on drained worker"
        );
        assert!(
            !rt.engine_stalled(),
            "dropping last overlapping add must clear engine_stalled"
        );
        assert!(!rt.pushes_load_records());

        let _ = release_tx.send(());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while collector.slot_ids(url).await != (None, None) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for gated teardown to lift"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(worker.stall_reason(), None);
        assert!(!rt.engine_stalled());
        assert!(!rt.pushes_load_records());
        collector.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn delayed_worker_removal_preserves_replacement_in_flight_add_count() {
        type BoxFuture = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>;

        struct HookedLookup {
            registry: Arc<WorkerRegistry>,
            on_lookup: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
        }

        impl WorkerLookup for HookedLookup {
            fn get_by_url(&self, url: &str) -> Option<Arc<dyn Worker>> {
                let held = self.registry.get_by_url(url);
                if let Some(hook) = self.on_lookup.lock().take() {
                    hook();
                }
                held
            }
        }

        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = Arc::new(KvEventCollector::new(Arc::clone(&host)));
        let registry = Arc::new(WorkerRegistry::new());
        let lookup = Arc::new(HookedLookup {
            registry: Arc::clone(&registry),
            on_lookup: parking_lot::Mutex::new(None),
        });
        let lookup_weak = Arc::downgrade(&lookup) as Weak<dyn WorkerLookup>;
        assert!(collector.worker_registry.set(lookup_weak).is_ok());

        let url = "grpc://127.0.0.1:92";
        let first = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&first)).expect("register");
        collector
            .on_worker_added(&first, SubscriptionKind::Events)
            .await;
        wait_until("initial events stream opens", || {
            host.opens.load(Ordering::Relaxed) == 1
        })
        .await;
        let rt = first.runtime_state().expect("runtime");
        rt.note_load_record();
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

        let replacement = unconnected_grpc_worker_at(url);
        let pending_add: Arc<parking_lot::Mutex<Option<BoxFuture>>> =
            Arc::new(parking_lot::Mutex::new(None));
        {
            let registry = Arc::clone(&registry);
            let collector = Arc::clone(&collector);
            let replacement = Arc::clone(&replacement);
            let pending_add = Arc::clone(&pending_add);
            *lookup.on_lookup.lock() = Some(Box::new(move || {
                registry.register_or_replace(Arc::clone(&replacement));
                let mut add_b1: BoxFuture = Box::pin(async move {
                    collector
                        .on_worker_added(&replacement, SubscriptionKind::Loads)
                        .await;
                });
                let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
                assert!(
                    std::future::Future::poll(add_b1.as_mut(), &mut cx).is_pending(),
                    "replacement add_b1 tracks in-flight add and suspends on slot lock"
                );
                *pending_add.lock() = Some(add_b1);
            }));
        }

        collector.on_worker_removed(url).await;
        assert_eq!(replacement.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        let mut add_b1 = pending_add
            .lock()
            .take()
            .expect("lookup hook captured in-flight add_b1");
        tokio::select! {
            biased;
            () = &mut add_b1 => panic!("add_b1 must wait on gated Events teardown"),
            res = tokio::time::timeout(Duration::from_secs(5), entered_rx) => {
                res.expect("teardown entered GatedRestartSink")
                    .expect("entered channel");
            }
        }
        assert!(collector.worker_handles.lock().await.key_of(url).is_none());
        assert!(collector.slot_ids(url).await.1.is_some());

        let mut add_b2 = Box::pin(collector.on_worker_added(&replacement, SubscriptionKind::Loads));
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(add_b2.as_mut(), cx).is_pending(),
                "add_b2 waits on gated teardown"
            );
            std::task::Poll::Ready(())
        })
        .await;

        drop(add_b1);
        assert_eq!(
            replacement.stall_reason(),
            Some(StallReason::Wedged),
            "canceling add_b1 while add_b2 is waiting must preserve inherited Wedged veto"
        );
        assert!(
            rt.engine_stalled(),
            "canceling add_b1 while add_b2 is waiting must preserve engine_stalled"
        );

        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), &mut add_b2)
            .await
            .expect("add_b2 joins Loads after teardown lifts");
        assert!(collector.slot_ids(url).await.0.is_some());
        assert_eq!(
            replacement.stall_reason(),
            Some(StallReason::Wedged),
            "replacement keeps inherited Wedged veto once add_b2 joins"
        );
        assert!(rt.engine_stalled());
        collector.stop().await;
    }

    #[tokio::test]
    async fn canceling_loads_add_queued_behind_stop_retires_and_requeues_liveness_reset() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = "grpc://127.0.0.1:93";
        let worker = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&worker)).expect("register");

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("initial events stream opens", || {
            host.opens.load(Ordering::Relaxed) == 1
        })
        .await;
        let rt = worker.runtime_state().expect("runtime");
        rt.note_load_record();
        liveness::on_load_report(
            &worker,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(
            (
                worker.stall_reason(),
                rt.engine_stalled(),
                rt.pushes_load_records()
            ),
            (Some(StallReason::Wedged), true, true)
        );

        let slot_guard = collector.worker_handles.lock().await;
        let mut stop = Box::pin(collector.stop_worker_stream(&worker));
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(stop.as_mut(), cx).is_pending(),
                "stop suspends behind slot lock"
            );
            std::task::Poll::Ready(())
        })
        .await;
        let mut add = Box::pin(collector.on_worker_added(&worker, SubscriptionKind::Loads));
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(add.as_mut(), cx).is_pending(),
                "add suspends behind slot lock with pre-stop generation"
            );
            std::task::Poll::Ready(())
        })
        .await;
        drop(slot_guard);

        tokio::select! {
            biased;
            () = &mut stop => panic!("stop must wait on gated Events teardown"),
            () = &mut add => panic!("add must wait on gated Events teardown"),
            res = tokio::time::timeout(Duration::from_secs(5), entered_rx) => {
                res.expect("teardown entered GatedRestartSink")
                    .expect("entered channel");
            }
        }
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(add.as_mut(), cx).is_pending(),
                "add claims stop's reset and waits on gated teardown"
            );
            std::task::Poll::Ready(())
        })
        .await;
        {
            let handles = collector.worker_handles.lock().await;
            assert!(handles.key_of(url).is_none());
            assert!(
                matches!(
                    handles.get(url),
                    Some(Slot::Removing(res))
                        if !res.forget_loads.is_empty()
                            && res.forget_loads.iter().all(|(_, _, retire_stall)| !retire_stall)
                ),
                "waiting add demoted stop's queued reset to push-only on the draining slot"
            );
        }

        drop(add);
        assert_eq!(
            (
                worker.stall_reason(),
                rt.engine_stalled(),
                rt.pushes_load_records()
            ),
            (None, false, false),
            "canceling add after claiming stop's reset must retire Wedged and clear both load flags"
        );
        {
            let handles = collector.worker_handles.lock().await;
            assert!(
                matches!(
                    handles.get(url),
                    Some(Slot::Removing(res))
                        if res.forget_loads.iter().any(|(_, _, retire_stall)| *retire_stall)
                ),
                "canceling add must requeue full stall retirement on the still-draining reservation"
            );
        }
        // Simulate a late load record arriving before the draining task lifts.
        rt.note_load_record();
        assert!(rt.pushes_load_records());

        let _ = release_tx.send(());
        tokio::time::timeout(Duration::from_secs(5), &mut stop)
            .await
            .expect("stop completes after gated teardown lifts");
        assert_eq!(collector.slot_ids(url).await, (None, None));
        assert_eq!(
            (
                worker.stall_reason(),
                rt.engine_stalled(),
                rt.pushes_load_records()
            ),
            (None, false, false),
            "requeued reset must clear late load marks on reservation lift"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn retrying_add_timeout_keeps_wedged_veto_when_overlapping_add_set_retire_pending() {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (release_tx, release_rx) = sync_mpsc::channel();
        let host = GatedRestartHost::new((entered_tx, release_rx));
        let collector = KvEventCollector::new(Arc::clone(&host));
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = "grpc://127.0.0.1:94";
        let worker = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&worker)).expect("register");

        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        wait_until("initial events stream opens", || {
            host.opens.load(Ordering::Relaxed) == 1
        })
        .await;
        let rt = worker.runtime_state().expect("runtime");
        rt.note_load_record();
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
        assert!(rt.pushes_load_records());

        let slot_guard = collector.worker_handles.lock().await;
        let mut add1 = Box::pin(collector.on_worker_added(&worker, SubscriptionKind::Loads));
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(add1.as_mut(), cx).is_pending(),
                "add1 suspends behind slot lock"
            );
            std::task::Poll::Ready(())
        })
        .await;
        let mut add2 =
            Box::pin(collector.on_worker_added_retrying(&worker, SubscriptionKind::Loads));
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(add2.as_mut(), cx).is_pending(),
                "retrying add2 suspends behind slot lock with same captured generation"
            );
            std::task::Poll::Ready(())
        })
        .await;
        drop(slot_guard);

        tokio::select! {
            biased;
            () = &mut add1 => panic!("add1 must wait on gated Events teardown"),
            () = &mut add2 => panic!("retrying add2 must wait on gated Events teardown"),
            res = tokio::time::timeout(Duration::from_secs(5), entered_rx) => {
                res.expect("teardown entered GatedRestartSink")
                    .expect("entered channel");
            }
        }
        std::future::poll_fn(|cx| {
            assert!(
                std::future::Future::poll(add2.as_mut(), cx).is_pending(),
                "retrying add2 waits passively on gated teardown"
            );
            std::task::Poll::Ready(())
        })
        .await;

        drop(add1);
        assert!(!rt.pushes_load_records());
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        drop(add2);
        assert_eq!(
            (worker.stall_reason(), rt.engine_stalled()),
            (Some(StallReason::Wedged), true),
            "retryable add timeout must keep Wedged veto until caller's terminal cleanup"
        );

        let _ = release_tx.send(());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while collector.slot_ids(url).await != (None, None) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for gated teardown to lift"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(
            (worker.stall_reason(), rt.engine_stalled()),
            (Some(StallReason::Wedged), true),
            "Wedged veto must survive teardown lift so a retry can still preserve it"
        );

        collector
            .retire_unstarted_stalls_async(std::slice::from_ref(&worker))
            .await;
        assert_eq!(
            (
                worker.stall_reason(),
                rt.engine_stalled(),
                rt.pushes_load_records()
            ),
            (None, false, false),
            "caller's terminal retire_unstarted_stalls_async retires the stall cleanly"
        );
        collector.stop().await;
    }

    #[tokio::test]
    async fn forget_slots_index_is_targeted_and_duplicate_add_skips_it() {
        let collector = new_collector();
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);

        let url1 = "grpc://127.0.0.1:95";
        let url2 = "grpc://127.0.0.1:96";
        let w1 = unconnected_grpc_worker_at(url1);
        let w2 = unconnected_grpc_worker_at(url2);
        registry.register(Arc::clone(&w1)).expect("register w1");
        registry.register(Arc::clone(&w2)).expect("register w2");
        collector
            .on_worker_added(&w1, SubscriptionKind::Events)
            .await;

        let (done_tx_a, done_a) = watch::channel(());
        let (done_tx_b, done_b) = watch::channel(());
        let id_a = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let id_b = NEXT_SUBSCRIPTION_ID.fetch_add(1, Ordering::Relaxed);
        let (key_a, key_b) = ("loads grpc://idx-a:9000", "loads grpc://idx-b:9000");
        {
            let mut handles = collector.worker_handles.lock().await;
            for (key, id, done, served) in [
                (
                    key_a,
                    id_a,
                    done_a,
                    HashSet::from([url1.to_string(), url2.to_string()]),
                ),
                (key_b, id_b, done_b, HashSet::from([url1.to_string()])),
            ] {
                handles.insert(
                    key.to_string(),
                    Slot::Removing(Reservation {
                        id,
                        done,
                        model_id: "m".to_string(),
                        kind: SubscriptionKind::Loads,
                        runtime: None,
                        worker_url: url1.to_string(),
                        served,
                        departing: Vec::new(),
                        forget_loads: Vec::new(),
                        pending_loads: Vec::new(),
                        _retained: None,
                    }),
                );
            }
            assert_eq!(queue_forget(&mut handles, &w1, true).len(), 2);
            assert_eq!(queue_forget(&mut handles, &w2, true).len(), 1);
            assert_eq!(handles.forget_slots.get(url1).map(HashSet::len), Some(2));
            assert_eq!(handles.forget_slots.get(url2).map(HashSet::len), Some(1));
        }

        // Duplicate active add returns on the fast path without touching forget_slots.
        collector
            .on_worker_added(&w1, SubscriptionKind::Events)
            .await;
        {
            let mut handles = collector.worker_handles.lock().await;
            assert_eq!(
                handles.forget_slots.get(url1).map(HashSet::len),
                Some(2),
                "duplicate active add must skip cancel_forget"
            );

            KvEventCollector::<RecordingHost>::take_forget(&mut handles, key_a, &w1);
            assert!(
                matches!(
                    handles.get(key_a),
                    Some(Slot::Removing(res))
                        if res
                            .forget_loads
                            .iter()
                            .any(|(u, _, retire_stall)| u == url1 && !retire_stall)
                            && res
                                .forget_loads
                                .iter()
                                .any(|(u, _, retire_stall)| u == url2 && *retire_stall)
                ),
                "take_forget demotes only the targeted URL on the targeted slot key"
            );
            assert!(
                matches!(
                    handles.get(key_b),
                    Some(Slot::Removing(res))
                        if res
                            .forget_loads
                            .iter()
                            .any(|(u, _, retire_stall)| u == url1 && *retire_stall)
                ),
                "take_forget leaves other slot keys at full stall retirement"
            );
            assert_eq!(
                handles.forget_slots.get(url1),
                Some(&HashSet::from([key_a.to_string(), key_b.to_string()])),
                "take_forget keeps the targeted slot key indexed for cancel_forget"
            );
            assert_eq!(
                handles.forget_slots.get(url2),
                Some(&HashSet::from([key_a.to_string()])),
                "take_forget leaves unrelated URLs untouched"
            );

            KvEventCollector::<RecordingHost>::cancel_forget(&mut handles, url1);
            assert!(!handles.forget_slots.contains_key(url1));
            assert!(
                matches!(
                    handles.get(key_a),
                    Some(Slot::Removing(res)) if !res.forget_loads.iter().any(|(u, _, _)| u == url1)
                ),
                "cancel_forget clears demoted reservations for url1"
            );
            assert!(
                matches!(handles.get(key_b), Some(Slot::Removing(res)) if res.forget_loads.is_empty()),
                "cancel_forget clears indexed draining reservations for url1"
            );
            assert_eq!(
                handles.forget_slots.get(url2),
                Some(&HashSet::from([key_a.to_string()])),
                "cancel_forget leaves unrelated URLs untouched"
            );

            let start = collector.start();
            KvEventCollector::<RecordingHost>::lift_reservation(&mut handles, &start, key_a, id_a);
            KvEventCollector::<RecordingHost>::lift_reservation(&mut handles, &start, key_b, id_b);
            assert!(
                handles.forget_slots.is_empty(),
                "lift_reservation must clear lifted slot keys from forget_slots"
            );
        }
        drop((done_tx_a, done_tx_b));
        collector.stop().await;
    }

    #[tokio::test]
    async fn successful_add_finishes_tracking_under_slot_lock_so_later_canceled_switch_retires_stall(
    ) {
        let collector = Arc::new(new_collector());
        let registry = Arc::new(WorkerRegistry::new());
        collector.set_worker_registry(&registry);
        let url = "grpc://127.0.0.1:97";
        let worker = unconnected_grpc_worker_at(url);
        registry.register(Arc::clone(&worker)).expect("register");
        let rt = worker.runtime_state().expect("runtime");

        for retrying in [false, true] {
            rt.note_load_record();
            liveness::on_load_report(
                &worker,
                Some(rt.as_ref()),
                0,
                Some(Duration::from_secs(5)),
                true,
                None,
            );
            assert_eq!(
                (worker.stall_reason(), rt.engine_stalled()),
                (Some(StallReason::Wedged), true)
            );

            let collector_hook = Arc::clone(&collector);
            let worker_hook = Arc::clone(&worker);
            *collector.after_add_unlock.lock() = Some(Box::new(move || {
                let mut switch =
                    Box::pin(collector_hook.on_worker_added(&worker_hook, SubscriptionKind::Loads));
                let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
                assert!(
                    std::future::Future::poll(switch.as_mut(), &mut cx).is_pending(),
                    "concurrent switch leaves Events and suspends on teardown"
                );
                drop(switch);
            }));

            if retrying {
                collector
                    .on_worker_added_retrying(&worker, SubscriptionKind::Events)
                    .await;
            } else {
                collector
                    .on_worker_added(&worker, SubscriptionKind::Events)
                    .await;
            }
            assert!(
                collector.after_add_unlock.lock().is_none(),
                "after_add_unlock hook must run between slot unlock and RetireOnDrop::drop"
            );

            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while collector.slot_ids(url).await != (None, None) {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "timed out waiting for canceled switch teardown to lift"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(
                (
                    worker.stall_reason(),
                    rt.engine_stalled(),
                    rt.pushes_load_records(),
                ),
                (None, false, false),
                "successful add (retrying={retrying}) must finish tracking under the slot lock so a concurrent canceled switch retires Wedged"
            );
        }
        collector.stop().await;
    }
}
