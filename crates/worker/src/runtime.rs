//! A worker's shared runtime state: what a same-URL replacement inherits.
//!
//! [`WorkerRuntime`] keeps the lifecycle status, the load and processed
//! counters, the health-check counters, the routing-key load, the overload
//! and liveness vetoes with their clocks, the PD admission rooms with their
//! queue, and the prefill book the wedged rule's bound reads. The `Worker`
//! trait and `BasicWorker` in `basic.rs` read and write it.

use std::{
    any::Any,
    collections::{BTreeMap, VecDeque},
    fmt,
    sync::{
        atomic::{fence, AtomicBool, AtomicI64, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Arc, OnceLock, Weak,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwapOption;
use parking_lot::{Mutex, MutexGuard};
use tokio::sync::Notify;

/// Observer notified immediately after a worker's live in-flight load counter
/// rises or falls ([`WorkerRuntime::register_load_observer`]).
///
/// Called lock-free outside any `WorkerRuntime` mutex immediately after the
/// atomic load counter update.
pub trait WorkerLoadObserver: Send + Sync + fmt::Debug {
    /// Called immediately after `load_counter` increased.
    fn on_load_incremented(&self);

    /// Called immediately after `load_counter` decreased.
    fn on_load_decremented(&self);
}

/// RAII handle that unregisters a [`WorkerLoadObserver`] from its
/// [`WorkerRuntime`] on drop.
#[derive(Debug)]
pub struct LoadObserverGuard {
    runtime: Weak<WorkerRuntime>,
    id: u64,
}

impl Drop for LoadObserverGuard {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.upgrade() {
            runtime.unregister_load_observer(self.id);
        }
    }
}

type LoadObserverEntry = (u64, Arc<dyn WorkerLoadObserver>);

use crate::{
    identity::basic::{BasicWorker, Worker, WorkerRoutingKeyLoad},
    kv_events::{
        port::ResyncReason,
        stats::{KvBatchDisposition, KvEventStats, KvEventTotals, KvGapOutcome},
    },
    worker::WorkerStatus,
};

/// Why the liveness tracker vetoes a worker (see the `liveness` module).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StallReason {
    /// Its transport fails and nothing has been heard from it for the stall
    /// threshold.
    Unreachable = 1,
    /// It answers polls but holds requests that make no progress while its
    /// queue grows.
    Wedged = 2,
}

impl StallReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unreachable => "unreachable",
            Self::Wedged => "wedged",
        }
    }

    const fn from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::Unreachable),
            2 => Some(Self::Wedged),
            _ => None,
        }
    }
}

/// One-shot routing snapshot — see [`Worker::routing_state`].
#[derive(Clone, Copy, Debug)]
pub struct RoutingState {
    /// `status == Ready`.
    pub healthy: bool,
    /// Circuit breaker permits execution (closed or half-open).
    pub can_execute: bool,
    /// Active in-flight request count.
    pub load: usize,
    /// Lifetime processed-request count (min-load tie-break).
    pub processed: usize,
    /// Absolute overload veto, set by the load monitor at ingestion time.
    pub overloaded: bool,
    /// Liveness veto: unreachable or wedged (see the `liveness` module).
    pub stalled: bool,
}

impl RoutingState {
    /// Every routing veto but the absolute overload one: ready, circuit
    /// breaker closed or half-open, not stalled. What a selection that lifted
    /// the overload veto routes on (`SelectWorkerInfo::overload_lifted`).
    pub const fn eligible_ignoring_overload(self) -> bool {
        self.healthy && self.can_execute && !self.stalled
    }

    /// The full routing eligibility test. Costs nothing beyond the reads the
    /// gather pass already performed: every field rides the one guard
    /// [`Worker::routing_state`] took.
    pub const fn eligible(self) -> bool {
        self.eligible_ignoring_overload() && !self.overloaded
    }
}

/// The `smg_worker_state` series, `(state, reason)`, in the order the routing
/// decision reads the facts ([`Worker::is_available`]): the status first,
/// then the overload veto, the liveness veto, the circuit breaker.
pub(super) const ROUTING_STATE_SERIES: [(&str, &str); 9] = [
    ("available", "none"),
    ("excluded", "pending"),
    ("excluded", "not_ready"),
    ("excluded", "failed"),
    ("excluded", "draining"),
    ("excluded", "overloaded"),
    ("excluded", "unreachable"),
    ("excluded", "wedged"),
    ("excluded", "circuit_open"),
];

/// Set alongside a series code when the circuit breaker is open so tripping an
/// overloaded worker's breaker moves [`published_word`] and `breaker_allows`
/// checks both `circuit_open` and overloaded+open with one bitmask test.
pub(super) const BREAKER_OPEN_BIT: u8 = 0x40;

const CIRCUIT_OPEN_SERIES: u8 = 9;

#[cfg(test)]
pub(super) const CIRCUIT_OPEN_CODE: u8 = CIRCUIT_OPEN_SERIES | BREAKER_OPEN_BIT;
const _: () = assert!(matches!(
    ROUTING_STATE_SERIES[CIRCUIT_OPEN_SERIES as usize - 1]
        .1
        .as_bytes(),
    b"circuit_open"
));

/// The published-state code of the `available` series (its index plus one):
/// the one code that says no routing veto held at the last publish. The
/// routing reads ([`Worker::routing_state`], [`Worker::is_available`]) answer
/// from it without the breaker's guard, and read the facts on any other code.
pub(super) const AVAILABLE_CODE: u8 = 1;
const _: () = assert!(matches!(
    ROUTING_STATE_SERIES[AVAILABLE_CODE as usize - 1]
        .0
        .as_bytes(),
    b"available"
));

const PENDING_CODE: u8 = 2;
const DRAINING_CODE: u8 = 5;
const OVERLOADED_CODE: u8 = 6;
const _: () = {
    let s = ROUTING_STATE_SERIES;
    assert!(matches!(
        s[PENDING_CODE as usize - 1].1.as_bytes(),
        b"pending"
    ));
    assert!(matches!(
        s[DRAINING_CODE as usize - 1].1.as_bytes(),
        b"draining"
    ));
    assert!(matches!(
        s[OVERLOADED_CODE as usize - 1].1.as_bytes(),
        b"overloaded"
    ));
};

/// The bit an instance the registry retired sets on the published code when
/// a fact it still writes moves (a trip of the breaker it may share with its
/// replacement, a stall or an overload on the shared runtime). It can assert
/// no pair: the replacement may keep a breaker of its own, or share this
/// one. A stale code answers no routing read from the fast path, and the
/// first read by an instance the registry holds publishes again from the
/// facts, which clears the bit.
pub(super) const STALE_BIT: u8 = 0x80;
pub(super) const SERIES_MASK: u8 = !(STALE_BIT | BREAKER_OPEN_BIT);
const _: () = assert!(
    BREAKER_OPEN_BIT as usize > ROUTING_STATE_SERIES.len()
        && STALE_BIT as usize > ROUTING_STATE_SERIES.len()
        && BREAKER_OPEN_BIT & STALE_BIT == 0
);

/// Summary of a worker's published routing state for O(1) pool checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[repr(u8)]
pub enum PublishedRouting {
    /// Ready with no overload, stall, or open circuit breaker.
    Available = 0,
    /// Ready and overloaded, with the circuit breaker permitting execution.
    Overloaded = 1,
    /// Not ready, or ready and overloaded with an open circuit breaker.
    Unavailable = 2,
    /// Unpublished, stale, stalled-only, or breaker-open without overload.
    Other = 3,
}

#[inline]
const fn classify_published_state(code: u8) -> PublishedRouting {
    match code {
        AVAILABLE_CODE => PublishedRouting::Available,
        OVERLOADED_CODE => PublishedRouting::Overloaded,
        c if c & STALE_BIT != 0 => PublishedRouting::Other,
        c if matches!(c & SERIES_MASK, PENDING_CODE..=DRAINING_CODE)
            || c == (OVERLOADED_CODE | BREAKER_OPEN_BIT) =>
        {
            PublishedRouting::Unavailable
        }
        _ => PublishedRouting::Other,
    }
}

/// Coherent snapshot of one pool's published routing-state counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolRoutingSnapshot {
    len: usize,
    counts: [usize; 4],
}

impl PoolRoutingSnapshot {
    /// Number of pool members in `state` at the snapshot instant.
    #[inline]
    pub const fn count(self, state: PublishedRouting) -> usize {
        self.counts[state as usize]
    }

    /// Whether every member is [`PublishedRouting::Available`] (true if empty).
    #[inline]
    pub const fn all_available(self) -> bool {
        self.count(PublishedRouting::Available) == self.len
    }

    /// Whether at least one member is [`PublishedRouting::Available`].
    #[inline]
    pub const fn any_available(self) -> bool {
        self.count(PublishedRouting::Available) > 0
    }

    /// Whether at least one member is [`PublishedRouting::Overloaded`] with no
    /// `Available` or `Other` members. `Unavailable` members (non-ready workers
    /// and overloaded workers with an open breaker) are allowed because health
    /// and breaker filters exclude them before overload checks.
    #[inline]
    pub const fn all_overloaded(self) -> bool {
        self.count(PublishedRouting::Overloaded) > 0
            && self.count(PublishedRouting::Available) == 0
            && self.count(PublishedRouting::Other) == 0
    }
}

/// Low 20 bits of `seq` count in-flight writers; high 44 bits hold the epoch.
const IN_FLIGHT_BITS: u32 = 20;
const IN_FLIGHT_MASK: u64 = (1u64 << IN_FLIGHT_BITS) - 1;
const EPOCH_STEP: u64 = 1u64 << IN_FLIGHT_BITS;

/// Per-pool O(1) routing-state summary updated by worker publish transitions.
///
/// Writers run three passes across all live summaries attached to a runtime:
/// (1) add `EPOCH_STEP + 1` to `seq`, `fence(Release)`, and store `published_state`;
/// (2) decrement `counts[before]` before incrementing `counts[after]` by coalesced weight;
/// (3) decrement `seq` by `1` (`Release`).
///
/// Initialization holds one in-flight marker in `seq` while `pending_init` is nonzero;
/// `finish_initial` and every deferred attachment drained on unlock decrement `pending_init`
/// after adding their counts, and the last releases that marker in `seq`.
#[derive(Debug)]
pub struct PoolRoutingSummary {
    len: usize,
    counts: [AtomicUsize; 4],
    seq: AtomicU64,
    pending_init: AtomicUsize,
}

impl PoolRoutingSummary {
    fn new_empty(len: usize) -> Arc<Self> {
        Arc::new(Self {
            len,
            counts: std::array::from_fn(|_| AtomicUsize::new(0)),
            // Hold one in-flight marker in `seq` until `pending_init` reaches zero.
            seq: AtomicU64::new(if len == 0 { 0 } else { EPOCH_STEP + 1 }),
            pending_init: AtomicUsize::new(usize::from(len != 0)),
        })
    }

    fn complete_init_step(&self) {
        if self.pending_init.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.seq.fetch_sub(1, Ordering::Release);
        }
    }

    fn finish_initial(&self, initial: [usize; 4]) {
        if self.len == 0 {
            return;
        }
        for (bucket, count) in initial.into_iter().enumerate().filter(|&(_, c)| c != 0) {
            self.counts[bucket].fetch_add(count, Ordering::AcqRel);
        }
        self.complete_init_step();
    }

    /// Attach to every runtime in `runtimes` (coalescing duplicates by weight), with no size cap.
    /// A runtime whose summaries lock is held takes its attach when the holder unlocks; until
    /// then the summary reads as in flight ([`Self::try_snapshot`] returns `None`).
    pub fn from_runtimes(runtimes: &[Arc<WorkerRuntime>]) -> Arc<Self> {
        let summary = Self::new_empty(runtimes.len());
        let mut initial = [0usize; 4];
        for rt in runtimes {
            if let Some(state) = rt.attach_routing_summary(&summary) {
                initial[state as usize] += 1;
            }
        }
        summary.finish_initial(initial);
        summary
    }

    /// Attach to every worker's runtime when `workers` is non-empty and every member is a
    /// [`BasicWorker`]; returns `None` for empty lists or lists containing any custom [`Worker`].
    /// A runtime whose summaries lock is held takes its attach when the holder unlocks; until
    /// then the summary reads as in flight ([`Self::try_snapshot`] returns `None`).
    pub fn from_workers(workers: &[Arc<dyn Worker>]) -> Option<Arc<Self>> {
        fn basic_of(worker: &Arc<dyn Worker>) -> Option<&BasicWorker> {
            let object: &dyn Any = &**worker;
            object.downcast_ref::<BasicWorker>()
        }
        if workers.is_empty() || !workers.iter().all(|w| basic_of(w).is_some()) {
            return None;
        }
        let summary = Self::new_empty(workers.len());
        let mut initial = [0usize; 4];
        for worker in workers {
            let runtime = basic_of(worker)?.runtime.load();
            if let Some(state) = runtime.attach_routing_summary(&summary) {
                initial[state as usize] += 1;
            }
        }
        summary.finish_initial(initial);
        Some(summary)
    }

    /// Number of pool members tracked by this summary.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this summary tracks zero members.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether every member is [`PublishedRouting::Available`] in one coherent,
    /// non-blocking snapshot; returns `false` if initialization or a writer is in flight or raced.
    #[inline]
    pub fn all_available(&self) -> bool {
        self.try_snapshot()
            .is_some_and(PoolRoutingSnapshot::all_available)
    }

    /// Non-blocking coherent read across `N` summaries (no retry loop).
    ///
    /// Loads each pool's `seq` (`Acquire`, rejecting `in_flight != 0`) and counts
    /// before `fence(Acquire)`, then re-checks every pool's `seq` (`Relaxed`).
    /// Paired with the writer's three-pass protocol and the initialization in-flight
    /// marker, accepted snapshots come from one common quiescent instant across all `N` pools.
    #[inline]
    fn read_coherent<const N: usize>(pools: [&Self; N]) -> Option<[PoolRoutingSnapshot; N]> {
        let mut seqs = [0u64; N];
        let mut snaps = [PoolRoutingSnapshot::default(); N];
        for i in 0..N {
            let seq = pools[i].seq.load(Ordering::Acquire);
            if seq & IN_FLIGHT_MASK != 0 {
                return None;
            }
            seqs[i] = seq;
            snaps[i] = PoolRoutingSnapshot {
                len: pools[i].len,
                counts: pools[i]
                    .counts
                    .each_ref()
                    .map(|c| c.load(Ordering::Relaxed)),
            };
            summary_hook(i as u8);
        }
        fence(Ordering::Acquire);
        (0..N)
            .all(|i| pools[i].seq.load(Ordering::Relaxed) == seqs[i])
            .then_some(snaps)
    }

    /// Non-blocking snapshot of all four counts; `None` if initialization or a writer is in flight or raced.
    #[inline]
    pub fn try_snapshot(&self) -> Option<PoolRoutingSnapshot> {
        Self::read_coherent([self]).map(|[s]| s)
    }

    /// Non-blocking coherent snapshot of two pools without touching [`published_word`].
    #[inline]
    pub fn coherent_pair(
        first: &Self,
        second: &Self,
    ) -> Option<(PoolRoutingSnapshot, PoolRoutingSnapshot)> {
        Self::read_coherent([first, second]).map(|[a, b]| (a, b))
    }

    /// Non-blocking coherent snapshot of three pools without touching [`published_word`].
    #[inline]
    pub fn coherent_triple(
        first: &Self,
        second: &Self,
        third: &Self,
    ) -> Option<(
        PoolRoutingSnapshot,
        PoolRoutingSnapshot,
        PoolRoutingSnapshot,
    )> {
        Self::read_coherent([first, second, third]).map(|[a, b, c]| (a, b, c))
    }
}

#[derive(Debug, Default)]
struct RoutingSummaries {
    inline: [Option<(Weak<PoolRoutingSummary>, usize)>; 4],
    overflow: Vec<(Weak<PoolRoutingSummary>, usize)>,
}

impl RoutingSummaries {
    fn push(&mut self, summary: &Arc<PoolRoutingSummary>) -> Option<Weak<PoolRoutingSummary>> {
        let ptr = Arc::as_ptr(summary);
        let mut free = None;
        for (i, slot) in self.inline.iter_mut().enumerate() {
            match slot {
                Some((w, wt)) if std::ptr::eq(w.as_ptr(), ptr) => {
                    *wt += 1;
                    return None;
                }
                Some((w, _)) if free.is_none() && w.strong_count() == 0 => free = Some(i),
                None if free.is_none() => free = Some(i),
                _ => {}
            }
        }
        if !self.overflow.is_empty() {
            return self.push_with_overflow(summary, free);
        }
        let entry = (Arc::downgrade(summary), 1);
        if let Some(i) = free {
            return self.inline[i].replace(entry).map(|(old, _)| old);
        }
        self.overflow.push(entry);
        None
    }

    #[cold]
    #[inline(never)]
    fn push_with_overflow(
        &mut self,
        summary: &Arc<PoolRoutingSummary>,
        free: Option<usize>,
    ) -> Option<Weak<PoolRoutingSummary>> {
        let ptr = Arc::as_ptr(summary);
        let replaced = if let Some((_, wt)) = self
            .overflow
            .iter_mut()
            .find(|(w, _)| std::ptr::eq(w.as_ptr(), ptr))
        {
            *wt += 1;
            None
        } else if let Some(i) = free {
            self.inline[i]
                .replace((Arc::downgrade(summary), 1))
                .map(|(old, _)| old)
        } else {
            self.overflow.retain(|(w, _)| w.strong_count() > 0);
            self.overflow.push((Arc::downgrade(summary), 1));
            return None;
        };
        if free.is_some() {
            self.overflow.retain(|(w, _)| w.strong_count() > 0);
            for slot in &mut self.inline {
                if slot.as_ref().is_none_or(|(w, _)| w.strong_count() == 0) {
                    *slot = self.overflow.pop();
                }
            }
        }
        replaced
    }

    fn notify(
        &mut self,
        before: PublishedRouting,
        after: PublishedRouting,
        publish: impl FnOnce(),
    ) {
        let mut inline = [const { None }; 4];
        let mut n = 0;
        for slot in &mut self.inline {
            if let Some((w, wt)) = slot.as_ref() {
                if let Some(s) = w.upgrade() {
                    inline[n] = Some((s, *wt));
                    n += 1;
                } else {
                    *slot = None;
                }
            }
        }
        let mut overflow = Vec::new();
        if !self.overflow.is_empty() {
            let mut i = 0;
            while i < self.overflow.len() {
                let Some(s) = self.overflow[i].0.upgrade() else {
                    self.overflow.swap_remove(i);
                    continue;
                };
                let wt = self.overflow[i].1;
                if n < 4 {
                    if let Some(slot) = self.inline.iter_mut().find(|slot| slot.is_none()) {
                        *slot = Some(self.overflow.swap_remove(i));
                        inline[n] = Some((s, wt));
                        n += 1;
                        continue;
                    }
                }
                overflow.push((s, wt));
                i += 1;
            }
        }
        if n == 0 && overflow.is_empty() {
            return publish();
        }
        let live = || inline[..n].iter().flatten().chain(&overflow);
        for (s, _) in live() {
            s.seq.fetch_add(EPOCH_STEP + 1, Ordering::Relaxed);
        }
        fence(Ordering::Release);
        publish();
        summary_hook(9);
        for (s, w) in live() {
            s.counts[before as usize].fetch_sub(*w, Ordering::Relaxed);
            summary_hook(10);
            s.counts[after as usize].fetch_add(*w, Ordering::Release);
            summary_hook(11);
        }
        for (s, _) in live() {
            s.seq.fetch_sub(1, Ordering::Release);
            summary_hook(12);
        }
    }
}

#[derive(Debug)]
struct PendingSummary {
    observer: Weak<PoolRoutingSummary>,
    next: Option<Arc<PendingSummary>>,
}

impl Drop for PendingSummary {
    fn drop(&mut self) {
        let mut next = self.next.take();
        while let Some(node) = next {
            next = Arc::into_inner(node).and_then(|mut n| n.next.take());
        }
    }
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static SUMMARY_HOOK: std::cell::Cell<Option<fn(u8)>> =
        const { std::cell::Cell::new(None) };
}

#[inline(always)]
fn summary_hook(_point: u8) {
    #[cfg(test)]
    if let Some(f) = SUMMARY_HOOK.get() {
        f(_point);
    }
}

/// The process's count of moves of a published code, alone on its cache
/// lines: every routing decision may load it, and a write beside it would
/// cost each of them a miss.
#[repr(align(128))]
struct PublishedWord(AtomicU64);

static PUBLISHED_WORD: PublishedWord = PublishedWord(AtomicU64::new(1));

/// How many times a worker's published routing state has moved in this
/// process, starting at one. Every write that changes a worker's published
/// code moves it, after the code is written
/// ([`WorkerRuntime::swap_published_state`],
/// [`WorkerRuntime::mark_published_stale`]).
///
/// A caller that reads it, then asks workers whether their published state
/// says available (`Worker::published_available`), and later reads the same
/// value again knows that no published state has changed since: what the
/// workers answered still stands. A write that lands between its two reads
/// shows in the second.
#[inline]
pub fn published_word() -> u64 {
    PUBLISHED_WORD.0.load(Ordering::Acquire)
}

/// The index in [`ROUTING_STATE_SERIES`] of a worker with these facts: the
/// first that excludes it, else available.
pub(super) fn routing_state_series(
    status: WorkerStatus,
    overloaded: bool,
    stall: Option<StallReason>,
    circuit_open: bool,
) -> usize {
    match status {
        WorkerStatus::Pending => 1,
        WorkerStatus::NotReady => 2,
        WorkerStatus::Failed => 3,
        WorkerStatus::Draining => 4,
        WorkerStatus::Ready if overloaded => 5,
        WorkerStatus::Ready => match stall {
            Some(StallReason::Unreachable) => 6,
            Some(StallReason::Wedged) => 7,
            None if circuit_open => 8,
            None => 0,
        },
    }
}

/// Maximum `(Instant, load)` transitions retained per worker for sample-window reconciliation.
const LOAD_TIMELINE_CAP: usize = 512;

/// Bounded log of `load_counter` transitions on one worker; stays empty until enabled.
#[derive(Debug, Default)]
struct LoadTimeline {
    entries: VecDeque<(Instant, usize)>,
}

impl LoadTimeline {
    fn record(&mut self, at: Instant, load: usize) {
        if let Some(last) = self.entries.back_mut() {
            if last.0 == at {
                last.1 = load;
                return;
            }
        }
        if self.entries.len() >= LOAD_TIMELINE_CAP {
            self.entries.pop_front();
        }
        self.entries.push_back((at, load));
    }

    /// Local in-flight count across `[start, end]`, or `None` if `start`
    /// predates retained history or the count changed during `(start, end]`.
    fn load_at_window(&self, start: Instant, end: Instant) -> Option<usize> {
        let start_idx = self.entries.partition_point(|&(at, _)| at <= start);
        if start_idx == 0 {
            return None;
        }
        let baseline = self.entries[start_idx - 1].1;
        if end <= start {
            return Some(baseline);
        }
        let end_idx = self.entries.partition_point(|&(at, _)| at <= end);
        self.entries
            .range(start_idx..end_idx)
            .all(|&(_, load)| load == baseline)
            .then_some(baseline)
    }
}

/// Shared mutable worker state preserved across same-URL replacements.
#[derive(Debug)]
pub struct WorkerRuntime {
    status: AtomicU8,
    cache_trace_epochs_valid: AtomicBool,
    consecutive_failures: AtomicUsize,
    consecutive_successes: AtomicUsize,
    total_pending_probes: AtomicUsize,
    load_counter: AtomicUsize,
    /// Lazily enabled when load monitoring reads sample-time baselines; dark
    /// fleets skip the mutex and clock behind one atomic check.
    load_timeline_enabled: AtomicBool,
    load_timeline: Mutex<LoadTimeline>,
    /// Bootstrap rooms the PD admission gate has claimed on this worker and
    /// not yet released. Separate from `load_counter` because admission must
    /// *claim* against the engine's running window rather than read it: two
    /// dispatches that both saw the last free slot would both send, which is
    /// the over-window burst the gate exists to prevent. Lives here so a
    /// same-URL replacement inherits the rooms the engine still holds.
    pd_admitted: AtomicUsize,
    /// Rooms the places in `pd_queue` are waiting for, kept beside the
    /// claimed rooms so a selection can read what the window has left for a
    /// newcomer with two atomic loads and no queue lock. Updated only under
    /// the queue's lock, with the place that takes or gives it back.
    pd_waiting_rooms: AtomicUsize,
    /// The dispatches waiting at the PD admission gate for this worker's
    /// rooms, oldest first, so a room that frees goes to the one that has
    /// waited longest for it (see [`Self::pd_enqueue`]), each with the
    /// notifier its wait sleeps on. Kept with the rooms rather than in a
    /// registry of its own: the order lives and dies with the worker, and a
    /// same-URL replacement inherits it with them.
    pd_queue: Mutex<PdQueue>,
    processed_counter: AtomicUsize,
    worker_routing_key_load: WorkerRoutingKeyLoad,
    revision: AtomicU64,
    /// The revision the worker stood at when it last entered `Draining`. A
    /// removal pinned below it did not make that mark.
    drained_at: AtomicU64,
    /// Absolute overload veto. Lives here rather than in the load-snapshot map
    /// so selection reads it under the guard it already holds, and so a
    /// same-URL replacement inherits it with the rest of the shared runtime.
    overloaded: AtomicBool,
    /// Liveness veto, a [`StallReason`] as `u8` (0 = none).
    stall: AtomicU8,
    /// Set while a liveness signal of the worker waits for the manager's
    /// loop ([`Self::mark_liveness_signalled`]).
    liveness_signalled: AtomicBool,
    /// The `smg_worker_state` series last published for the worker (the
    /// series table's index plus one; 0 = none yet), so the series the
    /// worker leaves is set to zero when the next is set to one. Shared
    /// with a same-URL replacement like the facts the series summarises.
    /// Carries `BREAKER_OPEN_BIT` when the breaker is open and `STALE_BIT`
    /// when a retired instance marked it (`SERIES_MASK` isolates the series).
    published_state: AtomicU8,
    /// Serializes the publishes of the `smg_worker_state` series, from the
    /// read of the facts to the last gauge write: two publishes racing on
    /// different codes would otherwise interleave their writes and leave two
    /// series at 1, or a stale code over a fresh one.
    publish_lock: Mutex<()>,
    /// Fast-path flag paired with `pending_summaries` so uncontended unlocks skip `ArcSwap::load`.
    has_pending_summaries: AtomicBool,
    routing_summaries: Mutex<RoutingSummaries>,
    pending_summaries: ArcSwapOption<PendingSummary>,
    /// Last successful contact and last token or completion, in
    /// [`super::health::liveness::now_ms`] milliseconds.
    last_contact_ms: AtomicU64,
    last_token_ms: AtomicU64,
    /// Waiting-queue depth from the previous load report.
    last_waiting_reqs: AtomicI64,
    /// A transport failure happened since the last contact.
    transport_failed: AtomicBool,
    /// The worker's KV-event stream has pushed a load record: silence is
    /// then judged by the stream's cadence (see [`super::health::liveness`]).
    /// A load monitor's stop takes the mark off.
    pushed_loads: AtomicBool,
    /// The latest pushed load record reports the engine silent on its
    /// in-flight requests past the wedge bound (see [`super::health::liveness`]).
    engine_stalled: AtomicBool,
    /// In-flight count at the previous liveness sweep.
    last_load_sample: AtomicUsize,
    /// Woken on every contact, so a loop backing off from this worker (the
    /// KV event subscriber) retries the moment the worker is heard from.
    contact_wake: Arc<Notify>,
    /// When the worker last became routable (promoted to Ready, or a liveness
    /// veto cleared), in [`super::health::liveness::now_ms`] milliseconds.
    admitted_at_ms: AtomicU64,
    /// The warm-up slice's baseline: the admission it was taken for and the
    /// blocks the index held for the worker then (see [`Self::warmup_growth`]).
    warmup_base_admitted_ms: AtomicU64,
    warmup_base_blocks: AtomicUsize,
    /// Clock before which this thin worker, with requests in flight, takes
    /// no further diverted hit.
    divert_until_ms: AtomicU64,
    /// When the current run of in-flight requests began (the load counter
    /// left zero), in [`super::health::liveness::now_ms`] milliseconds; zero while
    /// idle. The no-progress clock of the wedged rule starts here, not at
    /// registration or the last token before an idle spell.
    busy_since_ms: AtomicU64,
    /// Requests in flight whose responses the gateway sees one by one (see
    /// [`Self::tracked_load`]).
    tracked_in_flight: AtomicUsize,
    /// Open streams that have produced a token or completion (see
    /// [`Worker::output_silence`]).
    producing_streams: AtomicUsize,
    /// The prefill book: pending prompt tokens, the busy interval and the
    /// rate window, moved together under one lock so a request's end and
    /// another's start cannot race the interval away (see [`PrefillBook`]).
    prefill: Mutex<PrefillBook>,
    /// Fast-path flag: true while at least one [`WorkerLoadObserver`] is
    /// registered, so workers without observers pay one `Acquire` load on load
    /// changes.
    has_load_observers: AtomicBool,
    /// Lock-free snapshot of active load observers.
    load_observers: ArcSwapOption<Box<[LoadObserverEntry]>>,
    /// Serializes observer registration and unregistration and mints entry ids.
    load_observers_write: Mutex<u64>,
    kv_events: OnceLock<Box<KvEventStats>>,
}

/// Prefill rate assumed for a worker that has not shown one yet: slow enough
/// that a cold engine handed a burst of long prompts is not called wedged
/// before it can have answered (10k tokens/s is a small model on a modest
/// GPU; a current datacenter GPU prefills 8B weights at ~90k).
pub(crate) const COLD_PREFILL_TOKENS_PER_SEC: u64 = 10_000;

/// First tokens are summed over windows at least this long before they make
/// a rate sample, so the sample is the engine's aggregate throughput and not
/// one request's time to first token (which includes its wait in the batch).
const PREFILL_WINDOW_MS: u64 = 1_000;

/// The busy time the busy-time average behind the prefill rate holds (see
/// [`PrefillBook`]): past it, the average's tokens and busy time are scaled
/// back to it together, so older windows weigh less as the engine works on.
/// Long enough to hold the prefill of prompts answered together (long
/// prompts prefilled side by side for many seconds; the longer their
/// prefill against the span, the further their answers lift the average
/// above the engine's throughput), short enough that a slow spell (a kernel
/// the engine built) fades within a minute or two of busy time.
///
/// That fade is the price of the cap, on every worker whose prefill is
/// timed and in every rule that reads its rate (the pile rule's bound, the
/// engine-reported allowance, the PD sides' bounds): after a slow spell the
/// rate climbs back at the average's pace, not the halved sample's, in
/// about 50 s of busy time from half the engine's throughput to within a
/// tenth of it, where the halved sample took three windows. Counted in busy
/// time, the climb is longer on the clock on a lightly loaded worker (over
/// three minutes, busy a quarter of the time). Meanwhile those bounds give
/// the engine more time than it needs, never past their 120 s cap: patience,
/// where an overestimate fails healthy requests.
const PREFILL_AVERAGE_SPAN_MS: u64 = 30_000;

/// The prefill books of one worker: what is pending, how long the engine
/// has been prefilling, and the rate window. One struct under one lock, so
/// that a request's end racing another's start cannot lose the busy
/// interval (a lost interval would leave the window open for good on a
/// worker that never drains, and its rate stale). A handoff a decode side
/// showed is evidence for the prefill side rule only.
///
/// The rate is measured over busy time only: time with timed prompt tokens
/// pending on the worker (overlapping prompts share one interval), banked
/// when the last of them ends. First tokens are summed over windows of at
/// least [`PREFILL_WINDOW_MS`] of busy time, and a window closes at the
/// first token that completes it, whether or not the pending count ever
/// touches zero: a worker that is never idle still updates its rate at
/// every first token past a second of prefill.
///
/// Each window's sample halves into the estimate, which never exceeds the
/// busy-time average: the tokens of the windows that made samples over
/// their busy time, scaled back together to [`PREFILL_AVERAGE_SPAN_MS`] of
/// it once they hold more. A window counts the first tokens that came back
/// in it, and their prompts may have been prefilled in the windows before:
/// prompts answered together (a batch the engine finishes at once, long
/// prompts prefilled side by side) leave the windows that timed their
/// prefill short of their tokens and put them in the window they come back
/// in, a second or so long. Halved into the estimate, that window's sample
/// put it at several times the engine's throughput (over four times, for
/// two 90k prompts answered together after 10 s beside a 2k prompt a
/// second), and every bound read from it short of the prefill it allows
/// for: a prefill side's request failed while the engine was still
/// prefilling. The average divides those tokens by the busy time that held
/// their prefill, as far as it still holds that time: until the book has
/// held the span, it never exceeds the engine's throughput. Once older
/// windows are scaled back, a prefill's busy time weighs less than the
/// tokens it comes back with, and the average reads above the throughput
/// by a margin that grows with the prefill's length against the span. On a
/// book that has held the span: 4% for the pair above, a quarter for two
/// 245k prompts prefilled side by side for 27 s, over four fifths for four
/// of them (55 s), where the halved sample read the same shapes at 4.6 to
/// 24.6 times. An engine that slows down still pulls the estimate down at
/// its next sample.
///
/// Only the prompts whose first token the gateway will see (streaming
/// generations) are timed. A non-streaming generation answers once, at its
/// end, so its prompt stays pending through its whole decode: it counts in
/// the backlog (the engine prefills it before anything dispatched behind it
/// streams) but opens no busy interval and makes no sample, or the idle
/// gaps around it would count as prefill again and its decode would be
/// timed as the prefill of its prompt.
///
/// A first token teaches the tokens the engine computed for its prompt:
/// the prompt's length less the prefix-cache hit the engine reports with
/// it (the servicers forward the engine's per-request cached-token count
/// on every chunk; one that reports none teaches the full length). Counted
/// at full length, a worker fed mostly cache hits (a multi-turn chat)
/// learned a rate many times its cold one, and a later burst of cold
/// prompts got a bound at the bare threshold: the false positive the bound
/// exists to prevent. Two things still err toward patience: the backlog
/// counts a pending prompt at full length, since its hit is known only
/// when the engine answers; and the time to first token of a mostly cached
/// prompt is the engine's step latency more than prefill, so a worker fed
/// mostly hits learns a rate below its cold one. An underestimate gives
/// way as the engine prefills cold prompts; an overestimate vetoes a
/// healthy worker, and nothing corrects it.
#[derive(Debug, Default)]
struct PrefillBook {
    /// Prompt tokens dispatched to the worker and not yet answered with a
    /// first token or, for a non-streaming generation, with its one answer
    /// (or released by a dropped stream): the backlog.
    pending: u64,
    /// The part of `pending` whose prefill is timed: the prompts whose
    /// first token the gateway will see.
    timed: u64,
    /// Observed prefill rate in tokens per second; zero until a window of
    /// first tokens has been seen. Never above the busy-time average.
    rate_tps: u64,
    /// The busy-time average: the tokens of the windows that made samples
    /// and their busy time, scaled back together to
    /// [`PREFILL_AVERAGE_SPAN_MS`] of busy time once they hold more.
    average_tokens: u64,
    average_busy_ms: u64,
    /// Gateway clock at which the timed tokens left zero; `None` while
    /// none is pending.
    busy_since_ms: Option<u64>,
    /// Busy time banked into the open window from closed intervals. An
    /// interval closed by a release without an answer banks only the part
    /// up to the latest timed answer in it (the tokens the window holds; an
    /// untimed answer puts none in it), none of the wait after it.
    window_busy_ms: u64,
    /// First tokens' prompt tokens in the open window.
    window_tokens: u64,
    /// Gateway clock of the latest first response (or one answer) to a
    /// prompt dispatched here; zero until one.
    last_answer_ms: u64,
    /// Gateway clock of the latest answer to a timed prompt dispatched here
    /// (one whose tokens the rate window takes); zero until one. The credit
    /// an unanswered release banks stops here, not at an untimed answer:
    /// the window holds no tokens for that answer's time.
    last_timed_answer_ms: u64,
    /// Gateway clock of the latest handoff of a prompt dispatched here that
    /// a decode side showed (see [`Worker::prefill_handed_off_ago`]); zero
    /// until one. No answer: it releases no prompt, times nothing, answers
    /// no run and shows no shape.
    last_handoff_ms: u64,
    /// The prompts pending, prompt tokens to how many of that length, for
    /// the longest of them: the largest shape the engine is on.
    pending_prompts: BTreeMap<u64, u32>,
    /// The longest prompt answered with a first token (or one answer): the
    /// largest shape the engine has shown it runs; zero until one.
    longest_answered: u64,
    /// Gateway clock at which `pending` last left zero: the start of the
    /// current run of prompts waiting on the worker; zero while none is.
    run_since_ms: u64,
    /// Whether a prompt was answered since the current run began.
    run_answered: bool,
    /// How long the runs since the latest answer held prompts and ended
    /// without answering any (given up on, or dropped): silence that the
    /// idle spells between them do not erase. Zero after an answer.
    unanswered_ms: u64,
}

impl PrefillBook {
    fn started(&mut self, tokens: u64, timed: bool, now_ms: u64) {
        if tokens == 0 {
            return;
        }
        if self.pending == 0 {
            self.run_since_ms = now_ms.max(1);
            self.run_answered = false;
        }
        self.pending = self.pending.saturating_add(tokens);
        *self.pending_prompts.entry(tokens).or_insert(0) += 1;
        if !timed {
            return;
        }
        if self.timed == 0 {
            self.busy_since_ms = Some(now_ms);
        }
        self.timed = self.timed.saturating_add(tokens);
    }

    fn ended(&mut self, tokens: u64, timed: bool, cached: Option<u64>, now_ms: u64) {
        self.pending = self.pending.saturating_sub(tokens);
        self.forget_prompt(tokens);
        if cached.is_some() {
            // Two first responses can take their stamps in one order and
            // this lock in the other: the latest answer stays the latest.
            self.last_answer_ms = self.last_answer_ms.max(now_ms);
            self.longest_answered = self.longest_answered.max(tokens);
            self.run_answered = true;
            self.unanswered_ms = 0;
        }
        if self.pending == 0 && self.run_since_ms > 0 {
            // A run that ends on a release with no answer leaves the time it
            // held prompts unanswered behind, for the next run to start from.
            if cached.is_none() {
                let since = self.last_answer_ms.max(self.run_since_ms);
                self.unanswered_ms = self
                    .unanswered_ms
                    .saturating_add(now_ms.saturating_sub(since));
            }
            self.run_since_ms = 0;
        }
        if !timed {
            return;
        }
        self.timed = self.timed.saturating_sub(tokens);
        let Some(cached) = cached else {
            // A release without an answer: the engine showed nothing for it.
            // Prompts still in flight keep the interval open (their prefill
            // runs on in it); with none left it closes, banking only the part
            // up to the latest timed answer in it, whose tokens the window
            // holds, and none of the wait after that answer. An untimed
            // answer in the interval is not that mark: its one answer put no
            // tokens in the window, so the time up to it would read as
            // prefill time with nothing computed in it.
            if self.timed == 0 {
                if let Some(since) = self.busy_since_ms.take() {
                    let answered = self.last_timed_answer_ms.min(now_ms);
                    self.window_busy_ms = self
                        .window_busy_ms
                        .saturating_add(answered.saturating_sub(since));
                }
            }
            return;
        };
        self.last_timed_answer_ms = self.last_timed_answer_ms.max(now_ms);
        if tokens > 0 {
            // What the engine computed: the prompt less its cache hit.
            self.observe(tokens.saturating_sub(cached), now_ms);
        }
        if self.timed == 0 {
            if let Some(since) = self.busy_since_ms.take() {
                self.window_busy_ms = self
                    .window_busy_ms
                    .saturating_add(now_ms.saturating_sub(since));
            }
        }
    }

    /// Busy time in the open window as of `now_ms`: what is banked plus the
    /// interval still running.
    fn window_span_ms(&self, now_ms: u64) -> u64 {
        let open = self
            .busy_since_ms
            .map_or(0, |since| now_ms.saturating_sub(since));
        self.window_busy_ms.saturating_add(open)
    }

    /// Fold `tokens` computed for a prompt whose first token came back at
    /// `now_ms` into the observed rate: once the window holds
    /// [`PREFILL_WINDOW_MS`] of busy time its tokens over that time are a
    /// sample, and each sample halves into the running estimate, held at
    /// the busy-time average (see [`Self::average_with`]). A window in
    /// which the engine computed nothing (every prompt a whole cache hit)
    /// makes no sample.
    fn observe(&mut self, tokens: u64, now_ms: u64) {
        self.window_tokens = self.window_tokens.saturating_add(tokens);
        let span_ms = self.window_span_ms(now_ms);
        if span_ms < PREFILL_WINDOW_MS {
            return;
        }
        if self.window_tokens > 0 {
            let sample = self.window_tokens.saturating_mul(1000) / span_ms;
            let estimate = if self.rate_tps == 0 {
                sample
            } else {
                self.rate_tps.midpoint(sample)
            };
            let average = self.average_with(self.window_tokens, span_ms);
            self.rate_tps = estimate.min(average).max(1);
        }
        self.window_busy_ms = 0;
        self.window_tokens = 0;
        if self.busy_since_ms.is_some() {
            // Still prefilling: the next window's busy time starts here.
            self.busy_since_ms = Some(now_ms);
        }
    }

    /// Add a window of `tokens` over `busy_ms` (at least
    /// [`PREFILL_WINDOW_MS`]) to the busy-time average and return the
    /// average in tokens per second. Past [`PREFILL_AVERAGE_SPAN_MS`] of
    /// busy time both sums are then scaled back to it together: the
    /// average stands, and the windows to come weigh more against it.
    fn average_with(&mut self, tokens: u64, busy_ms: u64) -> u64 {
        self.average_tokens = self.average_tokens.saturating_add(tokens);
        self.average_busy_ms = self.average_busy_ms.saturating_add(busy_ms);
        let average = self.average_tokens.saturating_mul(1000) / self.average_busy_ms;
        if self.average_busy_ms > PREFILL_AVERAGE_SPAN_MS {
            self.average_tokens =
                self.average_tokens.saturating_mul(PREFILL_AVERAGE_SPAN_MS) / self.average_busy_ms;
            self.average_busy_ms = PREFILL_AVERAGE_SPAN_MS;
        }
        average
    }

    /// The time to prefill what is pending plus `extra` tokens at the
    /// observed rate (the cold prior until one is observed).
    fn eta(&self, extra: u64) -> Duration {
        let pending = self.pending.saturating_add(extra);
        if pending == 0 {
            return Duration::ZERO;
        }
        let rate = match self.rate_tps {
            0 => COLD_PREFILL_TOKENS_PER_SEC,
            rate => rate,
        };
        Duration::from_millis(pending.saturating_mul(1000) / rate)
    }

    /// How long before `now_ms` the latest prompt was answered; `None`
    /// until one has been.
    fn answered_ago(&self, now_ms: u64) -> Option<Duration> {
        (self.last_answer_ms > 0)
            .then(|| Duration::from_millis(now_ms.saturating_sub(self.last_answer_ms)))
    }

    /// A decode side showed a handoff at `now_ms`; an older stamp never
    /// moves the latest back.
    fn handed_off(&mut self, now_ms: u64) {
        self.last_handoff_ms = self.last_handoff_ms.max(now_ms);
    }

    /// How long before `now_ms` a decode side last showed a handoff; `None`
    /// until one has.
    fn handed_off_ago(&self, now_ms: u64) -> Option<Duration> {
        (self.last_handoff_ms > 0)
            .then(|| Duration::from_millis(now_ms.saturating_sub(self.last_handoff_ms)))
    }

    /// How long, as of `now_ms`, the current run of pending prompts has
    /// waited for its first answer, plus what earlier runs since the latest
    /// answer held prompts unanswered: the worker's silence with the spells
    /// it held nothing left out (an idle worker owes no answer). `None`
    /// while nothing is pending or once the run has had an answer.
    fn unanswered_run(&self, now_ms: u64) -> Option<Duration> {
        (self.run_since_ms > 0 && !self.run_answered).then(|| {
            Duration::from_millis(
                self.unanswered_ms
                    .saturating_add(now_ms.saturating_sub(self.run_since_ms)),
            )
        })
    }

    /// How long, as of `now_ms`, the worker's prompts have gone unanswered
    /// since its latest answer: the current run's wait while it has not
    /// answered, plus what earlier runs left ([`Self::unanswered_run`]
    /// without its idle condition, so a worker that holds nothing still
    /// reports the silence it owes). Zero after an answer, or for a worker
    /// never dispatched to.
    fn unanswered_total(&self, now_ms: u64) -> Duration {
        let run = if self.run_since_ms > 0 && !self.run_answered {
            now_ms.saturating_sub(self.run_since_ms)
        } else {
            0
        };
        Duration::from_millis(self.unanswered_ms.saturating_add(run))
    }

    /// Whether the engine is on a shape it has not shown it runs: a prompt
    /// pending here, or one of `extra` tokens about to be dispatched, longer
    /// than any answered, on a worker that has answered one. A worker that
    /// has answered nothing has shown no shape to go by.
    fn cold_shape(&self, extra: u64) -> bool {
        let longest_pending = self
            .pending_prompts
            .keys()
            .next_back()
            .copied()
            .unwrap_or(0);
        self.longest_answered > 0 && longest_pending.max(extra) > self.longest_answered
    }

    /// A prompt of `tokens` is no longer pending; one that was never booked
    /// (a release with tokens no start had) changes nothing.
    fn forget_prompt(&mut self, tokens: u64) {
        if let Some(count) = self.pending_prompts.get_mut(&tokens) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.pending_prompts.remove(&tokens);
            }
        }
    }
}

/// Outcome of trying to claim PD admission rooms immediately or join the queue.
#[derive(Debug)]
#[must_use = "a queued place goes back through `pd_dequeue`"]
pub enum PdTry {
    /// Rooms were claimed without entering the queue.
    Claimed,
    /// Rooms were not claimed immediately; the caller owns `place` until `pd_dequeue`.
    Queued {
        place: u64,
        wake: Option<Arc<Notify>>,
    },
}

/// The PD admission gate's queue on one worker (see [`Worker::pd_enqueue`]):
/// the places outstanding, oldest first, each with the rooms it needs and
/// the notifier its wait sleeps on, and the next place number to hand out. A
/// place is handed out and queued under the one lock, so the queue is always
/// in arrival order.
#[derive(Debug, Default)]
struct PdQueue {
    next: u64,
    waiting: VecDeque<PdPlace>,
    /// The fewest rooms any place in `waiting` needs, `None` only while
    /// `waiting` is empty. Maintained by [`Self::push`] and [`Self::remove`].
    min_rooms: Option<usize>,
}

#[derive(Debug)]
struct PdPlace {
    place: u64,
    rooms: usize,
    wake: Arc<Notify>,
}

impl PdQueue {
    fn push(&mut self, rooms: usize) -> (u64, Arc<Notify>) {
        let place = self.next;
        self.next += 1;
        let wake = Arc::new(Notify::new());
        self.waiting.push_back(PdPlace {
            place,
            rooms,
            wake: Arc::clone(&wake),
        });
        self.min_rooms = Some(self.min_rooms.map_or(rooms, |min| min.min(rooms)));
        (place, wake)
    }

    fn remove(&mut self, place: u64) -> Option<(usize, Vec<Arc<Notify>>)> {
        let mut fewest_ahead: Option<usize> = None;
        let mut found = None;
        for (idx, waiting) in self.waiting.iter().enumerate() {
            if waiting.place == place {
                let could_claim = fewest_ahead.is_none_or(|fewest| waiting.rooms < fewest);
                found = Some((idx, could_claim));
                break;
            }
            fewest_ahead = Some(fewest_ahead.map_or(waiting.rooms, |min| min.min(waiting.rooms)));
        }
        let (at, could_claim) = found?;
        let rooms = self.waiting.remove(at).map_or(0, |gone| gone.rooms);
        if could_claim {
            let (wakes, min_rooms) = self.claimable_wakes_and_min();
            self.min_rooms = min_rooms;
            Some((rooms, wakes))
        } else {
            Some((rooms, Vec::new()))
        }
    }

    /// Whether `place` may claim: no older place needs as few rooms as it
    /// does, or fewer. Requests of a size are served in arrival order, and a
    /// request that needs more rooms than the ones behind it never idles the
    /// window waiting for them to free all at once: they pass it, and it
    /// claims when its rooms are free together, as it did before the queue
    /// existed. A place that is not queued may not claim.
    fn may_claim(&self, place: u64) -> bool {
        let mut fewest_ahead: Option<usize> = None;
        for waiting in &self.waiting {
            if waiting.place == place {
                return fewest_ahead.is_none_or(|fewest| waiting.rooms < fewest);
            }
            fewest_ahead = Some(fewest_ahead.map_or(waiting.rooms, |min| min.min(waiting.rooms)));
        }
        false
    }

    fn may_claim_newcomer(&self, rooms: usize) -> bool {
        self.min_rooms.is_none_or(|min| rooms < min)
    }

    /// The notifiers of the places that may claim now (see
    /// [`Self::may_claim`]): the front, and behind it each place that needs
    /// fewer rooms than every place ahead of it. Woken when rooms are
    /// released and when one of them leaves; the others have nothing to try.
    /// Also returns the minimum `rooms` across the queue (`None` when empty).
    fn claimable_wakes_and_min(&self) -> (Vec<Arc<Notify>>, Option<usize>) {
        let mut fewest_ahead: Option<usize> = None;
        let mut wakes = Vec::new();
        for waiting in &self.waiting {
            if fewest_ahead.is_none_or(|fewest| waiting.rooms < fewest) {
                wakes.push(Arc::clone(&waiting.wake));
                fewest_ahead = Some(waiting.rooms);
            }
        }
        (wakes, fewest_ahead)
    }
}

impl WorkerRuntime {
    pub fn new(url: &str, initial_status: WorkerStatus) -> Self {
        Self {
            status: AtomicU8::new(initial_status as u8),
            cache_trace_epochs_valid: AtomicBool::new(!matches!(
                initial_status,
                WorkerStatus::NotReady | WorkerStatus::Failed
            )),
            consecutive_failures: AtomicUsize::new(0),
            consecutive_successes: AtomicUsize::new(0),
            total_pending_probes: AtomicUsize::new(0),
            load_counter: AtomicUsize::new(0),
            load_timeline_enabled: AtomicBool::new(false),
            load_timeline: Mutex::new(LoadTimeline::default()),
            pd_admitted: AtomicUsize::new(0),
            pd_waiting_rooms: AtomicUsize::new(0),
            pd_queue: Mutex::new(PdQueue::default()),
            processed_counter: AtomicUsize::new(0),
            worker_routing_key_load: WorkerRoutingKeyLoad::new(url),
            revision: AtomicU64::new(0),
            drained_at: AtomicU64::new(0),
            overloaded: AtomicBool::new(false),
            stall: AtomicU8::new(0),
            liveness_signalled: AtomicBool::new(false),
            published_state: AtomicU8::new(0),
            publish_lock: Mutex::new(()),
            has_pending_summaries: AtomicBool::new(false),
            routing_summaries: Mutex::new(RoutingSummaries::default()),
            pending_summaries: ArcSwapOption::empty(),
            last_contact_ms: AtomicU64::new(super::health::liveness::now_ms()),
            last_token_ms: AtomicU64::new(super::health::liveness::now_ms()),
            last_waiting_reqs: AtomicI64::new(0),
            transport_failed: AtomicBool::new(false),
            pushed_loads: AtomicBool::new(false),
            engine_stalled: AtomicBool::new(false),
            last_load_sample: AtomicUsize::new(0),
            contact_wake: Arc::new(Notify::new()),
            admitted_at_ms: AtomicU64::new(super::health::liveness::now_ms()),
            warmup_base_admitted_ms: AtomicU64::new(u64::MAX),
            warmup_base_blocks: AtomicUsize::new(0),
            divert_until_ms: AtomicU64::new(0),
            busy_since_ms: AtomicU64::new(0),
            tracked_in_flight: AtomicUsize::new(0),
            producing_streams: AtomicUsize::new(0),
            prefill: Mutex::new(PrefillBook::default()),
            has_load_observers: AtomicBool::new(false),
            load_observers: ArcSwapOption::empty(),
            load_observers_write: Mutex::new(0),
            kv_events: OnceLock::new(),
        }
    }

    pub fn note_admitted(&self) {
        self.admitted_at_ms
            .store(super::health::liveness::now_ms(), Ordering::Relaxed);
    }

    pub fn admitted_age(&self) -> Duration {
        Self::age_of(self.admitted_at_ms.load(Ordering::Relaxed))
    }

    pub fn divert_until_ms(&self) -> u64 {
        self.divert_until_ms.load(Ordering::Relaxed)
    }

    pub fn note_diverted(&self, until_ms: u64) {
        self.divert_until_ms.store(until_ms, Ordering::Relaxed);
    }

    /// Blocks the index has gained for the worker since its current admission.
    /// The index size itself is no measure of a returned worker's cache: a
    /// restarted engine's stale blocks stay indexed until its first batch
    /// reveals the restart, and an engine that gets no request sends no batch,
    /// so the stale count would end the warm-up meant to break that circle.
    /// The baseline is the count first seen for the current admission, and
    /// drops to zero when the index was cleared underneath (the count went
    /// down). Two racing callers may both take the same baseline; nothing
    /// worse.
    pub fn warmup_growth(&self, indexed: usize) -> usize {
        let admitted = self.admitted_at_ms.load(Ordering::Relaxed);
        if self.warmup_base_admitted_ms.load(Ordering::Relaxed) != admitted {
            self.warmup_base_admitted_ms
                .store(admitted, Ordering::Relaxed);
            self.warmup_base_blocks.store(indexed, Ordering::Relaxed);
            return 0;
        }
        let base = self.warmup_base_blocks.load(Ordering::Relaxed);
        if indexed < base {
            self.warmup_base_blocks.store(0, Ordering::Relaxed);
            return indexed;
        }
        indexed - base
    }

    // ── Liveness ────────────────────────────────────────────────────

    pub fn note_transport_failure(&self) {
        self.transport_failed.store(true, Ordering::Relaxed);
    }

    pub fn transport_failure_pending(&self) -> bool {
        self.transport_failed.load(Ordering::Relaxed)
    }

    pub fn stall_reason(&self) -> Option<StallReason> {
        StallReason::from_u8(self.stall.load(Ordering::Acquire))
    }

    /// Set or clear the veto; `true` when it changed.
    pub fn set_stall(&self, reason: Option<StallReason>) -> bool {
        let next = reason.map_or(0, |reason| reason as u8);
        self.stall.swap(next, Ordering::AcqRel) != next
    }

    /// Mark that a liveness signal of the worker waits for the manager's
    /// loop; `true` when none did, which is when the caller sends one. So
    /// at most one such signal waits per worker, however often the veto
    /// moves and whether or not a loop reads the channel.
    pub(crate) fn mark_liveness_signalled(&self) -> bool {
        !self.liveness_signalled.swap(true, Ordering::AcqRel)
    }

    /// The loop took the liveness signal: the next move of the veto signals
    /// again. The loop calls it before its sink reads the veto, and it is a
    /// swap, so it reads the mark's last write. A move that marked ahead of
    /// it is ordered ahead of the sink's read, and a move behind it finds no
    /// mark and signals again. So no move is lost.
    pub(crate) fn liveness_signal_taken(&self) {
        self.liveness_signalled.swap(false, Ordering::AcqRel);
    }

    /// The code of the `smg_worker_state` series published last (0 when
    /// none was), with the stale bit (`STALE_BIT`) set when a retired
    /// instance marked it and `BREAKER_OPEN_BIT` when the breaker is open.
    pub fn published_state(&self) -> u8 {
        self.published_state.load(Ordering::Acquire)
    }

    /// Classify the last published routing state for O(1) pool-level checks.
    #[inline]
    pub fn published_routing(&self) -> PublishedRouting {
        classify_published_state(self.published_state())
    }

    /// Number of live [`PoolRoutingSummary`] observers currently attached to this runtime.
    #[cfg(any(test, feature = "test-util"))]
    pub fn live_routing_summary_count(&self) -> usize {
        let mut summaries = self.routing_summaries.lock();
        self.drain_pending(&mut summaries);
        let count = summaries
            .inline
            .iter()
            .flatten()
            .chain(&summaries.overflow)
            .filter(|(w, _)| w.strong_count() > 0)
            .count();
        self.unlock_and_drain(summaries);
        count
    }

    /// Number of live [`PoolRoutingSummary`] observers currently stored past the inline slots.
    #[cfg(any(test, feature = "test-util"))]
    pub fn routing_summary_overflow_len(&self) -> usize {
        let mut summaries = self.routing_summaries.lock();
        self.drain_pending(&mut summaries);
        let count = summaries
            .overflow
            .iter()
            .filter(|(w, _)| w.strong_count() > 0)
            .count();
        self.unlock_and_drain(summaries);
        count
    }

    /// Hold the `routing_summaries` mutex so a test can verify a path does not lock it.
    #[cfg(any(test, feature = "test-util"))]
    pub fn lock_routing_summaries_for_test(&self) -> impl Drop + '_ {
        struct Guard<'a>(&'a WorkerRuntime, Option<MutexGuard<'a, RoutingSummaries>>);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                if let Some(guard) = self.1.take() {
                    self.0.unlock_and_drain(guard);
                }
            }
        }
        Guard(self, Some(self.routing_summaries.lock()))
    }

    #[inline]
    fn drain_pending(&self, summaries: &mut RoutingSummaries) {
        if self.has_pending_summaries.load(Ordering::Relaxed) {
            self.drain_pending_slow(summaries);
        }
    }

    #[cold]
    #[inline(never)]
    fn drain_pending_slow(&self, summaries: &mut RoutingSummaries) {
        summary_hook(15);
        // Acquire pairs with every producer's Release RMW sequence on `has_pending_summaries`.
        self.has_pending_summaries.swap(false, Ordering::Acquire);
        let Some(mut node) = self.pending_summaries.swap(None) else {
            return;
        };
        let state = classify_published_state(self.published_state.load(Ordering::Relaxed));
        loop {
            if let Some(summary) = node.observer.upgrade() {
                let _ = summaries.push(&summary);
                summary.counts[state as usize].fetch_add(1, Ordering::AcqRel);
                summary.complete_init_step();
            }
            let Some(next) = node.next.as_ref().cloned() else {
                break;
            };
            node = next;
        }
    }

    #[inline]
    fn unlock_and_drain<'a>(&'a self, mut guard: MutexGuard<'a, RoutingSummaries>) {
        loop {
            self.drain_pending(&mut guard);
            summary_hook(13);
            drop(guard);
            fence(Ordering::SeqCst);
            if !self.has_pending_summaries.load(Ordering::Relaxed) {
                return;
            }
            let Some(next) = self.routing_summaries.try_lock() else {
                return;
            };
            guard = next;
        }
    }

    fn attach_routing_summary(
        &self,
        summary: &Arc<PoolRoutingSummary>,
    ) -> Option<PublishedRouting> {
        if let Some(mut guard) = self.routing_summaries.try_lock() {
            let replaced = guard.push(summary);
            let code = self.published_state.load(Ordering::Relaxed);
            self.unlock_and_drain(guard);
            drop(replaced);
            return Some(classify_published_state(code));
        }
        self.attach_routing_summary_deferred(summary);
        None
    }

    #[cold]
    #[inline(never)]
    fn attach_routing_summary_deferred(&self, summary: &Arc<PoolRoutingSummary>) {
        summary.pending_init.fetch_add(1, Ordering::Relaxed);
        let observer = Arc::downgrade(summary);
        self.pending_summaries.rcu(|head| {
            Some(Arc::new(PendingSummary {
                observer: observer.clone(),
                next: head.as_ref().cloned(),
            }))
        });
        summary_hook(14);
        // Release RMW preserves C++20 release sequences across concurrent producers.
        self.has_pending_summaries.swap(true, Ordering::Release);
        fence(Ordering::SeqCst);
        if let Some(guard) = self.routing_summaries.try_lock() {
            self.unlock_and_drain(guard);
        }
    }

    fn update_published_state(&self, next: impl FnOnce(u8) -> Option<u8>) -> u8 {
        let mut summaries = self.routing_summaries.lock();
        let previous = self.published_state.load(Ordering::Relaxed);
        let Some(code) = next(previous) else {
            self.unlock_and_drain(summaries);
            return previous;
        };
        let (before, after) = (
            classify_published_state(previous),
            classify_published_state(code),
        );
        let store = || self.published_state.store(code, Ordering::Release);
        if before == after {
            store();
        } else {
            summaries.notify(before, after, store);
        }
        PUBLISHED_WORD.0.fetch_add(1, Ordering::AcqRel);
        self.unlock_and_drain(summaries);
        previous
    }

    /// Mark the published code stale (the `STALE_BIT`). Called under
    /// [`Self::publish_lock`], so it lands before or after a whole publish.
    /// A mark that changes the code updates attached summaries and moves the
    /// process's word ([`published_word`]).
    pub fn mark_published_stale(&self) {
        self.update_published_state(|prev| (prev & STALE_BIT == 0).then_some(prev | STALE_BIT));
    }

    /// Remember `code` as the published `smg_worker_state` series; the code
    /// published before it comes back (0 when none was). Called under
    /// [`Self::publish_lock`]. A code that differs from the one before it
    /// updates attached summaries and moves the process's word
    /// ([`published_word`]), after the code is written: a reader that finds
    /// the word unmoved has missed no code.
    pub fn swap_published_state(&self, code: u8) -> u8 {
        self.update_published_state(|prev| (prev != code).then_some(code))
    }

    /// The lock a publish of the `smg_worker_state` series holds from the
    /// read of the facts to its last gauge write.
    pub fn publish_lock(&self) -> MutexGuard<'_, ()> {
        self.publish_lock.lock()
    }

    pub fn note_contact(&self) {
        self.last_contact_ms
            .store(super::health::liveness::now_ms(), Ordering::Relaxed);
        self.transport_failed.store(false, Ordering::Relaxed);
        self.contact_wake.notify_one();
    }

    pub fn note_token_progress(&self) {
        self.note_token_progress_at(super::health::liveness::now_ms());
    }

    /// [`Self::note_token_progress`] at `now` on the gateway clock.
    pub fn note_token_progress_at(&self, now: u64) {
        // The stamps are millisecond stamps and the wake keeps one permit, so
        // a token within the millisecond of the previous one has nothing to
        // record: it leaves with one plain load. Every stream of the worker
        // reports here for every token, from whichever core runs it; the
        // three stores and the notifier's compare-exchange would otherwise
        // bounce the worker's cache lines between cores once per token.
        if self.last_token_ms.load(Ordering::Relaxed) == now
            && !self.transport_failed.load(Ordering::Relaxed)
        {
            return;
        }
        self.last_token_ms.store(now, Ordering::Relaxed);
        self.last_contact_ms.store(now, Ordering::Relaxed);
        self.transport_failed.store(false, Ordering::Relaxed);
        self.contact_wake.notify_one();
    }

    /// The notifier [`Self::note_contact`] fires; `notify_one` semantics, so
    /// a contact that happens before anyone waits is not lost.
    pub fn contact_wake(&self) -> Arc<Notify> {
        Arc::clone(&self.contact_wake)
    }

    pub fn contact_age(&self) -> Duration {
        Self::age_of(self.last_contact_ms.load(Ordering::Relaxed))
    }

    pub fn note_load_record(&self) {
        self.pushed_loads.store(true, Ordering::Relaxed);
    }

    /// The monitor that took this worker's load records stopped: the worker
    /// reads as one whose stream never pushed, until that stream's next
    /// record ([`Self::note_load_record`]).
    pub(crate) fn forget_load_records(&self) {
        self.pushed_loads.store(false, Ordering::Relaxed);
    }

    pub fn pushes_load_records(&self) -> bool {
        self.pushed_loads.load(Ordering::Relaxed)
    }

    fn kv_stats(&self) -> &KvEventStats {
        self.kv_events.get_or_init(Box::default)
    }

    pub fn init_kv_event_stats(&self, events: bool) {
        self.kv_stats().init(events);
    }

    pub fn clear_kv_event_subscription(&self) {
        if let Some(stats) = self.kv_events.get() {
            stats.clear_subscription();
        }
    }

    pub fn set_kv_events_unavailable(&self, unavailable: bool) {
        self.kv_stats().set_unavailable(unavailable);
    }

    pub fn record_kv_event_batch(&self, disposition: KvBatchDisposition) {
        self.kv_stats().record_batch(disposition);
    }

    pub fn record_kv_event_resync(&self, reason: ResyncReason) {
        self.kv_stats().record_resync(reason);
    }

    pub fn record_kv_event_gap(&self, outcome: KvGapOutcome, missed: u64) {
        self.kv_stats().record_gap(outcome, missed);
    }

    pub fn record_kv_event_missed_batches(&self, missed: u64) {
        self.kv_stats().record_missed_batches(missed);
    }

    pub fn record_kv_event_stream_error(&self, code: tonic::Code) {
        self.kv_stats().record_stream_error(code);
    }

    pub fn kv_event_totals(&self) -> Option<KvEventTotals> {
        self.kv_events.get().map(|stats| stats.totals())
    }

    pub fn note_engine_stall(&self, stalled: bool) {
        self.engine_stalled.store(stalled, Ordering::Relaxed);
    }

    pub fn engine_stalled(&self) -> bool {
        self.engine_stalled.load(Ordering::Relaxed)
    }

    /// Time without a token or completion, counted from the later of the last
    /// one and the start of the current run of in-flight requests: a worker
    /// that was idle (or just registered) has nothing to show progress on
    /// until something is dispatched to it.
    pub fn token_progress_age(&self) -> Duration {
        Self::age_of(self.progress_reference_ms())
    }

    /// The stamp [`Self::token_progress_age`] counts from.
    pub fn progress_reference_ms(&self) -> u64 {
        self.last_token_ms
            .load(Ordering::Relaxed)
            .max(self.busy_since_ms.load(Ordering::Relaxed))
    }

    // ── Prefill backlog (the wedged rule's bound) ───────────────────

    pub fn note_prefill_started(&self, tokens: u64, timed: bool) {
        self.note_prefill_started_at(tokens, timed, super::health::liveness::now_ms().max(1));
    }

    /// [`Self::note_prefill_started`] at `now_ms` on the gateway clock.
    pub fn note_prefill_started_at(&self, tokens: u64, timed: bool, now_ms: u64) {
        self.prefill.lock().started(tokens, timed, now_ms);
    }

    pub fn note_prefill_ended(&self, tokens: u64, timed: bool, cached: Option<u64>) {
        self.note_prefill_ended_at(
            tokens,
            timed,
            cached,
            super::health::liveness::now_ms().max(1),
        );
    }

    /// [`Self::note_prefill_ended`] at `now_ms` on the gateway clock.
    pub fn note_prefill_ended_at(
        &self,
        tokens: u64,
        timed: bool,
        cached: Option<u64>,
        now_ms: u64,
    ) {
        self.prefill.lock().ended(tokens, timed, cached, now_ms);
    }

    pub fn prefill_rate_tps(&self) -> u64 {
        self.prefill.lock().rate_tps
    }

    pub fn prefill_backlog(&self) -> Duration {
        self.prefill.lock().eta(0)
    }

    pub fn prefill_eta(&self, tokens: u64) -> Duration {
        self.prefill.lock().eta(tokens)
    }

    pub fn prefill_answered_ago(&self) -> Option<Duration> {
        self.prefill_answered_ago_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_answered_ago`] as of `now_ms` on the gateway clock.
    pub fn prefill_answered_ago_at(&self, now_ms: u64) -> Option<Duration> {
        self.prefill.lock().answered_ago(now_ms)
    }

    /// A decode side showed a handoff of this worker's (see
    /// [`Worker::note_prefill_handoff`]): stamped apart from the answers.
    pub fn note_prefill_handoff(&self) {
        self.note_prefill_handoff_at(super::health::liveness::now_ms().max(1));
    }

    /// [`Self::note_prefill_handoff`] at `now_ms` on the gateway clock.
    pub fn note_prefill_handoff_at(&self, now_ms: u64) {
        self.prefill.lock().handed_off(now_ms);
    }

    pub fn prefill_handed_off_ago(&self) -> Option<Duration> {
        self.prefill_handed_off_ago_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_handed_off_ago`] as of `now_ms` on the gateway clock.
    pub fn prefill_handed_off_ago_at(&self, now_ms: u64) -> Option<Duration> {
        self.prefill.lock().handed_off_ago(now_ms)
    }

    pub fn prefill_cold_shape(&self, tokens: u64) -> bool {
        self.prefill.lock().cold_shape(tokens)
    }

    pub fn prefill_unanswered_run(&self) -> Option<Duration> {
        self.prefill_unanswered_run_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_unanswered_run`] as of `now_ms` on the gateway clock.
    pub fn prefill_unanswered_run_at(&self, now_ms: u64) -> Option<Duration> {
        self.prefill.lock().unanswered_run(now_ms)
    }

    pub fn prefill_unanswered_total(&self) -> Duration {
        self.prefill_unanswered_total_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_unanswered_total`] as of `now_ms` on the gateway clock.
    pub fn prefill_unanswered_total_at(&self, now_ms: u64) -> Duration {
        self.prefill.lock().unanswered_total(now_ms)
    }

    pub fn swap_waiting_reqs(&self, waiting: i64) -> i64 {
        self.last_waiting_reqs.swap(waiting, Ordering::Relaxed)
    }

    pub fn swap_load_sample(&self, load: usize) -> usize {
        self.last_load_sample.swap(load, Ordering::Relaxed)
    }

    fn age_of(stamp_ms: u64) -> Duration {
        Duration::from_millis(super::health::liveness::now_ms().saturating_sub(stamp_ms))
    }

    // ── Lifecycle status ────────────────────────────────────────────

    pub fn status(&self) -> WorkerStatus {
        WorkerStatus::from_u8(self.status.load(Ordering::Acquire))
    }

    /// Whether the cache-trace epochs the worker's labels advertise are
    /// current: cleared when it leaves the routable states (see
    /// [`Self::set_status`]).
    pub(super) fn cache_trace_epochs_valid(&self) -> bool {
        self.cache_trace_epochs_valid.load(Ordering::Acquire)
    }

    pub fn set_status(&self, status: WorkerStatus) {
        if matches!(status, WorkerStatus::NotReady | WorkerStatus::Failed) {
            self.cache_trace_epochs_valid
                .store(false, Ordering::Release);
        }
        if status == WorkerStatus::Draining && self.status() != WorkerStatus::Draining {
            self.drained_at.store(self.revision(), Ordering::Release);
        }
        self.status.store(status as u8, Ordering::Release);
    }

    #[cfg(feature = "workflow")]
    pub(crate) fn drained_at(&self) -> u64 {
        self.drained_at.load(Ordering::Acquire)
    }

    pub fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }

    pub fn bump_revision(&self) -> u64 {
        self.revision.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Raise the revision to at least `floor`; it never goes down. A claim
    /// of a mesh import publishes the worker's key at this revision, which
    /// restarts at zero with the process, and a peer follows a publication
    /// only above the version it recorded, so the claim raises it past that
    /// version first (see `WorkerRegistry::replace_inner`).
    pub fn raise_revision_to(&self, floor: u64) {
        self.revision.fetch_max(floor, Ordering::AcqRel);
    }

    // ── Health-check counters ───────────────────────────────────────

    pub fn consecutive_failures(&self) -> usize {
        self.consecutive_failures.load(Ordering::Acquire)
    }

    pub fn consecutive_failures_increment(&self) -> usize {
        self.consecutive_failures.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn consecutive_failures_reset(&self) {
        self.consecutive_failures.store(0, Ordering::Release);
    }

    pub fn consecutive_successes_increment(&self) -> usize {
        self.consecutive_successes.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn consecutive_successes_reset(&self) {
        self.consecutive_successes.store(0, Ordering::Release);
    }

    pub fn total_pending_probes(&self) -> usize {
        self.total_pending_probes.load(Ordering::Relaxed)
    }

    pub fn total_pending_probes_increment(&self) -> usize {
        self.total_pending_probes.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn total_pending_probes_reset(&self) {
        self.total_pending_probes.store(0, Ordering::Relaxed);
    }

    // ── Load counter ────────────────────────────────────────────────

    pub fn load(&self) -> usize {
        self.load_counter.load(Ordering::Acquire)
    }

    /// Enable bounded transition recording and seed an anchor if empty.
    ///
    /// Samples older than the anchor return `None` from [`Self::load_at_window`].
    /// Synchronizes with `load_counter` RMWs via `SeqCst` (flag published under
    /// the lock before reading the counter; counter RMW precedes reading the
    /// flag) so no racing update is missed.
    pub fn enable_load_timeline(&self) {
        if self.load_timeline_enabled.load(Ordering::Acquire) {
            return;
        }
        let mut timeline = self.load_timeline.lock();
        if !self.load_timeline_enabled.load(Ordering::Relaxed) {
            self.load_timeline_enabled.store(true, Ordering::SeqCst);
            if timeline.entries.is_empty() {
                let load = self.load_counter.load(Ordering::SeqCst);
                timeline.record(Instant::now(), load);
            }
        }
    }

    /// Reconciled local in-flight count across `[start, end]`, or `None` when
    /// timeline recording is inactive, `start` predates retained history, or
    /// local load changed during `(start, end]`.
    pub fn load_at_window(&self, start: Instant, end: Instant) -> Option<usize> {
        if !self.load_timeline_enabled.load(Ordering::Acquire) {
            return None;
        }
        self.load_timeline.lock().load_at_window(start, end)
    }

    #[inline]
    fn maybe_record_load_transition(&self) {
        if self.load_timeline_enabled.load(Ordering::SeqCst) {
            self.record_load_transition();
        }
    }

    #[cold]
    fn record_load_transition(&self) {
        let mut timeline = self.load_timeline.lock();
        let at = Instant::now();
        let load = self.load_counter.load(Ordering::SeqCst);
        timeline.record(at, load);
    }

    pub fn increment_load(&self) {
        let prev = self.load_counter.fetch_add(1, Ordering::SeqCst);
        self.maybe_record_load_transition();
        if prev == 0 {
            self.note_busy_started();
        }
        self.notify_load_observers(true);
    }

    pub fn try_increment_load(&self, max: usize) -> bool {
        match self
            .load_counter
            .try_update(Ordering::SeqCst, Ordering::Acquire, |current| {
                current.checked_add(1).filter(|next| *next <= max)
            }) {
            Ok(0) => {
                self.maybe_record_load_transition();
                self.note_busy_started();
                self.notify_load_observers(true);
                true
            }
            Ok(_) => {
                self.maybe_record_load_transition();
                self.notify_load_observers(true);
                true
            }
            Err(_) => false,
        }
    }

    /// Registers an observer notified lock-free after every live load counter
    /// increment or decrement on this runtime (preserved across same-URL
    /// replacements that inherit this [`WorkerRuntime`]). Dropping the
    /// returned guard unregisters the observer immediately.
    #[must_use]
    pub fn register_load_observer(
        self: &Arc<Self>,
        observer: Arc<dyn WorkerLoadObserver>,
    ) -> LoadObserverGuard {
        let mut next_id = self.load_observers_write.lock();
        *next_id = next_id.wrapping_add(1);
        let id = *next_id;
        let current = self.load_observers.load();
        let mut next = Vec::with_capacity(current.as_ref().map_or(1, |s| s.len() + 1));
        if let Some(entries) = current.as_deref() {
            next.extend(entries.iter().cloned());
        }
        next.push((id, observer));
        self.load_observers
            .store(Some(Arc::new(next.into_boxed_slice())));
        self.has_load_observers.store(true, Ordering::Release);
        drop(next_id);
        LoadObserverGuard {
            runtime: Arc::downgrade(self),
            id,
        }
    }

    fn unregister_load_observer(&self, id: u64) {
        let _write = self.load_observers_write.lock();
        let current = self.load_observers.load();
        let Some(entries) = current.as_deref() else {
            self.has_load_observers.store(false, Ordering::Release);
            return;
        };
        let next: Vec<_> = entries
            .iter()
            .filter(|(entry_id, _)| *entry_id != id)
            .cloned()
            .collect();
        if next.is_empty() {
            self.has_load_observers.store(false, Ordering::Release);
            self.load_observers.store(None);
        } else {
            self.load_observers
                .store(Some(Arc::new(next.into_boxed_slice())));
        }
    }

    #[inline]
    fn notify_load_observers(&self, incremented: bool) {
        if !self.has_load_observers.load(Ordering::Acquire) {
            return;
        }
        self.notify_load_observers_slow(incremented);
    }

    #[cold]
    #[inline(never)]
    fn notify_load_observers_slow(&self, incremented: bool) {
        let snapshot = self.load_observers.load();
        let Some(entries) = snapshot.as_deref() else {
            return;
        };
        for (_, observer) in entries {
            if incremented {
                observer.on_load_incremented();
            } else {
                observer.on_load_decremented();
            }
        }
    }

    /// A tracked request started. The wedged rule's clock starts with the
    /// first of a run, so an untracked request dispatched earlier (an HTTP or
    /// a non-streaming one) cannot age the run before it begins.
    pub fn note_tracked_started(&self) {
        if self.tracked_in_flight.fetch_add(1, Ordering::Relaxed) == 0 {
            self.note_busy_started();
        }
    }
    /// [`Self::note_tracked_started`] at `now_ms`: the dispatch's instant,
    /// read once by the caller and shared with its prefill booking.
    pub fn note_tracked_started_at(&self, now_ms: u64) {
        if self.tracked_in_flight.fetch_add(1, Ordering::Relaxed) == 0 {
            self.note_busy_started_at(now_ms);
        }
    }
    pub fn note_tracked_ended(&self) {
        let _ =
            self.tracked_in_flight
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |tracked| {
                    Some(tracked.saturating_sub(1))
                });
    }
    pub fn tracked_load(&self) -> usize {
        self.tracked_in_flight.load(Ordering::Relaxed)
    }
    /// A stream from this worker produced its first token or completion.
    pub fn note_output_started(&self) {
        self.producing_streams.fetch_add(1, Ordering::Relaxed);
    }
    /// A stream that had produced output ended.
    pub fn note_output_ended(&self) {
        let _ = self
            .producing_streams
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(1))
            });
    }
    /// See [`Worker::output_silence`]: the age of the last token or
    /// completion while a stream that produced output is still open.
    pub fn output_silence(&self) -> Option<Duration> {
        (self.producing_streams.load(Ordering::Relaxed) > 0)
            .then(|| Self::age_of(self.last_token_ms.load(Ordering::Relaxed)))
    }
    /// The load counter left zero: the wedged rule's clock starts now.
    fn note_busy_started(&self) {
        self.note_busy_started_at(super::health::liveness::now_ms());
    }
    /// [`Self::note_busy_started`] at `now_ms`, a stamp the caller read.
    fn note_busy_started_at(&self, now_ms: u64) {
        self.busy_since_ms.store(now_ms.max(1), Ordering::Relaxed);
    }

    /// Saturating decrement. Returns `true` if the counter was decremented,
    /// `false` if it was already zero — callers can log when that happens.
    pub fn try_decrement_load(&self) -> bool {
        match self
            .load_counter
            .try_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                current.checked_sub(1)
            }) {
            Ok(1) => {
                self.maybe_record_load_transition();
                // Idle again: nothing in flight to wait for.
                self.busy_since_ms.store(0, Ordering::Relaxed);
                self.notify_load_observers(false);
                true
            }
            Ok(_) => {
                self.maybe_record_load_transition();
                self.notify_load_observers(false);
                true
            }
            Err(_) => false,
        }
    }

    // ── PD admission claims ─────────────────────────────────────────

    pub fn pd_admitted(&self) -> usize {
        self.pd_admitted.load(Ordering::Relaxed)
    }

    /// Rooms the places waiting in the admission queue need, in all.
    pub fn pd_waiting_rooms(&self) -> usize {
        self.pd_waiting_rooms.load(Ordering::Relaxed)
    }

    /// Claim `count` rooms, but only while the claimed total stays within
    /// `window`. All-or-nothing: a refusal claims nothing.
    pub fn try_admit_pd(&self, count: usize, window: usize) -> bool {
        self.pd_admitted
            .try_update(Ordering::AcqRel, Ordering::Acquire, |admitted| {
                admitted.checked_add(count).filter(|total| *total <= window)
            })
            .is_ok()
    }

    /// Release `count` claimed rooms, saturating at zero, and wake the waits
    /// that may claim now.
    pub fn release_pd(&self, count: usize) {
        let _ = self
            .pd_admitted
            .try_update(Ordering::AcqRel, Ordering::Acquire, |admitted| {
                Some(admitted.saturating_sub(count))
            });
        self.wake_claimable();
    }

    /// Wake the places that may claim now; the others would find nothing to
    /// do. One wakeup per such place, not one per waiter: `notify_one` keeps
    /// a permit for a wait that is between tries, so none is lost.
    fn wake_claimable(&self) {
        let wakes = self.pd_queue.lock().claimable_wakes_and_min().0;
        for wake in wakes {
            wake.notify_one();
        }
    }

    fn enqueue_locked(&self, queue: &mut PdQueue, rooms: usize) -> (u64, Arc<Notify>) {
        let queued = queue.push(rooms);
        self.pd_waiting_rooms.fetch_add(rooms, Ordering::Relaxed);
        queued
    }

    /// Claim `rooms` without queueing when no older waiter needs as few rooms.
    #[must_use]
    pub fn pd_try_claim_immediate(&self, rooms: usize, window: usize) -> bool {
        let queue = self.pd_queue.lock();
        queue.may_claim_newcomer(rooms) && self.try_admit_pd(rooms, window)
    }

    /// Claim `rooms` immediately if unblocked, or enqueue under the same lock.
    ///
    /// A returned [`PdTry::Queued`] place must go back through [`Self::pd_dequeue`].
    pub fn pd_try_admit_or_enqueue(&self, rooms: usize, window: usize) -> PdTry {
        let mut queue = self.pd_queue.lock();
        if queue.may_claim_newcomer(rooms) && self.try_admit_pd(rooms, window) {
            PdTry::Claimed
        } else {
            let (place, wake) = self.enqueue_locked(&mut queue, rooms);
            PdTry::Queued {
                place,
                wake: Some(wake),
            }
        }
    }

    /// Join the admission queue at the back, needing `rooms`; the place comes
    /// back through [`Self::pd_dequeue`] on every way out of the wait.
    pub fn pd_enqueue(&self, rooms: usize) -> u64 {
        self.enqueue_locked(&mut self.pd_queue.lock(), rooms).0
    }

    /// Whether `place` may claim: no older place still waiting needs as few
    /// rooms as it does, or fewer (see `PdQueue::may_claim`).
    pub fn pd_may_claim(&self, place: u64) -> bool {
        self.pd_queue.lock().may_claim(place)
    }

    /// Leave the queue from wherever the place is: after a claim or the shed,
    /// or when a dispatch stops waiting early. The places behind move up; a
    /// place already gone is a no-op. Only a place that could claim held any
    /// other back, so only then are the places that may claim now woken. The
    /// scans are linear in the queue, which holds only the dispatches waiting
    /// on this worker now.
    pub fn pd_dequeue(&self, place: u64) {
        let wakes = {
            let mut queue = self.pd_queue.lock();
            let Some((rooms, wakes)) = queue.remove(place) else {
                return;
            };
            let _ =
                self.pd_waiting_rooms
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |waiting| {
                        Some(waiting.saturating_sub(rooms))
                    });
            wakes
        };
        for wake in wakes {
            wake.notify_one();
        }
    }

    /// The notifier of `place` (see [`Worker::pd_wake`]); `None` once the
    /// place is given back.
    pub fn pd_wake(&self, place: u64) -> Option<Arc<Notify>> {
        self.pd_queue
            .lock()
            .waiting
            .iter()
            .find(|waiting| waiting.place == place)
            .map(|waiting| Arc::clone(&waiting.wake))
    }

    // ── Routing-key load ────────────────────────────────────────────

    pub fn routing_key_load(&self) -> usize {
        self.worker_routing_key_load.value()
    }

    pub fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.worker_routing_key_load.key_inflight(routing_key)
    }

    pub fn increment_routing_key_load(&self, routing_key: &str) {
        self.worker_routing_key_load.increment(routing_key);
    }

    pub fn decrement_routing_key_load(&self, routing_key: &str) {
        self.worker_routing_key_load.decrement(routing_key);
    }

    // ── Processed-request counter ───────────────────────────────────

    pub fn processed_requests(&self) -> usize {
        self.processed_counter.load(Ordering::Relaxed)
    }

    pub fn increment_processed(&self) {
        self.processed_counter.fetch_add(1, Ordering::Relaxed);
    }

    pub fn is_overloaded(&self) -> bool {
        self.overloaded.load(Ordering::Relaxed)
    }

    /// Returns `true` when the flag transitioned, so the caller can move the
    /// per-model counters and gauge exactly once per edge.
    pub fn set_overloaded(&self, overloaded: bool) -> bool {
        self.overloaded.swap(overloaded, Ordering::Relaxed) != overloaded
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use tokio::time;

    use super::*;
    use crate::health::liveness::now_ms;

    #[test]
    fn a_token_within_the_stamped_millisecond_records_nothing_new_and_keeps_the_semantics() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let wake = runtime.contact_wake();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        // Whether the notifier holds a permit: `notify_one` leaves one for a
        // later waiter, so a waiter that returns within the bound found it.
        let permit = |bound_ms: u64| {
            rt.block_on(async {
                time::timeout(Duration::from_millis(bound_ms), wake.notified())
                    .await
                    .is_ok()
            })
        };

        // Two tokens inside one millisecond: the first stamps and leaves the
        // permit, the second has nothing new to record and leaves none.
        // Retried until both calls land in the same millisecond.
        let mut aligned = false;
        for _ in 0..1_000 {
            // A fresh millisecond: the runtime's own construction stamp (or the
            // previous attempt's) must not be the one the first token repeats.
            thread::sleep(Duration::from_millis(2));
            let ms = now_ms();
            runtime.note_token_progress();
            assert!(permit(50), "the first token leaves the notifier's permit");
            runtime.note_token_progress();
            if now_ms() == ms {
                aligned = true;
                break;
            }
            // The millisecond turned between the two: the second one stamped
            // and left a permit; drain it and try again.
            let _ = permit(50);
        }
        assert!(aligned, "two tokens never landed in one millisecond");
        assert!(
            !permit(10),
            "a token within the stamped millisecond leaves no new permit"
        );

        // A transport failure flagged between two tokens of one millisecond is
        // cleared by the next token all the same, and that token stamps.
        runtime.note_transport_failure();
        assert!(runtime.transport_failure_pending());
        runtime.note_token_progress();
        assert!(
            !runtime.transport_failure_pending(),
            "progress clears a transport failure, same millisecond or not"
        );
        assert!(permit(50), "the clearing token wakes the notifier");

        // Once the millisecond turns, the next token stamps again.
        let stamped = runtime.progress_reference_ms();
        thread::sleep(Duration::from_millis(3));
        runtime.note_token_progress();
        assert!(runtime.progress_reference_ms() > stamped);
        assert!(
            permit(50),
            "a token in a new millisecond wakes the notifier"
        );
    }

    #[test]
    fn a_later_answer_stamp_stays_when_an_earlier_one_is_stored_after_it() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(1_000, true, 1_000);
        runtime.note_prefill_started_at(1_000, true, 1_000);
        // The second response stamped 1_900 reaches the lock after the one
        // stamped 2_000: the answer age counts from 2_000.
        runtime.note_prefill_ended_at(1_000, true, Some(0), 2_000);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 1_900);
        assert_eq!(
            runtime.prefill_answered_ago_at(3_000),
            Some(Duration::from_millis(1_000))
        );
    }

    #[test]
    fn progress_is_counted_from_the_first_dispatch_not_registration() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let registered = runtime.progress_reference_ms();
        thread::sleep(Duration::from_millis(15));
        runtime.increment_load();
        assert!(
            runtime.progress_reference_ms() > registered,
            "the clock starts at the dispatch, not at registration"
        );
        assert!(runtime.try_decrement_load());
        assert_eq!(
            runtime.progress_reference_ms(),
            registered,
            "idle again: back to the last token"
        );
        assert!(runtime.try_increment_load(4));
        assert!(runtime.progress_reference_ms() > registered);
    }

    #[test]
    fn prefill_backlog_follows_pending_tokens_and_the_observed_rate() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
        // 128 prompts of 1,152 tokens on a worker that has shown no rate yet:
        // the cold prior, 10k tokens/s, gives the engine 14.7 s.
        runtime.note_prefill_started_at(128 * 1_152, true, 1_000);
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(14_745));
        // Their first tokens come back within 1.5 s of busy time (the window
        // closes at the first one past a second): an observed rate of ~98k
        // tokens/s replaces the prior, and nothing is pending.
        runtime.note_prefill_ended_at(64 * 1_152, true, Some(0), 1_600);
        runtime.note_prefill_ended_at(64 * 1_152, true, Some(0), 2_500);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
        assert_eq!(runtime.prefill_rate_tps(), 98_304);
        runtime.note_prefill_started_at(1_000_000, true, 3_000);
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(10_172));
        // A dropped stream releases its tokens without a rate sample.
        runtime.note_prefill_ended_at(2_000_000, true, None, 3_500);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
    }

    #[test]
    fn prefill_eta_adds_a_prompt_about_to_be_dispatched_to_the_backlog() {
        // The disaggregated prefill side's bound is read before its prompt is
        // booked: the ETA is the backlog plus that prompt, at the rate the
        // worker has shown (the cold prior until it has).
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(runtime.prefill_eta(0), Duration::ZERO);
        assert_eq!(runtime.prefill_eta(30_000), Duration::from_secs(3));
        runtime.note_prefill_started_at(20_000, true, 1_000);
        assert_eq!(runtime.prefill_eta(30_000), Duration::from_secs(5));
        assert_eq!(runtime.prefill_eta(0), runtime.prefill_backlog());
        // A measured rate (20k tokens over 1.5 s of busy time: 13,333
        // tokens/s) replaces the prior.
        runtime.note_prefill_ended_at(10_000, true, Some(0), 1_600);
        runtime.note_prefill_ended_at(10_000, true, Some(0), 2_500);
        assert_eq!(runtime.prefill_rate_tps(), 13_333);
        assert_eq!(runtime.prefill_eta(40_000), Duration::from_millis(3_000));
    }

    #[test]
    fn a_prompt_longer_than_any_answered_is_a_cold_shape_once_the_worker_has_answered_one() {
        // The wedge rule's grace for an engine building a kernel at a new
        // shape reads these books: the longest prompt answered against the
        // longest pending (or about to be dispatched).
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        // Nothing answered yet: no shape to go by, whatever is pending.
        runtime.note_prefill_started_at(8_192, true, 1_000);
        assert!(!runtime.prefill_cold_shape(0));
        assert!(!runtime.prefill_cold_shape(100_000));
        runtime.note_prefill_ended_at(8_192, true, Some(0), 2_000);
        assert!(!runtime.prefill_cold_shape(0), "nothing pending");
        // 8k answered: a 4k prompt is a shape shown, a 16k one is not,
        // pending or about to be dispatched.
        runtime.note_prefill_started_at(4_096, true, 2_000);
        assert!(!runtime.prefill_cold_shape(0));
        assert!(
            !runtime.prefill_cold_shape(8_192),
            "as long as one answered"
        );
        assert!(runtime.prefill_cold_shape(16_384), "about to be dispatched");
        runtime.note_prefill_started_at(16_384, true, 2_100);
        runtime.note_prefill_started_at(16_384, true, 2_200);
        assert!(runtime.prefill_cold_shape(0), "pending");
        // The 4k prompt's answer shows nothing new; a 16k stream dropped
        // before its first token shows nothing either, and its twin keeps
        // the shape cold; the twin's answer shows it, and the next 16k
        // prompt is a shape run.
        runtime.note_prefill_ended_at(4_096, true, Some(0), 2_500);
        assert!(runtime.prefill_cold_shape(0));
        runtime.note_prefill_ended_at(16_384, true, None, 3_000);
        assert!(runtime.prefill_cold_shape(0), "the twin is still pending");
        runtime.note_prefill_ended_at(16_384, true, Some(0), 4_000);
        assert!(!runtime.prefill_cold_shape(0), "nothing pending");
        assert!(!runtime.prefill_cold_shape(16_384), "shown");
        assert!(runtime.prefill_cold_shape(16_385));
        // A non-streaming generation's one answer shows its shape too.
        runtime.note_prefill_started_at(32_768, false, 5_000);
        assert!(runtime.prefill_cold_shape(0));
        runtime.note_prefill_ended_at(32_768, false, Some(0), 9_000);
        assert!(!runtime.prefill_cold_shape(32_768));
        // A release of tokens no start booked changes nothing.
        runtime.note_prefill_ended_at(1_000_000, true, None, 9_500);
        assert!(!runtime.prefill_cold_shape(0));
    }

    #[test]
    fn the_latest_first_response_is_stamped_on_the_worker() {
        // A prefill side past its own bound asks whether its worker answers
        // anything at all: the stamp is the latest first response to any
        // prompt dispatched there, never the drop of a stream that got none.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(
            runtime.prefill_answered_ago_at(5_000),
            None,
            "never answered"
        );
        runtime.note_prefill_started_at(256, true, 1_000);
        runtime.note_prefill_started_at(256, true, 1_000);
        runtime.note_prefill_ended_at(256, true, None, 1_500);
        assert_eq!(
            runtime.prefill_answered_ago_at(5_000),
            None,
            "a dropped stream is no answer"
        );
        runtime.note_prefill_ended_at(256, true, Some(0), 2_000);
        assert_eq!(
            runtime.prefill_answered_ago_at(5_000),
            Some(Duration::from_secs(3))
        );
        runtime.note_prefill_started_at(64, false, 6_000);
        runtime.note_prefill_ended_at(64, false, Some(0), 6_500);
        assert_eq!(
            runtime.prefill_answered_ago_at(7_000),
            Some(Duration::from_millis(500)),
            "a non-streaming generation's one answer counts too"
        );
    }

    #[test]
    fn a_handoff_is_evidence_for_the_silence_rule_and_nothing_else() {
        // A decode side's first output shows the prefill worker handed a
        // prompt off. Stamped apart from the answers, it releases no prompt,
        // times nothing, answers no run and shows no shape.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(4_096, true, 1_000);
        runtime.note_prefill_handoff_at(3_000);
        let second = Some(Duration::from_secs(1));
        assert_eq!(runtime.prefill_handed_off_ago_at(4_000), second);
        assert_eq!(runtime.prefill_answered_ago_at(4_000), None, "no answer");
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(409));
        assert_eq!(runtime.prefill_rate_tps(), 0, "nothing timed");
        assert_eq!(
            runtime.prefill_unanswered_run_at(4_000),
            Some(Duration::from_secs(3)),
            "the run still awaits its first answer"
        );
        assert!(!runtime.prefill_cold_shape(0), "no shape shown");
        runtime.note_prefill_handoff_at(2_000);
        assert_eq!(runtime.prefill_handed_off_ago_at(4_000), second, "not back");
        runtime.note_prefill_ended_at(4_096, true, Some(0), 5_000);
        assert_eq!(runtime.prefill_answered_ago_at(5_000), Some(Duration::ZERO));
        assert_eq!(runtime.prefill_unanswered_run_at(5_000), None);
        assert_eq!(
            runtime.prefill_handed_off_ago_at(5_000),
            Some(Duration::from_secs(2)),
            "the answer leaves the handoff alone"
        );
    }

    #[test]
    fn a_tracked_run_started_at_a_stamp_starts_the_busy_clock_there() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_tracked_started_at(5_000);
        assert_eq!(runtime.busy_since_ms.load(Ordering::Relaxed), 5_000);
        // A run under way keeps its start.
        runtime.note_tracked_started_at(6_000);
        assert_eq!(runtime.busy_since_ms.load(Ordering::Relaxed), 5_000);
        runtime.note_tracked_ended();
        runtime.note_tracked_ended();
        runtime.note_tracked_started_at(9_000);
        assert_eq!(runtime.busy_since_ms.load(Ordering::Relaxed), 9_000);
    }

    #[test]
    fn unanswered_total_is_the_open_run_plus_what_earlier_runs_banked() {
        // A side behind an encode worker spends the cold-shape grace against
        // this total: the run still awaiting its first answer counts from
        // its start, a run released without an answer leaves its wait
        // banked for the runs after it, and an answer clears the lot.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(
            runtime.prefill_unanswered_total_at(5_000),
            Duration::ZERO,
            "nothing at all"
        );
        runtime.note_prefill_started_at(1_000, true, 1_000);
        assert_eq!(
            runtime.prefill_unanswered_total_at(4_000),
            Duration::from_secs(3),
            "the open run, from its start"
        );
        // Released without an answer: the wait stays on the book; idle time adds nothing.
        runtime.note_prefill_ended_at(1_000, true, None, 4_500);
        assert_eq!(
            runtime.prefill_unanswered_total_at(10_000),
            Duration::from_millis(3_500),
            "banked, not growing"
        );
        // The next run adds its own wait to what was banked.
        runtime.note_prefill_started_at(1_000, true, 10_000);
        assert_eq!(
            runtime.prefill_unanswered_total_at(12_000),
            Duration::from_millis(5_500),
            "banked plus the open run"
        );
        // An answer clears it; the run after the answer counts from its own start.
        runtime.note_prefill_ended_at(1_000, true, Some(0), 12_500);
        assert_eq!(
            runtime.prefill_unanswered_total_at(20_000),
            Duration::ZERO,
            "answered"
        );
        runtime.note_prefill_started_at(1_000, true, 20_000);
        assert_eq!(
            runtime.prefill_unanswered_total_at(21_000),
            Duration::from_secs(1),
            "the run after the answer, from its start"
        );
    }

    #[test]
    fn a_prompt_released_without_an_answer_leaves_no_busy_time_in_the_rate_window() {
        // A timed prompt given up on after the whole cold-shape grace showed
        // the engine computing nothing the gateway could read; the first
        // answer after it is read over its own time, not over that wait.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(95, true, 1_000);
        runtime.note_prefill_ended_at(95, true, None, 121_000);
        assert_eq!(runtime.prefill_rate_tps(), 0, "nothing answered yet");
        runtime.note_prefill_started_at(95, true, 121_000);
        runtime.note_prefill_ended_at(95, true, Some(0), 122_000);
        assert_eq!(
            runtime.prefill_rate_tps(),
            95,
            "95 tokens over the second they took"
        );
        assert_eq!(runtime.prefill_eta(95), Duration::from_secs(1));
    }

    #[test]
    fn an_untimed_answer_does_not_bank_a_cancelled_timed_prompts_wait() {
        // A streaming prompt and a non-streaming one start together; the
        // non-streaming one answers at 120 s (its one answer puts no tokens
        // in the rate window), the streaming one is given up on at 121 s.
        // The interval closes banking nothing: the next answer is read over
        // its own second, not over the 119 s a credit up to the untimed
        // answer would have banked (1 token/s, every bound after it long).
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(95, true, 1_000);
        runtime.note_prefill_started_at(95, false, 1_000);
        runtime.note_prefill_ended_at(95, false, Some(0), 120_000);
        runtime.note_prefill_ended_at(95, true, None, 121_000);
        assert_eq!(runtime.prefill_rate_tps(), 0, "no timed answer yet");
        runtime.note_prefill_started_at(95, true, 121_000);
        runtime.note_prefill_ended_at(95, true, Some(0), 122_000);
        assert_eq!(
            runtime.prefill_rate_tps(),
            95,
            "95 tokens over the second they took, not over the untimed answer's wait"
        );
    }

    #[test]
    fn a_release_without_an_answer_keeps_the_interval_open_for_the_prompts_still_in_flight() {
        // A client drops a short prompt while a long one is still prefilling:
        // the long prompt's answer is still read over the whole time it
        // took, so a healthy engine at 10k tokens/s reads 10k tokens/s and
        // its next long prompt keeps a bound it can meet (a release that
        // cut the interval short would read it ten times too fast and veto
        // the worker at the threshold).
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(100_000, true, 0);
        runtime.note_prefill_started_at(100, true, 9_900);
        runtime.note_prefill_ended_at(100, true, None, 9_950);
        runtime.note_prefill_ended_at(100_000, true, Some(0), 10_000);
        assert_eq!(
            runtime.prefill_rate_tps(),
            10_000,
            "100k tokens over the ten seconds they took"
        );
        let mut at = 10_000;
        for _ in 0..10 {
            runtime.note_prefill_started_at(1_000, true, at);
            at += 100;
            runtime.note_prefill_ended_at(1_000, true, Some(0), at);
        }
        assert_eq!(
            runtime.prefill_rate_tps(),
            10_000,
            "ten short answers at the same speed"
        );
        assert_eq!(runtime.prefill_eta(100_000), Duration::from_secs(10));
    }

    #[test]
    fn an_answer_then_a_cancel_keeps_the_answers_time_in_the_window() {
        // A long prompt answers inside the window's first second (its tokens
        // stay in the window, no sample yet) and a short prompt dispatched
        // beside it is cancelled before its first token: the time up to the
        // answer stays banked, only the tail after it is dropped, and the
        // next answer's sample reads the engine's real rate (dropping the
        // whole interval would keep the tokens and lose their time).
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(9_000, true, 0);
        runtime.note_prefill_started_at(100, true, 500);
        runtime.note_prefill_ended_at(9_000, true, Some(0), 900);
        runtime.note_prefill_ended_at(100, true, None, 950);
        runtime.note_prefill_started_at(1_000, true, 950);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 1_050);
        assert_eq!(
            runtime.prefill_rate_tps(),
            10_000,
            "10k tokens over the 900 ms up to the first answer plus the 100 ms of the next"
        );
    }

    #[test]
    fn a_run_of_prompts_awaits_its_first_answer_from_its_start() {
        // A prefill side past its own bound on a worker that answered
        // nothing within it asks whether the worker's current run of
        // pending prompts still awaits its first answer, and for how long:
        // an idle spell is no silence, an answer ends the wait.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(
            runtime.prefill_unanswered_run_at(5_000),
            None,
            "nothing at all"
        );
        // Never answered: waiting since its first prompt reached it.
        runtime.note_prefill_started_at(1_000, true, 1_000);
        runtime.note_prefill_started_at(1_000, true, 1_200);
        assert_eq!(
            runtime.prefill_unanswered_run_at(4_000),
            Some(Duration::from_secs(3))
        );
        // A dropped stream is no answer, and the run goes on.
        runtime.note_prefill_ended_at(1_000, true, None, 4_500);
        assert_eq!(
            runtime.prefill_unanswered_run_at(5_000),
            Some(Duration::from_secs(4))
        );
        // An answer that ends the run, then an idle minute: the next run
        // waits from its own start, not from the answer before it.
        runtime.note_prefill_ended_at(1_000, true, Some(0), 6_000);
        assert_eq!(runtime.prefill_unanswered_run_at(7_000), None, "idle");
        runtime.note_prefill_started_at(1_000, true, 66_000);
        assert_eq!(
            runtime.prefill_unanswered_run_at(67_000),
            Some(Duration::from_secs(1)),
            "waiting since the burst after the idle minute"
        );
        assert_eq!(
            runtime.prefill_answered_ago_at(67_000),
            Some(Duration::from_secs(61)),
            "the latest answer itself is still a minute back"
        );
        // An answer inside the run ends the wait for good: the run has
        // shown the worker answers.
        runtime.note_prefill_started_at(1_000, true, 67_500);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 68_000);
        assert_eq!(runtime.prefill_unanswered_run_at(69_000), None);
        assert_eq!(
            runtime.prefill_answered_ago_at(69_000),
            Some(Duration::from_secs(1))
        );
    }

    #[test]
    fn a_run_that_ends_unanswered_leaves_its_silence_to_the_next() {
        // The worker answered at 1.1 s, then held a prompt from 2 s until it
        // was given up on at 60 s (a release with no answer), sat idle, and
        // took its next prompt at 61 s. The run given up on is silence the
        // next run starts from; the idle spells around it are not.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(1_000, true, 1_000);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 1_100);
        runtime.note_prefill_started_at(1_000, true, 2_000);
        runtime.note_prefill_ended_at(1_000, true, None, 60_000);
        assert_eq!(runtime.prefill_unanswered_run_at(60_500), None, "idle");
        runtime.note_prefill_started_at(1_000, true, 61_000);
        assert_eq!(
            runtime.prefill_unanswered_run_at(62_000),
            Some(Duration::from_secs(59)),
            "58 s held unanswered before, one second since"
        );
        // Another run given up on, after one that was answered then left
        // unanswered: only the time since the answer is carried.
        runtime.note_prefill_ended_at(1_000, true, None, 63_000);
        runtime.note_prefill_started_at(1_000, true, 64_000);
        runtime.note_prefill_started_at(1_000, true, 64_000);
        runtime.note_prefill_ended_at(1_000, true, Some(0), 65_000);
        runtime.note_prefill_ended_at(1_000, true, None, 70_000);
        runtime.note_prefill_started_at(1_000, true, 80_000);
        assert_eq!(
            runtime.prefill_unanswered_run_at(81_000),
            Some(Duration::from_secs(6)),
            "five seconds held since the answer at 65 s, one since the new run"
        );
        // An answer clears what was carried.
        runtime.note_prefill_ended_at(1_000, true, Some(0), 82_000);
        runtime.note_prefill_started_at(1_000, true, 90_000);
        assert_eq!(
            runtime.prefill_unanswered_run_at(91_000),
            Some(Duration::from_secs(1))
        );
    }

    #[test]
    fn an_idle_gap_between_sparse_prompts_is_not_slow_prefill() {
        // A lightly used worker: a 47-token prompt, answered in 10 ms, then a
        // minute of nothing, then another. Measured over wall time the two
        // made a rate of about one token per second, and one pending prompt
        // then stretched the wedge bound to the better part of a minute: the
        // pile rule went blind exactly where a frozen engine holds one
        // request and no pile. Only busy time counts now.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(47, true, 1_000);
        runtime.note_prefill_ended_at(47, true, Some(0), 1_010);
        runtime.note_prefill_started_at(47, true, 61_000);
        runtime.note_prefill_ended_at(47, true, Some(0), 61_010);
        assert_eq!(
            runtime.prefill_rate_tps(),
            0,
            "20 ms of busy time is no window yet: the prior stands"
        );
        runtime.note_prefill_started_at(47, true, 62_000);
        assert_eq!(
            runtime.prefill_backlog(),
            Duration::from_millis(4),
            "one short pending prompt at the cold prior, not 47 s"
        );
        runtime.note_prefill_ended_at(47, true, Some(0), 62_010);
        // Short prompts do make a rate once their busy time adds up to the
        // window: 100 of them at 10 ms each are a second of prefill.
        let mut now = 100_000;
        for _ in 0..97 {
            runtime.note_prefill_started_at(47, true, now);
            runtime.note_prefill_ended_at(47, true, Some(0), now + 10);
            now += 5_000;
        }
        assert_eq!(
            runtime.prefill_rate_tps(),
            4_700,
            "4,700 tokens over 1,000 ms of busy time"
        );
        // Overlapping prompts share one busy interval: their tokens count
        // over the union of their prefill time, not the sum of their waits.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(10_000, true, 1_000);
        runtime.note_prefill_started_at(10_000, true, 1_200);
        runtime.note_prefill_ended_at(10_000, true, Some(0), 1_900);
        runtime.note_prefill_ended_at(10_000, true, Some(0), 2_400);
        assert_eq!(runtime.prefill_rate_tps(), 20_000 * 1000 / 1_400);
    }

    #[test]
    fn a_worker_that_is_never_idle_keeps_updating_its_prefill_rate() {
        // Continuous arrivals: a new 500-token prompt every 200 ms, each
        // answered 300 ms after its dispatch, so the pending count never
        // touches zero. The window still closes at every first token past a
        // second of busy time, the rate follows the engine (500 tokens per
        // 200 ms = 2,500 tokens/s), and the bound stays near the threshold.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let mut now = 1_000;
        let mut samples = 0;
        let mut last_rate = 0;
        for i in 0..60u64 {
            runtime.note_prefill_started_at(500, true, now);
            if i >= 2 {
                // the prompt dispatched 400 ms ago gets its first token
                runtime.note_prefill_ended_at(500, true, Some(0), now - 100);
            }
            if runtime.prefill_rate_tps() != last_rate {
                samples += 1;
                last_rate = runtime.prefill_rate_tps();
            }
            now += 200;
        }
        assert!(samples >= 8, "the rate kept updating: {samples} samples");
        let rate = runtime.prefill_rate_tps();
        assert!(
            (2_000..=3_000).contains(&rate),
            "about 2,500 tokens/s, got {rate}"
        );
        // Two prompts pending (1,000 tokens): a bound well under a second.
        assert!(runtime.prefill_backlog() < Duration::from_secs(1));
    }

    #[test]
    fn first_tokens_that_come_back_together_never_raise_the_rate_past_the_busy_time_average() {
        // An engine that prefills 20k tokens per second of busy time, whose
        // first tokens come back bunched: the windows that timed a bunch's
        // prefill hold few of its tokens, and the window it comes back in
        // holds the rest over a second or so. Halved into the estimate,
        // that window's sample put it at over four times the engine's
        // throughput (92k and 81k tokens/s in the two shapes below), and a
        // 90k prompt then had an ETA of a second for the 4.5 s it takes.
        // However they bunch, the answers are never more than the engine
        // prefilled in the busy time behind them, and on a book that has not
        // held the span yet, as in both shapes here, neither is the estimate.
        const RATE: u64 = 20_000;
        let answer = |runtime: &WorkerRuntime, tokens: u64, at: u64| {
            runtime.note_prefill_ended_at(tokens, true, Some(0), at);
            let rate = runtime.prefill_rate_tps();
            assert!(rate <= RATE, "{rate} tokens/s at {at} ms, over {RATE}");
        };
        // Two 90k prompts prefilled side by side for 10 s beside a 2k prompt
        // dispatched every second and answered 100 ms later (18k of the long
        // ones and the short one per second), the long ones answered
        // together at 11 s; then the short ones alone.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(90_000, true, 1_000);
        runtime.note_prefill_started_at(90_000, true, 1_000);
        for second in 0..30 {
            let at = 1_000 + second * 1_000;
            if at == 11_000 {
                answer(&runtime, 90_000, at);
                answer(&runtime, 90_000, at);
            }
            runtime.note_prefill_started_at(2_000, true, at);
            answer(&runtime, 2_000, at + 100);
        }
        assert_eq!(runtime.prefill_rate_tps(), RATE);
        assert_eq!(
            runtime.prefill_eta(90_000),
            Duration::from_millis(4_500),
            "the prefill a 90k prompt takes"
        );
        // A batch of eight 20k prompts the engine finishes at once, 8 s
        // after their dispatch, then a 2k prompt every second.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        for _ in 0..8 {
            runtime.note_prefill_started_at(20_000, true, 1_000);
        }
        for _ in 0..8 {
            answer(&runtime, 20_000, 9_000);
        }
        for second in 0..20 {
            let at = 9_000 + second * 1_000;
            runtime.note_prefill_started_at(2_000, true, at);
            answer(&runtime, 2_000, at + 100);
        }
        assert_eq!(runtime.prefill_rate_tps(), RATE);
    }

    /// A worker whose engine has prefilled a 2k prompt a second, each
    /// answered 100 ms after its dispatch (20k tokens per second of busy
    /// time), for 40 s of busy time: a book that has held the span. Returned
    /// with the clock of its next second.
    fn warmed_at_20k_tokens_per_sec() -> (WorkerRuntime, u64) {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let mut at = 1_000;
        for _ in 0..400 {
            runtime.note_prefill_started_at(2_000, true, at);
            runtime.note_prefill_ended_at(2_000, true, Some(0), at + 100);
            at += 1_000;
        }
        assert_eq!(runtime.prefill_rate_tps(), 20_000);
        (runtime, at)
    }

    #[test]
    fn a_pair_answered_together_after_a_warm_spell_lifts_the_rate_less_than_five_percent() {
        // The pair of 90k prompts above, prefilled side by side for 10 s
        // beside a 2k prompt a second, on a worker that has prefilled at the
        // same 20k tokens per second for longer than the span: each window of
        // the pair's prefill scales back the windows before it, the pair's
        // earlier ones among them, while the pair's tokens come back at full
        // weight. The estimate reads above the engine's throughput (20,775
        // tokens/s here, 3.9% over), within 5% of it for a prefill a third of
        // the span long; longer ones read further above (see `PrefillBook`),
        // all far below the 92k the halved sample read.
        const RATE: u64 = 20_000;
        let (runtime, start) = warmed_at_20k_tokens_per_sec();
        runtime.note_prefill_started_at(90_000, true, start);
        runtime.note_prefill_started_at(90_000, true, start);
        for second in 0..30 {
            let at = start + second * 1_000;
            if second == 10 {
                runtime.note_prefill_ended_at(90_000, true, Some(0), at);
                runtime.note_prefill_ended_at(90_000, true, Some(0), at);
            }
            runtime.note_prefill_started_at(2_000, true, at);
            runtime.note_prefill_ended_at(2_000, true, Some(0), at + 100);
            let rate = runtime.prefill_rate_tps();
            assert!(
                rate <= RATE * 105 / 100,
                "{rate} tokens/s {second} s into the pair: over 5% above {RATE}"
            );
        }
    }

    #[test]
    fn an_engine_that_slows_down_pulls_the_rate_down_at_its_next_sample() {
        // The average caps the estimate and never holds it up: a worker at
        // 20k tokens per second whose engine slows to half that (its 2k
        // prompts answered 200 ms after their dispatch) has each sample
        // halved into the estimate at once, as before, while the average,
        // still holding the span at the old pace, stands above it.
        let (runtime, mut at) = warmed_at_20k_tokens_per_sec();
        for rate in [15_000, 12_500, 11_250] {
            // Five such prompts are a window: 10k tokens over 1 s of busy time.
            for _ in 0..5 {
                runtime.note_prefill_started_at(2_000, true, at);
                runtime.note_prefill_ended_at(2_000, true, Some(0), at + 200);
                at += 1_000;
            }
            assert_eq!(
                runtime.prefill_rate_tps(),
                rate,
                "halfway to the 10k sample at each window"
            );
        }
    }

    #[test]
    fn a_request_ending_as_another_starts_never_loses_the_busy_interval() {
        // The race the review described: one request's end (pending to
        // zero) and another's start happen at the same instant. Whichever
        // order the two are applied in, the book ends up with the new
        // prompt pending and a busy interval running from that instant, so
        // the window keeps measuring; a lost interval would have left this
        // worker's rate stale for as long as it stayed busy.
        for order in ["end-then-start", "start-then-end"] {
            let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
            runtime.note_prefill_started_at(100, true, 1_000);
            match order {
                "end-then-start" => {
                    runtime.note_prefill_ended_at(100, true, Some(0), 1_500);
                    runtime.note_prefill_started_at(50, true, 1_500);
                }
                _ => {
                    runtime.note_prefill_started_at(50, true, 1_500);
                    runtime.note_prefill_ended_at(100, true, Some(0), 1_500);
                }
            }
            // The next first token, 600 ms later, completes a window of
            // 1.1 s of busy time either way (500 ms banked or still open,
            // plus 600 ms) and makes a rate: 150 tokens over 1.1 s.
            runtime.note_prefill_ended_at(50, true, Some(0), 2_100);
            assert_eq!(
                runtime.prefill_rate_tps(),
                150 * 1000 / 1_100,
                "{order}: the window closed and the rate is measured"
            );
            assert_eq!(runtime.prefill_backlog(), Duration::ZERO, "{order}");
        }
    }

    #[test]
    fn a_non_streaming_generation_in_flight_times_no_prefill() {
        // A non-streaming generation answers once, at its end: the gateway
        // never sees its first token, so its prompt stays pending through
        // its whole decode. Counted as busy time, that decode turned the
        // idle gaps between the streaming prompts around it back into
        // prefill time (five short prompts 5 s apart learned 9 tokens/s,
        // the rate this change takes out), and its one answer timed the
        // 30-s decode as the prefill of 4,000 tokens (a 405 tokens/s rate
        // and a 116-ms bound for the next short prompt). Its prompt is in
        // the backlog (the engine prefills it before anything dispatched
        // behind it streams) but opens no busy interval and makes no sample.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(4_000, false, 1_000);
        assert_eq!(
            runtime.prefill_backlog(),
            Duration::from_millis(400),
            "its prompt is in the backlog at the cold prior"
        );
        // Streaming 47-token prompts every 5 s, answered in 10 ms each,
        // while it decodes.
        let mut now = 6_000;
        for _ in 0..5 {
            runtime.note_prefill_started_at(47, true, now);
            runtime.note_prefill_ended_at(47, true, Some(0), now + 10);
            now += 5_000;
        }
        assert_eq!(
            runtime.prefill_rate_tps(),
            0,
            "50 ms of busy time is no window: the gaps stayed idle"
        );
        // Its answer, 30 s after dispatch: no sample, and the backlog is gone.
        runtime.note_prefill_ended_at(4_000, false, Some(0), 31_000);
        assert_eq!(
            runtime.prefill_rate_tps(),
            0,
            "its one answer times no prefill"
        );
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
        // The next short prompt gets the prior's bound, not the gaps'.
        runtime.note_prefill_started_at(47, true, 31_500);
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(4));
    }

    #[test]
    fn a_prefix_cache_hit_teaches_the_tokens_the_engine_computed() {
        // A worker serving multi-turn conversations: 2,000-token prompts of
        // which the engine's prefix cache holds 1,900, so it computes 100
        // tokens per turn, 10 ms each at its 10k tokens/s. Counted at their
        // full length, a hundred such turns taught 200k tokens/s, and a
        // burst of four cold 16,000-token prompts then got a backlog of
        // 320 ms, the bare threshold, for a prefill the engine needs 6.4 s
        // for, during which nothing streams: the false positive the bound
        // exists to prevent. A first token teaches the tokens the engine
        // computed, the prompt less the hit it reports.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let mut now = 1_000;
        for _ in 0..100 {
            runtime.note_prefill_started_at(2_000, true, now);
            runtime.note_prefill_ended_at(2_000, true, Some(1_900), now + 10);
            now += 500;
        }
        assert_eq!(
            runtime.prefill_rate_tps(),
            10_000,
            "a hundred turns of 100 computed tokens over a second of busy time"
        );
        runtime.note_prefill_started_at(4 * 16_000, true, now);
        assert_eq!(
            runtime.prefill_backlog(),
            Duration::from_millis(6_400),
            "the cold burst's prefill time at the rate learned, not 320 ms"
        );
        // The cold prompts' first tokens, with no hit, teach their full
        // length: 64,000 tokens over 6.4 s, the same rate.
        runtime.note_prefill_ended_at(4 * 16_000, true, Some(0), now + 6_400);
        assert_eq!(runtime.prefill_rate_tps(), 10_000);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
        // An engine that serves whole prompts from its cache computes
        // nothing the window can time: no sample, the prior stands.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        for i in 0..100u64 {
            let now = 1_000 + i * 500;
            runtime.note_prefill_started_at(2_000, true, now);
            runtime.note_prefill_ended_at(2_000, true, Some(2_000), now + 10);
        }
        assert_eq!(
            runtime.prefill_rate_tps(),
            0,
            "nothing computed, nothing learned"
        );
        runtime.note_prefill_started_at(4 * 16_000, true, 60_000);
        assert_eq!(
            runtime.prefill_backlog(),
            Duration::from_millis(6_400),
            "the cold prior, 10k tokens/s"
        );
    }

    #[test]
    fn warm_up_growth_is_measured_since_admission_and_survives_a_clear() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        // A returned worker is first seen with its stale blocks still indexed:
        // those are the baseline, not growth.
        assert_eq!(runtime.warmup_growth(2000), 0);
        assert_eq!(runtime.warmup_growth(2100), 100);
        // The restart is detected and the index cleared: growth restarts from
        // zero, not from a baseline the index no longer holds.
        assert_eq!(runtime.warmup_growth(50), 50);
        assert_eq!(runtime.warmup_growth(700), 700);
        // Admitted again: a fresh baseline.
        thread::sleep(Duration::from_millis(2));
        runtime.note_admitted();
        assert_eq!(runtime.warmup_growth(900), 0);
        assert_eq!(runtime.warmup_growth(1300), 400);
    }

    #[test]
    fn load_timeline_reconciles_windows_and_evicts_past_cap() {
        let t0 = Instant::now();
        let ms = |n| t0 + Duration::from_millis(n);
        let mut tl = LoadTimeline::default();
        tl.record(ms(10), 0);
        tl.record(ms(20), 10);
        tl.record(ms(20), 10); // same-instant coalesce
        tl.record(ms(30), 0);
        tl.record(ms(50), 8);

        for (start, end, want, msg) in [
            (ms(5), ms(5), None, "before anchor yields None"),
            (ms(15), ms(15), Some(0), "prior to first arrival was 0"),
            (ms(25), ms(25), Some(10), "post-sample completions keep 10"),
            (ms(15), ms(25), None, "window spanning change yields None"),
            (ms(35), ms(45), Some(0), "unchanged window keeps baseline"),
            (ms(40), ms(40), Some(0), "post-sample arrivals keep 0"),
        ] {
            assert_eq!(tl.load_at_window(start, end), want, "{msg}");
        }

        // Wrapping LOAD_TIMELINE_CAP evicts older instants so they return None.
        for i in 0..LOAD_TIMELINE_CAP as u64 {
            tl.record(ms(60 + i), (i % 2) as usize);
        }
        assert_eq!(tl.load_at_window(ms(25), ms(25)), None, "evicted instant");

        // WorkerRuntime stays inert until enabled, then records inc/dec.
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let before = Instant::now();
        assert_eq!(runtime.load_at_window(before, before), None, "disabled");
        runtime.enable_load_timeline();
        let anchor = Instant::now();
        assert_eq!(runtime.load_at_window(anchor, anchor), Some(0));
        assert!(runtime.try_increment_load(10));
        runtime.increment_load();
        let at_two = Instant::now();
        assert_eq!(runtime.load_at_window(at_two, at_two), Some(2));
        assert!(runtime.try_decrement_load());
        let at_one = Instant::now();
        assert_eq!(runtime.load_at_window(at_one, at_one), Some(1));
    }

    #[test]
    fn load_observer_receives_load_changes_and_cleans_up_on_drop() {
        #[derive(Debug, Default)]
        struct Spy {
            inc: AtomicUsize,
            dec: AtomicUsize,
        }

        impl WorkerLoadObserver for Spy {
            fn on_load_incremented(&self) {
                self.inc.fetch_add(1, Ordering::SeqCst);
            }
            fn on_load_decremented(&self) {
                self.dec.fetch_add(1, Ordering::SeqCst);
            }
        }

        let runtime = Arc::new(WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready));
        assert!(!runtime.has_load_observers.load(Ordering::Acquire));

        let spy = Arc::new(Spy::default());
        let reg = runtime.register_load_observer(Arc::clone(&spy) as Arc<dyn WorkerLoadObserver>);
        assert!(runtime.has_load_observers.load(Ordering::Acquire));

        runtime.increment_load();
        assert!(runtime.try_increment_load(2));
        assert!(!runtime.try_increment_load(2));
        assert_eq!(spy.inc.load(Ordering::SeqCst), 2);
        assert_eq!(spy.dec.load(Ordering::SeqCst), 0);

        assert!(runtime.try_decrement_load());
        assert!(runtime.try_decrement_load());
        assert!(!runtime.try_decrement_load());
        assert_eq!(spy.dec.load(Ordering::SeqCst), 2);

        drop(reg);
        assert!(!runtime.has_load_observers.load(Ordering::Acquire));
        runtime.increment_load();
        assert!(runtime.try_decrement_load());
        assert_eq!(spy.inc.load(Ordering::SeqCst), 2);
        assert_eq!(spy.dec.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn pd_queue_tracks_min_rooms_across_enqueue_and_dequeue() {
        let runtime = WorkerRuntime::new("grpc://w:30001", WorkerStatus::Ready);
        assert_eq!(runtime.pd_queue.lock().min_rooms, None);
        assert!(runtime.pd_queue.lock().may_claim_newcomer(usize::MAX));

        let four = runtime.pd_enqueue(4);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(4));
        assert!(runtime.pd_queue.lock().may_claim_newcomer(3));
        assert!(!runtime.pd_queue.lock().may_claim_newcomer(4));

        let two_a = runtime.pd_enqueue(2);
        let three = runtime.pd_enqueue(3);
        let two_b = runtime.pd_enqueue(2);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));
        assert!(runtime.pd_queue.lock().may_claim_newcomer(1));
        assert!(!runtime.pd_queue.lock().may_claim_newcomer(2));

        // Removing a non-minimum keeps the cached minimum untouched.
        runtime.pd_dequeue(three);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));

        // Removing one of two equal minimums keeps 2.
        runtime.pd_dequeue(two_a);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));
        assert!(!runtime.pd_queue.lock().may_claim_newcomer(2));

        // Removing the last 2 raises the minimum to 4.
        runtime.pd_dequeue(two_b);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(4));
        assert!(runtime.pd_queue.lock().may_claim_newcomer(3));
        assert!(!runtime.pd_queue.lock().may_claim_newcomer(4));

        // Emptying the queue clears the cached minimum.
        runtime.pd_dequeue(four);
        assert_eq!(runtime.pd_queue.lock().min_rooms, None);
        assert!(runtime.pd_queue.lock().may_claim_newcomer(usize::MAX));
    }

    #[test]
    fn pd_dequeue_of_blocked_minimum_waiter_keeps_cached_min_rooms_without_rescanning() {
        let runtime = WorkerRuntime::new("grpc://w:30001", WorkerStatus::Ready);
        let p0 = runtime.pd_enqueue(2);
        let p1 = runtime.pd_enqueue(2);
        let p2 = runtime.pd_enqueue(3);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));

        // Lower a trailing entry without updating min_rooms so a full-queue
        // rescan on a blocked departure would overwrite min_rooms with Some(1).
        runtime.pd_queue.lock().waiting[2].rooms = 1;

        runtime.pd_dequeue(p1);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));

        runtime.pd_dequeue(p0);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(1));

        runtime.pd_dequeue(p2);
        assert_eq!(runtime.pd_queue.lock().min_rooms, None);
    }

    #[test]
    fn pd_queue_handles_usize_max_rooms_as_claimable() {
        let runtime = WorkerRuntime::new("grpc://w:30001", WorkerStatus::Ready);
        let p = runtime.pd_enqueue(usize::MAX);
        assert!(runtime.pd_may_claim(p));
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(usize::MAX));
        runtime.pd_dequeue(p);
        assert_eq!(runtime.pd_queue.lock().min_rooms, None);
    }
}
