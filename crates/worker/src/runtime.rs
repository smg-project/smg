//! A worker's shared runtime state: what a same-URL replacement inherits.

use std::{
    any::Any,
    cell::RefCell,
    collections::{BTreeMap, VecDeque},
    fmt,
    marker::PhantomData,
    sync::{
        atomic::{fence, AtomicBool, AtomicI64, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Arc, OnceLock, Weak,
    },
    time::{Duration, Instant},
};

use arc_swap::{ArcSwap, ArcSwapOption};
use parking_lot::{Mutex, MutexGuard};
use tokio::sync::Notify;

/// Called lock-free, outside any `WorkerRuntime` mutex, immediately after the atomic load counter
/// update.
pub trait WorkerLoadObserver: Send + Sync + fmt::Debug {
    /// Called immediately after `load_counter` increased.
    fn on_load_incremented(&self);

    /// Called immediately after `load_counter` decreased.
    fn on_load_decremented(&self);
}

/// RAII handle that unregisters a [`WorkerLoadObserver`] from its [`WorkerRuntime`] on drop.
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

/// Called synchronously and sequentially (never nested) on the publishing thread, outside any
/// `WorkerRuntime` or `WorkerRegistry` mutex, after published readiness changes.
///
/// May run inside routing reads (`routing_state`, `circuit_breaker_state`, `is_available`) that
/// republish a breaker timeout or stale state, so callbacks must stay fast and non-blocking.
pub trait WorkerReadinessObserver: Send + Sync + fmt::Debug {
    /// Called after published state changes whether the worker is routable ignoring overload, or
    /// marks published state stale; re-read live readiness via the current handle's
    /// `routing_state()`, which republishes a stale state, from a single task: calls on two threads can overlap.
    fn on_readiness_changed(&self);
}

/// RAII handle that unregisters a [`WorkerReadinessObserver`] from its [`WorkerRuntime`] on drop.
#[derive(Debug)]
pub struct ReadinessObserverGuard {
    runtime: Weak<WorkerRuntime>,
    id: u64,
}

impl Drop for ReadinessObserverGuard {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.upgrade() {
            runtime.unregister_readiness_observer(self.id);
        }
    }
}

#[derive(Clone, Debug)]
struct ReadinessObserverEntry(u64, Option<Arc<dyn WorkerReadinessObserver>>);

impl Drop for ReadinessObserverEntry {
    fn drop(&mut self) {
        if let Some(observer) = self.1.take() {
            WorkerRuntime::drop_isolated(observer, std::thread::panicking());
        }
    }
}

type DeferredEntry = (Arc<WorkerRuntime>, usize, u64);
type DeferredReadiness = (usize, [Option<DeferredEntry>; 2], VecDeque<DeferredEntry>);
type PendingEntry = (u64, usize, u64);
type PendingReadiness = ([PendingEntry; 4], VecDeque<PendingEntry>);
type PendingBatch = (Option<(usize, u64)>, Vec<(usize, u64)>);

static NEXT_READINESS_SCOPE_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static DEFERRED_READINESS: RefCell<DeferredReadiness> =
        const { RefCell::new((0, [None, None], VecDeque::new())) };
    static PENDING_READINESS: RefCell<PendingReadiness> =
        const { RefCell::new(([(0, 0, 0); 4], VecDeque::new())) };
}

#[derive(Debug)]
pub(crate) struct ReadinessNotifyDefer(PhantomData<*const ()>);

impl Drop for ReadinessNotifyDefer {
    fn drop(&mut self) {
        let drain = DEFERRED_READINESS.try_with(|c| {
            let s = &mut *c.borrow_mut();
            s.0 = s.0.saturating_sub(1);
            (s.0 == 0 && s.1[0].is_some()).then(|| s.0 = 1).is_some()
        });
        if matches!(drain, Ok(true)) {
            WorkerRuntime::drain_deferred_readiness(None);
        }
    }
}

struct PublishFlushGuard<'a>(&'a Arc<WorkerRuntime>);

impl fmt::Debug for PublishFlushGuard<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PublishFlushGuard").finish_non_exhaustive()
    }
}

impl Drop for PublishFlushGuard<'_> {
    fn drop(&mut self) {
        self.0.flush_pending_batch(self.0.take_pending_readiness());
    }
}

/// RAII guard for [`WorkerRuntime::publish_lock`] that unlocks, flushes pending transitions, and
/// drains deferred readiness notifications on drop.
#[must_use = "if unused the publish lock will immediately unlock"]
#[derive(Debug)]
pub struct PublishGuard<'a> {
    // Field drop order: unlock `_guard`, queue pending transitions in `_flush`, then drain `_defer`.
    _guard: MutexGuard<'a, ()>,
    _flush: PublishFlushGuard<'a>,
    _defer: ReadinessNotifyDefer,
}

#[must_use = "if unused the liveness lock will immediately unlock"]
#[derive(Debug)]
pub(crate) struct LivenessGuard<'a> {
    _guard: MutexGuard<'a, ()>,
    _defer: ReadinessNotifyDefer,
}

use crate::{
    identity::basic::{
        BasicWorker, ConnectionMode, Worker, WorkerLivenessGuard, WorkerRoutingKeyLoad,
    },
    kv_events::{
        port::ResyncReason,
        stats::{KvBatchDisposition, KvEventStats, KvEventTotals, KvGapOutcome},
    },
    load::state::{decode_member_tag, LoadKey},
    overflow::{PoolOverflowInner, PoolOverflowRoster},
    worker::{WorkerStatus, WorkerType},
};

/// Why the liveness tracker keeps a worker out of routing (see the `liveness` module).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StallReason {
    Unreachable = 1,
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
            0 => None,
            1 => Some(Self::Unreachable),
            _ => Some(Self::Wedged),
        }
    }
}

const STALL_REASON_MASK: u8 = 0x7f;
/// An uncommitted `Unreachable` in the stall byte, set only inside `note_contact_failure` (under
/// `unreachable_since_ms` and `publish_lock`). `stall_reason()` masks it; a contact path tests it
/// after moving the epoch, then waits on `liveness_lock` for that failure to commit or roll back.
const STALL_PROVISIONAL_UNREACHABLE_BIT: u8 = 0x80;

/// The places of a worker's [`Facts`] in their word, a byte each. The bits above count their moves.
const STATUS: u32 = 0;
const OVERLOADED: u32 = 8;
const STALL: u32 = 16;
const COOLDOWN: u32 = 24;
const MOVE: u64 = 1 << 32;

/// A worker's status, overload flag, liveness veto and cooldown as they stood at one moment.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Facts(u64);

impl Facts {
    pub(super) fn status(self) -> WorkerStatus {
        WorkerStatus::from_u8((self.0 >> STATUS) as u8)
    }

    pub(super) const fn overloaded(self) -> bool {
        (self.0 >> OVERLOADED) as u8 != 0
    }

    /// `Unreachable` while a transport cooldown stands, over a wedge too; else the liveness veto.
    pub(super) const fn stall(self) -> Option<StallReason> {
        if (self.0 >> COOLDOWN) as u8 != 0 {
            return Some(StallReason::Unreachable);
        }
        StallReason::from_u8((self.0 >> STALL) as u8)
    }

    /// Whether the worker is ready and has no veto but maybe its breaker's.
    pub(super) fn eligible(self) -> bool {
        self.status() == WorkerStatus::Ready && !self.overloaded() && self.stall().is_none()
    }
}

/// A worker's health, breaker, load, overload and stall facts, read together for one routing
/// decision.
#[derive(Clone, Copy, Debug)]
pub struct RoutingState {
    pub healthy: bool,
    pub can_execute: bool,
    pub load: usize,
    pub processed: usize,
    pub overloaded: bool,
    pub stalled: bool,
}

impl RoutingState {
    /// Whether the worker may take a request, overload aside: healthy, its circuit breaker closed
    /// or half-open, and not stalled.
    pub const fn eligible_ignoring_overload(self) -> bool {
        self.healthy && self.can_execute && !self.stalled
    }

    /// Whether the worker may take a request: [`Self::eligible_ignoring_overload`] and not
    /// overloaded.
    pub const fn eligible(self) -> bool {
        self.eligible_ignoring_overload() && !self.overloaded
    }
}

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

/// Set with a series code while the breaker is open, so `breaker_allows` checks `circuit_open` and
/// overloaded+open with one bitmask test.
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

/// The one code that says no routing veto held at the last publish; routing reads answer from it
/// without the breaker's guard.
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
const UNREACHABLE_CODE: u8 = 7;
const WEDGED_CODE: u8 = 8;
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
    assert!(matches!(s[6].1.as_bytes(), b"unreachable"));
    assert!(matches!(s[7].1.as_bytes(), b"wedged"));
};

/// Set by a retired instance when a fact it still writes moves; a stale code answers no routing
/// read from the fast path, and the next publish by a registered instance clears it.
/// A publish that finds no quiet moment sets it too, so the next one writes its gauge in any case.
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
    Available = 0,
    Overloaded = 1,
    Unavailable = 2,
    Other = 3,
}

const SUMMARY_BUCKETS: usize = 6;
const AVAILABLE_BUCKET: usize = classify_summary_bucket(AVAILABLE_CODE) as usize;

#[inline]
const fn classify_summary_bucket(code: u8) -> u8 {
    match code {
        AVAILABLE_CODE => 0,
        OVERLOADED_CODE => 1,
        c if c & STALE_BIT != 0 => 5,
        c if matches!(c & SERIES_MASK, PENDING_CODE..=DRAINING_CODE) => 2,
        c if c == (OVERLOADED_CODE | BREAKER_OPEN_BIT) => 3,
        UNREACHABLE_CODE | WEDGED_CODE => 4,
        _ => 5,
    }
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

/// Exact overflow routing classification for [`PoolOverflowRoster`]: only unpublished and stale
/// states are `Uncertain`; stalled+overloaded, circuit-open, unreachable, wedged, and non-ready
/// states are `Unroutable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum OverflowRouting {
    Available = 0,
    Overloaded = 1,
    Unroutable = 2,
    Uncertain = 3,
}

impl OverflowRouting {
    #[inline]
    const fn from_u8(value: u8) -> Self {
        match value {
            0 => Self::Available,
            1 => Self::Overloaded,
            2 => Self::Unroutable,
            _ => Self::Uncertain,
        }
    }
}

#[inline]
const fn classify_overflow_routing(code: u8, published_ready: Option<bool>) -> OverflowRouting {
    if code == 0 || code & STALE_BIT != 0 {
        return OverflowRouting::Uncertain;
    }
    match code {
        AVAILABLE_CODE => OverflowRouting::Available,
        OVERLOADED_CODE => match published_ready {
            Some(false) => OverflowRouting::Unroutable,
            _ => OverflowRouting::Overloaded,
        },
        _ => OverflowRouting::Unroutable,
    }
}

const OVERFLOW_LOAD_WATCH_NONE: u64 = 0;
/// Bit 0 marks fallback for thresholds below `outlier` (or `> u16::MAX` when `anchor == 0`).
const OVERFLOW_LOAD_WATCH_FALLBACK: u64 = 1;
/// Bit 63 selects anchored+outlier mode (`max_threshold >= 63`); when clear, bits `1..=62`
/// directly encode exact thresholds `1..=62`.
const OVERFLOW_LOAD_WATCH_ANCHORED: u64 = 1u64 << 63;
const OVERFLOW_LOAD_WATCH_DIRECT_MAX: u32 = 62;
const OVERFLOW_LOAD_WATCH_WINDOW: u32 = 30;
const OVERFLOW_LOAD_WATCH_ANY: u64 = OVERFLOW_LOAD_WATCH_ANCHORED | OVERFLOW_LOAD_WATCH_FALLBACK;
pub(crate) const MAX_WATCHER_THRESHOLDS: usize = 10;

pub(crate) fn encode_overflow_load_watch(thresholds: &[u32]) -> u64 {
    let mut anchor = 0u32;
    for &t in thresholds {
        if t > anchor {
            anchor = t;
        }
    }
    if anchor == 0 {
        return OVERFLOW_LOAD_WATCH_NONE;
    }
    if anchor <= OVERFLOW_LOAD_WATCH_DIRECT_MAX {
        let mut mask = 0u64;
        for &t in thresholds {
            if t != 0 {
                mask |= 1u64 << t;
            }
        }
        return mask;
    }
    if anchor > u32::from(u16::MAX) {
        return OVERFLOW_LOAD_WATCH_ANY;
    }
    let mut window = 0u64;
    let mut outlier = 0u32;
    for &t in thresholds {
        if t == 0 {
            continue;
        }
        let delta = anchor - t;
        if delta < OVERFLOW_LOAD_WATCH_WINDOW {
            window |= 1u64 << (1 + delta);
        } else if t > outlier {
            outlier = t;
        }
    }
    let mut fallback = 0u64;
    if outlier != 0 {
        for &t in thresholds {
            if t != 0 && t < outlier {
                fallback = OVERFLOW_LOAD_WATCH_FALLBACK;
                break;
            }
        }
    }
    OVERFLOW_LOAD_WATCH_ANCHORED
        | (u64::from(anchor) << 47)
        | (u64::from(outlier) << 31)
        | window
        | fallback
}

#[inline]
pub(crate) const fn overflow_load_watch_is_exact(watch: u64) -> bool {
    (watch & OVERFLOW_LOAD_WATCH_FALLBACK) == 0
}

#[inline(always)]
const fn overflow_load_mask_crossed(watch: u64, before: usize, after: usize) -> bool {
    let step = if before > after { before } else { after };
    if watch & OVERFLOW_LOAD_WATCH_ANCHORED == 0 {
        return step <= OVERFLOW_LOAD_WATCH_DIRECT_MAX as usize && ((watch >> step) & 1) != 0;
    }
    let anchor = ((watch >> 47) & 0xFFFF) as usize;
    if anchor == 0 {
        return true;
    }
    if step > anchor {
        return false;
    }
    let delta = anchor - step;
    if delta < OVERFLOW_LOAD_WATCH_WINDOW as usize {
        return ((watch >> (1 + delta)) & 1) != 0;
    }
    let outlier = ((watch >> 31) & 0xFFFF) as usize;
    if step == outlier {
        return true;
    }
    step < outlier && (watch & OVERFLOW_LOAD_WATCH_FALLBACK) != 0
}

#[derive(Debug)]
struct OverflowLoadWatcher {
    inner: Weak<PoolOverflowInner>,
    index: u32,
    thresholds: [u32; MAX_WATCHER_THRESHOLDS],
    len: u8,
}

impl OverflowLoadWatcher {
    fn set_thresholds(&mut self, src: &[u32]) {
        let mut len = 0usize;
        for &t in src {
            if t != 0 && !self.thresholds[..len].contains(&t) && len < MAX_WATCHER_THRESHOLDS {
                self.thresholds[len] = t;
                len += 1;
            }
        }
        self.len = len as u8;
    }

    #[inline]
    fn as_slice(&self) -> &[u32] {
        &self.thresholds[..self.len as usize]
    }

    #[inline]
    fn crosses(&self, before: usize, after: usize) -> bool {
        let step = before.max(after);
        u32::try_from(step).is_ok_and(|s| self.as_slice().contains(&s))
    }
}

#[cfg(test)]
std::thread_local! {
    static OVERFLOW_LOAD_SLOW_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_overflow_load_slow_calls_for_test() {
    OVERFLOW_LOAD_SLOW_CALLS.set(0);
}

#[cfg(test)]
pub(crate) fn overflow_load_slow_calls_for_test() -> usize {
    OVERFLOW_LOAD_SLOW_CALLS.get()
}

/// Coherent snapshot of one pool's published routing-state counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolRoutingSnapshot {
    len: usize,
    counts: [usize; SUMMARY_BUCKETS],
}

impl PoolRoutingSnapshot {
    /// Number of pool members in `state` at the snapshot instant.
    #[inline]
    pub const fn count(self, state: PublishedRouting) -> usize {
        let [avail, over, not_ready, over_open, stalled, other] = self.counts;
        match state {
            PublishedRouting::Available => avail,
            PublishedRouting::Overloaded => over,
            PublishedRouting::Unavailable => not_ready + over_open,
            PublishedRouting::Other => stalled + other,
        }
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

    /// Definite O(1) availability verdict, or `None` when an open-breaker or stale member needs a live check.
    #[inline]
    pub const fn has_available(self) -> Option<bool> {
        match self.counts {
            [avail, ..] if avail != 0 => Some(true),
            [.., 0] => Some(false),
            _ => None,
        }
    }

    /// How many members are healthy and how many of those are available, or `None` when an
    /// open-breaker or stale member needs a live check.
    #[inline]
    pub const fn healthy_and_available(self) -> Option<(usize, usize)> {
        let [avail, over, _, over_open, stalled, other] = self.counts;
        if other != 0 {
            return None;
        }
        Some((avail + over + over_open + stalled, avail))
    }

    /// `Unavailable` members are allowed because health and breaker filters exclude them before
    /// overload checks.
    #[inline]
    pub const fn all_overloaded(self) -> bool {
        self.count(PublishedRouting::Overloaded) > 0
            && self.count(PublishedRouting::Available) == 0
            && self.count(PublishedRouting::Other) == 0
    }

    /// Definite O(1) verdict for `selection_overloaded`, or `None` when an open-breaker or stale member needs a live check.
    #[inline]
    pub const fn selection_overloaded(self, saturated_by_policy: bool) -> Option<bool> {
        let [avail, over, _, over_open, stalled, other] = self.counts;
        if self.len == 0 {
            return Some(false);
        }
        match saturated_by_policy {
            true if avail | over | stalled != 0 => Some(true),
            true if over_open | other == 0 => Some(false),
            false if avail | stalled != 0 => Some(false),
            false if over != 0 && other == 0 => Some(true),
            false if over | over_open | other == 0 => Some(false),
            _ => None,
        }
    }
}

/// Low 19 bits of `seq` count in-flight writers, bit 19 is `INVALIDATED_BIT`, and the high 44 bits
/// hold the epoch.
const IN_FLIGHT_BITS: u32 = 20;
const INVALIDATED_BIT: u64 = 1u64 << (IN_FLIGHT_BITS - 1);
const IN_FLIGHT_MASK: u64 = (1u64 << IN_FLIGHT_BITS) - 1;
const EPOCH_STEP: u64 = 1u64 << IN_FLIGHT_BITS;

/// Order-independent membership signature over a published pool's worker handle incarnations,
/// passed to [`crate::load::state::LoadSnapshot::decode_active_kv_mean_for_pool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeMembers {
    count: u32,
    xor: u64,
    sum: u64,
}

impl DecodeMembers {
    /// Add one worker handle's incarnation tag without reading worker fields or taking any lock.
    #[inline]
    pub fn add_worker(&mut self, worker: &dyn Worker) {
        let tag = decode_member_tag(worker);
        self.count = self.count.saturating_add(1);
        self.xor ^= tag;
        self.sum = self.sum.wrapping_add(tag);
    }

    /// Compute the membership signature from worker handle addresses without reading worker fields
    /// or taking any lock.
    #[must_use]
    pub fn from_workers(workers: &[Arc<dyn Worker>]) -> Self {
        let mut members = Self::default();
        for worker in workers {
            members.add_worker(worker.as_ref());
        }
        if usize::try_from(members.count).ok() != Some(workers.len()) {
            members.count = 0;
        }
        members
    }

    /// Member count, XOR, and wrapping sum of handle incarnation tags.
    #[inline]
    pub const fn parts(self) -> (u32, u64, u64) {
        (self.count, self.xor, self.sum)
    }

    /// Number of pool members captured in this signature.
    #[inline]
    pub const fn count(self) -> u32 {
        self.count
    }
}

/// Writers run three passes, each over every live summary attached to the runtime: add
/// `EPOCH_STEP + 1` to `seq` (then one fence(Release) and the store of `published_state`);
/// decrement `counts[before]` before incrementing `counts[after]`; decrement `seq`.
/// `RoutingMutationGuard` adds `EPOCH_STEP + 1` before storing any fact and subtracts `1` after
/// publication (`mark_pending` applies active guards to summaries attaching mid-mutation).
#[derive(Debug)]
pub struct PoolRoutingSummary {
    len: usize,
    counts: [AtomicUsize; SUMMARY_BUCKETS],
    seq: AtomicU64,
    pending_init: AtomicUsize,
    decode_members: DecodeMembers,
    overflow_roster: Option<Arc<PoolOverflowRoster>>,
}

impl PoolRoutingSummary {
    fn new_empty(
        len: usize,
        decode_members: DecodeMembers,
        overflow_roster: Option<Arc<PoolOverflowRoster>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            len,
            counts: std::array::from_fn(|_| AtomicUsize::new(0)),
            seq: AtomicU64::new(if len == 0 { 0 } else { EPOCH_STEP + 1 }),
            pending_init: AtomicUsize::new(usize::from(len != 0)),
            decode_members,
            overflow_roster,
        })
    }

    /// Pre-built overflow roster constructed during gRPC PD pool publication, if applicable.
    #[inline]
    pub fn overflow_roster(&self) -> Option<&Arc<PoolOverflowRoster>> {
        self.overflow_roster.as_ref()
    }

    /// Precomputed membership signature over the worker handle incarnations in this published pool,
    /// passed to [`crate::load::state::LoadSnapshot::decode_active_kv_mean_for_pool`].
    #[inline]
    pub const fn decode_members(&self) -> DecodeMembers {
        self.decode_members
    }

    fn complete_init_step(&self) {
        if self.pending_init.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.seq.fetch_sub(1, Ordering::Release);
        }
    }

    fn finish_initial(&self, initial: [usize; SUMMARY_BUCKETS]) {
        if self.len == 0 {
            return;
        }
        for (bucket, count) in initial.into_iter().enumerate().filter(|&(_, c)| c != 0) {
            self.counts[bucket].fetch_add(count, Ordering::AcqRel);
        }
        self.complete_init_step();
    }

    /// A runtime whose summaries lock is held attaches when the holder unlocks; until then
    /// [`Self::try_snapshot`] returns `None`.
    pub fn from_runtimes(runtimes: &[Arc<WorkerRuntime>]) -> Arc<Self> {
        let summary = Self::new_empty(runtimes.len(), DecodeMembers::default(), None);
        let mut initial = [0usize; SUMMARY_BUCKETS];
        for rt in runtimes {
            if let Some(state) = rt.attach_routing_summary(&summary) {
                initial[state as usize] += 1;
            }
        }
        summary.finish_initial(initial);
        summary
    }

    /// Returns `None` for empty lists or lists containing a custom or superseded `Worker`; while a
    /// runtime's summaries lock is held, `try_snapshot` returns `None` until the holder unlocks.
    pub fn from_workers(workers: &[Arc<dyn Worker>]) -> Option<Arc<Self>> {
        fn basic_of(worker: &Arc<dyn Worker>) -> Option<&BasicWorker> {
            let object: &dyn Any = &**worker;
            object
                .downcast_ref::<BasicWorker>()
                .filter(|b| !b.superseded.load(Ordering::Acquire))
        }
        if workers.is_empty() || !workers.iter().all(|w| basic_of(w).is_some()) {
            return None;
        }
        let is_grpc_pd = workers.iter().all(|w| {
            *w.connection_mode() == ConnectionMode::Grpc
                && matches!(*w.worker_type(), WorkerType::Prefill | WorkerType::Decode)
        });
        let overflow_roster = is_grpc_pd
            .then(|| PoolOverflowRoster::from_workers(workers))
            .flatten();
        let summary = Self::new_empty(
            workers.len(),
            DecodeMembers::from_workers(workers),
            overflow_roster,
        );
        let mut initial = [0usize; SUMMARY_BUCKETS];
        for worker in workers {
            let runtime = basic_of(worker)?.runtime.load();
            if let Some(state) = runtime.attach_routing_summary(&summary) {
                initial[state as usize] += 1;
            }
        }
        if !workers.iter().all(|w| basic_of(w).is_some()) {
            return None;
        }
        summary.finish_initial(initial);
        Some(summary)
    }

    /// [`Self::from_workers`] of each of the `N` parts that `part_of` puts a worker's type in. A
    /// type whose part is `N` or more is in none. It blocks on nothing.
    pub fn by_worker_type<const N: usize>(
        workers: &[Arc<dyn Worker>],
        part_of: impl Fn(WorkerType) -> usize,
    ) -> [Option<Arc<Self>>; N] {
        let mut parts: [Vec<Arc<dyn Worker>>; N] = std::array::from_fn(|_| Vec::new());
        for worker in workers {
            if let Some(part) = parts.get_mut(part_of(*worker.worker_type())) {
                part.push(Arc::clone(worker));
            }
        }
        parts.map(|part| Self::from_workers(&part))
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

    /// True when every member of each pool is [`PublishedRouting::Available`] at one quiescent instant.
    #[inline]
    pub fn all_available_in<const N: usize>(pools: [&Self; N]) -> bool {
        let mut seqs = [0u64; N];
        for i in 0..N {
            let seq = pools[i].seq.load(Ordering::Acquire);
            if seq & IN_FLIGHT_MASK != 0 {
                return false;
            }
            let avail = pools[i].counts[AVAILABLE_BUCKET].load(Ordering::Relaxed);
            summary_hook(i as u8);
            if avail != pools[i].len {
                return false;
            }
            seqs[i] = seq;
        }
        fence(Ordering::Acquire);
        (0..N).all(|i| pools[i].seq.load(Ordering::Relaxed) == seqs[i])
    }

    /// Returns `false` if initialization or a writer is in flight or raced.
    #[inline]
    pub fn all_available(&self) -> bool {
        Self::all_available_in([self])
    }

    /// Loads each `seq` (Acquire, rejecting in-flight) and the counts before `fence(Acquire)`, then
    /// re-checks every `seq`; pairs with the writer's three-pass protocol.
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

    /// Non-blocking snapshot of all four counts; `None` if initialization or a writer is in flight
    /// or raced.
    #[inline]
    pub fn try_snapshot(&self) -> Option<PoolRoutingSnapshot> {
        Self::read_coherent([self]).map(|[s]| s)
    }

    /// Counts of two pools read at one instant, without blocking; `None` if initialization or a
    /// writer is in flight or raced.
    #[inline]
    pub fn coherent_pair(
        first: &Self,
        second: &Self,
    ) -> Option<(PoolRoutingSnapshot, PoolRoutingSnapshot)> {
        Self::read_coherent([first, second]).map(|[a, b]| (a, b))
    }

    /// Counts of three pools read at one instant, without blocking; `None` if initialization or a
    /// writer is in flight or raced.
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
    pending_mutations: u64,
    inline: [Option<(Weak<PoolRoutingSummary>, usize)>; 4],
    overflow: Vec<(Weak<PoolRoutingSummary>, usize)>,
    overflow_watchers: Vec<(Weak<PoolOverflowRoster>, u32)>,
    published_ready: Option<bool>,
}

impl RoutingSummaries {
    fn mark_pending(&self, s: &PoolRoutingSummary) {
        if self.pending_mutations != 0 {
            s.seq
                .fetch_add(EPOCH_STEP + self.pending_mutations, Ordering::Relaxed);
        }
    }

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
        self.mark_pending(summary);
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
            self.mark_pending(summary);
            self.inline[i]
                .replace((Arc::downgrade(summary), 1))
                .map(|(old, _)| old)
        } else {
            self.mark_pending(summary);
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

    fn notify(&mut self, before: u8, after: u8, publish: impl FnOnce()) {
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

    fn collect_live_overflow(&mut self, only_with_listeners: bool) -> LiveOverflowRosters {
        let mut live = LiveOverflowRosters::default();
        if self.overflow_watchers.is_empty() {
            return live;
        }
        let mut i = 0;
        while i < self.overflow_watchers.len() {
            let Some(roster) = self.overflow_watchers[i].0.upgrade() else {
                self.overflow_watchers.swap_remove(i);
                continue;
            };
            if !only_with_listeners || roster.has_listeners() {
                live.push(roster, self.overflow_watchers[i].1 as usize);
            }
            i += 1;
        }
        live
    }
}

#[derive(Default)]
struct LiveOverflowRosters {
    inline: [Option<(Arc<PoolOverflowRoster>, usize)>; 4],
    n: usize,
    extra: Vec<(Arc<PoolOverflowRoster>, usize)>,
}

impl LiveOverflowRosters {
    fn push(&mut self, roster: Arc<PoolOverflowRoster>, idx: usize) {
        if self.n < self.inline.len() {
            self.inline[self.n] = Some((roster, idx));
            self.n += 1;
        } else {
            self.extra.push((roster, idx));
        }
    }

    fn iter(&self) -> impl Iterator<Item = &(Arc<PoolOverflowRoster>, usize)> {
        self.inline[..self.n].iter().flatten().chain(&self.extra)
    }
}

#[derive(Debug)]
enum PendingObserver {
    Summary(Weak<PoolRoutingSummary>),
    Overflow(Weak<PoolOverflowRoster>, u32),
}

#[derive(Debug)]
struct PendingSummary {
    observer: PendingObserver,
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
pub(crate) fn summary_hook(_point: u8) {
    #[cfg(test)]
    if let Some(f) = SUMMARY_HOOK.get() {
        f(_point);
    }
}

#[cfg(test)]
std::thread_local! {
    static OBSERVER_UNLOCK_HOOK: std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
}

#[inline(always)]
fn unlock_observer_write<T>(guard: MutexGuard<'_, T>) {
    drop(guard);
    #[cfg(test)]
    if let Some(f) = OBSERVER_UNLOCK_HOOK.get() {
        f();
    }
}

/// Alone on its cache lines: every routing decision may load it, and a write beside it would cost
/// each a miss.
#[repr(align(128))]
struct PublishedWord(AtomicU64);

static PUBLISHED_WORD: PublishedWord = PublishedWord(AtomicU64::new(1));

/// A caller that reads it before a check and reads the same value again knows no worker's
/// published routing state changed in between. For pool-level availability without a
/// process-wide word load, use [`PoolRoutingSummary`].
#[inline]
pub fn published_word() -> u64 {
    PUBLISHED_WORD.0.load(Ordering::Acquire)
}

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

const LOAD_TIMELINE_CAP: usize = 512;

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

    /// `None` if `start` predates retained history or the count changed during `(start, end]`.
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

    /// `None` if `earliest` predates retained history; otherwise the count at `at`.
    fn load_at_if_retained(&self, earliest: Instant, at: Instant) -> Option<usize> {
        if self
            .entries
            .front()
            .is_none_or(|&(first, _)| first > earliest)
        {
            return None;
        }
        let idx = self.entries.partition_point(|&(t, _)| t <= at);
        idx.checked_sub(1).map(|i| self.entries[i].1)
    }
}

/// Shared mutable worker state preserved across same-URL replacements.
#[derive(Debug)]
pub struct WorkerRuntime {
    /// One word, so that a read has the [`Facts`] of one moment. The stall byte's low 7 bits hold a
    /// [`StallReason`] (0 = none); its high bit is the private `STALL_PROVISIONAL_UNREACHABLE_BIT`.
    facts: AtomicU64,
    status_epoch: AtomicU64,
    cache_trace_epochs_valid: AtomicBool,
    consecutive_failures: AtomicUsize,
    consecutive_successes: AtomicUsize,
    total_pending_probes: AtomicUsize,
    load_counter: AtomicUsize,
    /// Hybrid boundary mask for prefill overflow load watchers ([`encode_overflow_load_watch`]):
    /// `0` = none; bit 63 clear = exact bits `1..=62` for thresholds `<= 62`; bit 63 set = 16-bit
    /// `anchor` (`47..=62`), 16-bit `outlier` (`31..=46`), 30-bit window (`1..=30`), bit `0`
    /// fallback (`< outlier`, or `> u16::MAX` when `anchor == 0`). Adjacent to `load_counter`.
    overflow_load_watch: AtomicU64,
    load_key: LoadKey,
    load_timeline_enabled: AtomicBool,
    load_timeline: Mutex<LoadTimeline>,
    /// Admission must claim against the engine's running window, not read `load_counter`: two
    /// dispatches that saw the last free slot would both send.
    pd_admitted: AtomicUsize,
    /// Updated only under the queue's lock.
    pd_waiting_rooms: AtomicUsize,
    pd_queue: Mutex<PdQueue>,
    processed_counter: AtomicUsize,
    worker_routing_key_load: WorkerRoutingKeyLoad,
    revision: AtomicU64,
    drained_at: AtomicU64,
    /// When the transport cooldown ends, in [`super::health::liveness::now_ms`] milliseconds; 0 while
    /// none stands. Moves with the fact, under `liveness_lock`.
    cooldown_until_ms: AtomicU64,
    /// Serializes liveness's moves of the veto and `engine_stalled`. Taken inside the load
    /// monitor's reports lock, the registry's mutation lock, and the collector's slot lock,
    /// outside `publish_lock` and `prefill`.
    liveness_lock: Mutex<()>,
    liveness_signalled: AtomicBool,
    /// Series table index plus one (0 = none yet), with `BREAKER_OPEN_BIT` when the breaker is open
    /// and `STALE_BIT` when a retired instance or a publish without a quiet moment marked it.
    published_state: AtomicU8,
    /// Exact overflow routing classification kept in lockstep with `published_state` and
    /// `routing_summaries.published_ready` (distinguishes stalled+overloaded from live overloaded).
    published_overflow_state: AtomicU8,
    overflow_load_watchers: Mutex<Vec<OverflowLoadWatcher>>,
    /// Held from the read of the facts to the last gauge write: racing publishes would otherwise
    /// leave two series at 1, or a stale code over a fresh one.
    publish_lock: Mutex<()>,
    /// Fast-path flag paired with `pending_summaries` so uncontended unlocks skip `ArcSwap::load`.
    has_pending_summaries: AtomicBool,
    routing_summaries: Mutex<RoutingSummaries>,
    pending_summaries: ArcSwapOption<PendingSummary>,
    /// In [`super::health::liveness::now_ms`] milliseconds.
    last_contact_ms: AtomicU64,
    last_sibling_contact_ms: AtomicU64,
    last_waiting_reqs: AtomicI64,
    contact_state: AtomicU64,
    stream_refused_ms: AtomicU64,
    unreachable_since_ms: Mutex<u64>,
    pushed_loads: AtomicBool,
    load_record_seq: AtomicU64,
    engine_stalled: AtomicBool,
    contact_wake: Arc<Notify>,
    admitted_at_ms: AtomicU64,
    warmup_base_admitted_ms: AtomicU64,
    warmup_base_blocks: AtomicUsize,
    divert_until_ms: AtomicU64,
    /// Per-engine streaming activity counters and busy clock.
    activity: ArcSwap<EngineActivity>,
    has_load_observers: AtomicBool,
    load_observers: ArcSwapOption<Box<[LoadObserverEntry]>>,
    load_observers_write: Mutex<u64>,
    has_readiness_observers: AtomicBool,
    readiness_scope_id: u64,
    next_readiness_observer_id: AtomicU64,
    readiness_observers: ArcSwapOption<Box<[ReadinessObserverEntry]>>,
    readiness_observers_write: Mutex<()>,
    kv_events: OnceLock<Box<KvEventStats>>,
    pub(crate) liveness_guard: ArcSwapOption<WorkerLivenessGuard>,
}

/// Per-engine streaming activity and busy-clock state, shared across same-engine replacements and
/// replaced when a worker moves to a different engine identity.
#[derive(Debug)]
pub struct EngineActivity {
    last_token_ms: AtomicU64,
    busy_since_ms: AtomicU64,
    active_requests: AtomicUsize,
    tracked_in_flight: AtomicUsize,
    producing_streams: AtomicUsize,
    last_load_sample: AtomicUsize,
    /// One lock for the whole book: a request's end racing another's start would otherwise lose
    /// the busy interval.
    prefill: Mutex<PrefillBook>,
    encoded_cold_start_answered: AtomicBool,
    encoded_cold_start: Mutex<ColdStartClock>,
}

impl EngineActivity {
    pub(crate) fn new(now_ms: u64) -> Self {
        Self {
            last_token_ms: AtomicU64::new(now_ms),
            busy_since_ms: AtomicU64::new(0),
            active_requests: AtomicUsize::new(0),
            tracked_in_flight: AtomicUsize::new(0),
            producing_streams: AtomicUsize::new(0),
            last_load_sample: AtomicUsize::new(0),
            prefill: Mutex::new(PrefillBook::default()),
            encoded_cold_start_answered: AtomicBool::new(false),
            encoded_cold_start: Mutex::new(ColdStartClock::default()),
        }
    }

    /// Record that a prefill started on this engine generation.
    pub fn note_prefill_started(&self, tokens: u64, timed: bool) {
        self.note_prefill_started_at(tokens, timed, super::health::liveness::now_ms().max(1));
    }

    /// [`Self::note_prefill_started`] at `now_ms` on the gateway clock.
    pub fn note_prefill_started_at(&self, tokens: u64, timed: bool, now_ms: u64) {
        self.prefill.lock().started(tokens, timed, now_ms);
    }

    /// Record that a prefill finished on this engine generation.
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

    /// Estimated prefill throughput for this engine generation, or `0` until sampled.
    pub fn prefill_rate_tps(&self) -> u64 {
        self.prefill.lock().rate_tps
    }

    /// Estimated time to drain the prefill backlog on this engine generation.
    pub fn prefill_backlog(&self) -> Duration {
        self.prefill.lock().eta(0)
    }

    /// Estimated prefill time for `tokens` behind this engine generation's pending backlog.
    pub fn prefill_eta(&self, tokens: u64) -> Duration {
        self.prefill.lock().eta(tokens)
    }

    /// Time since this engine generation last answered a prefill, or `None` if it never has.
    pub fn prefill_answered_ago(&self) -> Option<Duration> {
        self.prefill_answered_ago_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_answered_ago`] as of `now_ms` on the gateway clock.
    pub fn prefill_answered_ago_at(&self, now_ms: u64) -> Option<Duration> {
        self.prefill.lock().answered_ago(now_ms)
    }

    /// Stamp now as the last time a decode worker showed output from KV this engine generation
    /// handed off.
    pub fn note_prefill_handoff(&self) {
        self.note_prefill_handoff_at(super::health::liveness::now_ms().max(1));
    }

    /// [`Self::note_prefill_handoff`] at `now_ms` on the gateway clock.
    pub fn note_prefill_handoff_at(&self, now_ms: u64) {
        self.prefill.lock().handed_off(now_ms);
    }

    /// Time since this engine generation's last decode-witnessed KV handoff, or `None`.
    pub fn prefill_handed_off_ago(&self) -> Option<Duration> {
        self.prefill_handed_off_ago_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_handed_off_ago`] as of `now_ms` on the gateway clock.
    pub fn prefill_handed_off_ago_at(&self, now_ms: u64) -> Option<Duration> {
        self.prefill.lock().handed_off_ago(now_ms)
    }

    /// Whether `tokens` or a pending prompt exceeds the longest prompt this engine generation has
    /// answered.
    pub fn prefill_cold_shape(&self, tokens: u64) -> bool {
        self.prefill.lock().cold_shape(tokens)
    }

    /// Duration of this engine generation's current unanswered prefill run, or `None`.
    pub fn prefill_unanswered_run(&self) -> Option<Duration> {
        self.prefill_unanswered_run_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_unanswered_run`] as of `now_ms` on the gateway clock.
    pub fn prefill_unanswered_run_at(&self, now_ms: u64) -> Option<Duration> {
        self.prefill.lock().unanswered_run(now_ms)
    }

    /// Cumulative unanswered prefill time on this engine generation since its last answer.
    pub fn prefill_unanswered_total(&self) -> Duration {
        self.prefill_unanswered_total_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::prefill_unanswered_total`] as of `now_ms` on the gateway clock.
    pub fn prefill_unanswered_total_at(&self, now_ms: u64) -> Duration {
        self.prefill.lock().unanswered_total(now_ms)
    }

    /// Whether this engine generation has answered a behind-encode prefill.
    #[inline]
    pub fn encoded_cold_start_answered(&self) -> bool {
        self.encoded_cold_start_answered.load(Ordering::Acquire)
    }

    /// Record that a behind-encode prefill started on this engine generation.
    pub fn note_encoded_cold_start_started(&self) {
        self.note_encoded_cold_start_started_at(super::health::liveness::now_ms().max(1));
    }

    /// [`Self::note_encoded_cold_start_started`] at `now_ms` on the gateway clock.
    pub fn note_encoded_cold_start_started_at(&self, now_ms: u64) {
        if self.encoded_cold_start_answered() {
            return;
        }
        self.encoded_cold_start.lock().started(now_ms);
    }

    /// Record that a behind-encode prefill finished on this engine generation.
    pub fn note_encoded_cold_start_ended(&self, answered: bool) {
        self.note_encoded_cold_start_ended_at(answered, super::health::liveness::now_ms().max(1));
    }

    /// [`Self::note_encoded_cold_start_ended`] at `now_ms` on the gateway clock.
    pub fn note_encoded_cold_start_ended_at(&self, answered: bool, now_ms: u64) {
        if self.encoded_cold_start_answered() {
            return;
        }
        if self.encoded_cold_start.lock().ended(answered, now_ms) {
            self.encoded_cold_start_answered
                .store(true, Ordering::Release);
        }
    }

    /// Unanswered behind-encode time before this engine generation's first encoded answer, or
    /// `None` once warm.
    pub fn encoded_cold_start_unanswered_total(&self) -> Option<Duration> {
        self.encoded_cold_start_unanswered_total_at(super::health::liveness::now_ms().max(1))
    }

    /// [`Self::encoded_cold_start_unanswered_total`] as of `now_ms` on the gateway clock.
    pub fn encoded_cold_start_unanswered_total_at(&self, now_ms: u64) -> Option<Duration> {
        if self.encoded_cold_start_answered() {
            return None;
        }
        self.encoded_cold_start.lock().unanswered_total(now_ms)
    }

    pub fn note_tracked_started(&self) {
        self.note_tracked_started_at(super::health::liveness::now_ms());
    }

    pub fn note_tracked_started_at(&self, now_ms: u64) {
        if self.tracked_in_flight.fetch_add(1, Ordering::Relaxed) == 0 {
            self.busy_since_ms.store(now_ms.max(1), Ordering::Relaxed);
        }
    }

    pub fn note_tracked_ended(&self) {
        let _ =
            self.tracked_in_flight
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |tracked| {
                    Some(tracked.saturating_sub(1))
                });
    }

    pub fn note_output_started(&self) {
        self.producing_streams.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_output_ended(&self) {
        let _ = self
            .producing_streams
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(1))
            });
    }

    pub fn output_silence(&self) -> Option<Duration> {
        (self.producing_streams.load(Ordering::Relaxed) > 0)
            .then(|| WorkerRuntime::age_of(self.last_token_ms.load(Ordering::Relaxed)))
    }

    pub fn note_engine_progress_at(&self, now: u64) {
        if self.last_token_ms.load(Ordering::Relaxed) < now {
            self.last_token_ms.fetch_max(now, Ordering::Relaxed);
        }
    }

    pub(crate) fn tracked_load(&self) -> usize {
        self.tracked_in_flight.load(Ordering::Relaxed)
    }

    pub(crate) fn progress_reference_ms(&self) -> u64 {
        self.last_token_ms
            .load(Ordering::Relaxed)
            .max(self.busy_since_ms.load(Ordering::Relaxed))
    }

    pub(crate) fn token_progress_age(&self) -> Duration {
        WorkerRuntime::age_of(self.progress_reference_ms())
    }

    pub(crate) fn note_request_started(&self) {
        if self.active_requests.fetch_add(1, Ordering::Relaxed) == 0 {
            self.busy_since_ms
                .store(super::health::liveness::now_ms().max(1), Ordering::Relaxed);
        }
    }

    pub(crate) fn note_request_ended(&self) {
        if self
            .active_requests
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
            == Ok(1)
        {
            self.busy_since_ms.store(0, Ordering::Relaxed);
        }
    }
}

/// Low on purpose: a higher prior can call a cold engine wedged on a burst of long prompts before
/// it can have answered.
pub(crate) const COLD_PREFILL_TOKENS_PER_SEC: u64 = 10_000;

const PREFILL_WINDOW_MS: u64 = 1_000;

const PREFILL_AVERAGE_SPAN_MS: u64 = 30_000;

const TRANSPORT_FAILED_BIT: u64 = 1;
const FAILURE_QUEUED_BIT: u64 = 1 << 1;
const FAILURE_BITS: u64 = TRANSPORT_FAILED_BIT | FAILURE_QUEUED_BIT;
const FAILURE_SEQ_SHIFT: u32 = 2;
const FAILURE_SEQ_BITS: u32 = 31;
const FAILURE_SEQ_STEP: u64 = 1 << FAILURE_SEQ_SHIFT;
const FAILURE_SEQ_MASK: u64 = ((1u64 << FAILURE_SEQ_BITS) - 1) << FAILURE_SEQ_SHIFT;
const CONTACT_EPOCH_SHIFT: u32 = FAILURE_SEQ_SHIFT + FAILURE_SEQ_BITS;
const CONTACT_EPOCH_STEP: u64 = 1u64 << CONTACT_EPOCH_SHIFT;
const CONTACT_EPOCH_MASK: u64 = !((1u64 << CONTACT_EPOCH_SHIFT) - 1);

fn bump_failure_seq(cur: u64) -> u64 {
    let next = (cur & FAILURE_SEQ_MASK).wrapping_add(FAILURE_SEQ_STEP) & FAILURE_SEQ_MASK;
    (cur & !FAILURE_SEQ_MASK) | next
}

fn advance_epoch_word(cur: u64) -> u64 {
    (cur & CONTACT_EPOCH_MASK).wrapping_add(CONTACT_EPOCH_STEP) | (cur & FAILURE_SEQ_MASK)
}

#[derive(Debug, Default)]
struct ColdStartClock {
    answered: bool,
    pending: u32,
    run_since_ms: u64,
    unanswered_ms: u64,
}

impl ColdStartClock {
    fn started(&mut self, now_ms: u64) {
        if self.answered {
            return;
        }
        if self.pending == 0 {
            self.run_since_ms = now_ms.max(1);
        }
        self.pending = self.pending.saturating_add(1);
    }

    fn ended(&mut self, answered: bool, now_ms: u64) -> bool {
        if self.answered {
            return false;
        }
        self.pending = self.pending.saturating_sub(1);
        if answered {
            self.answered = true;
            self.pending = 0;
            self.run_since_ms = 0;
            self.unanswered_ms = 0;
            return true;
        }
        if self.pending == 0 && self.run_since_ms > 0 {
            self.unanswered_ms = self
                .unanswered_ms
                .saturating_add(now_ms.saturating_sub(self.run_since_ms));
            self.run_since_ms = 0;
        }
        false
    }

    fn unanswered_total(&self, now_ms: u64) -> Option<Duration> {
        (!self.answered).then(|| {
            let open = if self.pending > 0 && self.run_since_ms > 0 {
                now_ms.saturating_sub(self.run_since_ms)
            } else {
                0
            };
            Duration::from_millis(self.unanswered_ms.saturating_add(open))
        })
    }
}

/// Only streaming prompts are timed; a non-streaming prompt counts in the backlog but opens no busy
/// interval and makes no sample.
#[derive(Debug, Default)]
struct PrefillBook {
    pending: u64,
    timed: u64,
    /// Zero until a window of first tokens has been seen.
    rate_tps: u64,
    average_tokens: u64,
    average_busy_ms: u64,
    busy_since_ms: Option<u64>,
    window_busy_ms: u64,
    window_tokens: u64,
    last_answer_ms: u64,
    last_timed_answer_ms: u64,
    last_handoff_ms: u64,
    pending_prompts: BTreeMap<u64, u32>,
    longest_answered: u64,
    run_since_ms: u64,
    run_answered: bool,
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
            // With no timed prompt left, the interval closes banking only time up to the latest
            // timed answer; an untimed answer put no tokens in the window.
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

    fn window_span_ms(&self, now_ms: u64) -> u64 {
        let open = self
            .busy_since_ms
            .map_or(0, |since| now_ms.saturating_sub(since));
        self.window_busy_ms.saturating_add(open)
    }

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
            self.busy_since_ms = Some(now_ms);
        }
    }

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

    fn answered_ago(&self, now_ms: u64) -> Option<Duration> {
        (self.last_answer_ms > 0)
            .then(|| Duration::from_millis(now_ms.saturating_sub(self.last_answer_ms)))
    }

    fn handed_off(&mut self, now_ms: u64) {
        self.last_handoff_ms = self.last_handoff_ms.max(now_ms);
    }

    fn handed_off_ago(&self, now_ms: u64) -> Option<Duration> {
        (self.last_handoff_ms > 0)
            .then(|| Duration::from_millis(now_ms.saturating_sub(self.last_handoff_ms)))
    }

    fn unanswered_run(&self, now_ms: u64) -> Option<Duration> {
        (self.run_since_ms > 0 && !self.run_answered).then(|| {
            Duration::from_millis(
                self.unanswered_ms
                    .saturating_add(now_ms.saturating_sub(self.run_since_ms)),
            )
        })
    }

    fn unanswered_total(&self, now_ms: u64) -> Duration {
        let run = if self.run_since_ms > 0 && !self.run_answered {
            now_ms.saturating_sub(self.run_since_ms)
        } else {
            0
        };
        Duration::from_millis(self.unanswered_ms.saturating_add(run))
    }

    fn cold_shape(&self, extra: u64) -> bool {
        let longest_pending = self
            .pending_prompts
            .keys()
            .next_back()
            .copied()
            .unwrap_or(0);
        self.longest_answered > 0 && longest_pending.max(extra) > self.longest_answered
    }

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
    Claimed,
    Queued {
        place: u64,
        wake: Option<Arc<Notify>>,
    },
}

#[derive(Debug, Default)]
struct PdQueue {
    next: u64,
    waiting: VecDeque<PdPlace>,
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
            facts: AtomicU64::new((initial_status as u64) << STATUS),
            status_epoch: AtomicU64::new(0),
            cache_trace_epochs_valid: AtomicBool::new(!matches!(
                initial_status,
                WorkerStatus::NotReady | WorkerStatus::Failed
            )),
            consecutive_failures: AtomicUsize::new(0),
            consecutive_successes: AtomicUsize::new(0),
            total_pending_probes: AtomicUsize::new(0),
            load_counter: AtomicUsize::new(0),
            load_key: LoadKey::for_url(url),
            load_timeline_enabled: AtomicBool::new(false),
            load_timeline: Mutex::new(LoadTimeline::default()),
            pd_admitted: AtomicUsize::new(0),
            pd_waiting_rooms: AtomicUsize::new(0),
            pd_queue: Mutex::new(PdQueue::default()),
            processed_counter: AtomicUsize::new(0),
            worker_routing_key_load: WorkerRoutingKeyLoad::new(url),
            revision: AtomicU64::new(0),
            drained_at: AtomicU64::new(0),
            cooldown_until_ms: AtomicU64::new(0),
            liveness_lock: Mutex::new(()),
            liveness_signalled: AtomicBool::new(false),
            published_state: AtomicU8::new(0),
            published_overflow_state: AtomicU8::new(OverflowRouting::Uncertain as u8),
            overflow_load_watch: AtomicU64::new(OVERFLOW_LOAD_WATCH_NONE),
            overflow_load_watchers: Mutex::new(Vec::new()),
            publish_lock: Mutex::new(()),
            has_pending_summaries: AtomicBool::new(false),
            routing_summaries: Mutex::new(RoutingSummaries {
                published_ready: Some(initial_status == WorkerStatus::Ready),
                ..Default::default()
            }),
            pending_summaries: ArcSwapOption::empty(),
            last_contact_ms: AtomicU64::new(super::health::liveness::now_ms()),
            last_sibling_contact_ms: AtomicU64::new(0),
            last_waiting_reqs: AtomicI64::new(0),
            contact_state: AtomicU64::new(0),
            stream_refused_ms: AtomicU64::new(0),
            unreachable_since_ms: Mutex::new(u64::MAX),
            pushed_loads: AtomicBool::new(false),
            load_record_seq: AtomicU64::new(0),
            engine_stalled: AtomicBool::new(false),
            contact_wake: Arc::new(Notify::new()),
            admitted_at_ms: AtomicU64::new(super::health::liveness::now_ms()),
            warmup_base_admitted_ms: AtomicU64::new(u64::MAX),
            warmup_base_blocks: AtomicUsize::new(0),
            divert_until_ms: AtomicU64::new(0),
            activity: ArcSwap::from_pointee(EngineActivity::new(super::health::liveness::now_ms())),
            has_load_observers: AtomicBool::new(false),
            load_observers: ArcSwapOption::empty(),
            load_observers_write: Mutex::new(0),
            has_readiness_observers: AtomicBool::new(false),
            readiness_scope_id: NEXT_READINESS_SCOPE_ID.fetch_add(1, Ordering::Relaxed),
            next_readiness_observer_id: AtomicU64::new(1),
            readiness_observers: ArcSwapOption::empty(),
            readiness_observers_write: Mutex::new(()),
            kv_events: OnceLock::new(),
            liveness_guard: ArcSwapOption::empty(),
        }
    }

    /// Dense slot handle for O(1) scored-load lookup in [`crate::load::state::LoadSnapshot`].
    #[inline(always)]
    pub fn load_key(&self) -> &LoadKey {
        &self.load_key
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

    /// The baseline is the count first seen for the current admission, since a restarted engine's
    /// stale blocks stay indexed; it drops to zero if the index was cleared.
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

    pub fn engine_activity(&self) -> Arc<EngineActivity> {
        self.activity.load_full()
    }

    pub(crate) fn replace_activity(&self, activity: Arc<EngineActivity>) {
        if activity.tracked_in_flight.load(Ordering::Relaxed) == 0
            && activity.active_requests.load(Ordering::Relaxed) == 0
        {
            activity
                .last_token_ms
                .store(super::health::liveness::now_ms(), Ordering::Relaxed);
        }
        self.activity.store(activity);
    }

    pub fn note_transport_failure(&self) {
        let _g = self.unreachable_since_ms.lock();
        self.contact_state
            .update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
                bump_failure_seq(cur) | TRANSPORT_FAILED_BIT
            });
    }

    pub(crate) fn contact_failure_seq(&self) -> u64 {
        self.contact_state.load(Ordering::Acquire) & FAILURE_SEQ_MASK
    }

    pub(crate) fn queue_contact_failure(&self) -> u64 {
        self.contact_state
            .update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                bump_failure_seq(cur) | FAILURE_QUEUED_BIT
            })
            & CONTACT_EPOCH_MASK
    }

    pub(crate) fn note_contact_failure(
        &self,
        stall: Duration,
        observed_epoch: u64,
    ) -> Option<Option<StallReason>> {
        let mut since = self.unreachable_since_ms.lock();
        if self
            .contact_state
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                ((cur & CONTACT_EPOCH_MASK) == observed_epoch)
                    .then_some((cur & !FAILURE_QUEUED_BIT) | TRANSPORT_FAILED_BIT)
            })
            .is_err()
        {
            return None;
        }
        let prev = self.liveness_veto();
        if prev == Some(StallReason::Unreachable) {
            *since = super::health::liveness::now_ms();
            return None;
        }
        if self.contact_age() < stall {
            return None;
        }
        // Hold `publish_lock` across the provisional check and commit while keeping the provisional
        // bit private from lock-free `stall_reason()` readers.
        let _publish = self.publish_lock.lock();
        let prev_raw = prev.map_or(0, |r| r as u8);
        self.move_fact(STALL, prev_raw | STALL_PROVISIONAL_UNREACHABLE_BIT);
        fence(Ordering::SeqCst);
        #[cfg(test)]
        tests::fire_provisional_stall_hook(tests::ProvisionalStallPoint::BeforeEpochCheck);
        if self.contact_state.load(Ordering::Acquire) & CONTACT_EPOCH_MASK != observed_epoch {
            self.move_fact(STALL, prev_raw);
            return None;
        }
        #[cfg(test)]
        tests::fire_provisional_stall_hook(tests::ProvisionalStallPoint::BeforeCommit);
        self.set_stall_locked(&mut since, Some(StallReason::Unreachable));
        Some(prev)
    }

    pub(crate) fn try_release_unreachable_trial(&self, trial: Duration) -> bool {
        let mut since = self.unreachable_since_ms.lock();
        if trial.is_zero()
            || self.liveness_veto() != Some(StallReason::Unreachable)
            || Self::age_of(self.stream_refused_ms.load(Ordering::Acquire).max(*since)) < trial
        {
            return false;
        }
        self.stream_refused_ms.store(0, Ordering::Release);
        self.contact_state
            .fetch_and(!TRANSPORT_FAILED_BIT, Ordering::Release);
        self.set_stall_locked(&mut since, None)
    }

    /// A failure of the worker's own transport, or a sibling's stream that the engine refused with
    /// nothing heard from the worker since.
    pub fn transport_failure_pending(&self) -> bool {
        self.silent_since_failure(Duration::ZERO)
    }

    pub(crate) fn note_stream_refused(&self) {
        let now = super::health::liveness::now_ms();
        self.stream_refused_ms.store(now, Ordering::Release);
    }

    /// Whether nothing was heard for `stall` behind a failure: on the worker's own transport where
    /// that failed, and on a sibling's too where the engine refused the sibling's stream.
    pub(crate) fn silent_since_failure(&self, stall: Duration) -> bool {
        let own = self.last_contact_ms.load(Ordering::Acquire);
        let heard = own.max(self.last_sibling_contact_ms.load(Ordering::Relaxed));
        let refused = self.stream_refused_ms.load(Ordering::Acquire) >= heard;
        let failed = self.contact_state.load(Ordering::Acquire) & TRANSPORT_FAILED_BIT != 0;
        (failed && Self::age_of(own) >= stall) || (refused && Self::age_of(heard) >= stall)
    }

    pub(crate) fn contact_failure_active(&self) -> bool {
        self.contact_state.load(Ordering::Acquire) & FAILURE_BITS != 0
    }

    pub fn stall_reason(&self) -> Option<StallReason> {
        self.facts().stall()
    }

    /// [`Self::stall_reason`] without the cooldown: what the liveness rules set and end.
    pub(crate) fn liveness_veto(&self) -> Option<StallReason> {
        StallReason::from_u8((self.facts().0 >> STALL) as u8)
    }

    pub(crate) fn unreachable_or_provisional(&self) -> bool {
        let raw = (self.facts.load(Ordering::Acquire) >> STALL) as u8;
        raw & STALL_PROVISIONAL_UNREACHABLE_BIT != 0
            || StallReason::from_u8(raw & STALL_REASON_MASK) == Some(StallReason::Unreachable)
    }

    pub(crate) fn has_stall_or_provisional(&self) -> bool {
        (self.facts.load(Ordering::Acquire) >> STALL) as u8 != 0
    }

    fn set_stall_locked(&self, since: &mut u64, reason: Option<StallReason>) -> bool {
        let next = reason.map_or(0, |r| r as u8);
        if self.move_fact(STALL, next) & STALL_REASON_MASK == next {
            return false;
        }
        *since = (reason == Some(StallReason::Unreachable))
            .then(super::health::liveness::now_ms)
            .unwrap_or(u64::MAX);
        true
    }

    /// Set or clear the veto; `true` when it changed.
    pub fn set_stall(&self, reason: Option<StallReason>) -> bool {
        self.set_stall_locked(&mut self.unreachable_since_ms.lock(), reason)
    }

    /// Under [`Self::liveness_lock`], as the one below. `true` when this starts a cooldown, which
    /// then needs a timer.
    pub(crate) fn extend_transport_cooldown(&self) -> bool {
        let until = super::health::liveness::now_ms() + super::health::liveness::COOLDOWN_MS;
        self.cooldown_until_ms.store(until, Ordering::Relaxed);
        self.move_fact(COOLDOWN, 1) == 0
    }

    /// The time left, which a newer failure has moved, or `None` once this has ended the cooldown.
    /// `cut` ends it at once.
    pub(crate) fn end_transport_cooldown(&self, cut: bool) -> Option<Duration> {
        let until = self.cooldown_until_ms.load(Ordering::Relaxed);
        let left = until.saturating_sub(super::health::liveness::now_ms());
        if left > 0 && !cut {
            return Some(Duration::from_millis(left));
        }
        self.cooldown_until_ms.store(0, Ordering::Relaxed);
        self.move_fact(COOLDOWN, 0);
        None
    }

    /// Returns `true` when no signal was waiting, which is when the caller sends one.
    pub(crate) fn mark_liveness_signalled(&self) -> bool {
        !self.liveness_signalled.swap(true, Ordering::AcqRel)
    }

    /// The loop calls this before its sink reads the veto; as a swap it orders against marks so no
    /// move is lost.
    pub(crate) fn liveness_signal_taken(&self) {
        self.liveness_signalled.swap(false, Ordering::AcqRel);
    }

    /// The code of the `smg_worker_state` series published last (0 when none was), with `STALE_BIT`
    /// and `BREAKER_OPEN_BIT` set as they apply.
    pub fn published_state(&self) -> u8 {
        self.published_state.load(Ordering::Acquire)
    }

    /// Classify the last published routing state for O(1) pool-level checks.
    #[inline]
    pub fn published_routing(&self) -> PublishedRouting {
        classify_published_state(self.published_state())
    }

    #[inline]
    pub(crate) fn published_overflow_routing(&self) -> OverflowRouting {
        OverflowRouting::from_u8(self.published_overflow_state.load(Ordering::Acquire))
    }

    fn attach_overflow_locked(
        &self,
        summaries: &mut RoutingSummaries,
        roster: &Arc<PoolOverflowRoster>,
        index: u32,
    ) {
        summaries
            .overflow_watchers
            .retain(|(w, _)| w.strong_count() > 0);
        summaries
            .overflow_watchers
            .push((Arc::downgrade(roster), index));
        if summaries.pending_mutations != 0 {
            if let Ok(pending) = usize::try_from(summaries.pending_mutations) {
                roster.add_pending_mutations(pending);
            } else {
                roster.invalidate();
            }
        }
        let code = self.published_state.load(Ordering::Relaxed);
        let routing = classify_overflow_routing(code, summaries.published_ready);
        self.published_overflow_state
            .store(routing as u8, Ordering::Release);
    }

    pub(crate) fn attach_overflow_routing(&self, roster: &Arc<PoolOverflowRoster>, index: u32) {
        if let Some(mut summaries) = self.routing_summaries.try_lock() {
            self.drain_pending(&mut summaries);
            self.attach_overflow_locked(&mut summaries, roster, index);
            self.unlock_and_drain(summaries);
            return;
        }
        self.attach_overflow_routing_deferred(roster, index);
    }

    #[cold]
    #[inline(never)]
    fn attach_overflow_routing_deferred(&self, roster: &Arc<PoolOverflowRoster>, index: u32) {
        roster.add_pending_init();
        let observer = Arc::downgrade(roster);
        self.pending_summaries.rcu(|head| {
            Some(Arc::new(PendingSummary {
                observer: PendingObserver::Overflow(observer.clone(), index),
                next: head.as_ref().cloned(),
            }))
        });
        self.has_pending_summaries.swap(true, Ordering::Release);
        fence(Ordering::SeqCst);
        if let Some(guard) = self.routing_summaries.try_lock() {
            self.unlock_and_drain(guard);
        }
    }

    pub(crate) fn update_overflow_load(
        &self,
        inner: &Arc<PoolOverflowInner>,
        index: u32,
        thresholds: &[u32],
    ) {
        let mut watchers = self.overflow_load_watchers.lock();
        let ptr = Arc::as_ptr(inner);
        let mut updated = false;
        let active = thresholds.iter().any(|&t| t != 0);
        let mut i = 0;
        while i < watchers.len() {
            if watchers[i].inner.strong_count() == 0 {
                watchers.swap_remove(i);
                continue;
            }
            if std::ptr::eq(watchers[i].inner.as_ptr(), ptr) && watchers[i].index == index {
                if !active {
                    watchers.swap_remove(i);
                    updated = true;
                    continue;
                }
                watchers[i].set_thresholds(thresholds);
                updated = true;
            }
            i += 1;
        }
        if !updated && active {
            let mut entry = OverflowLoadWatcher {
                inner: Arc::downgrade(inner),
                index,
                thresholds: [0; MAX_WATCHER_THRESHOLDS],
                len: 0,
            };
            entry.set_thresholds(thresholds);
            watchers.push(entry);
        }
        Self::store_overflow_load_watch(&self.overflow_load_watch, &watchers);
    }

    fn store_overflow_load_watch(watch: &AtomicU64, watchers: &[OverflowLoadWatcher]) {
        if watchers.is_empty() {
            watch.store(OVERFLOW_LOAD_WATCH_NONE, Ordering::SeqCst);
            return;
        }
        if watchers.len() == 1 {
            watch.store(
                encode_overflow_load_watch(watchers[0].as_slice()),
                Ordering::SeqCst,
            );
            return;
        }
        let mut all = Vec::with_capacity(watchers.len() * 2);
        for entry in watchers {
            all.extend_from_slice(entry.as_slice());
        }
        watch.store(encode_overflow_load_watch(&all), Ordering::SeqCst);
    }

    #[inline(always)]
    fn maybe_notify_overflow_load(&self, before: usize, after: usize) {
        let watch = self.overflow_load_watch.load(Ordering::SeqCst);
        if watch == OVERFLOW_LOAD_WATCH_NONE {
            return;
        }
        if overflow_load_mask_crossed(watch, before, after) {
            self.notify_overflow_load_slow(before, after);
        }
    }

    #[cold]
    #[inline(never)]
    fn notify_overflow_load_slow(&self, before: usize, after: usize) {
        #[cfg(test)]
        OVERFLOW_LOAD_SLOW_CALLS.set(OVERFLOW_LOAD_SLOW_CALLS.get() + 1);
        let mut inline = [const { None }; 4];
        let mut n = 0usize;
        let mut extra = Vec::new();
        {
            let mut watchers = self.overflow_load_watchers.lock();
            let mut i = 0;
            while i < watchers.len() {
                let Some(inner) = watchers[i].inner.upgrade() else {
                    watchers.swap_remove(i);
                    continue;
                };
                let idx = watchers[i].index as usize;
                if watchers[i].crosses(before, after) {
                    if n < inline.len() {
                        inline[n] = Some((inner, idx));
                        n += 1;
                    } else {
                        extra.push((inner, idx));
                    }
                }
                i += 1;
            }
            Self::store_overflow_load_watch(&self.overflow_load_watch, &watchers);
        }
        for (inner, idx) in inline[..n].iter().flatten().chain(&extra) {
            inner.on_worker_load_changed(*idx, self);
        }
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

    /// Like [`Self::lock_routing_summaries_for_test`], but leaves pending observers queued on drop.
    #[cfg(test)]
    pub(crate) fn lock_routing_summaries_raw_for_test(&self) -> impl Drop + '_ {
        self.routing_summaries.lock()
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
        // Cleared before the take, so a push after the take raises the flag again.
        // Acquire pairs with every producer's Release RMW sequence on `has_pending_summaries`.
        self.has_pending_summaries.swap(false, Ordering::Acquire);
        summary_hook(15);
        let Some(mut node) = self.pending_summaries.swap(None) else {
            return;
        };
        let state = classify_summary_bucket(self.published_state.load(Ordering::Relaxed));
        loop {
            match &node.observer {
                PendingObserver::Summary(weak) => {
                    if let Some(summary) = weak.upgrade() {
                        let _ = summaries.push(&summary);
                        summary.counts[state as usize].fetch_add(1, Ordering::AcqRel);
                        summary.complete_init_step();
                    }
                }
                PendingObserver::Overflow(weak, index) => {
                    if let Some(roster) = weak.upgrade() {
                        self.attach_overflow_locked(summaries, &roster, *index);
                        roster.finish_attach(*index as usize);
                    }
                }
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

    fn attach_routing_summary(&self, summary: &Arc<PoolRoutingSummary>) -> Option<u8> {
        if let Some(mut guard) = self.routing_summaries.try_lock() {
            let replaced = guard.push(summary);
            let code = self.published_state.load(Ordering::Relaxed);
            self.unlock_and_drain(guard);
            drop(replaced);
            return Some(classify_summary_bucket(code));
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
                observer: PendingObserver::Summary(observer.clone()),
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

    pub(super) fn update_published_state_raw(
        &self,
        next: impl FnOnce(u8) -> Option<u8>,
        next_ready: Option<bool>,
    ) -> (u8, bool) {
        let mut summaries = self.routing_summaries.lock();
        let previous = self.published_state.load(Ordering::Relaxed);
        let prev_overflow = classify_overflow_routing(previous, summaries.published_ready);
        let readiness_changed = next_ready.is_some_and(|ready| {
            let changed = summaries.published_ready != Some(ready);
            summaries.published_ready = Some(ready);
            changed
        });
        let Some(code) = next(previous) else {
            let next_overflow = classify_overflow_routing(previous, summaries.published_ready);
            let live_overflow = if next_overflow == prev_overflow {
                LiveOverflowRosters::default()
            } else {
                self.published_overflow_state
                    .store(next_overflow as u8, Ordering::Release);
                let live = summaries.collect_live_overflow(true);
                for (roster, idx) in live.iter() {
                    roster.on_worker_routing_changed(*idx, self);
                }
                live
            };
            self.unlock_and_drain(summaries);
            drop(live_overflow);
            return (previous, readiness_changed);
        };
        if next_ready.is_none() && code & STALE_BIT != 0 {
            summaries.published_ready = None;
        }
        let next_overflow = classify_overflow_routing(code, summaries.published_ready);
        let (before, after) = (
            classify_summary_bucket(previous),
            classify_summary_bucket(code),
        );
        let store = || {
            self.published_state.store(code, Ordering::Release);
            if next_overflow != prev_overflow {
                self.published_overflow_state
                    .store(next_overflow as u8, Ordering::Release);
            }
        };
        if before == after {
            store();
        } else {
            summaries.notify(before, after, store);
        }
        let live_overflow = if next_overflow == prev_overflow {
            LiveOverflowRosters::default()
        } else {
            let live = summaries.collect_live_overflow(true);
            for (roster, idx) in live.iter() {
                roster.on_worker_routing_changed(*idx, self);
            }
            live
        };
        PUBLISHED_WORD.0.fetch_add(1, Ordering::AcqRel);
        self.unlock_and_drain(summaries);
        drop(live_overflow);
        let stale_marked = code & STALE_BIT != 0 && previous & STALE_BIT == 0;
        (previous, readiness_changed || stale_marked)
    }

    fn push_pending_readiness(&self, cutoff: u64) {
        let id = self.readiness_scope_id;
        let _ = PENDING_READINESS.try_with(|c| {
            let (inl, ovf) = &mut *c.borrow_mut();
            let tail = ovf
                .iter_mut()
                .rev()
                .chain(inl.iter_mut().rev())
                .find(|e| e.0 == id);
            if let Some((_, n, _)) = tail.filter(|e| e.2 == cutoff) {
                *n = n.saturating_add(1);
            } else if let Some(s) = ovf
                .is_empty()
                .then(|| inl.iter_mut().find(|e| e.0 == 0))
                .flatten()
            {
                *s = (id, 1, cutoff);
            } else {
                ovf.push_back((id, 1, cutoff));
            }
        });
    }

    fn take_pending_readiness(&self) -> PendingBatch {
        let id = self.readiness_scope_id;
        PENDING_READINESS
            .try_with(|c| {
                let (inl, ovf) = &mut *c.borrow_mut();
                if inl[0].0 == 0 && ovf.is_empty() {
                    return (None, Vec::new());
                }
                let (mut first, mut rest) = (None, Vec::new());
                let mut push = |item| {
                    if first.is_none() {
                        first = Some(item);
                    } else {
                        rest.push(item);
                    }
                };
                let mut write = 0;
                for read in 0..inl.len() {
                    let e = inl[read];
                    if e.0 == 0 {
                        break;
                    } else if e.0 == id {
                        push((e.1, e.2));
                    } else {
                        inl[write] = e;
                        write += 1;
                    }
                }
                ovf.retain(|&(k, n, cut)| {
                    if k == id {
                        push((n, cut));
                        false
                    } else {
                        true
                    }
                });
                while write < inl.len() {
                    inl[write] = ovf.pop_front().unwrap_or((0, 0, 0));
                    write += 1;
                }
                (first, rest)
            })
            .unwrap_or_default()
    }

    fn flush_pending_batch(self: &Arc<Self>, (first, rest): PendingBatch) {
        let Some((count, cutoff)) = first else { return };
        let _defer = (!rest.is_empty()).then(Self::defer_readiness_notifications);
        for (count, cutoff) in std::iter::once((count, cutoff)).chain(rest) {
            if count > 0 && self.has_readiness_observers.load(Ordering::Acquire) {
                self.notify_or_defer_readiness_slow(count, cutoff);
            }
        }
    }

    fn record_pending_readiness(&self, notify: bool) {
        if notify {
            fence(Ordering::SeqCst);
            if self.has_readiness_observers.load(Ordering::Acquire) {
                debug_assert!(
                    self.publish_lock.is_locked(),
                    "swap_published_state/mark_published_stale require publish_lock() held"
                );
                let cutoff = self.next_readiness_observer_id.load(Ordering::Acquire);
                self.push_pending_readiness(cutoff);
            }
        }
    }

    /// Called under [`Self::publish_lock`]; dropping the guard dispatches readiness notifications.
    pub fn mark_published_stale(&self) {
        let (_, notify) = self
            .update_published_state_raw(|p| (p & STALE_BIT == 0).then_some(p | STALE_BIT), None);
        self.record_pending_readiness(notify);
    }

    /// Called under [`Self::publish_lock`]; returns the previous code (0 when none). A change moves
    /// [`published_word`] after the code is written and notifies when the publish guard drops.
    pub fn swap_published_state(&self, code: u8) -> u8 {
        let ready = (code & STALE_BIT == 0).then(|| {
            matches!(code, AVAILABLE_CODE | OVERLOADED_CODE) && self.stall_reason().is_none()
        });
        let (prev, notify) =
            self.update_published_state_raw(|p| (p != code).then_some(code), ready);
        self.record_pending_readiness(notify);
        prev
    }

    /// The lock a publish of the `smg_worker_state` series holds from the read of the facts to its
    /// last gauge write. Takes `&Arc<Self>` so dropping the returned [`PublishGuard`] unlocks,
    /// flushes pending readiness transitions, and drains deferred callbacks (with unwind-isolated
    /// observer drops) outside the mutex.
    pub fn publish_lock(self: &Arc<Self>) -> PublishGuard<'_> {
        let _guard = self.publish_lock.lock();
        let _flush = PublishFlushGuard(self);
        let _defer = Self::defer_readiness_notifications();
        PublishGuard {
            _guard,
            _flush,
            _defer,
        }
    }

    /// Run `f` under [`Self::publish_lock`] and notify readiness observers after releasing it.
    pub fn with_publish_lock<R>(self: &Arc<Self>, f: impl FnOnce() -> R) -> R {
        let _publish = self.publish_lock();
        f()
    }

    pub(crate) fn liveness_lock(&self) -> LivenessGuard<'_> {
        let _guard = self.liveness_lock.lock();
        let _defer = Self::defer_readiness_notifications();
        LivenessGuard { _guard, _defer }
    }

    fn advance_contact_epoch(&self) {
        self.contact_state
            .update(Ordering::AcqRel, Ordering::Relaxed, advance_epoch_word);
        fence(Ordering::SeqCst);
    }

    pub fn note_contact(&self) {
        self.last_contact_ms
            .fetch_max(super::health::liveness::now_ms(), Ordering::Release);
        self.advance_contact_epoch();
        self.contact_wake.notify_one();
    }

    pub(crate) fn note_contact_if_failure_seq(
        &self,
        expected_failure_seq: u64,
        contact_ms: u64,
    ) -> bool {
        self.last_contact_ms
            .fetch_max(contact_ms, Ordering::Release);
        let expected = expected_failure_seq & FAILURE_SEQ_MASK;
        if self
            .contact_state
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                ((cur & FAILURE_SEQ_MASK) == expected).then_some(advance_epoch_word(cur))
            })
            .is_err()
        {
            return false;
        }
        fence(Ordering::SeqCst);
        #[cfg(test)]
        tests::fire_probe_epoch_hook();
        self.contact_wake.notify_one();
        true
    }

    pub fn note_token_progress(&self) {
        self.note_token_progress_at(super::health::liveness::now_ms());
    }

    /// [`Self::note_token_progress`] at `now` on the gateway clock.
    pub fn note_token_progress_at(&self, now: u64) {
        self.activity.load().note_engine_progress_at(now);
        self.note_token_contact_at(now);
    }

    /// Record primary-transport contact at `now` on the gateway clock without touching engine
    /// activity; returns after loads alone within the stamped millisecond when no failure flags are
    /// set.
    pub(crate) fn note_token_contact_at(&self, now: u64) {
        if self.last_contact_ms.load(Ordering::Relaxed) >= now
            && self.contact_state.load(Ordering::Acquire) & FAILURE_BITS == 0
        {
            return;
        }
        self.last_contact_ms.fetch_max(now, Ordering::Release);
        self.advance_contact_epoch();
        self.contact_wake.notify_one();
    }

    /// Record decoded token progress without touching primary-transport contact state.
    pub fn note_engine_progress_at(&self, now: u64) {
        self.activity.load().note_engine_progress_at(now);
    }

    /// `notify_one` semantics: a contact before anyone waits is not lost.
    pub fn contact_wake(&self) -> Arc<Notify> {
        Arc::clone(&self.contact_wake)
    }

    pub fn contact_age(&self) -> Duration {
        Self::age_of(self.last_contact_ms.load(Ordering::Acquire))
    }

    pub fn note_sibling_contact(&self) {
        self.last_sibling_contact_ms
            .store(super::health::liveness::now_ms(), Ordering::Relaxed);
    }

    pub fn latest_contact_age(&self) -> Duration {
        let primary = self.last_contact_ms.load(Ordering::Acquire);
        let sibling = self.last_sibling_contact_ms.load(Ordering::Relaxed);
        Self::age_of(primary.max(sibling))
    }

    pub fn note_load_record(&self) {
        self.pushed_loads.store(true, Ordering::Relaxed);
    }

    /// Called only from `liveness::on_load_report_on`, under `liveness_lock` and after its
    /// superseded check: the stall fences compare this seq under that lock, against accepted
    /// pushed reports alone.
    pub(crate) fn note_pushed_load_report(&self) {
        self.load_record_seq.fetch_add(1, Ordering::Release);
    }

    pub(crate) fn load_record_seq(&self) -> u64 {
        self.load_record_seq.load(Ordering::Acquire)
    }

    /// The monitor that took this worker's load records stopped: the worker
    /// reads as one whose stream never pushed, until that stream's next
    /// record ([`Self::note_load_record`]). Preserves `engine_stalled`.
    pub(crate) fn forget_load_records(&self) {
        self.pushed_loads.store(false, Ordering::Relaxed);
    }

    /// Clears `pushed_loads` and `engine_stalled` under `liveness_lock` if `expected_seq` matches.
    pub(crate) fn retire_load_records(&self, expected_seq: Option<u64>) -> bool {
        let _liveness = self.liveness_lock.lock();
        if expected_seq.is_some_and(|seq| self.load_record_seq() != seq) {
            return false;
        }
        self.pushed_loads.store(false, Ordering::Relaxed);
        self.engine_stalled.store(false, Ordering::Relaxed);
        true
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

    /// Time without a token or completion, counted from the later of the last one and the start of
    /// the current run of in-flight requests.
    pub fn token_progress_age(&self) -> Duration {
        Self::age_of(self.progress_reference_ms())
    }

    /// The stamp [`Self::token_progress_age`] counts from.
    pub fn progress_reference_ms(&self) -> u64 {
        self.activity.load().progress_reference_ms()
    }

    /// Record a prefill start; capture [`Self::engine_activity`] once across engine replacements.
    pub fn note_prefill_started(&self, tokens: u64, timed: bool) {
        self.activity.load().note_prefill_started(tokens, timed);
    }

    /// [`Self::note_prefill_started`] at `now_ms` on the gateway clock.
    pub fn note_prefill_started_at(&self, tokens: u64, timed: bool, now_ms: u64) {
        self.activity
            .load()
            .note_prefill_started_at(tokens, timed, now_ms);
    }

    /// Record a prefill end; prefer one captured [`Self::engine_activity`] across replacements.
    pub fn note_prefill_ended(&self, tokens: u64, timed: bool, cached: Option<u64>) {
        self.activity
            .load()
            .note_prefill_ended(tokens, timed, cached);
    }

    /// [`Self::note_prefill_ended`] at `now_ms` on the gateway clock.
    pub fn note_prefill_ended_at(
        &self,
        tokens: u64,
        timed: bool,
        cached: Option<u64>,
        now_ms: u64,
    ) {
        self.activity
            .load()
            .note_prefill_ended_at(tokens, timed, cached, now_ms);
    }

    pub fn prefill_rate_tps(&self) -> u64 {
        self.activity.load().prefill_rate_tps()
    }

    pub fn prefill_backlog(&self) -> Duration {
        self.activity.load().prefill_backlog()
    }

    pub fn prefill_eta(&self, tokens: u64) -> Duration {
        self.activity.load().prefill_eta(tokens)
    }

    pub fn prefill_answered_ago(&self) -> Option<Duration> {
        self.activity.load().prefill_answered_ago()
    }

    /// [`Self::prefill_answered_ago`] as of `now_ms` on the gateway clock.
    pub fn prefill_answered_ago_at(&self, now_ms: u64) -> Option<Duration> {
        self.activity.load().prefill_answered_ago_at(now_ms)
    }

    /// Stamp now as the last time a decode worker showed output from KV this prefill worker handed
    /// off, apart from its answers.
    pub fn note_prefill_handoff(&self) {
        self.activity.load().note_prefill_handoff();
    }

    /// [`Self::note_prefill_handoff`] at `now_ms` on the gateway clock.
    pub fn note_prefill_handoff_at(&self, now_ms: u64) {
        self.activity.load().note_prefill_handoff_at(now_ms);
    }

    pub fn prefill_handed_off_ago(&self) -> Option<Duration> {
        self.activity.load().prefill_handed_off_ago()
    }

    /// [`Self::prefill_handed_off_ago`] as of `now_ms` on the gateway clock.
    pub fn prefill_handed_off_ago_at(&self, now_ms: u64) -> Option<Duration> {
        self.activity.load().prefill_handed_off_ago_at(now_ms)
    }

    pub fn prefill_cold_shape(&self, tokens: u64) -> bool {
        self.activity.load().prefill_cold_shape(tokens)
    }

    pub fn prefill_unanswered_run(&self) -> Option<Duration> {
        self.activity.load().prefill_unanswered_run()
    }

    /// [`Self::prefill_unanswered_run`] as of `now_ms` on the gateway clock.
    pub fn prefill_unanswered_run_at(&self, now_ms: u64) -> Option<Duration> {
        self.activity.load().prefill_unanswered_run_at(now_ms)
    }

    pub fn prefill_unanswered_total(&self) -> Duration {
        self.activity.load().prefill_unanswered_total()
    }

    /// [`Self::prefill_unanswered_total`] as of `now_ms` on the gateway clock.
    pub fn prefill_unanswered_total_at(&self, now_ms: u64) -> Duration {
        self.activity.load().prefill_unanswered_total_at(now_ms)
    }

    pub fn swap_waiting_reqs(&self, waiting: i64) -> i64 {
        self.last_waiting_reqs.swap(waiting, Ordering::Relaxed)
    }

    pub fn swap_load_sample(&self, load: usize) -> usize {
        self.activity
            .load()
            .last_load_sample
            .swap(load, Ordering::Relaxed)
    }

    fn age_of(stamp_ms: u64) -> Duration {
        Duration::from_millis(super::health::liveness::now_ms().saturating_sub(stamp_ms))
    }

    pub fn status(&self) -> WorkerStatus {
        self.facts().status()
    }

    pub(super) fn facts(&self) -> Facts {
        summary_hook(18);
        const PRIVATE: u64 = (STALL_PROVISIONAL_UNREACHABLE_BIT as u64) << STALL;
        Facts(self.facts.load(Ordering::Acquire) & !PRIVATE)
    }

    /// The facts, and what `allows` answered while they stood. A move in between asks once more, and
    /// after a second one there is no answer: a worker that does not hold still is out.
    #[inline(always)]
    pub(super) fn facts_with(self: &Arc<Self>, allows: impl Fn() -> bool) -> (Facts, Option<bool>) {
        let (mut facts, mut allowed) = (self.facts(), allows());
        let mut stood = self.facts() == facts;
        if !stood {
            (facts, allowed) = (self.facts(), allows());
            stood = self.facts() == facts;
        }
        (facts, stood.then_some(allowed))
    }

    /// Stores one fact and counts the move in one step; returns the byte before. A store that
    /// changes nothing but the private bit is no move.
    fn move_fact(&self, fact: u32, to: u8) -> u8 {
        let step = |word: u64| match (word >> fact) as u8 ^ to {
            by @ (0 | STALL_PROVISIONAL_UNREACHABLE_BIT) => word ^ (u64::from(by) << fact),
            by => (word ^ (u64::from(by) << fact)).wrapping_add(MOVE),
        };
        (self.facts.update(Ordering::AcqRel, Ordering::Acquire, step) >> fact) as u8
    }

    pub(crate) fn status_epoch(&self) -> u64 {
        self.status_epoch.load(Ordering::Acquire)
    }

    pub(crate) fn bump_status_epoch(&self) {
        self.status_epoch.fetch_add(1, Ordering::AcqRel);
    }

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
        self.move_fact(STATUS, status as u8);
        self.status_epoch.fetch_add(1, Ordering::AcqRel);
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

    /// A mesh import's claim publishes at this revision, which restarts at zero with the process,
    /// and peers follow only above their recorded version.
    pub fn raise_revision_to(&self, floor: u64) {
        self.revision.fetch_max(floor, Ordering::AcqRel);
    }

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

    pub fn load(&self) -> usize {
        self.load_counter.load(Ordering::Acquire)
    }

    /// Synchronizes with `load_counter` RMWs via `SeqCst` (flag published under the lock before
    /// reading the counter; each RMW precedes its read of the flag) so no racing update is missed.
    pub fn enable_load_timeline(&self) {
        if self.load_timeline_enabled.load(Ordering::Acquire) {
            return;
        }
        let mut timeline = self.load_timeline.lock();
        if !self.load_timeline_enabled.load(Ordering::Relaxed) {
            self.load_timeline_enabled.store(true, Ordering::SeqCst);
            if timeline.entries.is_empty() {
                let load = self.load_counter.load(Ordering::SeqCst);
                timeline.record(tokio::time::Instant::now().into_std(), load);
            }
        }
    }

    /// `None` when timeline recording is inactive, `start` predates retained history, or local load
    /// changed during `(start, end]`.
    pub fn load_at_window(&self, start: Instant, end: Instant) -> Option<usize> {
        if !self.load_timeline_enabled.load(Ordering::Acquire) {
            return None;
        }
        self.load_timeline.lock().load_at_window(start, end)
    }

    /// `None` when timeline recording is inactive or `earliest` predates retained history;
    /// otherwise the local load at `at` under one timeline lock acquisition.
    pub(crate) fn load_at_if_retained(&self, earliest: Instant, at: Instant) -> Option<usize> {
        if !self.load_timeline_enabled.load(Ordering::Acquire) {
            return None;
        }
        self.load_timeline.lock().load_at_if_retained(earliest, at)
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
        let at = tokio::time::Instant::now().into_std();
        let load = self.load_counter.load(Ordering::SeqCst);
        timeline.record(at, load);
    }

    pub fn increment_load(&self) {
        self.increment_load_on(&self.activity.load());
    }

    pub(crate) fn increment_load_on(&self, activity: &EngineActivity) {
        let prev = self.load_counter.fetch_add(1, Ordering::SeqCst);
        self.maybe_record_load_transition();
        activity.note_request_started();
        self.maybe_notify_overflow_load(prev, prev.wrapping_add(1));
        self.notify_load_observers(true);
    }

    pub fn try_increment_load(&self, max: usize) -> bool {
        self.try_increment_load_on(&self.activity.load(), max)
    }

    pub(crate) fn try_increment_load_on(&self, activity: &EngineActivity, max: usize) -> bool {
        match self
            .load_counter
            .try_update(Ordering::SeqCst, Ordering::Acquire, |current| {
                current.checked_add(1).filter(|next| *next <= max)
            }) {
            Ok(prev) => {
                self.maybe_record_load_transition();
                activity.note_request_started();
                self.maybe_notify_overflow_load(prev, prev + 1);
                self.notify_load_observers(true);
                true
            }
            Err(_) => false,
        }
    }

    /// Register an observer called lock-free after every load counter increment or decrement, until
    /// the returned guard drops.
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
        let old = self
            .load_observers
            .swap(Some(Arc::new(next.into_boxed_slice())));
        self.has_load_observers.store(true, Ordering::Release);
        // Drop the old snapshot before unlocking so a racing unregister cannot drop its Arc here.
        drop((current, old));
        unlock_observer_write(next_id);
        LoadObserverGuard {
            runtime: Arc::downgrade(self),
            id,
        }
    }

    fn unregister_load_observer(&self, id: u64) {
        let write = self.load_observers_write.lock();
        let current = self.load_observers.load();
        let Some(entries) = current.as_deref() else {
            self.has_load_observers.store(false, Ordering::Release);
            return;
        };
        let removed = entries
            .iter()
            .find(|(entry_id, _)| *entry_id == id)
            .map(|(_, observer)| Arc::clone(observer));
        let next: Vec<_> = entries
            .iter()
            .filter(|(entry_id, _)| *entry_id != id)
            .cloned()
            .collect();
        let swapped = (!next.is_empty()).then(|| Arc::new(next.into_boxed_slice()));
        if swapped.is_none() {
            self.has_load_observers.store(false, Ordering::Release);
        }
        let old = self.load_observers.swap(swapped);
        // Drop the old snapshot before unlocking so a racing unregister cannot drop its Arc here.
        drop((current, old));
        unlock_observer_write(write);
        drop(removed);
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

    /// Register an observer called synchronously outside any `WorkerRuntime` or `WorkerRegistry`
    /// mutex after every published readiness transition, until the returned guard drops.
    #[must_use]
    pub fn register_readiness_observer(
        self: &Arc<Self>,
        observer: Arc<dyn WorkerReadinessObserver>,
    ) -> ReadinessObserverGuard {
        let write = self.readiness_observers_write.lock();
        let id = self.next_readiness_observer_id.load(Ordering::Relaxed);
        let current = self.readiness_observers.load();
        let mut next = current.as_deref().map_or_else(Vec::new, |s| s.to_vec());
        next.push(ReadinessObserverEntry(id, Some(observer)));
        let old = self
            .readiness_observers
            .swap(Some(Arc::new(next.into_boxed_slice())));
        self.next_readiness_observer_id
            .store(id.wrapping_add(1), Ordering::Release);
        self.has_readiness_observers.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        // Drop the old snapshot before unlocking so a racing unregister cannot drop its Arc here.
        drop((current, old));
        unlock_observer_write(write);
        ReadinessObserverGuard {
            runtime: Arc::downgrade(self),
            id,
        }
    }

    fn unregister_readiness_observer(&self, id: u64) {
        let write = self.readiness_observers_write.lock();
        let current = self.readiness_observers.load();
        let Some(entries) = current.as_deref() else {
            self.has_readiness_observers.store(false, Ordering::Release);
            return;
        };
        let removed = entries
            .iter()
            .find(|entry| entry.0 == id)
            .and_then(|entry| entry.1.clone());
        let mut next = entries.to_vec();
        next.retain(|entry| entry.0 != id);
        let swapped = (!next.is_empty()).then(|| Arc::new(next.into_boxed_slice()));
        if swapped.is_none() {
            self.has_readiness_observers.store(false, Ordering::Release);
        }
        let old = self.readiness_observers.swap(swapped);
        // Drop the old snapshot before unlocking so a racing unregister cannot drop its Arc here.
        drop((current, old));
        unlock_observer_write(write);
        Self::drop_isolated(removed, std::thread::panicking());
    }

    pub(crate) fn defer_readiness_notifications() -> ReadinessNotifyDefer {
        let _ = DEFERRED_READINESS.try_with(|c| c.borrow_mut().0 += 1);
        ReadinessNotifyDefer(PhantomData)
    }

    fn push_deferred_readiness(
        s: &mut DeferredReadiness,
        rt: &Arc<WorkerRuntime>,
        count: usize,
        cutoff: u64,
    ) {
        let tail =
            s.2.back_mut()
                .or_else(|| s.1.iter_mut().rev().flatten().next());
        if let Some((last, n, last_cutoff)) = tail {
            if Arc::ptr_eq(last, rt) && *last_cutoff == cutoff {
                *n = n.saturating_add(count);
                return;
            }
        }
        if let Some(slot) = s.1.iter_mut().find(|slot| slot.is_none()) {
            *slot = Some((Arc::clone(rt), count, cutoff));
        } else {
            s.2.push_back((Arc::clone(rt), count, cutoff));
        }
    }

    fn pop_deferred_readiness() -> Option<(Arc<WorkerRuntime>, u64)> {
        DEFERRED_READINESS
            .try_with(|c| {
                let s = &mut *c.borrow_mut();
                let (rt, count, cutoff) = s.1[0].as_mut()?;
                if *count > 1 {
                    *count -= 1;
                    return Some((Arc::clone(rt), *cutoff));
                }
                let popped = s.1[0].take().map(|(rt, _, cutoff)| (rt, cutoff));
                s.1[0] = s.1[1].take();
                s.1[1] = s.2.pop_front();
                popped
            })
            .ok()
            .flatten()
    }

    fn drop_isolated<T>(value: T, isolate: bool) {
        if !isolate {
            drop(value);
        } else if let Err(payload) =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(value)))
        {
            Self::release_panic_payload(payload);
        }
    }

    fn dispatch_deferred(rt: Arc<WorkerRuntime>, cutoff: u64, isolate: bool) {
        struct RtDrop(Option<Arc<WorkerRuntime>>);
        impl Drop for RtDrop {
            fn drop(&mut self) {
                if let Some(rt) = self.0.take() {
                    WorkerRuntime::drop_isolated(rt, std::thread::panicking());
                }
            }
        }
        let guard = RtDrop(Some(rt));
        if let Some(rt) = guard.0.as_deref() {
            rt.dispatch_readiness_observers(cutoff, isolate);
        }
    }

    fn drain_deferred_readiness(first: Option<(&Self, u64)>) {
        struct DrainGuard;
        impl Drop for DrainGuard {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    while let Some((rt, cutoff)) = WorkerRuntime::pop_deferred_readiness() {
                        WorkerRuntime::dispatch_deferred(rt, cutoff, true);
                    }
                }
                let _ = DEFERRED_READINESS.try_with(|c| c.borrow_mut().0 -= 1);
            }
        }
        let isolate = std::thread::panicking();
        let _guard = DrainGuard;
        if let Some((rt, cutoff)) = first {
            rt.dispatch_readiness_observers(cutoff, isolate);
        }
        while let Some((rt, cutoff)) = Self::pop_deferred_readiness() {
            Self::dispatch_deferred(rt, cutoff, isolate);
        }
    }

    #[inline]
    pub(super) fn notify_or_defer_readiness(self: &Arc<Self>, count: usize) {
        if count == 0 {
            return;
        }
        fence(Ordering::SeqCst);
        if self.has_readiness_observers.load(Ordering::Acquire) {
            let cutoff = self.next_readiness_observer_id.load(Ordering::Acquire);
            self.notify_or_defer_readiness_slow(count, cutoff);
        }
    }

    #[cold]
    #[inline(never)]
    fn notify_or_defer_readiness_slow(self: &Arc<Self>, count: usize, cutoff: u64) {
        match DEFERRED_READINESS.try_with(|c| {
            let s = &mut *c.borrow_mut();
            if s.0 > 0 {
                Self::push_deferred_readiness(s, self, count, cutoff);
                return false;
            }
            s.0 = 1;
            if count > 1 {
                Self::push_deferred_readiness(s, self, count - 1, cutoff);
            }
            true
        }) {
            Ok(false) => {}
            Ok(true) => Self::drain_deferred_readiness(Some((self, cutoff))),
            Err(_) => {
                let isolate = std::thread::panicking();
                (0..count).for_each(|_| self.dispatch_readiness_observers(cutoff, isolate));
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn release_panic_payload(payload: Box<dyn Any + Send>) {
        let mut next = Some(payload);
        for _ in 0..4 {
            let Some(payload) = next.take() else { return };
            next = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))).err();
        }
        std::mem::forget(next);
    }

    #[cold]
    #[inline(never)]
    fn dispatch_readiness_observers(&self, cutoff: u64, isolate_panics: bool) {
        let guard = self.readiness_observers.load();
        let Some(entries) = guard.as_deref() else {
            return;
        };
        let mut first_panic = None;
        for observer in entries
            .iter()
            .filter(|entry| entry.0 < cutoff)
            .filter_map(|entry| entry.1.as_deref())
        {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                observer.on_readiness_changed();
            }));
            if let Err(payload) = res {
                if !isolate_panics && first_panic.is_none() {
                    first_panic = Some(payload);
                } else {
                    Self::release_panic_payload(payload);
                }
            }
        }
        Self::drop_isolated(guard, isolate_panics || first_panic.is_some());
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
    }

    pub fn note_tracked_started(&self) {
        self.activity.load().note_tracked_started();
    }
    /// [`Self::note_tracked_started`] at `now_ms`: the dispatch's instant, read once by the caller
    /// and shared with its prefill booking.
    pub fn note_tracked_started_at(&self, now_ms: u64) {
        self.activity.load().note_tracked_started_at(now_ms);
    }
    pub fn note_tracked_ended(&self) {
        self.activity.load().note_tracked_ended();
    }
    pub fn tracked_load(&self) -> usize {
        self.activity.load().tracked_load()
    }
    /// A stream from this worker produced its first token or completion.
    pub fn note_output_started(&self) {
        self.activity.load().note_output_started();
    }
    /// A stream that had produced output ended.
    pub fn note_output_ended(&self) {
        self.activity.load().note_output_ended();
    }
    /// The age of the last token or completion while a stream that produced output is still open;
    /// `None` when none is open.
    pub fn output_silence(&self) -> Option<Duration> {
        self.activity.load().output_silence()
    }

    /// Returns `false` if the counter was already zero.
    pub fn try_decrement_load(&self) -> bool {
        self.try_decrement_load_on(&self.activity.load())
    }

    pub(crate) fn try_decrement_load_on(&self, activity: &EngineActivity) -> bool {
        match self
            .load_counter
            .try_update(Ordering::SeqCst, Ordering::Relaxed, |current| {
                current.checked_sub(1)
            }) {
            Ok(prev) => {
                self.maybe_record_load_transition();
                activity.note_request_ended();
                self.maybe_notify_overflow_load(prev, prev - 1);
                self.notify_load_observers(false);
                true
            }
            Err(_) => false,
        }
    }

    pub fn pd_admitted(&self) -> usize {
        self.pd_admitted.load(Ordering::Relaxed)
    }

    /// The rooms that all places waiting in the PD admission queue need together.
    pub fn pd_waiting_rooms(&self) -> usize {
        self.pd_waiting_rooms.load(Ordering::Relaxed)
    }

    /// Claim `count` rooms, but only while the claimed total stays within `window`.
    pub fn try_admit_pd(&self, count: usize, window: usize) -> bool {
        self.pd_admitted
            .try_update(Ordering::AcqRel, Ordering::Acquire, |admitted| {
                admitted.checked_add(count).filter(|total| *total <= window)
            })
            .is_ok()
    }

    /// Release `count` claimed rooms, saturating at zero, and wake the waits that may claim now.
    pub fn release_pd(&self, count: usize) {
        let _ = self
            .pd_admitted
            .try_update(Ordering::AcqRel, Ordering::Acquire, |admitted| {
                Some(admitted.saturating_sub(count))
            });
        self.wake_claimable();
    }

    /// One wakeup per claimable place; `notify_one` keeps a permit for a wait between tries, so
    /// none is lost.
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

    /// Claim `rooms` now as [`Self::pd_try_claim_immediate`] would, else take a place in the queue
    /// in the same hold of its lock.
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

    /// The place comes back through `pd_dequeue` on every way out of the wait.
    pub fn pd_enqueue(&self, rooms: usize) -> u64 {
        self.enqueue_locked(&mut self.pd_queue.lock(), rooms).0
    }

    /// Whether `place` may claim: no older place still waiting needs as few rooms as it does, or
    /// fewer (see `PdQueue::may_claim`).
    pub fn pd_may_claim(&self, place: u64) -> bool {
        self.pd_queue.lock().may_claim(place)
    }

    /// Take `place` out of the PD admission queue, whether it claimed, was refused or stopped
    /// waiting early, and wake the places that may claim.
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

    /// The notifier of `place` (see [`Worker::pd_wake`]); `None` once the place is given back.
    pub fn pd_wake(&self, place: u64) -> Option<Arc<Notify>> {
        self.pd_queue
            .lock()
            .waiting
            .iter()
            .find(|waiting| waiting.place == place)
            .map(|waiting| Arc::clone(&waiting.wake))
    }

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

    pub(crate) fn retire_routing_key_metrics(&self, reset_plain: bool) {
        self.worker_routing_key_load.retire_metrics(reset_plain);
    }

    pub(crate) fn reactivate_routing_key_metrics(&self) {
        self.worker_routing_key_load.reactivate_metrics();
    }

    pub fn processed_requests(&self) -> usize {
        self.processed_counter.load(Ordering::Relaxed)
    }

    pub fn increment_processed(&self) {
        self.processed_counter.fetch_add(1, Ordering::Relaxed);
    }

    pub fn is_overloaded(&self) -> bool {
        self.facts().overloaded()
    }

    /// Returns `true` when the flag transitioned.
    pub fn set_overloaded(&self, overloaded: bool) -> bool {
        self.move_fact(OVERLOADED, overloaded.into()) != u8::from(overloaded)
    }

    fn touch_summaries(&self, delta: i8, detach: bool) {
        let mut s = self.routing_summaries.lock();
        self.drain_pending(&mut s);
        s.pending_mutations = s.pending_mutations.wrapping_add_signed(i64::from(delta));
        let step = |p: &PoolRoutingSummary| match (delta, detach) {
            (_, true) => _ = p.seq.fetch_or(INVALIDATED_BIT, Ordering::Release),
            (1, _) => _ = p.seq.fetch_add(EPOCH_STEP + 1, Ordering::Relaxed),
            _ => _ = p.seq.fetch_sub(1, Ordering::Release),
        };
        let hit = |w: &Weak<PoolRoutingSummary>| w.upgrade().inspect(|p| step(p)).is_some();
        for slot in &mut s.inline {
            if slot.as_ref().is_some_and(|(w, _)| !hit(w)) {
                *slot = None;
            }
        }
        s.overflow.retain(|(w, _)| hit(w));
        let live_overflow = s.collect_live_overflow(false);
        for (roster, _) in live_overflow.iter() {
            if detach {
                roster.invalidate();
            } else {
                roster.on_mutation_delta(delta);
            }
        }
        if detach {
            s.inline = [const { None }; 4];
            s.overflow.clear();
            s.overflow_watchers.clear();
        }
        if delta > 0 {
            fence(Ordering::Release);
        }
        self.unlock_and_drain(s);
        drop(live_overflow);
    }

    /// Every writer of a fact the published code reads (status, overload flag, stall, breaker)
    /// holds this from before its store until its publish returns, or a summary can read settled
    /// while a stored fact is still unpublished.
    pub(crate) fn begin_routing_mutation(self: &Arc<Self>) -> RoutingMutationGuard {
        self.touch_summaries(1, false);
        RoutingMutationGuard(Arc::clone(self))
    }

    pub(crate) fn invalidate_routing_summaries(&self) {
        // Pairs with the fence in `attach_routing_summary_deferred`: `touch_summaries` drains and
        // invalidates a node pushed concurrently, or `from_workers` sees the caller's `superseded`.
        fence(Ordering::SeqCst);
        self.touch_summaries(0, true);
    }
}

pub(crate) struct RoutingMutationGuard(Arc<WorkerRuntime>);

impl Drop for RoutingMutationGuard {
    fn drop(&mut self) {
        self.0.touch_summaries(-1, false);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::thread;

    use tokio::time;

    use super::*;
    use crate::health::liveness::now_ms;

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) enum ProvisionalStallPoint {
        BeforeEpochCheck,
        BeforeCommit,
    }

    type ProvisionalStallHook = Box<dyn FnMut(ProvisionalStallPoint)>;

    std::thread_local! {
        pub(crate) static PROBE_EPOCH_HOOK: RefCell<Option<Box<dyn FnOnce()>>> =
            const { RefCell::new(None) };
        pub(crate) static PROVISIONAL_STALL_HOOK: RefCell<Option<ProvisionalStallHook>> =
            const { RefCell::new(None) };
    }

    pub(super) fn fire_probe_epoch_hook() {
        if let Some(hook) = PROBE_EPOCH_HOOK.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
    }

    pub(super) fn fire_provisional_stall_hook(point: ProvisionalStallPoint) {
        let hook = PROVISIONAL_STALL_HOOK.with(|slot| slot.borrow_mut().take());
        if let Some(mut hook) = hook {
            hook(point);
            PROVISIONAL_STALL_HOOK.with(|slot| {
                if slot.borrow().is_none() {
                    *slot.borrow_mut() = Some(hook);
                }
            });
        }
    }

    impl WorkerRuntime {
        pub(crate) fn publishing(&self) -> bool {
            self.publish_lock.is_locked()
        }

        pub(crate) fn unreachable_age(&self) -> Option<Duration> {
            let since = *self.unreachable_since_ms.lock();
            (since != u64::MAX).then(|| Self::age_of(since))
        }

        pub(crate) fn set_unreachable_since_for_test(&self, ms: u64) {
            *self.unreachable_since_ms.lock() = ms;
        }

        pub(crate) fn lock_stall_for_test(&self) -> MutexGuard<'_, u64> {
            self.unreachable_since_ms.lock()
        }

        pub(crate) fn set_progress_stamps_for_test(&self, ms: u64) {
            let activity = self.activity.load();
            activity.last_token_ms.store(ms, Ordering::Relaxed);
            activity.busy_since_ms.store(ms, Ordering::Relaxed);
        }

        pub(crate) fn set_last_contact_for_test(&self, ms: u64) {
            self.last_contact_ms.store(ms, Ordering::Relaxed);
        }

        pub(crate) fn failure_queued_for_test(&self) -> bool {
            self.contact_state.load(Ordering::Acquire) & FAILURE_QUEUED_BIT != 0
        }
    }

    #[test]
    fn a_token_within_the_stamped_millisecond_records_nothing_new_and_keeps_the_semantics() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let wake = runtime.contact_wake();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let permit = |bound_ms: u64| {
            rt.block_on(async {
                time::timeout(Duration::from_millis(bound_ms), wake.notified())
                    .await
                    .is_ok()
            })
        };

        let mut aligned = false;
        for _ in 0..1_000 {
            thread::sleep(Duration::from_millis(2));
            let ms = now_ms();
            runtime.note_token_progress();
            assert!(permit(50), "the first token leaves the notifier's permit");
            runtime.note_token_progress();
            if now_ms() == ms {
                aligned = true;
                break;
            }
            let _ = permit(50);
        }
        assert!(aligned, "two tokens never landed in one millisecond");
        assert!(
            !permit(10),
            "a token within the stamped millisecond leaves no new permit"
        );

        runtime.note_transport_failure();
        assert!(runtime.transport_failure_pending());
        runtime.note_token_progress();
        assert!(
            !runtime.transport_failure_pending(),
            "progress clears a transport failure, same millisecond or not"
        );
        assert!(permit(50), "the clearing token wakes the notifier");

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
        runtime.note_prefill_started_at(128 * 1_152, true, 1_000);
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(14_745));
        runtime.note_prefill_ended_at(64 * 1_152, true, Some(0), 1_600);
        runtime.note_prefill_ended_at(64 * 1_152, true, Some(0), 2_500);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
        assert_eq!(runtime.prefill_rate_tps(), 98_304);
        runtime.note_prefill_started_at(1_000_000, true, 3_000);
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(10_172));
        runtime.note_prefill_ended_at(2_000_000, true, None, 3_500);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
    }

    #[test]
    fn prefill_eta_adds_a_prompt_about_to_be_dispatched_to_the_backlog() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(runtime.prefill_eta(0), Duration::ZERO);
        assert_eq!(runtime.prefill_eta(30_000), Duration::from_secs(3));
        runtime.note_prefill_started_at(20_000, true, 1_000);
        assert_eq!(runtime.prefill_eta(30_000), Duration::from_secs(5));
        assert_eq!(runtime.prefill_eta(0), runtime.prefill_backlog());
        runtime.note_prefill_ended_at(10_000, true, Some(0), 1_600);
        runtime.note_prefill_ended_at(10_000, true, Some(0), 2_500);
        assert_eq!(runtime.prefill_rate_tps(), 13_333);
        assert_eq!(runtime.prefill_eta(40_000), Duration::from_millis(3_000));
    }

    #[test]
    fn a_prompt_longer_than_any_answered_is_a_cold_shape_once_the_worker_has_answered_one() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(8_192, true, 1_000);
        assert!(!runtime.prefill_cold_shape(0));
        assert!(!runtime.prefill_cold_shape(100_000));
        runtime.note_prefill_ended_at(8_192, true, Some(0), 2_000);
        assert!(!runtime.prefill_cold_shape(0), "nothing pending");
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
        runtime.note_prefill_ended_at(4_096, true, Some(0), 2_500);
        assert!(runtime.prefill_cold_shape(0));
        runtime.note_prefill_ended_at(16_384, true, None, 3_000);
        assert!(runtime.prefill_cold_shape(0), "the twin is still pending");
        runtime.note_prefill_ended_at(16_384, true, Some(0), 4_000);
        assert!(!runtime.prefill_cold_shape(0), "nothing pending");
        assert!(!runtime.prefill_cold_shape(16_384), "shown");
        assert!(runtime.prefill_cold_shape(16_385));
        runtime.note_prefill_started_at(32_768, false, 5_000);
        assert!(runtime.prefill_cold_shape(0));
        runtime.note_prefill_ended_at(32_768, false, Some(0), 9_000);
        assert!(!runtime.prefill_cold_shape(32_768));
        runtime.note_prefill_ended_at(1_000_000, true, None, 9_500);
        assert!(!runtime.prefill_cold_shape(0));
    }

    #[test]
    fn the_latest_first_response_is_stamped_on_the_worker() {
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
        assert_eq!(
            runtime
                .activity
                .load()
                .busy_since_ms
                .load(Ordering::Relaxed),
            5_000
        );
        runtime.note_tracked_started_at(6_000);
        assert_eq!(
            runtime
                .activity
                .load()
                .busy_since_ms
                .load(Ordering::Relaxed),
            5_000
        );
        runtime.note_tracked_ended();
        runtime.note_tracked_ended();
        runtime.note_tracked_started_at(9_000);
        assert_eq!(
            runtime
                .activity
                .load()
                .busy_since_ms
                .load(Ordering::Relaxed),
            9_000
        );
    }

    #[test]
    fn unanswered_total_is_the_open_run_plus_what_earlier_runs_banked() {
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
        runtime.note_prefill_ended_at(1_000, true, None, 4_500);
        assert_eq!(
            runtime.prefill_unanswered_total_at(10_000),
            Duration::from_millis(3_500),
            "banked, not growing"
        );
        runtime.note_prefill_started_at(1_000, true, 10_000);
        assert_eq!(
            runtime.prefill_unanswered_total_at(12_000),
            Duration::from_millis(5_500),
            "banked plus the open run"
        );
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
    fn encoded_cold_start_tracks_burst_and_banked_time_independently_of_plain_answers() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let activity = runtime.engine_activity();
        assert!(!activity.encoded_cold_start_answered());
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(1_000),
            Some(Duration::ZERO),
            "fresh worker starts cold"
        );
        // Plain text prefill answers leave the behind-encode cold-start clock untouched.
        activity.note_prefill_started_at(42, true, 1_000);
        activity.note_prefill_ended_at(42, true, Some(0), 2_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(5_000),
            Some(Duration::ZERO),
            "plain text answers do not clear behind-encode cold start"
        );
        // Concurrent burst shares one open-run start and banks once the last request drops.
        activity.note_encoded_cold_start_started_at(5_000);
        activity.note_encoded_cold_start_started_at(8_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(10_000),
            Some(Duration::from_secs(5)),
            "burst measures from the first dispatch"
        );
        activity.note_encoded_cold_start_ended_at(false, 12_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(15_000),
            Some(Duration::from_secs(10)),
            "still open while one request remains in flight"
        );
        activity.note_encoded_cold_start_ended_at(false, 15_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(30_000),
            Some(Duration::from_secs(10)),
            "banked after burst ends without answer; idle time adds nothing"
        );
        activity.note_encoded_cold_start_started_at(30_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(34_000),
            Some(Duration::from_secs(14)),
            "banked plus open run"
        );
        activity.note_encoded_cold_start_ended_at(true, 34_000);
        assert!(activity.encoded_cold_start_answered());
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(40_000),
            None,
            "first encoded answer flips worker warm"
        );
        activity.note_encoded_cold_start_ended_at(false, 45_000);
        assert_eq!(
            activity.encoded_cold_start_unanswered_total_at(50_000),
            None,
            "late drop after answer stays warm"
        );
    }

    #[test]
    fn a_prompt_released_without_an_answer_leaves_no_busy_time_in_the_rate_window() {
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
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        assert_eq!(
            runtime.prefill_unanswered_run_at(5_000),
            None,
            "nothing at all"
        );
        runtime.note_prefill_started_at(1_000, true, 1_000);
        runtime.note_prefill_started_at(1_000, true, 1_200);
        assert_eq!(
            runtime.prefill_unanswered_run_at(4_000),
            Some(Duration::from_secs(3))
        );
        runtime.note_prefill_ended_at(1_000, true, None, 4_500);
        assert_eq!(
            runtime.prefill_unanswered_run_at(5_000),
            Some(Duration::from_secs(4))
        );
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
        runtime.note_prefill_ended_at(1_000, true, Some(0), 82_000);
        runtime.note_prefill_started_at(1_000, true, 90_000);
        assert_eq!(
            runtime.prefill_unanswered_run_at(91_000),
            Some(Duration::from_secs(1))
        );
    }

    #[test]
    fn an_idle_gap_between_sparse_prompts_is_not_slow_prefill() {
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
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(10_000, true, 1_000);
        runtime.note_prefill_started_at(10_000, true, 1_200);
        runtime.note_prefill_ended_at(10_000, true, Some(0), 1_900);
        runtime.note_prefill_ended_at(10_000, true, Some(0), 2_400);
        assert_eq!(runtime.prefill_rate_tps(), 20_000 * 1000 / 1_400);
    }

    #[test]
    fn a_worker_that_is_never_idle_keeps_updating_its_prefill_rate() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let mut now = 1_000;
        let mut samples = 0;
        let mut last_rate = 0;
        for i in 0..60u64 {
            runtime.note_prefill_started_at(500, true, now);
            if i >= 2 {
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
        assert!(runtime.prefill_backlog() < Duration::from_secs(1));
    }

    #[test]
    fn first_tokens_that_come_back_together_never_raise_the_rate_past_the_busy_time_average() {
        const RATE: u64 = 20_000;
        let answer = |runtime: &WorkerRuntime, tokens: u64, at: u64| {
            runtime.note_prefill_ended_at(tokens, true, Some(0), at);
            let rate = runtime.prefill_rate_tps();
            assert!(rate <= RATE, "{rate} tokens/s at {at} ms, over {RATE}");
        };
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
        let (runtime, mut at) = warmed_at_20k_tokens_per_sec();
        for rate in [15_000, 12_500, 11_250] {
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
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        runtime.note_prefill_started_at(4_000, false, 1_000);
        assert_eq!(
            runtime.prefill_backlog(),
            Duration::from_millis(400),
            "its prompt is in the backlog at the cold prior"
        );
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
        runtime.note_prefill_ended_at(4_000, false, Some(0), 31_000);
        assert_eq!(
            runtime.prefill_rate_tps(),
            0,
            "its one answer times no prefill"
        );
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
        runtime.note_prefill_started_at(47, true, 31_500);
        assert_eq!(runtime.prefill_backlog(), Duration::from_millis(4));
    }

    #[test]
    fn a_prefix_cache_hit_teaches_the_tokens_the_engine_computed() {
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
        runtime.note_prefill_ended_at(4 * 16_000, true, Some(0), now + 6_400);
        assert_eq!(runtime.prefill_rate_tps(), 10_000);
        assert_eq!(runtime.prefill_backlog(), Duration::ZERO);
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
        assert_eq!(runtime.warmup_growth(2000), 0);
        assert_eq!(runtime.warmup_growth(2100), 100);
        assert_eq!(runtime.warmup_growth(50), 50);
        assert_eq!(runtime.warmup_growth(700), 700);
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
        assert_eq!(tl.load_at_if_retained(ms(5), ms(25)), None);
        assert_eq!(tl.load_at_if_retained(ms(15), ms(25)), Some(10));
        assert_eq!(tl.load_at_if_retained(ms(25), ms(40)), Some(0));

        for i in 0..LOAD_TIMELINE_CAP as u64 {
            tl.record(ms(60 + i), (i % 2) as usize);
        }
        assert_eq!(tl.load_at_window(ms(25), ms(25)), None, "evicted instant");
        assert_eq!(
            tl.load_at_if_retained(ms(25), ms(60 + LOAD_TIMELINE_CAP as u64 - 1)),
            None
        );

        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let before = Instant::now();
        assert_eq!(runtime.load_at_window(before, before), None, "disabled");
        assert_eq!(runtime.load_at_if_retained(before, before), None);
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
        assert_eq!(runtime.load_at_if_retained(anchor, at_one), Some(1));
        assert_eq!(runtime.load_at_if_retained(before, at_one), None);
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
    fn readiness_observer_notifies_on_published_state_transitions_and_cleans_up_on_drop() {
        #[derive(Debug)]
        struct Spy {
            runtime: Arc<WorkerRuntime>,
            calls: AtomicUsize,
            seen: Mutex<Vec<PublishedRouting>>,
        }

        impl WorkerReadinessObserver for Spy {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.seen.lock().push(self.runtime.published_routing());
            }
        }

        let runtime = Arc::new(WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready));
        assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));

        let spy = Arc::new(Spy {
            runtime: Arc::clone(&runtime),
            calls: AtomicUsize::new(0),
            seen: Mutex::new(Vec::new()),
        });
        let reg = runtime
            .register_readiness_observer(Arc::clone(&spy) as Arc<dyn WorkerReadinessObserver>);
        assert!(runtime.has_readiness_observers.load(Ordering::Acquire));

        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
            0
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(OVERLOADED_CODE)),
            AVAILABLE_CODE
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
            OVERLOADED_CODE
        );
        assert_eq!(spy.calls.load(Ordering::SeqCst), 0);

        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(DRAINING_CODE)),
            AVAILABLE_CODE
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(PENDING_CODE)),
            DRAINING_CODE
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
            PENDING_CODE
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(CIRCUIT_OPEN_CODE)),
            AVAILABLE_CODE
        );
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
            CIRCUIT_OPEN_CODE
        );
        runtime.with_publish_lock(|| runtime.mark_published_stale());
        runtime.with_publish_lock(|| runtime.mark_published_stale());
        assert_eq!(
            runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
            AVAILABLE_CODE | STALE_BIT
        );

        assert_eq!(spy.calls.load(Ordering::SeqCst), 6);
        assert_eq!(
            *spy.seen.lock(),
            vec![
                PublishedRouting::Unavailable,
                PublishedRouting::Available,
                PublishedRouting::Other,
                PublishedRouting::Available,
                PublishedRouting::Other,
                PublishedRouting::Available,
            ]
        );

        drop(reg);
        assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(DRAINING_CODE));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
        assert_eq!(spy.calls.load(Ordering::SeqCst), 6);

        #[derive(Debug)]
        struct NoopObserver;
        impl WorkerReadinessObserver for NoopObserver {
            fn on_readiness_changed(&self) {}
        }

        drop(spy);
        let weak_runtime = Arc::downgrade(&runtime);
        let guard_after_drop =
            runtime.register_readiness_observer(
                Arc::new(NoopObserver) as Arc<dyn WorkerReadinessObserver>
            );
        drop(runtime);
        assert!(weak_runtime.upgrade().is_none());
        drop(guard_after_drop);
    }

    #[test]
    fn readiness_observer_allows_reentrant_unregister_and_panic_safe_drop() {
        use std::sync::mpsc;

        #[derive(Debug)]
        struct SelfUnregister {
            runtime: Arc<WorkerRuntime>,
            guard: Mutex<Option<ReadinessObserverGuard>>,
            calls: AtomicUsize,
        }

        impl WorkerReadinessObserver for SelfUnregister {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                let _publish_lock = self.runtime.publish_lock();
                let _summary_lock = self.runtime.lock_routing_summaries_for_test();
                assert_eq!(
                    self.runtime.published_routing(),
                    PublishedRouting::Unavailable
                );
                drop((_summary_lock, _publish_lock));
                drop(self.guard.lock().take());
            }
        }

        let (tx, rx) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            let runtime = Arc::new(WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready));
            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
            let obs = Arc::new(SelfUnregister {
                runtime: Arc::clone(&runtime),
                guard: Mutex::new(None),
                calls: AtomicUsize::new(0),
            });
            let guard = runtime
                .register_readiness_observer(Arc::clone(&obs) as Arc<dyn WorkerReadinessObserver>);
            *obs.guard.lock() = Some(guard);

            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(DRAINING_CODE));
            assert_eq!(obs.calls.load(Ordering::SeqCst), 1);
            assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));

            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
            assert_eq!(obs.calls.load(Ordering::SeqCst), 1);

            #[derive(Debug)]
            struct ChainedDrop {
                other: Mutex<Option<ReadinessObserverGuard>>,
            }
            impl WorkerReadinessObserver for ChainedDrop {
                fn on_readiness_changed(&self) {}
            }
            impl Drop for ChainedDrop {
                fn drop(&mut self) {
                    drop(self.other.lock().take());
                }
            }

            let second = Arc::new(ChainedDrop {
                other: Mutex::new(None),
            });
            let guard_second = runtime.register_readiness_observer(
                Arc::clone(&second) as Arc<dyn WorkerReadinessObserver>
            );
            let first = Arc::new(ChainedDrop {
                other: Mutex::new(Some(guard_second)),
            });
            let guard_first =
                runtime.register_readiness_observer(first as Arc<dyn WorkerReadinessObserver>);
            drop(second);
            drop(guard_first);
            assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));

            #[derive(Debug)]
            struct Panicking;
            impl WorkerReadinessObserver for Panicking {
                fn on_readiness_changed(&self) {
                    panic!("observer boom");
                }
            }

            let rt_clone = Arc::clone(&runtime);
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let _guard = rt_clone.register_readiness_observer(
                    Arc::new(Panicking) as Arc<dyn WorkerReadinessObserver>
                );
                let _ = rt_clone.with_publish_lock(|| rt_clone.swap_published_state(DRAINING_CODE));
            }));
            assert!(unwound.is_err());
            assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));
            assert_eq!(runtime.published_routing(), PublishedRouting::Unavailable);
            assert_eq!(
                runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE)),
                DRAINING_CODE
            );
            let _ = tx.send(());
        });
        assert!(
            !matches!(
                rx.recv_timeout(Duration::from_secs(5)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "reentrant readiness observer deadlocked"
        );
        handle.join().expect("worker thread panicked");
    }

    #[test]
    fn readiness_observer_supports_multiple_concurrent_observers() {
        use std::sync::Barrier;

        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);

        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let runtime = Arc::new(WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

        let a = Arc::new(Counter::default());
        let b = Arc::new(Counter::default());
        let c = Arc::new(Counter::default());
        let ga =
            runtime.register_readiness_observer(Arc::clone(&a) as Arc<dyn WorkerReadinessObserver>);
        let gb =
            runtime.register_readiness_observer(Arc::clone(&b) as Arc<dyn WorkerReadinessObserver>);
        let gc =
            runtime.register_readiness_observer(Arc::clone(&c) as Arc<dyn WorkerReadinessObserver>);

        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(DRAINING_CODE));
        assert_eq!(a.0.load(Ordering::Relaxed), 1);
        assert_eq!(b.0.load(Ordering::Relaxed), 1);
        assert_eq!(c.0.load(Ordering::Relaxed), 1);

        drop(gb);
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
        assert_eq!(a.0.load(Ordering::Relaxed), 2);
        assert_eq!(b.0.load(Ordering::Relaxed), 1);
        assert_eq!(c.0.load(Ordering::Relaxed), 2);
        drop((ga, gc));
        assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));

        let standing = Arc::new(Counter::default());
        let standing_guard = runtime
            .register_readiness_observer(Arc::clone(&standing) as Arc<dyn WorkerReadinessObserver>);
        let sync = Arc::new(Barrier::new(5));
        let stop = Arc::new(AtomicBool::new(false));
        let registrar_cycles = Arc::new(AtomicUsize::new(0));
        thread::scope(|scope| {
            let rt_w = Arc::clone(&runtime);
            let sync_w = Arc::clone(&sync);
            let stop_w = Arc::clone(&stop);
            scope.spawn(move || {
                sync_w.wait();
                let _ = rt_w.with_publish_lock(|| rt_w.swap_published_state(DRAINING_CODE));
                sync_w.wait();
                for i in 1..400u32 {
                    let code = match i % 3 {
                        0 => DRAINING_CODE,
                        1 => AVAILABLE_CODE,
                        _ => OVERLOADED_CODE,
                    };
                    let _ = rt_w.with_publish_lock(|| rt_w.swap_published_state(code));
                }
                stop_w.store(true, Ordering::Release);
            });
            for _ in 0..4 {
                let rt_r = Arc::clone(&runtime);
                let sync_r = Arc::clone(&sync);
                let stop_r = Arc::clone(&stop);
                let cycles_r = Arc::clone(&registrar_cycles);
                scope.spawn(move || {
                    let obs = Arc::new(Counter::default());
                    let first = rt_r.register_readiness_observer(
                        Arc::clone(&obs) as Arc<dyn WorkerReadinessObserver>
                    );
                    sync_r.wait();
                    sync_r.wait();
                    assert!(obs.0.load(Ordering::SeqCst) >= 1);
                    drop(first);
                    cycles_r.fetch_add(1, Ordering::Relaxed);
                    while !stop_r.load(Ordering::Acquire) {
                        let g = rt_r.register_readiness_observer(
                            Arc::clone(&obs) as Arc<dyn WorkerReadinessObserver>
                        );
                        cycles_r.fetch_add(1, Ordering::Relaxed);
                        thread::yield_now();
                        drop(g);
                    }
                });
            }
        });
        assert!(registrar_cycles.load(Ordering::Acquire) >= 4);
        assert_eq!(standing.0.load(Ordering::SeqCst), 267);
        drop(standing_guard);
        assert!(!runtime.has_readiness_observers.load(Ordering::Acquire));
    }

    #[test]
    fn readiness_observer_concurrent_publish_scopes_do_not_steal_pending_notifications() {
        use std::sync::Barrier;

        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);

        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let runtime = Arc::new(WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
        let counter = Arc::new(Counter::default());
        let _guard = runtime
            .register_readiness_observer(Arc::clone(&counter) as Arc<dyn WorkerReadinessObserver>);

        let a_unlocked = Arc::new(Barrier::new(2));
        let b_done = Arc::new(Barrier::new(2));
        let ((a_prev, a_still_pending), (b_prev, b_count)) = thread::scope(|scope| {
            let rt_a = Arc::clone(&runtime);
            let a_u = Arc::clone(&a_unlocked);
            let b_d = Arc::clone(&b_done);
            let ha = scope.spawn(move || {
                let PublishGuard {
                    _guard,
                    _flush,
                    _defer,
                } = rt_a.publish_lock();
                let prev = rt_a.swap_published_state(DRAINING_CODE);
                drop(_guard);
                let still_pending = PENDING_READINESS.with(|c| {
                    c.borrow()
                        .0
                        .iter()
                        .any(|&(id, count, _)| id == rt_a.readiness_scope_id && count == 1)
                });
                a_u.wait();
                b_d.wait();
                drop(_flush);
                drop(_defer);
                (prev, still_pending)
            });
            let rt_b = Arc::clone(&runtime);
            let ctr_b = Arc::clone(&counter);
            let hb = scope.spawn(move || {
                a_unlocked.wait();
                let prev = rt_b.with_publish_lock(|| rt_b.swap_published_state(AVAILABLE_CODE));
                let count = ctr_b.0.load(Ordering::SeqCst);
                b_done.wait();
                (prev, count)
            });
            (ha.join().expect("thread A"), hb.join().expect("thread B"))
        });
        assert!(a_still_pending);
        assert_eq!(a_prev, AVAILABLE_CODE);
        assert_eq!(b_prev, DRAINING_CODE);
        assert_eq!(b_count, 1);
        assert_eq!(counter.0.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn readiness_observer_isolates_panicking_drop_payload_during_unwind() {
        #[derive(Debug)]
        struct Bomb {
            drops: Arc<AtomicUsize>,
            recursive: bool,
        }
        impl Drop for Bomb {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                if self.recursive {
                    std::panic::panic_any(Self {
                        drops: Arc::clone(&self.drops),
                        recursive: true,
                    });
                }
                panic!("payload drop panic");
            }
        }
        #[derive(Debug)]
        struct BombObserver {
            drops: Arc<AtomicUsize>,
            recursive: bool,
        }
        impl WorkerReadinessObserver for BombObserver {
            fn on_readiness_changed(&self) {
                std::panic::panic_any(Bomb {
                    drops: Arc::clone(&self.drops),
                    recursive: self.recursive,
                });
            }
        }
        #[derive(Debug)]
        struct FirstPanic;
        impl WorkerReadinessObserver for FirstPanic {
            fn on_readiness_changed(&self) {
                panic!("first callback panic");
            }
        }
        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);
        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let runtime = Arc::new(WorkerRuntime::new("http://bomb:8000", WorkerStatus::Ready));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

        let single_drops = Arc::new(AtomicUsize::new(0));
        let recursive_drops = Arc::new(AtomicUsize::new(0));
        let after = Arc::new(Counter::default());
        let g1 = runtime.register_readiness_observer(Arc::new(BombObserver {
            drops: Arc::clone(&single_drops),
            recursive: false,
        }));
        let g2 = runtime.register_readiness_observer(Arc::new(BombObserver {
            drops: Arc::clone(&recursive_drops),
            recursive: true,
        }));
        let g3 = runtime
            .register_readiness_observer(Arc::clone(&after) as Arc<dyn WorkerReadinessObserver>);

        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime.with_publish_lock(|| {
                let _ = runtime.swap_published_state(DRAINING_CODE);
                panic!("outer unwind");
            });
        }))
        .expect_err("outer unwind must propagate");
        assert_eq!(err.downcast_ref::<&str>().copied(), Some("outer unwind"));
        assert_eq!(single_drops.load(Ordering::SeqCst), 1);
        assert_eq!(recursive_drops.load(Ordering::SeqCst), 4);
        assert_eq!(after.0.load(Ordering::SeqCst), 1);
        drop((g1, g2, g3));

        let _first = runtime.register_readiness_observer(Arc::new(FirstPanic));
        let _second = runtime.register_readiness_observer(Arc::new(BombObserver {
            drops: Arc::clone(&single_drops),
            recursive: false,
        }));
        let _after2 = runtime
            .register_readiness_observer(Arc::clone(&after) as Arc<dyn WorkerReadinessObserver>);
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));
        }))
        .expect_err("first callback panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("first callback panic")
        );
        assert_eq!(single_drops.load(Ordering::SeqCst), 2);
        assert_eq!(after.0.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn readiness_observer_exercises_deferred_and_pending_overflow_queues() {
        #[derive(Debug)]
        struct LogObserver {
            idx: usize,
            log: Arc<Mutex<Vec<usize>>>,
        }
        impl WorkerReadinessObserver for LogObserver {
            fn on_readiness_changed(&self) {
                self.log.lock().push(self.idx);
            }
        }

        thread::spawn(|| {
            let log = Arc::new(Mutex::new(Vec::new()));
            let mut rts = Vec::with_capacity(6);
            let mut guards = Vec::with_capacity(6);
            for idx in 0..6 {
                let rt = Arc::new(WorkerRuntime::new(
                    &format!("http://ovf-{idx}:8000"),
                    WorkerStatus::Ready,
                ));
                let _ = rt.with_publish_lock(|| rt.swap_published_state(AVAILABLE_CODE));
                let guard = rt.register_readiness_observer(Arc::new(LogObserver {
                    idx,
                    log: Arc::clone(&log),
                }));
                rts.push(rt);
                guards.push(guard);
            }

            let defer = WorkerRuntime::defer_readiness_notifications();
            for idx in [0, 1, 2, 2, 0] {
                rts[idx].notify_or_defer_readiness(1);
            }
            assert!(log.lock().is_empty());
            assert_eq!(DEFERRED_READINESS.with(|c| c.borrow().2.len()), 2);
            drop(defer);
            assert_eq!(std::mem::take(&mut *log.lock()), vec![0, 1, 2, 2, 0]);
            assert!(DEFERRED_READINESS.with(|c| c.borrow().2.is_empty()));

            let mut locks: Vec<_> = rts.iter().map(|rt| Some(rt.publish_lock())).collect();
            for rt in &rts {
                assert_eq!(rt.swap_published_state(DRAINING_CODE), AVAILABLE_CODE);
            }
            assert_eq!(rts[4].swap_published_state(AVAILABLE_CODE), DRAINING_CODE);
            assert!(log.lock().is_empty());
            assert_eq!(PENDING_READINESS.with(|c| c.borrow().1.len()), 2);

            for idx in [4, 5, 0, 1, 2, 3] {
                drop(locks[idx].take());
            }
            assert_eq!(std::mem::take(&mut *log.lock()), vec![4, 4, 5, 0, 1, 2, 3]);
            assert!(PENDING_READINESS.with(|c| c.borrow().1.is_empty()));
            drop(guards);
        })
        .join()
        .expect("overflow test thread panicked");
    }

    #[test]
    fn readiness_observer_pending_cutoff_skips_observer_registered_between_swaps() {
        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);
        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let runtime = Arc::new(WorkerRuntime::new(
            "http://pending-cut:8000",
            WorkerStatus::Ready,
        ));
        let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

        let standing = Arc::new(Counter::default());
        let _g_standing = runtime
            .register_readiness_observer(Arc::clone(&standing) as Arc<dyn WorkerReadinessObserver>);

        let mid = Arc::new(Counter::default());
        let trailing = Arc::new(Counter::default());
        let (g_mid, g_trailing) = runtime.with_publish_lock(|| {
            assert_eq!(runtime.swap_published_state(DRAINING_CODE), AVAILABLE_CODE);
            let g_mid = runtime
                .register_readiness_observer(Arc::clone(&mid) as Arc<dyn WorkerReadinessObserver>);
            assert_eq!(runtime.swap_published_state(AVAILABLE_CODE), DRAINING_CODE);
            let g_trailing = runtime.register_readiness_observer(
                Arc::clone(&trailing) as Arc<dyn WorkerReadinessObserver>
            );
            (g_mid, g_trailing)
        });
        assert_eq!(standing.0.load(Ordering::SeqCst), 2);
        assert_eq!(mid.0.load(Ordering::SeqCst), 1);
        assert_eq!(trailing.0.load(Ordering::SeqCst), 0);
        drop((g_mid, g_trailing));

        let manual = Arc::new(Counter::default());
        let lock = runtime.publish_lock();
        assert_eq!(runtime.swap_published_state(DRAINING_CODE), AVAILABLE_CODE);
        let g_manual = runtime
            .register_readiness_observer(Arc::clone(&manual) as Arc<dyn WorkerReadinessObserver>);
        assert_eq!(runtime.swap_published_state(AVAILABLE_CODE), DRAINING_CODE);
        assert_eq!(manual.0.load(Ordering::SeqCst), 0);
        drop(lock);
        assert_eq!(standing.0.load(Ordering::SeqCst), 4);
        assert_eq!(manual.0.load(Ordering::SeqCst), 1);
        drop(g_manual);
    }

    #[test]
    fn readiness_observer_isolates_panicking_observer_drop_when_draining_last_runtime_during_unwind(
    ) {
        #[derive(Debug)]
        struct RecursivePayload(Arc<AtomicUsize>);
        impl Drop for RecursivePayload {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
                std::panic::panic_any(Self(Arc::clone(&self.0)));
            }
        }
        #[derive(Debug)]
        struct PanickingDropObserver {
            calls: Arc<AtomicUsize>,
            drops: Arc<AtomicUsize>,
            payload_drops: Option<Arc<AtomicUsize>>,
            panic_in_callback: bool,
        }
        impl WorkerReadinessObserver for PanickingDropObserver {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                assert!(!self.panic_in_callback, "solo callback panic");
            }
        }
        impl Drop for PanickingDropObserver {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                if let Some(payload_drops) = &self.payload_drops {
                    std::panic::panic_any(RecursivePayload(Arc::clone(payload_drops)));
                }
                panic!("observer drop panic");
            }
        }
        #[derive(Debug)]
        struct FirstCallbackPanic;
        impl WorkerReadinessObserver for FirstCallbackPanic {
            fn on_readiness_changed(&self) {
                panic!("first deferred panic");
            }
        }

        let outer = Arc::new(WorkerRuntime::new("http://outer:8000", WorkerStatus::Ready));
        let _ = outer.with_publish_lock(|| outer.swap_published_state(AVAILABLE_CODE));

        let calls = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        let payload_drops = Arc::new(AtomicUsize::new(0));
        let mut weak_inner = Weak::new();
        let mut held_guard = None;
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            outer.with_publish_lock(|| {
                let inner = Arc::new(WorkerRuntime::new("http://inner:8000", WorkerStatus::Ready));
                let _ = inner.with_publish_lock(|| inner.swap_published_state(AVAILABLE_CODE));
                held_guard = Some(inner.register_readiness_observer(Arc::new(
                    PanickingDropObserver {
                        calls: Arc::clone(&calls),
                        drops: Arc::clone(&drops),
                        payload_drops: Some(Arc::clone(&payload_drops)),
                        panic_in_callback: false,
                    },
                )));
                let _ = inner.with_publish_lock(|| inner.swap_published_state(DRAINING_CODE));
                weak_inner = Arc::downgrade(&inner);
                drop(inner);
                assert!(weak_inner.upgrade().is_some());
                panic!("outer closure unwind");
            });
        }))
        .expect_err("outer panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("outer closure unwind")
        );
        assert!(weak_inner.upgrade().is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(payload_drops.load(Ordering::SeqCst), 4);
        drop(held_guard);

        let first_rt = Arc::new(WorkerRuntime::new("http://first:8000", WorkerStatus::Ready));
        let _ = first_rt.with_publish_lock(|| first_rt.swap_published_state(AVAILABLE_CODE));
        let _g_first = first_rt.register_readiness_observer(Arc::new(FirstCallbackPanic));

        let calls2 = Arc::new(AtomicUsize::new(0));
        let drops2 = Arc::new(AtomicUsize::new(0));
        let mut weak_second = Weak::new();
        let mut held_guard2 = None;
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            outer.with_publish_lock(|| {
                let _ = first_rt.with_publish_lock(|| first_rt.swap_published_state(DRAINING_CODE));
                let second = Arc::new(WorkerRuntime::new(
                    "http://second:8000",
                    WorkerStatus::Ready,
                ));
                let _ = second.with_publish_lock(|| second.swap_published_state(AVAILABLE_CODE));
                held_guard2 = Some(second.register_readiness_observer(Arc::new(
                    PanickingDropObserver {
                        calls: Arc::clone(&calls2),
                        drops: Arc::clone(&drops2),
                        payload_drops: None,
                        panic_in_callback: false,
                    },
                )));
                let _ = second.with_publish_lock(|| second.swap_published_state(DRAINING_CODE));
                weak_second = Arc::downgrade(&second);
                drop(second);
                assert!(weak_second.upgrade().is_some());
            });
        }))
        .expect_err("first deferred callback panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("first deferred panic")
        );
        assert!(weak_second.upgrade().is_none());
        assert_eq!(calls2.load(Ordering::SeqCst), 1);
        assert_eq!(drops2.load(Ordering::SeqCst), 1);
        drop(held_guard2);

        let calls3 = Arc::new(AtomicUsize::new(0));
        let drops3 = Arc::new(AtomicUsize::new(0));
        let mut weak_solo = Weak::new();
        let mut held_guard3 = None;
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            outer.with_publish_lock(|| {
                let solo = Arc::new(WorkerRuntime::new("http://solo:8000", WorkerStatus::Ready));
                let _ = solo.with_publish_lock(|| solo.swap_published_state(AVAILABLE_CODE));
                held_guard3 = Some(solo.register_readiness_observer(Arc::new(
                    PanickingDropObserver {
                        calls: Arc::clone(&calls3),
                        drops: Arc::clone(&drops3),
                        payload_drops: None,
                        panic_in_callback: true,
                    },
                )));
                let _ = solo.with_publish_lock(|| solo.swap_published_state(DRAINING_CODE));
                weak_solo = Arc::downgrade(&solo);
                drop(solo);
                assert!(weak_solo.upgrade().is_some());
            });
        }))
        .expect_err("solo callback panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("solo callback panic")
        );
        assert!(weak_solo.upgrade().is_none());
        assert_eq!(calls3.load(Ordering::SeqCst), 1);
        assert_eq!(drops3.load(Ordering::SeqCst), 1);
        drop(held_guard3);

        #[derive(Debug)]
        struct SelfUnregisterPanickingDrop {
            guard: Mutex<Option<ReadinessObserverGuard>>,
            calls: Arc<AtomicUsize>,
            drops: Arc<AtomicUsize>,
            panic_in_callback: bool,
        }
        impl WorkerReadinessObserver for SelfUnregisterPanickingDrop {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                drop(self.guard.lock().take());
                assert!(!self.panic_in_callback, "first self-unreg callback panic");
            }
        }
        impl Drop for SelfUnregisterPanickingDrop {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
                panic!("snapshot guard observer drop panic");
            }
        }

        let live = Arc::new(WorkerRuntime::new("http://live:8000", WorkerStatus::Ready));
        let _ = live.with_publish_lock(|| live.swap_published_state(AVAILABLE_CODE));
        let calls4 = Arc::new(AtomicUsize::new(0));
        let drops4 = Arc::new(AtomicUsize::new(0));
        for _ in 0..2 {
            let self_unreg = Arc::new(SelfUnregisterPanickingDrop {
                guard: Mutex::new(None),
                calls: Arc::clone(&calls4),
                drops: Arc::clone(&drops4),
                panic_in_callback: false,
            });
            let reg_guard = live.register_readiness_observer(
                Arc::clone(&self_unreg) as Arc<dyn WorkerReadinessObserver>
            );
            *self_unreg.guard.lock() = Some(reg_guard);
            drop(self_unreg);
        }
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            live.with_publish_lock(|| {
                let _ = live.swap_published_state(DRAINING_CODE);
                panic!("live runtime unwind");
            });
        }))
        .expect_err("live runtime unwind must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("live runtime unwind")
        );
        assert_eq!(calls4.load(Ordering::SeqCst), 2);
        assert_eq!(drops4.load(Ordering::SeqCst), 2);

        let calls5 = Arc::new(AtomicUsize::new(0));
        let drops5 = Arc::new(AtomicUsize::new(0));
        for panic_in_callback in [true, false] {
            let self_unreg = Arc::new(SelfUnregisterPanickingDrop {
                guard: Mutex::new(None),
                calls: Arc::clone(&calls5),
                drops: Arc::clone(&drops5),
                panic_in_callback,
            });
            let reg_guard = live.register_readiness_observer(
                Arc::clone(&self_unreg) as Arc<dyn WorkerReadinessObserver>
            );
            *self_unreg.guard.lock() = Some(reg_guard);
            drop(self_unreg);
        }
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = live.with_publish_lock(|| live.swap_published_state(AVAILABLE_CODE));
        }))
        .expect_err("first self-unreg callback panic must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("first self-unreg callback panic")
        );
        assert_eq!(calls5.load(Ordering::SeqCst), 2);
        assert_eq!(drops5.load(Ordering::SeqCst), 2);

        let calls6 = Arc::new(AtomicUsize::new(0));
        let drops6 = Arc::new(AtomicUsize::new(0));
        let mut weak_pair = Weak::new();
        let mut pair_guards = Vec::new();
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            outer.with_publish_lock(|| {
                let pair = Arc::new(WorkerRuntime::new("http://pair:8000", WorkerStatus::Ready));
                let _ = pair.with_publish_lock(|| pair.swap_published_state(AVAILABLE_CODE));
                for _ in 0..2 {
                    pair_guards.push(pair.register_readiness_observer(Arc::new(
                        PanickingDropObserver {
                            calls: Arc::clone(&calls6),
                            drops: Arc::clone(&drops6),
                            payload_drops: None,
                            panic_in_callback: false,
                        },
                    )));
                }
                let _ = pair.with_publish_lock(|| pair.swap_published_state(DRAINING_CODE));
                weak_pair = Arc::downgrade(&pair);
                drop(pair);
                assert!(weak_pair.upgrade().is_some());
                panic!("pair runtime unwind");
            });
        }))
        .expect_err("pair runtime unwind must propagate");
        assert_eq!(
            err.downcast_ref::<&str>().copied(),
            Some("pair runtime unwind")
        );
        assert!(weak_pair.upgrade().is_none());
        assert_eq!(calls6.load(Ordering::SeqCst), 2);
        assert_eq!(drops6.load(Ordering::SeqCst), 2);
        drop(pair_guards);
    }

    #[test]
    fn readiness_observer_publish_guard_debug_does_not_recurse_through_observer_runtime() {
        #[derive(Debug)]
        struct Spy {
            runtime: Arc<WorkerRuntime>,
        }

        impl WorkerReadinessObserver for Spy {
            fn on_readiness_changed(&self) {
                let _ = self.runtime.published_routing();
            }
        }

        let runtime = Arc::new(WorkerRuntime::new(
            "http://dbg-guard:8000",
            WorkerStatus::Ready,
        ));
        let _obs = runtime.register_readiness_observer(Arc::new(Spy {
            runtime: Arc::clone(&runtime),
        }));
        let guard = runtime.publish_lock();
        let formatted = format!("{guard:?}");
        assert!(formatted.contains("PublishGuard"), "{formatted}");
        assert!(formatted.contains("PublishFlushGuard"), "{formatted}");
        assert!(!formatted.contains("WorkerRuntime"), "{formatted}");
        drop(guard);
    }

    #[test]
    fn readiness_observer_load_unregister_drops_observer_outside_load_observers_write_lock() {
        use std::sync::mpsc;

        #[derive(Debug)]
        struct NoopLoadObserver;
        impl WorkerLoadObserver for NoopLoadObserver {
            fn on_load_incremented(&self) {}
            fn on_load_decremented(&self) {}
        }

        #[derive(Debug)]
        struct StaleOnDropLoadObserver {
            runtime: Arc<WorkerRuntime>,
            dropped: Arc<AtomicUsize>,
        }
        impl WorkerLoadObserver for StaleOnDropLoadObserver {
            fn on_load_incremented(&self) {}
            fn on_load_decremented(&self) {}
        }
        impl Drop for StaleOnDropLoadObserver {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::SeqCst);
                let guard = self.runtime.publish_lock();
                self.runtime.mark_published_stale();
                drop(guard);
            }
        }

        #[derive(Debug)]
        struct DropOtherLoadGuard {
            other: Mutex<Option<LoadObserverGuard>>,
            calls: AtomicUsize,
        }
        impl WorkerReadinessObserver for DropOtherLoadGuard {
            fn on_readiness_changed(&self) {
                self.calls.fetch_add(1, Ordering::SeqCst);
                drop(self.other.lock().take());
            }
        }

        let (tx, rx) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            let runtime = Arc::new(WorkerRuntime::new(
                "http://load-unreg-reent:8000",
                WorkerStatus::Ready,
            ));
            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

            let other_load_guard = runtime.register_load_observer(Arc::new(NoopLoadObserver));
            let readiness = Arc::new(DropOtherLoadGuard {
                other: Mutex::new(Some(other_load_guard)),
                calls: AtomicUsize::new(0),
            });
            let _readiness_guard = runtime.register_readiness_observer(
                Arc::clone(&readiness) as Arc<dyn WorkerReadinessObserver>
            );

            let dropped = Arc::new(AtomicUsize::new(0));
            let first_load_guard =
                runtime.register_load_observer(Arc::new(StaleOnDropLoadObserver {
                    runtime: Arc::clone(&runtime),
                    dropped: Arc::clone(&dropped),
                }));

            drop(first_load_guard);
            assert_eq!(dropped.load(Ordering::SeqCst), 1);
            assert_eq!(readiness.calls.load(Ordering::SeqCst), 1);
            assert!(readiness.other.lock().is_none());
            assert!(!runtime.has_load_observers.load(Ordering::Acquire));

            let _ = tx.send(());
        });

        assert!(
            !matches!(
                rx.recv_timeout(Duration::from_secs(2)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "unregister_load_observer deadlocked reentrant readiness callback on load_observers_write"
        );
        handle
            .join()
            .expect("unregister_load_observer reentrant test thread panicked");
    }

    type ObserverUnlockCb = Box<dyn FnMut()>;

    std::thread_local! {
        static OBSERVER_UNLOCK_CB: RefCell<Option<ObserverUnlockCb>> =
            const { RefCell::new(None) };
    }

    fn dispatch_observer_unlock_hook() {
        let cb = OBSERVER_UNLOCK_CB.with(|slot| slot.borrow_mut().take());
        if let Some(mut f) = cb {
            f();
            OBSERVER_UNLOCK_CB.with(|slot| *slot.borrow_mut() = Some(f));
        }
    }

    struct ObserverUnlockHookGuard;
    impl Drop for ObserverUnlockHookGuard {
        fn drop(&mut self) {
            OBSERVER_UNLOCK_HOOK.set(None);
            OBSERVER_UNLOCK_CB.with(|slot| *slot.borrow_mut() = None);
        }
    }

    fn set_observer_unlock_hook(cb: impl FnMut() + 'static) -> ObserverUnlockHookGuard {
        OBSERVER_UNLOCK_CB.with(|slot| *slot.borrow_mut() = Some(Box::new(cb)));
        OBSERVER_UNLOCK_HOOK.set(Some(dispatch_observer_unlock_hook));
        ObserverUnlockHookGuard
    }

    fn assert_concurrent_load_writer_does_not_drop_other_observer_under_publish_lock(
        register_on_a: bool,
    ) {
        use std::sync::mpsc;

        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);
        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        #[derive(Debug)]
        struct NoopLoadObserver;
        impl WorkerLoadObserver for NoopLoadObserver {
            fn on_load_incremented(&self) {}
            fn on_load_decremented(&self) {}
        }

        #[derive(Debug)]
        struct StaleOnDropLoadObserver {
            runtime: Arc<WorkerRuntime>,
            drop_thread: Arc<Mutex<Option<thread::ThreadId>>>,
            b_progressed: mpsc::SyncSender<()>,
        }
        impl WorkerLoadObserver for StaleOnDropLoadObserver {
            fn on_load_incremented(&self) {}
            fn on_load_decremented(&self) {}
        }
        impl Drop for StaleOnDropLoadObserver {
            fn drop(&mut self) {
                *self.drop_thread.lock() = Some(thread::current().id());
                let _ = self.b_progressed.try_send(());
                let guard = self.runtime.publish_lock();
                self.runtime.mark_published_stale();
                drop(guard);
            }
        }

        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            let runtime = Arc::new(WorkerRuntime::new(
                "http://load-obs-conc:8000",
                WorkerStatus::Ready,
            ));
            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

            let counter = Arc::new(Counter::default());
            let _readiness_guard = runtime.register_readiness_observer(
                Arc::clone(&counter) as Arc<dyn WorkerReadinessObserver>
            );

            let (a_unlocked_tx, a_unlocked_rx) = mpsc::sync_channel(1);
            let (b_progressed_tx, b_progressed_rx) = mpsc::sync_channel(1);
            let stale_drop_thread = Arc::new(Mutex::new(None));

            let guard_a = (!register_on_a)
                .then(|| runtime.register_load_observer(Arc::new(NoopLoadObserver)));
            let guard_b = runtime.register_load_observer(Arc::new(StaleOnDropLoadObserver {
                runtime: Arc::clone(&runtime),
                drop_thread: Arc::clone(&stale_drop_thread),
                b_progressed: b_progressed_tx.clone(),
            }));

            let ((a_id, registered_a), b_id) = thread::scope(|scope| {
                let rt_a = Arc::clone(&runtime);
                let ha = scope.spawn(move || {
                    let mut a_unlocked_tx = Some(a_unlocked_tx);
                    let b_progressed_rx = Mutex::new(b_progressed_rx);
                    let id = thread::current().id();
                    let registered_a = rt_a.with_publish_lock(|| {
                        let _hook = set_observer_unlock_hook(move || {
                            if let Some(tx) = a_unlocked_tx.take() {
                                let _ = tx.send(());
                                let _ = b_progressed_rx.lock().recv();
                            }
                        });
                        if let Some(guard_a) = guard_a {
                            drop(guard_a);
                            None
                        } else {
                            Some(rt_a.register_load_observer(Arc::new(NoopLoadObserver)))
                        }
                    });
                    (id, registered_a)
                });
                let hb = scope.spawn(move || {
                    let id = thread::current().id();
                    a_unlocked_rx
                        .recv()
                        .expect("thread A must unlock load_observers_write");
                    drop(guard_b);
                    let _ = b_progressed_tx.try_send(());
                    id
                });
                (ha.join().expect("thread A"), hb.join().expect("thread B"))
            });

            drop(registered_a);
            assert_ne!(a_id, b_id);
            assert_eq!(*stale_drop_thread.lock(), Some(b_id));
            assert_eq!(counter.0.load(Ordering::SeqCst), 1);
            assert!(!runtime.has_load_observers.load(Ordering::Acquire));

            let _ = done_tx.send(());
        });

        let op = if register_on_a {
            "register"
        } else {
            "unregister"
        };
        assert!(
            !matches!(
                done_rx.recv_timeout(Duration::from_secs(2)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "concurrent load-observer {op} deadlocked on publish_lock"
        );
        handle
            .join()
            .expect("concurrent load-observer test thread panicked");
    }

    #[test]
    fn readiness_observer_concurrent_load_unregister_does_not_drop_other_observer_under_publish_lock(
    ) {
        assert_concurrent_load_writer_does_not_drop_other_observer_under_publish_lock(false);
    }

    #[test]
    fn readiness_observer_concurrent_load_register_does_not_drop_other_observer_under_publish_lock()
    {
        assert_concurrent_load_writer_does_not_drop_other_observer_under_publish_lock(true);
    }

    fn assert_concurrent_readiness_writer_does_not_drop_other_observer_under_publish_lock(
        register_on_a: bool,
    ) {
        use std::sync::mpsc;

        #[derive(Debug, Default)]
        struct Counter(AtomicUsize);
        impl WorkerReadinessObserver for Counter {
            fn on_readiness_changed(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        #[derive(Debug)]
        struct NoopReadinessObserver;
        impl WorkerReadinessObserver for NoopReadinessObserver {
            fn on_readiness_changed(&self) {}
        }

        #[derive(Debug)]
        struct StaleOnDropReadinessObserver {
            runtime: Arc<WorkerRuntime>,
            drop_thread: Arc<Mutex<Option<thread::ThreadId>>>,
            b_progressed: mpsc::SyncSender<()>,
        }
        impl WorkerReadinessObserver for StaleOnDropReadinessObserver {
            fn on_readiness_changed(&self) {}
        }
        impl Drop for StaleOnDropReadinessObserver {
            fn drop(&mut self) {
                *self.drop_thread.lock() = Some(thread::current().id());
                let _ = self.b_progressed.try_send(());
                let guard = self.runtime.publish_lock();
                self.runtime.mark_published_stale();
                drop(guard);
            }
        }

        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let handle = thread::spawn(move || {
            let runtime = Arc::new(WorkerRuntime::new(
                "http://ready-obs-conc:8000",
                WorkerStatus::Ready,
            ));
            let _ = runtime.with_publish_lock(|| runtime.swap_published_state(AVAILABLE_CODE));

            let (a_unlocked_tx, a_unlocked_rx) = mpsc::sync_channel(1);
            let (b_progressed_tx, b_progressed_rx) = mpsc::sync_channel(1);
            let stale_drop_thread = Arc::new(Mutex::new(None));

            let guard_a = (!register_on_a)
                .then(|| runtime.register_readiness_observer(Arc::new(NoopReadinessObserver)));
            let guard_b =
                runtime.register_readiness_observer(Arc::new(StaleOnDropReadinessObserver {
                    runtime: Arc::clone(&runtime),
                    drop_thread: Arc::clone(&stale_drop_thread),
                    b_progressed: b_progressed_tx.clone(),
                }));
            let counter = Arc::new(Counter::default());
            let _guard_c = runtime.register_readiness_observer(
                Arc::clone(&counter) as Arc<dyn WorkerReadinessObserver>
            );

            let ((a_id, registered_a), b_id) = thread::scope(|scope| {
                let rt_a = Arc::clone(&runtime);
                let ha = scope.spawn(move || {
                    let mut a_unlocked_tx = Some(a_unlocked_tx);
                    let b_progressed_rx = Mutex::new(b_progressed_rx);
                    let id = thread::current().id();
                    let registered_a = rt_a.with_publish_lock(|| {
                        let _hook = set_observer_unlock_hook(move || {
                            if let Some(tx) = a_unlocked_tx.take() {
                                let _ = tx.send(());
                                let _ = b_progressed_rx.lock().recv();
                            }
                        });
                        if let Some(guard_a) = guard_a {
                            drop(guard_a);
                            None
                        } else {
                            Some(rt_a.register_readiness_observer(Arc::new(NoopReadinessObserver)))
                        }
                    });
                    (id, registered_a)
                });
                let hb = scope.spawn(move || {
                    let id = thread::current().id();
                    a_unlocked_rx
                        .recv()
                        .expect("thread A must unlock readiness_observers_write");
                    drop(guard_b);
                    let _ = b_progressed_tx.try_send(());
                    id
                });
                (ha.join().expect("thread A"), hb.join().expect("thread B"))
            });

            drop(registered_a);
            assert_ne!(a_id, b_id);
            assert_eq!(*stale_drop_thread.lock(), Some(b_id));
            assert_eq!(counter.0.load(Ordering::SeqCst), 1);

            let _ = done_tx.send(());
        });

        let op = if register_on_a {
            "register"
        } else {
            "unregister"
        };
        assert!(
            !matches!(
                done_rx.recv_timeout(Duration::from_secs(2)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "concurrent readiness-observer {op} deadlocked on publish_lock"
        );
        handle
            .join()
            .expect("concurrent readiness-observer test thread panicked");
    }

    #[test]
    fn readiness_observer_concurrent_unregister_does_not_drop_other_observer_under_publish_lock() {
        assert_concurrent_readiness_writer_does_not_drop_other_observer_under_publish_lock(false);
    }

    #[test]
    fn readiness_observer_concurrent_register_does_not_drop_other_observer_under_publish_lock() {
        assert_concurrent_readiness_writer_does_not_drop_other_observer_under_publish_lock(true);
    }

    #[cfg(debug_assertions)]
    #[test]
    fn readiness_observer_unlocked_publish_helpers_trip_debug_assert() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        #[derive(Debug)]
        struct NoopObserver;
        impl WorkerReadinessObserver for NoopObserver {
            fn on_readiness_changed(&self) {}
        }

        let rt_swap = Arc::new(WorkerRuntime::new(
            "http://unlocked-swap:8000",
            WorkerStatus::Ready,
        ));
        let _ = rt_swap.with_publish_lock(|| rt_swap.swap_published_state(AVAILABLE_CODE));
        let _guard_swap = rt_swap.register_readiness_observer(Arc::new(NoopObserver));
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = rt_swap.swap_published_state(DRAINING_CODE);
            }))
            .is_err(),
            "swap_published_state without publish_lock must trip debug_assert"
        );

        let rt_stale = Arc::new(WorkerRuntime::new(
            "http://unlocked-stale:8000",
            WorkerStatus::Ready,
        ));
        let _ = rt_stale.with_publish_lock(|| rt_stale.swap_published_state(AVAILABLE_CODE));
        let _guard_stale = rt_stale.register_readiness_observer(Arc::new(NoopObserver));
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                rt_stale.mark_published_stale();
            }))
            .is_err(),
            "mark_published_stale without publish_lock must trip debug_assert"
        );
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

        runtime.pd_dequeue(three);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));

        runtime.pd_dequeue(two_a);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(2));
        assert!(!runtime.pd_queue.lock().may_claim_newcomer(2));

        runtime.pd_dequeue(two_b);
        assert_eq!(runtime.pd_queue.lock().min_rooms, Some(4));
        assert!(runtime.pd_queue.lock().may_claim_newcomer(3));
        assert!(!runtime.pd_queue.lock().may_claim_newcomer(4));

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

        // Lowers an entry without updating `min_rooms` so a full rescan would show up as `Some(1)`.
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

    #[test]
    fn forget_load_records_preserves_engine_stalled_while_retire_clears_it() {
        let runtime = WorkerRuntime::new("grpc://w:30002", WorkerStatus::Ready);
        runtime.note_load_record();
        runtime.note_engine_stall(true);
        assert!(runtime.pushes_load_records());
        assert!(runtime.engine_stalled());

        runtime.forget_load_records();
        assert!(!runtime.pushes_load_records());
        assert!(
            runtime.engine_stalled(),
            "forgetting load records on monitor stop must preserve engine_stalled"
        );

        runtime.note_load_record();
        assert!(runtime.retire_load_records(None));
        assert!(!runtime.pushes_load_records());
        assert!(
            !runtime.engine_stalled(),
            "retiring load records must clear engine_stalled"
        );
    }

    #[test]
    fn summary_bucket_classification_matches_published_routing_for_all_codes() {
        for code in 0..=u8::MAX {
            let expected = match classify_summary_bucket(code) {
                0 => PublishedRouting::Available,
                1 => PublishedRouting::Overloaded,
                2 | 3 => PublishedRouting::Unavailable,
                _ => PublishedRouting::Other,
            };
            assert_eq!(classify_published_state(code), expected, "code={code:#x}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn load_timeline_follows_paused_tokio_clock() {
        let runtime = WorkerRuntime::new("http://w1:8000", WorkerStatus::Ready);
        let t0 = time::Instant::now().into_std();
        runtime.enable_load_timeline();
        time::advance(Duration::from_secs(5)).await;
        let t1 = time::Instant::now().into_std();
        runtime.increment_load();
        assert_eq!(runtime.load_at_window(t0, t0), Some(0));
        assert_eq!(
            runtime.load_at_window(t0 + Duration::from_secs(2), t0 + Duration::from_secs(2)),
            Some(0)
        );
        assert_eq!(runtime.load_at_window(t1, t1), Some(1));
        assert_eq!(runtime.load_at_window(t0, t1), None);
    }
}
