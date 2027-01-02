//! Worker-owned per-pool overflow pressure tracking and binding-scoped target snapshots.

use std::{
    any::Any,
    ptr,
    sync::{
        atomic::{fence, AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Arc, Weak,
    },
};

use arc_swap::{ArcSwap, ArcSwapOption};
use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::{
    identity::basic::{BasicWorker, Worker},
    labels::spec_supports_local_overflow,
    load::state::{LoadCursor, LoadSnapshot},
    runtime::{
        encode_overflow_load_watch, overflow_load_watch_is_exact, OverflowRouting, WorkerRuntime,
    },
};

const MAX_TRACKED_WORKERS: usize = (1 << 16) - 1;
const LANE_BITS: u32 = 16;
const LANE_MASK: u64 = (1 << LANE_BITS) - 1;

const BIT_ALIVE: u8 = 1 << 0;
const BIT_NON_PRESSURED: u8 = 1 << 1;
const BIT_UNCERTAIN: u8 = 1 << 2;
/// Set only when a prefill worker is pressured solely by its raw overload flag (`load < threshold`),
/// so clearing raw overload via an admission verdict could flip it back to unsaturated.
const BIT_OVERLOAD_ONLY: u8 = 1 << 3;

const SEQ_IN_FLIGHT_BITS: u32 = 20;
const SEQ_IN_FLIGHT_MASK: u64 = (1u64 << SEQ_IN_FLIGHT_BITS) - 1;
const SEQ_EPOCH_STEP: u64 = 1u64 << SEQ_IN_FLIGHT_BITS;

/// `(kv_usage_permille, reported_load, position)` entry for an overflow-capable target.
pub type OverflowTarget = (u16, u32, u32);
type CutTargets = Box<[Box<[OverflowTarget]>]>;

const MAX_RETAINED_SNAPSHOTS: usize = 8;
const MAX_EXTRA_COVERAGE_INTERVALS: usize = 64;
/// Bounded per-view live-handle tracking cap (newest handles alongside `source`). Like
/// `MAX_RETAINED_SNAPSHOTS` and `MAX_EXTRA_COVERAGE_INTERVALS`, it keeps request-path coverage
/// updates and feedless retry discovery `O(1)`.
const MAX_COVERED_SOURCES: usize = 32;
const _: () = assert!(2 + MAX_RETAINED_SNAPSHOTS <= crate::runtime::MAX_WATCHER_THRESHOLDS);

/// Outcome of an O(1) pressure check on a [`PoolOverflowSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PressureStatus {
    /// Exact lock-free pressure verdict for this snapshot's load generation.
    Pressured(bool),
    /// Snapshot cannot answer in O(1); fall back to bounded scan.
    Fallback,
    /// Snapshot was evicted from the bounded retained ring; retry against a fresh generation.
    Retired,
}

/// Outcome of looking up a [`PoolOverflowSnapshot`] for a [`LoadSnapshot`] generation.
#[derive(Debug)]
pub enum SnapshotLookup {
    /// Snapshot pinned to the requested load generation.
    Matched(Arc<PoolOverflowSnapshot>),
    /// Requested load generation is older than the live retained window.
    Retired,
    /// Snapshot unavailable without blocking (e.g. build in progress).
    Unavailable,
}

#[cfg(test)]
std::thread_local! {
    static MASKED_READ_HOOK: std::cell::Cell<Option<fn()>> = const { std::cell::Cell::new(None) };
    static PUBLISH_SWAP_HOOK: std::cell::Cell<Option<fn()>> = const { std::cell::Cell::new(None) };
    static AFTER_RETAINED_STORE_HOOK: std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
    static BEFORE_RECORD_SOURCE_HOOK: std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
    static INTERVAL_SWAP_HOOK: std::cell::Cell<Option<fn()>> = const { std::cell::Cell::new(None) };
    static AFTER_INTERVAL_CAS_HOOK: std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
    static BEFORE_LOCKED_SKIP_CHECK_HOOK: std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
    static BEFORE_PAIR_SELECT_HOOK: std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
}

#[inline(always)]
fn masked_read_hook() {
    #[cfg(test)]
    if let Some(f) = MASKED_READ_HOOK.get() {
        f();
    }
}

#[inline(always)]
fn publish_swap_hook() {
    #[cfg(test)]
    if let Some(f) = PUBLISH_SWAP_HOOK.get() {
        f();
    }
}

#[inline(always)]
fn after_retained_store_hook() {
    #[cfg(test)]
    if let Some(f) = AFTER_RETAINED_STORE_HOOK.get() {
        f();
    }
}

#[inline(always)]
fn before_record_source_hook() {
    #[cfg(test)]
    if let Some(f) = BEFORE_RECORD_SOURCE_HOOK.get() {
        f();
    }
}

#[inline(always)]
fn interval_swap_hook() {
    #[cfg(test)]
    if let Some(f) = INTERVAL_SWAP_HOOK.get() {
        f();
    }
}

#[inline(always)]
fn after_interval_cas_hook() {
    #[cfg(test)]
    if let Some(f) = AFTER_INTERVAL_CAS_HOOK.get() {
        f();
    }
}

#[inline(always)]
fn before_locked_skip_check_hook() {
    #[cfg(test)]
    if let Some(f) = BEFORE_LOCKED_SKIP_CHECK_HOOK.get() {
        f();
    }
}

#[inline(always)]
fn before_pair_select_hook() {
    #[cfg(test)]
    if let Some(f) = BEFORE_PAIR_SELECT_HOOK.get() {
        f();
    }
}

/// Sorted disjoint `intervals` with `from..=to` merged in, or `None` when the list is full and
/// the new interval touches none of them.
fn with_interval(intervals: &[(u64, u64)], from: u64, to: u64) -> Option<Vec<(u64, u64)>> {
    let start = intervals.partition_point(|&(_, end)| end.saturating_add(1) < from);
    let end = intervals.partition_point(|&(start, _)| start <= to.saturating_add(1));
    let touched = &intervals[start..end];
    if touched.is_empty() && intervals.len() >= MAX_EXTRA_COVERAGE_INTERVALS {
        return None;
    }
    let from = touched.first().map_or(from, |first| first.0.min(from));
    let to = touched.last().map_or(to, |last| last.1.max(to));
    Some([&intervals[..start], &[(from, to)], &intervals[end..]].concat())
}

// Per-generation pin word layout: `[seq: 32 | transitioning: 12 | active_pins: 20]`.
const PIN_COUNT_MASK: u64 = (1u64 << 20) - 1;
const PIN_TRANSITION_SHIFT: u32 = 20;
const PIN_TRANSITION_MASK: u64 = ((1u64 << 12) - 1) << PIN_TRANSITION_SHIFT;
const PIN_TRANSITION_STEP: u64 = 1u64 << PIN_TRANSITION_SHIFT;
const PIN_SEQ_STEP: u64 = 1u64 << 32;

/// Strong [`LoadSnapshot`] reference held internally for feedless retry discovery, counted in
/// the generation's own lock-free pin word so retention checks see only external owners.
#[derive(Debug)]
struct RetainedLoad {
    loads: Option<Arc<LoadSnapshot>>,
    pins: Arc<AtomicU64>,
}

impl RetainedLoad {
    fn new(loads: &Arc<LoadSnapshot>) -> Self {
        let pins = loads.pin_counter();
        pins.fetch_add(PIN_SEQ_STEP + PIN_TRANSITION_STEP, Ordering::SeqCst);
        let cloned = Arc::clone(loads);
        pins.fetch_sub(PIN_TRANSITION_STEP - 1, Ordering::SeqCst);
        Self {
            loads: Some(cloned),
            pins,
        }
    }

    fn from_weak(weak: &Weak<LoadSnapshot>, pins: Option<&Arc<AtomicU64>>) -> Option<Self> {
        if let Some(pins) = pins {
            pins.fetch_add(PIN_SEQ_STEP + PIN_TRANSITION_STEP, Ordering::SeqCst);
            return match weak.upgrade() {
                Some(loads) => {
                    pins.fetch_sub(PIN_TRANSITION_STEP - 1, Ordering::SeqCst);
                    Some(Self {
                        loads: Some(loads),
                        pins: Arc::clone(pins),
                    })
                }
                None => {
                    pins.fetch_sub(PIN_TRANSITION_STEP, Ordering::SeqCst);
                    None
                }
            };
        }
        let loads = weak.upgrade()?;
        let counter = loads.pin_counter();
        counter.fetch_add(PIN_SEQ_STEP + 1, Ordering::SeqCst);
        Some(Self {
            loads: Some(loads),
            pins: counter,
        })
    }

    #[inline]
    fn as_arc(&self) -> Option<&Arc<LoadSnapshot>> {
        self.loads.as_ref()
    }

    #[inline]
    fn has_external_owner(&self) -> bool {
        self.as_arc()
            .is_some_and(|loads| has_external_owner_counts(|| Arc::strong_count(loads), &self.pins))
    }
}

impl Drop for RetainedLoad {
    fn drop(&mut self) {
        let Some(loads) = self.loads.take() else {
            return;
        };
        self.pins
            .fetch_add(PIN_SEQ_STEP + PIN_TRANSITION_STEP, Ordering::SeqCst);
        // `into_inner` returns the last reference, so storage frees after the transition ends.
        let last = Arc::into_inner(loads);
        self.pins
            .fetch_sub(PIN_TRANSITION_STEP + 1, Ordering::SeqCst);
        drop(last);
    }
}

#[inline]
fn has_external_owner_counts(strong: impl Fn() -> usize, pins: &AtomicU64) -> bool {
    loop {
        let w1 = pins.load(Ordering::SeqCst);
        let s = strong();
        if s == 0 {
            return false;
        }
        fence(Ordering::SeqCst);
        let w2 = pins.load(Ordering::SeqCst);
        if w1 == w2 && (w1 & PIN_TRANSITION_MASK) == 0 {
            return s > (w1 & PIN_COUNT_MASK) as usize;
        }
        std::hint::spin_loop();
    }
}

#[derive(Clone, Debug)]
struct TrackedSource {
    weak: Weak<LoadSnapshot>,
    pins: Option<Arc<AtomicU64>>,
}

impl TrackedSource {
    #[inline]
    fn new(loads: &Arc<LoadSnapshot>, allocate_counter: bool) -> Self {
        let pins = if allocate_counter {
            Some(loads.pin_counter())
        } else {
            loads.existing_pin_counter()
        };
        Self {
            weak: Arc::downgrade(loads),
            pins,
        }
    }

    #[inline]
    fn ptr_eq_arc(&self, loads: &Arc<LoadSnapshot>) -> bool {
        ptr::eq(self.weak.as_ptr(), Arc::as_ptr(loads))
    }

    #[inline]
    fn ptr_eq(&self, other: &Self) -> bool {
        self.weak.ptr_eq(&other.weak)
    }

    #[inline]
    fn has_external_owner(&self) -> bool {
        match self.pins.as_deref() {
            Some(pins) => has_external_owner_counts(|| self.weak.strong_count(), pins),
            None => self.weak.strong_count() > 0,
        }
    }

    fn upgrade_retained(&self) -> Option<RetainedLoad> {
        RetainedLoad::from_weak(&self.weak, self.pins.as_ref())
    }
}

/// Descending-by-sequence live `sources` bounded to the newest `MAX_COVERED_SOURCES` handles,
/// returning `None` when `MAX_COVERED_SOURCES` newer live handles are already tracked.
fn with_source(
    sources: &[(u64, TrackedSource)],
    seq: u64,
    added: &TrackedSource,
) -> Option<Vec<(u64, TrackedSource)>> {
    let mut live: Vec<(u64, TrackedSource)> = sources
        .iter()
        .filter(|(_, src)| src.has_external_owner() && !src.ptr_eq(added))
        .cloned()
        .collect();
    let pos = live.partition_point(|&(s, _)| s > seq);
    if live.len() >= MAX_COVERED_SOURCES {
        if pos >= MAX_COVERED_SOURCES {
            return None;
        }
        live.truncate(MAX_COVERED_SOURCES - 1);
    }
    live.insert(pos, (seq, added.clone()));
    Some(live)
}

#[inline]
fn extra_intervals_contain(intervals: &[(u64, u64)], seq: u64) -> bool {
    let after = intervals.partition_point(|&(start, _)| start <= seq);
    after > 0 && seq <= intervals[after - 1].1
}

#[derive(Debug)]
struct SnapshotCoverage {
    extra_intervals: Vec<(u64, u64)>,
    sources: Vec<(u64, TrackedSource)>,
    /// Primary-interval retry handle captured once disjoint extra intervals start.
    primary_source: Option<Arc<RetainedLoad>>,
}

enum SkipUnrelated {
    Covered,
    UnchangedFull,
    Changed,
}

enum FastLookup {
    Done(SnapshotLookup),
    UnchangedFull(Arc<PoolOverflowSnapshot>),
    NeedBuild,
}

/// Side-specific rule governing pool pressure detection and overflow target eligibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverflowSideRule {
    Prefill {
        load_threshold: u32,
        target_ceiling_permille: u16,
    },
    Decode {
        surge_kv_threshold_permille: u16,
        target_ceiling_permille: u16,
    },
    TargetsOnly {
        target_ceiling_permille: u16,
    },
}

impl OverflowSideRule {
    #[inline]
    const fn target_ceiling_permille(self) -> u16 {
        match self {
            Self::Prefill {
                target_ceiling_permille,
                ..
            }
            | Self::Decode {
                target_ceiling_permille,
                ..
            }
            | Self::TargetsOnly {
                target_ceiling_permille,
            } => target_ceiling_permille,
        }
    }

    #[inline]
    const fn worker_param(self, (kv, running, queued): (u16, u32, u32)) -> u32 {
        match self {
            Self::Prefill { load_threshold, .. } => {
                if running.saturating_add(queued) >= load_threshold {
                    0
                } else {
                    load_threshold - queued
                }
            }
            Self::Decode {
                surge_kv_threshold_permille,
                ..
            } => {
                if kv < surge_kv_threshold_permille {
                    1
                } else {
                    0
                }
            }
            Self::TargetsOnly { .. } => 0,
        }
    }
}

/// O(1) summary of admission verdicts covering the prefill pool for this request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefillVerdicts {
    /// No admission verdicts apply to prefill workers.
    #[default]
    None,
    /// Every staffed prefill worker currently has admission room (`Some(false)` clears raw overload).
    AllHaveRoom,
    /// Zero staffed prefill workers currently have admission room (`Some(true)` forces overload).
    AllOverloaded,
    /// Mixed per-worker or per-request admission verdicts; consult effective rows if needed.
    Mixed,
}

/// Scope within a pool matching a request's allowed worker positions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverflowScope {
    All,
    Cut(usize),
    Empty,
    Custom,
}

#[derive(Debug)]
enum UrlPositions {
    One(u32),
    Many(Vec<u32>),
}

impl UrlPositions {
    fn push(&mut self, pos: u32) {
        match self {
            Self::One(first) => {
                let first = *first;
                *self = Self::Many(vec![first, pos]);
            }
            Self::Many(list) => list.push(pos),
        }
    }

    fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(pos) => std::slice::from_ref(pos),
            Self::Many(list) => list,
        }
    }
}

#[derive(Debug)]
struct CutTopology {
    cut_offsets: Box<[u32]>,
    cut_indices: Box<[u32]>,
    cut_bits: Box<[Box<[u64]>]>,
}

impl CutTopology {
    fn new(worker_count: usize, cut_places: &[&[u32]]) -> Self {
        let mut counts = vec![0u32; worker_count];
        for places in cut_places {
            for &pos in *places {
                if let Some(slot) = counts.get_mut(pos as usize) {
                    *slot = slot.saturating_add(1);
                }
            }
        }
        let mut cut_offsets = Vec::with_capacity(worker_count + 1);
        let mut total = 0u32;
        for &count in &counts {
            cut_offsets.push(total);
            total = total.saturating_add(count);
        }
        cut_offsets.push(total);
        let mut cut_indices = vec![0u32; total as usize];
        let mut write_at = cut_offsets[..worker_count].to_vec();
        let words_len = worker_count.div_ceil(64);
        let mut cut_bits = Vec::with_capacity(cut_places.len());
        for (cut_idx, places) in cut_places.iter().enumerate() {
            let scope_idx = (cut_idx + 1) as u32;
            let mut words = vec![0u64; words_len];
            for &pos in *places {
                let idx = pos as usize;
                if let Some(cursor) = write_at.get_mut(idx) {
                    cut_indices[*cursor as usize] = scope_idx;
                    *cursor += 1;
                }
                if let Some(word) = words.get_mut(idx / 64) {
                    *word |= 1u64 << (idx % 64);
                }
            }
            cut_bits.push(words.into_boxed_slice());
        }
        Self {
            cut_offsets: cut_offsets.into_boxed_slice(),
            cut_indices: cut_indices.into_boxed_slice(),
            cut_bits: cut_bits.into_boxed_slice(),
        }
    }

    #[inline]
    fn num_cuts(&self) -> usize {
        self.cut_bits.len()
    }

    #[inline]
    fn cut_contains(&self, cut: usize, pos: u32) -> bool {
        let idx = pos as usize;
        self.cut_bits
            .get(cut)
            .and_then(|words| words.get(idx / 64))
            .is_some_and(|&word| (word >> (idx % 64)) & 1 != 0)
    }

    #[inline]
    fn scopes_for(&self, idx: usize) -> &[u32] {
        let start = self.cut_offsets[idx] as usize;
        let end = self.cut_offsets[idx + 1] as usize;
        &self.cut_indices[start..end]
    }
}

#[derive(Debug, Default)]
struct MembershipFlags {
    in_flight_mutations: AtomicUsize,
    pending_init: AtomicUsize,
    invalidated: AtomicBool,
}

#[inline]
const fn pack_bits(bits: u8) -> u64 {
    let mut packed = 0u64;
    if bits & BIT_ALIVE != 0 {
        packed |= 1u64;
    }
    if bits & BIT_NON_PRESSURED != 0 {
        packed |= 1u64 << LANE_BITS;
    }
    if bits & BIT_UNCERTAIN != 0 {
        packed |= 1u64 << (LANE_BITS * 2);
    }
    if bits & BIT_OVERLOAD_ONLY != 0 {
        packed |= 1u64 << (LANE_BITS * 3);
    }
    packed
}

#[inline]
fn basic_non_superseded(worker: &Arc<dyn Worker>) -> Option<&BasicWorker> {
    let object: &dyn Any = &**worker;
    object
        .downcast_ref::<BasicWorker>()
        .filter(|b| !b.superseded.load(Ordering::Acquire))
}

fn update_sorted_targets(
    list: &mut Vec<OverflowTarget>,
    old: Option<OverflowTarget>,
    new: Option<OverflowTarget>,
) {
    if old == new {
        return;
    }
    if let Some(old_entry) = old {
        if let Ok(pos) = list.binary_search(&old_entry) {
            list.remove(pos);
        }
    }
    if let Some(new_entry) = new {
        let pos = list.binary_search(&new_entry).unwrap_or_else(|i| i);
        list.insert(pos, new_entry);
    }
}

/// Pool-sized rankings, loads, and live pressure counters shared across disjoint coverage views.
#[derive(Debug)]
struct PoolSnapshotState {
    rule: OverflowSideRule,
    pressure_enabled: bool,
    flags: Arc<MembershipFlags>,
    topology: Arc<CutTopology>,
    all_targets: Box<[OverflowTarget]>,
    cut_targets: CutTargets,
    /// Per-worker `(kv_usage_permille, running, queued)` captured from this `LoadSnapshot`.
    worker_loads: Box<[(u16, u32, u32)]>,
    /// Prefill: effective in-flight saturation threshold (`0` when reported load already meets it).
    /// Decode: `1` when reported KV usage is strictly below `surge_kv_threshold_permille`.
    worker_param: Box<[u32]>,
    worker_lock: Box<[Mutex<u8>]>,
    worker_bits: Box<[AtomicU8]>,
    /// Seqlock versioning `worker_bits` and `scopes` together for consistent masked reads.
    state_seq: AtomicU64,
    /// Scope `0` is the whole pool; `1 + c` is cut `c`. Four 16-bit lanes:
    /// `[overload_only | uncertain | non_pressured | alive]`.
    scopes: Box<[AtomicU64]>,
    #[cfg(test)]
    refresh_count: AtomicUsize,
}

impl PoolSnapshotState {
    #[inline]
    fn compute_bits(&self, idx: usize, routing: OverflowRouting, load: usize) -> u8 {
        match routing {
            OverflowRouting::Unroutable => 0,
            OverflowRouting::Uncertain => BIT_UNCERTAIN,
            OverflowRouting::Overloaded => match self.rule {
                OverflowSideRule::Prefill { .. } => {
                    if load < self.worker_param[idx] as usize {
                        BIT_ALIVE | BIT_OVERLOAD_ONLY
                    } else {
                        BIT_ALIVE
                    }
                }
                OverflowSideRule::Decode { .. } => {
                    if self.worker_param[idx] != 0 {
                        BIT_ALIVE | BIT_NON_PRESSURED
                    } else {
                        BIT_ALIVE
                    }
                }
                OverflowSideRule::TargetsOnly { .. } => BIT_UNCERTAIN,
            },
            OverflowRouting::Available => match self.rule {
                OverflowSideRule::Prefill { .. } => {
                    if load < self.worker_param[idx] as usize {
                        BIT_ALIVE | BIT_NON_PRESSURED
                    } else {
                        BIT_ALIVE
                    }
                }
                OverflowSideRule::Decode { .. } => {
                    if self.worker_param[idx] != 0 {
                        BIT_ALIVE | BIT_NON_PRESSURED
                    } else {
                        BIT_ALIVE
                    }
                }
                OverflowSideRule::TargetsOnly { .. } => BIT_UNCERTAIN,
            },
        }
    }

    fn refresh_worker(&self, idx: usize, rt: &WorkerRuntime) {
        if !self.pressure_enabled {
            return;
        }
        #[cfg(test)]
        self.refresh_count.fetch_add(1, Ordering::Relaxed);
        let Some(lock) = self.worker_lock.get(idx) else {
            return;
        };
        let mut prev = lock.lock();
        let routing = rt.published_overflow_routing();
        let load = rt.load();
        let next = self.compute_bits(idx, routing, load);
        let old = *prev;
        if old == next {
            return;
        }
        let delta = pack_bits(next).wrapping_sub(pack_bits(old));
        *prev = next;
        self.state_seq
            .fetch_add(SEQ_EPOCH_STEP + 1, Ordering::AcqRel);
        self.worker_bits[idx].store(next, Ordering::Release);
        if delta != 0 {
            self.scopes[0].fetch_add(delta, Ordering::AcqRel);
            for &scope_idx in self.topology.scopes_for(idx) {
                self.scopes[scope_idx as usize].fetch_add(delta, Ordering::AcqRel);
            }
        }
        self.state_seq.fetch_sub(1, Ordering::Release);
    }
}

/// Coherent overflow pressure counts and sorted target lists pinned to one [`LoadSnapshot`]
/// generation.
#[derive(Debug)]
pub struct PoolOverflowSnapshot {
    source: Option<TrackedSource>,
    source_stream: u64,
    source_sequence: u64,
    /// Highest sequence contiguous with `source_sequence` having zero load changes for this pool.
    verified_sequence: AtomicU64,
    /// Highest sequence covered across primary and disjoint extra intervals on `source_stream`.
    latest_sequence: AtomicU64,
    /// Fast guard avoiding primary-range merges once coalesced disjoint intervals exist.
    has_extra_intervals: AtomicBool,
    /// Sorted disjoint intervals and newest bounded live handles, replaced atomically.
    coverage: ArcSwap<SnapshotCoverage>,
    /// Newest covered load generation pinned internally in feedless mode so retries survive
    /// source-list truncation; stays `None` once a host load feed is attached.
    latest_source: ArcSwapOption<RetainedLoad>,
    /// Shared flag from `PoolOverflowInner`: when `true`, skips internal feedless-retry pins.
    has_load_feed: Arc<AtomicBool>,
    state: Arc<PoolSnapshotState>,
    /// Set before detaching from the bounded retained set so held handles never read stale state.
    retired: AtomicBool,
}

impl PoolOverflowSnapshot {
    #[inline]
    fn pin_retry_loads(&self) -> bool {
        !self.has_load_feed.load(Ordering::Acquire)
    }

    fn clear_retry_pins(&self) {
        self.latest_source.store(None);
        let mut current = self.coverage.load();
        while current.primary_source.is_some() {
            let next = Arc::new(SnapshotCoverage {
                extra_intervals: current.extra_intervals.clone(),
                sources: current.sources.clone(),
                primary_source: None,
            });
            let held = self.coverage.compare_and_swap(&current, next);
            if Arc::ptr_eq(&current, &held) {
                return;
            }
            current = held;
        }
    }

    #[inline]
    fn covers_handle(&self, loads: &Arc<LoadSnapshot>) -> bool {
        if self
            .source
            .as_ref()
            .is_some_and(|src| src.ptr_eq_arc(loads))
        {
            return true;
        }
        let (stream, seq) = loads.stream_sequence();
        if stream == 0 || self.source_stream != stream {
            return false;
        }
        if (seq >= self.source_sequence && seq <= self.verified_sequence.load(Ordering::Acquire))
            || seq == self.latest_sequence()
        {
            return true;
        }
        let coverage = self.coverage.load();
        coverage
            .sources
            .iter()
            .any(|(_, src)| src.ptr_eq_arc(loads))
            || extra_intervals_contain(&coverage.extra_intervals, seq)
    }

    #[cfg(test)]
    #[inline]
    fn covers(&self, loads: Option<&Arc<LoadSnapshot>>) -> bool {
        match (&self.source, loads) {
            (None, None) => true,
            (Some(_), Some(loads)) => self.covers_handle(loads),
            _ => false,
        }
    }

    #[inline]
    fn match_covered(&self, loads: &Arc<LoadSnapshot>) -> bool {
        let Some(src) = self.source.as_ref() else {
            return false;
        };
        if src.ptr_eq_arc(loads) {
            return true;
        }
        let (stream, seq) = loads.stream_sequence();
        if stream == 0 || self.source_stream != stream {
            return false;
        }
        if (seq >= self.source_sequence && seq <= self.verified_sequence.load(Ordering::Acquire))
            || seq == self.latest_sequence()
        {
            self.ensure_covered_source(loads);
            return true;
        }
        let coverage = self.coverage.load();
        if coverage
            .sources
            .iter()
            .any(|(_, src)| src.ptr_eq_arc(loads))
        {
            return true;
        }
        if !extra_intervals_contain(&coverage.extra_intervals, seq) {
            return false;
        }
        self.ensure_covered_source(loads);
        true
    }

    #[inline]
    fn latest_sequence(&self) -> u64 {
        self.latest_sequence.load(Ordering::Acquire)
    }

    #[inline]
    fn ensure_covered_source(&self, loads: &Arc<LoadSnapshot>) {
        let coverage = self.coverage.load();
        if coverage
            .sources
            .iter()
            .any(|(_, src)| src.ptr_eq_arc(loads))
        {
            return;
        }
        let seq = loads.stream_sequence().1;
        if coverage.sources.len() >= MAX_COVERED_SOURCES
            && coverage
                .sources
                .last()
                .is_some_and(|&(min_seq, _)| seq <= min_seq)
            && coverage
                .sources
                .iter()
                .all(|(_, src)| src.has_external_owner())
        {
            return;
        }
        self.try_record_covered_source(loads);
    }

    fn update_latest_source(&self, loads: &Arc<LoadSnapshot>) {
        if !self.pin_retry_loads() {
            return;
        }
        let seq = loads.stream_sequence().1;
        let mut cur = self.latest_source.load();
        loop {
            if cur
                .as_deref()
                .and_then(RetainedLoad::as_arc)
                .is_some_and(|held| held.stream_sequence().1 >= seq)
            {
                return;
            }
            let next = Some(Arc::new(RetainedLoad::new(loads)));
            let prev = self.latest_source.compare_and_swap(&cur, next);
            if cur.as_deref().map(ptr::from_ref) == prev.as_deref().map(ptr::from_ref) {
                return;
            }
            cur = prev;
        }
    }

    #[cold]
    #[inline(never)]
    fn try_record_covered_source(&self, loads: &Arc<LoadSnapshot>) {
        before_record_source_hook();
        let seq = loads.stream_sequence().1;
        let added = TrackedSource::new(loads, self.pin_retry_loads());
        let mut current = self.coverage.load();
        loop {
            if current.sources.iter().any(|(_, src)| src.ptr_eq(&added)) {
                return;
            }
            let Some(sources) = with_source(&current.sources, seq, &added) else {
                return;
            };
            let next = Arc::new(SnapshotCoverage {
                extra_intervals: current.extra_intervals.clone(),
                sources,
                primary_source: current.primary_source.clone(),
            });
            let held = self.coverage.compare_and_swap(&current, next);
            if Arc::ptr_eq(&current, &held) {
                return;
            }
            current = held;
        }
    }

    /// Publishes verified coverage for `from..=to` (where `from` is already covered), updating
    /// bounded live handles in-place; returns `false` only when `extra_intervals` is full.
    fn extend_coverage(&self, from: u64, to: u64, loads: &Arc<LoadSnapshot>) -> bool {
        if !self.has_extra_intervals.load(Ordering::Acquire)
            && from <= self.verified_sequence.load(Ordering::Acquire)
        {
            // Publish verified bounds before recording `loads` so readers never observe a tracked
            // handle whose primary interval is not yet visible.
            self.verified_sequence.fetch_max(to, Ordering::AcqRel);
            self.latest_sequence.fetch_max(to, Ordering::AcqRel);
            self.update_latest_source(loads);
            self.ensure_covered_source(loads);
            return true;
        }
        self.record_extra_interval(from, to, loads)
    }

    #[cold]
    #[inline(never)]
    fn record_extra_interval(&self, from: u64, to: u64, loads: &Arc<LoadSnapshot>) -> bool {
        let seq = loads.stream_sequence().1;
        let pin = self.pin_retry_loads();
        let added = TrackedSource::new(loads, pin);
        let mut current = self.coverage.load();
        loop {
            let Some(extra_intervals) = with_interval(&current.extra_intervals, from, to) else {
                return false;
            };
            let sources = with_source(&current.sources, seq, &added)
                .unwrap_or_else(|| current.sources.clone());
            let primary_source = if pin {
                current
                    .primary_source
                    .clone()
                    .or_else(|| self.latest_source.load_full())
            } else {
                None
            };
            interval_swap_hook();
            let next = Arc::new(SnapshotCoverage {
                extra_intervals,
                sources,
                primary_source,
            });
            let held = self.coverage.compare_and_swap(&current, next);
            if Arc::ptr_eq(&current, &held) {
                break;
            }
            current = held;
        }
        after_interval_cas_hook();
        self.has_extra_intervals.store(true, Ordering::Release);
        // Raised last: `match_covered` answers for this sequence without reading `coverage`.
        self.latest_sequence.fetch_max(to, Ordering::AcqRel);
        self.update_latest_source(loads);
        true
    }

    fn has_verified_span(&self) -> bool {
        if self.source_stream == 0 {
            return false;
        }
        if self.verified_sequence.load(Ordering::Acquire) > self.source_sequence {
            return true;
        }
        !self.coverage.load().extra_intervals.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn lock_worker_for_test(&self, idx: usize) -> impl Drop + '_ {
        self.state.worker_lock[idx].lock()
    }

    #[cfg(test)]
    fn refresh_count(&self) -> usize {
        self.state.refresh_count.load(Ordering::Relaxed)
    }

    /// Sorted overflow-capable targets for `scope` plus whether the slice already matches `scope`
    /// exactly (`false` for [`OverflowScope::Custom`], where the full ranked list is returned).
    #[inline]
    pub fn targets_for(&self, scope: OverflowScope) -> (&[OverflowTarget], bool) {
        match scope {
            OverflowScope::All => (&self.state.all_targets, true),
            OverflowScope::Cut(cut) => (
                self.state.cut_targets.get(cut).map_or(&[][..], |v| &v[..]),
                true,
            ),
            OverflowScope::Empty => (&[], true),
            OverflowScope::Custom => (&self.state.all_targets, false),
        }
    }

    /// Lock-free O(1) pressure status for `scope` at this snapshot's load generation,
    /// distinguishing retirement from live bounded fallback.
    pub fn pressure_status(
        &self,
        scope: OverflowScope,
        stalled: &[u32],
        held: &[u32],
        verdicts: PrefillVerdicts,
    ) -> PressureStatus {
        let state = &self.state;
        if !state.pressure_enabled {
            return PressureStatus::Fallback;
        }
        if self.retired.load(Ordering::Acquire) {
            return PressureStatus::Retired;
        }
        if state.flags.invalidated.load(Ordering::Acquire)
            || state.flags.pending_init.load(Ordering::Acquire) != 0
            || state.flags.in_flight_mutations.load(Ordering::Acquire) != 0
        {
            return PressureStatus::Fallback;
        }
        let scope_idx = match scope {
            OverflowScope::All => 0,
            OverflowScope::Cut(cut) => cut + 1,
            OverflowScope::Empty => return PressureStatus::Pressured(false),
            OverflowScope::Custom => return PressureStatus::Fallback,
        };
        let has_masks = !stalled.is_empty() || !held.is_empty();
        let seq_before = if has_masks {
            let seq = state.state_seq.load(Ordering::Acquire);
            if seq & SEQ_IN_FLIGHT_MASK != 0 {
                return PressureStatus::Fallback;
            }
            seq
        } else {
            0
        };
        let Some(scope_word) = state.scopes.get(scope_idx) else {
            return PressureStatus::Fallback;
        };
        let word = scope_word.load(Ordering::Acquire);
        let mut alive = (word & LANE_MASK) as u32;
        let mut non_pressured = ((word >> LANE_BITS) & LANE_MASK) as u32;
        let uncertain = ((word >> (LANE_BITS * 2)) & LANE_MASK) as u32;
        let mut overload_only = ((word >> (LANE_BITS * 3)) & LANE_MASK) as u32;
        if uncertain != 0 {
            return PressureStatus::Fallback;
        }
        if has_masks {
            masked_read_hook();
            let cut = match scope {
                OverflowScope::Cut(c) => Some(c),
                _ => None,
            };
            let n = state.worker_bits.len();
            let ok = for_each_unique_sorted(stalled, held, |pos| {
                let idx = pos as usize;
                if idx >= n || cut.is_some_and(|c| !state.topology.cut_contains(c, pos)) {
                    return true;
                }
                let bits = state.worker_bits[idx].load(Ordering::Acquire);
                if bits & BIT_UNCERTAIN != 0 {
                    return false;
                }
                if bits & BIT_ALIVE != 0 {
                    alive = alive.saturating_sub(1);
                }
                if bits & BIT_NON_PRESSURED != 0 {
                    non_pressured = non_pressured.saturating_sub(1);
                }
                if bits & BIT_OVERLOAD_ONLY != 0 {
                    overload_only = overload_only.saturating_sub(1);
                }
                true
            });
            fence(Ordering::Acquire);
            if !ok || state.state_seq.load(Ordering::Relaxed) != seq_before {
                return PressureStatus::Fallback;
            }
        }
        if self.retired.load(Ordering::Acquire) {
            return PressureStatus::Retired;
        }
        if alive == 0 {
            return PressureStatus::Pressured(false);
        }
        let raw_pressured = non_pressured == 0;
        if !matches!(state.rule, OverflowSideRule::Prefill { .. }) {
            return PressureStatus::Pressured(raw_pressured);
        }
        let load_pressured = raw_pressured && overload_only == 0;
        match verdicts {
            PrefillVerdicts::None => PressureStatus::Pressured(raw_pressured),
            PrefillVerdicts::AllOverloaded => PressureStatus::Pressured(true),
            PrefillVerdicts::AllHaveRoom => PressureStatus::Pressured(load_pressured),
            PrefillVerdicts::Mixed => {
                if load_pressured {
                    PressureStatus::Pressured(true)
                } else {
                    PressureStatus::Fallback
                }
            }
        }
    }

    /// Lock-free O(1) pressure verdict for `scope` at this snapshot's load generation, or `None`
    /// when retired or a live bounded check is required.
    pub fn is_pressured(
        &self,
        scope: OverflowScope,
        stalled: &[u32],
        held: &[u32],
        verdicts: PrefillVerdicts,
    ) -> Option<bool> {
        match self.pressure_status(scope, stalled, held, verdicts) {
            PressureStatus::Pressured(v) => Some(v),
            PressureStatus::Fallback | PressureStatus::Retired => None,
        }
    }
}

/// Policy-independent pool membership, URL map, and attached routing watchers built once during
/// worker-list publication so request-path placement never builds a URL table or locks runtime
/// summary lists.
#[derive(Debug)]
pub struct PoolOverflowRoster {
    workers: Box<[Weak<dyn Worker>]>,
    runtimes: Box<[Arc<WorkerRuntime>]>,
    local_overflow: Box<[bool]>,
    by_url: FxHashMap<Arc<str>, UrlPositions>,
    flags: Arc<MembershipFlags>,
    has_listeners: AtomicBool,
    listeners_lock: Mutex<()>,
    listeners: ArcSwap<Vec<Weak<PoolOverflowInner>>>,
    /// Per-worker bitmap of deferred attaches waiting for an off-path listener refresh.
    has_deferred_refreshes: AtomicBool,
    deferred_refresh_bits: Box<[AtomicU64]>,
}

impl PoolOverflowRoster {
    /// Build a roster and attach routing watchers once at worker-list publication time.
    #[must_use]
    pub fn from_workers(workers: &[Arc<dyn Worker>]) -> Option<Arc<Self>> {
        if workers.is_empty() {
            return None;
        }
        let local_overflow: Box<[bool]> = workers
            .iter()
            .map(|w| spec_supports_local_overflow(&w.metadata().spec))
            .collect();
        let runtimes: Box<[Arc<WorkerRuntime>]> = if workers.len() <= MAX_TRACKED_WORKERS {
            workers
                .iter()
                .map(|w| basic_non_superseded(w).map(|b| b.runtime.load_full()))
                .collect::<Option<Vec<_>>>()
                .map_or_else(Box::default, Vec::into_boxed_slice)
        } else {
            Box::default()
        };
        let mut by_url: FxHashMap<Arc<str>, UrlPositions> =
            FxHashMap::with_capacity_and_hasher(workers.len(), Default::default());
        let mut weak_workers = Vec::with_capacity(workers.len());
        for (idx, worker) in workers.iter().enumerate() {
            weak_workers.push(Arc::downgrade(worker));
            let url: Arc<str> = Arc::from(worker.url());
            by_url
                .entry(url)
                .and_modify(|entry| entry.push(idx as u32))
                .or_insert(UrlPositions::One(idx as u32));
        }
        let deferred_words = runtimes.len().div_ceil(64);
        let roster = Arc::new(Self {
            workers: weak_workers.into_boxed_slice(),
            runtimes,
            local_overflow,
            by_url,
            flags: Arc::new(MembershipFlags::default()),
            has_listeners: AtomicBool::new(false),
            listeners_lock: Mutex::new(()),
            listeners: ArcSwap::from_pointee(Vec::new()),
            has_deferred_refreshes: AtomicBool::new(false),
            deferred_refresh_bits: (0..deferred_words).map(|_| AtomicU64::new(0)).collect(),
        });
        if !roster.runtimes.is_empty() {
            for (idx, rt) in roster.runtimes.iter().enumerate() {
                rt.attach_overflow_routing(&roster, idx as u32);
            }
            if !workers.iter().all(|w| basic_non_superseded(w).is_some()) {
                roster.invalidate();
            }
        }
        Some(roster)
    }

    /// Number of workers covered by this roster.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.workers.len()
    }

    /// Whether this roster covers zero workers.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.workers.is_empty()
    }

    /// Whether this roster matches the exact worker handles of `workers`.
    #[inline]
    #[must_use]
    pub fn covers(&self, workers: &[Arc<dyn Worker>]) -> bool {
        self.workers.len() == workers.len()
            && self.workers.iter().zip(workers.iter()).all(|(w, live)| {
                w.strong_count() > 0 && ptr::addr_eq(w.as_ptr(), Arc::as_ptr(live))
            })
    }

    #[inline]
    pub(crate) fn has_listeners(&self) -> bool {
        self.has_listeners.load(Ordering::Acquire)
    }

    fn attach_listener(&self, inner: &Arc<PoolOverflowInner>) {
        let _guard = self.listeners_lock.lock();
        let current = self.listeners.load();
        let mut next: Vec<Weak<PoolOverflowInner>> = current
            .iter()
            .filter(|w| w.strong_count() > 0)
            .cloned()
            .collect();
        next.push(Arc::downgrade(inner));
        self.listeners.store(Arc::new(next));
        self.has_listeners.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
    }

    pub(crate) fn on_worker_routing_changed(&self, idx: usize, rt: &WorkerRuntime) {
        if !self.has_listeners.load(Ordering::Acquire) {
            return;
        }
        let listeners = self.listeners.load();
        for weak in listeners.iter() {
            if let Some(inner) = weak.upgrade() {
                inner.on_worker_routing_changed(idx, rt);
            }
        }
    }

    #[inline]
    pub(crate) fn add_pending_init(&self) {
        self.flags.pending_init.fetch_add(1, Ordering::Relaxed);
    }

    /// Finish a deferred attach for worker `idx`. Runs under the registry's publication guard, so
    /// any listener refresh is queued by position for off-path draining.
    pub(crate) fn finish_attach(&self, idx: usize) {
        fence(Ordering::SeqCst);
        if self.has_listeners.load(Ordering::Acquire) {
            if let Some(word) = self.deferred_refresh_bits.get(idx / 64) {
                let bit = 1u64 << (idx % 64);
                if word.fetch_or(bit, Ordering::SeqCst) & bit == 0 {
                    self.has_deferred_refreshes.store(true, Ordering::SeqCst);
                    return;
                }
            }
        }
        self.flags.pending_init.fetch_sub(1, Ordering::Release);
    }

    #[inline]
    fn run_deferred_refreshes(&self) {
        if self.has_deferred_refreshes.load(Ordering::Acquire) {
            self.run_deferred_refreshes_slow();
        }
    }

    #[cold]
    #[inline(never)]
    fn run_deferred_refreshes_slow(&self) {
        loop {
            if !self.has_deferred_refreshes.swap(false, Ordering::SeqCst) {
                return;
            }
            let mut completed = 0usize;
            for (word_idx, word) in self.deferred_refresh_bits.iter().enumerate() {
                let mut bits = word.swap(0, Ordering::SeqCst);
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let idx = word_idx * 64 + bit;
                    if let Some(rt) = self.runtimes.get(idx) {
                        self.on_worker_routing_changed(idx, rt);
                    }
                    completed += 1;
                }
            }
            if completed != 0 {
                self.flags
                    .pending_init
                    .fetch_sub(completed, Ordering::Release);
            }
        }
    }

    #[inline]
    pub(crate) fn add_pending_mutations(&self, count: usize) {
        self.flags
            .in_flight_mutations
            .fetch_add(count, Ordering::AcqRel);
    }

    #[inline]
    pub(crate) fn on_mutation_delta(&self, delta: i8) {
        if delta > 0 {
            self.flags
                .in_flight_mutations
                .fetch_add(delta as usize, Ordering::AcqRel);
        } else if delta < 0 {
            self.flags
                .in_flight_mutations
                .fetch_sub((-delta) as usize, Ordering::AcqRel);
        }
    }

    #[inline]
    pub(crate) fn invalidate(&self) {
        self.flags.invalidated.store(true, Ordering::Release);
    }
}

#[derive(Debug)]
pub(crate) struct PoolOverflowInner {
    rule: OverflowSideRule,
    roster: Arc<PoolOverflowRoster>,
    attached_load_thresholds: Box<[AtomicU64]>,
    watchers_dirty: AtomicBool,
    topology: Arc<CutTopology>,
    background_registered: AtomicBool,
    has_load_feed: Arc<AtomicBool>,
    update_lock: Mutex<()>,
    /// Reusable snapshot for `loads == None`, kept separate so alternating `None` / `Some` lookups
    /// neither rebuild nor displace live generation views.
    no_load_snapshot: ArcSwapOption<PoolOverflowSnapshot>,
    snapshot: ArcSwapOption<PoolOverflowSnapshot>,
    /// Live snapshots for older [`LoadSnapshot`] generations still retained by in-flight callers.
    retained: ArcSwap<Vec<Arc<PoolOverflowSnapshot>>>,
    building: ArcSwapOption<PoolOverflowSnapshot>,
    #[cfg(test)]
    build_count: AtomicUsize,
}

struct BuiltSnapshotData {
    worker_loads: Box<[(u16, u32, u32)]>,
    worker_param: Box<[u32]>,
    all_targets: Box<[OverflowTarget]>,
    cut_targets: CutTargets,
    track_pressure: bool,
}

impl PoolOverflowInner {
    pub(crate) fn on_worker_routing_changed(&self, idx: usize, rt: &WorkerRuntime) {
        // Load `building` before published slots so a transition racing publication sees the new
        // snapshot continuously; deduplicate across views sharing `PoolSnapshotState`.
        fence(Ordering::SeqCst);
        let mut seen: [*const PoolSnapshotState; 3 + MAX_RETAINED_SNAPSHOTS] =
            [ptr::null(); 3 + MAX_RETAINED_SNAPSHOTS];
        let mut count = 0usize;
        let mut refresh_once = |snap: &PoolOverflowSnapshot| {
            let p = Arc::as_ptr(&snap.state);
            if !seen[..count].contains(&p) {
                if count < seen.len() {
                    seen[count] = p;
                    count += 1;
                }
                snap.state.refresh_worker(idx, rt);
            }
        };
        let building = self.building.load();
        if let Some(b) = building.as_deref() {
            refresh_once(b);
        }
        let no_load = self.no_load_snapshot.load();
        if let Some(n) = no_load.as_deref() {
            refresh_once(n);
        }
        let cur = self.snapshot.load();
        if let Some(c) = cur.as_deref() {
            refresh_once(c);
        }
        let retained = self.retained.load();
        for snap in retained.iter() {
            refresh_once(snap);
        }
    }

    pub(crate) fn on_worker_load_changed(self: &Arc<Self>, idx: usize, rt: &WorkerRuntime) {
        self.on_worker_routing_changed(idx, rt);
        if self.watchers_dirty.load(Ordering::Acquire) {
            if let Some(_guard) = self.update_lock.try_lock() {
                self.reconcile_worker_load_watcher(idx);
            }
        }
    }

    fn can_skip_unrelated(&self, cached: &PoolOverflowSnapshot, loads: &Arc<LoadSnapshot>) -> bool {
        let (stream, seq) = loads.stream_sequence();
        if stream == 0 || cached.source_stream != stream {
            return false;
        }
        let latest = cached.latest_sequence();
        if seq <= latest {
            return cached.covers_handle(loads) && !cached.retired.load(Ordering::SeqCst);
        }
        let Some(changed) = loads.changed_since(LoadCursor::from_parts(stream, latest)) else {
            return false;
        };
        for url in changed {
            if self.roster.by_url.contains_key(url) {
                return false;
            }
        }
        true
    }

    /// Check if `loads` belongs to `cached`'s stream with zero changed URLs in this pool (`O(Δ)`
    /// across changed URLs, `O(1)` once coverage already includes `loads`); if so, advance
    /// coverage lock-free on the primary interval or merge into extra intervals.
    fn try_skip_unrelated(
        &self,
        cached: &PoolOverflowSnapshot,
        loads: &Arc<LoadSnapshot>,
    ) -> SkipUnrelated {
        let (stream, seq) = loads.stream_sequence();
        if stream == 0 || cached.source_stream != stream {
            return SkipUnrelated::Changed;
        }
        let latest = cached.latest_sequence();
        if seq <= latest {
            return if cached.match_covered(loads) {
                SkipUnrelated::Covered
            } else {
                SkipUnrelated::Changed
            };
        }
        let Some(changed) = loads.changed_since(LoadCursor::from_parts(stream, latest)) else {
            return SkipUnrelated::Changed;
        };
        for url in changed {
            if self.roster.by_url.contains_key(url) {
                return SkipUnrelated::Changed;
            }
        }
        if cached.extend_coverage(latest, seq, loads) {
            SkipUnrelated::Covered
        } else {
            SkipUnrelated::UnchangedFull
        }
    }

    fn find_retained(&self, loads: &Arc<LoadSnapshot>) -> Option<Arc<PoolOverflowSnapshot>> {
        let retained = self.retained.load();
        for snap in retained.iter() {
            if !snap.retired.load(Ordering::Acquire)
                && snap.match_covered(loads)
                && !snap.retired.load(Ordering::SeqCst)
            {
                return Some(Arc::clone(snap));
            }
        }
        None
    }

    fn accepts_published_or_skippable(&self, loads: &Arc<LoadSnapshot>) -> bool {
        if let Some(current) = self.snapshot.load_full() {
            if !current.retired.load(Ordering::Acquire)
                && (current.covers_handle(loads) || self.can_skip_unrelated(&current, loads))
            {
                return true;
            }
        }
        self.retained
            .load()
            .iter()
            .any(|snap| !snap.retired.load(Ordering::Acquire) && snap.covers_handle(loads))
    }

    fn collect_live_loads(&self, after: Option<&LoadSnapshot>, out: &mut Vec<Arc<RetainedLoad>>) {
        let Some(current) = self.snapshot.load_full() else {
            return;
        };
        let stream = current.source_stream;
        let min_seq = match after {
            Some(cur) => {
                let (cur_stream, cur_seq) = cur.stream_sequence();
                if cur_stream == 0 || stream != cur_stream {
                    return;
                }
                Some(cur_seq)
            }
            None => None,
        };
        let mut push_from = |snap: &PoolOverflowSnapshot| {
            let mut push_candidate = |candidate: Arc<RetainedLoad>| {
                let Some(loads) = candidate.as_arc() else {
                    return;
                };
                if !out
                    .iter()
                    .any(|existing| existing.as_arc().is_some_and(|e| Arc::ptr_eq(e, loads)))
                {
                    out.push(candidate);
                }
            };
            // Filter by `min_seq` before cloning/upgrading and keep speculative candidates as
            // `RetainedLoad` so concurrent retention discounts them until a winner is selected.
            if let Some(latest) = snap.latest_source.load_full() {
                if latest
                    .as_arc()
                    .is_some_and(|l| !min_seq.is_some_and(|min| l.stream_sequence().1 <= min))
                {
                    push_candidate(latest);
                }
            }
            let coverage = snap.coverage.load();
            if let Some(primary) = coverage.primary_source.as_ref() {
                if primary
                    .as_arc()
                    .is_some_and(|l| !min_seq.is_some_and(|min| l.stream_sequence().1 <= min))
                {
                    push_candidate(Arc::clone(primary));
                }
            }
            for &(seq, ref src) in &coverage.sources {
                if min_seq.is_some_and(|min| seq <= min) {
                    break;
                }
                if let Some(retained) = src.upgrade_retained() {
                    push_candidate(Arc::new(retained));
                }
            }
            if let Some(ref src) = snap.source {
                if !min_seq.is_some_and(|min| snap.source_sequence <= min) {
                    if let Some(retained) = src.upgrade_retained() {
                        push_candidate(Arc::new(retained));
                    }
                }
            }
        };
        if !current.retired.load(Ordering::Acquire) {
            push_from(&current);
        }
        if stream == 0 {
            return;
        }
        for snap in self.retained.load().iter() {
            if !snap.retired.load(Ordering::Acquire) && snap.source_stream == stream {
                push_from(snap);
            }
        }
    }

    fn lookup_existing(
        &self,
        cached: Option<&Arc<PoolOverflowSnapshot>>,
        loads: &Arc<LoadSnapshot>,
    ) -> FastLookup {
        let Some(existing) = cached else {
            return FastLookup::NeedBuild;
        };
        let existing_live = !existing.retired.load(Ordering::Acquire);
        if existing_live
            && existing.match_covered(loads)
            && !existing.retired.load(Ordering::SeqCst)
        {
            return FastLookup::Done(SnapshotLookup::Matched(Arc::clone(existing)));
        }
        if let Some(ret) = self.find_retained(loads) {
            return FastLookup::Done(SnapshotLookup::Matched(ret));
        }
        let (stream, seq) = loads.stream_sequence();
        if !existing_live || existing.retired.load(Ordering::Acquire) {
            if stream != 0 && existing.source_stream == stream && seq <= existing.latest_sequence()
            {
                return FastLookup::Done(SnapshotLookup::Retired);
            }
            return FastLookup::NeedBuild;
        }
        match self.try_skip_unrelated(existing, loads) {
            SkipUnrelated::Covered => {
                if !existing.retired.load(Ordering::SeqCst) {
                    return FastLookup::Done(SnapshotLookup::Matched(Arc::clone(existing)));
                }
                if let Some(ret) = self.find_retained(loads) {
                    return FastLookup::Done(SnapshotLookup::Matched(ret));
                }
                return FastLookup::NeedBuild;
            }
            SkipUnrelated::UnchangedFull => {
                if !existing.retired.load(Ordering::SeqCst) {
                    return FastLookup::UnchangedFull(Arc::clone(existing));
                }
                return FastLookup::NeedBuild;
            }
            SkipUnrelated::Changed => {}
        }
        if stream != 0 && existing.source_stream == stream && seq < existing.latest_sequence() {
            if existing.match_covered(loads) && !existing.retired.load(Ordering::SeqCst) {
                return FastLookup::Done(SnapshotLookup::Matched(Arc::clone(existing)));
            }
            if let Some(ret) = self.find_retained(loads) {
                return FastLookup::Done(SnapshotLookup::Matched(ret));
            }
            return FastLookup::Done(SnapshotLookup::Retired);
        }
        FastLookup::NeedBuild
    }

    fn read_worker_load(
        &self,
        idx: usize,
        worker: &dyn Worker,
        loads: Option<&LoadSnapshot>,
    ) -> (u16, u32, u32) {
        let Some(loads) = loads else {
            return (0, 0, 0);
        };
        let row = match self.roster.runtimes.get(idx) {
            Some(rt) => loads.scored_row_by_key(rt.load_key(), worker),
            None => loads.scored_row_for(worker),
        };
        row.map_or((0, 0, 0), |r| {
            (
                r.summary.kv_usage_permille,
                r.summary.running,
                r.summary.queued,
            )
        })
    }

    fn sync_load_watcher(
        self: &Arc<Self>,
        idx: usize,
        cur_k: u32,
        extra_k: Option<u32>,
        retained: &[Arc<PoolOverflowSnapshot>],
    ) {
        if !matches!(self.rule, OverflowSideRule::Prefill { .. }) {
            return;
        }
        let Some(rt) = self.roster.runtimes.get(idx) else {
            return;
        };
        let mut thresholds = [0u32; 2 + MAX_RETAINED_SNAPSHOTS];
        let mut len = 0usize;
        for k in std::iter::once(cur_k).chain(extra_k).chain(
            retained
                .iter()
                .filter_map(|s| s.state.worker_param.get(idx).copied()),
        ) {
            if k != 0 && len < thresholds.len() {
                thresholds[len] = k;
                len += 1;
            }
        }
        let mask = encode_overflow_load_watch(&thresholds[..len]);
        if overflow_load_watch_is_exact(mask)
            && self.attached_load_thresholds[idx].load(Ordering::Relaxed) == mask
        {
            return;
        }
        rt.update_overflow_load(self, idx as u32, &thresholds[..len]);
        self.attached_load_thresholds[idx].store(mask, Ordering::Relaxed);
    }

    fn select_retained(
        &self,
        cached: Option<&Arc<PoolOverflowSnapshot>>,
    ) -> (
        Vec<Arc<PoolOverflowSnapshot>>,
        Vec<Arc<PoolOverflowSnapshot>>,
    ) {
        let old_retained = self.retained.load();
        let has_external_reader = |snap: &Arc<PoolOverflowSnapshot>| {
            let internal_refs = usize::from(cached.is_some_and(|c| Arc::ptr_eq(c, snap))) * 2
                + usize::from(old_retained.iter().any(|r| Arc::ptr_eq(r, snap)));
            Arc::strong_count(snap) > internal_refs
        };
        let has_live_source = |snap: &PoolOverflowSnapshot| {
            snap.source
                .as_ref()
                .is_some_and(TrackedSource::has_external_owner)
                || snap
                    .latest_source
                    .load()
                    .as_deref()
                    .is_some_and(RetainedLoad::has_external_owner)
                || {
                    let coverage = snap.coverage.load();
                    coverage
                        .primary_source
                        .as_deref()
                        .is_some_and(RetainedLoad::has_external_owner)
                        || coverage
                            .sources
                            .iter()
                            .any(|(_, src)| src.has_external_owner())
                }
        };
        // Hold borrows so `Arc::strong_count` reflects only published + caller handles.
        let mut candidates: Vec<&Arc<PoolOverflowSnapshot>> =
            Vec::with_capacity(1 + old_retained.len());
        if let Some(prev) = cached {
            candidates.push(prev);
        }
        for snap in old_retained.iter() {
            if !candidates.iter().any(|c| Arc::ptr_eq(c, snap)) {
                candidates.push(snap);
            }
        }
        let mut keep = vec![false; candidates.len()];
        let mut kept = 0usize;
        // 1. Keep newest-first views with active external readers or live tracked load handles.
        for (i, snap) in candidates.iter().enumerate() {
            if kept >= MAX_RETAINED_SNAPSHOTS {
                break;
            }
            if has_external_reader(snap) || has_live_source(snap) {
                keep[i] = true;
                kept += 1;
            }
        }
        // 2. Spare slots keep newest-first verified spans so unrecorded interior reports survive.
        for (i, snap) in candidates.iter().enumerate() {
            if kept >= MAX_RETAINED_SNAPSHOTS {
                break;
            }
            if !keep[i] && snap.has_verified_span() {
                keep[i] = true;
                kept += 1;
            }
        }
        let mut next_retained = Vec::with_capacity(kept);
        let mut evicted = Vec::new();
        for (snap, keep_it) in candidates.into_iter().zip(keep) {
            if keep_it {
                next_retained.push(Arc::clone(snap));
            } else {
                evicted.push(Arc::clone(snap));
            }
        }
        (next_retained, evicted)
    }

    fn make_snapshot_state(&self, data: BuiltSnapshotData) -> Arc<PoolSnapshotState> {
        let BuiltSnapshotData {
            worker_loads,
            worker_param,
            all_targets,
            cut_targets,
            track_pressure,
        } = data;
        let n = worker_loads.len();
        let scope_count = if track_pressure {
            self.topology.num_cuts() + 1
        } else {
            0
        };
        Arc::new(PoolSnapshotState {
            rule: self.rule,
            pressure_enabled: track_pressure,
            flags: Arc::clone(&self.roster.flags),
            topology: Arc::clone(&self.topology),
            all_targets,
            cut_targets,
            worker_loads,
            worker_param,
            worker_lock: if track_pressure {
                (0..n).map(|_| Mutex::new(0)).collect()
            } else {
                Box::default()
            },
            worker_bits: if track_pressure {
                (0..n).map(|_| AtomicU8::new(0)).collect()
            } else {
                Box::default()
            },
            state_seq: AtomicU64::new(0),
            scopes: (0..scope_count).map(|_| AtomicU64::new(0)).collect(),
            #[cfg(test)]
            refresh_count: AtomicUsize::new(0),
        })
    }

    fn reconcile_worker_load_watcher(self: &Arc<Self>, idx: usize) {
        let cur = self.snapshot.load();
        let no_load = self.no_load_snapshot.load();
        let retained = self.retained.load();
        let cur_k = cur
            .as_deref()
            .and_then(|s| s.state.worker_param.get(idx).copied())
            .unwrap_or(0);
        let extra_k = no_load
            .as_deref()
            .and_then(|s| s.state.worker_param.get(idx).copied());
        self.sync_load_watcher(idx, cur_k, extra_k, &retained);
    }

    #[cold]
    #[inline(never)]
    fn reconcile_dirty_watchers(self: &Arc<Self>) {
        let _guard = self.update_lock.lock();
        if !self.watchers_dirty.swap(false, Ordering::AcqRel) {
            return;
        }
        let n = self.roster.runtimes.len();
        for idx in 0..n {
            self.reconcile_worker_load_watcher(idx);
        }
    }

    fn publish_no_load(self: &Arc<Self>, data: BuiltSnapshotData) -> Arc<PoolOverflowSnapshot> {
        #[cfg(test)]
        self.build_count.fetch_add(1, Ordering::Relaxed);
        let n = data.worker_loads.len();
        let track_pressure = data.track_pressure;
        let state = self.make_snapshot_state(data);
        let next = Arc::new(PoolOverflowSnapshot {
            source: None,
            source_stream: 0,
            source_sequence: 0,
            verified_sequence: AtomicU64::new(0),
            latest_sequence: AtomicU64::new(0),
            has_extra_intervals: AtomicBool::new(false),
            coverage: ArcSwap::from_pointee(SnapshotCoverage {
                extra_intervals: Vec::new(),
                sources: Vec::new(),
                primary_source: None,
            }),
            latest_source: ArcSwapOption::empty(),
            has_load_feed: Arc::clone(&self.has_load_feed),
            state,
            retired: AtomicBool::new(false),
        });
        if track_pressure {
            let cur = self.snapshot.load();
            let retained = self.retained.load();
            for idx in 0..n {
                self.sync_load_watcher(
                    idx,
                    next.state.worker_param[idx],
                    cur.as_deref()
                        .and_then(|s| s.state.worker_param.get(idx).copied()),
                    &retained,
                );
            }
            self.watchers_dirty.store(false, Ordering::Release);
            self.building.store(Some(Arc::clone(&next)));
            fence(Ordering::SeqCst);
            for (idx, rt) in self.roster.runtimes.iter().take(n).enumerate() {
                next.state.refresh_worker(idx, rt);
            }
            publish_swap_hook();
        }
        self.no_load_snapshot.store(Some(Arc::clone(&next)));
        fence(Ordering::SeqCst);
        self.building.store(None);
        next
    }

    /// Rotates only coverage metadata when `extra_intervals` fills on a disjoint revert cycle,
    /// sharing `existing.state` in `O(1)` without copying rankings or refreshing worker runtimes.
    fn publish_rotated_coverage(
        self: &Arc<Self>,
        existing: &Arc<PoolOverflowSnapshot>,
        loads: &Arc<LoadSnapshot>,
        reconcile_watchers: bool,
    ) -> Arc<PoolOverflowSnapshot> {
        let (source_stream, source_sequence) = loads.stream_sequence();
        let pin = !self.has_load_feed.load(Ordering::Acquire);
        let source = TrackedSource::new(loads, pin);
        let latest_source = if pin {
            ArcSwapOption::from(Some(Arc::new(RetainedLoad::new(loads))))
        } else {
            ArcSwapOption::empty()
        };
        let next = Arc::new(PoolOverflowSnapshot {
            source: Some(source.clone()),
            source_stream,
            source_sequence,
            verified_sequence: AtomicU64::new(source_sequence),
            latest_sequence: AtomicU64::new(source_sequence),
            has_extra_intervals: AtomicBool::new(false),
            coverage: ArcSwap::from_pointee(SnapshotCoverage {
                extra_intervals: Vec::new(),
                sources: vec![(source_sequence, source)],
                primary_source: None,
            }),
            latest_source,
            has_load_feed: Arc::clone(&self.has_load_feed),
            state: Arc::clone(&existing.state),
            retired: AtomicBool::new(false),
        });

        let (next_retained, evicted) = self.select_retained(Some(existing));
        let next_retained = Arc::new(next_retained);
        for snap in &evicted {
            snap.retired.store(true, Ordering::SeqCst);
        }
        fence(Ordering::SeqCst);
        self.retained.store(Arc::clone(&next_retained));
        after_retained_store_hook();
        // `existing` stays in `self.snapshot` until this swap and shares `state` with `next`,
        // keeping routing and load callbacks attached continuously.
        self.snapshot.store(Some(Arc::clone(&next)));
        if matches!(self.rule, OverflowSideRule::Prefill { .. })
            && evicted.iter().any(|e| !Arc::ptr_eq(&e.state, &next.state))
        {
            if reconcile_watchers {
                let no_load = self.no_load_snapshot.load();
                for idx in 0..next.state.worker_param.len() {
                    self.sync_load_watcher(
                        idx,
                        next.state.worker_param[idx],
                        no_load
                            .as_deref()
                            .and_then(|s| s.state.worker_param.get(idx).copied()),
                        &next_retained,
                    );
                }
                self.watchers_dirty.store(false, Ordering::Release);
            } else {
                self.watchers_dirty.store(true, Ordering::Release);
            }
        }
        next
    }

    fn publish_next(
        self: &Arc<Self>,
        cached: Option<&Arc<PoolOverflowSnapshot>>,
        loads: &Arc<LoadSnapshot>,
        data: BuiltSnapshotData,
    ) -> Arc<PoolOverflowSnapshot> {
        #[cfg(test)]
        self.build_count.fetch_add(1, Ordering::Relaxed);
        let n = data.worker_loads.len();
        let track_pressure = data.track_pressure;
        let (source_stream, source_sequence) = loads.stream_sequence();
        let pin = !self.has_load_feed.load(Ordering::Acquire);
        let source = TrackedSource::new(loads, pin);
        let coverage = ArcSwap::from_pointee(SnapshotCoverage {
            extra_intervals: Vec::new(),
            sources: vec![(source_sequence, source.clone())],
            primary_source: None,
        });
        let latest_source = if pin {
            ArcSwapOption::from(Some(Arc::new(RetainedLoad::new(loads))))
        } else {
            ArcSwapOption::empty()
        };
        let state = self.make_snapshot_state(data);
        let next = Arc::new(PoolOverflowSnapshot {
            source: Some(source),
            source_stream,
            source_sequence,
            verified_sequence: AtomicU64::new(source_sequence),
            latest_sequence: AtomicU64::new(source_sequence),
            has_extra_intervals: AtomicBool::new(false),
            coverage,
            latest_source,
            has_load_feed: Arc::clone(&self.has_load_feed),
            state,
            retired: AtomicBool::new(false),
        });

        let (next_retained, evicted) = self.select_retained(cached);
        let next_retained = Arc::new(next_retained);
        // Retire evicted views before detaching from `retained` so callbacks never miss live views.
        for snap in &evicted {
            snap.retired.store(true, Ordering::SeqCst);
        }
        fence(Ordering::SeqCst);
        self.retained.store(Arc::clone(&next_retained));
        after_retained_store_hook();

        if track_pressure {
            let no_load = self.no_load_snapshot.load();
            for idx in 0..n {
                self.sync_load_watcher(
                    idx,
                    next.state.worker_param[idx],
                    no_load
                        .as_deref()
                        .and_then(|s| s.state.worker_param.get(idx).copied()),
                    &next_retained,
                );
            }
            self.watchers_dirty.store(false, Ordering::Release);
            // Publish `building` before reading runtime state so concurrent transitions update it.
            self.building.store(Some(Arc::clone(&next)));
            fence(Ordering::SeqCst);
            for (idx, rt) in self.roster.runtimes.iter().take(n).enumerate() {
                next.state.refresh_worker(idx, rt);
            }
            publish_swap_hook();
        }
        self.snapshot.store(Some(Arc::clone(&next)));
        fence(Ordering::SeqCst);
        self.building.store(None);
        next
    }

    fn apply_under_lock(
        self: &Arc<Self>,
        workers: Option<&[Arc<dyn Worker>]>,
        loads: &Arc<LoadSnapshot>,
    ) -> SnapshotLookup {
        let cached = self.snapshot.load_full();
        match self.lookup_existing(cached.as_ref(), loads) {
            FastLookup::Done(status) => return status,
            FastLookup::UnchangedFull(_) | FastLookup::NeedBuild => {}
        }

        // Delta-filtered rebuild: finds touched pool workers in O(Δ) via `changed_since`, then
        // updates coverage or rebuilds the pool snapshot without re-attaching routing observers.
        if let Some(existing) = cached.as_ref() {
            let (stream, seq) = loads.stream_sequence();
            let latest = existing.latest_sequence();
            if stream != 0 && existing.source_stream == stream && seq <= latest {
                return if existing.match_covered(loads) {
                    SnapshotLookup::Matched(Arc::clone(existing))
                } else {
                    SnapshotLookup::Retired
                };
            }
            let cursor = LoadCursor::from_parts(existing.source_stream, latest);
            if let Some(changed) = loads.changed_since(cursor) {
                let mut touched: Vec<usize> = Vec::new();
                for url in changed {
                    if let Some(positions) = self.roster.by_url.get(url) {
                        for &pos in positions.as_slice() {
                            let idx = pos as usize;
                            if !touched.contains(&idx) {
                                touched.push(idx);
                            }
                        }
                    }
                }
                if touched.is_empty() {
                    if existing.match_covered(loads) || existing.extend_coverage(latest, seq, loads)
                    {
                        return SnapshotLookup::Matched(Arc::clone(existing));
                    }
                    return SnapshotLookup::Matched(self.publish_rotated_coverage(
                        existing,
                        loads,
                        workers.is_none(),
                    ));
                }
                if let Some(updated) = self.update_from_delta(existing, workers, loads, &touched) {
                    return SnapshotLookup::Matched(updated);
                }
            }
        }

        // Full build (initial snapshot, stream reset, or `stream == 0` synthetic snapshot).
        self.build_full(cached.as_ref(), workers, loads)
            .map_or(SnapshotLookup::Unavailable, SnapshotLookup::Matched)
    }

    fn update_from_delta(
        self: &Arc<Self>,
        existing: &Arc<PoolOverflowSnapshot>,
        workers: Option<&[Arc<dyn Worker>]>,
        loads: &Arc<LoadSnapshot>,
        touched: &[usize],
    ) -> Option<Arc<PoolOverflowSnapshot>> {
        let mut updates: Vec<(usize, (u16, u32, u32))> = Vec::with_capacity(touched.len());
        let mut any_changed = false;
        for &idx in touched {
            let upgraded;
            let worker_ref: &dyn Worker = match workers.and_then(|ws| ws.get(idx)) {
                Some(w) => w.as_ref(),
                None => {
                    upgraded = self.roster.workers.get(idx)?.upgrade()?;
                    upgraded.as_ref()
                }
            };
            let next_load = self.read_worker_load(idx, worker_ref, Some(loads));
            if existing.state.worker_loads.get(idx).copied() != Some(next_load) {
                any_changed = true;
                updates.push((idx, next_load));
            }
        }
        if !any_changed {
            let (stream, seq) = loads.stream_sequence();
            if stream != 0 && existing.source_stream == stream {
                if existing.match_covered(loads) {
                    return Some(Arc::clone(existing));
                }
                let latest = existing.latest_sequence();
                let extended = if seq == latest.saturating_add(1) {
                    existing.extend_coverage(latest, seq, loads)
                } else if seq > latest {
                    existing.record_extra_interval(seq, seq, loads)
                } else {
                    false
                };
                if extended {
                    return Some(Arc::clone(existing));
                }
            }
            return Some(self.publish_rotated_coverage(existing, loads, workers.is_none()));
        }

        let ceiling = self.rule.target_ceiling_permille();
        let mut worker_loads = existing.state.worker_loads.to_vec();
        let mut worker_param = existing.state.worker_param.to_vec();
        let mut all_targets = existing.state.all_targets.to_vec();
        let mut cut_targets: Vec<Vec<OverflowTarget>> = existing
            .state
            .cut_targets
            .iter()
            .map(|c| c.to_vec())
            .collect();
        let track_pressure = existing.state.pressure_enabled;

        for (idx, next_load) in updates {
            let old_load = worker_loads[idx];
            worker_loads[idx] = next_load;
            if track_pressure {
                worker_param[idx] = self.rule.worker_param(next_load);
            }
            if self.roster.local_overflow[idx] {
                let old_target = (old_load.0 <= ceiling).then_some((
                    old_load.0,
                    old_load.1.saturating_add(old_load.2),
                    idx as u32,
                ));
                let new_target = (next_load.0 <= ceiling).then_some((
                    next_load.0,
                    next_load.1.saturating_add(next_load.2),
                    idx as u32,
                ));
                if old_target != new_target {
                    update_sorted_targets(&mut all_targets, old_target, new_target);
                    for &scope_idx in self.topology.scopes_for(idx) {
                        let cut = (scope_idx - 1) as usize;
                        if let Some(list) = cut_targets.get_mut(cut) {
                            update_sorted_targets(list, old_target, new_target);
                        }
                    }
                }
            }
        }

        let cut_targets: CutTargets = cut_targets.into_iter().map(Vec::into_boxed_slice).collect();
        Some(self.publish_next(
            Some(existing),
            loads,
            BuiltSnapshotData {
                worker_loads: worker_loads.into_boxed_slice(),
                worker_param: worker_param.into_boxed_slice(),
                all_targets: all_targets.into_boxed_slice(),
                cut_targets,
                track_pressure,
            },
        ))
    }

    fn build_snapshot_data(
        &self,
        workers: Option<&[Arc<dyn Worker>]>,
        loads: Option<&LoadSnapshot>,
    ) -> Option<BuiltSnapshotData> {
        let n = self.roster.local_overflow.len();
        let target_ceiling = self.rule.target_ceiling_permille();
        let track_pressure = !matches!(self.rule, OverflowSideRule::TargetsOnly { .. })
            && !self.roster.runtimes.is_empty()
            && !self.roster.flags.invalidated.load(Ordering::Acquire);
        let mut all_targets = Vec::new();
        let mut worker_loads = Vec::with_capacity(n);
        let mut worker_param = if track_pressure {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        for idx in 0..n {
            let upgraded;
            let worker_ref: &dyn Worker = match workers.and_then(|ws| ws.get(idx)) {
                Some(w) => w.as_ref(),
                None => {
                    upgraded = self.roster.workers.get(idx)?.upgrade()?;
                    upgraded.as_ref()
                }
            };
            let load = self.read_worker_load(idx, worker_ref, loads);
            worker_loads.push(load);
            if self.roster.local_overflow[idx] && load.0 <= target_ceiling {
                all_targets.push((load.0, load.1.saturating_add(load.2), idx as u32));
            }
            if track_pressure {
                worker_param.push(self.rule.worker_param(load));
            }
        }
        all_targets.sort_unstable();
        let cut_targets: CutTargets = (0..self.topology.num_cuts())
            .map(|cut| {
                all_targets
                    .iter()
                    .copied()
                    .filter(|&(_, _, pos)| self.topology.cut_contains(cut, pos))
                    .collect()
            })
            .collect();
        Some(BuiltSnapshotData {
            worker_loads: worker_loads.into_boxed_slice(),
            worker_param: worker_param.into_boxed_slice(),
            all_targets: all_targets.into_boxed_slice(),
            cut_targets,
            track_pressure,
        })
    }

    fn build_no_load(
        self: &Arc<Self>,
        workers: Option<&[Arc<dyn Worker>]>,
    ) -> Option<Arc<PoolOverflowSnapshot>> {
        let data = self.build_snapshot_data(workers, None)?;
        Some(self.publish_no_load(data))
    }

    fn build_full(
        self: &Arc<Self>,
        cached: Option<&Arc<PoolOverflowSnapshot>>,
        workers: Option<&[Arc<dyn Worker>]>,
        loads: &Arc<LoadSnapshot>,
    ) -> Option<Arc<PoolOverflowSnapshot>> {
        let data = self.build_snapshot_data(workers, Some(loads.as_ref()))?;
        Some(self.publish_next(cached, loads, data))
    }
}

/// Opt-in per-pool overflow index built over a published [`PoolOverflowRoster`] when
/// `plans.pd-pair.overflow` is enabled. Skips unrelated [`LoadSnapshot`] publications in `O(Δ)`
/// across changed URLs (`O(1)` once verified), retains live snapshots for in-flight load
/// generations, and rebuilds off the request path on pool-affecting updates.
#[derive(Debug)]
pub struct PoolOverflowIndex {
    inner: Arc<PoolOverflowInner>,
}

impl PoolOverflowIndex {
    /// Attach a policy-specific overflow index to a pre-built [`PoolOverflowRoster`] without
    /// rebuilding the URL table or locking any runtime's routing summary list.
    #[cold]
    #[inline(never)]
    pub fn from_roster(
        roster: &Arc<PoolOverflowRoster>,
        rule: OverflowSideRule,
        cut_places: &[&[u32]],
    ) -> Option<Self> {
        if roster.is_empty() {
            return None;
        }
        let can_track =
            !matches!(rule, OverflowSideRule::TargetsOnly { .. }) && !roster.runtimes.is_empty();
        let attached_load_thresholds = if can_track {
            (0..roster.runtimes.len())
                .map(|_| AtomicU64::new(0))
                .collect()
        } else {
            Box::default()
        };
        let topology = Arc::new(CutTopology::new(roster.len(), cut_places));
        let inner = Arc::new(PoolOverflowInner {
            rule,
            roster: Arc::clone(roster),
            attached_load_thresholds,
            watchers_dirty: AtomicBool::new(false),
            topology,
            background_registered: AtomicBool::new(false),
            has_load_feed: Arc::new(AtomicBool::new(false)),
            update_lock: Mutex::new(()),
            no_load_snapshot: ArcSwapOption::empty(),
            snapshot: ArcSwapOption::empty(),
            retained: ArcSwap::from_pointee(Vec::new()),
            building: ArcSwapOption::empty(),
            #[cfg(test)]
            build_count: AtomicUsize::new(0),
        });
        if can_track {
            roster.attach_listener(&inner);
        }
        Some(Self { inner })
    }

    /// Build a roster and overflow index together for `workers` and its label `cut_places`.
    #[cold]
    #[inline(never)]
    pub fn new(
        workers: &[Arc<dyn Worker>],
        rule: OverflowSideRule,
        cut_places: &[&[u32]],
    ) -> Option<Self> {
        let roster = PoolOverflowRoster::from_workers(workers)?;
        Self::from_roster(&roster, rule, cut_places)
    }

    /// Returns `true` the first time this index is registered with a background load subscriber.
    #[inline]
    pub fn mark_background_registered(&self) -> bool {
        if self.inner.background_registered.load(Ordering::Relaxed) {
            return false;
        }
        !self
            .inner
            .background_registered
            .swap(true, Ordering::AcqRel)
    }

    /// Disables internal feedless-retry load pins once a host load feed supplies retry snapshots.
    #[inline]
    pub fn mark_load_feed_attached(&self) {
        if self.inner.has_load_feed.load(Ordering::Acquire)
            || self.inner.has_load_feed.swap(true, Ordering::AcqRel)
        {
            return;
        }
        if let Some(cur) = self.inner.snapshot.load_full() {
            cur.clear_retry_pins();
        }
        for snap in self.inner.retained.load().iter() {
            snap.clear_retry_pins();
        }
    }

    /// Drain any deferred observer refreshes off both registry publication and placement paths.
    #[inline]
    pub fn drain_deferred_refreshes(&self) {
        self.inner.roster.run_deferred_refreshes();
        if self.inner.watchers_dirty.load(Ordering::Acquire) {
            self.inner.reconcile_dirty_watchers();
        }
    }

    /// Update this pool's overflow snapshot off the request path when a new [`LoadSnapshot`]
    /// arrives from the load monitor.
    pub fn sync_loads(&self, loads: &Arc<LoadSnapshot>) {
        self.drain_deferred_refreshes();
        {
            let cached = self.inner.snapshot.load_full();
            if matches!(
                self.inner.lookup_existing(cached.as_ref(), loads),
                FastLookup::Done(_)
            ) {
                return;
            }
        }
        let _guard = self.inner.update_lock.lock();
        let _ = self.inner.apply_under_lock(None, loads);
    }

    /// Holds `update_lock` so cross-crate tests can simulate a concurrent publication.
    #[cfg(any(test, feature = "test-util"))]
    pub fn lock_update_for_test(&self) -> impl Drop + '_ {
        self.inner.update_lock.lock()
    }

    /// Returns `true` when `candidate` is strictly newer than `current` on the same load stream.
    #[inline]
    #[must_use]
    pub fn is_newer_loads(candidate: &LoadSnapshot, current: &LoadSnapshot) -> bool {
        let (ps, pseq) = current.stream_sequence();
        let (cs, cseq) = candidate.stream_sequence();
        cs != 0 && ps == cs && cseq > pseq
    }

    fn accepts_loads(&self, loads: &Arc<LoadSnapshot>) -> bool {
        let Some(current) = self.inner.snapshot.load_full() else {
            if !self.inner.update_lock.is_locked() && self.inner.building.load().is_none() {
                return true;
            }
            return self.inner.accepts_published_or_skippable(loads);
        };
        if !current.retired.load(Ordering::Acquire) && current.covers_handle(loads) {
            return true;
        }
        if self
            .inner
            .retained
            .load()
            .iter()
            .any(|snap| !snap.retired.load(Ordering::Acquire) && snap.covers_handle(loads))
        {
            return true;
        }
        before_locked_skip_check_hook();
        if self.inner.update_lock.is_locked() || self.inner.building.load().is_some() {
            return self.inner.accepts_published_or_skippable(loads);
        }
        let (stream, seq) = loads.stream_sequence();
        stream == 0 || current.source_stream != stream || seq >= current.latest_sequence()
    }

    /// Returns the newest live [`LoadSnapshot`] tracked by `prefill` or `decode` strictly newer
    /// than `after` (when `Some`), preferring a generation accepted by both indexes.
    pub fn next_pair_loads(
        prefill: Option<&Self>,
        decode: Option<&Self>,
        after: Option<&LoadSnapshot>,
    ) -> Option<Arc<LoadSnapshot>> {
        let mut candidates: Vec<Arc<RetainedLoad>> = Vec::new();
        if let Some(p) = prefill {
            p.inner.collect_live_loads(after, &mut candidates);
        }
        if let Some(d) = decode {
            d.inner.collect_live_loads(after, &mut candidates);
        }
        if candidates.is_empty() {
            return None;
        }
        before_pair_select_hook();
        candidates.sort_unstable_by_key(|a| {
            std::cmp::Reverse(a.as_arc().map_or(0, |l| l.stream_sequence().1))
        });
        candidates
            .iter()
            .find(|c| {
                c.as_arc().is_some_and(|loads| {
                    prefill.is_none_or(|p| p.accepts_loads(loads))
                        && decode.is_none_or(|d| d.accepts_loads(loads))
                })
            })
            .or_else(|| candidates.first())
            .and_then(|c| c.as_arc())
            .map(Arc::clone)
    }

    fn snapshot_for_no_loads(&self, workers: &[Arc<dyn Worker>]) -> SnapshotLookup {
        if let Some(snap) = self.inner.no_load_snapshot.load_full() {
            return SnapshotLookup::Matched(snap);
        }
        let Some(_guard) = self.inner.update_lock.try_lock() else {
            return SnapshotLookup::Unavailable;
        };
        if let Some(snap) = self.inner.no_load_snapshot.load_full() {
            return SnapshotLookup::Matched(snap);
        }
        self.inner
            .build_no_load(Some(workers))
            .map_or(SnapshotLookup::Unavailable, SnapshotLookup::Matched)
    }

    /// Non-blocking request-path lookup returning retirement status alongside a matched snapshot.
    pub fn snapshot_for_status(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: Option<&Arc<LoadSnapshot>>,
    ) -> SnapshotLookup {
        let Some(loads) = loads else {
            return self.snapshot_for_no_loads(workers);
        };
        let fallback = {
            let cached = self.inner.snapshot.load_full();
            match self.inner.lookup_existing(cached.as_ref(), loads) {
                FastLookup::Done(status) => return status,
                FastLookup::UnchangedFull(template) => Some(template),
                FastLookup::NeedBuild => None,
            }
        };
        let Some(_guard) = self.inner.update_lock.try_lock() else {
            let Some(template) = fallback else {
                return SnapshotLookup::Unavailable;
            };
            if !template.retired.load(Ordering::Acquire) {
                return SnapshotLookup::Matched(template);
            }
            drop(template);
            let cached = self.inner.snapshot.load_full();
            return match self.inner.lookup_existing(cached.as_ref(), loads) {
                FastLookup::Done(status) => status,
                FastLookup::UnchangedFull(template)
                    if !template.retired.load(Ordering::Acquire) =>
                {
                    SnapshotLookup::Matched(template)
                }
                FastLookup::UnchangedFull(_) | FastLookup::NeedBuild => SnapshotLookup::Unavailable,
            };
        };
        drop(fallback);
        self.inner.apply_under_lock(Some(workers), loads)
    }

    /// Non-blocking request-path lookup of a [`PoolOverflowSnapshot`] pinned to `loads`. Never
    /// waits on an in-progress build and never returns a snapshot from a different load generation.
    pub fn snapshot_for(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: Option<&Arc<LoadSnapshot>>,
    ) -> Option<Arc<PoolOverflowSnapshot>> {
        match self.snapshot_for_status(workers, loads) {
            SnapshotLookup::Matched(snap) => Some(snap),
            SnapshotLookup::Retired | SnapshotLookup::Unavailable => None,
        }
    }
}

fn for_each_unique_sorted(a: &[u32], b: &[u32], mut f: impl FnMut(u32) -> bool) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    let mut last: Option<u32> = None;
    while i < a.len() || j < b.len() {
        let next = match (a.get(i), b.get(j)) {
            (Some(&x), Some(&y)) if x <= y => {
                i += 1;
                if x == y {
                    j += 1;
                }
                x
            }
            (Some(&x), None) => {
                i += 1;
                x
            }
            (_, Some(&y)) => {
                j += 1;
                y
            }
            (None, None) => break,
        };
        if last == Some(next) {
            continue;
        }
        last = Some(next);
        if !f(next) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        },
        time::Duration,
    };

    use super::*;
    use crate::{
        health::circuit_breaker::CircuitBreakerConfig,
        identity::{
            basic::{ConnectionMode, Worker, WorkerType},
            builder::BasicWorkerBuilder,
        },
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::{LoadSnapshot, LoadState},
        model_card::ModelCard,
        registry::{RoutingSnapshot, WorkerRegistry},
        runtime::{
            overflow_load_slow_calls_for_test, reset_overflow_load_slow_calls_for_test, StallReason,
        },
        test_support::no_health_check,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    fn make_worker(url: &str, kind: WorkerType) -> Arc<dyn Worker> {
        Arc::new(
            <BasicWorkerBuilder>::new(url)
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 1,
                    success_threshold: 1,
                    timeout_duration: Duration::from_secs(60),
                    window_duration: Duration::from_secs(60),
                })
                .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
                .build(),
        )
    }

    fn load_resp(kv_permille: u16, running: i32, queued: i32) -> WorkerLoadResponse {
        WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                token_usage: f64::from(kv_permille) / 1000.0,
                num_running_reqs: running,
                num_waiting_reqs: queued,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn make_snapshot(
        workers: &[Arc<dyn Worker>],
        entries: Vec<(String, WorkerLoadResponse)>,
    ) -> Arc<LoadSnapshot> {
        LoadSnapshot::from_loads_with_sources_for_test(entries, |url| {
            workers.iter().find(|w| w.url() == url).cloned()
        })
    }

    fn publish_worker_load(
        state: &LoadState<RoutingSnapshot>,
        worker: &Arc<dyn Worker>,
        resp: WorkerLoadResponse,
    ) -> Arc<LoadSnapshot> {
        state.publish_report_for_test(worker, resp)
    }

    #[test]
    fn stalled_overloaded_decode_is_not_counted_alive() {
        let d0 = make_worker("grpc://ov-stalled-d0:39000", WorkerType::Decode);
        let d1 = make_worker("grpc://ov-stalled-d1:39001", WorkerType::Decode);
        let workers = vec![Arc::clone(&d0), Arc::clone(&d1)];
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for w in &workers {
            registry.register(Arc::clone(w)).unwrap();
        }
        let loads = make_snapshot(
            &workers,
            vec![
                (d0.url().to_owned(), load_resp(800, 1, 0)),
                (d1.url().to_owned(), load_resp(100, 0, 0)),
            ],
        );
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let snap = index.snapshot_for(&workers, Some(&loads)).unwrap();
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );

        assert!(d1.set_overloaded(true));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );

        assert!(d1.set_stall(Some(StallReason::Unreachable)));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );

        assert!(d1.set_stall(None));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
    }

    #[test]
    fn circuit_open_unreachable_wedged_stay_o1_without_fallback() {
        let workers: Vec<Arc<dyn Worker>> = (0..64)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-unr-d{i}:{}", 39100 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for w in &workers {
            registry.register(Arc::clone(w)).unwrap();
        }
        let entries = workers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let kv = if i < 3 { 100 } else { 800 };
                (w.url().to_owned(), load_resp(kv, 1, 0))
            })
            .collect();
        let loads = make_snapshot(&workers, entries);
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let snap = index.snapshot_for(&workers, Some(&loads)).unwrap();
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );

        workers[0].record_outcome(500);
        assert!(workers[1].set_stall(Some(StallReason::Unreachable)));
        assert!(workers[2].set_stall(Some(StallReason::Wedged)));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
    }

    #[test]
    fn prefill_load_watch_skips_non_boundary_dispatches_and_tracks_overload_only() {
        let p0 = make_worker("grpc://ov-watch-p0:39200", WorkerType::Prefill);
        let p1 = make_worker("grpc://ov-watch-p1:39201", WorkerType::Prefill);
        let workers = vec![Arc::clone(&p0), Arc::clone(&p1)];
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for w in &workers {
            registry.register(Arc::clone(w)).unwrap();
        }
        let loads = make_snapshot(
            &workers,
            vec![
                (p0.url().to_owned(), load_resp(100, 0, 0)),
                (p1.url().to_owned(), load_resp(100, 0, 0)),
            ],
        );
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let snap = index.snapshot_for(&workers, Some(&loads)).unwrap();
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );

        reset_overflow_load_slow_calls_for_test();
        for _ in 0..3 {
            p0.increment_load();
        }
        assert_eq!(overflow_load_slow_calls_for_test(), 0);
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );

        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        p0.increment_load();
        p0.increment_load();
        p0.decrement_load();
        p0.decrement_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);

        // Flipping p1 overloaded while p1.load == 0 sets BIT_OVERLOAD_ONLY.
        assert!(p1.set_overloaded(true));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        // Under AllHaveRoom, clearing raw overload leaves p1 unsaturated -> Some(false) in O(1).
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::AllHaveRoom),
            Some(false)
        );
        // Under AllOverloaded -> Some(true) in O(1).
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::AllOverloaded),
            Some(true)
        );
        // Under Mixed -> None (falls back to effective rows).
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::Mixed),
            None
        );

        // Saturate p1 by load while STILL raw-overloaded -> BIT_OVERLOAD_ONLY clears -> even under
        // AllHaveRoom or Mixed, O(1) knows clearing raw overload cannot clear load saturation!
        for _ in 0..4 {
            p1.increment_load();
        }
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::AllHaveRoom),
            Some(true)
        );
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::Mixed),
            Some(true)
        );

        reset_overflow_load_slow_calls_for_test();
        p0.decrement_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
    }

    #[test]
    fn masked_worker_recovering_mid_read_is_rejected_not_false_surge() {
        let d0 = make_worker("grpc://ov-mask-d0:39250", WorkerType::Decode);
        let d1 = make_worker("grpc://ov-mask-d1:39251", WorkerType::Decode);
        let d2 = make_worker("grpc://ov-mask-d2:39252", WorkerType::Decode);
        let workers = vec![Arc::clone(&d0), Arc::clone(&d1), Arc::clone(&d2)];
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for w in &workers {
            registry.register(Arc::clone(w)).unwrap();
        }
        assert!(d2.set_stall(Some(StallReason::Unreachable)));
        let loads = make_snapshot(
            &workers,
            vec![
                (d0.url().to_owned(), load_resp(100, 0, 0)),
                (d1.url().to_owned(), load_resp(800, 1, 0)),
                (d2.url().to_owned(), load_resp(100, 0, 0)),
            ],
        );
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let snap = index.snapshot_for(&workers, Some(&loads)).unwrap();

        std::thread_local! {
            static RECOVER_TARGET: std::cell::RefCell<Option<Arc<dyn Worker>>> =
                const { std::cell::RefCell::new(None) };
        }
        RECOVER_TARGET.with(|slot| *slot.borrow_mut() = Some(Arc::clone(&d2)));
        MASKED_READ_HOOK.set(Some(|| {
            RECOVER_TARGET.with(|slot| {
                if let Some(w) = slot.borrow_mut().take() {
                    assert!(w.set_stall(None));
                }
            });
        }));
        let mid_read = snap.is_pressured(OverflowScope::All, &[2], &[], PrefillVerdicts::None);
        MASKED_READ_HOOK.set(None);
        assert_eq!(
            mid_read, None,
            "seqlock must reject masked read when masked worker recovers between scope and bit loads"
        );
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[2], &[], PrefillVerdicts::None),
            Some(false)
        );
    }

    #[test]
    fn same_stream_unrelated_updates_skip_rebuilds_and_retained_gen_keeps_pressure() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-stream-d{i}:{}", 39400 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-stream-other:39500", WorkerType::Decode);
        for w in &decodes {
            registry.register(Arc::clone(w)).unwrap();
        }
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        // Publish surging loads (800) for all 33 decodes on a real stream (stream != 0).
        let mut gen_surging = state.snapshot();
        for w in &decodes {
            gen_surging = publish_worker_load(&state, w, load_resp(800, 1, 0));
        }
        let index = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let snap_surging = index.snapshot_for(&decodes, Some(&gen_surging)).unwrap();
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);
        assert_eq!(
            snap_surging.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );

        // Hold `routing_summaries` on every member to prove subsequent load updates never
        // re-register routing observers or touch `routing_summaries` locks.
        let rt_guards: Vec<_> = index
            .inner
            .roster
            .runtimes
            .iter()
            .map(|rt| rt.lock_routing_summaries_for_test())
            .collect();

        // Publish 20 unrelated worker load updates: must skip rebuilds completely (build_count stays 1).
        for step in 0..20 {
            let gen_other = publish_worker_load(&state, &unrelated, load_resp(100 + step, 1, 0));
            let s = index.snapshot_for(&decodes, Some(&gen_other)).unwrap();
            assert!(Arc::ptr_eq(&s, &snap_surging));
        }
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);

        // Publish generation N+1 clearing surge on decodes[0] (KV 100), while another request still
        // holds `gen_surging` (generation N). Both generations must keep usable O(1) pressure!
        let gen_calm = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        let snap_calm = index.snapshot_for(&decodes, Some(&gen_calm)).unwrap();
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 2);
        assert_eq!(
            snap_calm.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        assert_eq!(snap_calm.targets_for(OverflowScope::All).0.len(), 1);

        // Retained older generation N hits `previous` lock-free and STILL reports Some(true) in O(1)!
        let retained = index.snapshot_for(&decodes, Some(&gen_surging)).unwrap();
        assert_eq!(
            retained.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true),
            "retained generation N must keep usable O(1) pressure without replacing N+1"
        );
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 2);
        // Latest cache stays at N+1.
        let still_calm = index.snapshot_for(&decodes, Some(&gen_calm)).unwrap();
        assert!(Arc::ptr_eq(&still_calm, &snap_calm));
        drop(rt_guards);
    }

    #[test]
    fn concurrent_generation_swap_never_observes_torn_surge() {
        let d0 = make_worker("grpc://ov-swap-d0:39300", WorkerType::Decode);
        let d1 = make_worker("grpc://ov-swap-d1:39301", WorkerType::Decode);
        let workers = vec![Arc::clone(&d0), Arc::clone(&d1)];
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for w in &workers {
            registry.register(Arc::clone(w)).unwrap();
        }
        let gen_a = make_snapshot(
            &workers,
            vec![
                (d0.url().to_owned(), load_resp(100, 0, 0)),
                (d1.url().to_owned(), load_resp(800, 1, 0)),
            ],
        );
        let gen_b = make_snapshot(
            &workers,
            vec![
                (d0.url().to_owned(), load_resp(800, 1, 0)),
                (d1.url().to_owned(), load_resp(100, 0, 0)),
            ],
        );
        let index = Arc::new(
            PoolOverflowIndex::new(
                &workers,
                OverflowSideRule::Decode {
                    surge_kv_threshold_permille: 680,
                    target_ceiling_permille: 450,
                },
                &[],
            )
            .unwrap(),
        );
        let _ = index.snapshot_for(&workers, Some(&gen_a)).unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let reader_index = Arc::clone(&index);
        let reader_workers = workers.clone();
        let reader_done = Arc::clone(&done);
        let reader_a = Arc::clone(&gen_a);
        let reader_b = Arc::clone(&gen_b);
        let reader = std::thread::spawn(move || {
            let mut flip = false;
            while !reader_done.load(Ordering::Relaxed) {
                let loads = if flip { &reader_a } else { &reader_b };
                flip = !flip;
                if let Some(snap) = reader_index.snapshot_for(&reader_workers, Some(loads)) {
                    assert_eq!(
                        snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                        Some(false),
                        "neither generation (100,800) nor (800,100) may ever transiently report surge"
                    );
                    let (targets, _) = snap.targets_for(OverflowScope::All);
                    assert_eq!(targets.len(), 1);
                }
            }
        });
        for i in 0..400 {
            let loads = if i % 2 == 0 { &gen_b } else { &gen_a };
            index.sync_loads(loads);
            let snap = index.snapshot_for(&workers, Some(loads)).unwrap();
            assert_eq!(
                snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                Some(false)
            );
        }
        done.store(true, Ordering::Relaxed);
        reader.join().unwrap();
    }

    #[test]
    fn two_generation_thresholds_stay_on_lock_free_fast_path() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-2thr-p0:39600", WorkerType::Prefill);
        let workers = vec![Arc::clone(&p0)];
        registry.register(Arc::clone(&p0)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        // Gen 1: queued = 0 -> threshold = 4.
        let gen1 = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        // Gen 2: queued = 1 -> threshold = 3 (retaining gen1 gives two distinct thresholds: 3 and 4).
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let snap1 = index.snapshot_for(&workers, Some(&gen1)).unwrap();
        let gen2 = publish_worker_load(&state, &p0, load_resp(100, 0, 1));
        let snap2 = index.snapshot_for(&workers, Some(&gen2)).unwrap();
        assert_eq!(
            snap1.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        assert_eq!(
            snap2.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );

        // Non-boundary dispatches (0->1->2) must not trigger the slow path even with two active
        // thresholds (3 and 4).
        reset_overflow_load_slow_calls_for_test();
        p0.increment_load();
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 0);

        // Crossing threshold 3 triggers slow path once and updates snap2 without saturating snap1.
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        assert_eq!(
            snap2.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        assert_eq!(
            snap1.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );

        // Crossing threshold 4 triggers slow path once and updates snap1 as well.
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 2);
        assert_eq!(
            snap1.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        // Above both thresholds (4->5->6->5->4) stays on fast path (0 slow calls).
        p0.increment_load();
        p0.increment_load();
        p0.decrement_load();
        p0.decrement_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 2);
    }

    #[test]
    fn transition_racing_publish_swap_is_not_lost() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-swaprace-p0:39620", WorkerType::Prefill);
        let workers = vec![Arc::clone(&p0)];
        registry.register(Arc::clone(&p0)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let gen1 = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Prefill {
                load_threshold: 1,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let _ = index.snapshot_for(&workers, Some(&gen1)).unwrap();

        std::thread_local! {
            static TARGET_WORKER: std::cell::RefCell<Option<Arc<dyn Worker>>> =
                const { std::cell::RefCell::new(None) };
        }
        TARGET_WORKER.with(|slot| *slot.borrow_mut() = Some(Arc::clone(&p0)));
        PUBLISH_SWAP_HOOK.set(Some(|| {
            // Fires right after `publish_next` finishes refreshing workers into `next`, before
            // `snapshot.store(next)` and `building.store(None)`.
            TARGET_WORKER.with(|slot| {
                if let Some(w) = slot.borrow_mut().take() {
                    w.increment_load();
                }
            });
        }));
        let gen2 = publish_worker_load(&state, &p0, load_resp(200, 0, 0));
        let snap2 = index.snapshot_for(&workers, Some(&gen2)).unwrap();
        PUBLISH_SWAP_HOOK.set(None);
        assert_eq!(
            snap2.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true),
            "transition during publish swap must be observed by the newly published snapshot"
        );
    }

    #[test]
    fn retained_gen_survives_multiple_updates_and_unmatched_older_gen_returns_none() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let d0 = make_worker("grpc://ov-ret-d0:39640", WorkerType::Decode);
        let workers = vec![Arc::clone(&d0)];
        registry.register(Arc::clone(&d0)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        // Unseen gen0 (never indexed before later generations publish).
        let gen0_unseen = publish_worker_load(&state, &d0, load_resp(100, 0, 0));
        let gen1 = publish_worker_load(&state, &d0, load_resp(100, 0, 0));
        let roster = PoolOverflowRoster::from_workers(&workers).unwrap();

        // Hold routing_summaries lock across `from_roster` and `snapshot_for` to verify zero
        // runtime summary lock acquisitions after list publication.
        let rt_guards: Vec<_> = roster
            .runtimes
            .iter()
            .map(|rt| rt.lock_routing_summaries_for_test())
            .collect();
        let index = PoolOverflowIndex::from_roster(
            &roster,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let snap1 = index.snapshot_for(&workers, Some(&gen1)).unwrap();
        assert_eq!(
            snap1.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );

        // Two pool-changing generations advance to surging (700, then 800).
        let gen2 = publish_worker_load(&state, &d0, load_resp(700, 1, 0));
        let _snap2 = index.snapshot_for(&workers, Some(&gen2)).unwrap();
        let gen3 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let snap3 = index.snapshot_for(&workers, Some(&gen3)).unwrap();
        assert_eq!(
            snap3.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );

        // Retained gen1 survives BOTH gen2 and gen3 and still reports Some(false).
        let retained1 = index.snapshot_for(&workers, Some(&gen1)).unwrap();
        assert!(Arc::ptr_eq(&retained1, &snap1));
        assert_eq!(
            retained1.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );

        // Unseen older gen0 must return None rather than snap3's surging generation.
        assert!(
            index.snapshot_for(&workers, Some(&gen0_unseen)).is_none(),
            "older generation not in retained cache must never return a newer generation's snapshot"
        );

        // Contended update_lock for a brand-new generation must return None rather than stale snap3.
        let gen4 = publish_worker_load(&state, &d0, load_resp(150, 0, 0));
        let _lock = index.inner.update_lock.lock();
        assert!(
            index.snapshot_for(&workers, Some(&gen4)).is_none(),
            "lock contention must never return a snapshot from a different generation"
        );
        drop(_lock);
        drop(rt_guards);
    }

    #[test]
    fn dropping_original_gen_while_covered_gen_retained_keeps_watchers_active() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-cov-p0:39660", WorkerType::Prefill);
        let unrelated = make_worker("grpc://ov-cov-u0:39661", WorkerType::Decode);
        let prefills = vec![Arc::clone(&p0)];
        registry.register(Arc::clone(&p0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        // Gen N: p0 queued=0 -> threshold=4; start saturated with in-flight=4.
        for _ in 0..4 {
            p0.increment_load();
        }
        let gen_n = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        let index = PoolOverflowIndex::new(
            &prefills,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let snap_n = index.snapshot_for(&prefills, Some(&gen_n)).unwrap();
        assert_eq!(
            snap_n.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );

        // Unrelated update N+1 reuses snap_n via `try_skip_unrelated`; then original N drops.
        let gen_n1 = publish_worker_load(&state, &unrelated, load_resp(200, 1, 0));
        let snap_n1 = index.snapshot_for(&prefills, Some(&gen_n1)).unwrap();
        assert!(Arc::ptr_eq(&snap_n1, &snap_n));
        drop(gen_n);
        drop(snap_n);

        // Pool update N+2 changes p0 threshold to 3 (queued=1). Even though original gen N dropped,
        // gen N+1 is still live so snap_n1 must remain retained with threshold-4 watcher active.
        let gen_n2 = publish_worker_load(&state, &p0, load_resp(100, 0, 1));
        let snap_n2 = index.snapshot_for(&prefills, Some(&gen_n2)).unwrap();
        assert_eq!(
            snap_n2.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );

        // Decrement load 4 -> 3: snap_n1 (threshold 4) must drop to unsaturated while snap_n2 (3) stays saturated.
        p0.decrement_load();
        assert_eq!(
            snap_n1.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false),
            "pinned snapshot reused by N+1 must still observe load decreases after N dropped"
        );
        assert_eq!(
            snap_n2.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        let looked_up = index.snapshot_for(&prefills, Some(&gen_n1)).unwrap();
        assert!(Arc::ptr_eq(&looked_up, &snap_n1));
        assert_eq!(
            looked_up.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
    }

    #[test]
    fn nonblocking_drain_defers_overflow_refresh_when_worker_lock_contended() {
        use crate::runtime::PoolRoutingSummary;

        let d0 = make_worker("grpc://ov-nb-d0:39670", WorkerType::Decode);
        let d1 = make_worker("grpc://ov-nb-d1:39671", WorkerType::Decode);
        let workers = vec![Arc::clone(&d0), Arc::clone(&d1)];
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for w in &workers {
            registry.register(Arc::clone(w)).unwrap();
        }
        let rt0 = d0.runtime_state().expect("BasicWorker runtime");

        // Hold routing_summaries raw on d0 only so `from_workers` queues `PendingObserver::Overflow`
        // for index 0 while index 1 attaches immediately.
        let raw_guard = rt0.lock_routing_summaries_raw_for_test();
        let roster = PoolOverflowRoster::from_workers(&workers).unwrap();
        assert_eq!(roster.flags.pending_init.load(Ordering::Acquire), 1);

        let index = PoolOverflowIndex::from_roster(
            &roster,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let loads = make_snapshot(
            &workers,
            vec![
                (d0.url().to_owned(), load_resp(800, 1, 0)),
                (d1.url().to_owned(), load_resp(800, 1, 0)),
            ],
        );
        let snap = index.snapshot_for(&workers, Some(&loads)).unwrap();
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            None
        );
        drop(raw_guard);

        // Hold `worker_lock` on both d0 and unrelated d1 while draining via registry publication
        // and checking cached placement: neither path may block on worker locks.
        let wlock0 = snap.lock_worker_for_test(0);
        let wlock1 = snap.lock_worker_for_test(1);
        let _summary = PoolRoutingSummary::from_workers(&workers);
        assert_eq!(
            roster.flags.pending_init.load(Ordering::Acquire),
            1,
            "non-blocking drain must defer refresh and keep pending_init > 0"
        );
        let cached = index.snapshot_for(&workers, Some(&loads)).unwrap();
        assert!(Arc::ptr_eq(&cached, &snap));
        assert_eq!(
            roster.flags.pending_init.load(Ordering::Acquire),
            1,
            "placement lookup must not drain deferred refreshes or block on worker locks"
        );
        assert_eq!(
            cached.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            None
        );
        drop(wlock0);

        // Draining off-path via `sync_loads` must refresh only deferred worker 0, never locking
        // unrelated worker 1 whose `worker_lock` is still held.
        let refreshes_before = snap.refresh_count();
        index.sync_loads(&loads);
        assert_eq!(
            snap.refresh_count(),
            refreshes_before + 1,
            "sync_loads must refresh exactly the one deferred worker while worker 1 stays locked"
        );
        drop(wlock1);
        assert_eq!(roster.flags.pending_init.load(Ordering::Acquire), 0);
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
    }

    #[test]
    fn coalesced_pool_changing_delta_does_not_cover_skipped_generation() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let d0 = make_worker("grpc://ov-coal-d0:39680", WorkerType::Decode);
        let unrelated = make_worker("grpc://ov-coal-other:39681", WorkerType::Prefill);
        let workers = vec![Arc::clone(&d0)];
        registry.register(Arc::clone(&d0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let gen1 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let snap1 = index.snapshot_for(&workers, Some(&gen1)).unwrap();
        assert_eq!(
            snap1.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        let builds_before = index.inner.build_count.load(Ordering::Relaxed);
        let refreshes_before = snap1.refresh_count();

        // Coalesce 800 -> 100 -> 800 without indexing gen2 (KV 100): gen3 shares snap1 via a
        // separate coverage interval with zero rebuilds or runtime refreshes while excluding gen2.
        let gen2 = publish_worker_load(&state, &d0, load_resp(100, 0, 0));
        let gen3 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let snap3 = index.snapshot_for(&workers, Some(&gen3)).unwrap();
        assert!(
            Arc::ptr_eq(&snap3, &snap1),
            "coalesced unchanged endpoints must share snapshot state via separate coverage intervals"
        );
        assert_eq!(
            index.inner.build_count.load(Ordering::Relaxed),
            builds_before
        );
        assert_eq!(snap1.refresh_count(), refreshes_before);
        assert!(snap1.covers(Some(&gen1)));
        assert!(!snap1.covers(Some(&gen2)));
        assert!(snap1.covers(Some(&gen3)));
        assert!(matches!(
            index.snapshot_for_status(&workers, Some(&gen2)),
            SnapshotLookup::Retired
        ));

        // Unrelated gen4 extends the post-gap interval [3, 4] without swallowing skipped gen2.
        let gen4_unrelated = publish_worker_load(&state, &unrelated, load_resp(50, 0, 0));
        let snap4u = index.snapshot_for(&workers, Some(&gen4_unrelated)).unwrap();
        assert!(Arc::ptr_eq(&snap4u, &snap1));
        assert_eq!(
            index.inner.build_count.load(Ordering::Relaxed),
            builds_before
        );
        assert!(!snap1.covers(Some(&gen2)));
        assert!(snap1.covers(Some(&gen4_unrelated)));

        // Advance to gen5 (KV 200) and drop gen1 while keeping gen3: gen2 must remain uncovered.
        let gen5 = publish_worker_load(&state, &d0, load_resp(200, 0, 0));
        drop(gen1);
        drop(gen4_unrelated);
        drop(snap1);
        drop(snap4u);
        let snap5 = index.snapshot_for(&workers, Some(&gen5)).unwrap();
        assert_eq!(
            snap5.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        assert!(
            index.snapshot_for(&workers, Some(&gen2)).is_none(),
            "skipped non-surging generation 2 must never match retained surging generation 3"
        );
        let retained3 = index.snapshot_for(&workers, Some(&gen3)).unwrap();
        assert!(Arc::ptr_eq(&retained3, &snap3));
        assert_eq!(
            retained3.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
    }

    #[test]
    fn pinned_snapshots_stay_bounded_and_retired_handles_revalidate() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-pin-p0:39685", WorkerType::Prefill);
        let workers = vec![Arc::clone(&p0)];
        registry.register(Arc::clone(&p0)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Prefill {
                load_threshold: 20,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();

        // Hold external handles for 14 distinct changing generations (> MAX_RETAINED_SNAPSHOTS = 8).
        let mut gens = Vec::new();
        let mut snaps = Vec::new();
        for queued in 0..14i32 {
            let gen = publish_worker_load(&state, &p0, load_resp(100, 0, queued));
            let snap = index.snapshot_for(&workers, Some(&gen)).unwrap();
            assert_eq!(
                snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                Some(false)
            );
            gens.push(gen);
            snaps.push(snap);
            assert!(
                index.inner.retained.load().len() <= MAX_RETAINED_SNAPSHOTS,
                "retained set must stay capped at MAX_RETAINED_SNAPSHOTS even with pinned handles"
            );
        }
        assert_eq!(index.inner.retained.load().len(), MAX_RETAINED_SNAPSHOTS);

        // Oldest 5 handles (indices 0..5) were evicted past the 8-gen retained ring (indices 5..13
        // retained, index 13 current) and must report None so callers fall back instead of reading
        // stale pressure state.
        for (i, snap) in snaps.iter().enumerate().take(5) {
            assert_eq!(
                snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Retired,
                "retired handle {i} must report Retired"
            );
            assert_eq!(
                snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                None,
                "retired handle {i} must invalidate pressure reads"
            );
            assert!(matches!(
                index.snapshot_for_status(&workers, Some(&gens[i])),
                SnapshotLookup::Retired
            ));
            assert!(index.snapshot_for(&workers, Some(&gens[i])).is_none());
        }
        for (i, snap) in snaps.iter().enumerate().skip(5) {
            assert_eq!(
                snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                Some(false),
                "retained/current handle {i} must remain live"
            );
        }

        // A qualifying transition refreshes only current + bounded retained (<= 1 + 8), never
        // retired handles.
        let before: Vec<usize> = snaps.iter().map(|s| s.refresh_count()).collect();
        assert!(p0.set_overloaded(true));
        let refreshed: usize = snaps
            .iter()
            .zip(&before)
            .filter(|(s, &b)| s.refresh_count() > b)
            .count();
        assert!(
            refreshed <= 1 + MAX_RETAINED_SNAPSHOTS,
            "transition refreshed {refreshed} snapshots, exceeding 1 + MAX_RETAINED_SNAPSHOTS"
        );
        for (i, (snap, &b)) in snaps.iter().zip(&before).enumerate().take(5) {
            assert_eq!(
                snap.refresh_count(),
                b,
                "retired handle {i} must not be refreshed on transitions"
            );
        }
        for (i, snap) in snaps.iter().enumerate().skip(5) {
            assert_eq!(
                snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                Some(true),
                "retained/current handle {i} must observe overload transition"
            );
        }
    }

    #[test]
    fn http_pd_routing_snapshot_skips_overflow_roster() {
        use crate::registry::RoutingPool;

        let grpc_p = make_worker("grpc://ov-pool-gp:39690", WorkerType::Prefill);
        let grpc_d = make_worker("grpc://ov-pool-gd:39691", WorkerType::Decode);
        let http_p: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new("http://ov-pool-hp:39692")
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        let http_d: Arc<dyn Worker> = Arc::new(
            <BasicWorkerBuilder>::new("http://ov-pool-hd:39693")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for w in [grpc_p, grpc_d, http_p, http_d] {
            registry.register(w).unwrap();
        }
        let snap = registry.generation("m");
        assert!(snap
            .pool_overflow_roster(RoutingPool::GrpcPrefill)
            .is_some());
        assert!(snap.pool_overflow_roster(RoutingPool::GrpcDecode).is_some());
        assert!(snap
            .pool_overflow_roster(RoutingPool::HttpPrefill)
            .is_none());
        assert!(snap.pool_overflow_roster(RoutingPool::HttpDecode).is_none());
    }

    fn two_step_decode_index(
        url: &str,
    ) -> (
        LoadState<RoutingSnapshot>,
        Vec<Arc<dyn Worker>>,
        PoolOverflowIndex,
    ) {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let workers = vec![make_worker(url, WorkerType::Decode)];
        registry.register(Arc::clone(&workers[0])).unwrap();
        let rule = OverflowSideRule::Decode {
            surge_kv_threshold_permille: 680,
            target_ceiling_permille: 450,
        };
        let index = PoolOverflowIndex::new(&workers, rule, &[]).unwrap();
        (LoadState::new(registry), workers, index)
    }

    #[test]
    fn lookups_and_updates_finish_inside_an_interval_update() {
        struct Case {
            workers: Vec<Arc<dyn Worker>>,
            index: PoolOverflowIndex,
            surging: Vec<Arc<LoadSnapshot>>,
        }
        std::thread_local! {
            static CASE: std::cell::RefCell<Option<Case>> = const { std::cell::RefCell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        let (state, workers, index) = two_step_decode_index("grpc://ov-interval-d0:39695");
        // Every report between two surging ones is skipped, so each is an interval of its own.
        let mut skipped = Vec::new();
        let mut surging = vec![publish_worker_load(
            &state,
            &workers[0],
            load_resp(800, 1, 0),
        )];
        for _ in 0..4 {
            skipped.push(publish_worker_load(
                &state,
                &workers[0],
                load_resp(100, 0, 0),
            ));
            surging.push(publish_worker_load(
                &state,
                &workers[0],
                load_resp(800, 1, 0),
            ));
        }
        let view = index.snapshot_for(&workers, Some(&surging[0])).unwrap();
        assert!(index.snapshot_for(&workers, Some(&surging[1])).is_some());

        CASE.set(Some(Case {
            workers: workers.clone(),
            index: PoolOverflowIndex {
                inner: Arc::clone(&index.inner),
            },
            surging: surging.clone(),
        }));
        INTERVAL_SWAP_HOOK.set(Some(|| {
            // Once: the update started below comes through here too.
            let Some(case) = CASE.take() else { return };
            let read = |at: usize| {
                let found = case
                    .index
                    .snapshot_for(&case.workers, Some(&case.surging[at]));
                assert!(found.is_some(), "surging report {at}");
            };
            read(0);
            let (from, to) = (&case.surging[2], &case.surging[3]);
            let view = case.index.inner.snapshot.load_full().unwrap();
            let sequence = to.stream_sequence().1;
            assert!(from.stream_sequence().1 < sequence);
            assert!(view.record_extra_interval(sequence, sequence, to));
            // `latest_sequence` is now `surging[3]`, so `read(1)` exercises `extra_intervals`.
            read(1);
            read(3);
            RAN.set(true);
        }));
        let found = index.snapshot_for(&workers, Some(&surging[2]));
        INTERVAL_SWAP_HOOK.set(None);
        assert!(RAN.get(), "the update was interrupted");
        assert!(found.is_some_and(|found| Arc::ptr_eq(&found, &view)));
        // Advance `latest_sequence` past `surging[3]` so `covers` must consult `extra_intervals`.
        let after = index.snapshot_for(&workers, Some(&surging[4]));
        assert!(after.is_some_and(|after| Arc::ptr_eq(&after, &view)));
        assert!(surging.iter().all(|loads| view.covers(Some(loads))));
        assert!(!skipped.iter().any(|loads| view.covers(Some(loads))));
        assert!(
            view.coverage
                .load()
                .sources
                .iter()
                .any(|&(seq, _)| seq == surging[3].stream_sequence().1),
            "nested writer's source handle must survive outer CAS retry"
        );
        let surging4_seq = surging[4].stream_sequence().1;
        let _later = publish_worker_load(&state, &workers[0], load_resp(100, 0, 0));
        drop(surging.pop());
        assert_eq!(
            PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
                .map(|l| l.stream_sequence().1),
            Some(surging4_seq),
            "latest covered generation remains live for feedless retry"
        );
    }

    #[test]
    fn a_full_interval_list_takes_only_what_extends_it() {
        let full: Vec<(u64, u64)> = (0..MAX_EXTRA_COVERAGE_INTERVALS as u64)
            .map(|at| (10 * at + 10, 10 * at + 12))
            .collect();
        assert_eq!(with_interval(&full, 15, 16), None);
        let grown = with_interval(&full, 13, 13).unwrap();
        assert_eq!((grown.len(), grown[0]), (full.len(), (10, 13)));
        let joined = with_interval(&full, 13, 28).unwrap();
        assert_eq!((joined.len(), joined[0]), (full.len() - 1, (10, 28)));
        assert_eq!(joined[1..], full[2..]);
        assert_eq!(
            with_interval(&full[..1], 1, 2),
            Some(vec![(1, 2), (10, 12)])
        );
        assert_eq!(with_interval(&full[..1], 1, 40), Some(vec![(1, 40)]));
    }

    #[test]
    fn next_pair_loads_returns_the_newest_covered_report_of_the_view() {
        let (state, workers, index) = two_step_decode_index("grpc://ov-newest-d0:39696");
        let publish = |kv| publish_worker_load(&state, &workers[0], load_resp(kv, 1, 0));
        let newest = || {
            PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
                .map(|loads| loads.stream_sequence().1)
        };
        let first = publish(800);
        assert!(index.snapshot_for(&workers, Some(&first)).is_some());
        let _skipped = publish(100);
        let second = publish(800);
        let second_seq = second.stream_sequence().1;
        assert!(index.snapshot_for(&workers, Some(&second)).is_some());
        assert_eq!(newest(), Some(second_seq), "`first` is held too");
        let _later = publish(100);
        drop(second);
        // The live view retains its newest covered generation internally for feedless retries.
        assert_eq!(newest(), Some(second_seq));
        drop(first);
    }

    #[test]
    fn interior_generation_match_is_tracked_for_next_pair_loads() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-interior-d{i}:{}", 39700 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-interior-other:39750", WorkerType::Prefill);
        for w in &decodes {
            registry.register(Arc::clone(w)).unwrap();
        }
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let mut gen1 = state.snapshot();
        for w in &decodes {
            gen1 = publish_worker_load(&state, w, load_resp(800, 1, 0));
        }
        let gen2 = publish_worker_load(&state, &decodes[0], load_resp(900, 1, 0));
        let gen3 = publish_worker_load(&state, &decodes[0], load_resp(800, 1, 0));
        let gen4 = publish_worker_load(&state, &unrelated, load_resp(100, 0, 0));
        let gen5 = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));

        let index = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let prefill_index = PoolOverflowIndex::new(
            std::slice::from_ref(&unrelated),
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let s1 = index.snapshot_for(&decodes, Some(&gen1)).unwrap();
        let s3 = index.snapshot_for(&decodes, Some(&gen3)).unwrap();
        let s5 = index.snapshot_for(&decodes, Some(&gen5)).unwrap();
        let s4 = index.snapshot_for(&decodes, Some(&gen4)).unwrap();
        assert!(Arc::ptr_eq(&s1, &s3));
        assert!(Arc::ptr_eq(&s1, &s5));
        assert!(Arc::ptr_eq(&s1, &s4));
        assert!(prefill_index
            .snapshot_for(std::slice::from_ref(&unrelated), Some(&gen4))
            .is_some());

        let gen5_seq = gen5.stream_sequence().1;
        let _gen6 = publish_worker_load(&state, &unrelated, load_resp(300, 0, 0));
        drop((gen3, gen5, s3, s5));
        assert!(matches!(
            index.snapshot_for_status(&decodes, Some(&gen2)),
            SnapshotLookup::Retired
        ));
        let current = PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
            .expect("latest covered generation remains live");
        assert_eq!(current.stream_sequence().1, gen5_seq);
        assert!(PoolOverflowIndex::is_newer_loads(&current, &gen2));

        // When prefill cannot accept gen5 (locked while building), interior gen4 is discovered.
        let _lock = prefill_index.inner.update_lock.lock();
        let mutually_usable =
            PoolOverflowIndex::next_pair_loads(Some(&prefill_index), Some(&index), Some(&gen2))
                .expect("interior gen4 is still live and covered by both pools");
        assert_eq!(
            mutually_usable.stream_sequence().1,
            gen4.stream_sequence().1,
            "interior match gen4 must be tracked in coverage.sources for peer filtering"
        );
        drop((_lock, gen1, gen4));
    }

    #[test]
    fn pinned_unrelated_reports_stay_single_view_and_bound_source_tracking() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let d0 = make_worker("grpc://ov-boundsrc-d0:39760", WorkerType::Decode);
        let unrelated = make_worker("grpc://ov-boundsrc-other:39761", WorkerType::Prefill);
        let workers = vec![Arc::clone(&d0)];
        registry.register(Arc::clone(&d0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let first = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let mut pinned = vec![first];
        let first_snap = index.snapshot_for(&workers, Some(&pinned[0])).unwrap();
        let refreshes_before = first_snap.refresh_count();
        let total = MAX_COVERED_SOURCES * (MAX_RETAINED_SNAPSHOTS + 2);
        for step in 1..=total {
            let next = publish_worker_load(
                &state,
                &unrelated,
                load_resp(100 + (step % 500) as u16, 0, 0),
            );
            let snap = index.snapshot_for(&workers, Some(&next)).unwrap();
            assert!(
                snap.coverage.load().sources.len() <= MAX_COVERED_SOURCES,
                "tracked sources grew unbounded to {}",
                snap.coverage.load().sources.len()
            );
            assert!(
                Arc::ptr_eq(&snap, &first_snap),
                "unrelated updates must stay on the single view in O(1)"
            );
            assert!(index.inner.retained.load().is_empty());
            pinned.push(next);
        }
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);
        assert_eq!(first_snap.refresh_count(), refreshes_before);
        // Both the origin report and interior reports stay matched on the single view in O(1).
        for idx in [0usize, total / 2] {
            let s = index.snapshot_for(&workers, Some(&pinned[idx])).unwrap();
            assert!(Arc::ptr_eq(&s, &first_snap));
            assert_eq!(
                s.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
        }
        // Even after dropping every newer pinned report, the view's retained latest generation
        // keeps feedless retries working past source-tracking truncation.
        let newest_seq = pinned.last().unwrap().stream_sequence().1;
        assert_eq!(
            PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
                .map(|l| l.stream_sequence().1),
            Some(newest_seq)
        );
        let _later = publish_worker_load(&state, &unrelated, load_resp(999, 0, 0));
        let kept_old = pinned.swap_remove(1);
        drop(pinned);
        assert_eq!(
            PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
                .map(|l| l.stream_sequence().1),
            Some(newest_seq)
        );
        drop(kept_old);
    }

    #[test]
    fn unrelated_updates_past_source_cap_preserve_verified_intermediate_generations() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-interm-d{i}:{}", 39780 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-interm-p0:39820", WorkerType::Prefill);
        for w in &decodes {
            registry.register(Arc::clone(w)).unwrap();
        }
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let mut g1 = state.snapshot();
        for w in &decodes {
            g1 = publish_worker_load(&state, w, load_resp(800, 1, 0));
        }
        let index = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let first_snap = index.snapshot_for(&decodes, Some(&g1)).unwrap();
        let refreshes_before = first_snap.refresh_count();
        let mut pinned = vec![g1];
        for step in 1..MAX_COVERED_SOURCES {
            let g = publish_worker_load(&state, &unrelated, load_resp(100 + step as u16, 0, 0));
            let s = index.snapshot_for(&decodes, Some(&g)).unwrap();
            assert!(Arc::ptr_eq(&s, &first_snap));
            pinned.push(g);
        }
        let g_mid = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));
        let g_tail = publish_worker_load(&state, &unrelated, load_resp(201, 0, 0));
        let s_tail = index.snapshot_for(&decodes, Some(&g_tail)).unwrap();
        assert!(Arc::ptr_eq(&s_tail, &first_snap));
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);
        assert_eq!(first_snap.refresh_count(), refreshes_before);

        let g_tail_seq = g_tail.stream_sequence().1;
        let _g_later = publish_worker_load(&state, &unrelated, load_resp(202, 0, 0));
        drop((g_tail, s_tail));
        let s_mid = index
            .snapshot_for(&decodes, Some(&g_mid))
            .expect("verified intermediate generation must stay covered past source cap");
        assert!(Arc::ptr_eq(&s_mid, &first_snap));
        assert_eq!(
            s_mid.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        assert_eq!(
            PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
                .map(|l| l.stream_sequence().1),
            Some(g_tail_seq)
        );
        drop(pinned);
    }

    #[test]
    fn full_source_list_matches_covered_interior_without_retiring() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let d0 = make_worker("grpc://ov-intcap-d0:39770", WorkerType::Decode);
        let unrelated = make_worker("grpc://ov-intcap-other:39771", WorkerType::Prefill);
        let workers = vec![Arc::clone(&d0)];
        registry.register(Arc::clone(&d0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let mut gens = vec![publish_worker_load(&state, &d0, load_resp(800, 1, 0))];
        for step in 1..=(MAX_COVERED_SOURCES + 2) {
            gens.push(publish_worker_load(
                &state,
                &unrelated,
                load_resp(100 + step as u16, 0, 0),
            ));
        }
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let view = index.snapshot_for(&workers, Some(&gens[0])).unwrap();
        let refreshes_before = view.refresh_count();
        for g in gens.iter().take(MAX_COVERED_SOURCES - 1).skip(1) {
            let s = index.snapshot_for(&workers, Some(g)).unwrap();
            assert!(Arc::ptr_eq(&s, &view));
        }
        let tail = &gens[MAX_COVERED_SOURCES];
        let s_tail = index.snapshot_for(&workers, Some(tail)).unwrap();
        assert!(Arc::ptr_eq(&s_tail, &view));
        assert_eq!(view.coverage.load().sources.len(), MAX_COVERED_SOURCES);

        let interior = &gens[MAX_COVERED_SOURCES - 1];
        let matched = index
            .snapshot_for(&workers, Some(interior))
            .expect("covered interior generation must match directly without retiring");
        assert!(Arc::ptr_eq(&matched, &view));
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);
        assert_eq!(view.refresh_count(), refreshes_before);
        assert_eq!(
            matched.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );

        // Also cover a full retained view after `current` moves to a changed pool load.
        let changed = publish_worker_load(&state, &d0, load_resp(100, 0, 0));
        let cur = index.snapshot_for(&workers, Some(&changed)).unwrap();
        assert_eq!(
            cur.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        let matched_ret = index
            .snapshot_for(&workers, Some(interior))
            .expect("full retained view must match interior directly without replacing current");
        assert!(Arc::ptr_eq(&matched_ret, &view));
        assert_eq!(
            matched_ret.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&workers, Some(&changed)).unwrap(),
            &cur
        ));
    }

    #[test]
    fn next_pair_loads_chooses_newest_mutually_usable_generation() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-pair-p0:39830", WorkerType::Prefill);
        let d0 = make_worker("grpc://ov-pair-d0:39831", WorkerType::Decode);
        registry.register(Arc::clone(&p0)).unwrap();
        registry.register(Arc::clone(&d0)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let g1 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let g2 = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        let _g3_d = publish_worker_load(&state, &d0, load_resp(900, 1, 0));
        let g3 = publish_worker_load(&state, &p0, load_resp(150, 0, 0));
        let _g4_d = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let g4 = publish_worker_load(&state, &p0, load_resp(200, 0, 0));

        let prefill = PoolOverflowIndex::new(
            std::slice::from_ref(&p0),
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let decode = PoolOverflowIndex::new(
            std::slice::from_ref(&d0),
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        for g in [&g2, &g3] {
            assert!(prefill
                .snapshot_for(std::slice::from_ref(&p0), Some(g))
                .is_some());
        }
        for g in [&g2, &g4] {
            assert!(decode
                .snapshot_for(std::slice::from_ref(&d0), Some(g))
                .is_some());
        }
        let _g5 = publish_worker_load(&state, &p0, load_resp(250, 0, 0));
        drop(g4);

        // Hold prefill's update lock so g4 (which changes prefill) cannot be accepted on prefill;
        // g3 is retired on decode, so next_pair_loads must select mutually usable g2.
        let _lock = prefill.inner.update_lock.lock();
        let chosen = PoolOverflowIndex::next_pair_loads(Some(&prefill), Some(&decode), Some(&g1))
            .expect("g2 is usable by both pools");
        assert_eq!(
            chosen.stream_sequence().1,
            g2.stream_sequence().1,
            "must skip g4 (blocked on prefill) and g3 (retired on decode) and pick g2"
        );
        drop((_lock, g1, g2, g3));
    }

    #[test]
    fn source_published_in_extra_interval_cas_is_immediately_matched() {
        struct Case {
            workers: Vec<Arc<dyn Worker>>,
            index: PoolOverflowIndex,
            gen3: Arc<LoadSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::RefCell<Option<Case>> = const { std::cell::RefCell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        let (state, workers, index) = two_step_decode_index("grpc://ov-casvis-d0:39840");
        let gen1 = publish_worker_load(&state, &workers[0], load_resp(800, 1, 0));
        let _gen2 = publish_worker_load(&state, &workers[0], load_resp(100, 0, 0));
        let gen3 = publish_worker_load(&state, &workers[0], load_resp(800, 1, 0));
        let view = index.snapshot_for(&workers, Some(&gen1)).unwrap();

        CASE.set(Some(Case {
            workers: workers.clone(),
            index: PoolOverflowIndex {
                inner: Arc::clone(&index.inner),
            },
            gen3: Arc::clone(&gen3),
        }));
        AFTER_INTERVAL_CAS_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            // `update_lock` is still held and `has_extra_intervals` / `latest_sequence` are not
            // updated yet, yet `next_pair_loads` already sees `gen3`.
            let selected = PoolOverflowIndex::next_pair_loads(None, Some(&case.index), None)
                .expect("gen3 published in CAS");
            assert_eq!(selected.stream_sequence().1, case.gen3.stream_sequence().1);
            assert!(
                matches!(
                    case.index
                        .snapshot_for_status(&case.workers, Some(&selected)),
                    SnapshotLookup::Matched(_)
                ),
                "source exposed by CAS must match immediately without hitting Unavailable"
            );
            RAN.set(true);
        }));
        let matched = index.snapshot_for(&workers, Some(&gen3)).unwrap();
        AFTER_INTERVAL_CAS_HOOK.set(None);
        assert!(RAN.get(), "after-CAS hook must run");
        assert!(Arc::ptr_eq(&matched, &view));
    }

    #[test]
    fn dead_current_view_does_not_displace_live_retained_view_on_sync_or_lookup() {
        for use_sync in [true, false] {
            let (state, workers, index) = two_step_decode_index(&format!(
                "grpc://ov-deadcur-d0:{}",
                if use_sync { 39850 } else { 39851 }
            ));
            let mut live_gens = Vec::new();
            for step in 0..MAX_RETAINED_SNAPSHOTS {
                let g = publish_worker_load(
                    &state,
                    &workers[0],
                    load_resp(100 + step as u16 * 10, 0, 0),
                );
                assert!(index.snapshot_for(&workers, Some(&g)).is_some());
                live_gens.push(g);
            }
            // Publish a 9th view whose `LoadSnapshot` and view handle are then dropped so `current`
            // is dead while all 8 retained views remain live.
            let dead_gen = publish_worker_load(&state, &workers[0], load_resp(500, 0, 0));
            let dead_view = index.snapshot_for(&workers, Some(&dead_gen)).unwrap();
            let dead_weak = Arc::downgrade(&dead_view);
            let next_gen = publish_worker_load(&state, &workers[0], load_resp(600, 0, 0));
            drop((dead_gen, dead_view));

            if use_sync {
                index.sync_loads(&next_gen);
            } else {
                assert!(index.snapshot_for(&workers, Some(&next_gen)).is_some());
            }
            assert!(
                dead_weak.upgrade().is_none(),
                "dead current view must be evicted rather than counted as an external reader"
            );
            for (i, g) in live_gens.iter().enumerate() {
                assert!(
                    matches!(
                        index.snapshot_for_status(&workers, Some(g)),
                        SnapshotLookup::Matched(_)
                    ),
                    "live retained generation {i} must not be displaced by dead current view"
                );
            }
        }
    }

    #[test]
    fn contended_update_lock_returns_covered_template_instead_of_unavailable() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-contend-d{i}:{}", 39860 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-contend-p0:39900", WorkerType::Prefill);
        for w in &decodes {
            registry.register(Arc::clone(w)).unwrap();
        }
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let mut g1 = state.snapshot();
        for w in &decodes {
            g1 = publish_worker_load(&state, w, load_resp(800, 1, 0));
        }
        let mut gens = vec![g1];
        for step in 1..=(MAX_COVERED_SOURCES + 2) {
            gens.push(publish_worker_load(
                &state,
                &unrelated,
                load_resp(100 + step as u16, 0, 0),
            ));
        }
        let index = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let view = index.snapshot_for(&decodes, Some(&gens[0])).unwrap();
        for g in gens.iter().take(MAX_COVERED_SOURCES - 1).skip(1) {
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(g)).unwrap(),
                &view
            ));
        }
        // Skip `gens[MAX_COVERED_SOURCES - 1]` and pin `gens[MAX_COVERED_SOURCES]` to fill all
        // `MAX_COVERED_SOURCES` source slots on `view`.
        let g16 = &gens[MAX_COVERED_SOURCES - 1];
        let g17 = &gens[MAX_COVERED_SOURCES];
        let g18 = &gens[MAX_COVERED_SOURCES + 1];
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&decodes, Some(g17)).unwrap(),
            &view
        ));
        assert_eq!(view.coverage.load().sources.len(), MAX_COVERED_SOURCES);

        let _lock = index.inner.update_lock.lock();
        let matched_interior = match index.snapshot_for_status(&decodes, Some(g16)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("contended covered interior lookup must match template, got {other:?}"),
        };
        assert!(Arc::ptr_eq(&matched_interior, &view));
        assert_eq!(
            matched_interior.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );

        let matched_forward = match index.snapshot_for_status(&decodes, Some(g18)) {
            SnapshotLookup::Matched(snap) => snap,
            other => {
                panic!("contended unchanged forward lookup must match template, got {other:?}")
            }
        };
        assert!(Arc::ptr_eq(&matched_forward, &view));
        assert_eq!(
            matched_forward.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        drop(_lock);

        // Synchronize a decode-changing generation before `g18` is looked up uncontended:
        // because the contended forward lookup published verified coverage through `g18`,
        // still-pinned `g18` must remain covered (not `Retired`) and report surging pressure.
        let g19 = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        index.sync_loads(&g19);
        let after_g18 = match index.snapshot_for_status(&decodes, Some(g18)) {
            SnapshotLookup::Matched(snap) => snap,
            other => {
                panic!("contended forward G18 must survive decode-changing sync, got {other:?}")
            }
        };
        assert!(Arc::ptr_eq(&after_g18, &view));
        assert_eq!(
            after_g18.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        // Uncontended lookup of G16 matches the retained view directly with zero extra builds.
        let matched_g16 = index.snapshot_for(&decodes, Some(g16)).unwrap();
        assert!(Arc::ptr_eq(&matched_g16, &view));
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 2);
        drop((
            matched_interior,
            matched_forward,
            after_g18,
            matched_g16,
            g19,
        ));

        // Repeat contended forward lookup when `has_extra_intervals == true` (after a coalesced gap).
        let gap_index = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let e1 = publish_worker_load(&state, &decodes[0], load_resp(800, 1, 0));
        let _e2 = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        let e3 = publish_worker_load(&state, &decodes[0], load_resp(800, 1, 0));
        let e_view = gap_index.snapshot_for(&decodes, Some(&e1)).unwrap();
        assert!(Arc::ptr_eq(
            &gap_index.snapshot_for(&decodes, Some(&e3)).unwrap(),
            &e_view
        ));
        let mut e_gens = vec![e1, e3];
        for step in 2..MAX_COVERED_SOURCES {
            let g = publish_worker_load(&state, &unrelated, load_resp(300 + step as u16, 0, 0));
            assert!(Arc::ptr_eq(
                &gap_index.snapshot_for(&decodes, Some(&g)).unwrap(),
                &e_view
            ));
            e_gens.push(g);
        }
        assert_eq!(e_view.coverage.load().sources.len(), MAX_COVERED_SOURCES);
        let e_forward = publish_worker_load(&state, &unrelated, load_resp(400, 0, 0));
        let _gap_lock = gap_index.inner.update_lock.lock();
        let e_matched = match gap_index.snapshot_for_status(&decodes, Some(&e_forward)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("contended extra-interval forward lookup must match, got {other:?}"),
        };
        assert!(Arc::ptr_eq(&e_matched, &e_view));
        drop((_gap_lock, e_matched));
        let e_changed = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        gap_index.sync_loads(&e_changed);
        let e_after = match gap_index.snapshot_for_status(&decodes, Some(&e_forward)) {
            SnapshotLookup::Matched(snap) => snap,
            other => {
                panic!("extra-interval contended forward lookup must survive sync, got {other:?}")
            }
        };
        assert_eq!(
            e_after.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        drop((e_gens, e_forward, e_changed, e_after));
    }

    #[test]
    fn verified_interior_generation_survives_pool_update_in_spare_retention_slot() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let d0 = make_worker("grpc://ov-spare-d0:39920", WorkerType::Decode);
        let unrelated = make_worker("grpc://ov-spare-p0:39921", WorkerType::Prefill);
        let workers = vec![Arc::clone(&d0)];
        registry.register(Arc::clone(&d0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let g1 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let g2 = publish_worker_load(&state, &unrelated, load_resp(100, 0, 0));
        let g3 = publish_worker_load(&state, &unrelated, load_resp(150, 0, 0));
        let g4 = publish_worker_load(&state, &d0, load_resp(100, 0, 0));

        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let s1 = index.snapshot_for(&workers, Some(&g1)).unwrap();
        let s3 = index.snapshot_for(&workers, Some(&g3)).unwrap();
        assert!(Arc::ptr_eq(&s1, &s3));
        // Drop G1, G3, and view handles while retaining only skipped interior G2.
        drop((g1, g3, s1, s3));

        // Synchronize pool-changing G4 and then drop G4.
        index.sync_loads(&g4);
        let _g5 = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));
        drop(g4);

        let s2 = index
            .snapshot_for(&workers, Some(&g2))
            .expect("verified span for G1..=G3 must survive in spare retention slot");
        assert_eq!(
            s2.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );

        // Verified spans in spare slots must never displace known live retained views.
        let mut live_gens = Vec::new();
        for step in 0..MAX_RETAINED_SNAPSHOTS {
            let g = publish_worker_load(&state, &d0, load_resp(200 + step as u16 * 10, 0, 0));
            assert!(index.snapshot_for(&workers, Some(&g)).is_some());
            live_gens.push(g);
        }
        // Create an unreferenced verified span as current, then advance to a new generation.
        let span_a = publish_worker_load(&state, &d0, load_resp(750, 1, 0));
        let span_b = publish_worker_load(&state, &unrelated, load_resp(250, 0, 0));
        let span_view = index.snapshot_for(&workers, Some(&span_a)).unwrap();
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&workers, Some(&span_b)).unwrap(),
            &span_view
        ));
        let span_weak = Arc::downgrade(&span_view);
        let latest = publish_worker_load(&state, &d0, load_resp(760, 1, 0));
        drop((span_a, span_b, span_view));
        index.sync_loads(&latest);
        assert!(
            span_weak.upgrade().is_none(),
            "dead verified span must not displace 8 live retained views"
        );
        for (i, g) in live_gens.iter().enumerate() {
            assert!(
                matches!(
                    index.snapshot_for_status(&workers, Some(g)),
                    SnapshotLookup::Matched(_)
                ),
                "live retained view {i} must survive"
            );
        }
        drop((g2, s2, latest));
    }

    #[test]
    fn alternating_no_load_and_generation_lookups_reuse_views_and_track_runtime_changes() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-noload-p0:39930", WorkerType::Prefill);
        let unrelated = make_worker("grpc://ov-noload-d0:39931", WorkerType::Decode);
        let workers = vec![Arc::clone(&p0)];
        registry.register(Arc::clone(&p0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();

        let n0 = index.snapshot_for(&workers, None).unwrap();
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);
        assert!(n0.covers(None));
        drop(n0);

        let g1 = publish_worker_load(&state, &p0, load_resp(100, 0, 2));
        let s1 = index.snapshot_for(&workers, Some(&g1)).unwrap();
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 2);
        drop(s1);

        // Alternating `None` and unrelated `Some` generations must hit cached views with zero
        // rebuilds.
        for step in 0..6 {
            let n = index.snapshot_for(&workers, None).unwrap();
            assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 2);
            drop(n);
            let g = publish_worker_load(&state, &unrelated, load_resp(100 + step * 10, 0, 0));
            let s = index.snapshot_for(&workers, Some(&g)).unwrap();
            assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 2);
            assert!(s.covers(Some(&g)));
            drop((g, s));
        }

        // Fill all 8 retained slots + current with live generations whose queued counts alternate
        // between 1 (threshold 3) and 4 (threshold 0), so ONLY the no-load watcher supplies
        // threshold 4 for the 3->4 crossing below.
        let mut live_gens = Vec::new();
        for step in 0..=(MAX_RETAINED_SNAPSHOTS as i32) {
            let queued = if step % 2 == 0 { 1 } else { 4 };
            let g = publish_worker_load(&state, &p0, load_resp(100, 0, queued));
            assert!(index.snapshot_for(&workers, Some(&g)).is_some());
            live_gens.push(g);
        }
        let builds_before = index.inner.build_count.load(Ordering::Relaxed);
        let no_load = index.snapshot_for(&workers, None).unwrap();
        assert_eq!(
            index.inner.build_count.load(Ordering::Relaxed),
            builds_before
        );
        for (i, g) in live_gens.iter().enumerate() {
            assert!(
                matches!(
                    index.snapshot_for_status(&workers, Some(g)),
                    SnapshotLookup::Matched(_)
                ),
                "reusable no-load lookup must not displace live generation {i}"
            );
        }

        // Runtime load and routing changes must still update the reusable no-load snapshot even
        // after `Some(loads)` updates changed queued thresholds on `p0`.
        assert_eq!(
            no_load.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        reset_overflow_load_slow_calls_for_test();
        p0.increment_load();
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 0);
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        assert_eq!(
            no_load.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 2);
        assert_eq!(
            no_load.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true),
            "no-load view must observe runtime load crossing load_threshold=4"
        );
        p0.decrement_load();
        assert_eq!(
            no_load.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        assert!(p0.set_overloaded(true));
        assert_eq!(
            no_load.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        assert!(p0.set_overloaded(false));
        assert!(p0.set_stall(Some(StallReason::Unreachable)));
        assert_eq!(
            no_load.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        assert!(p0.set_stall(None));

        // Decode `None` stays at `(0, 0, 0)` while `Some(loads)` reflects surging pool load.
        let decode_index = PoolOverflowIndex::new(
            std::slice::from_ref(&unrelated),
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let d_none = decode_index
            .snapshot_for(std::slice::from_ref(&unrelated), None)
            .unwrap();
        assert_eq!(
            d_none.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        let d_surge = publish_worker_load(&state, &unrelated, load_resp(800, 1, 0));
        let d_some = decode_index
            .snapshot_for(std::slice::from_ref(&unrelated), Some(&d_surge))
            .unwrap();
        assert_eq!(
            d_some.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        assert!(Arc::ptr_eq(
            &decode_index
                .snapshot_for(std::slice::from_ref(&unrelated), None)
                .unwrap(),
            &d_none
        ));
        assert_eq!(decode_index.inner.build_count.load(Ordering::Relaxed), 2);
        drop(live_gens);
    }

    #[test]
    fn retained_verified_spans_keep_non_boundary_prefill_dispatches_off_slow_path() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-bitmask-p0:39985", WorkerType::Prefill);
        let unrelated = make_worker("grpc://ov-bitmask-d0:39986", WorkerType::Decode);
        let workers = vec![Arc::clone(&p0)];
        registry.register(Arc::clone(&p0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();

        // Publish queued=0, 1, 2 (thresholds 4, 3, 2), each extended by a decode report so all
        // three become verified-span views retained in spare slots even after handles drop.
        for queued in 0..3i32 {
            let gp = publish_worker_load(&state, &p0, load_resp(100, 0, queued));
            index.sync_loads(&gp);
            let gd = publish_worker_load(&state, &unrelated, load_resp(100 + queued as u16, 0, 0));
            index.sync_loads(&gd);
        }
        assert_eq!(index.inner.retained.load().len(), 2);

        // With 3 distinct thresholds {2, 3, 4} active in the 64-bit watch mask, non-boundary
        // dispatches (0->1 and 4->5->6->5->4) must never enter `notify_overflow_load_slow`.
        reset_overflow_load_slow_calls_for_test();
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 0);
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 2);
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 3);
        p0.increment_load();
        p0.increment_load();
        p0.decrement_load();
        p0.decrement_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 3);

        // Anchored 31-bit window handles arbitrary thresholds (e.g. 70): every non-crossing step
        // 0->69 stays at 0 slow calls, only 69->70 crosses, and steps above 70 stay at 0 too.
        let p_hi = make_worker("grpc://ov-bitmask-p1:39987", WorkerType::Prefill);
        registry.register(Arc::clone(&p_hi)).unwrap();
        let hi_workers = vec![Arc::clone(&p_hi)];
        let hi_index = PoolOverflowIndex::new(
            &hi_workers,
            OverflowSideRule::Prefill {
                load_threshold: 70,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let g_hi = publish_worker_load(&state, &p_hi, load_resp(100, 0, 0));
        let hi_snap = hi_index.snapshot_for(&hi_workers, Some(&g_hi)).unwrap();
        reset_overflow_load_slow_calls_for_test();
        for _ in 0..69 {
            p_hi.increment_load();
        }
        assert_eq!(overflow_load_slow_calls_for_test(), 0);
        assert_eq!(
            hi_snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        p_hi.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        assert_eq!(
            hi_snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        p_hi.increment_load();
        p_hi.increment_load();
        p_hi.decrement_load();
        p_hi.decrement_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);

        // Direct 62-bit exact mask handles wide spreads <= 62 with zero fallback notifications:
        // {40, 4} (queued=0 and queued=36 at threshold=40) and {13, 46} (queued=2 and queued=35 at
        // threshold=48).
        for (port, threshold, lo_q, hi_q) in [(39989, 40u32, 0i32, 36i32), (39990, 48, 2, 35)] {
            let pw = make_worker(&format!("grpc://ov-direct-p:{port}"), WorkerType::Prefill);
            registry.register(Arc::clone(&pw)).unwrap();
            let ws = vec![Arc::clone(&pw)];
            let idx = PoolOverflowIndex::new(
                &ws,
                OverflowSideRule::Prefill {
                    load_threshold: threshold,
                    target_ceiling_permille: 650,
                },
                &[],
            )
            .unwrap();
            let g_hi = publish_worker_load(&state, &pw, load_resp(100, 0, lo_q));
            let s_hi = idx.snapshot_for(&ws, Some(&g_hi)).unwrap();
            let g_lo = publish_worker_load(&state, &pw, load_resp(100, 0, hi_q));
            let s_lo = idx.snapshot_for(&ws, Some(&g_lo)).unwrap();
            let t_lo = (threshold as i32 - hi_q) as usize;
            let t_hi = (threshold as i32 - lo_q) as usize;

            reset_overflow_load_slow_calls_for_test();
            // Non-crossing 0->1->0 stays completely off the slow path.
            pw.increment_load();
            pw.decrement_load();
            assert_eq!(overflow_load_slow_calls_for_test(), 0);
            for _ in 0..(t_lo - 1) {
                pw.increment_load();
            }
            assert_eq!(overflow_load_slow_calls_for_test(), 0);
            pw.increment_load();
            assert_eq!(overflow_load_slow_calls_for_test(), 1);
            assert_eq!(
                s_lo.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                Some(true)
            );
            assert_eq!(
                s_hi.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                Some(false)
            );
            for _ in t_lo..(t_hi - 1) {
                pw.increment_load();
            }
            assert_eq!(overflow_load_slow_calls_for_test(), 1);
            pw.increment_load();
            assert_eq!(overflow_load_slow_calls_for_test(), 2);
            assert_eq!(
                s_hi.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                Some(true)
            );
            pw.increment_load();
            assert_eq!(overflow_load_slow_calls_for_test(), 2);
            drop((g_hi, g_lo, s_hi, s_lo));
        }

        // Two watchers with far-apart anchors (4 and 128) on the same worker: anchored+outlier
        // encoding tracks BOTH 4 (outlier) and 128 (anchor) exactly with 0 false slow calls across
        // the entire range 0..129.
        let p_dual = make_worker("grpc://ov-bitmask-p2:39988", WorkerType::Prefill);
        registry.register(Arc::clone(&p_dual)).unwrap();
        let dual_workers = vec![Arc::clone(&p_dual)];
        let lo_idx = PoolOverflowIndex::new(
            &dual_workers,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let hi_idx = PoolOverflowIndex::new(
            &dual_workers,
            OverflowSideRule::Prefill {
                load_threshold: 128,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let g_dual = publish_worker_load(&state, &p_dual, load_resp(100, 0, 0));
        let lo_snap = lo_idx.snapshot_for(&dual_workers, Some(&g_dual)).unwrap();
        let hi_snap2 = hi_idx.snapshot_for(&dual_workers, Some(&g_dual)).unwrap();
        reset_overflow_load_slow_calls_for_test();
        for _ in 0..3 {
            p_dual.increment_load();
        }
        assert_eq!(overflow_load_slow_calls_for_test(), 0);
        p_dual.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        assert_eq!(
            lo_snap.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        assert_eq!(
            hi_snap2.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        for _ in 4..127 {
            p_dual.increment_load();
        }
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        p_dual.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 2);
        assert_eq!(
            hi_snap2.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        p_dual.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 2);

        // Lower load back to 4 before dropping `lo_idx` so the dead watcher is pruned lazily on
        // the `4 -> 3` crossing and subsequent `3 -> 4` crossings stay on the fast path.
        for _ in 0..125 {
            p_dual.decrement_load();
        }
        assert_eq!(p_dual.load(), 4);
        drop((lo_snap, lo_idx));
        reset_overflow_load_slow_calls_for_test();
        p_dual.decrement_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        p_dual.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        drop((hi_snap2, hi_idx, g_dual));
    }

    #[test]
    fn inexact_watch_word_still_updates_per_watcher_threshold_list() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-inexact-p0:40250", WorkerType::Prefill);
        let workers = vec![Arc::clone(&p0)];
        registry.register(Arc::clone(&p0)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Prefill {
                load_threshold: 100,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();

        // Pin thresholds 100 (queued=0) and 60 (queued=40), then publish threshold 20 (queued=80)
        // so the watch word encodes anchor=100, outlier=60, and the fallback bit.
        let g100 = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        let s100 = index.snapshot_for(&workers, Some(&g100)).unwrap();
        let g60 = publish_worker_load(&state, &p0, load_resp(100, 0, 40));
        let s60 = index.snapshot_for(&workers, Some(&g60)).unwrap();
        let g20 = publish_worker_load(&state, &p0, load_resp(100, 0, 80));
        let s20 = index.snapshot_for(&workers, Some(&g20)).unwrap();
        let watch_with_20 = index.inner.attached_load_thresholds[0].load(Ordering::Relaxed);
        assert!(
            !overflow_load_watch_is_exact(watch_with_20),
            "thresholds {{100, 60, 20}} must use the fallback bit"
        );

        // Replace the queued-80 view (threshold 20) with queued-70 (threshold 30): the compressed
        // watch word is identical, so `sync_load_watcher` must still push the updated exact list.
        let g30 = publish_worker_load(&state, &p0, load_resp(100, 0, 70));
        drop((g20, s20));
        let s30 = index.snapshot_for(&workers, Some(&g30)).unwrap();
        assert_eq!(
            index.inner.attached_load_thresholds[0].load(Ordering::Relaxed),
            watch_with_20,
            "thresholds {{100, 60, 30}} must collide with {{100, 60, 20}}'s inexact watch word"
        );

        for _ in 0..29 {
            p0.increment_load();
        }
        assert_eq!(
            s30.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        p0.increment_load();
        assert_eq!(
            s30.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true),
            "crossing threshold 30 must notify even when the inexact watch word did not change"
        );
        assert_eq!(
            s60.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        assert_eq!(
            s100.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        p0.decrement_load();
        assert_eq!(
            s30.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        drop((g100, s100, g60, s60, g30, s30));
    }

    #[test]
    fn single_view_per_state_keeps_all_unrelated_generations_in_one_retention_slot() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-single-d{i}:{}", 40260 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-single-p0:40300", WorkerType::Prefill);
        for w in &decodes {
            registry.register(Arc::clone(w)).unwrap();
        }
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let mut base = state.snapshot();
        for w in &decodes {
            base = publish_worker_load(&state, w, load_resp(800, 1, 0));
        }
        let index = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();

        // Pin 7 distinct older surging generations (leaving 1 slot for the entire unchanged span).
        let mut older_surging = Vec::new();
        for step in 0..7u16 {
            let g = publish_worker_load(&state, &decodes[0], load_resp(700 + step * 10, 1, 0));
            assert!(index.snapshot_for(&decodes, Some(&g)).is_some());
            older_surging.push(g);
        }

        // Publish one surging generation plus 70 prefill-only reports (36 indexed > 32 cap).
        let mut span = vec![publish_worker_load(
            &state,
            &decodes[0],
            load_resp(800, 1, 0),
        )];
        for step in 1..=70u16 {
            span.push(publish_worker_load(
                &state,
                &unrelated,
                load_resp(100 + step, 0, 0),
            ));
        }
        let span_view = index.snapshot_for(&decodes, Some(&span[0])).unwrap();
        for idx in (2..=70).step_by(2) {
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(&span[idx])).unwrap(),
                &span_view
            ));
        }
        assert_eq!(span_view.coverage.load().sources.len(), MAX_COVERED_SOURCES);
        drop(span_view);

        // Sync a decode-changing generation: all 7 older states + the single span view fill 8
        // exact retention slots, and every skipped odd generation still matches in O(1).
        let g_changed = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        index.sync_loads(&g_changed);
        assert_eq!(index.inner.retained.load().len(), MAX_RETAINED_SNAPSHOTS);

        for (i, g) in older_surging.iter().enumerate() {
            let snap = match index.snapshot_for_status(&decodes, Some(g)) {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!("older surging G{} must survive, got {other:?}", i + 1),
            };
            assert_eq!(
                snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
        }
        for idx in (1..70).step_by(2) {
            let snap = match index.snapshot_for_status(&decodes, Some(&span[idx])) {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!("skipped span report {idx} must match, got {other:?}"),
            };
            assert_eq!(
                snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
        }
        drop((base, older_surging, span, g_changed));
    }

    #[test]
    fn unpublished_building_snapshot_is_not_exposed_to_next_pair_loads() {
        struct Case {
            prefills: Vec<Arc<dyn Worker>>,
            prefill_idx: PoolOverflowIndex,
            decode_idx: PoolOverflowIndex,
            g1: Arc<LoadSnapshot>,
            g2: Arc<LoadSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::Cell<Option<Case>> = const { std::cell::Cell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let prefills: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                let w = make_worker(
                    &format!("grpc://ov-bld-p{i}:{}", 40310 + i),
                    WorkerType::Prefill,
                );
                for _ in 0..4 {
                    w.increment_load();
                }
                w
            })
            .collect();
        let decode = make_worker("grpc://ov-bld-d0:40350", WorkerType::Decode);
        for w in &prefills {
            registry.register(Arc::clone(w)).unwrap();
        }
        registry.register(Arc::clone(&decode)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let g1 = publish_worker_load(&state, &prefills[0], load_resp(100, 0, 0));
        let g2 = publish_worker_load(&state, &prefills[0], load_resp(120, 0, 0));
        let g3 = publish_worker_load(&state, &prefills[0], load_resp(140, 0, 0));

        let prefill_idx = PoolOverflowIndex::new(
            &prefills,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let decode_idx = PoolOverflowIndex::new(
            std::slice::from_ref(&decode),
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        assert!(prefill_idx.snapshot_for(&prefills, Some(&g2)).is_some());
        assert!(decode_idx
            .snapshot_for(std::slice::from_ref(&decode), Some(&g2))
            .is_some());
        // Even if the peer decode index has already published `g3` (with `g2` still covered),
        // `next_pair_loads` must pick mutually published `g2` while `prefill_idx` is building `g3`.
        assert!(decode_idx
            .snapshot_for(std::slice::from_ref(&decode), Some(&g3))
            .is_some());

        CASE.set(Some(Case {
            prefills: prefills.clone(),
            prefill_idx: PoolOverflowIndex {
                inner: Arc::clone(&prefill_idx.inner),
            },
            decode_idx: PoolOverflowIndex {
                inner: Arc::clone(&decode_idx.inner),
            },
            g1: Arc::clone(&g1),
            g2: Arc::clone(&g2),
        }));
        PUBLISH_SWAP_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            // `g3` is staged in `building` while `update_lock` is held: `next_pair_loads` must
            // choose published `g2` rather than unpublished `g3`.
            let selected = PoolOverflowIndex::next_pair_loads(
                Some(&case.prefill_idx),
                Some(&case.decode_idx),
                Some(&case.g1),
            )
            .expect("published g2 must be discoverable");
            assert_eq!(selected.stream_sequence().1, case.g2.stream_sequence().1);
            let snap = match case
                .prefill_idx
                .snapshot_for_status(&case.prefills, Some(&selected))
            {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!("selected retry generation must match lock-free, got {other:?}"),
            };
            assert_eq!(
                snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
            RAN.set(true);
        }));
        prefill_idx.sync_loads(&g3);
        PUBLISH_SWAP_HOOK.set(None);
        assert!(RAN.get(), "publish swap hook must run");
        drop((g1, g2, g3));
    }

    #[test]
    fn forward_unrelated_and_expired_lookups_during_publish_swap() {
        struct Case {
            workers: Vec<Arc<dyn Worker>>,
            index: PoolOverflowIndex,
            expired: Arc<LoadSnapshot>,
            g_fwd: Arc<LoadSnapshot>,
            wide_view: Arc<PoolOverflowSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::Cell<Option<Case>> = const { std::cell::Cell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-pubfwd-d{i}:{}", 40360 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-pubfwd-p0:40400", WorkerType::Prefill);
        for w in &decodes {
            registry.register(Arc::clone(w)).unwrap();
        }
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let expired = publish_worker_load(&state, &decodes[0], load_resp(500, 0, 0));
        let mut g1 = state.snapshot();
        for w in &decodes {
            g1 = publish_worker_load(&state, w, load_resp(800, 1, 0));
        }
        let index = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let wide_view = index.snapshot_for(&decodes, Some(&g1)).unwrap();
        let mut pinned = vec![g1];
        for step in 1..=(MAX_COVERED_SOURCES + 2) {
            let g = publish_worker_load(&state, &unrelated, load_resp(100 + step as u16, 0, 0));
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(&g)).unwrap(),
                &wide_view
            ));
            pinned.push(g);
        }
        let g_fwd = publish_worker_load(&state, &unrelated, load_resp(300, 0, 0));
        let g_change = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));

        CASE.set(Some(Case {
            workers: decodes.clone(),
            index: PoolOverflowIndex {
                inner: Arc::clone(&index.inner),
            },
            expired: Arc::clone(&expired),
            g_fwd: Arc::clone(&g_fwd),
            wide_view: Arc::clone(&wide_view),
        }));
        PUBLISH_SWAP_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            // Definitively older unindexed generation still returns `Retired` (not `Unavailable`).
            assert!(matches!(
                case.index
                    .snapshot_for_status(&case.workers, Some(&case.expired)),
                SnapshotLookup::Retired
            ));
            // Forward prefill-only generation extends live `wide_view` lock-free during publish.
            let matched = match case
                .index
                .snapshot_for_status(&case.workers, Some(&case.g_fwd))
            {
                SnapshotLookup::Matched(snap) => snap,
                other => {
                    panic!("forward unrelated lookup during publish must match, got {other:?}")
                }
            };
            assert!(Arc::ptr_eq(&matched, &case.wide_view));
            assert_eq!(
                matched.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
            RAN.set(true);
        }));
        index.sync_loads(&g_change);
        PUBLISH_SWAP_HOOK.set(None);
        assert!(RAN.get(), "publish swap hook must run");
        let after = match index.snapshot_for_status(&decodes, Some(&g_fwd)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("g_fwd must remain covered after publish, got {other:?}"),
        };
        assert!(Arc::ptr_eq(&after, &wide_view));
        drop((expired, pinned, g_fwd, g_change, wide_view, after));
    }

    #[test]
    fn extend_coverage_publishes_verified_interval_before_source_handle() {
        struct Case {
            view: Arc<PoolOverflowSnapshot>,
            g_mid: Arc<LoadSnapshot>,
            g_fwd: Arc<LoadSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::Cell<Option<Case>> = const { std::cell::Cell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let d0 = make_worker("grpc://ov-ord-d0:40410", WorkerType::Decode);
        let unrelated = make_worker("grpc://ov-ord-p0:40411", WorkerType::Prefill);
        let workers = vec![Arc::clone(&d0)];
        registry.register(Arc::clone(&d0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let g1 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let g_mid = publish_worker_load(&state, &unrelated, load_resp(100, 0, 0));
        let g_fwd = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));

        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let view = index.snapshot_for(&workers, Some(&g1)).unwrap();

        CASE.set(Some(Case {
            view: Arc::clone(&view),
            g_mid: Arc::clone(&g_mid),
            g_fwd: Arc::clone(&g_fwd),
        }));
        BEFORE_RECORD_SOURCE_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            assert!(
                case.view.verified_sequence.load(Ordering::Acquire)
                    >= case.g_fwd.stream_sequence().1,
                "verified_sequence must advance before recording source handle"
            );
            assert!(
                case.view.covers_handle(&case.g_mid),
                "intermediate generation must already be covered before recording source handle"
            );
            RAN.set(true);
        }));
        let matched = index.snapshot_for(&workers, Some(&g_fwd)).unwrap();
        BEFORE_RECORD_SOURCE_HOOK.set(None);
        assert!(RAN.get(), "before-record-source hook must run");
        assert!(Arc::ptr_eq(&matched, &view));
        drop((g1, g_mid, g_fwd, view, matched));
    }

    #[test]
    fn extra_interval_cap_rotates_coverage_sharing_state_without_refresh() {
        let (state, workers, index) = two_step_decode_index("grpc://ov-ivcap-d0:40420");
        let first = publish_worker_load(&state, &workers[0], load_resp(800, 1, 0));
        let first_view = index.snapshot_for(&workers, Some(&first)).unwrap();
        let refreshes_before = first_view.refresh_count();

        // Trigger `MAX_EXTRA_COVERAGE_INTERVALS` disjoint revert cycles on the single view.
        let mut last_on_first = Arc::clone(&first);
        for _ in 0..MAX_EXTRA_COVERAGE_INTERVALS {
            let _low = publish_worker_load(&state, &workers[0], load_resp(100, 0, 0));
            let high = publish_worker_load(&state, &workers[0], load_resp(800, 1, 0));
            let matched = index.snapshot_for(&workers, Some(&high)).unwrap();
            assert!(Arc::ptr_eq(&matched, &first_view));
            last_on_first = high;
        }
        assert_eq!(
            first_view.coverage.load().extra_intervals.len(),
            MAX_EXTRA_COVERAGE_INTERVALS
        );
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);
        assert_eq!(first_view.refresh_count(), refreshes_before);

        // One more disjoint revert cycle rotates only coverage metadata, sharing unchanged state
        // without rebuilding arrays or refreshing worker runtimes.
        let _low = publish_worker_load(&state, &workers[0], load_resp(100, 0, 0));
        let overflow = publish_worker_load(&state, &workers[0], load_resp(800, 1, 0));
        let next_view = index.snapshot_for(&workers, Some(&overflow)).unwrap();
        assert!(!Arc::ptr_eq(&next_view, &first_view));
        assert!(Arc::ptr_eq(&next_view.state, &first_view.state));
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);
        assert_eq!(first_view.refresh_count(), refreshes_before);
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&workers, Some(&first)).unwrap(),
            &first_view
        ));
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&workers, Some(&last_on_first)).unwrap(),
            &first_view
        ));
        assert_eq!(
            next_view.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        // A runtime transition refreshes the shared state once and updates both views together.
        workers[0].set_status(crate::worker::WorkerStatus::NotReady);
        assert_eq!(first_view.refresh_count(), refreshes_before + 1);
        assert_eq!(
            first_view.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(false)
        );
        assert_eq!(
            next_view.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(false)
        );
        drop((first, last_on_first, overflow, first_view, next_view));
    }

    #[test]
    fn unrelated_no_load_build_still_allows_lock_free_prefill_only_retry() {
        struct Case {
            prefills: Vec<Arc<dyn Worker>>,
            decodes: Vec<Arc<dyn Worker>>,
            prefill_idx: PoolOverflowIndex,
            decode_idx: PoolOverflowIndex,
            g1: Arc<LoadSnapshot>,
            g3: Arc<LoadSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::Cell<Option<Case>> = const { std::cell::Cell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-nlb-p0:40640", WorkerType::Prefill);
        let d0 = make_worker("grpc://ov-nlb-d0:40641", WorkerType::Decode);
        registry.register(Arc::clone(&p0)).unwrap();
        registry.register(Arc::clone(&d0)).unwrap();
        let prefills = vec![Arc::clone(&p0)];
        let decodes = vec![Arc::clone(&d0)];

        let state = LoadState::new(Arc::clone(&registry));
        let g1 = publish_worker_load(&state, &d0, load_resp(700, 1, 0));
        let _g2_p = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        let g2 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let g3 = publish_worker_load(&state, &p0, load_resp(800, 0, 0));

        let prefill_idx = PoolOverflowIndex::new(
            &prefills,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let decode_idx = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        assert!(prefill_idx.snapshot_for(&prefills, Some(&g2)).is_some());
        assert!(decode_idx.snapshot_for(&decodes, Some(&g2)).is_some());
        assert!(prefill_idx.snapshot_for(&prefills, Some(&g3)).is_some());

        CASE.set(Some(Case {
            prefills: prefills.clone(),
            decodes: decodes.clone(),
            prefill_idx: PoolOverflowIndex {
                inner: Arc::clone(&prefill_idx.inner),
            },
            decode_idx: PoolOverflowIndex {
                inner: Arc::clone(&decode_idx.inner),
            },
            g1: Arc::clone(&g1),
            g3: Arc::clone(&g3),
        }));
        PUBLISH_SWAP_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            let selected = PoolOverflowIndex::next_pair_loads(
                Some(&case.prefill_idx),
                Some(&case.decode_idx),
                Some(&case.g1),
            )
            .expect("prefill-only g3 must be accepted lock-free during decode no-load build");
            assert_eq!(selected.stream_sequence().1, case.g3.stream_sequence().1);
            let d_snap = match case
                .decode_idx
                .snapshot_for_status(&case.decodes, Some(&selected))
            {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!("decode must match prefill-only g3 lock-free, got {other:?}"),
            };
            assert_eq!(
                d_snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
            let p_snap = match case
                .prefill_idx
                .snapshot_for_status(&case.prefills, Some(&selected))
            {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!("prefill must match g3 lock-free, got {other:?}"),
            };
            assert!(
                p_snap.targets_for(OverflowScope::All).0.is_empty(),
                "g3 prefill at KV 800 exceeds ceiling 650 and must not be an overflow target"
            );
            RAN.set(true);
        }));
        assert!(decode_idx.snapshot_for(&decodes, None).is_some());
        PUBLISH_SWAP_HOOK.set(None);
        assert!(RAN.get(), "no-load publish hook must run");
        drop((g1, g2, g3));
    }

    #[test]
    fn truncation_past_source_cap_still_preserves_feedless_retry_source() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-trunc-d{i}:{}", 40650 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let p0 = make_worker("grpc://ov-trunc-p0:40700", WorkerType::Prefill);
        let unrelated = make_worker("grpc://ov-trunc-u0:40701", WorkerType::Decode);
        for w in &decodes {
            registry.register(Arc::clone(w)).unwrap();
        }
        registry.register(Arc::clone(&p0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        for w in &decodes {
            let _ = publish_worker_load(&state, w, load_resp(800, 1, 0));
        }
        let g1 = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        let g2 = publish_worker_load(&state, &p0, load_resp(110, 0, 0));

        let mut gens = vec![g2];
        for step in 1..=(MAX_COVERED_SOURCES + 2) {
            gens.push(publish_worker_load(
                &state,
                &unrelated,
                load_resp(100 + step as u16, 0, 0),
            ));
        }

        let prefill_idx = PoolOverflowIndex::new(
            std::slice::from_ref(&p0),
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let decode_idx = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        for g in &gens {
            assert!(prefill_idx
                .snapshot_for(std::slice::from_ref(&p0), Some(g))
                .is_some());
            assert!(decode_idx.snapshot_for(&decodes, Some(g)).is_some());
        }
        let newest_seq = gens.last().unwrap().stream_sequence().1;
        let _unindexed = publish_worker_load(&state, &unrelated, load_resp(999, 0, 0));
        // Release G2 and G4..=G35, keeping only G3 (truncated from coverage.sources) and G1.
        let g3 = gens.swap_remove(1);
        drop(gens);

        assert!(matches!(
            decode_idx.snapshot_for_status(&decodes, Some(&g1)),
            SnapshotLookup::Retired
        ));
        let retry =
            PoolOverflowIndex::next_pair_loads(Some(&prefill_idx), Some(&decode_idx), Some(&g1))
                .expect("feedless retry must survive source-list truncation");
        assert_eq!(retry.stream_sequence().1, newest_seq);
        let snap = match decode_idx.snapshot_for_status(&decodes, Some(&retry)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("retry generation must match decode view lock-free, got {other:?}"),
        };
        assert_eq!(
            snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        drop((g1, g3, retry, snap));
    }

    #[test]
    fn dead_current_view_is_evicted_even_when_peer_pool_also_retains_load() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-2pool-p0:40710", WorkerType::Prefill);
        let d0 = make_worker("grpc://ov-2pool-d0:40711", WorkerType::Decode);
        registry.register(Arc::clone(&p0)).unwrap();
        registry.register(Arc::clone(&d0)).unwrap();
        let prefills = vec![Arc::clone(&p0)];
        let decodes = vec![Arc::clone(&d0)];

        let state = LoadState::new(Arc::clone(&registry));
        let prefill_idx = PoolOverflowIndex::new(
            &prefills,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let decode_idx = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();

        let mut live_gens = Vec::new();
        for step in 0..MAX_RETAINED_SNAPSHOTS {
            let g = publish_worker_load(&state, &p0, load_resp(100 + step as u16 * 10, 0, 0));
            assert!(prefill_idx.snapshot_for(&prefills, Some(&g)).is_some());
            live_gens.push(g);
        }
        // Index `dead_gen` on BOTH pools so both retain it internally, then drop external handles.
        let dead_gen = publish_worker_load(&state, &p0, load_resp(500, 0, 0));
        let dead_view = prefill_idx
            .snapshot_for(&prefills, Some(&dead_gen))
            .unwrap();
        assert!(decode_idx.snapshot_for(&decodes, Some(&dead_gen)).is_some());
        let dead_weak = Arc::downgrade(&dead_view);
        let next_gen = publish_worker_load(&state, &p0, load_resp(600, 0, 0));
        drop((dead_gen, dead_view));

        prefill_idx.sync_loads(&next_gen);
        assert!(
            dead_weak.upgrade().is_none(),
            "peer pool internal pin must not prevent evicting a dead current view"
        );
        for (i, g) in live_gens.iter().enumerate() {
            assert!(
                matches!(
                    prefill_idx.snapshot_for_status(&prefills, Some(g)),
                    SnapshotLookup::Matched(_)
                ),
                "live retained view {i} must not be displaced"
            );
        }
        drop((live_gens, next_gen));
    }

    #[test]
    fn evicted_view_is_retired_before_detaching_from_runtime_callbacks() {
        struct Case {
            worker: Arc<dyn Worker>,
            oldest: Arc<PoolOverflowSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::Cell<Option<Case>> = const { std::cell::Cell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-retire-detach-p0:40620", WorkerType::Prefill);
        registry.register(Arc::clone(&p0)).unwrap();
        for _ in 0..4 {
            p0.increment_load();
        }

        let state = LoadState::new(Arc::clone(&registry));
        let workers: Vec<Arc<dyn Worker>> = vec![Arc::clone(&p0)];
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();

        // Create 9 distinct prefill views (8 retained + 1 current), holding all handles so view 0
        // is evicted by `publish_next` while still held by a caller.
        let mut gens = Vec::new();
        let mut views = Vec::new();
        for step in 0..=MAX_RETAINED_SNAPSHOTS {
            let g = publish_worker_load(&state, &p0, load_resp(100 + step as u16 * 10, 0, 0));
            let v = index.snapshot_for(&workers, Some(&g)).unwrap();
            assert_eq!(
                v.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
            gens.push(g);
            views.push(v);
        }

        let g_next = publish_worker_load(&state, &p0, load_resp(300, 0, 0));
        CASE.set(Some(Case {
            worker: Arc::clone(&p0),
            oldest: Arc::clone(&views[0]),
        }));
        RAN.set(false);
        AFTER_RETAINED_STORE_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            case.worker.decrement_load();
            assert_eq!(
                case.oldest
                    .pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Retired,
                "evicted view detached by publish_next must already be Retired"
            );
            RAN.set(true);
        }));
        index.sync_loads(&g_next);
        AFTER_RETAINED_STORE_HOOK.set(None);
        assert!(RAN.get(), "publish_next detach hook must run");
        drop((gens, views, g_next));
    }

    #[test]
    fn concurrent_extension_before_locked_skip_check_selects_fresh_generation() {
        struct Case {
            decodes: Vec<Arc<dyn Worker>>,
            decode_idx: PoolOverflowIndex,
            g3: Arc<LoadSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::Cell<Option<Case>> = const { std::cell::Cell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-lockext-p0:40720", WorkerType::Prefill);
        let d0 = make_worker("grpc://ov-lockext-d0:40721", WorkerType::Decode);
        registry.register(Arc::clone(&p0)).unwrap();
        registry.register(Arc::clone(&d0)).unwrap();
        let prefills = vec![Arc::clone(&p0)];
        let decodes = vec![Arc::clone(&d0)];

        let state = LoadState::new(Arc::clone(&registry));
        let g1 = publish_worker_load(&state, &d0, load_resp(700, 1, 0));
        let _g2_p = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        let g2 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let g3 = publish_worker_load(&state, &p0, load_resp(800, 0, 0));

        let prefill_idx = PoolOverflowIndex::new(
            &prefills,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let decode_idx = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        assert!(prefill_idx.snapshot_for(&prefills, Some(&g2)).is_some());
        assert!(decode_idx.snapshot_for(&decodes, Some(&g2)).is_some());
        assert!(prefill_idx.snapshot_for(&prefills, Some(&g3)).is_some());

        // Hold decode's update lock and extend decode lock-free to g3 after `covers_handle` misses
        // in `accepts_loads`: `can_skip_unrelated` must recheck coverage and still select g3.
        let _lock = decode_idx.inner.update_lock.lock();
        CASE.set(Some(Case {
            decodes: decodes.clone(),
            decode_idx: PoolOverflowIndex {
                inner: Arc::clone(&decode_idx.inner),
            },
            g3: Arc::clone(&g3),
        }));
        RAN.set(false);
        BEFORE_LOCKED_SKIP_CHECK_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            assert!(case
                .decode_idx
                .snapshot_for(&case.decodes, Some(&case.g3))
                .is_some());
            RAN.set(true);
        }));
        let selected =
            PoolOverflowIndex::next_pair_loads(Some(&prefill_idx), Some(&decode_idx), Some(&g1))
                .expect("concurrently extended g3 must be selected over stale g2");
        BEFORE_LOCKED_SKIP_CHECK_HOOK.set(None);
        assert!(RAN.get(), "locked-skip hook must run");
        assert_eq!(selected.stream_sequence().1, g3.stream_sequence().1);
        drop((_lock, g1, g2, g3));
    }

    #[test]
    fn overlapping_two_pool_eviction_never_retains_dead_view_over_live_views() {
        for round in 0..8usize {
            let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
            let p0 = make_worker(
                &format!("grpc://ov-ovl-p0:{}", 40730 + round * 2),
                WorkerType::Prefill,
            );
            let d0 = make_worker(
                &format!("grpc://ov-ovl-d0:{}", 40731 + round * 2),
                WorkerType::Decode,
            );
            registry.register(Arc::clone(&p0)).unwrap();
            registry.register(Arc::clone(&d0)).unwrap();
            let prefills = vec![Arc::clone(&p0)];
            let decodes = vec![Arc::clone(&d0)];

            let state = LoadState::new(Arc::clone(&registry));
            let prefill_idx = PoolOverflowIndex::new(
                &prefills,
                OverflowSideRule::Prefill {
                    load_threshold: 4,
                    target_ceiling_permille: 650,
                },
                &[],
            )
            .unwrap();
            let decode_idx = PoolOverflowIndex::new(
                &decodes,
                OverflowSideRule::Decode {
                    surge_kv_threshold_permille: 680,
                    target_ceiling_permille: 450,
                },
                &[],
            )
            .unwrap();

            let mut live_p = Vec::new();
            let mut live_d = Vec::new();
            for step in 0..MAX_RETAINED_SNAPSHOTS {
                let gp = publish_worker_load(&state, &p0, load_resp(100 + step as u16 * 10, 0, 0));
                assert!(prefill_idx.snapshot_for(&prefills, Some(&gp)).is_some());
                live_p.push(gp);
                let gd = publish_worker_load(&state, &d0, load_resp(100 + step as u16 * 10, 0, 0));
                assert!(decode_idx.snapshot_for(&decodes, Some(&gd)).is_some());
                live_d.push(gd);
            }

            let _dead_p = publish_worker_load(&state, &p0, load_resp(500, 0, 0));
            let dead_gen = publish_worker_load(&state, &d0, load_resp(500, 0, 0));
            let dead_vp = prefill_idx
                .snapshot_for(&prefills, Some(&dead_gen))
                .unwrap();
            let dead_vd = decode_idx.snapshot_for(&decodes, Some(&dead_gen)).unwrap();
            let weak_vp = Arc::downgrade(&dead_vp);
            let weak_vd = Arc::downgrade(&dead_vd);
            let next_p = publish_worker_load(&state, &p0, load_resp(600, 0, 0));
            let next_d = publish_worker_load(&state, &d0, load_resp(600, 0, 0));
            drop((dead_gen, dead_vp, dead_vd));

            let barrier = std::sync::Barrier::new(2);
            std::thread::scope(|s| {
                s.spawn(|| {
                    barrier.wait();
                    prefill_idx.sync_loads(&next_p);
                });
                s.spawn(|| {
                    barrier.wait();
                    decode_idx.sync_loads(&next_d);
                });
            });

            assert!(
                weak_vp.upgrade().is_none(),
                "round {round}: dead prefill view must be evicted"
            );
            assert!(
                weak_vd.upgrade().is_none(),
                "round {round}: dead decode view must be evicted"
            );
            for (i, g) in live_p.iter().enumerate() {
                assert!(
                    matches!(
                        prefill_idx.snapshot_for_status(&prefills, Some(g)),
                        SnapshotLookup::Matched(_)
                    ),
                    "round {round}: live prefill view {i} must survive"
                );
            }
            for (i, g) in live_d.iter().enumerate() {
                assert!(
                    matches!(
                        decode_idx.snapshot_for_status(&decodes, Some(g)),
                        SnapshotLookup::Matched(_)
                    ),
                    "round {round}: live decode view {i} must survive"
                );
            }
        }
    }

    #[test]
    fn retry_borrowing_pinned_latest_or_primary_source_survives_unheld_spans() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let d0 = make_worker("grpc://ov-borrow-d0:40760", WorkerType::Decode);
        let unrelated = make_worker("grpc://ov-borrow-p0:40761", WorkerType::Prefill);
        let workers = vec![Arc::clone(&d0)];
        registry.register(Arc::clone(&d0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();

        // Build a view with primary [g1..=g3] and extra interval [g5], then prune weak entries
        // for g3 and g5 by dropping them and looking up g2, then dropping g2 too.
        let g1 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let g2 = publish_worker_load(&state, &unrelated, load_resp(100, 0, 0));
        let g3 = publish_worker_load(&state, &unrelated, load_resp(110, 0, 0));
        let _g4 = publish_worker_load(&state, &d0, load_resp(100, 0, 0));
        let g5 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));

        let view = index.snapshot_for(&workers, Some(&g1)).unwrap();
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&workers, Some(&g3)).unwrap(),
            &view
        ));
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&workers, Some(&g5)).unwrap(),
            &view
        ));
        let g3_seq = g3.stream_sequence().1;
        let g5_seq = g5.stream_sequence().1;
        // Advance `LoadState` past g5 so the sender no longer keeps g5 externally owned.
        let _g6 = publish_worker_load(&state, &unrelated, load_resp(120, 0, 0));
        drop((g1, g3, g5, view));
        // Lookup g2 while g3 and g5 have only internal pins so `with_source` prunes their weaks.
        let v2 = index.snapshot_for(&workers, Some(&g2)).unwrap();
        assert!(
            !v2.coverage
                .load()
                .sources
                .iter()
                .any(|&(seq, _)| seq == g3_seq || seq == g5_seq),
            "g3 and g5 must be pruned from coverage.sources before borrowing them"
        );
        drop((g2, v2));

        // Borrow g5 (`latest_source`) via `next_pair_loads`, then flood 8 newer unheld verified
        // spans so only pass-1 liveness can keep the borrowed view alive.
        let borrowed_latest = PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
            .expect("latest_source g5 must be borrowable");
        assert_eq!(borrowed_latest.stream_sequence().1, g5_seq);
        let mut unheld_tail = None;
        for step in 0..=MAX_RETAINED_SNAPSHOTS {
            let a = publish_worker_load(&state, &d0, load_resp(200 + step as u16 * 10, 0, 0));
            let b = publish_worker_load(&state, &unrelated, load_resp(200 + step as u16, 0, 0));
            assert!(index.snapshot_for(&workers, Some(&a)).is_some());
            assert!(index.snapshot_for(&workers, Some(&b)).is_some());
            unheld_tail = Some((a, b));
        }
        drop(unheld_tail);
        let matched_latest = match index.snapshot_for_status(&workers, Some(&borrowed_latest)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("borrowed latest_source must stay live in pass 1, got {other:?}"),
        };
        assert_eq!(
            matched_latest.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        // Also verify borrowing `primary_source` (g3) alone survives 8 newer unheld verified spans.
        let borrowed_primary = Arc::clone(
            matched_latest
                .coverage
                .load()
                .primary_source
                .as_deref()
                .and_then(RetainedLoad::as_arc)
                .expect("primary_source g3 must be captured"),
        );
        assert_eq!(borrowed_primary.stream_sequence().1, g3_seq);
        drop((borrowed_latest, matched_latest));
        for step in 0..=MAX_RETAINED_SNAPSHOTS {
            let a = publish_worker_load(&state, &d0, load_resp(300 + step as u16 * 10, 0, 0));
            let b = publish_worker_load(&state, &unrelated, load_resp(300 + step as u16, 0, 0));
            assert!(index.snapshot_for(&workers, Some(&a)).is_some());
            assert!(index.snapshot_for(&workers, Some(&b)).is_some());
        }
        let matched_primary = match index.snapshot_for_status(&workers, Some(&borrowed_primary)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("borrowed primary_source must stay live in pass 1, got {other:?}"),
        };
        assert_eq!(
            matched_primary.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        drop((borrowed_primary, matched_primary));
    }

    #[test]
    fn coverage_rotation_evicting_prefill_threshold_reconciles_watchers() {
        for drain_off_path in [true, false] {
            let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
            let p0 = make_worker(
                &format!(
                    "grpc://ov-rotwatch-p0:{}",
                    if drain_off_path { 40770 } else { 40771 }
                ),
                WorkerType::Prefill,
            );
            let workers = vec![Arc::clone(&p0)];
            registry.register(Arc::clone(&p0)).unwrap();

            let state = LoadState::new(Arc::clone(&registry));
            let index = PoolOverflowIndex::new(
                &workers,
                OverflowSideRule::Prefill {
                    load_threshold: 4,
                    target_ceiling_permille: 650,
                },
                &[],
            )
            .unwrap();

            // Pin one view with queued=3 (threshold 1), then 8 distinct views with queued=0
            // (threshold 4), so rotating the newest evicts the threshold-1 view.
            let g_q3 = publish_worker_load(&state, &p0, load_resp(100, 0, 3));
            assert!(index.snapshot_for(&workers, Some(&g_q3)).is_some());
            let mut q0_gens = Vec::new();
            for step in 0..MAX_RETAINED_SNAPSHOTS {
                let g = publish_worker_load(&state, &p0, load_resp(110 + step as u16 * 10, 0, 0));
                assert!(index.snapshot_for(&workers, Some(&g)).is_some());
                q0_gens.push(g);
            }
            let newest_kv = 110 + (MAX_RETAINED_SNAPSHOTS - 1) as u16 * 10;
            for _ in 0..MAX_EXTRA_COVERAGE_INTERVALS {
                let _low = publish_worker_load(&state, &p0, load_resp(50, 0, 0));
                let revert = publish_worker_load(&state, &p0, load_resp(newest_kv, 0, 0));
                assert!(index.snapshot_for(&workers, Some(&revert)).is_some());
            }
            let _low = publish_worker_load(&state, &p0, load_resp(50, 0, 0));
            let rotated = publish_worker_load(&state, &p0, load_resp(newest_kv, 0, 0));
            assert!(index.snapshot_for(&workers, Some(&rotated)).is_some());
            assert!(matches!(
                index.snapshot_for_status(&workers, Some(&g_q3)),
                SnapshotLookup::Retired
            ));

            if drain_off_path {
                index.drain_deferred_refreshes();
                reset_overflow_load_slow_calls_for_test();
                p0.increment_load();
                p0.decrement_load();
                assert_eq!(
                    overflow_load_slow_calls_for_test(),
                    0,
                    "off-path drain must clear retired threshold-1 watch before dispatch"
                );
            } else {
                // Without off-path drain, the first stale 0->1 crossing reconciles worker `p0`
                // in O(1), so all subsequent 0<->1 dispatches avoid the slow path.
                p0.increment_load();
                p0.decrement_load();
                reset_overflow_load_slow_calls_for_test();
                for _ in 0..4 {
                    p0.increment_load();
                    p0.decrement_load();
                }
                assert_eq!(
                    overflow_load_slow_calls_for_test(),
                    0,
                    "stale threshold-1 watch must self-heal after first crossing"
                );
            }
            drop((g_q3, q0_gens, rotated));
        }
    }

    #[test]
    fn nonblocking_liveness_probe_never_bumps_strong_count_and_releases_final_drop_cleanly() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-nonblk-p0:40780", WorkerType::Prefill);
        let d0 = make_worker("grpc://ov-nonblk-d0:40781", WorkerType::Decode);
        registry.register(Arc::clone(&p0)).unwrap();
        registry.register(Arc::clone(&d0)).unwrap();
        let state = LoadState::new(Arc::clone(&registry));

        let g = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        let _next = publish_worker_load(&state, &d0, load_resp(200, 0, 0));
        let tracked = TrackedSource::new(&g, true);
        let pin_a = RetainedLoad::new(&g);
        let pin_b = RetainedLoad::new(&g);
        let counter = g.existing_pin_counter().expect("pin counter allocated");
        drop(g);

        // Two internal pins, zero external owners: concurrent probes never create temporary strong
        // refs, so `strong_count` remains 2 and every probe returns `false`.
        assert_eq!(tracked.weak.strong_count(), 2);
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            let t1 = s.spawn(|| {
                barrier.wait();
                for _ in 0..64 {
                    assert!(!tracked.has_external_owner());
                    assert_eq!(tracked.weak.strong_count(), 2);
                }
            });
            let t2 = s.spawn(|| {
                barrier.wait();
                for _ in 0..64 {
                    assert!(!tracked.has_external_owner());
                    assert!(!pin_a.has_external_owner());
                    assert!(!pin_b.has_external_owner());
                }
            });
            t1.join().unwrap();
            t2.join().unwrap();
        });
        drop(pin_a);
        assert_eq!(tracked.weak.strong_count(), 1);
        assert!(!tracked.has_external_owner());
        // Final pin drop frees `LoadSnapshot` cleanly with 0 active pins and 0 transition bits.
        drop(pin_b);
        assert_eq!(tracked.weak.strong_count(), 0);
        assert_eq!(
            counter.load(Ordering::Acquire) & (PIN_TRANSITION_MASK | PIN_COUNT_MASK),
            0
        );
    }

    #[test]
    fn watcher_reconciliation_after_rotation_does_not_skip_published_generation() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let p0 = make_worker("grpc://ov-rotrec-p0:40790", WorkerType::Prefill);
        let d0 = make_worker("grpc://ov-rotrec-d0:40791", WorkerType::Decode);
        registry.register(Arc::clone(&p0)).unwrap();
        registry.register(Arc::clone(&d0)).unwrap();
        let prefills = vec![Arc::clone(&p0)];
        let decodes = vec![Arc::clone(&d0)];

        let state = LoadState::new(Arc::clone(&registry));
        let g1 = publish_worker_load(&state, &d0, load_resp(700, 1, 0));
        let _g2_p = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        let g2 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));

        let prefill_idx = PoolOverflowIndex::new(
            &prefills,
            OverflowSideRule::Prefill {
                load_threshold: 4,
                target_ceiling_permille: 650,
            },
            &[],
        )
        .unwrap();
        let decode_idx = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        assert!(prefill_idx.snapshot_for(&prefills, Some(&g2)).is_some());
        assert!(decode_idx.snapshot_for(&decodes, Some(&g2)).is_some());

        // Fill prefill's 64 extra intervals so the next revert rotates coverage to g4.
        for _ in 0..MAX_EXTRA_COVERAGE_INTERVALS {
            let _chg = publish_worker_load(&state, &p0, load_resp(50, 0, 0));
            let rev = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
            assert!(prefill_idx.snapshot_for(&prefills, Some(&rev)).is_some());
        }
        let _g3 = publish_worker_load(&state, &p0, load_resp(50, 0, 0));
        let _g4_p = publish_worker_load(&state, &p0, load_resp(100, 0, 0));
        let g4 = publish_worker_load(&state, &d0, load_resp(100, 0, 0));
        assert!(decode_idx.snapshot_for(&decodes, Some(&g4)).is_some());

        // Pause retry after `prefill_idx` misses g4 on g2; rotate prefill to g4 and hold its
        // update lock (simulating off-path watcher reconciliation). Retry must reload published
        // coverage and pick g4 (decode KV 100, not surging) instead of stale g2 (decode KV 800).
        let lock_holder = Arc::new(std::sync::Barrier::new(2));
        let lock_release = Arc::new(std::sync::Barrier::new(2));
        let prefill_bg = PoolOverflowIndex {
            inner: Arc::clone(&prefill_idx.inner),
        };
        let prefills_bg = prefills.clone();
        let g4_bg = Arc::clone(&g4);
        let h1 = Arc::clone(&lock_holder);
        let r1 = Arc::clone(&lock_release);
        let worker = std::thread::spawn(move || {
            h1.wait();
            assert!(prefill_bg
                .snapshot_for(&prefills_bg, Some(&g4_bg))
                .is_some());
            let _guard = prefill_bg.inner.update_lock.lock();
            h1.wait();
            r1.wait();
        });

        std::thread_local! {
            static BARRIERS: std::cell::RefCell<
                Option<(Arc<std::sync::Barrier>, Arc<std::sync::Barrier>)>,
            > = const { std::cell::RefCell::new(None) };
            static HOOK_RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        BARRIERS.set(Some((Arc::clone(&lock_holder), Arc::clone(&lock_release))));
        HOOK_RAN.set(false);
        BEFORE_LOCKED_SKIP_CHECK_HOOK.set(Some(|| {
            let Some((h, _r)) = BARRIERS.with(|b| b.borrow().clone()) else {
                return;
            };
            if HOOK_RAN.replace(true) {
                return;
            }
            h.wait();
            h.wait();
        }));
        let selected =
            PoolOverflowIndex::next_pair_loads(Some(&prefill_idx), Some(&decode_idx), Some(&g1))
                .expect("published g4 must be selected during watcher reconciliation");
        BEFORE_LOCKED_SKIP_CHECK_HOOK.set(None);
        if let Some((_, r)) = BARRIERS.take() {
            r.wait();
        }
        worker.join().unwrap();
        assert!(HOOK_RAN.get(), "locked-skip hook must run");
        assert_eq!(selected.stream_sequence().1, g4.stream_sequence().1);
        let d_snap = decode_idx.snapshot_for(&decodes, Some(&selected)).unwrap();
        assert_eq!(
            d_snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(false)
        );
        drop((g1, g2, g4, selected, d_snap));
    }

    #[test]
    fn speculative_retry_discovery_discounts_unselected_views_during_concurrent_publish() {
        for speculative_above_after in [false, true] {
            let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
            let port = if speculative_above_after {
                40802
            } else {
                40800
            };
            let d0 = make_worker(&format!("grpc://ov-spec-d0:{port}"), WorkerType::Decode);
            let unrelated = make_worker(
                &format!("grpc://ov-spec-p0:{}", port + 1),
                WorkerType::Prefill,
            );
            let workers = vec![Arc::clone(&d0)];
            registry.register(Arc::clone(&d0)).unwrap();
            registry.register(Arc::clone(&unrelated)).unwrap();

            let state = LoadState::new(Arc::clone(&registry));
            let index = PoolOverflowIndex::new(
                &workers,
                OverflowSideRule::Decode {
                    surge_kv_threshold_permille: 680,
                    target_ceiling_permille: 450,
                },
                &[],
            )
            .unwrap();

            // Keep 7 older pinned views so 1 pinned current view fills all 8 retention slots.
            let mut older = Vec::new();
            for step in 0..7u16 {
                let g = publish_worker_load(&state, &d0, load_resp(700 + step * 10, 1, 0));
                assert!(index.snapshot_for(&workers, Some(&g)).is_some());
                older.push(g);
            }

            let (after_gen, unheld_weak) = if speculative_above_after {
                // Case B: unheld G12a..=G12a_end verified span (> G11) occupies the 8th slot and
                // enters `candidates` speculatively as a `RetainedLoad` while G12b is selected.
                let g11 = publish_worker_load(&state, &unrelated, load_resp(120, 0, 0));
                let g12a = publish_worker_load(&state, &d0, load_resp(820, 1, 0));
                let g12a_end = publish_worker_load(&state, &unrelated, load_resp(125, 0, 0));
                let unheld = index.snapshot_for(&workers, Some(&g12a)).unwrap();
                assert!(Arc::ptr_eq(
                    &index.snapshot_for(&workers, Some(&g12a_end)).unwrap(),
                    &unheld
                ));
                let weak = Arc::downgrade(&unheld);
                drop((g12a, g12a_end, unheld));
                (g11, weak)
            } else {
                // Case A: unheld G8..=G10 span (<= G11) with G10 pruned from `coverage.sources`.
                let g8 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
                let g9 = publish_worker_load(&state, &unrelated, load_resp(100, 0, 0));
                let g10 = publish_worker_load(&state, &unrelated, load_resp(110, 0, 0));
                let g11 = publish_worker_load(&state, &unrelated, load_resp(120, 0, 0));
                let span = index.snapshot_for(&workers, Some(&g8)).unwrap();
                assert!(Arc::ptr_eq(
                    &index.snapshot_for(&workers, Some(&g10)).unwrap(),
                    &span
                ));
                let weak = Arc::downgrade(&span);
                let g10_seq = g10.stream_sequence().1;
                drop((g8, g10, span));
                let v9 = index.snapshot_for(&workers, Some(&g9)).unwrap();
                assert!(
                    !v9.coverage
                        .load()
                        .sources
                        .iter()
                        .any(|&(seq, _)| seq == g10_seq),
                    "g10 must be pruned from coverage.sources"
                );
                drop((g9, v9));
                (g11, weak)
            };

            // Publish pinned current G12b (leaving the unheld view in the 8th retained slot).
            let g12b = publish_worker_load(&state, &d0, load_resp(850, 1, 0));
            assert!(index.snapshot_for(&workers, Some(&g12b)).is_some());
            assert!(
                unheld_weak.upgrade().is_some(),
                "unheld view must occupy the 8th retained slot before G13 publishes"
            );
            let g13 = publish_worker_load(&state, &d0, load_resp(860, 1, 0));

            std::thread_local! {
                static SYNC_CASE: std::cell::RefCell<Option<(PoolOverflowIndex, Arc<LoadSnapshot>)>> =
                    const { std::cell::RefCell::new(None) };
                static SYNC_RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            }
            SYNC_CASE.set(Some((
                PoolOverflowIndex {
                    inner: Arc::clone(&index.inner),
                },
                Arc::clone(&g13),
            )));
            SYNC_RAN.set(false);
            BEFORE_PAIR_SELECT_HOOK.set(Some(|| {
                let Some((idx, g)) = SYNC_CASE.take() else {
                    return;
                };
                idx.sync_loads(&g);
                SYNC_RAN.set(true);
            }));
            let selected = PoolOverflowIndex::next_pair_loads(None, Some(&index), Some(&after_gen))
                .expect("g12b must be selected");
            BEFORE_PAIR_SELECT_HOOK.set(None);
            assert!(SYNC_RAN.get(), "before-pair-select hook must run");
            assert_eq!(selected.stream_sequence().1, g12b.stream_sequence().1);
            assert!(
                unheld_weak.upgrade().is_none(),
                "speculative_above_after={speculative_above_after}: unheld view must be evicted"
            );
            for (i, g) in older.iter().enumerate() {
                assert!(
                    matches!(
                        index.snapshot_for_status(&workers, Some(g)),
                        SnapshotLookup::Matched(_)
                    ),
                    "speculative_above_after={speculative_above_after}: older pinned view {i} must survive"
                );
            }
            assert!(matches!(
                index.snapshot_for_status(&workers, Some(&g12b)),
                SnapshotLookup::Matched(_)
            ));
            drop((older, after_gen, g12b, g13, selected));
        }
    }

    #[test]
    fn load_feed_attached_skips_internal_retry_pins_and_pin_counter_allocations() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let d0 = make_worker("grpc://ov-fed-d0:40810", WorkerType::Decode);
        let unrelated = make_worker("grpc://ov-fed-p0:40811", WorkerType::Prefill);
        let workers = vec![Arc::clone(&d0)];
        registry.register(Arc::clone(&d0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        index.mark_load_feed_attached();

        let g1 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let g2 = publish_worker_load(&state, &unrelated, load_resp(100, 0, 0));
        let _g3 = publish_worker_load(&state, &d0, load_resp(100, 0, 0));
        let g4 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let view = index.snapshot_for(&workers, Some(&g1)).unwrap();
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&workers, Some(&g2)).unwrap(),
            &view
        ));
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&workers, Some(&g4)).unwrap(),
            &view
        ));
        assert!(view.latest_source.load().is_none());
        assert!(view.coverage.load().primary_source.is_none());
        assert!(g1.existing_pin_counter().is_none());
        assert!(g2.existing_pin_counter().is_none());
        assert!(g4.existing_pin_counter().is_none());
        let _g5 = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));
        let weak_g4 = Arc::downgrade(&g4);
        drop((g1, g2, g4));
        assert!(
            weak_g4.upgrade().is_none(),
            "fed index must not retain dropped LoadSnapshot generations"
        );
        drop(view);
    }

    #[test]
    fn concurrent_feedless_lookups_do_not_block_during_pin_counter_init() {
        use std::sync::mpsc::{self, Receiver, Sender};

        use crate::load::state::set_before_pin_counter_cas_hook;

        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let d0 = make_worker("grpc://ov-pin-race-d0:40820", WorkerType::Decode);
        let unrelated = make_worker("grpc://ov-pin-race-p0:40821", WorkerType::Prefill);
        let workers = vec![Arc::clone(&d0)];
        registry.register(Arc::clone(&d0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();

        let g1 = publish_worker_load(&state, &d0, load_resp(800, 1, 0));
        let g2 = publish_worker_load(&state, &unrelated, load_resp(100, 0, 0));
        let g3 = publish_worker_load(&state, &unrelated, load_resp(110, 0, 0));

        let view = index.snapshot_for(&workers, Some(&g1)).unwrap();
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&workers, Some(&g3)).unwrap(),
            &view
        ));
        assert!(g2.existing_pin_counter().is_none());

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (second_tx, second_rx) = mpsc::channel();

        let t1 = {
            let index = PoolOverflowIndex {
                inner: Arc::clone(&index.inner),
            };
            let workers = workers.clone();
            let g2 = Arc::clone(&g2);
            std::thread::spawn(move || {
                std::thread_local! {
                    static PAUSE: std::cell::RefCell<Option<(Sender<()>, Receiver<()>)>> =
                        const { std::cell::RefCell::new(None) };
                }
                PAUSE.set(Some((entered_tx, release_rx)));
                set_before_pin_counter_cas_hook(Some(|| {
                    if let Some((entered, release)) = PAUSE.take() {
                        let _ = entered.send(());
                        let _ = release.recv();
                    }
                }));
                let res = index.snapshot_for_status(&workers, Some(&g2));
                set_before_pin_counter_cas_hook(None);
                res
            })
        };

        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("first lookup must enter pin_counter initializer");

        let t2 = {
            let index = PoolOverflowIndex {
                inner: Arc::clone(&index.inner),
            };
            let workers = workers.clone();
            let g2 = Arc::clone(&g2);
            std::thread::spawn(move || {
                let res = index.snapshot_for_status(&workers, Some(&g2));
                let _ = second_tx.send(res);
            })
        };

        let second = second_rx.recv_timeout(Duration::from_secs(5));
        let _ = release_tx.send(());
        let first = t1.join().expect("first lookup thread panicked");
        t2.join().expect("second lookup thread panicked");

        let SnapshotLookup::Matched(second_view) =
            second.expect("competing lookup must complete while first initializer is paused")
        else {
            panic!("competing lookup must match covered view");
        };
        let SnapshotLookup::Matched(first_view) = first else {
            panic!("first lookup must match covered view");
        };
        assert!(Arc::ptr_eq(&first_view, &view));
        assert!(Arc::ptr_eq(&second_view, &view));
        let counter = g2
            .existing_pin_counter()
            .expect("pin counter must be installed");
        let g2_seq = g2.stream_sequence().1;
        let coverage = view.coverage.load();
        let matches: Vec<_> = coverage
            .sources
            .iter()
            .filter(|&&(seq, _)| seq == g2_seq)
            .collect();
        assert_eq!(matches.len(), 1, "g2 must be recorded once");
        assert!(matches[0]
            .1
            .pins
            .as_ref()
            .is_some_and(|pins| Arc::ptr_eq(pins, &counter)));
        assert_eq!(Arc::strong_count(&counter), 3);
        drop((coverage, counter, g1, g2, g3, view, first_view, second_view));
    }
}
