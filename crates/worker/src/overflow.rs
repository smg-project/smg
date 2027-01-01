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
const MAX_COVERED_SOURCES: usize = 16;
const MAX_INTERIOR_CARRIED_SOURCES: usize = 4;
const _: () = assert!(2 + MAX_RETAINED_SNAPSHOTS <= crate::runtime::MAX_WATCHER_THRESHOLDS);

/// Snapshot lifecycle: live -> sealing (redirecting lookups during absorption) -> retired.
const SNAP_LIVE: u8 = 0;
const SNAP_SEALING: u8 = 1;
const SNAP_RETIRED: u8 = 2;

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
    static BEFORE_RETIRE_HOOK: std::cell::Cell<Option<fn()>> = const { std::cell::Cell::new(None) };
    static AFTER_RETAINED_STORE_HOOK: std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
    static AFTER_FIND_RETAINED_HOOK: std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
    static AFTER_SKIP_UNRELATED_HOOK: std::cell::Cell<Option<fn()>> =
        const { std::cell::Cell::new(None) };
    static INTERVAL_SWAP_HOOK: std::cell::Cell<Option<fn()>> = const { std::cell::Cell::new(None) };
    static AFTER_INTERVAL_CAS_HOOK: std::cell::Cell<Option<fn()>> =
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
fn before_retire_hook() {
    #[cfg(test)]
    if let Some(f) = BEFORE_RETIRE_HOOK.get() {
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
fn after_find_retained_hook() {
    #[cfg(test)]
    if let Some(f) = AFTER_FIND_RETAINED_HOOK.get() {
        f();
    }
}

#[inline(always)]
fn after_skip_unrelated_hook() {
    #[cfg(test)]
    if let Some(f) = AFTER_SKIP_UNRELATED_HOOK.get() {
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

/// Descending-by-sequence live `sources` with `(seq, added)` included, or `None` when
/// `MAX_COVERED_SOURCES` other live handles are already held.
fn with_source(
    sources: &[(u64, Weak<LoadSnapshot>)],
    seq: u64,
    added: &Weak<LoadSnapshot>,
) -> Option<Vec<(u64, Weak<LoadSnapshot>)>> {
    let mut live: Vec<(u64, Weak<LoadSnapshot>)> = sources
        .iter()
        .filter(|(_, w)| w.strong_count() > 0 && !w.ptr_eq(added))
        .cloned()
        .collect();
    if live.len() >= MAX_COVERED_SOURCES {
        return None;
    }
    let pos = live.partition_point(|&(s, _)| s > seq);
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
    sources: Vec<(u64, Weak<LoadSnapshot>)>,
}

struct RolledCoverage {
    source_sequence: u64,
    verified_sequence: u64,
    latest_sequence: u64,
    extra_intervals: Vec<(u64, u64)>,
}

impl RolledCoverage {
    #[inline]
    fn contains(&self, seq: u64) -> bool {
        (seq >= self.source_sequence && seq <= self.verified_sequence)
            || extra_intervals_contain(&self.extra_intervals, seq)
    }
}

enum CoverMatch {
    Matched,
    SourceCapReached,
    NotCovered,
}

enum ExtendCoverage {
    Recorded,
    IntervalPublishedSourceFull { start: u64 },
    IntervalCapReached,
}

enum SkipUnrelated {
    Covered,
    CoveredCapReached { forward_start: Option<u64> },
    UnchangedFull,
    Changed,
}

enum RetainedLookup {
    Matched(Arc<PoolOverflowSnapshot>),
    SourceCapReached(Arc<PoolOverflowSnapshot>),
    Sealing(Arc<PoolOverflowSnapshot>),
    NotFound,
}

enum FastLookup {
    Done(SnapshotLookup),
    RolloverCovered {
        template: Arc<PoolOverflowSnapshot>,
        replace_current: bool,
        forward_start: Option<u64>,
    },
    RolloverUnchanged(Arc<PoolOverflowSnapshot>),
    SealingMatch(Arc<PoolOverflowSnapshot>),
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

/// Shared pool-sized rankings, loads, and live pressure counters reused across O(1) metadata
/// rollovers when no pool worker's load changed.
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
    source: Option<Weak<LoadSnapshot>>,
    source_stream: u64,
    source_sequence: u64,
    /// Highest sequence contiguous with `source_sequence` having zero load changes for this pool.
    verified_sequence: AtomicU64,
    /// Highest sequence covered across primary and disjoint extra intervals on `source_stream`.
    latest_sequence: AtomicU64,
    /// Fast guard avoiding primary-range merges once coalesced disjoint intervals exist.
    has_extra_intervals: AtomicBool,
    /// Sorted disjoint intervals and descending-by-sequence live handles, replaced atomically.
    coverage: ArcSwap<SnapshotCoverage>,
    state: Arc<PoolSnapshotState>,
    /// Lifecycle state (`SNAP_LIVE`, `SNAP_SEALING`, or `SNAP_RETIRED`).
    lifecycle: AtomicU8,
}

fn clip_coverage_from(template: &PoolOverflowSnapshot, start_seq: u64) -> RolledCoverage {
    let extra = template.coverage.load();
    let primary = (
        template.source_sequence,
        template.verified_sequence.load(Ordering::Acquire),
    );
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(1 + extra.extra_intervals.len());
    for &(s, e) in std::iter::once(&primary).chain(extra.extra_intervals.iter()) {
        if e >= start_seq {
            intervals.push((s.max(start_seq), e));
        }
    }
    intervals.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(intervals.len());
    for (s, e) in intervals {
        if let Some(last) = merged.last_mut() {
            if s <= last.1.saturating_add(1) {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    if merged.first().is_none_or(|first| first.0 > start_seq) {
        merged.insert(0, (start_seq, start_seq));
    }
    let first = merged.remove(0);
    let latest_sequence = merged.last().map_or(first.1, |last| last.1);
    RolledCoverage {
        source_sequence: first.0,
        verified_sequence: first.1,
        latest_sequence,
        extra_intervals: merged,
    }
}

fn normalized_intervals(
    snap: &PoolOverflowSnapshot,
) -> ([(u64, u64); 1 + MAX_EXTRA_COVERAGE_INTERVALS], usize) {
    let primary = (
        snap.source_sequence,
        snap.verified_sequence.load(Ordering::Acquire),
    );
    let coverage = snap.coverage.load();
    let mut raw = [(0u64, 0u64); 1 + MAX_EXTRA_COVERAGE_INTERVALS];
    let mut raw_len = 0usize;
    raw[raw_len] = primary;
    raw_len += 1;
    for &iv in &coverage.extra_intervals {
        if raw_len < raw.len() {
            raw[raw_len] = iv;
            raw_len += 1;
        }
    }
    raw[..raw_len].sort_unstable();
    let mut merged = [(0u64, 0u64); 1 + MAX_EXTRA_COVERAGE_INTERVALS];
    let mut merged_len = 0usize;
    for &(s, e) in &raw[..raw_len] {
        if merged_len > 0 && s <= merged[merged_len - 1].1.saturating_add(1) {
            merged[merged_len - 1].1 = merged[merged_len - 1].1.max(e);
        } else {
            merged[merged_len] = (s, e);
            merged_len += 1;
        }
    }
    (merged, merged_len)
}

fn intervals_subsume(sup: &[(u64, u64)], sub: &[(u64, u64)]) -> bool {
    let mut i = 0usize;
    for &(bs, be) in sub {
        while i < sup.len() && sup[i].1 < bs {
            i += 1;
        }
        if i >= sup.len() || sup[i].0 > bs || sup[i].1 < be {
            return false;
        }
    }
    true
}

fn carry_live_sources(
    template: &PoolOverflowSnapshot,
    rolled: &RolledCoverage,
    loads: &Arc<LoadSnapshot>,
    max_carried: usize,
) -> Vec<(u64, Weak<LoadSnapshot>)> {
    let (stream, seq) = loads.stream_sequence();
    let added = Arc::downgrade(loads);
    let cap = max_carried.min(MAX_COVERED_SOURCES - 1);
    let mut sources = Vec::new();
    if stream != 0 && template.source_stream == stream {
        let coverage = template.coverage.load();
        for &(s, ref weak) in &coverage.sources {
            if sources.len() >= cap {
                break;
            }
            if rolled.contains(s) && weak.strong_count() > 0 && !weak.ptr_eq(&added) {
                sources.push((s, weak.clone()));
            }
        }
    }
    let pos = sources.partition_point(|&(s, _)| s > seq);
    sources.insert(pos, (seq, added));
    sources
}

/// Seals `donor`, transfers its verified intervals and live handles across `survivors` (shedding
/// duplicates already committed to earlier survivors), or unseals `donor` and returns `false`.
fn try_absorb_into_survivors(
    donor: &PoolOverflowSnapshot,
    survivors: &[&PoolOverflowSnapshot],
) -> bool {
    if survivors.is_empty() || !donor.is_live() || donor.source_stream == 0 {
        return false;
    }
    let mut distinct: Vec<*const LoadSnapshot> = Vec::new();
    let mut add_live_ptrs = |snap: &PoolOverflowSnapshot| {
        let cov = snap.coverage.load();
        for (_, w) in &cov.sources {
            if w.strong_count() > 0 {
                let p = w.as_ptr();
                if !distinct.contains(&p) {
                    distinct.push(p);
                }
            }
        }
    };
    for &s in survivors {
        if !s.is_live() || !s.subsumes_coverage(donor) {
            return false;
        }
        add_live_ptrs(s);
    }
    add_live_ptrs(donor);
    if distinct.len() > survivors.len() * MAX_COVERED_SOURCES {
        return false;
    }

    // Seal before reading finalized coverage/sources so concurrent lookups redirect to survivors.
    donor.lifecycle.store(SNAP_SEALING, Ordering::SeqCst);

    for &s in survivors {
        if !s.absorb_verified_intervals(donor) {
            donor.lifecycle.store(SNAP_LIVE, Ordering::SeqCst);
            return false;
        }
    }

    let donor_live: Vec<(u64, Weak<LoadSnapshot>)> = donor
        .coverage
        .load()
        .sources
        .iter()
        .filter(|(_, w)| w.strong_count() > 0)
        .cloned()
        .collect();
    let mut already_in_survivors: Vec<*const LoadSnapshot> = Vec::new();
    for &s in survivors {
        let cov = s.coverage.load();
        for (_, w) in &cov.sources {
            if w.strong_count() > 0 {
                let p = w.as_ptr();
                if !already_in_survivors.contains(&p) {
                    already_in_survivors.push(p);
                }
            }
        }
    }
    let mut remaining: Vec<(u64, Weak<LoadSnapshot>)> = donor_live
        .into_iter()
        .filter(|(_, w)| !already_in_survivors.contains(&w.as_ptr()))
        .collect();
    let mut held_by_prior: Vec<*const LoadSnapshot> = Vec::new();
    for &s in survivors {
        if remaining.is_empty() {
            break;
        }
        s.try_repack_from(&mut remaining, &mut held_by_prior);
    }
    if remaining.iter().all(|(_, w)| w.strong_count() == 0) {
        return true;
    }
    donor.lifecycle.store(SNAP_LIVE, Ordering::SeqCst);
    false
}

/// Propagates any pre-retirement forward extensions and live handles from a retired view onto
/// surviving views sharing the same `PoolSnapshotState`.
fn propagate_evicted_coverage(
    evicted: &PoolOverflowSnapshot,
    survivors_list: &[Arc<PoolOverflowSnapshot>],
    extra_survivor: Option<&Arc<PoolOverflowSnapshot>>,
) {
    if evicted.source_stream == 0 || !evicted.is_retired() {
        return;
    }
    let mut same_state: Vec<&PoolOverflowSnapshot> = Vec::new();
    for surv in extra_survivor
        .into_iter()
        .map(Arc::as_ref)
        .chain(survivors_list.iter().map(Arc::as_ref))
    {
        if Arc::ptr_eq(&surv.state, &evicted.state)
            && surv.source_stream == evicted.source_stream
            && surv.is_live()
            && !same_state.iter().any(|s| ptr::eq(*s, surv))
        {
            same_state.push(surv);
        }
    }
    if same_state.is_empty() {
        return;
    }
    for &surv in &same_state {
        let _ = surv.absorb_verified_intervals(evicted);
    }
    let snap_live: Vec<(u64, Weak<LoadSnapshot>)> = evicted
        .coverage
        .load()
        .sources
        .iter()
        .filter(|(_, w)| w.strong_count() > 0)
        .cloned()
        .collect();
    if snap_live.is_empty() {
        return;
    }
    let mut held: Vec<*const LoadSnapshot> = Vec::new();
    for &surv in &same_state {
        let cov = surv.coverage.load();
        for (_, w) in &cov.sources {
            if w.strong_count() > 0 {
                let p = w.as_ptr();
                if !held.contains(&p) {
                    held.push(p);
                }
            }
        }
    }
    let mut missing: Vec<(u64, Weak<LoadSnapshot>)> = snap_live
        .into_iter()
        .filter(|(_, w)| !held.contains(&w.as_ptr()))
        .collect();
    for &surv in &same_state {
        if missing.is_empty() {
            break;
        }
        let (intervals, iv_len) = normalized_intervals(surv);
        let intervals = &intervals[..iv_len];
        let mut applicable: Vec<(u64, Weak<LoadSnapshot>)> = Vec::new();
        let mut rest: Vec<(u64, Weak<LoadSnapshot>)> = Vec::new();
        for entry in missing {
            if extra_intervals_contain(intervals, entry.0) {
                applicable.push(entry);
            } else {
                rest.push(entry);
            }
        }
        if !applicable.is_empty() {
            let mut no_drop = Vec::new();
            surv.try_repack_from(&mut applicable, &mut no_drop);
            rest.extend(applicable);
        }
        missing = rest;
    }
}

impl PoolOverflowSnapshot {
    #[inline]
    fn is_live(&self) -> bool {
        self.lifecycle.load(Ordering::Acquire) == SNAP_LIVE
    }

    #[inline]
    fn is_live_seq_cst(&self) -> bool {
        self.lifecycle.load(Ordering::SeqCst) == SNAP_LIVE
    }

    #[inline]
    fn is_sealing(&self) -> bool {
        self.lifecycle.load(Ordering::Acquire) == SNAP_SEALING
    }

    #[inline]
    fn is_retired(&self) -> bool {
        self.lifecycle.load(Ordering::Acquire) == SNAP_RETIRED
    }

    #[inline]
    fn covers_handle(&self, loads: &Arc<LoadSnapshot>) -> bool {
        if self
            .source
            .as_ref()
            .is_some_and(|weak| ptr::eq(weak.as_ptr(), Arc::as_ptr(loads)))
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
        let ptr = Arc::as_ptr(loads);
        coverage
            .sources
            .iter()
            .any(|(_, w)| ptr::eq(w.as_ptr(), ptr))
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
    fn match_covered(&self, loads: &Arc<LoadSnapshot>) -> CoverMatch {
        let Some(weak) = self.source.as_ref() else {
            return CoverMatch::NotCovered;
        };
        if ptr::eq(weak.as_ptr(), Arc::as_ptr(loads)) {
            return CoverMatch::Matched;
        }
        let (stream, seq) = loads.stream_sequence();
        if stream == 0 || self.source_stream != stream {
            return CoverMatch::NotCovered;
        }
        if (seq >= self.source_sequence && seq <= self.verified_sequence.load(Ordering::Acquire))
            || seq == self.latest_sequence()
        {
            return if self.ensure_covered_source(loads) {
                CoverMatch::Matched
            } else {
                CoverMatch::SourceCapReached
            };
        }
        let coverage = self.coverage.load();
        let ptr = Arc::as_ptr(loads);
        if coverage
            .sources
            .iter()
            .any(|(_, w)| ptr::eq(w.as_ptr(), ptr))
        {
            return CoverMatch::Matched;
        }
        if !extra_intervals_contain(&coverage.extra_intervals, seq) {
            return CoverMatch::NotCovered;
        }
        if self.try_record_covered_source(loads) {
            CoverMatch::Matched
        } else {
            CoverMatch::SourceCapReached
        }
    }

    #[inline]
    fn latest_sequence(&self) -> u64 {
        self.latest_sequence.load(Ordering::Acquire)
    }

    #[inline]
    fn ensure_covered_source(&self, loads: &Arc<LoadSnapshot>) -> bool {
        let ptr = Arc::as_ptr(loads);
        if self
            .coverage
            .load()
            .sources
            .iter()
            .any(|(_, w)| ptr::eq(w.as_ptr(), ptr))
        {
            return true;
        }
        self.try_record_covered_source(loads)
    }

    #[cold]
    #[inline(never)]
    fn try_record_covered_source(&self, loads: &Arc<LoadSnapshot>) -> bool {
        let seq = loads.stream_sequence().1;
        let added = Arc::downgrade(loads);
        let mut current = self.coverage.load();
        loop {
            if current.sources.iter().any(|(_, w)| w.ptr_eq(&added)) {
                return true;
            }
            let Some(sources) = with_source(&current.sources, seq, &added) else {
                return false;
            };
            let next = Arc::new(SnapshotCoverage {
                extra_intervals: current.extra_intervals.clone(),
                sources,
            });
            let held = self.coverage.compare_and_swap(&current, next);
            if Arc::ptr_eq(&current, &held) {
                return true;
            }
            current = held;
        }
    }

    /// Extends verified intervals to subsume `donor` on the same state, returning `false` if
    /// `donor` starts before `self.source_sequence` or extra intervals are full.
    fn absorb_verified_intervals(&self, donor: &Self) -> bool {
        if self.subsumes_coverage(donor) {
            return true;
        }
        if !Arc::ptr_eq(&self.state, &donor.state)
            || self.source_stream == 0
            || self.source_stream != donor.source_stream
        {
            return false;
        }
        let (intervals, iv_len) = normalized_intervals(donor);
        for &(from, to) in &intervals[..iv_len] {
            if from < self.source_sequence {
                return false;
            }
            if !self.has_extra_intervals.load(Ordering::Acquire)
                && from
                    <= self
                        .verified_sequence
                        .load(Ordering::Acquire)
                        .saturating_add(1)
            {
                if self.verified_sequence.fetch_max(to, Ordering::AcqRel) < to {
                    self.latest_sequence.fetch_max(to, Ordering::AcqRel);
                }
                continue;
            }
            let mut current = self.coverage.load();
            loop {
                let Some(extra_intervals) = with_interval(&current.extra_intervals, from, to)
                else {
                    return false;
                };
                let next = Arc::new(SnapshotCoverage {
                    extra_intervals,
                    sources: current.sources.clone(),
                });
                let held = self.coverage.compare_and_swap(&current, next);
                if Arc::ptr_eq(&current, &held) {
                    break;
                }
                current = held;
            }
            self.has_extra_intervals.store(true, Ordering::Release);
            self.latest_sequence.fetch_max(to, Ordering::AcqRel);
        }
        true
    }

    /// Sheds live handles already committed in `held_by_prior` and fills free slots from
    /// `remaining`, removing placed handles and recording committed pointers in `held_by_prior`.
    fn try_repack_from(
        &self,
        remaining: &mut Vec<(u64, Weak<LoadSnapshot>)>,
        held_by_prior: &mut Vec<*const LoadSnapshot>,
    ) {
        let mut current = self.coverage.load();
        loop {
            let mut live: Vec<(u64, Weak<LoadSnapshot>)> = current
                .sources
                .iter()
                .filter(|(_, w)| w.strong_count() > 0 && !held_by_prior.contains(&w.as_ptr()))
                .cloned()
                .collect();
            let mut placed: Vec<usize> = Vec::new();
            for (idx, &(seq, ref weak)) in remaining.iter().enumerate() {
                if live.len() >= MAX_COVERED_SOURCES {
                    break;
                }
                if weak.strong_count() == 0
                    || held_by_prior.contains(&weak.as_ptr())
                    || live.iter().any(|(_, w)| w.ptr_eq(weak))
                {
                    placed.push(idx);
                    continue;
                }
                let pos = live.partition_point(|&(s, _)| s > seq);
                live.insert(pos, (seq, weak.clone()));
                placed.push(idx);
            }
            let same = live.len() == current.sources.len()
                && live
                    .iter()
                    .zip(current.sources.iter())
                    .all(|((s1, w1), (s2, w2))| s1 == s2 && w1.ptr_eq(w2));
            if same {
                for &idx in placed.iter().rev() {
                    remaining.swap_remove(idx);
                }
                for (_, w) in &live {
                    let p = w.as_ptr();
                    if !held_by_prior.contains(&p) {
                        held_by_prior.push(p);
                    }
                }
                return;
            }
            let committed_ptrs: Vec<*const LoadSnapshot> =
                live.iter().map(|(_, w)| w.as_ptr()).collect();
            let next = Arc::new(SnapshotCoverage {
                extra_intervals: current.extra_intervals.clone(),
                sources: live,
            });
            let held = self.coverage.compare_and_swap(&current, next);
            if Arc::ptr_eq(&current, &held) {
                for &idx in placed.iter().rev() {
                    remaining.swap_remove(idx);
                }
                for p in committed_ptrs {
                    if !held_by_prior.contains(&p) {
                        held_by_prior.push(p);
                    }
                }
                return;
            }
            current = held;
        }
    }

    /// Publishes verified coverage for `from..=to` (where `from` is already covered)
    /// independently of source-slot capacity, deferring handle registration when sources are full.
    fn extend_coverage(&self, from: u64, to: u64, loads: &Arc<LoadSnapshot>) -> ExtendCoverage {
        if !self.has_extra_intervals.load(Ordering::Acquire)
            && from <= self.verified_sequence.load(Ordering::Acquire)
        {
            let recorded = self.ensure_covered_source(loads);
            if self.verified_sequence.fetch_max(to, Ordering::AcqRel) < to {
                self.latest_sequence.fetch_max(to, Ordering::AcqRel);
            }
            return if recorded {
                ExtendCoverage::Recorded
            } else {
                ExtendCoverage::IntervalPublishedSourceFull {
                    start: from.saturating_add(1).min(to),
                }
            };
        }
        self.record_extra_interval(from, to, loads)
    }

    #[cold]
    #[inline(never)]
    fn record_extra_interval(
        &self,
        from: u64,
        to: u64,
        loads: &Arc<LoadSnapshot>,
    ) -> ExtendCoverage {
        let seq = loads.stream_sequence().1;
        let added = Arc::downgrade(loads);
        let mut current = self.coverage.load();
        let recorded;
        loop {
            let Some(extra_intervals) = with_interval(&current.extra_intervals, from, to) else {
                return ExtendCoverage::IntervalCapReached;
            };
            let (sources, did_record) = match with_source(&current.sources, seq, &added) {
                Some(s) => (s, true),
                None => (current.sources.clone(), false),
            };
            interval_swap_hook();
            let next = Arc::new(SnapshotCoverage {
                extra_intervals,
                sources,
            });
            let held = self.coverage.compare_and_swap(&current, next);
            if Arc::ptr_eq(&current, &held) {
                recorded = did_record;
                break;
            }
            current = held;
        }
        after_interval_cas_hook();
        self.has_extra_intervals.store(true, Ordering::Release);
        // Raised last: `match_covered` answers for this sequence without reading `coverage`.
        self.latest_sequence.fetch_max(to, Ordering::AcqRel);
        if recorded {
            ExtendCoverage::Recorded
        } else {
            ExtendCoverage::IntervalPublishedSourceFull {
                start: from.saturating_add(1).min(to),
            }
        }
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

    fn subsumes_coverage(&self, other: &Self) -> bool {
        if !Arc::ptr_eq(&self.state, &other.state)
            || self.source_stream == 0
            || self.source_stream != other.source_stream
        {
            return false;
        }
        let self_ver = self.verified_sequence.load(Ordering::Acquire);
        let self_max = self_ver.max(self.latest_sequence());
        let other_max = other
            .verified_sequence
            .load(Ordering::Acquire)
            .max(other.latest_sequence());
        if other.source_sequence >= self.source_sequence && other_max <= self_ver {
            return true;
        }
        if other_max > self_max {
            return false;
        }
        let (sup, sup_len) = normalized_intervals(self);
        let (sub, sub_len) = normalized_intervals(other);
        intervals_subsume(&sup[..sup_len], &sub[..sub_len])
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
        if self.is_retired() {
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
        if self.is_retired() {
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
    topology: Arc<CutTopology>,
    background_registered: AtomicBool,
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
        // state continuously; deduplicate by `PoolSnapshotState` pointer across shared-state views.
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

    pub(crate) fn on_worker_load_changed(&self, idx: usize, rt: &WorkerRuntime) {
        self.on_worker_routing_changed(idx, rt);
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
            return match cached.match_covered(loads) {
                CoverMatch::Matched => SkipUnrelated::Covered,
                CoverMatch::SourceCapReached => SkipUnrelated::CoveredCapReached {
                    forward_start: None,
                },
                CoverMatch::NotCovered => SkipUnrelated::Changed,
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
        match cached.extend_coverage(latest, seq, loads) {
            ExtendCoverage::Recorded => SkipUnrelated::Covered,
            ExtendCoverage::IntervalPublishedSourceFull { start } => {
                SkipUnrelated::CoveredCapReached {
                    forward_start: Some(start),
                }
            }
            ExtendCoverage::IntervalCapReached => SkipUnrelated::UnchangedFull,
        }
    }

    fn find_retained(&self, loads: &Arc<LoadSnapshot>) -> RetainedLookup {
        let retained = self.retained.load();
        let mut full_match: Option<Arc<PoolOverflowSnapshot>> = None;
        let mut sealing_match: Option<Arc<PoolOverflowSnapshot>> = None;
        for snap in retained.iter() {
            let state = snap.lifecycle.load(Ordering::Acquire);
            if state == SNAP_RETIRED {
                continue;
            }
            if state == SNAP_SEALING {
                if sealing_match.is_none() && snap.covers_handle(loads) {
                    sealing_match = Some(Arc::clone(snap));
                }
                continue;
            }
            match snap.match_covered(loads) {
                CoverMatch::Matched if snap.is_live_seq_cst() => {
                    return RetainedLookup::Matched(Arc::clone(snap));
                }
                CoverMatch::SourceCapReached if full_match.is_none() && snap.is_live_seq_cst() => {
                    full_match = Some(Arc::clone(snap));
                }
                CoverMatch::Matched | CoverMatch::SourceCapReached
                    if sealing_match.is_none() && snap.is_sealing() =>
                {
                    sealing_match = Some(Arc::clone(snap));
                }
                CoverMatch::Matched | CoverMatch::SourceCapReached | CoverMatch::NotCovered => {}
            }
        }
        if let Some(full) = full_match {
            return RetainedLookup::SourceCapReached(full);
        }
        sealing_match.map_or(RetainedLookup::NotFound, RetainedLookup::Sealing)
    }

    fn collect_live_loads(&self, after: Option<&LoadSnapshot>, out: &mut Vec<Arc<LoadSnapshot>>) {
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
            let coverage = snap.coverage.load();
            for &(seq, ref weak) in &coverage.sources {
                if min_seq.is_some_and(|min| seq <= min) {
                    break;
                }
                if let Some(loads) = weak.upgrade() {
                    if !out.iter().any(|existing| Arc::ptr_eq(existing, &loads)) {
                        out.push(loads);
                    }
                }
            }
        };
        if !current.is_retired() {
            push_from(&current);
        }
        if stream == 0 {
            return;
        }
        if let Some(building) = self.building.load_full() {
            if !building.is_retired() && building.source_stream == stream {
                push_from(&building);
            }
        }
        for snap in self.retained.load().iter() {
            if !snap.is_retired() && snap.source_stream == stream {
                push_from(snap);
            }
        }
    }

    fn try_skip_same_state_retained(
        &self,
        existing: &PoolOverflowSnapshot,
        loads: &Arc<LoadSnapshot>,
    ) -> Option<FastLookup> {
        let (stream, _) = loads.stream_sequence();
        if stream == 0 || existing.source_stream != stream {
            return None;
        }
        let mut fallback: Option<FastLookup> = None;
        for ret in self.retained.load().iter() {
            if !ret.is_live()
                || !Arc::ptr_eq(&ret.state, &existing.state)
                || ret.source_stream != stream
            {
                continue;
            }
            match self.try_skip_unrelated(ret, loads) {
                SkipUnrelated::Covered if ret.is_live_seq_cst() => {
                    return Some(FastLookup::Done(SnapshotLookup::Matched(Arc::clone(ret))));
                }
                SkipUnrelated::CoveredCapReached { forward_start }
                    if fallback.is_none() && ret.is_live_seq_cst() =>
                {
                    fallback = Some(FastLookup::RolloverCovered {
                        template: Arc::clone(ret),
                        replace_current: false,
                        forward_start,
                    });
                }
                SkipUnrelated::UnchangedFull if fallback.is_none() && ret.is_live_seq_cst() => {
                    fallback = Some(FastLookup::RolloverUnchanged(Arc::clone(ret)));
                }
                SkipUnrelated::Covered
                | SkipUnrelated::CoveredCapReached { .. }
                | SkipUnrelated::UnchangedFull
                | SkipUnrelated::Changed => {}
            }
        }
        fallback
    }

    fn lookup_existing(
        &self,
        cached: Option<&Arc<PoolOverflowSnapshot>>,
        loads: &Arc<LoadSnapshot>,
    ) -> FastLookup {
        let Some(existing) = cached else {
            return FastLookup::NeedBuild;
        };
        let existing_state = existing.lifecycle.load(Ordering::Acquire);
        let existing_live = existing_state == SNAP_LIVE;
        let mut full_match: Option<(Arc<PoolOverflowSnapshot>, bool)> = None;
        let mut sealing_match: Option<Arc<PoolOverflowSnapshot>> = None;
        if existing_live {
            match existing.match_covered(loads) {
                CoverMatch::Matched if existing.is_live_seq_cst() => {
                    return FastLookup::Done(SnapshotLookup::Matched(Arc::clone(existing)));
                }
                CoverMatch::SourceCapReached if existing.is_live_seq_cst() => {
                    full_match = Some((Arc::clone(existing), true));
                }
                CoverMatch::Matched | CoverMatch::SourceCapReached if existing.is_sealing() => {
                    sealing_match = Some(Arc::clone(existing));
                }
                CoverMatch::Matched | CoverMatch::SourceCapReached | CoverMatch::NotCovered => {}
            }
        } else if existing_state == SNAP_SEALING && existing.covers_handle(loads) {
            sealing_match = Some(Arc::clone(existing));
        }
        match self.find_retained(loads) {
            RetainedLookup::Matched(ret) => return FastLookup::Done(SnapshotLookup::Matched(ret)),
            RetainedLookup::SourceCapReached(ret) if full_match.is_none() => {
                full_match = Some((ret, false));
            }
            RetainedLookup::Sealing(ret) if sealing_match.is_none() => {
                sealing_match = Some(ret);
            }
            RetainedLookup::SourceCapReached(_)
            | RetainedLookup::Sealing(_)
            | RetainedLookup::NotFound => {}
        }
        after_find_retained_hook();
        let (stream, seq) = loads.stream_sequence();
        if let Some((template, replace_current)) = full_match {
            return FastLookup::RolloverCovered {
                template,
                replace_current,
                forward_start: None,
            };
        }
        if !existing_live || !existing.is_live() {
            if stream != 0 && existing.source_stream == stream {
                if let Some(found) = self.try_skip_same_state_retained(existing, loads) {
                    return found;
                }
                if let Some(sealing) = sealing_match {
                    return FastLookup::SealingMatch(sealing);
                }
                if existing.is_retired() && seq <= existing.latest_sequence() {
                    return FastLookup::Done(SnapshotLookup::Retired);
                }
            }
            if let Some(sealing) = sealing_match {
                return FastLookup::SealingMatch(sealing);
            }
            return FastLookup::NeedBuild;
        }
        if let Some(sealing) = sealing_match {
            return FastLookup::SealingMatch(sealing);
        }
        let fallback_retained = || match self.find_retained(loads) {
            RetainedLookup::Matched(ret) => FastLookup::Done(SnapshotLookup::Matched(ret)),
            RetainedLookup::SourceCapReached(ret) => FastLookup::RolloverCovered {
                template: ret,
                replace_current: false,
                forward_start: None,
            },
            RetainedLookup::Sealing(ret) => self
                .try_skip_same_state_retained(existing, loads)
                .unwrap_or(FastLookup::SealingMatch(ret)),
            RetainedLookup::NotFound => self
                .try_skip_same_state_retained(existing, loads)
                .unwrap_or_else(|| {
                    if existing.is_sealing() && existing.covers_handle(loads) {
                        FastLookup::SealingMatch(Arc::clone(existing))
                    } else {
                        FastLookup::NeedBuild
                    }
                }),
        };
        let skip = self.try_skip_unrelated(existing, loads);
        after_skip_unrelated_hook();
        match skip {
            SkipUnrelated::Covered => {
                return if existing.is_live_seq_cst() {
                    FastLookup::Done(SnapshotLookup::Matched(Arc::clone(existing)))
                } else {
                    fallback_retained()
                };
            }
            SkipUnrelated::CoveredCapReached { forward_start } => {
                return if existing.is_live_seq_cst() {
                    FastLookup::RolloverCovered {
                        template: Arc::clone(existing),
                        replace_current: true,
                        forward_start,
                    }
                } else {
                    fallback_retained()
                };
            }
            SkipUnrelated::UnchangedFull => {
                return if existing.is_live_seq_cst() {
                    FastLookup::RolloverUnchanged(Arc::clone(existing))
                } else {
                    fallback_retained()
                };
            }
            SkipUnrelated::Changed => {}
        }
        if stream != 0 && existing.source_stream == stream && seq < existing.latest_sequence() {
            return match existing.match_covered(loads) {
                CoverMatch::Matched if existing.is_live_seq_cst() => {
                    FastLookup::Done(SnapshotLookup::Matched(Arc::clone(existing)))
                }
                CoverMatch::SourceCapReached if existing.is_live_seq_cst() => {
                    FastLookup::RolloverCovered {
                        template: Arc::clone(existing),
                        replace_current: true,
                        forward_start: None,
                    }
                }
                CoverMatch::Matched | CoverMatch::SourceCapReached => fallback_retained(),
                CoverMatch::NotCovered => {
                    if existing.is_live_seq_cst() {
                        FastLookup::Done(SnapshotLookup::Retired)
                    } else {
                        match fallback_retained() {
                            FastLookup::NeedBuild => {
                                if existing.is_retired() {
                                    FastLookup::Done(SnapshotLookup::Retired)
                                } else {
                                    FastLookup::NeedBuild
                                }
                            }
                            other => other,
                        }
                    }
                }
            };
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
        front: Option<&Arc<PoolOverflowSnapshot>>,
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
        // Hold borrows so `Arc::strong_count` reflects only published + caller handles.
        let mut candidates: Vec<&Arc<PoolOverflowSnapshot>> =
            Vec::with_capacity(1 + old_retained.len());
        if front.is_none() {
            if let Some(prev) = cached {
                candidates.push(prev);
            }
        }
        for snap in old_retained.iter() {
            if front.is_none_or(|f| !Arc::ptr_eq(f, snap))
                && !candidates.iter().any(|c| Arc::ptr_eq(c, snap))
            {
                candidates.push(snap);
            }
        }
        let live_sources: Vec<Vec<(u64, Weak<LoadSnapshot>)>> = candidates
            .iter()
            .map(|snap| {
                snap.coverage
                    .load()
                    .sources
                    .iter()
                    .filter(|(_, w)| w.strong_count() > 0)
                    .cloned()
                    .collect()
            })
            .collect();
        let mut covered_sources: Vec<*const LoadSnapshot> = Vec::new();
        let add_sources = |entries: &[(u64, Weak<LoadSnapshot>)],
                           covered: &mut Vec<*const LoadSnapshot>| {
            for (_, w) in entries {
                let p = w.as_ptr();
                if !covered.contains(&p) {
                    covered.push(p);
                }
            }
        };
        if let Some(first) = front {
            let first_live: Vec<(u64, Weak<LoadSnapshot>)> = first
                .coverage
                .load()
                .sources
                .iter()
                .filter(|(_, w)| w.strong_count() > 0)
                .cloned()
                .collect();
            add_sources(&first_live, &mut covered_sources);
        }

        let try_free_slot = |keep: &mut [bool], kept: &mut usize| -> bool {
            for k in (0..candidates.len()).rev() {
                if !keep[k] || has_external_reader(candidates[k]) {
                    continue;
                }
                let mut survivors: Vec<&PoolOverflowSnapshot> = Vec::new();
                if let Some(f) = front {
                    if f.subsumes_coverage(candidates[k]) {
                        survivors.push(f.as_ref());
                    }
                }
                for (m, other) in candidates.iter().enumerate() {
                    if keep[m] && m != k && other.subsumes_coverage(candidates[k]) {
                        survivors.push(other.as_ref());
                    }
                }
                if try_absorb_into_survivors(candidates[k], &survivors) {
                    keep[k] = false;
                    *kept -= 1;
                    return true;
                }
            }
            false
        };

        let try_swap_narrower = |wide_idx: usize, keep: &mut [bool]| -> bool {
            let wide = candidates[wide_idx];
            for k in (0..candidates.len()).rev() {
                if !keep[k]
                    || has_external_reader(candidates[k])
                    || !wide.subsumes_coverage(candidates[k])
                    || candidates[k].subsumes_coverage(wide)
                {
                    continue;
                }
                let mut survivors: Vec<&PoolOverflowSnapshot> = vec![wide.as_ref()];
                if let Some(f) = front {
                    if f.subsumes_coverage(candidates[k]) {
                        survivors.push(f.as_ref());
                    }
                }
                for (m, other) in candidates.iter().enumerate() {
                    if keep[m] && m != k && other.subsumes_coverage(candidates[k]) {
                        survivors.push(other.as_ref());
                    }
                }
                if try_absorb_into_survivors(candidates[k], &survivors) {
                    keep[k] = false;
                    keep[wide_idx] = true;
                    return true;
                }
            }
            false
        };

        let mut keep = vec![false; candidates.len()];
        let mut kept = usize::from(front.is_some());
        // 1. Keep essential live views newest-first; repack same-state spans only when full.
        for (i, snap) in candidates.iter().enumerate() {
            if keep[i] || !snap.is_live() {
                continue;
            }
            if has_external_reader(snap) {
                if kept >= MAX_RETAINED_SNAPSHOTS && !try_free_slot(&mut keep, &mut kept) {
                    if try_swap_narrower(i, &mut keep) {
                        add_sources(&live_sources[i], &mut covered_sources);
                    }
                    continue;
                }
                keep[i] = true;
                kept += 1;
                add_sources(&live_sources[i], &mut covered_sources);
                continue;
            }
            let uncovered: Vec<(u64, Weak<LoadSnapshot>)> = live_sources[i]
                .iter()
                .filter(|(_, w)| !covered_sources.contains(&w.as_ptr()))
                .cloned()
                .collect();
            if uncovered.is_empty() {
                continue;
            }
            if kept >= MAX_RETAINED_SNAPSHOTS {
                let kept_subsumers: Vec<&PoolOverflowSnapshot> = front
                    .into_iter()
                    .map(Arc::as_ref)
                    .chain(
                        candidates
                            .iter()
                            .enumerate()
                            .filter_map(|(k, c)| keep[k].then_some(c.as_ref())),
                    )
                    .filter(|s| s.subsumes_coverage(snap))
                    .collect();
                if try_absorb_into_survivors(snap, &kept_subsumers) {
                    add_sources(&uncovered, &mut covered_sources);
                    continue;
                }
                if !try_free_slot(&mut keep, &mut kept) {
                    if try_swap_narrower(i, &mut keep) {
                        add_sources(&live_sources[i], &mut covered_sources);
                    }
                    continue;
                }
            }
            let mut chosen = i;
            let mut chosen_new = uncovered.len();
            let already_covers_uncovered = |cand_idx: usize| -> bool {
                uncovered.iter().all(|(_, w)| {
                    live_sources[cand_idx]
                        .iter()
                        .any(|(_, cw)| ptr::eq(cw.as_ptr(), w.as_ptr()))
                })
            };
            for j in 0..candidates.len() {
                if keep[j] || j == chosen || !candidates[j].is_live() {
                    continue;
                }
                if !candidates[j].subsumes_coverage(candidates[chosen])
                    || !already_covers_uncovered(j)
                {
                    continue;
                }
                let j_new = live_sources[j]
                    .iter()
                    .filter(|(_, w)| !covered_sources.contains(&w.as_ptr()))
                    .count();
                let strictly_wider = !candidates[chosen].subsumes_coverage(candidates[j]);
                let upgrades_reader =
                    !has_external_reader(candidates[chosen]) && has_external_reader(candidates[j]);
                if strictly_wider || j_new > chosen_new || upgrades_reader {
                    chosen = j;
                    chosen_new = j_new;
                }
            }
            keep[chosen] = true;
            kept += 1;
            add_sources(&live_sources[chosen], &mut covered_sources);
        }
        // 2. Preserve maximal verified spans in spare slots, or swap in a strictly wider span.
        for (i, snap) in candidates.iter().enumerate() {
            if keep[i] || !snap.is_live() || !snap.has_verified_span() {
                continue;
            }
            let dominated = front.is_some_and(|f| f.subsumes_coverage(snap))
                || candidates.iter().enumerate().any(|(k, other)| {
                    if k == i || !other.is_live() || !other.subsumes_coverage(snap) {
                        return false;
                    }
                    keep[k]
                        || (other.has_verified_span() && (!snap.subsumes_coverage(other) || k < i))
                });
            if dominated {
                continue;
            }
            if kept < MAX_RETAINED_SNAPSHOTS {
                keep[i] = true;
                kept += 1;
                continue;
            }
            let _ = try_swap_narrower(i, &mut keep);
        }
        let mut next_retained = Vec::with_capacity(kept);
        let mut evicted = Vec::new();
        if let Some(first) = front {
            next_retained.push(Arc::clone(first));
        }
        for (snap, keep_it) in candidates.into_iter().zip(keep) {
            if keep_it {
                next_retained.push(Arc::clone(snap));
            } else {
                evicted.push(Arc::clone(snap));
            }
        }
        (next_retained, evicted)
    }

    fn publish_rollover(
        self: &Arc<Self>,
        cached: Option<&Arc<PoolOverflowSnapshot>>,
        loads: &Arc<LoadSnapshot>,
        state: Arc<PoolSnapshotState>,
        rolled: RolledCoverage,
        sources: Vec<(u64, Weak<LoadSnapshot>)>,
        replace_current: bool,
    ) -> Arc<PoolOverflowSnapshot> {
        let (source_stream, _) = loads.stream_sequence();
        let source_weak = Arc::downgrade(loads);
        let has_extra_intervals = !rolled.extra_intervals.is_empty();
        let coverage = ArcSwap::from_pointee(SnapshotCoverage {
            extra_intervals: rolled.extra_intervals,
            sources,
        });
        let next = Arc::new(PoolOverflowSnapshot {
            source: Some(source_weak),
            source_stream,
            source_sequence: rolled.source_sequence,
            verified_sequence: AtomicU64::new(rolled.verified_sequence),
            latest_sequence: AtomicU64::new(rolled.latest_sequence),
            has_extra_intervals: AtomicBool::new(has_extra_intervals),
            coverage,
            state,
            lifecycle: AtomicU8::new(SNAP_LIVE),
        });
        // Keep `next` reachable to callbacks and `collect_live_loads` across repacking and swap.
        self.building.store(Some(Arc::clone(&next)));
        fence(Ordering::SeqCst);
        let (next_retained, evicted) =
            self.select_retained(cached, (!replace_current).then_some(&next));
        // Retire distinct-state evicted views before detaching them from runtime callbacks.
        for snap in &evicted {
            if !Arc::ptr_eq(&snap.state, &next.state) {
                snap.lifecycle.store(SNAP_RETIRED, Ordering::SeqCst);
            }
        }
        fence(Ordering::SeqCst);
        for snap in &evicted {
            if !Arc::ptr_eq(&snap.state, &next.state) {
                propagate_evicted_coverage(snap, &next_retained, None);
            }
        }
        let next_retained = Arc::new(next_retained);
        self.retained.store(Arc::clone(&next_retained));
        if replace_current {
            self.snapshot.store(Some(Arc::clone(&next)));
        }
        after_retained_store_hook();
        for snap in &evicted {
            if Arc::ptr_eq(&snap.state, &next.state) {
                snap.lifecycle.store(SNAP_RETIRED, Ordering::SeqCst);
            }
        }
        fence(Ordering::SeqCst);
        for snap in &evicted {
            if Arc::ptr_eq(&snap.state, &next.state) {
                propagate_evicted_coverage(snap, &next_retained, Some(&next));
            }
        }
        self.building.store(None);
        next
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
            }),
            state,
            lifecycle: AtomicU8::new(SNAP_LIVE),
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
        let source_weak = Arc::downgrade(loads);
        let coverage = ArcSwap::from_pointee(SnapshotCoverage {
            extra_intervals: Vec::new(),
            sources: vec![(source_sequence, source_weak.clone())],
        });
        let state = self.make_snapshot_state(data);
        let next = Arc::new(PoolOverflowSnapshot {
            source: Some(source_weak),
            source_stream,
            source_sequence,
            verified_sequence: AtomicU64::new(source_sequence),
            latest_sequence: AtomicU64::new(source_sequence),
            has_extra_intervals: AtomicBool::new(false),
            coverage,
            state,
            lifecycle: AtomicU8::new(SNAP_LIVE),
        });

        let (next_retained, evicted) = self.select_retained(cached, None);
        let next_retained = Arc::new(next_retained);
        before_retire_hook();
        // Retire evicted views before detaching them from `retained` so callbacks never miss a
        // live view; propagate any pre-retire extensions onto surviving same-state views.
        for snap in &evicted {
            snap.lifecycle.store(SNAP_RETIRED, Ordering::SeqCst);
        }
        fence(Ordering::SeqCst);
        for snap in &evicted {
            propagate_evicted_coverage(snap, &next_retained, None);
        }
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
        rollover_hint: Option<(*const PoolOverflowSnapshot, u64)>,
    ) -> SnapshotLookup {
        let cached = self.snapshot.load_full();
        match self.lookup_existing(cached.as_ref(), loads) {
            FastLookup::Done(status) => return status,
            FastLookup::RolloverCovered {
                template,
                replace_current,
                forward_start,
            } => {
                let effective_forward = forward_start.or_else(|| {
                    rollover_hint.and_then(|(hint_ptr, hint_start)| {
                        ptr::eq(Arc::as_ptr(&template), hint_ptr).then_some(hint_start)
                    })
                });
                let (start, max_carried) = match effective_forward {
                    Some(fwd) => (fwd, MAX_COVERED_SOURCES - 1),
                    None => (template.source_sequence, MAX_INTERIOR_CARRIED_SOURCES),
                };
                let state = Arc::clone(&template.state);
                let rolled = clip_coverage_from(&template, start);
                let sources = carry_live_sources(&template, &rolled, loads, max_carried);
                drop(template);
                return SnapshotLookup::Matched(self.publish_rollover(
                    cached.as_ref(),
                    loads,
                    state,
                    rolled,
                    sources,
                    replace_current,
                ));
            }
            FastLookup::RolloverUnchanged(_)
            | FastLookup::SealingMatch(_)
            | FastLookup::NeedBuild => {}
        }

        // Delta-filtered rebuild: finds touched pool workers in O(Δ) via `changed_since`, then
        // updates coverage or rebuilds the pool snapshot without re-attaching routing observers.
        if let Some(existing) = cached.as_ref() {
            let (stream, seq) = loads.stream_sequence();
            let latest = existing.latest_sequence();
            if stream != 0 && existing.source_stream == stream && seq <= latest {
                return match existing.match_covered(loads) {
                    CoverMatch::Matched => SnapshotLookup::Matched(Arc::clone(existing)),
                    CoverMatch::SourceCapReached => {
                        let (start, max_carried) = match rollover_hint {
                            Some((hint_ptr, hint_start))
                                if ptr::eq(Arc::as_ptr(existing), hint_ptr) =>
                            {
                                (hint_start, MAX_COVERED_SOURCES - 1)
                            }
                            _ => (existing.source_sequence, MAX_INTERIOR_CARRIED_SOURCES),
                        };
                        let rolled = clip_coverage_from(existing, start);
                        let sources = carry_live_sources(existing, &rolled, loads, max_carried);
                        SnapshotLookup::Matched(self.publish_rollover(
                            Some(existing),
                            loads,
                            Arc::clone(&existing.state),
                            rolled,
                            sources,
                            true,
                        ))
                    }
                    CoverMatch::NotCovered => SnapshotLookup::Retired,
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
                    match existing.extend_coverage(latest, seq, loads) {
                        ExtendCoverage::Recorded => {
                            return SnapshotLookup::Matched(Arc::clone(existing));
                        }
                        ExtendCoverage::IntervalPublishedSourceFull { start } => {
                            let rolled = clip_coverage_from(existing, start);
                            let sources = carry_live_sources(
                                existing,
                                &rolled,
                                loads,
                                MAX_COVERED_SOURCES - 1,
                            );
                            return SnapshotLookup::Matched(self.publish_rollover(
                                Some(existing),
                                loads,
                                Arc::clone(&existing.state),
                                rolled,
                                sources,
                                true,
                            ));
                        }
                        ExtendCoverage::IntervalCapReached => {}
                    }
                    let cur_latest = existing.latest_sequence();
                    if seq <= cur_latest {
                        if matches!(existing.match_covered(loads), CoverMatch::Matched) {
                            return SnapshotLookup::Matched(Arc::clone(existing));
                        }
                        let rolled = clip_coverage_from(existing, existing.source_sequence);
                        let sources = carry_live_sources(
                            existing,
                            &rolled,
                            loads,
                            MAX_INTERIOR_CARRIED_SOURCES,
                        );
                        return SnapshotLookup::Matched(self.publish_rollover(
                            Some(existing),
                            loads,
                            Arc::clone(&existing.state),
                            rolled,
                            sources,
                            true,
                        ));
                    }
                    let rolled = RolledCoverage {
                        source_sequence: cur_latest.saturating_add(1),
                        verified_sequence: seq,
                        latest_sequence: seq,
                        extra_intervals: Vec::new(),
                    };
                    return SnapshotLookup::Matched(self.publish_rollover(
                        Some(existing),
                        loads,
                        Arc::clone(&existing.state),
                        rolled,
                        vec![(seq, Arc::downgrade(loads))],
                        true,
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
                if matches!(existing.match_covered(loads), CoverMatch::Matched) {
                    return Some(Arc::clone(existing));
                }
                let latest = existing.latest_sequence();
                if seq == latest.saturating_add(1) {
                    match existing.extend_coverage(latest, seq, loads) {
                        ExtendCoverage::Recorded => return Some(Arc::clone(existing)),
                        ExtendCoverage::IntervalPublishedSourceFull { start } => {
                            let rolled = clip_coverage_from(existing, start);
                            let sources = carry_live_sources(
                                existing,
                                &rolled,
                                loads,
                                MAX_COVERED_SOURCES - 1,
                            );
                            return Some(self.publish_rollover(
                                Some(existing),
                                loads,
                                Arc::clone(&existing.state),
                                rolled,
                                sources,
                                true,
                            ));
                        }
                        ExtendCoverage::IntervalCapReached => {}
                    }
                } else if seq > latest {
                    match existing.record_extra_interval(seq, seq, loads) {
                        ExtendCoverage::Recorded => return Some(Arc::clone(existing)),
                        ExtendCoverage::IntervalPublishedSourceFull { start } => {
                            let rolled = clip_coverage_from(existing, start);
                            let sources = carry_live_sources(
                                existing,
                                &rolled,
                                loads,
                                MAX_COVERED_SOURCES - 1,
                            );
                            return Some(self.publish_rollover(
                                Some(existing),
                                loads,
                                Arc::clone(&existing.state),
                                rolled,
                                sources,
                                true,
                            ));
                        }
                        ExtendCoverage::IntervalCapReached => {}
                    }
                }
                if seq <= existing.latest_sequence() {
                    let rolled = clip_coverage_from(existing, existing.source_sequence);
                    let sources =
                        carry_live_sources(existing, &rolled, loads, MAX_INTERIOR_CARRIED_SOURCES);
                    return Some(self.publish_rollover(
                        Some(existing),
                        loads,
                        Arc::clone(&existing.state),
                        rolled,
                        sources,
                        true,
                    ));
                }
            }
            let rolled = RolledCoverage {
                source_sequence: seq,
                verified_sequence: seq,
                latest_sequence: seq,
                extra_intervals: Vec::new(),
            };
            return Some(self.publish_rollover(
                Some(existing),
                loads,
                Arc::clone(&existing.state),
                rolled,
                vec![(seq, Arc::downgrade(loads))],
                true,
            ));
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
            topology,
            background_registered: AtomicBool::new(false),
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

    /// Drain any deferred observer refreshes off both registry publication and placement paths.
    #[inline]
    pub fn drain_deferred_refreshes(&self) {
        self.inner.roster.run_deferred_refreshes();
    }

    /// Update this pool's overflow snapshot off the request path when a new [`LoadSnapshot`]
    /// arrives from the load monitor.
    pub fn sync_loads(&self, loads: &Arc<LoadSnapshot>) {
        self.inner.roster.run_deferred_refreshes();
        let (template, rollover_hint) = {
            let cached = self.inner.snapshot.load_full();
            match self.inner.lookup_existing(cached.as_ref(), loads) {
                FastLookup::Done(_) => return,
                FastLookup::RolloverCovered {
                    template,
                    forward_start: Some(start),
                    ..
                } => {
                    let ptr = Arc::as_ptr(&template);
                    (Some(template), Some((ptr, start)))
                }
                FastLookup::RolloverCovered { .. }
                | FastLookup::RolloverUnchanged(_)
                | FastLookup::SealingMatch(_)
                | FastLookup::NeedBuild => (None, None),
            }
        };
        let _guard = self.inner.update_lock.lock();
        // Keep `template` alive until `update_lock` is held so its address cannot be reused, then
        // drop before `apply_under_lock` inspects `Arc::strong_count`.
        drop(template);
        let _ = self.inner.apply_under_lock(None, loads, rollover_hint);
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
            return true;
        };
        if !current.is_retired() && current.covers_handle(loads) {
            return true;
        }
        if self
            .inner
            .retained
            .load()
            .iter()
            .any(|snap| !snap.is_retired() && snap.covers_handle(loads))
        {
            return true;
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
        let mut candidates = Vec::new();
        if let Some(p) = prefill {
            p.inner.collect_live_loads(after, &mut candidates);
        }
        if let Some(d) = decode {
            d.inner.collect_live_loads(after, &mut candidates);
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_unstable_by_key(|a| std::cmp::Reverse(a.stream_sequence().1));
        candidates
            .iter()
            .find(|c| {
                prefill.is_none_or(|p| p.accepts_loads(c))
                    && decode.is_none_or(|d| d.accepts_loads(c))
            })
            .or_else(|| candidates.first())
            .cloned()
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
        let (fallback, rollover_hint) = {
            let cached = self.inner.snapshot.load_full();
            match self.inner.lookup_existing(cached.as_ref(), loads) {
                FastLookup::Done(status) => return status,
                FastLookup::RolloverCovered {
                    template,
                    forward_start,
                    ..
                } => {
                    let hint = forward_start.map(|start| (Arc::as_ptr(&template), start));
                    (Some(template), hint)
                }
                FastLookup::RolloverUnchanged(template) | FastLookup::SealingMatch(template) => {
                    (Some(template), None)
                }
                FastLookup::NeedBuild => (None, None),
            }
        };
        let Some(_guard) = self.inner.update_lock.try_lock() else {
            let Some(template) = fallback else {
                return SnapshotLookup::Unavailable;
            };
            if !template.is_retired() {
                return SnapshotLookup::Matched(template);
            }
            drop(template);
            let cached = self.inner.snapshot.load_full();
            return match self.inner.lookup_existing(cached.as_ref(), loads) {
                FastLookup::Done(status) => status,
                FastLookup::RolloverCovered { template, .. }
                | FastLookup::RolloverUnchanged(template)
                | FastLookup::SealingMatch(template)
                    if !template.is_retired() =>
                {
                    SnapshotLookup::Matched(template)
                }
                FastLookup::RolloverCovered { .. } => SnapshotLookup::Retired,
                FastLookup::RolloverUnchanged(_)
                | FastLookup::SealingMatch(_)
                | FastLookup::NeedBuild => SnapshotLookup::Unavailable,
            };
        };
        drop(fallback);
        self.inner
            .apply_under_lock(Some(workers), loads, rollover_hint)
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
            assert!(matches!(
                view.record_extra_interval(sequence, sequence, to),
                ExtendCoverage::Recorded
            ));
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
        let _later = publish_worker_load(&state, &workers[0], load_resp(100, 0, 0));
        drop(surging.pop());
        assert_eq!(
            PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
                .map(|l| l.stream_sequence().1),
            Some(surging[3].stream_sequence().1),
            "nested writer's source handle must also survive outer CAS retry"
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
    fn next_pair_loads_returns_the_newest_held_report_of_the_view() {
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
        assert!(index.snapshot_for(&workers, Some(&second)).is_some());
        assert_eq!(
            newest(),
            Some(second.stream_sequence().1),
            "`first` is held too"
        );
        let _later = publish(100);
        drop(second);
        assert_eq!(newest(), Some(first.stream_sequence().1));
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
        let s1 = index.snapshot_for(&decodes, Some(&gen1)).unwrap();
        let s3 = index.snapshot_for(&decodes, Some(&gen3)).unwrap();
        let s5 = index.snapshot_for(&decodes, Some(&gen5)).unwrap();
        let s4 = index.snapshot_for(&decodes, Some(&gen4)).unwrap();
        assert!(Arc::ptr_eq(&s1, &s3));
        assert!(Arc::ptr_eq(&s1, &s5));
        assert!(Arc::ptr_eq(&s1, &s4));

        let _gen6 = publish_worker_load(&state, &unrelated, load_resp(300, 0, 0));
        drop((gen3, gen5, s3, s5));
        assert!(matches!(
            index.snapshot_for_status(&decodes, Some(&gen2)),
            SnapshotLookup::Retired
        ));
        let current = PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
            .expect("gen4 is still live");
        assert_eq!(
            current.stream_sequence().1,
            gen4.stream_sequence().1,
            "interior match gen4 must be returned instead of older gen1"
        );
        assert!(PoolOverflowIndex::is_newer_loads(&current, &gen2));
    }

    #[test]
    fn pinned_unrelated_reports_roll_over_and_bound_source_tracking() {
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
        let mut rolled_views = 0usize;
        let mut last_snap = Arc::clone(&first_snap);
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
            assert!(index.inner.retained.load().len() <= MAX_RETAINED_SNAPSHOTS);
            assert!(
                Arc::ptr_eq(&snap.state, &first_snap.state),
                "unrelated rollover must share pool state in O(1)"
            );
            if !Arc::ptr_eq(&snap, &last_snap) {
                rolled_views += 1;
                last_snap = snap;
            }
            pinned.push(next);
        }
        assert!(rolled_views > MAX_RETAINED_SNAPSHOTS);
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);
        assert_eq!(first_snap.refresh_count(), refreshes_before);
        // Oldest pinned view was evicted past the bounded retained window.
        assert!(matches!(
            index.snapshot_for_status(&workers, Some(&pinned[0])),
            SnapshotLookup::Retired
        ));
        assert_eq!(
            first_snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Retired
        );
        // Dropping the newest generation after a rollover falls back to the newest live retained
        // source on the stream.
        let newest_seq = pinned.last().unwrap().stream_sequence().1;
        assert_eq!(
            PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
                .map(|l| l.stream_sequence().1),
            Some(newest_seq)
        );
        let prev_seq = pinned[pinned.len() - 2].stream_sequence().1;
        let _later = publish_worker_load(&state, &unrelated, load_resp(999, 0, 0));
        pinned.pop();
        assert_eq!(
            PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
                .map(|l| l.stream_sequence().1),
            Some(prev_seq)
        );
    }

    #[test]
    fn unrelated_rollover_preserves_verified_intermediate_generations() {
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
        let g17 = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));
        let g18 = publish_worker_load(&state, &unrelated, load_resp(201, 0, 0));
        let s18 = index.snapshot_for(&decodes, Some(&g18)).unwrap();
        assert!(!Arc::ptr_eq(&s18, &first_snap));
        assert!(Arc::ptr_eq(&s18.state, &first_snap.state));
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);
        assert_eq!(first_snap.refresh_count(), refreshes_before);

        let _g19 = publish_worker_load(&state, &unrelated, load_resp(202, 0, 0));
        drop((g18, s18));
        let s17 = index
            .snapshot_for(&decodes, Some(&g17))
            .expect("verified intermediate generation must stay covered after rollover");
        assert_eq!(
            s17.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        assert_eq!(
            PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
                .map(|l| l.stream_sequence().1),
            Some(g17.stream_sequence().1)
        );
        drop(pinned);
    }

    #[test]
    fn full_source_list_rolls_over_covered_interior_without_retiring() {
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
        // Jump over `gens[MAX_COVERED_SOURCES - 1]` to fill the 16th slot with the tail.
        let tail = &gens[MAX_COVERED_SOURCES];
        let s_tail = index.snapshot_for(&workers, Some(tail)).unwrap();
        assert!(Arc::ptr_eq(&s_tail, &view));
        assert_eq!(view.coverage.load().sources.len(), MAX_COVERED_SOURCES);

        let interior = &gens[MAX_COVERED_SOURCES - 1];
        let rolled = index
            .snapshot_for(&workers, Some(interior))
            .expect("covered interior generation must roll over rather than retiring");
        assert!(!Arc::ptr_eq(&rolled, &view));
        assert!(Arc::ptr_eq(&rolled.state, &view.state));
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);
        assert_eq!(view.refresh_count(), refreshes_before);
        assert_eq!(
            rolled.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );

        // Also cover a full retained view (`replace_current = false`) after `current` moves to a
        // changed pool load: rolling over a retained view keeps `current` untouched.
        let index2 = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let view2 = index2.snapshot_for(&workers, Some(&gens[0])).unwrap();
        for g in gens.iter().take(MAX_COVERED_SOURCES - 1).skip(1) {
            assert!(Arc::ptr_eq(
                &index2.snapshot_for(&workers, Some(g)).unwrap(),
                &view2
            ));
        }
        assert!(Arc::ptr_eq(
            &index2.snapshot_for(&workers, Some(tail)).unwrap(),
            &view2
        ));
        let changed = publish_worker_load(&state, &d0, load_resp(100, 0, 0));
        let cur = index2.snapshot_for(&workers, Some(&changed)).unwrap();
        assert_eq!(
            cur.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(false)
        );
        let matched = index2
            .snapshot_for(&workers, Some(interior))
            .expect("full retained view must roll over into retained without replacing current");
        assert!(!Arc::ptr_eq(&matched, &view2));
        assert!(Arc::ptr_eq(&matched.state, &view2.state));
        assert_eq!(
            matched.is_pressured(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            Some(true)
        );
        assert!(Arc::ptr_eq(
            &index2.snapshot_for(&workers, Some(&changed)).unwrap(),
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
        for g in [&g2, &g3, &g4] {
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

        let chosen = PoolOverflowIndex::next_pair_loads(Some(&prefill), Some(&decode), Some(&g1))
            .expect("g2 is usable by both pools");
        assert_eq!(
            chosen.stream_sequence().1,
            g2.stream_sequence().1,
            "must skip g3 (retired on decode) and pick mutually usable g2"
        );
        drop((g1, g2, g3));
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
        // Skip G16 (`gens[MAX_COVERED_SOURCES - 1]`) and pin G17 (`gens[MAX_COVERED_SOURCES]`)
        // to fill all 16 source slots on `view`.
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
        assert!(Arc::ptr_eq(&after_g18.state, &view.state));
        assert_eq!(
            after_g18.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        // Uncontended lookup of G16 also rolls over cleanly on the retained shared state.
        let rolled = index.snapshot_for(&decodes, Some(g16)).unwrap();
        assert!(!Arc::ptr_eq(&rolled, &view));
        assert!(Arc::ptr_eq(&rolled.state, &view.state));
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 2);
        drop((matched_interior, matched_forward, after_g18, rolled, g19));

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
    fn descending_rollovers_preserve_live_retry_sources_from_clipped_intervals() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let d0 = make_worker("grpc://ov-descroll-d0:39910", WorkerType::Decode);
        let unrelated = make_worker("grpc://ov-descroll-p0:39911", WorkerType::Prefill);
        let workers = vec![Arc::clone(&d0)];
        registry.register(Arc::clone(&d0)).unwrap();
        registry.register(Arc::clone(&unrelated)).unwrap();

        let state = LoadState::new(Arc::clone(&registry));
        // Advance `original` across 20 stride-8 steps keeping 16 anchor points plus 140 interior
        // reports (156 live handles > 9 * 16 = 144) so `original` evicts even after repacking.
        let total = 20 * 8 + 1;
        let index = PoolOverflowIndex::new(
            &workers,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();

        let mut gens: Vec<Option<Arc<LoadSnapshot>>> =
            vec![Some(publish_worker_load(&state, &d0, load_resp(800, 1, 0)))];
        let original = index.snapshot_for(&workers, gens[0].as_ref()).unwrap();
        let mut initial_indices = vec![0usize];
        for step in 1..total {
            let g = publish_worker_load(
                &state,
                &unrelated,
                load_resp(100 + (step % 500) as u16, 0, 0),
            );
            if step % 8 == 0 {
                assert!(Arc::ptr_eq(
                    &index.snapshot_for(&workers, Some(&g)).unwrap(),
                    &original
                ));
                initial_indices.push(step);
                // Drop the first 5 stride-8 anchors (`8..=40`) immediately so `original` stays
                // within `MAX_COVERED_SOURCES` while verifying the full `[0..=160]` span.
                gens.push((step >= 48).then_some(g));
            } else {
                gens.push(Some(g));
            }
        }
        assert_eq!(original.coverage.load().sources.len(), MAX_COVERED_SOURCES);
        let newest_seq = gens[total - 1].as_ref().unwrap().stream_sequence().1;

        // Look up unindexed interior generations descending until > `MAX_RETAINED_SNAPSHOTS`
        // full interior rollovers evict `original` from the bounded retained ring.
        for idx in (1..total - 1).rev() {
            if initial_indices.contains(&idx) {
                continue;
            }
            let snap = index
                .snapshot_for(&workers, gens[idx].as_ref())
                .expect("covered interior generation must match or roll over");
            assert!(Arc::ptr_eq(&snap.state, &original.state));
            assert!(snap.coverage.load().sources.len() <= MAX_COVERED_SOURCES);
            if original.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None)
                == PressureStatus::Retired
            {
                break;
            }
        }
        assert_eq!(
            original.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Retired
        );
        assert_eq!(index.inner.build_count.load(Ordering::Relaxed), 1);

        // Advance the publisher and release every looked-up interior report while keeping the
        // newest generation (`total - 1`) pinned.
        let _later = publish_worker_load(&state, &unrelated, load_resp(500, 0, 0));
        let pinned_tail = Arc::clone(gens[total - 1].as_ref().unwrap());
        let pinned_head = Arc::clone(gens[0].as_ref().unwrap());
        drop(gens);
        let discovered = PoolOverflowIndex::next_pair_loads(None, Some(&index), None)
            .expect("carried live sources must keep still-pinned newest generation discoverable");
        assert_eq!(discovered.stream_sequence().1, newest_seq);
        drop((pinned_head, pinned_tail));
    }

    #[test]
    fn redundant_rollover_clips_do_not_evict_view_covering_distinct_live_source() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-distinct-d{i}:{}", 39940 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-distinct-p0:39980", WorkerType::Prefill);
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
        for step in 1..46 {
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

        // Fill `original` to 16 live sources spanning G1..=G46, including probe G15 (index 14)
        // and shared tail G46 (index 45), leaving indices 15..20 and 22..23 unrecorded.
        let original = index.snapshot_for(&decodes, Some(&gens[0])).unwrap();
        for idx in [7, 14, 21, 28, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45] {
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(&gens[idx])).unwrap(),
                &original
            ));
        }
        assert_eq!(original.coverage.load().sources.len(), MAX_COVERED_SOURCES);

        // Publish 8 genuinely narrower full-cap clips (none cover G15), each holding one unique
        // live source (`unique_starts[k]`) plus 15 shared tail sources (including G46) so every
        // pair has > 16 live sources and all 8 clips saturate `retained` alongside `original`.
        let unique_starts = [15usize, 16, 17, 18, 19, 20, 22, 23];
        {
            let _guard = index.inner.update_lock.lock();
            for &start_idx in &unique_starts {
                let start_seq = gens[start_idx].stream_sequence().1;
                let rolled = clip_coverage_from(&original, start_seq);
                assert!(rolled.source_sequence > gens[14].stream_sequence().1);
                let mut sources: Vec<(u64, Weak<LoadSnapshot>)> = std::iter::once(start_idx)
                    .chain(31..=45)
                    .map(|i| (gens[i].stream_sequence().1, Arc::downgrade(&gens[i])))
                    .collect();
                sources.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                assert_eq!(sources.len(), MAX_COVERED_SOURCES);
                let cached = index.inner.snapshot.load_full();
                let clip = index.inner.publish_rollover(
                    cached.as_ref(),
                    &gens[start_idx],
                    Arc::clone(&original.state),
                    rolled,
                    sources,
                    true,
                );
                assert!(!clip.covers_handle(&gens[14]));
            }
        }
        drop(original);

        let retained_before = index.inner.retained.load();
        assert_eq!(
            retained_before.len(),
            MAX_RETAINED_SNAPSHOTS,
            "retained ring must be saturated before sync"
        );
        let probe_cover_count = index
            .inner
            .snapshot
            .load_full()
            .into_iter()
            .chain(retained_before.iter().cloned())
            .filter(|s| s.covers_handle(&gens[14]))
            .count();
        assert_eq!(
            probe_cover_count, 1,
            "only the wider original view may cover G15 before sync"
        );
        drop(retained_before);

        // Release all reports except G15 (index 14) and shared G46 (index 45), then synchronize a
        // decode-changing G47.
        let g15 = Arc::clone(&gens[14]);
        let g46 = Arc::clone(&gens[45]);
        drop(gens);
        let g47 = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        index.sync_loads(&g47);

        let s15 = match index.snapshot_for_status(&decodes, Some(&g15)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("G15 view must not be evicted by narrower G46 clips, got {other:?}"),
        };
        assert_eq!(
            s15.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        let s46 = match index.snapshot_for_status(&decodes, Some(&g46)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("G46 must remain covered alongside G15, got {other:?}"),
        };
        assert_eq!(
            s46.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        drop((g15, g46, g47, s15, s46));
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
    fn disjoint_extra_interval_clips_do_not_evict_wider_original_view() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-disjoint-d{i}:{}", 40000 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-disjoint-p0:40040", WorkerType::Prefill);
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
        // G2..=G46 (indices 1..=45): unrelated updates; G47 (46): KV 100; G48 (47): revert 800.
        for step in 1..46 {
            gens.push(publish_worker_load(
                &state,
                &unrelated,
                load_resp(100 + step as u16, 0, 0),
            ));
        }
        gens.push(publish_worker_load(
            &state,
            &decodes[0],
            load_resp(100, 0, 0),
        ));
        gens.push(publish_worker_load(
            &state,
            &decodes[0],
            load_resp(800, 1, 0),
        ));

        let index = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();

        // Fill `original` to 16 live sources spanning primary [G1..=G46] plus extra interval
        // [(G48, G48)], leaving probe G12 (index 11) unrecorded and including shared G36 (35).
        let original = index.snapshot_for(&decodes, Some(&gens[0])).unwrap();
        for idx in [7, 14, 21, 28, 35, 36, 37, 38, 39, 40, 41, 42, 43, 45, 47] {
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(&gens[idx])).unwrap(),
                &original
            ));
        }
        assert!(original.has_extra_intervals.load(Ordering::Acquire));
        assert_eq!(original.coverage.load().sources.len(), MAX_COVERED_SOURCES);

        // Publish 8 narrower full-cap clips (none cover G12) carrying `[(G48, G48)]`, one unique
        // live source (`unique_starts[k]`), and 15 shared tail sources so `retained` saturates.
        let unique_starts = [15usize, 16, 17, 18, 19, 20, 22, 23];
        {
            let _guard = index.inner.update_lock.lock();
            for &start_idx in &unique_starts {
                let start_seq = gens[start_idx].stream_sequence().1;
                let rolled = clip_coverage_from(&original, start_seq);
                assert!(!rolled.extra_intervals.is_empty());
                assert!(rolled.source_sequence > gens[11].stream_sequence().1);
                let mut sources: Vec<(u64, Weak<LoadSnapshot>)> = std::iter::once(start_idx)
                    .chain(31..=44)
                    .chain(std::iter::once(47))
                    .map(|i| (gens[i].stream_sequence().1, Arc::downgrade(&gens[i])))
                    .collect();
                sources.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                assert_eq!(sources.len(), MAX_COVERED_SOURCES);
                let cached = index.inner.snapshot.load_full();
                let clip = index.inner.publish_rollover(
                    cached.as_ref(),
                    &gens[start_idx],
                    Arc::clone(&original.state),
                    rolled,
                    sources,
                    true,
                );
                assert!(clip.has_extra_intervals.load(Ordering::Acquire));
                assert!(!clip.covers_handle(&gens[11]));
            }
        }
        drop(original);

        let retained_before = index.inner.retained.load();
        assert_eq!(
            retained_before.len(),
            MAX_RETAINED_SNAPSHOTS,
            "retained ring must be saturated before sync"
        );
        let probe_cover_count = index
            .inner
            .snapshot
            .load_full()
            .into_iter()
            .chain(retained_before.iter().cloned())
            .filter(|s| s.covers_handle(&gens[11]))
            .count();
        assert_eq!(
            probe_cover_count, 1,
            "only the wider original view may cover G12 before sync"
        );
        drop(retained_before);

        // Retain only unrecorded G12 (index 11) and shared G36 (index 35), then sync G49.
        let g12 = Arc::clone(&gens[11]);
        let g36 = Arc::clone(&gens[35]);
        drop(gens);
        let g49 = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        index.sync_loads(&g49);

        let s12 = match index.snapshot_for_status(&decodes, Some(&g12)) {
            SnapshotLookup::Matched(snap) => snap,
            other => {
                panic!("wider original view with extra interval must cover G12, got {other:?}")
            }
        };
        assert_eq!(
            s12.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        let s36 = match index.snapshot_for_status(&decodes, Some(&g36)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("G36 must also remain matched, got {other:?}"),
        };
        assert_eq!(
            s36.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        drop((g12, g36, g49, s12, s36));
    }

    #[test]
    fn select_retained_prefers_same_state_superset_over_narrower_clip() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-superset-d{i}:{}", 40050 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-superset-p0:40090", WorkerType::Prefill);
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

        // Create 7 older distinct live views (G1..G7).
        let mut older_live = Vec::new();
        for step in 0..7u16 {
            let g = publish_worker_load(&state, &decodes[0], load_resp(100 + step * 10, 0, 0));
            assert!(index.snapshot_for(&decodes, Some(&g)).is_some());
            older_live.push(g);
        }

        // Fill one surging view across G8..=G22 (15 sources) plus G26 (16th source), skipping
        // G23..G25.
        let mut span = vec![publish_worker_load(
            &state,
            &decodes[0],
            load_resp(800, 1, 0),
        )];
        for step in 1..19 {
            span.push(publish_worker_load(
                &state,
                &unrelated,
                load_resp(100 + step as u16, 0, 0),
            ));
        }
        let wide_view = index.snapshot_for(&decodes, Some(&span[0])).unwrap();
        for g in span.iter().take(MAX_COVERED_SOURCES - 1).skip(1) {
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(g)).unwrap(),
                &wide_view
            ));
        }
        // Index G26 (`span[18]`) as the 16th source.
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&decodes, Some(&span[18])).unwrap(),
            &wide_view
        ));
        assert_eq!(wide_view.coverage.load().sources.len(), MAX_COVERED_SOURCES);

        // Look up G24 (`span[16]`) at the source cap -> creates narrower current clip [G24..=G26]
        // carrying live G26.
        let clip_view = index.snapshot_for(&decodes, Some(&span[16])).unwrap();
        assert!(!Arc::ptr_eq(&clip_view, &wide_view));
        assert!(Arc::ptr_eq(&clip_view.state, &wide_view.state));
        drop((wide_view, clip_view));

        // Release all reports from the span except unrecorded G23 (`span[15]`) and shared G26
        // (`span[18]`), then synchronize a pool-changing G27.
        let g23 = Arc::clone(&span[15]);
        let g26 = Arc::clone(&span[18]);
        drop(span);
        let g27 = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        index.sync_loads(&g27);

        // `wide_view` must beat the narrower clip for G26's slot so G23 remains matched, while
        // all 7 older live views survive as well.
        let s23 = match index.snapshot_for_status(&decodes, Some(&g23)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("superset view must survive to cover unrecorded G23, got {other:?}"),
        };
        assert_eq!(
            s23.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        for (i, g) in older_live.iter().enumerate() {
            assert!(
                matches!(
                    index.snapshot_for_status(&decodes, Some(g)),
                    SnapshotLookup::Matched(_)
                ),
                "older live view {i} must survive"
            );
        }
        drop((base, older_live, g23, g26, g27, s23));
    }

    #[test]
    fn retired_current_clip_falls_through_to_live_retained_view_during_publish() {
        struct Case {
            workers: Vec<Arc<dyn Worker>>,
            index: PoolOverflowIndex,
            g17: Arc<LoadSnapshot>,
            wide_view: Arc<PoolOverflowSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::RefCell<Option<Case>> = const { std::cell::RefCell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-retcur-d{i}:{}", 40100 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-retcur-p0:40140", WorkerType::Prefill);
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
        let wide_view = index.snapshot_for(&decodes, Some(&g1)).unwrap();
        let mut pinned = vec![g1];
        for step in 1..MAX_COVERED_SOURCES {
            let g = publish_worker_load(&state, &unrelated, load_resp(100 + step as u16, 0, 0));
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(&g)).unwrap(),
                &wide_view
            ));
            pinned.push(g);
        }
        let g17 = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));
        let g18 = publish_worker_load(&state, &unrelated, load_resp(201, 0, 0));
        let clip_17_18 = index.snapshot_for(&decodes, Some(&g18)).unwrap();
        assert!(!Arc::ptr_eq(&clip_17_18, &wide_view));
        let g19 = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        drop((g18, clip_17_18));

        CASE.set(Some(Case {
            workers: decodes.clone(),
            index: PoolOverflowIndex {
                inner: Arc::clone(&index.inner),
            },
            g17: Arc::clone(&g17),
            wide_view: Arc::clone(&wide_view),
        }));
        PUBLISH_SWAP_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            // `publish_next` has already retired the subsumed old current clip [17..=18] while
            // `self.snapshot` still points to it; lookup of G17 must skip it and return the live
            // retained `wide_view` [1..=18] with `Pressured(true)`.
            let matched = match case
                .index
                .snapshot_for_status(&case.workers, Some(&case.g17))
            {
                SnapshotLookup::Matched(snap) => snap,
                other => {
                    panic!("G17 lookup during publish must hit live retained view, got {other:?}")
                }
            };
            assert!(Arc::ptr_eq(&matched, &case.wide_view));
            assert_eq!(
                matched.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
            RAN.set(true);
        }));
        index.sync_loads(&g19);
        PUBLISH_SWAP_HOOK.set(None);
        assert!(RAN.get(), "publish swap hook must run");
        drop((pinned, g17, g19, wide_view));
    }

    #[test]
    fn retired_current_clip_verifies_forward_unrelated_against_live_retained_view() {
        struct Case {
            workers: Vec<Arc<dyn Worker>>,
            index: PoolOverflowIndex,
            g19_prefill_only: Arc<LoadSnapshot>,
            wide_view: Arc<PoolOverflowSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::RefCell<Option<Case>> = const { std::cell::RefCell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-retfwd-d{i}:{}", 40150 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-retfwd-p0:40190", WorkerType::Prefill);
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
        let wide_view = index.snapshot_for(&decodes, Some(&g1)).unwrap();
        let mut pinned = vec![g1];
        for step in 1..MAX_COVERED_SOURCES {
            let g = publish_worker_load(&state, &unrelated, load_resp(100 + step as u16, 0, 0));
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(&g)).unwrap(),
                &wide_view
            ));
            pinned.push(g);
        }
        let _g17 = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));
        let g18 = publish_worker_load(&state, &unrelated, load_resp(201, 0, 0));
        let clip_17_18 = index.snapshot_for(&decodes, Some(&g18)).unwrap();
        assert!(!Arc::ptr_eq(&clip_17_18, &wide_view));
        let g19_prefill_only = publish_worker_load(&state, &unrelated, load_resp(202, 0, 0));
        let g20_decode_change = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        drop((g18, clip_17_18));

        CASE.set(Some(Case {
            workers: decodes.clone(),
            index: PoolOverflowIndex {
                inner: Arc::clone(&index.inner),
            },
            g19_prefill_only: Arc::clone(&g19_prefill_only),
            wide_view: Arc::clone(&wide_view),
        }));
        PUBLISH_SWAP_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            // `clip_17_18` is already retired while `update_lock` is held for `g20_decode_change`;
            // forward prefill-only `g19_prefill_only` must verify against live retained `wide_view`
            // instead of returning `Unavailable`.
            let matched = match case
                .index
                .snapshot_for_status(&case.workers, Some(&case.g19_prefill_only))
            {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!(
                    "forward prefill-only lookup during publish must match live retained view, got {other:?}"
                ),
            };
            assert!(Arc::ptr_eq(&matched, &case.wide_view));
            assert_eq!(
                matched.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
            RAN.set(true);
        }));
        index.sync_loads(&g20_decode_change);
        PUBLISH_SWAP_HOOK.set(None);
        assert!(RAN.get(), "publish swap hook must run");

        // After `g20_decode_change` publishes, still-pinned `g19_prefill_only` remains covered.
        let after = match index.snapshot_for_status(&decodes, Some(&g19_prefill_only)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("g19_prefill_only must stay covered after sync, got {other:?}"),
        };
        assert_eq!(
            after.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        drop((
            pinned,
            g19_prefill_only,
            g20_decode_change,
            wide_view,
            after,
        ));
    }

    #[test]
    fn interior_rollover_carries_full_verified_span_and_preserves_unrecorded_generation() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-fullspan-d{i}:{}", 40200 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-fullspan-p0:40240", WorkerType::Prefill);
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

        // Create 7 older distinct live views (G1..G7).
        let mut older_live = Vec::new();
        for step in 0..7u16 {
            let g = publish_worker_load(&state, &decodes[0], load_resp(100 + step * 10, 0, 0));
            assert!(index.snapshot_for(&decodes, Some(&g)).is_some());
            older_live.push(g);
        }

        // Fill one surging view across G8..=G22 (15 sources) plus G26 (16th source), skipping
        // G23..G25.
        let mut span = vec![publish_worker_load(
            &state,
            &decodes[0],
            load_resp(800, 1, 0),
        )];
        for step in 1..19 {
            span.push(publish_worker_load(
                &state,
                &unrelated,
                load_resp(100 + step as u16, 0, 0),
            ));
        }
        let wide_view = index.snapshot_for(&decodes, Some(&span[0])).unwrap();
        for g in span.iter().take(MAX_COVERED_SOURCES - 1).skip(1) {
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(g)).unwrap(),
                &wide_view
            ));
        }
        assert!(Arc::ptr_eq(
            &index.snapshot_for(&decodes, Some(&span[18])).unwrap(),
            &wide_view
        ));
        assert_eq!(wide_view.coverage.load().sources.len(), MAX_COVERED_SOURCES);

        // Roll G23 (`span[15]`), then release G23, both view handles, and one older report before
        // syncing decode-changing G27.
        let rolled_23 = index.snapshot_for(&decodes, Some(&span[15])).unwrap();
        assert!(!Arc::ptr_eq(&rolled_23, &wide_view));
        assert!(Arc::ptr_eq(&rolled_23.state, &wide_view.state));
        drop((wide_view, rolled_23));
        let g24 = Arc::clone(&span[16]);
        let g25 = Arc::clone(&span[17]);
        let g26 = Arc::clone(&span[18]);
        // Keep G8..G22 + G26 alive across G27 sync while releasing G23 and one older report.
        span.remove(15);
        older_live.pop();
        let g27 = publish_worker_load(&state, &decodes[0], load_resp(250, 0, 0));
        index.sync_loads(&g27);

        // Look up G25, then release everything in that span except unrecorded G24 and recorded G25
        // while pinning G27 across decode-changing G28.
        assert!(index.snapshot_for(&decodes, Some(&g25)).is_some());
        drop((span, g26));
        let g28 = publish_worker_load(&state, &decodes[0], load_resp(300, 0, 0));
        index.sync_loads(&g28);

        let s24 = match index.snapshot_for_status(&decodes, Some(&g24)) {
            SnapshotLookup::Matched(snap) => snap,
            other => {
                panic!("full-span interior rollover must preserve unrecorded G24, got {other:?}")
            }
        };
        assert_eq!(
            s24.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        drop((base, older_live, g24, g25, g27, g28, s24));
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
    fn equivalent_spans_merge_live_sources_instead_of_evicting_pinned_view() {
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-merge-d{i}:{}", 40260 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-merge-p0:40300", WorkerType::Prefill);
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

        // Pin 7 distinct surging generations G1..G7.
        let mut older_surging = Vec::new();
        for step in 0..7u16 {
            let g = publish_worker_load(&state, &decodes[0], load_resp(700 + step * 10, 1, 0));
            assert!(index.snapshot_for(&decodes, Some(&g)).is_some());
            older_surging.push(g);
        }

        // Publish G8 (surging) and G9..=G24 (prefill-only), index G8 + G10..=G24 (16 sources) on
        // `wide_view`, then roll G9 into a second view sharing the identical [G8..=G24] span.
        let mut span = vec![publish_worker_load(
            &state,
            &decodes[0],
            load_resp(800, 1, 0),
        )];
        for step in 1..17 {
            span.push(publish_worker_load(
                &state,
                &unrelated,
                load_resp(100 + step as u16, 0, 0),
            ));
        }
        let wide_view = index.snapshot_for(&decodes, Some(&span[0])).unwrap();
        for g in &span[2..] {
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(g)).unwrap(),
                &wide_view
            ));
        }
        assert_eq!(wide_view.coverage.load().sources.len(), MAX_COVERED_SOURCES);
        let rolled_9 = index.snapshot_for(&decodes, Some(&span[1])).unwrap();
        assert!(!Arc::ptr_eq(&rolled_9, &wide_view));
        assert!(Arc::ptr_eq(&rolled_9.state, &wide_view.state));
        drop((wide_view, rolled_9));

        // Keep only G9 (`span[1]`) and G10 (`span[2]`) from the [G8..=G24] span alongside G1..G7,
        // then sync a decode-changing G25: equivalent spans must merge G9 and G10 into one slot so
        // G1 is not evicted.
        let g9 = Arc::clone(&span[1]);
        let g10 = Arc::clone(&span[2]);
        drop(span);
        let g25 = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        index.sync_loads(&g25);

        let mut live = Vec::new();
        index.inner.collect_live_loads(None, &mut live);
        assert!(
            live.iter().any(|l| Arc::ptr_eq(l, &g9)),
            "merged survivor must retain G9 retry handle immediately after sync"
        );
        assert!(
            live.iter().any(|l| Arc::ptr_eq(l, &g10)),
            "merged survivor must retain G10 retry handle immediately after sync"
        );
        for (i, g) in older_surging.iter().enumerate() {
            assert!(
                live.iter().any(|l| Arc::ptr_eq(l, g)),
                "pinned surging G{} must remain in collect_live_loads immediately after sync",
                i + 1
            );
        }

        for (i, g) in older_surging.iter().enumerate() {
            let snap = match index.snapshot_for_status(&decodes, Some(g)) {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!(
                    "pinned surging G{} must survive merge, got {other:?}",
                    i + 1
                ),
            };
            assert_eq!(
                snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
        }
        for (label, g) in [("G9", &g9), ("G10", &g10)] {
            let snap = match index.snapshot_for_status(&decodes, Some(g)) {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!("{label} must remain matched after span merge, got {other:?}"),
            };
            assert_eq!(
                snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
        }
        drop((base, older_surging, g9, g10, g25));
    }

    #[test]
    fn retirement_during_forward_verification_falls_back_to_live_retained_view() {
        struct Case {
            workers: Vec<Arc<dyn Worker>>,
            index: PoolOverflowIndex,
            g19_prefill_only: Arc<LoadSnapshot>,
            wide_view: Arc<PoolOverflowSnapshot>,
            clip_weak: Weak<PoolOverflowSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::Cell<Option<Case>> = const { std::cell::Cell::new(None) };
            static RETIRE_TARGET: std::cell::Cell<Option<Arc<PoolOverflowSnapshot>>> =
                const { std::cell::Cell::new(None) };
            static RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-retire-fwd-d{i}:{}", 40310 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-retire-fwd-p0:40350", WorkerType::Prefill);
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

        let wide_view = index.snapshot_for(&decodes, Some(&g1)).unwrap();
        let mut pinned = vec![g1];
        for step in 1..MAX_COVERED_SOURCES {
            let g = publish_worker_load(&state, &unrelated, load_resp(100 + step as u16, 0, 0));
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(&g)).unwrap(),
                &wide_view
            ));
            pinned.push(g);
        }
        let _g17 = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));
        let g18 = publish_worker_load(&state, &unrelated, load_resp(201, 0, 0));
        let clip_17_18 = index.snapshot_for(&decodes, Some(&g18)).unwrap();
        assert!(!Arc::ptr_eq(&clip_17_18, &wide_view));
        let g19_prefill_only = publish_worker_load(&state, &unrelated, load_resp(202, 0, 0));
        let g20_decode_change = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        // Hold only a `Weak` so `select_retained` sees zero external readers and evicts the clip.
        let clip_weak = Arc::downgrade(&clip_17_18);
        drop((g18, clip_17_18));

        CASE.set(Some(Case {
            workers: decodes.clone(),
            index: PoolOverflowIndex {
                inner: Arc::clone(&index.inner),
            },
            g19_prefill_only: Arc::clone(&g19_prefill_only),
            wide_view: Arc::clone(&wide_view),
            clip_weak,
        }));
        BEFORE_RETIRE_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            let clip = case
                .clip_weak
                .upgrade()
                .expect("snapshot still holds outgoing clip before swap");
            assert!(clip.is_live());
            let prev_latest = clip.latest_sequence();
            RETIRE_TARGET.set(Some(Arc::clone(&clip)));
            AFTER_SKIP_UNRELATED_HOOK.set(Some(|| {
                if let Some(target) = RETIRE_TARGET.take() {
                    target.lifecycle.store(SNAP_RETIRED, Ordering::SeqCst);
                }
            }));
            let matched = match case
                .index
                .snapshot_for_status(&case.workers, Some(&case.g19_prefill_only))
            {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!(
                    "retirement during forward verification must fall back to retained view, got {other:?}"
                ),
            };
            AFTER_SKIP_UNRELATED_HOOK.set(None);
            assert!(
                clip.latest_sequence() > prev_latest,
                "outgoing clip must have advanced to G19 before retiring"
            );
            assert!(Arc::ptr_eq(&matched, &case.wide_view));
            assert_eq!(
                matched.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
            RAN.set(true);
        }));
        index.sync_loads(&g20_decode_change);
        BEFORE_RETIRE_HOOK.set(None);
        AFTER_SKIP_UNRELATED_HOOK.set(None);
        assert!(RAN.get(), "before-retire hook must run");
        drop((pinned, g19_prefill_only, g20_decode_change, wide_view));
    }

    #[test]
    fn concurrent_forward_extension_on_retained_view_does_not_return_unavailable() {
        struct Case {
            workers: Vec<Arc<dyn Worker>>,
            index: PoolOverflowIndex,
            g19_prefill_only: Arc<LoadSnapshot>,
            wide_view: Arc<PoolOverflowSnapshot>,
        }
        std::thread_local! {
            static CASE: std::cell::Cell<Option<Case>> = const { std::cell::Cell::new(None) };
            static INNER_CASE: std::cell::Cell<Option<Case>> = const { std::cell::Cell::new(None) };
            static OUTER_RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            static INNER_RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }

        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-conc-ext-d{i}:{}", 40410 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-conc-ext-p0:40450", WorkerType::Prefill);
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

        let wide_view = index.snapshot_for(&decodes, Some(&g1)).unwrap();
        let mut pinned = vec![g1];
        for step in 1..MAX_COVERED_SOURCES {
            let g = publish_worker_load(&state, &unrelated, load_resp(100 + step as u16, 0, 0));
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(&g)).unwrap(),
                &wide_view
            ));
            pinned.push(g);
        }
        let _g17 = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));
        let g18 = publish_worker_load(&state, &unrelated, load_resp(201, 0, 0));
        let clip_17_18 = index.snapshot_for(&decodes, Some(&g18)).unwrap();
        assert!(!Arc::ptr_eq(&clip_17_18, &wide_view));
        let g19_prefill_only = publish_worker_load(&state, &unrelated, load_resp(202, 0, 0));
        let g20_decode_change = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        drop((g18, clip_17_18));

        CASE.set(Some(Case {
            workers: decodes.clone(),
            index: PoolOverflowIndex {
                inner: Arc::clone(&index.inner),
            },
            g19_prefill_only: Arc::clone(&g19_prefill_only),
            wide_view: Arc::clone(&wide_view),
        }));
        PUBLISH_SWAP_HOOK.set(Some(|| {
            let Some(case) = CASE.take() else { return };
            INNER_CASE.set(Some(Case {
                workers: case.workers.clone(),
                index: PoolOverflowIndex {
                    inner: Arc::clone(&case.index.inner),
                },
                g19_prefill_only: Arc::clone(&case.g19_prefill_only),
                wide_view: Arc::clone(&case.wide_view),
            }));
            AFTER_FIND_RETAINED_HOOK.set(Some(|| {
                AFTER_FIND_RETAINED_HOOK.set(None);
                let Some(inner) = INNER_CASE.take() else {
                    return;
                };
                let b_snap = match inner
                    .index
                    .snapshot_for_status(&inner.workers, Some(&inner.g19_prefill_only))
                {
                    SnapshotLookup::Matched(snap) => snap,
                    other => panic!("reader B must extend wide_view to G19, got {other:?}"),
                };
                assert!(Arc::ptr_eq(&b_snap, &inner.wide_view));
                assert_eq!(
                    inner.wide_view.latest_sequence(),
                    inner.g19_prefill_only.stream_sequence().1
                );
                INNER_RAN.set(true);
            }));
            let a_snap = match case
                .index
                .snapshot_for_status(&case.workers, Some(&case.g19_prefill_only))
            {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!(
                    "reader A must still match wide_view after reader B extended it, got {other:?}"
                ),
            };
            assert!(Arc::ptr_eq(&a_snap, &case.wide_view));
            assert_eq!(
                a_snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                PressureStatus::Pressured(true)
            );
            OUTER_RAN.set(true);
        }));

        index.sync_loads(&g20_decode_change);
        PUBLISH_SWAP_HOOK.set(None);
        AFTER_FIND_RETAINED_HOOK.set(None);
        assert!(OUTER_RAN.get(), "publish swap hook must run");
        assert!(INNER_RAN.get(), "after-find-retained hook must run");
        drop((pinned, g19_prefill_only, g20_decode_change, wide_view));
    }

    #[test]
    fn merging_or_evicting_outgoing_clip_preserves_concurrent_forward_extension() {
        struct SealCase {
            workers: Vec<Arc<dyn Worker>>,
            index: PoolOverflowIndex,
            g19: Arc<LoadSnapshot>,
            wide_view: Arc<PoolOverflowSnapshot>,
            clip_weak: Weak<PoolOverflowSnapshot>,
        }
        struct PropagateCase {
            workers: Vec<Arc<dyn Worker>>,
            index: PoolOverflowIndex,
            g19: Arc<LoadSnapshot>,
            clip_weak: Weak<PoolOverflowSnapshot>,
        }
        std::thread_local! {
            static SEAL_CASE: std::cell::Cell<Option<SealCase>> = const { std::cell::Cell::new(None) };
            static SEAL_RAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
            static PROP_CASE: std::cell::Cell<Option<PropagateCase>> =
                const { std::cell::Cell::new(None) };
            static PROP_RET: std::cell::Cell<Option<Arc<PoolOverflowSnapshot>>> =
                const { std::cell::Cell::new(None) };
        }

        // Phase A: Under retention pressure, absorbing G18 seals the outgoing clip before
        // `before_retire_hook`, redirecting concurrent G19 forward lookup onto `wide_view`.
        let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
        let decodes: Vec<Arc<dyn Worker>> = (0..33)
            .map(|i| {
                make_worker(
                    &format!("grpc://ov-seal-clip-d{i}:{}", 40460 + i),
                    WorkerType::Decode,
                )
            })
            .collect();
        let unrelated = make_worker("grpc://ov-seal-clip-p0:40500", WorkerType::Prefill);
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

        let mut older_surging = Vec::new();
        for step in 0..7u16 {
            let g = publish_worker_load(&state, &decodes[0], load_resp(700 + step * 10, 1, 0));
            assert!(index.snapshot_for(&decodes, Some(&g)).is_some());
            older_surging.push(g);
        }
        let g1 = publish_worker_load(&state, &decodes[0], load_resp(800, 1, 0));
        let wide_view = index.snapshot_for(&decodes, Some(&g1)).unwrap();
        let mut pinned = vec![g1];
        for step in 1..MAX_COVERED_SOURCES {
            let g = publish_worker_load(&state, &unrelated, load_resp(100 + step as u16, 0, 0));
            assert!(Arc::ptr_eq(
                &index.snapshot_for(&decodes, Some(&g)).unwrap(),
                &wide_view
            ));
            pinned.push(g);
        }
        let _g17 = publish_worker_load(&state, &unrelated, load_resp(200, 0, 0));
        let g18 = publish_worker_load(&state, &unrelated, load_resp(201, 0, 0));
        let clip_17_18 = index.snapshot_for(&decodes, Some(&g18)).unwrap();
        assert!(!Arc::ptr_eq(&clip_17_18, &wide_view));
        let g19 = publish_worker_load(&state, &unrelated, load_resp(202, 0, 0));
        let g20 = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
        let clip_weak = Arc::downgrade(&clip_17_18);
        // Release G1 so `wide_view` has 15 live sources and absorbs G18 under retention pressure.
        pinned.remove(0);
        drop(clip_17_18);

        SEAL_CASE.set(Some(SealCase {
            workers: decodes.clone(),
            index: PoolOverflowIndex {
                inner: Arc::clone(&index.inner),
            },
            g19: Arc::clone(&g19),
            wide_view: Arc::clone(&wide_view),
            clip_weak,
        }));
        BEFORE_RETIRE_HOOK.set(Some(|| {
            let Some(case) = SEAL_CASE.take() else { return };
            let clip = case
                .clip_weak
                .upgrade()
                .expect("outgoing clip stays held until snapshot swap");
            assert!(
                clip.is_sealing(),
                "absorbed outgoing clip must be sealed before before_retire_hook"
            );
            let matched = match case
                .index
                .snapshot_for_status(&case.workers, Some(&case.g19))
            {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!("G19 lookup during seal must redirect to wide_view, got {other:?}"),
            };
            assert!(Arc::ptr_eq(&matched, &case.wide_view));
            SEAL_RAN.set(true);
        }));
        index.sync_loads(&g20);
        BEFORE_RETIRE_HOOK.set(None);
        assert!(SEAL_RAN.get(), "phase A hook must run");
        let after_a = match index.snapshot_for_status(&decodes, Some(&g19)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("repeat G19 lookup after absorbed merge must match, got {other:?}"),
        };
        assert_eq!(
            after_a.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        drop((
            base,
            older_surging,
            pinned,
            g18,
            g19,
            g20,
            wide_view,
            after_a,
        ));

        // Phase B: An un-absorbed outgoing clip extended before retirement propagates its G19
        // interval and handle onto the surviving `wide_view`.
        let state2 = LoadState::new(Arc::clone(&registry));
        let mut g1b = state2.snapshot();
        for w in &decodes {
            g1b = publish_worker_load(&state2, w, load_resp(800, 1, 0));
        }
        let index2 = PoolOverflowIndex::new(
            &decodes,
            OverflowSideRule::Decode {
                surge_kv_threshold_permille: 680,
                target_ceiling_permille: 450,
            },
            &[],
        )
        .unwrap();
        let wide_b = index2.snapshot_for(&decodes, Some(&g1b)).unwrap();
        let mut pinned_b = vec![g1b];
        for step in 1..MAX_COVERED_SOURCES {
            let g = publish_worker_load(&state2, &unrelated, load_resp(100 + step as u16, 0, 0));
            assert!(Arc::ptr_eq(
                &index2.snapshot_for(&decodes, Some(&g)).unwrap(),
                &wide_b
            ));
            pinned_b.push(g);
        }
        let _g17b = publish_worker_load(&state2, &unrelated, load_resp(200, 0, 0));
        let g18b = publish_worker_load(&state2, &unrelated, load_resp(201, 0, 0));
        let clip_b = index2.snapshot_for(&decodes, Some(&g18b)).unwrap();
        assert!(!Arc::ptr_eq(&clip_b, &wide_b));
        let g19b = publish_worker_load(&state2, &unrelated, load_resp(202, 0, 0));
        let g20b = publish_worker_load(&state2, &decodes[0], load_resp(100, 0, 0));
        let clip_b_weak = Arc::downgrade(&clip_b);
        // Drop G18b (0 live sources on clip_b) and G1b (room on wide_b for propagated G19b).
        pinned_b.remove(0);
        drop((g18b, clip_b));

        PROP_CASE.set(Some(PropagateCase {
            workers: decodes.clone(),
            index: PoolOverflowIndex {
                inner: Arc::clone(&index2.inner),
            },
            g19: Arc::clone(&g19b),
            clip_weak: clip_b_weak,
        }));
        BEFORE_RETIRE_HOOK.set(Some(|| {
            let Some(case) = PROP_CASE.take() else { return };
            let clip = case.clip_weak.upgrade().expect("clip still live");
            assert!(clip.is_live());
            let matched = match case
                .index
                .snapshot_for_status(&case.workers, Some(&case.g19))
            {
                SnapshotLookup::Matched(snap) => snap,
                other => panic!("pre-retire G19 lookup must extend live clip, got {other:?}"),
            };
            assert!(Arc::ptr_eq(&matched, &clip));
            PROP_RET.set(Some(matched));
        }));
        index2.sync_loads(&g20b);
        BEFORE_RETIRE_HOOK.set(None);
        let retired_clip = PROP_RET.take().expect("phase B hook must run");
        assert_eq!(
            retired_clip.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Retired
        );
        let mut live_b = Vec::new();
        index2.inner.collect_live_loads(None, &mut live_b);
        assert!(
            live_b.iter().any(|l| Arc::ptr_eq(l, &g19b)),
            "propagated G19 handle must be present in wide_view immediately after sync"
        );
        let retry_b = match index2.snapshot_for_status(&decodes, Some(&g19b)) {
            SnapshotLookup::Matched(snap) => snap,
            other => panic!("repeat G19 lookup must match surviving wide_view, got {other:?}"),
        };
        assert!(Arc::ptr_eq(&retry_b, &wide_b));
        assert_eq!(
            retry_b.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
            PressureStatus::Pressured(true)
        );
        drop((pinned_b, g19b, g20b, wide_b, retired_clip, retry_b));
    }

    #[test]
    fn repacking_duplicate_handles_across_equivalent_views_preserves_unrelated_state() {
        let run_case = |port_base: u16, drop_carried_duplicates: bool| {
            let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
            let decodes: Vec<Arc<dyn Worker>> = (0..33)
                .map(|i| {
                    make_worker(
                        &format!("grpc://ov-repack-{port_base}-d{i}:{}", port_base + i),
                        WorkerType::Decode,
                    )
                })
                .collect();
            let unrelated = make_worker(
                &format!("grpc://ov-repack-{port_base}-p0:{}", port_base + 40),
                WorkerType::Prefill,
            );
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

            // Pin 6 distinct surging generations G1..G6.
            let mut older_surging = Vec::new();
            for step in 0..6u16 {
                let g = publish_worker_load(&state, &decodes[0], load_resp(700 + step * 10, 1, 0));
                assert!(index.snapshot_for(&decodes, Some(&g)).is_some());
                older_surging.push(g);
            }

            // Publish G7 (surging) and G8..=G52 (45 prefill-only reports).
            let mut span = vec![publish_worker_load(
                &state,
                &decodes[0],
                load_resp(800, 1, 0),
            )];
            for step in 1..=45u16 {
                span.push(publish_worker_load(
                    &state,
                    &unrelated,
                    load_resp(100 + step, 0, 0),
                ));
            }

            // Index G7, G10, G13, ..., G52 (16 sources) on `wide_view`, then roll G8.
            let wide_view = index.snapshot_for(&decodes, Some(&span[0])).unwrap();
            for idx in (3..=45).step_by(3) {
                assert!(Arc::ptr_eq(
                    &index.snapshot_for(&decodes, Some(&span[idx])).unwrap(),
                    &wide_view
                ));
            }
            assert_eq!(wide_view.coverage.load().sources.len(), MAX_COVERED_SOURCES);
            let rolled_8 = index.snapshot_for(&decodes, Some(&span[1])).unwrap();
            assert!(!Arc::ptr_eq(&rolled_8, &wide_view));
            assert!(Arc::ptr_eq(&rolled_8.state, &wide_view.state));
            drop((wide_view, rolled_8));

            // Keep 13 live reports from G7..=G52 (dropping either the 4 carried G43..G52 or
            // 4 older non-carried G7..G16 so all 4 carried duplicates stay live), plus the 16
            // skipped reports in G9..=G32 (29 total live handles <= 2 * 16).
            let mut kept_span: Vec<Arc<LoadSnapshot>> = Vec::new();
            kept_span.push(Arc::clone(&span[1]));
            if drop_carried_duplicates {
                for idx in (0..=33).step_by(3) {
                    kept_span.push(Arc::clone(&span[idx]));
                }
            } else {
                for idx in (12..=45).step_by(3) {
                    kept_span.push(Arc::clone(&span[idx]));
                }
            }
            assert_eq!(kept_span.len(), 13);
            let skipped_16: Vec<Arc<LoadSnapshot>> = (2..=25)
                .filter(|idx| idx % 3 != 0)
                .map(|idx| Arc::clone(&span[idx]))
                .collect();
            assert_eq!(skipped_16.len(), 16);
            drop(span);

            let g53 = publish_worker_load(&state, &decodes[0], load_resp(100, 0, 0));
            index.sync_loads(&g53);

            for (i, g) in skipped_16.iter().enumerate() {
                let snap = match index.snapshot_for_status(&decodes, Some(g)) {
                    SnapshotLookup::Matched(snap) => snap,
                    other => panic!("skipped lookup {i} must match, got {other:?}"),
                };
                assert_eq!(
                    snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                    PressureStatus::Pressured(true)
                );
            }
            assert_eq!(index.inner.retained.load().len(), MAX_RETAINED_SNAPSHOTS);

            let mut live = Vec::new();
            index.inner.collect_live_loads(None, &mut live);
            for (i, g) in older_surging.iter().enumerate() {
                assert!(
                    live.iter().any(|l| Arc::ptr_eq(l, g)),
                    "pinned surging G{} must survive repacking (drop_dups={drop_carried_duplicates})",
                    i + 1
                );
            }
            for (i, g) in kept_span.iter().chain(skipped_16.iter()).enumerate() {
                assert!(
                    live.iter().any(|l| Arc::ptr_eq(l, g)),
                    "span live handle {i} must survive repacking (drop_dups={drop_carried_duplicates})"
                );
            }
            for (i, g) in older_surging.iter().enumerate() {
                let snap = match index.snapshot_for_status(&decodes, Some(g)) {
                    SnapshotLookup::Matched(snap) => snap,
                    other => panic!(
                        "pinned surging G{} must still match (drop_dups={drop_carried_duplicates}), got {other:?}",
                        i + 1
                    ),
                };
                assert_eq!(
                    snap.pressure_status(OverflowScope::All, &[], &[], PrefillVerdicts::None),
                    PressureStatus::Pressured(true)
                );
            }
            drop((base, older_surging, kept_span, skipped_16, g53));
        };

        run_case(40510, true);
        run_case(40560, false);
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

        let make_prefill_ring = |port_base: u16| {
            let registry = Arc::new(WorkerRegistry::<RoutingSnapshot>::new());
            let p0 = make_worker(
                &format!("grpc://ov-retire-detach-{port_base}-p0:{port_base}"),
                WorkerType::Prefill,
            );
            let d0 = make_worker(
                &format!("grpc://ov-retire-detach-{port_base}-d0:{}", port_base + 1),
                WorkerType::Decode,
            );
            registry.register(Arc::clone(&p0)).unwrap();
            registry.register(Arc::clone(&d0)).unwrap();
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

            // Create 9 distinct prefill views (8 retained + 1 current), holding all handles so
            // view 0 is evicted next while still held by a caller.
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
            (state, p0, d0, workers, index, gens, views)
        };

        // Part A: `publish_rollover` evicting the oldest of 9 distinct prefill views.
        {
            let (state, p0, d0, workers, index, mut gens, views) = make_prefill_ring(40610);
            for step in 1..MAX_COVERED_SOURCES {
                let g = publish_worker_load(&state, &d0, load_resp(100 + step as u16, 0, 0));
                assert!(Arc::ptr_eq(
                    &index.snapshot_for(&workers, Some(&g)).unwrap(),
                    &views[MAX_RETAINED_SNAPSHOTS]
                ));
                gens.push(g);
            }
            let g_roll = publish_worker_load(&state, &d0, load_resp(300, 0, 0));
            CASE.set(Some(Case {
                worker: Arc::clone(&p0),
                oldest: Arc::clone(&views[0]),
            }));
            RAN.set(false);
            AFTER_RETAINED_STORE_HOOK.set(Some(|| {
                let Some(case) = CASE.take() else { return };
                case.worker.decrement_load();
                assert_eq!(
                    case.oldest.pressure_status(
                        OverflowScope::All,
                        &[],
                        &[],
                        PrefillVerdicts::None,
                    ),
                    PressureStatus::Retired,
                    "evicted view detached by publish_rollover must already be Retired"
                );
                RAN.set(true);
            }));
            assert!(index.snapshot_for(&workers, Some(&g_roll)).is_some());
            AFTER_RETAINED_STORE_HOOK.set(None);
            assert!(RAN.get(), "publish_rollover detach hook must run");
            drop((gens, views, g_roll));
        }

        // Part B: `publish_next` evicting the oldest of 9 distinct prefill views.
        {
            let (state, p0, _d0, _workers, index, gens, views) = make_prefill_ring(40620);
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
                    case.oldest.pressure_status(
                        OverflowScope::All,
                        &[],
                        &[],
                        PrefillVerdicts::None,
                    ),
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
    }
}
