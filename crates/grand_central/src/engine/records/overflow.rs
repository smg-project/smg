//! Per-pool live overflow pressure tracking and binding-scoped target snapshots.

use std::{
    num::NonZeroU64,
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
        Arc, Weak,
    },
};

use arc_swap::ArcSwapOption;
use parking_lot::Mutex;
use smg_worker::{
    identity::basic::Worker,
    runtime::{
        published_word, LoadObserverGuard, PoolRoutingSummary, PublishedRouting,
        ReadinessObserverGuard, WorkerLoadObserver, WorkerReadinessObserver, WorkerRuntime,
    },
};

use super::Cut;
use crate::{
    document::spec::PdOverflowSpec,
    engine::{
        decision::PairSide,
        view::{Candidate, Constraints, Role},
    },
};

const MAX_TRACKED_WORKERS: usize = (1 << 20) - 1;
const BIT_ALIVE: u8 = 1 << 0;
const BIT_NON_PRESSURED: u8 = 1 << 1;
const BIT_UNCERTAIN: u8 = 1 << 2;
const BIT_NON_AVAILABLE: u8 = 1 << 3;

const LANE_BITS: u32 = 21;
const LANE_MASK: u64 = (1 << LANE_BITS) - 1;
const ALIVE_UNIT: i64 = 1;
const NON_PRESSURED_UNIT: i64 = 1 << LANE_BITS;
const UNCERTAIN_UNIT: i64 = 1 << (LANE_BITS * 2);

/// Scope within a [`super::PoolRecords`] matching a request's `Constraints::places`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OverflowScope {
    All,
    Cut(usize),
    Empty,
    Custom,
}

/// `(kv_usage_permille, reported_load, position)` entry for an overflow-capable target.
pub(crate) type OverflowTarget = (u16, u32, u32);

/// Snapshot of overflow-capable targets below the side's KV ceiling, sorted ascending by
/// `(kv_usage_permille, reported_load, position)` for the whole pool and each label [`Cut`].
#[derive(Debug)]
pub(crate) struct OverflowPoolSnapshot {
    all_targets: Box<[OverflowTarget]>,
    cut_targets: Box<[Box<[OverflowTarget]>]>,
}

impl OverflowPoolSnapshot {
    #[inline]
    pub(crate) fn targets_for(&self, scope: OverflowScope) -> (&[OverflowTarget], bool) {
        match scope {
            OverflowScope::All => (&self.all_targets, true),
            OverflowScope::Cut(cut) => {
                (self.cut_targets.get(cut).map_or(&[][..], |v| &v[..]), true)
            }
            OverflowScope::Empty => (&[], true),
            OverflowScope::Custom => (&self.all_targets, false),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum SideRule {
    Prefill { threshold: u32 },
    Decode { surge_permille: u16 },
}

#[derive(Debug)]
struct SideTracker {
    rule: SideRule,
    states: Box<[Arc<WorkerRuntime>]>,
    /// Prefill: `(running as u64) << 32 | (queued as u64)`. Decode: `kv_usage_permille as u64`.
    reported: Box<[AtomicU64]>,
    worker_state: Box<[Mutex<u8>]>,
    /// Scope `0` is the whole pool; `1 + c` is `carrying[c]`.
    scopes: Box<[AtomicU64]>,
    tracked_non_available: AtomicU32,
    synced_word: AtomicU64,
    word_sync_lock: Mutex<()>,
    cut_offsets: Box<[u32]>,
    cut_indices: Box<[u32]>,
}

impl SideTracker {
    fn new(rule: SideRule, states: &[Arc<WorkerRuntime>], carrying: &[Cut]) -> Arc<Self> {
        let n = states.len();
        let mut counts = vec![0u32; n];
        for cut in carrying {
            for &pos in &cut.places {
                if let Some(slot) = counts.get_mut(pos as usize) {
                    *slot = slot.saturating_add(1);
                }
            }
        }
        let mut cut_offsets = Vec::with_capacity(n + 1);
        let mut total = 0u32;
        for &count in &counts {
            cut_offsets.push(total);
            total = total.saturating_add(count);
        }
        cut_offsets.push(total);
        let mut cut_indices = vec![0u32; total as usize];
        let mut write_at = cut_offsets[..n].to_vec();
        for (cut_idx, cut) in carrying.iter().enumerate() {
            let scope_idx = (cut_idx + 1) as u32;
            for &pos in &cut.places {
                if let Some(cursor) = write_at.get_mut(pos as usize) {
                    cut_indices[*cursor as usize] = scope_idx;
                    *cursor += 1;
                }
            }
        }
        Arc::new(Self {
            rule,
            states: states.to_vec().into_boxed_slice(),
            reported: (0..n).map(|_| AtomicU64::new(0)).collect(),
            worker_state: (0..n).map(|_| Mutex::new(0)).collect(),
            scopes: (0..=carrying.len()).map(|_| AtomicU64::new(0)).collect(),
            tracked_non_available: AtomicU32::new(0),
            synced_word: AtomicU64::new(0),
            word_sync_lock: Mutex::new(()),
            cut_offsets: cut_offsets.into_boxed_slice(),
            cut_indices: cut_indices.into_boxed_slice(),
        })
    }

    #[inline]
    fn pack_units(bits: u8) -> i64 {
        let mut units = 0i64;
        if bits & BIT_ALIVE != 0 {
            units += ALIVE_UNIT;
        }
        if bits & BIT_NON_PRESSURED != 0 {
            units += NON_PRESSURED_UNIT;
        }
        if bits & BIT_UNCERTAIN != 0 {
            units += UNCERTAIN_UNIT;
        }
        units
    }

    #[inline]
    fn compute_bits(&self, i: usize) -> u8 {
        match self.states[i].published_routing() {
            PublishedRouting::Unavailable => BIT_NON_AVAILABLE,
            PublishedRouting::Other => BIT_UNCERTAIN | BIT_NON_AVAILABLE,
            PublishedRouting::Overloaded => match self.rule {
                SideRule::Prefill { .. } => BIT_ALIVE | BIT_NON_AVAILABLE,
                SideRule::Decode { surge_permille } => {
                    let kv = self.reported[i].load(Ordering::Acquire) as u16;
                    let base = BIT_ALIVE | BIT_NON_AVAILABLE;
                    if kv < surge_permille {
                        base | BIT_NON_PRESSURED
                    } else {
                        base
                    }
                }
            },
            PublishedRouting::Available => match self.rule {
                SideRule::Prefill { threshold } => {
                    let packed = self.reported[i].load(Ordering::Acquire);
                    let running = (packed >> 32) as u32;
                    let queued = packed as u32;
                    let in_flight = u32::try_from(self.states[i].load()).unwrap_or(u32::MAX);
                    if in_flight.max(running).saturating_add(queued) < threshold {
                        BIT_ALIVE | BIT_NON_PRESSURED
                    } else {
                        BIT_ALIVE
                    }
                }
                SideRule::Decode { surge_permille } => {
                    let kv = self.reported[i].load(Ordering::Acquire) as u16;
                    if kv < surge_permille {
                        BIT_ALIVE | BIT_NON_PRESSURED
                    } else {
                        BIT_ALIVE
                    }
                }
            },
            _ => BIT_UNCERTAIN | BIT_NON_AVAILABLE,
        }
    }

    fn refresh_worker(&self, i: usize) {
        let mut prev = self.worker_state[i].lock();
        let next = self.compute_bits(i);
        let old = *prev;
        if old == next {
            return;
        }
        *prev = next;
        let old_na = old & BIT_NON_AVAILABLE;
        let next_na = next & BIT_NON_AVAILABLE;
        if old_na == 0 && next_na != 0 {
            self.tracked_non_available.fetch_add(1, Ordering::Release);
        } else if old_na != 0 && next_na == 0 {
            self.tracked_non_available.fetch_sub(1, Ordering::Release);
        }
        let delta = Self::pack_units(next) - Self::pack_units(old);
        if delta != 0 {
            let delta = delta as u64;
            self.scopes[0].fetch_add(delta, Ordering::AcqRel);
            let start = self.cut_offsets[i] as usize;
            let end = self.cut_offsets[i + 1] as usize;
            for &scope_idx in &self.cut_indices[start..end] {
                self.scopes[scope_idx as usize].fetch_add(delta, Ordering::AcqRel);
            }
        }
    }

    fn update_reported(&self, rows: &[Candidate]) {
        for (i, row) in rows.iter().enumerate() {
            if i >= self.reported.len() {
                break;
            }
            let packed = match self.rule {
                SideRule::Prefill { .. } => row
                    .load
                    .map_or(0, |l| (u64::from(l.running) << 32) | u64::from(l.queued)),
                SideRule::Decode { .. } => u64::from(row.load.map_or(0, |l| l.kv_usage_permille)),
            };
            if self.reported[i].load(Ordering::Relaxed) != packed {
                self.reported[i].store(packed, Ordering::Release);
                self.refresh_worker(i);
            }
        }
    }

    fn sync_prefill_word(&self, summary: Option<&PoolRoutingSummary>) {
        let word = published_word();
        if self.synced_word.load(Ordering::Acquire) == word {
            return;
        }
        if summary.is_some_and(PoolRoutingSummary::all_available)
            && self.tracked_non_available.load(Ordering::Acquire) == 0
            && published_word() == word
        {
            self.synced_word.store(word, Ordering::Release);
            return;
        }
        let _guard = self.word_sync_lock.lock();
        let word = published_word();
        if self.synced_word.load(Ordering::Acquire) == word {
            return;
        }
        for i in 0..self.states.len() {
            self.refresh_worker(i);
        }
        self.synced_word.store(word, Ordering::Release);
    }

    fn is_pressured(
        &self,
        scope: OverflowScope,
        cx: &Constraints<'_>,
        carrying: &[Cut],
        summary: Option<&PoolRoutingSummary>,
        has_verdicts: bool,
    ) -> Option<bool> {
        let scope_idx = match scope {
            OverflowScope::All => 0,
            OverflowScope::Cut(cut) => cut + 1,
            OverflowScope::Empty => return Some(false),
            OverflowScope::Custom => return None,
        };
        if matches!(self.rule, SideRule::Prefill { .. }) {
            self.sync_prefill_word(summary);
        }
        let word = self.scopes.get(scope_idx)?.load(Ordering::Acquire);
        let mut alive = (word & LANE_MASK) as u32;
        let mut non_pressured = ((word >> LANE_BITS) & LANE_MASK) as u32;
        let uncertain = ((word >> (LANE_BITS * 2)) & LANE_MASK) as u32;
        if uncertain != 0 {
            return None;
        }
        if !cx.stalled.is_empty() || !cx.held.is_empty() {
            let cut = match scope {
                OverflowScope::Cut(c) => carrying.get(c),
                _ => None,
            };
            let n = self.states.len();
            let ok = for_each_unique_sorted(cx.stalled, cx.held, |pos| {
                let idx = pos as usize;
                if idx >= n || cut.is_some_and(|c| !c.contains(pos)) {
                    return true;
                }
                let bits = self.compute_bits(idx);
                if bits & BIT_UNCERTAIN != 0 {
                    return false;
                }
                if bits & BIT_ALIVE != 0 {
                    alive = alive.saturating_sub(1);
                }
                if bits & BIT_NON_PRESSURED != 0 {
                    non_pressured = non_pressured.saturating_sub(1);
                }
                true
            });
            if !ok {
                return None;
            }
        }
        let pressured = alive > 0 && non_pressured == 0;
        if has_verdicts && matches!(self.rule, SideRule::Prefill { .. }) && !pressured {
            return None;
        }
        Some(pressured)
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

#[derive(Debug)]
struct WorkerOverflowObserver {
    tracker: Weak<SideTracker>,
    index: usize,
}

impl WorkerLoadObserver for WorkerOverflowObserver {
    fn on_load_incremented(&self) {
        if let Some(tracker) = self.tracker.upgrade() {
            tracker.refresh_worker(self.index);
        }
    }

    fn on_load_decremented(&self) {
        if let Some(tracker) = self.tracker.upgrade() {
            tracker.refresh_worker(self.index);
        }
    }
}

impl WorkerReadinessObserver for WorkerOverflowObserver {
    fn on_readiness_changed(&self) {
        if let Some(tracker) = self.tracker.upgrade() {
            tracker.refresh_worker(self.index);
        }
    }
}

#[derive(Debug)]
struct LiveSideTracker {
    inner: Arc<SideTracker>,
    _load_guards: Box<[LoadObserverGuard]>,
    _readiness_guards: Box<[ReadinessObserverGuard]>,
}

impl LiveSideTracker {
    fn attach(rule: SideRule, states: &[Arc<WorkerRuntime>], carrying: &[Cut]) -> Self {
        let inner = SideTracker::new(rule, states, carrying);
        let track_load = matches!(rule, SideRule::Prefill { .. });
        let mut load_guards = Vec::with_capacity(if track_load { states.len() } else { 0 });
        let mut readiness_guards = Vec::with_capacity(states.len());
        let initial_word = published_word();
        for (index, state) in states.iter().enumerate() {
            let obs = Arc::new(WorkerOverflowObserver {
                tracker: Arc::downgrade(&inner),
                index,
            });
            readiness_guards.push(
                state.register_readiness_observer(
                    Arc::clone(&obs) as Arc<dyn WorkerReadinessObserver>
                ),
            );
            if track_load {
                load_guards.push(state.register_load_observer(obs as Arc<dyn WorkerLoadObserver>));
            }
            inner.refresh_worker(index);
        }
        inner.synced_word.store(initial_word, Ordering::Release);
        Self {
            inner,
            _load_guards: load_guards.into_boxed_slice(),
            _readiness_guards: readiness_guards.into_boxed_slice(),
        }
    }
}

/// Per-pool overflow state attached to [`super::PoolRecords`] only when `plans.pd-pair.overflow`
/// is configured.
#[derive(Debug)]
pub(crate) struct PoolOverflowState {
    target_ceiling_permille: u16,
    tracker: Option<LiveSideTracker>,
    synced_serial: AtomicU64,
    sync_lock: Mutex<()>,
    snapshot: ArcSwapOption<OverflowPoolSnapshot>,
}

impl PoolOverflowState {
    #[cold]
    #[inline(never)]
    pub(crate) fn new(
        workers: &[Arc<dyn Worker>],
        states: &[Arc<WorkerRuntime>],
        fixed: &[Candidate],
        carrying: &[Cut],
        spec: PdOverflowSpec,
    ) -> Option<Box<Self>> {
        if workers.is_empty() {
            return None;
        }
        let mut has_prefill = false;
        let mut has_decode = false;
        for row in fixed {
            match row.role {
                Role::Prefill => has_prefill = true,
                Role::Decode => has_decode = true,
                Role::Single | Role::Encode => {}
            }
        }
        if !has_prefill && !has_decode {
            return None;
        }
        let (side, target_ceiling_permille) = match (has_prefill, has_decode) {
            (true, false) => (Some(PairSide::Prefill), spec.prefill_kv_ceiling_permille),
            (false, true) => (Some(PairSide::Decode), spec.decode_kv_ceiling_permille),
            _ => (
                None,
                spec.prefill_kv_ceiling_permille
                    .max(spec.decode_kv_ceiling_permille),
            ),
        };
        let tracker = side
            .filter(|_| states.len() == workers.len() && workers.len() <= MAX_TRACKED_WORKERS)
            .map(|side| {
                let rule = match side {
                    PairSide::Prefill => SideRule::Prefill {
                        threshold: spec.prefill_load_threshold,
                    },
                    PairSide::Decode => SideRule::Decode {
                        surge_permille: spec.decode_surge_kv_threshold_permille,
                    },
                };
                LiveSideTracker::attach(rule, states, carrying)
            });
        Some(Box::new(Self {
            target_ceiling_permille,
            tracker,
            synced_serial: AtomicU64::new(0),
            sync_lock: Mutex::new(()),
            snapshot: ArcSwapOption::empty(),
        }))
    }

    pub(crate) fn sync(
        &self,
        serial: NonZeroU64,
        rows: &[Candidate],
        carrying: &[Cut],
    ) -> Arc<OverflowPoolSnapshot> {
        let wanted = serial.get();
        if self.synced_serial.load(Ordering::Acquire) == wanted {
            if let Some(snap) = self.snapshot.load_full() {
                return snap;
            }
        }
        let _guard = self.sync_lock.lock();
        if self.synced_serial.load(Ordering::Acquire) == wanted {
            if let Some(snap) = self.snapshot.load_full() {
                return snap;
            }
        }
        if let Some(live) = &self.tracker {
            live.inner.update_reported(rows);
        }
        let snap = Arc::new(build_snapshot(rows, carrying, self.target_ceiling_permille));
        self.snapshot.store(Some(Arc::clone(&snap)));
        self.synced_serial.store(wanted, Ordering::Release);
        snap
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn snapshot_uncached(
        &self,
        rows: &[Candidate],
        carrying: &[Cut],
    ) -> Arc<OverflowPoolSnapshot> {
        Arc::new(build_snapshot(rows, carrying, self.target_ceiling_permille))
    }

    pub(crate) fn is_pressured(
        &self,
        scope: OverflowScope,
        cx: &Constraints<'_>,
        carrying: &[Cut],
        summary: Option<&PoolRoutingSummary>,
        has_verdicts: bool,
    ) -> Option<bool> {
        self.tracker
            .as_ref()?
            .inner
            .is_pressured(scope, cx, carrying, summary, has_verdicts)
    }
}

fn build_snapshot(
    rows: &[Candidate],
    carrying: &[Cut],
    target_ceiling_permille: u16,
) -> OverflowPoolSnapshot {
    let mut all_targets = Vec::new();
    for row in rows {
        if !row.local_overflow {
            continue;
        }
        let (kv, reported_load) = row.load.map_or((0, 0), |l| {
            (l.kv_usage_permille, l.running.saturating_add(l.queued))
        });
        if kv <= target_ceiling_permille {
            all_targets.push((kv, reported_load, row.position));
        }
    }
    all_targets.sort_unstable();
    let cut_targets: Box<[Box<[OverflowTarget]>]> = carrying
        .iter()
        .map(|cut| {
            all_targets
                .iter()
                .copied()
                .filter(|&(_, _, pos)| cut.contains(pos))
                .collect()
        })
        .collect();
    OverflowPoolSnapshot {
        all_targets: all_targets.into_boxed_slice(),
        cut_targets,
    }
}
