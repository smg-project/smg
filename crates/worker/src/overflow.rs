//! Worker-owned per-pool overflow pressure tracking and binding-scoped target snapshots.

use std::{
    any::Any,
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering},
        Arc, Weak,
    },
};

use arc_swap::ArcSwapOption;
use parking_lot::Mutex;

use crate::{
    identity::basic::{BasicWorker, Worker},
    labels::spec_supports_local_overflow,
    load::state::LoadSnapshot,
    runtime::{OverflowRouting, WorkerRuntime},
};

const MAX_TRACKED_WORKERS: usize = (1 << 16) - 1;
const LANE_BITS: u32 = 16;
const LANE_MASK: u64 = (1 << LANE_BITS) - 1;

const BIT_ALIVE: u8 = 1 << 0;
const BIT_NON_PRESSURED: u8 = 1 << 1;
const BIT_UNCERTAIN: u8 = 1 << 2;
const BIT_RAW_OVERLOADED: u8 = 1 << 3;

/// `(kv_usage_permille, reported_load, position)` entry for an overflow-capable target.
pub type OverflowTarget = (u16, u32, u32);
type CutTargets = Box<[Box<[OverflowTarget]>]>;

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
    if bits & BIT_RAW_OVERLOADED != 0 {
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

/// Coherent overflow pressure counts and sorted target lists pinned to one [`LoadSnapshot`]
/// generation.
#[derive(Debug)]
pub struct PoolOverflowSnapshot {
    source: Option<Weak<LoadSnapshot>>,
    source_stream: u64,
    source_sequence: u64,
    rule: OverflowSideRule,
    pressure_enabled: bool,
    topology: Arc<CutTopology>,
    all_targets: Box<[OverflowTarget]>,
    cut_targets: CutTargets,
    /// Prefill: effective in-flight saturation threshold (`0` when reported load already meets it).
    /// Decode: `1` when reported KV usage is strictly below `surge_kv_threshold_permille`.
    worker_param: Box<[u32]>,
    worker_lock: Box<[Mutex<u8>]>,
    worker_bits: Box<[AtomicU8]>,
    /// Scope `0` is the whole pool; `1 + c` is cut `c`. Four 16-bit lanes:
    /// `[raw_overloaded | uncertain | non_pressured | alive]`.
    scopes: Box<[AtomicU64]>,
    in_flight_mutations: AtomicUsize,
    invalidated: AtomicBool,
}

impl PoolOverflowSnapshot {
    #[inline]
    fn matches_source(&self, loads: Option<&Arc<LoadSnapshot>>) -> bool {
        match (&self.source, loads) {
            (None, None) => true,
            (Some(weak), Some(loads)) => ptr::eq(weak.as_ptr(), Arc::as_ptr(loads)),
            _ => false,
        }
    }

    #[inline]
    fn compute_bits(&self, idx: usize, routing: OverflowRouting, load: usize) -> u8 {
        match routing {
            OverflowRouting::Unroutable => 0,
            OverflowRouting::Uncertain => BIT_UNCERTAIN,
            OverflowRouting::Overloaded => match self.rule {
                OverflowSideRule::Prefill { .. } => BIT_ALIVE | BIT_RAW_OVERLOADED,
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

    /// Re-read `rt`'s atomic overflow routing state and in-flight load under `worker_lock[idx]`
    /// and apply the exact delta to every affected scope.
    pub(crate) fn refresh_worker(&self, idx: usize, rt: &WorkerRuntime) {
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
        self.worker_bits[idx].store(next, Ordering::Release);
        if delta != 0 {
            self.scopes[0].fetch_add(delta, Ordering::AcqRel);
            for &scope_idx in self.topology.scopes_for(idx) {
                self.scopes[scope_idx as usize].fetch_add(delta, Ordering::AcqRel);
            }
        }
    }

    #[inline]
    pub(crate) fn add_pending_mutations(&self, count: usize) {
        self.in_flight_mutations.fetch_add(count, Ordering::AcqRel);
    }

    #[inline]
    pub(crate) fn on_mutation_delta(&self, delta: i8) {
        if delta > 0 {
            self.in_flight_mutations
                .fetch_add(delta as usize, Ordering::AcqRel);
        } else if delta < 0 {
            self.in_flight_mutations
                .fetch_sub((-delta) as usize, Ordering::AcqRel);
        }
    }

    #[inline]
    pub(crate) fn invalidate(&self) {
        self.invalidated.store(true, Ordering::Release);
    }

    /// Sorted overflow-capable targets for `scope`, or `None` for custom non-cut scopes.
    #[inline]
    pub fn targets_for(&self, scope: OverflowScope) -> Option<&[OverflowTarget]> {
        match scope {
            OverflowScope::All => Some(&self.all_targets),
            OverflowScope::Cut(cut) => Some(self.cut_targets.get(cut).map_or(&[][..], |v| &v[..])),
            OverflowScope::Empty => Some(&[]),
            OverflowScope::Custom => None,
        }
    }

    /// Lock-free O(1) pressure verdict for `scope` at this snapshot's load generation, or `None`
    /// when a live bounded check is required.
    pub fn is_pressured(
        &self,
        scope: OverflowScope,
        stalled: &[u32],
        held: &[u32],
        has_verdicts: bool,
    ) -> Option<bool> {
        if !self.pressure_enabled
            || self.invalidated.load(Ordering::Acquire)
            || self.in_flight_mutations.load(Ordering::Acquire) != 0
        {
            return None;
        }
        let scope_idx = match scope {
            OverflowScope::All => 0,
            OverflowScope::Cut(cut) => cut + 1,
            OverflowScope::Empty => return Some(false),
            OverflowScope::Custom => return None,
        };
        let word = self.scopes.get(scope_idx)?.load(Ordering::Acquire);
        let mut alive = (word & LANE_MASK) as u32;
        let mut non_pressured = ((word >> LANE_BITS) & LANE_MASK) as u32;
        let uncertain = ((word >> (LANE_BITS * 2)) & LANE_MASK) as u32;
        let mut raw_overloaded = ((word >> (LANE_BITS * 3)) & LANE_MASK) as u32;
        if uncertain != 0 {
            return None;
        }
        if !stalled.is_empty() || !held.is_empty() {
            let cut = match scope {
                OverflowScope::Cut(c) => Some(c),
                _ => None,
            };
            let n = self.worker_bits.len();
            let ok = for_each_unique_sorted(stalled, held, |pos| {
                let idx = pos as usize;
                if idx >= n || cut.is_some_and(|c| !self.topology.cut_contains(c, pos)) {
                    return true;
                }
                let bits = self.worker_bits[idx].load(Ordering::Acquire);
                if bits & BIT_UNCERTAIN != 0 {
                    return false;
                }
                if bits & BIT_ALIVE != 0 {
                    alive = alive.saturating_sub(1);
                }
                if bits & BIT_NON_PRESSURED != 0 {
                    non_pressured = non_pressured.saturating_sub(1);
                }
                if bits & BIT_RAW_OVERLOADED != 0 {
                    raw_overloaded = raw_overloaded.saturating_sub(1);
                }
                true
            });
            if !ok {
                return None;
            }
        }
        let pressured = alive > 0 && non_pressured == 0;
        if has_verdicts
            && matches!(self.rule, OverflowSideRule::Prefill { .. })
            && (!pressured || raw_overloaded > 0)
        {
            return None;
        }
        Some(pressured)
    }
}

/// Opt-in per-pool overflow index built once per pool membership when `plans.pd-pair.overflow` is
/// configured. Reads worker reports directly from [`LoadSnapshot`] and tracks live worker state
/// through [`WorkerRuntime`] hooks with zero overhead on non-overflow pools.
#[derive(Debug)]
pub struct PoolOverflowIndex {
    rule: OverflowSideRule,
    local_overflow: Box<[bool]>,
    runtimes: Box<[Arc<WorkerRuntime>]>,
    topology: Arc<CutTopology>,
    build_lock: Mutex<()>,
    snapshot: ArcSwapOption<PoolOverflowSnapshot>,
}

impl PoolOverflowIndex {
    /// Create an overflow index for `workers` and its label `cut_places`, or `None` if empty.
    #[cold]
    #[inline(never)]
    pub fn new(
        workers: &[Arc<dyn Worker>],
        rule: OverflowSideRule,
        cut_places: &[&[u32]],
    ) -> Option<Self> {
        if workers.is_empty() {
            return None;
        }
        let local_overflow: Box<[bool]> = workers
            .iter()
            .map(|w| spec_supports_local_overflow(&w.metadata().spec))
            .collect();
        let can_track = !matches!(rule, OverflowSideRule::TargetsOnly { .. })
            && workers.len() <= MAX_TRACKED_WORKERS;
        let runtimes = if can_track {
            workers
                .iter()
                .map(|w| basic_non_superseded(w).map(|b| b.runtime.load_full()))
                .collect::<Option<Vec<_>>>()
                .map_or_else(Box::default, Vec::into_boxed_slice)
        } else {
            Box::default()
        };
        let topology = Arc::new(CutTopology::new(workers.len(), cut_places));
        Some(Self {
            rule,
            local_overflow,
            runtimes,
            topology,
            build_lock: Mutex::new(()),
            snapshot: ArcSwapOption::empty(),
        })
    }

    /// Return the coherent [`PoolOverflowSnapshot`] matching `loads` (building and publishing one
    /// when the [`LoadSnapshot`] generation advances).
    pub fn snapshot_for(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: Option<&Arc<LoadSnapshot>>,
    ) -> Arc<PoolOverflowSnapshot> {
        if let Some(cached) = self.snapshot.load_full() {
            if cached.matches_source(loads) {
                return cached;
            }
        }
        self.build_and_publish(workers, loads)
    }

    #[cold]
    #[inline(never)]
    fn build_and_publish(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: Option<&Arc<LoadSnapshot>>,
    ) -> Arc<PoolOverflowSnapshot> {
        let _guard = self.build_lock.lock();
        let cached = self.snapshot.load_full();
        if let Some(existing) = cached.as_ref() {
            if existing.matches_source(loads) {
                return Arc::clone(existing);
            }
        }
        let is_older = loads.is_some_and(|l| {
            let (stream, seq) = l.stream_sequence();
            stream != 0
                && cached
                    .as_deref()
                    .is_some_and(|c| c.source_stream == stream && seq < c.source_sequence)
        });
        let attach = !is_older
            && !self.runtimes.is_empty()
            && self.runtimes.len() == workers.len()
            && workers.iter().all(|w| basic_non_superseded(w).is_some());
        let snap = self.build_snapshot(workers, loads, attach);
        if !is_older {
            self.snapshot.store(Some(Arc::clone(&snap)));
        }
        snap
    }

    fn build_snapshot(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: Option<&Arc<LoadSnapshot>>,
        attach: bool,
    ) -> Arc<PoolOverflowSnapshot> {
        let n = workers.len().min(self.local_overflow.len());
        let target_ceiling = self.rule.target_ceiling_permille();
        let mut all_targets = Vec::new();
        let mut worker_param = if attach { vec![0u32; n] } else { Vec::new() };
        for (idx, worker) in workers.iter().take(n).enumerate() {
            let (kv, running, queued) = match loads {
                None => (0, 0, 0),
                Some(loads) => {
                    let row = match self.runtimes.get(idx) {
                        Some(rt) => loads.scored_row_by_key(rt.load_key(), worker.as_ref()),
                        None => loads.scored_row_for(worker.as_ref()),
                    };
                    row.map_or((0, 0, 0), |r| {
                        (
                            r.summary.kv_usage_permille,
                            r.summary.running,
                            r.summary.queued,
                        )
                    })
                }
            };
            if self.local_overflow[idx] && kv <= target_ceiling {
                all_targets.push((kv, running.saturating_add(queued), idx as u32));
            }
            if attach {
                worker_param[idx] = match self.rule {
                    OverflowSideRule::Prefill { load_threshold, .. } => {
                        if running.saturating_add(queued) >= load_threshold {
                            0
                        } else {
                            load_threshold - queued
                        }
                    }
                    OverflowSideRule::Decode {
                        surge_kv_threshold_permille,
                        ..
                    } => u32::from(kv < surge_kv_threshold_permille),
                    OverflowSideRule::TargetsOnly { .. } => 0,
                };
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
        let (source, source_stream, source_sequence) = match loads {
            Some(l) => {
                let (stream, seq) = l.stream_sequence();
                (Some(Arc::downgrade(l)), stream, seq)
            }
            None => (None, 0, 0),
        };
        let scope_count = if attach {
            self.topology.num_cuts() + 1
        } else {
            0
        };
        let snap = Arc::new(PoolOverflowSnapshot {
            source,
            source_stream,
            source_sequence,
            rule: self.rule,
            pressure_enabled: attach,
            topology: Arc::clone(&self.topology),
            all_targets: all_targets.into_boxed_slice(),
            cut_targets,
            worker_param: worker_param.into_boxed_slice(),
            worker_lock: if attach {
                (0..n).map(|_| Mutex::new(0)).collect()
            } else {
                Box::default()
            },
            worker_bits: if attach {
                (0..n).map(|_| AtomicU8::new(0)).collect()
            } else {
                Box::default()
            },
            scopes: (0..scope_count).map(|_| AtomicU64::new(0)).collect(),
            in_flight_mutations: AtomicUsize::new(0),
            invalidated: AtomicBool::new(false),
        });
        if attach {
            let track_load = matches!(self.rule, OverflowSideRule::Prefill { .. });
            for (idx, rt) in self.runtimes.iter().take(n).enumerate() {
                rt.attach_overflow_routing(&snap, idx as u32);
                if track_load {
                    let threshold = snap.worker_param[idx] as usize;
                    if threshold > 0 {
                        rt.attach_overflow_load(&snap, idx as u32, threshold);
                    }
                }
                snap.refresh_worker(idx, rt);
            }
            if !workers
                .iter()
                .take(n)
                .all(|w| basic_non_superseded(w).is_some())
            {
                snap.invalidate();
            }
        }
        snap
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
        load::state::LoadSnapshot,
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
        let snap = index.snapshot_for(&workers, Some(&loads));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
            Some(false)
        );

        // Overloaded alone leaves low-KV d1 alive, so surge is still false.
        assert!(d1.set_overloaded(true));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
            Some(false)
        );

        // Stalling the already-overloaded d1 must mark it unroutable so surging d0 triggers surge.
        assert!(d1.set_stall(Some(StallReason::Unreachable)));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
            Some(true)
        );

        // Clearing stall while still overloaded makes d1 alive again -> surge clears.
        assert!(d1.set_stall(None));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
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
        let snap = index.snapshot_for(&workers, Some(&loads));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
            Some(false)
        );

        // Make the three low-KV workers circuit-open, unreachable, and wedged respectively.
        workers[0].record_outcome(500);
        assert!(workers[1].set_stall(Some(StallReason::Unreachable)));
        assert!(workers[2].set_stall(Some(StallReason::Wedged)));
        // All three are definitely unroutable (not Uncertain), so O(1) reports Some(true).
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
            Some(true)
        );
    }

    #[test]
    fn prefill_load_watch_skips_non_boundary_dispatches_and_flips_on_overload() {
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
        let snap = index.snapshot_for(&workers, Some(&loads));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
            Some(false)
        );

        reset_overflow_load_slow_calls_for_test();
        // 0 -> 1 -> 2 -> 3 stays strictly below threshold 4: zero slow-path calls.
        for _ in 0..3 {
            p0.increment_load();
        }
        assert_eq!(overflow_load_slow_calls_for_test(), 0);
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
            Some(false)
        );

        // 3 -> 4 crosses boundary once; 4 -> 5 -> 6 -> 5 -> 4 never enters slow path.
        p0.increment_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        p0.increment_load();
        p0.increment_load();
        p0.decrement_load();
        p0.decrement_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);

        // Flipping p1 overloaded directly updates this pool in O(1) without word rescans.
        assert!(p1.set_overloaded(true));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
            Some(true)
        );
        // With admission verdicts active and a raw-overloaded prefill in scope, return None.
        assert_eq!(snap.is_pressured(OverflowScope::All, &[], &[], true), None);

        // Clear p1 overload and saturate p1 purely via load -> verdicts can still answer Some(true).
        assert!(p1.set_overloaded(false));
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
            Some(false)
        );
        for _ in 0..4 {
            p1.increment_load();
        }
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], true),
            Some(true)
        );

        // Dropping p0 from 4 -> 3 crosses boundary once and clears saturation.
        reset_overflow_load_slow_calls_for_test();
        p0.decrement_load();
        assert_eq!(overflow_load_slow_calls_for_test(), 1);
        assert_eq!(
            snap.is_pressured(OverflowScope::All, &[], &[], false),
            Some(false)
        );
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
        let _ = index.snapshot_for(&workers, Some(&gen_a));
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
                let snap = reader_index.snapshot_for(&reader_workers, Some(loads));
                assert_eq!(
                    snap.is_pressured(OverflowScope::All, &[], &[], false),
                    Some(false),
                    "neither generation (100,800) nor (800,100) may ever transiently report surge"
                );
                let targets = snap.targets_for(OverflowScope::All).unwrap();
                assert_eq!(targets.len(), 1);
            }
        });
        for i in 0..400 {
            let loads = if i % 2 == 0 { &gen_b } else { &gen_a };
            let snap = index.snapshot_for(&workers, Some(loads));
            assert_eq!(
                snap.is_pressured(OverflowScope::All, &[], &[], false),
                Some(false)
            );
        }
        done.store(true, Ordering::Relaxed);
        reader.join().unwrap();
    }
}
