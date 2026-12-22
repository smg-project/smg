use std::{
    cell::Cell,
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwapOption;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::engine::view::{Candidate, WorkerId};

/// Must outlast the gap between a request's capture of the pool and its decision, and stay shorter
/// than a worker's re-registration, which may reuse the id.
pub const RETIRED_WORKER_TTL: Duration = Duration::from_secs(10);

pub(crate) const INDEX_CAP: usize = 8;

static NEXT_FENCE_ID: AtomicU64 = AtomicU64::new(1);
#[cfg(any(test, feature = "in-process"))]
static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

const INLINE_FENCES: usize = 3;

#[derive(Debug)]
pub(crate) struct PoolPlaces {
    id: u64,
    by_id: Arc<FxHashMap<WorkerId, u32>>,
    slots: [(AtomicU64, AtomicU64); INLINE_FENCES],
    has_extra: AtomicBool,
    extra: Mutex<Vec<(u64, u64)>>,
}

#[cfg(any(test, feature = "in-process"))]
impl Default for PoolPlaces {
    fn default() -> Self {
        Self::from_map(FxHashMap::default())
    }
}

impl PoolPlaces {
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn from_map(by_id: FxHashMap<WorkerId, u32>) -> Self {
        Self {
            id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
            by_id: Arc::new(by_id),
            slots: std::array::from_fn(|_| (AtomicU64::new(0), AtomicU64::new(0))),
            has_extra: AtomicBool::new(false),
            extra: Mutex::new(Vec::new()),
        }
    }

    #[cfg(test)]
    pub(crate) fn of_candidates(rows: &[Candidate]) -> Self {
        let mut by_id = FxHashMap::with_capacity_and_hasher(rows.len(), Default::default());
        for (at, row) in rows.iter().enumerate() {
            if row.position != at as u32 || by_id.insert(row.id, at as u32).is_some() {
                by_id.clear();
                break;
            }
        }
        Self::from_map(by_id)
    }

    #[inline(always)]
    pub(crate) fn get(&self, id: WorkerId) -> Option<u32> {
        self.by_id.get(&id).copied()
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.by_id.len()
    }

    #[cfg(any(test, feature = "in-process"))]
    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    #[inline(always)]
    fn covered_gen(&self, fence_id: u64) -> Option<u64> {
        for (f, g) in &self.slots {
            let cur = f.load(Ordering::Acquire);
            if cur == fence_id {
                return Some(g.load(Ordering::Relaxed));
            }
            if cur == 0 {
                return None;
            }
        }
        if !self.has_extra.load(Ordering::Acquire) {
            return None;
        }
        self.extra
            .lock()
            .iter()
            .find(|&&(f, _)| f == fence_id)
            .map(|&(_, g)| g)
    }

    #[cfg(any(test, feature = "in-process"))]
    fn record_fence(&self, fence_id: u64, reg_gen: u64) {
        let mut extra = self.extra.lock();
        for (f, g) in &self.slots {
            let cur = f.load(Ordering::Relaxed);
            if cur == fence_id {
                return;
            }
            if cur == 0 {
                g.store(reg_gen, Ordering::Relaxed);
                f.store(fence_id, Ordering::Release);
                return;
            }
        }
        if !extra.iter().any(|&(f, _)| f == fence_id) {
            extra.push((fence_id, reg_gen));
            self.has_extra.store(true, Ordering::Release);
        }
    }
}

#[inline(always)]
fn is_live(at: Instant, now: Instant) -> bool {
    now.saturating_duration_since(at) < RETIRED_WORKER_TTL
}

#[inline(always)]
fn bit_set(words: &[u64], pos: u32) -> bool {
    words
        .get((pos >> 6) as usize)
        .is_some_and(|&w| (w >> (pos & 63)) & 1 != 0)
}

fn eligible_rows(words: &[u64], len: u32, retired: usize) -> Box<[u32]> {
    #[cfg(test)]
    tests::record_window_build();
    let mut rows = Vec::with_capacity((len as usize).saturating_sub(retired));
    for (wi, &word) in words.iter().enumerate() {
        let base = (wi as u32) << 6;
        let rem = len.saturating_sub(base);
        if rem == 0 {
            break;
        }
        let valid = if rem >= 64 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };
        let mut free = (!word) & valid;
        while free != 0 {
            rows.push(base + free.trailing_zeros());
            free &= free - 1;
        }
    }
    rows.into_boxed_slice()
}

#[derive(Debug)]
struct EligibleWindow {
    words: Box<[u64]>,
    rows: Box<[u32]>,
}

#[derive(Debug)]
struct MixedAge {
    /// Distinct retirement timestamps strictly between `oldest` and `newest`, sorted ascending.
    boundaries: Box<[Instant]>,
    /// Precomputed immutable expiry windows, one per expired prefix `oldest..=at` with `at < newest`.
    windows: Box<[EligibleWindow]>,
}

impl MixedAge {
    #[inline]
    fn window_at(&self, now: Instant) -> &EligibleWindow {
        let idx = self.boundaries.partition_point(|&at| !is_live(at, now));
        &self.windows[idx]
    }
}

#[derive(Clone, Debug)]
enum PoolMask {
    One(u32, WorkerId, Instant),
    Few(Arc<[(u32, WorkerId, Instant)]>),
    Bits {
        words: Arc<[u64]>,
        eligible: Arc<[u32]>,
        mixed: Option<Arc<MixedAge>>,
        oldest: Instant,
        newest: Instant,
    },
}

impl PoolMask {
    fn from_hits(hits: &FxHashMap<u32, (WorkerId, Instant)>, len: u32) -> Option<Self> {
        let n = hits.len();
        if n == 0 {
            return None;
        }
        if n == 1 {
            let (&pos, &(id, at)) = hits.iter().next()?;
            return Some(Self::One(pos, id, at));
        }
        if n <= INDEX_CAP {
            let mut entries: Vec<(u32, WorkerId, Instant)> =
                hits.iter().map(|(&pos, &(id, at))| (pos, id, at)).collect();
            entries.sort_unstable_by_key(|&(pos, _, _)| pos);
            return Some(Self::Few(entries.into()));
        }
        let mut words = vec![0u64; (len as usize).div_ceil(64)];
        let mut bounds: Option<(Instant, Instant)> = None;
        let mut set_count = 0usize;
        for (&pos, &(_, at)) in hits {
            if pos >= len {
                continue;
            }
            words[(pos >> 6) as usize] |= 1u64 << (pos & 63);
            set_count += 1;
            bounds = Some(match bounds {
                Some((lo, hi)) => (lo.min(at), hi.max(at)),
                None => (at, at),
            });
        }
        let (oldest, newest) = bounds?;
        let eligible: Arc<[u32]> = eligible_rows(&words, len, set_count).into();
        let mixed = (oldest < newest).then(|| {
            let mut by_time: Vec<(Instant, u32)> = hits
                .iter()
                .filter_map(|(&pos, &(_, at))| (pos < len).then_some((at, pos)))
                .collect();
            by_time.sort_unstable();
            let mut cur_words = words.clone();
            let mut live_count = by_time.len();
            let mut boundaries = Vec::new();
            let mut windows = Vec::new();
            let mut i = 0usize;
            while i < by_time.len() {
                let at = by_time[i].0;
                if at == newest {
                    break;
                }
                if at > oldest {
                    boundaries.push(at);
                }
                while i < by_time.len() && by_time[i].0 == at {
                    let pos = by_time[i].1;
                    cur_words[(pos >> 6) as usize] &= !(1u64 << (pos & 63));
                    live_count -= 1;
                    i += 1;
                }
                windows.push(EligibleWindow {
                    words: cur_words.clone().into_boxed_slice(),
                    rows: eligible_rows(&cur_words, len, live_count),
                });
            }
            Arc::new(MixedAge {
                boundaries: boundaries.into_boxed_slice(),
                windows: windows.into_boxed_slice(),
            })
        });
        Some(Self::Bits {
            words: words.into(),
            eligible,
            mixed,
            oldest,
            newest,
        })
    }
}

#[derive(Debug)]
struct FenceSnap {
    gen: u64,
    fence_id: u64,
    newest: Instant,
    fenced: Arc<FxHashMap<WorkerId, Instant>>,
    sole: Option<(WorkerId, Instant)>,
    masks: Arc<FxHashMap<u64, PoolMask>>,
}

/// Shared lock-free retirement fence with O(1) lookup by `WorkerId` and precomputed per-pool masks.
#[derive(Debug)]
pub struct RetiredFence {
    id: u64,
    state: AtomicU64,
    snap: ArcSwapOption<FenceSnap>,
    inner: Mutex<RetiredWorkers>,
}

impl Default for RetiredFence {
    fn default() -> Self {
        Self {
            id: NEXT_FENCE_ID.fetch_add(1, Ordering::Relaxed),
            state: AtomicU64::new(0),
            snap: ArcSwapOption::empty(),
            inner: Mutex::new(RetiredWorkers::default()),
        }
    }
}

impl std::panic::RefUnwindSafe for RetiredFence {}

impl RetiredFence {
    #[inline(always)]
    pub(crate) fn is_active(&self) -> bool {
        self.state.load(Ordering::Acquire) & 1 != 0
    }
    #[inline(always)]
    pub(crate) fn live(&self) -> Option<LiveFence> {
        self.is_active().then(|| self.load_live()).flatten()
    }
    pub(crate) fn snap_at(&self, now: Instant) -> Option<LiveFence> {
        let snap = self.is_active().then(|| self.snap.load_full())??;
        Some(LiveFence(snap, now))
    }
    pub(crate) fn is_retired(&self, id: WorkerId, now: Instant) -> bool {
        self.snap_at(now).is_some_and(|l| l.contains(id))
    }
    pub(crate) fn admit(&self, id: WorkerId) {
        self.edit(false, |w| w.admit(id));
    }
    pub(crate) fn retire(&self, id: WorkerId, now: Instant) {
        self.edit(true, |w| w.retire(id, now));
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn register_pool(&self, pool: &PoolPlaces) {
        if pool.covered_gen(self.id).is_some() {
            return;
        }
        let mut w = self.inner.lock();
        let active = self.is_active();
        if w.pools.iter().any(|p| p.id == pool.id) {
            let gen = if active {
                (w.gen & !3) | 1
            } else {
                (w.gen & !3).wrapping_add(4)
            };
            drop(w);
            return pool.record_fence(self.id, gen);
        }
        w.prune_dead_pools();
        let mut hits = FxHashMap::default();
        if w.fenced.len() <= pool.by_id.len() {
            for (&id, &at) in w.fenced.iter() {
                if let Some(&pos) = pool.by_id.get(&id) {
                    hits.insert(pos, (id, at));
                }
            }
        } else {
            for (&id, &pos) in pool.by_id.iter() {
                if let Some(&at) = w.fenced.get(&id) {
                    hits.insert(pos, (id, at));
                }
            }
        }
        let has_hits = !hits.is_empty();
        w.pools.push(RegisteredPool {
            id: pool.id,
            len: pool.len() as u32,
            by_id: Arc::downgrade(&pool.by_id),
            hits,
            dirty: has_hits,
        });
        let reg_gen = if !active {
            (w.gen & !3).wrapping_add(4)
        } else if !has_hits {
            (w.gen & !3) | 1
        } else {
            w.sync_masks();
            w.gen = w.gen.wrapping_add(4);
            match w.fenced.values().copied().max() {
                Some(newest) => {
                    let next = (w.gen & !3) | 1;
                    self.publish_locked(&w, next, newest);
                    next
                }
                None => {
                    self.snap.store(None);
                    self.state.store(w.gen & !3, Ordering::Release);
                    (w.gen & !3).wrapping_add(4)
                }
            }
        };
        drop(w);
        pool.record_fence(self.id, reg_gen);
    }

    pub(crate) fn edit(&self, activate: bool, f: impl FnOnce(&mut RetiredWorkers)) {
        if !activate && self.state.load(Ordering::Acquire) & 3 == 0 {
            return;
        }
        let mut w = self.inner.lock();
        w.dirty = false;
        f(&mut w);
        if !w.dirty && !(activate && !w.is_empty() && !self.is_active()) {
            return;
        }
        w.sync_masks();
        w.gen = w.gen.wrapping_add(4);
        let Some(newest) = w.fenced.values().copied().max() else {
            self.snap.store(None);
            return self.state.store(w.gen & !3, Ordering::Release);
        };
        if !activate && !self.is_active() {
            return;
        }
        self.publish_locked(&w, (w.gen & !3) | 1, newest);
    }

    fn publish_locked(&self, w: &RetiredWorkers, next: u64, newest: Instant) {
        let sole = (w.fenced.len() == 1)
            .then(|| w.fenced.iter().next().map(|(&id, &at)| (id, at)))
            .flatten();
        let snap = FenceSnap {
            gen: next,
            fence_id: self.id,
            newest,
            fenced: Arc::clone(&w.fenced),
            sole,
            masks: Arc::clone(&w.masks),
        };
        self.snap.store(Some(Arc::new(snap)));
        self.state.store(next, Ordering::Release);
    }

    #[cold]
    pub(crate) fn load_live(&self) -> Option<LiveFence> {
        self.load_live_with(|| {}, Instant::now)
    }

    pub(crate) fn load_live_with(
        &self,
        mut hook: impl FnMut(),
        mut clock: impl FnMut() -> Instant,
    ) -> Option<LiveFence> {
        loop {
            let (now, guard) = (clock(), self.snap.load());
            hook();
            let s = guard.as_ref()?;
            if now.saturating_duration_since(s.newest) < RETIRED_WORKER_TTL {
                return Some(LiveFence(Arc::clone(s), now));
            }
            let (off, a, b) = (s.gen.wrapping_add(1), Ordering::AcqRel, Ordering::Acquire);
            match self.state.compare_exchange(s.gen, off, a, b) {
                Err(c) if c != off && c & 1 == 0 => return None,
                Err(c) if c != off => continue,
                _ => {
                    let prev = self.snap.compare_and_swap(&guard, None);
                    if prev.as_deref().is_none_or(|p| p.gen == s.gen) {
                        return None;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BitsMask<'a> {
    words: &'a [u64],
    eligible: &'a [u32],
}

impl<'a> BitsMask<'a> {
    #[inline(always)]
    pub(crate) fn contains(self, pos: u32) -> bool {
        #[cfg(test)]
        tests::record_bit_check();
        bit_set(self.words, pos)
    }

    #[inline(always)]
    pub(crate) fn eligible(self) -> &'a [u32] {
        #[cfg(test)]
        tests::record_eligible_read();
        self.eligible
    }
}

pub(crate) enum ResolveOutcome<'a> {
    Hits,
    Bits(BitsMask<'a>),
    Scan,
}

#[derive(Clone)]
pub(crate) struct LiveFence(Arc<FenceSnap>, Instant);

impl LiveFence {
    #[inline(always)]
    pub(crate) fn contains(&self, id: WorkerId) -> bool {
        #[cfg(test)]
        tests::record_probe();
        if let Some((one, at)) = self.0.sole {
            return id == one && self.1.saturating_duration_since(at) < RETIRED_WORKER_TTL;
        }
        let at = self.0.fenced.get(&id);
        at.is_some_and(|&at| self.1.saturating_duration_since(at) < RETIRED_WORKER_TTL)
    }

    pub(crate) fn resolve_into<'a>(
        &'a self,
        places: &PoolPlaces,
        rows: &[Candidate],
        hits: &mut [u32],
        count: &mut usize,
    ) -> ResolveOutcome<'a> {
        let cap = hits.len();
        let live_at = |at: Instant| is_live(at, self.1);
        let mut push_hit = |pos: u32, id: WorkerId, at: Instant| -> bool {
            if !live_at(at) {
                return true;
            }
            if !rows
                .get(pos as usize)
                .is_some_and(|r| r.id == id && r.position == pos)
            {
                return false;
            }
            if hits[..*count].contains(&pos) {
                return true;
            }
            if *count == cap {
                return false;
            }
            hits[*count] = pos;
            *count += 1;
            true
        };
        if places
            .covered_gen(self.0.fence_id)
            .is_some_and(|reg| (self.0.gen.wrapping_sub(reg) as i64) >= 0)
        {
            let Some(mask) = (!self.0.masks.is_empty())
                .then(|| self.0.masks.get(&places.id))
                .flatten()
            else {
                return ResolveOutcome::Hits;
            };
            return match mask {
                PoolMask::One(pos, id, at) => {
                    if push_hit(*pos, *id, *at) {
                        ResolveOutcome::Hits
                    } else {
                        ResolveOutcome::Scan
                    }
                }
                PoolMask::Few(entries) => {
                    if entries.iter().all(|&(p, id, at)| push_hit(p, id, at)) {
                        ResolveOutcome::Hits
                    } else {
                        ResolveOutcome::Scan
                    }
                }
                PoolMask::Bits {
                    words,
                    eligible,
                    mixed,
                    oldest,
                    newest,
                } => {
                    if rows.len() != places.len() {
                        ResolveOutcome::Scan
                    } else if !live_at(*newest) {
                        ResolveOutcome::Hits
                    } else {
                        let (words, eligible): (&[u64], &[u32]) = match mixed.as_deref() {
                            Some(mixed) if !live_at(*oldest) => {
                                let win = mixed.window_at(self.1);
                                (&win.words, &win.rows)
                            }
                            _ => (words, eligible),
                        };
                        ResolveOutcome::Bits(BitsMask { words, eligible })
                    }
                }
            };
        }
        let mut record = |id: WorkerId, at: Instant| -> bool {
            if !live_at(at) {
                return true;
            }
            #[cfg(test)]
            tests::record_probe();
            places.get(id).is_none_or(|pos| push_hit(pos, id, at))
        };
        if let Some((id, at)) = self.0.sole {
            return if record(id, at) {
                ResolveOutcome::Hits
            } else {
                ResolveOutcome::Scan
            };
        }
        let map = &self.0.fenced;
        if map.len() <= cap && map.iter().all(|(&id, &at)| record(id, at)) {
            ResolveOutcome::Hits
        } else {
            ResolveOutcome::Scan
        }
    }
}

thread_local! {
    static AT: Cell<Option<Instant>> = const { Cell::new(None) };
    static SNAPSHOT_HANDLED: Cell<bool> = const { Cell::new(false) };
}

pub(crate) struct MembershipAt(Option<Instant>);

impl Drop for MembershipAt {
    fn drop(&mut self) {
        AT.set(self.0);
    }
}

impl MembershipAt {
    pub(crate) fn enter() -> Self {
        Self(AT.replace(Some(Instant::now())))
    }
    pub(crate) fn now() -> Instant {
        AT.get().unwrap_or_else(Instant::now)
    }
}

pub(crate) struct SnapshotHandled(bool);

impl Drop for SnapshotHandled {
    fn drop(&mut self) {
        SNAPSHOT_HANDLED.set(self.0);
    }
}

impl SnapshotHandled {
    pub(crate) fn enter() -> Self {
        Self(SNAPSHOT_HANDLED.replace(true))
    }
    pub(crate) fn active() -> bool {
        SNAPSHOT_HANDLED.get()
    }
}

#[derive(Debug)]
struct RegisteredPool {
    id: u64,
    len: u32,
    by_id: Weak<FxHashMap<WorkerId, u32>>,
    hits: FxHashMap<u32, (WorkerId, Instant)>,
    dirty: bool,
}

#[derive(Debug, Default)]
pub(crate) struct RetiredWorkers {
    retired: VecDeque<(WorkerId, Instant)>,
    fenced: Arc<FxHashMap<WorkerId, Instant>>,
    pools: Vec<RegisteredPool>,
    masks: Arc<FxHashMap<u64, PoolMask>>,
    masks_pruned: bool,
    gen: u64,
    dirty: bool,
}

impl RetiredWorkers {
    pub(crate) fn is_empty(&self) -> bool {
        self.fenced.is_empty()
    }

    /// Whether `id` holds a fence the last [`RetiredWorkers::expire`] left standing.
    pub(crate) fn holds(&self, id: WorkerId) -> bool {
        self.fenced.contains_key(&id)
    }

    #[cfg(test)]
    pub(crate) fn is_retired(&self, id: WorkerId, now: Instant) -> bool {
        self.fenced
            .get(&id)
            .is_some_and(|&at| now.saturating_duration_since(at) < RETIRED_WORKER_TTL)
    }

    #[cfg(any(test, feature = "in-process"))]
    fn prune_dead_pools(&mut self) {
        let before = self.pools.len();
        self.pools.retain(|p| p.by_id.strong_count() > 0);
        self.masks_pruned |= self.pools.len() != before;
    }

    fn visit_pools(&mut self, mut f: impl FnMut(&mut RegisteredPool, &FxHashMap<WorkerId, u32>)) {
        let mut pruned = false;
        self.pools.retain_mut(|pool| {
            let Some(by_id) = pool.by_id.upgrade() else {
                pruned = true;
                return false;
            };
            f(pool, &by_id);
            true
        });
        self.masks_pruned |= pruned;
    }

    fn sync_masks(&mut self) {
        if !self.masks_pruned && !self.pools.iter().any(|p| p.dirty) {
            return;
        }
        let masks = Arc::make_mut(&mut self.masks);
        if self.masks_pruned {
            let live = &self.pools;
            masks.retain(|&id, _| live.iter().any(|p| p.id == id));
            self.masks_pruned = false;
        }
        for pool in &mut self.pools {
            if !pool.dirty {
                continue;
            }
            match PoolMask::from_hits(&pool.hits, pool.len) {
                Some(mask) => {
                    masks.insert(pool.id, mask);
                }
                None => {
                    masks.remove(&pool.id);
                }
            }
            pool.dirty = false;
        }
    }

    pub(crate) fn admit(&mut self, id: WorkerId) {
        if !self.fenced.contains_key(&id) {
            return;
        }
        Arc::make_mut(&mut self.fenced).remove(&id);
        self.dirty = true;
        self.visit_pools(|pool, by_id| {
            if let Some(&pos) = by_id.get(&id) {
                pool.dirty |= pool.hits.remove(&pos).is_some();
            }
        });
    }

    pub(crate) fn expire(&mut self, now: Instant) {
        while let Some(&(old, at)) = self.retired.front() {
            if now.saturating_duration_since(at) < RETIRED_WORKER_TTL {
                break;
            }
            self.retired.pop_front();
            if self.fenced.get(&old) == Some(&at) {
                Arc::make_mut(&mut self.fenced).remove(&old);
                self.dirty = true;
                self.visit_pools(|pool, by_id| {
                    if let Some(&pos) = by_id.get(&old) {
                        if pool.hits.get(&pos).is_some_and(|&(_, t)| t == at) {
                            pool.hits.remove(&pos);
                            pool.dirty = true;
                        }
                    }
                });
            }
        }
    }

    pub(crate) fn retire(&mut self, id: WorkerId, now: Instant) {
        self.expire(now);
        if self.fenced.get(&id).is_some_and(|&prev| prev >= now) {
            return;
        }
        Arc::make_mut(&mut self.fenced).insert(id, now);
        self.dirty = true;
        self.visit_pools(|pool, by_id| {
            if let Some(&pos) = by_id.get(&id) {
                pool.hits.insert(pos, (id, now));
                pool.dirty = true;
            }
        });
        // Two callers can read their clocks in one order and get here in the other; inserting by
        // time keeps the list oldest first.
        let behind = self.retired.partition_point(|&(_, at)| at <= now);
        self.retired.insert(behind, (id, now));
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/retired_workers/tests.rs"]
pub(crate) mod tests;
