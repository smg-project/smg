use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwapOption;
use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::engine::view::{Candidate, WorkerId};

/// Must outlast the gap between a request's capture of the pool and its decision, and stay shorter
/// than a worker's re-registration, which may reuse the id.
pub const RETIRED_WORKER_TTL: Duration = Duration::from_secs(10);

#[derive(Debug)]
struct FenceSnap(
    u64,
    Instant,
    Arc<FxHashMap<WorkerId, Instant>>,
    Option<(WorkerId, Instant)>,
);

/// Shared lock-free retirement fence with O(1) lookup by `WorkerId`.
#[derive(Debug, Default)]
pub struct RetiredFence(AtomicU64, ArcSwapOption<FenceSnap>, Mutex<RetiredWorkers>);

impl std::panic::RefUnwindSafe for RetiredFence {}

impl RetiredFence {
    #[inline(always)]
    pub(crate) fn is_active(&self) -> bool {
        self.0.load(Ordering::Acquire) & 1 != 0
    }
    #[inline(always)]
    pub(crate) fn live(&self) -> Option<LiveFence> {
        self.is_active().then(|| self.load_live()).flatten()
    }
    pub(crate) fn snap_at(&self, now: Instant) -> Option<LiveFence> {
        let snap = self.is_active().then(|| self.1.load_full())??;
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
    pub(crate) fn edit(&self, activate: bool, f: impl FnOnce(&mut RetiredWorkers)) {
        if !activate && self.0.load(Ordering::Acquire) & 3 == 0 {
            return;
        }
        let mut w = self.2.lock();
        w.dirty = false;
        f(&mut w);
        if !w.dirty && !(activate && !w.is_empty() && !self.is_active()) {
            return;
        }
        w.gen = w.gen.wrapping_add(4);
        let Some(newest) = w.fenced.values().copied().max() else {
            self.1.store(None);
            return self.0.store(w.gen & !3, Ordering::Release);
        };
        if !activate && !self.is_active() {
            return;
        }
        let next = (w.gen & !3) | 1;
        let sole = (w.fenced.len() == 1)
            .then(|| w.fenced.iter().next().map(|(&id, &at)| (id, at)))
            .flatten();
        let snap = FenceSnap(next, newest, Arc::clone(&w.fenced), sole);
        self.1.store(Some(Arc::new(snap)));
        self.0.store(next, Ordering::Release);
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
            let (now, guard) = (clock(), self.1.load());
            hook();
            let s = guard.as_ref()?;
            if now.saturating_duration_since(s.1) < RETIRED_WORKER_TTL {
                return Some(LiveFence(Arc::clone(s), now));
            }
            let (off, a, b) = (s.0.wrapping_add(1), Ordering::AcqRel, Ordering::Acquire);
            match self.0.compare_exchange(s.0, off, a, b) {
                Err(c) if c != off && c & 1 == 0 => return None,
                Err(c) if c != off => continue,
                _ => {
                    let prev = self.1.compare_and_swap(&guard, None);
                    if prev.as_deref().is_none_or(|p| p.0 == s.0) {
                        return None;
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct LiveFence(Arc<FenceSnap>, Instant);

impl LiveFence {
    #[inline(always)]
    pub(crate) fn contains(&self, id: WorkerId) -> bool {
        #[cfg(test)]
        tests::record_probe();
        if let Some((one, at)) = self.0 .3 {
            return id == one && self.1.saturating_duration_since(at) < RETIRED_WORKER_TTL;
        }
        let at = self.0 .2.get(&id);
        at.is_some_and(|&at| self.1.saturating_duration_since(at) < RETIRED_WORKER_TTL)
    }

    pub(crate) fn resolve_into(
        &self,
        places: &FxHashMap<WorkerId, u32>,
        rows: &[Candidate],
        hits: &mut [u32],
        count: &mut usize,
    ) -> bool {
        let cap = hits.len();
        let mut record = |id: WorkerId, at: Instant| -> bool {
            if self.1.saturating_duration_since(at) >= RETIRED_WORKER_TTL {
                return true;
            }
            let Some(&pos) = places.get(&id) else {
                return true;
            };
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
        if let Some((id, at)) = self.0 .3 {
            return record(id, at);
        }
        let map = &self.0 .2;
        if map.len() > cap && map.len() >= rows.len() {
            return false;
        }
        map.iter().all(|(&id, &at)| record(id, at))
    }
}

type PublishedSnapshots = Vec<(usize, FxHashSet<WorkerId>)>;

thread_local! {
    static AT: Cell<Option<Instant>> = const { Cell::new(None) };
    static SNAPSHOT: RefCell<Option<PublishedSnapshots>> = const { RefCell::new(None) };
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

pub(crate) struct SnapshotPublished(Option<PublishedSnapshots>);

impl Drop for SnapshotPublished {
    fn drop(&mut self) {
        SNAPSHOT.with(|s| *s.borrow_mut() = self.0.take());
    }
}

impl SnapshotPublished {
    pub(crate) fn enter(published: PublishedSnapshots) -> Self {
        Self(SNAPSHOT.with(|s| s.borrow_mut().replace(published)))
    }
    pub(crate) fn active_for(key: usize) -> bool {
        SNAPSHOT.with(|s| {
            s.borrow()
                .as_ref()
                .is_some_and(|v| v.iter().any(|(k, _)| *k == key))
        })
    }
    pub(crate) fn retired(key: usize, id: WorkerId) -> bool {
        SNAPSHOT.with(|s| {
            s.borrow()
                .as_ref()
                .and_then(|v| v.iter().find(|(k, _)| *k == key))
                .is_some_and(|(_, gone)| gone.contains(&id))
        })
    }
}

#[derive(Debug, Default)]
pub(crate) struct RetiredWorkers {
    retired: VecDeque<(WorkerId, Instant)>,
    fenced: Arc<FxHashMap<WorkerId, Instant>>,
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

    pub(crate) fn admit(&mut self, id: WorkerId) {
        if self.fenced.contains_key(&id) {
            Arc::make_mut(&mut self.fenced).remove(&id);
            self.dirty = true;
        }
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
        // Two callers can read their clocks in one order and get here in the other; inserting by
        // time keeps the list oldest first.
        let behind = self.retired.partition_point(|&(_, at)| at <= now);
        self.retired.insert(behind, (id, now));
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/retired_workers/tests.rs"]
pub(crate) mod tests;
