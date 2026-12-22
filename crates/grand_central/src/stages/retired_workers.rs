use std::{
    cell::RefCell,
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{engine::view::WorkerId, tracking::lease::Membership};

/// Must outlast the gap between a request's capture of the pool and its decision, and stay shorter
/// than a worker's re-registration, which may reuse the id.
pub const RETIRED_WORKER_TTL: Duration = Duration::from_secs(10);

#[derive(Clone, Debug, Default)]
pub(crate) struct RetiredWorkers {
    retired: VecDeque<(WorkerId, Instant)>,
    fenced: FxHashMap<WorkerId, Instant>,
}

impl RetiredWorkers {
    pub(crate) fn is_empty(&self) -> bool {
        self.fenced.is_empty()
    }

    pub(crate) fn has_live(&self, now: Instant) -> bool {
        matches!(self.retired.back(), Some(&(id, _)) if self.is_retired(id, now))
    }

    pub(crate) fn drop_active(rows: &mut Vec<(WorkerId, u32)>, now: Instant) {
        ACTIVE_FENCE.with(|s| {
            if let Some(f) = s.borrow().as_ref().filter(|_| !rows.is_empty()) {
                f.read_live(now, |f| rows.retain(|&(id, _)| !f.is_retired(id, now)));
            }
        });
    }

    /// Whether `id` holds a fence the last [`RetiredWorkers::expire`] left standing.
    pub(crate) fn holds(&self, id: WorkerId) -> bool {
        self.fenced.contains_key(&id)
    }

    pub(crate) fn is_retired(&self, id: WorkerId, now: Instant) -> bool {
        self.fenced
            .get(&id)
            .is_some_and(|&at| now.saturating_duration_since(at) < RETIRED_WORKER_TTL)
    }

    pub(crate) fn admit(&mut self, id: WorkerId) {
        self.fenced.remove(&id);
        while self
            .retired
            .back()
            .is_some_and(|e| self.fenced.get(&e.0) != Some(&e.1))
        {
            self.retired.pop_back();
        }
    }

    pub(crate) fn expire(&mut self, now: Instant) {
        while let Some(&(old, at)) = self.retired.front() {
            if now.saturating_duration_since(at) < RETIRED_WORKER_TTL {
                break;
            }
            self.retired.pop_front();
            if self.fenced.get(&old) == Some(&at) {
                self.fenced.remove(&old);
            }
        }
    }

    pub(crate) fn retire(&mut self, id: WorkerId, now: Instant) {
        self.expire(now);
        if self.fenced.get(&id) == Some(&now) {
            return;
        }
        let last = self.fenced.entry(id).or_insert(now);
        *last = (*last).max(now);
        // Two callers can read their clocks in one order and get here in the other; inserting by
        // time keeps the list oldest first.
        let behind = self.retired.partition_point(|&(_, at)| at <= now);
        self.retired.insert(behind, (id, now));
    }
}

/// Single O(W) membership-driven retirement fence shared across an engine's profiles.
#[derive(Debug, Default)]
pub(crate) struct RetirementFence {
    fenced: AtomicBool,
    state: RwLock<(FxHashSet<WorkerId>, RetiredWorkers)>,
}

impl RetirementFence {
    #[inline]
    pub(crate) fn is_fenced(&self) -> bool {
        self.fenced.load(Ordering::Acquire)
    }

    pub(crate) fn apply(&self, change: &Membership<'_>, now: Instant) {
        let (known, fence) = &mut *self.state.write();
        let (retire, admit): (&[WorkerId], &[WorkerId]) = match *change {
            Membership::Added(id) => (&[], &[id]),
            Membership::Removed(id) => (&[id], &[]),
            Membership::Replaced { old, new } => (&[old], &[new]),
            Membership::Snapshot(ids) => {
                let keep: FxHashSet<_> = ids.iter().copied().collect();
                for &id in &*known {
                    if !keep.contains(&id) {
                        fence.retire(id, now);
                    }
                }
                *known = keep;
                (&[], if fence.is_empty() { &[] } else { ids })
            }
            _ => return,
        };
        for &id in retire {
            known.remove(&id);
            fence.retire(id, now);
        }
        for &id in admit {
            known.insert(id);
            fence.admit(id);
        }
        fence.expire(now);
        self.fenced.store(fence.has_live(now), Ordering::Release);
    }

    fn read_live<R>(&self, now: Instant, read: impl FnOnce(&RetiredWorkers) -> R) -> Option<R> {
        let guard = self.state.read();
        if guard.1.has_live(now) {
            return Some(read(&guard.1));
        }
        self.fenced.store(false, Ordering::Release);
        None
    }

    #[cold]
    pub(crate) fn is_retired(&self, id: WorkerId, now: Instant) -> bool {
        self.is_fenced() && self.read_live(now, |f| f.is_retired(id, now)) == Some(true)
    }

    pub(crate) fn succeed(&self, standing: &Self) {
        if !std::ptr::eq(self, standing) {
            let copy = standing.state.read().clone();
            let live = copy.1.has_live(Instant::now());
            *self.state.write() = copy;
            self.fenced.store(live, Ordering::Release);
        }
    }

    #[cold]
    pub(crate) fn enter(self: &Arc<Self>) -> FenceGuard {
        FenceGuard(ACTIVE_FENCE.with(|s| s.borrow_mut().replace(Arc::clone(self))))
    }
}

thread_local! {
    static ACTIVE_FENCE: RefCell<Option<Arc<RetirementFence>>> = const { RefCell::new(None) };
}

pub(crate) struct FenceGuard(Option<Arc<RetirementFence>>);

impl Drop for FenceGuard {
    fn drop(&mut self) {
        let _ = ACTIVE_FENCE.try_with(|s| *s.borrow_mut() = self.0.take());
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/retired_workers/tests.rs"]
pub(crate) mod tests;
