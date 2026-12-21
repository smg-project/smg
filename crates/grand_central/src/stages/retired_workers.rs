use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use arc_swap::{ArcSwapOption, Guard};
use rustc_hash::FxHashMap;

use crate::engine::view::WorkerId;

/// Must outlast the gap between a request's capture of the pool and its decision, and stay shorter
/// than a worker's re-registration, which may reuse the id.
pub const RETIRED_WORKER_TTL: Duration = Duration::from_secs(10);

#[derive(Debug)]
struct FenceSnap(u64, Instant, Box<[(WorkerId, Instant)]>);

/// Lock-free fence published on membership changes and read without taking the stage lock.
#[derive(Debug)]
pub struct RetiredFence(AtomicU64, ArcSwapOption<FenceSnap>);

impl RetiredFence {
    pub(crate) fn new() -> Self {
        Self(AtomicU64::new(0), ArcSwapOption::empty())
    }
    #[inline(always)]
    pub(crate) fn is_active(&self) -> bool {
        self.0.load(Ordering::Acquire) & 1 != 0
    }
    #[inline(always)]
    pub(crate) fn live(&self) -> Option<LiveFence> {
        self.is_active().then(|| self.load_live()).flatten()
    }
    pub(crate) fn has(&self, id: WorkerId) -> bool {
        self.live().is_some_and(|l| l.contains(id))
    }
    /// Callers must serialize publishes (for example under the stage write lock).
    pub(crate) fn publish(&self, fence: &mut RetiredWorkers, now: Instant) {
        fence.expire(now);
        let mut e: Vec<_> = fence.fenced.iter().map(|(&id, &at)| (id, at)).collect();
        let cur = self.0.load(Ordering::Relaxed);
        let Some(newest) = e.iter().map(|&(_, at)| at).max() else {
            self.0.store(cur.wrapping_add(1) & !1, Ordering::Release);
            return self.1.store(None);
        };
        e.sort_unstable_by_key(|&(id, _)| id);
        let next = cur.wrapping_add(2) | 1;
        self.1
            .store(Some(Arc::new(FenceSnap(next, newest, e.into()))));
        self.0.store(next, Ordering::Release);
    }
    #[cold]
    pub(crate) fn load_live(&self) -> Option<LiveFence> {
        let guard = self.1.load();
        let s = guard.as_deref()?;
        let now = Instant::now();
        if now.saturating_duration_since(s.1) >= RETIRED_WORKER_TTL {
            let (off, r) = (s.0.wrapping_add(1), Ordering::Relaxed);
            let _ = self.0.compare_exchange(s.0, off, Ordering::AcqRel, r);
            let _ = self.1.compare_and_swap(&guard, None);
            return None;
        }
        Some(LiveFence(guard, now))
    }
}

pub(crate) struct LiveFence(Guard<Option<Arc<FenceSnap>>>, Instant);

impl LiveFence {
    #[inline(always)]
    pub(crate) fn contains(&self, id: WorkerId) -> bool {
        self.0.as_deref().is_some_and(|snap| {
            let e = &*snap.2;
            let pos = if e.len() <= 8 {
                e.iter().position(|&(w, _)| w == id)
            } else {
                e.binary_search_by_key(&id, |&(w, _)| w).ok()
            };
            pos.is_some_and(|i| self.1.saturating_duration_since(e[i].1) < RETIRED_WORKER_TTL)
        })
    }
}

#[derive(Debug, Default)]
pub(crate) struct RetiredWorkers {
    retired: VecDeque<(WorkerId, Instant)>,
    fenced: FxHashMap<WorkerId, Instant>,
}

impl RetiredWorkers {
    pub(crate) fn is_empty(&self) -> bool {
        self.fenced.is_empty()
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
        let last = self.fenced.entry(id).or_insert(now);
        *last = (*last).max(now);
        // Two callers can read their clocks in one order and get here in the other; inserting by
        // time keeps the list oldest first.
        let behind = self.retired.partition_point(|&(_, at)| at <= now);
        self.retired.insert(behind, (id, now));
    }
}
