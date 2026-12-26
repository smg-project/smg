use std::{
    collections::VecDeque,
    sync::{
        atomic::{
            AtomicU64,
            Ordering::{AcqRel, Acquire, Relaxed, Release},
        },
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

#[derive(Debug, Default)]
pub(crate) struct RetiredWorkers {
    retired: VecDeque<(WorkerId, Instant)>,
    fenced: FxHashMap<WorkerId, Instant>,
    newest: Option<Instant>,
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

    pub(crate) fn has_live(&self, now: Instant) -> bool {
        self.newest
            .is_some_and(|at| now.saturating_duration_since(at) < RETIRED_WORKER_TTL)
    }

    pub(crate) fn admit(&mut self, id: WorkerId) {
        if self.fenced.remove(&id) == self.newest {
            self.newest = self.fenced.values().copied().max();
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
        if self.fenced.is_empty() {
            self.newest = None;
        }
    }

    pub(crate) fn retire(&mut self, id: WorkerId, now: Instant) {
        self.expire(now);
        let last = self.fenced.entry(id).or_insert(now);
        *last = (*last).max(now);
        self.newest = Some(self.newest.map_or(now, |at| at.max(now)));
        // Two callers can read their clocks in one order and get here in the other; inserting by
        // time keeps the list oldest first.
        let behind = self.retired.partition_point(|&(_, at)| at <= now);
        self.retired.insert(behind, (id, now));
    }
}

#[derive(Debug)]
pub(crate) struct ActiveFence(Instant, Box<[(WorkerId, Instant)]>);

impl ActiveFence {
    #[inline(always)]
    pub(crate) fn blocks(&self, id: WorkerId, now: Instant) -> bool {
        let s = &self.1;
        now < self.0
            && if s.len() <= 8 {
                s.iter().any(|&(w, u)| w == id && now < u)
            } else {
                s.binary_search_by_key(&id, |&(w, _)| w)
                    .is_ok_and(|i| now < s[i].1)
            }
    }
}

/// Lock-free retirement fence shared between a scorer and its profile's `StagePlan`.
#[doc(hidden)]
#[derive(Debug)]
pub struct Fence(AtomicU64, ArcSwapOption<ActiveFence>, &'static str);

#[doc(hidden)]
pub type FenceFlag = Arc<Fence>;

impl Fence {
    pub(crate) fn new(name: &'static str) -> Self {
        Self(
            u64::from(name.is_empty()).into(),
            ArcSwapOption::empty(),
            name,
        )
    }
    #[inline(always)]
    pub(crate) const fn name(&self) -> &'static str {
        self.2
    }
    #[inline(always)]
    pub(crate) fn is_flagged(&self) -> bool {
        self.0.load(Acquire) & 1 != 0
    }
    #[cold]
    #[inline(never)]
    pub(crate) fn has_live_cold(&self) -> bool {
        self.load_live(Instant::now()).is_some()
    }
    pub(crate) fn publish(&self, retired: &RetiredWorkers, now: Instant) {
        let ttl = RETIRED_WORKER_TTL;
        let active = retired.has_live(now).then(|| {
            let f = &retired.fenced;
            let mut v: Vec<_> = f.iter().map(|(&id, &t)| (id, t + ttl)).collect();
            v.sort_unstable_by_key(|&(id, _)| id);
            Arc::new(ActiveFence(retired.newest.unwrap_or(now) + ttl, v.into()))
        });
        let odd = u64::from(active.is_some());
        self.1.store(active);
        let next = (self.0.load(Relaxed) & !1).wrapping_add(2) | odd;
        self.0.store(next, Release);
    }
    pub(crate) fn load_live(&self, now: Instant) -> Option<Guard<Option<Arc<ActiveFence>>>> {
        let s = self.0.load(Acquire);
        let g = (s & 1 != 0).then(|| self.1.load())?;
        if g.as_deref().is_some_and(|f| now < f.0) {
            return Some(g);
        }
        if self.0.compare_exchange(s, s & !1, AcqRel, Relaxed).is_ok() {
            let _ = self.1.compare_and_swap(&g, None);
        }
        None
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/retired_workers/tests.rs"]
mod tests;
