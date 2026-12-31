use std::{
    hash::Hasher,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
};

use dashmap::DashMap;
use rustc_hash::FxHasher;
use smg_worker::identity::basic::Worker;

use super::{is_pre_admitted, LoadBalancingPolicy, SelectWorkerInfo};

const MAX_TRACKED_SETS: usize = 4096;
const INLINE_ADMITTED_CAP: usize = 1024;

#[derive(Debug)]
struct Rotation {
    next: AtomicUsize,
    last_used: AtomicU64,
}

impl Rotation {
    fn new(start: usize, now: u64) -> Self {
        Self {
            next: AtomicUsize::new(start),
            last_used: AtomicU64::new(now),
        }
    }

    fn touch(&self, tick: u64) -> bool {
        if self.last_used.load(Ordering::Relaxed) < tick {
            self.last_used.fetch_max(tick, Ordering::Relaxed);
            return true;
        }
        false
    }

    fn next_at(&self, tick: u64) -> usize {
        self.touch(tick);
        self.next.fetch_add(1, Ordering::Relaxed)
    }

    fn last_used(&self) -> u64 {
        self.last_used.load(Ordering::Relaxed)
    }
}

/// A whole named list rotates by row; unnamed or narrowed lists rotate in caller order and need
/// stable order and worker handles, since a new handle changes the set even at the same URL.
#[derive(Debug, Default)]
pub struct RoundRobinPolicy {
    counters: DashMap<u64, Rotation>,
    next_start: AtomicUsize,
    tick: AtomicU64,
}

impl RoundRobinPolicy {
    pub fn new() -> Self {
        Self {
            counters: DashMap::new(),
            next_start: AtomicUsize::new(0),
            tick: AtomicU64::new(0),
        }
    }

    #[cfg(test)]
    fn set_key(workers: &[Arc<dyn Worker>], healthy: &[usize]) -> u64 {
        let mut hasher = FxHasher::default();
        for &i in healthy {
            hasher.write_usize(Arc::as_ptr(&workers[i]).addr());
        }
        hasher.finish()
    }

    /// A snapshot list is immutable, so its address identifies its members in order; reusing a
    /// freed worker or list address is harmless.
    fn list_key(list: &Arc<[Arc<dyn Worker>]>) -> u64 {
        let mut hasher = FxHasher::default();
        hasher.write_usize(Arc::as_ptr(list).addr());
        hasher.finish()
    }

    /// Age counts in misses to avoid a shared counter write on hits. `last_used` must never move
    /// backwards when selections finish out of order.
    fn advance(&self, key: u64) -> usize {
        if let Some(rotation) = self.counters.get(&key) {
            return rotation.next_at(self.tick.load(Ordering::Relaxed));
        }
        let now = self.tick.fetch_add(1, Ordering::Relaxed) + 1;
        if self.counters.len() >= MAX_TRACKED_SETS {
            // Drop the iterator's shard guards before removal takes a shard write lock.
            let stale = self
                .counters
                .iter()
                .min_by_key(|entry| entry.last_used())
                .map(|entry| *entry.key());
            if let Some(stale) = stale {
                self.counters.remove(&stale);
            }
        }
        // Only the inserter advances the shared start so races on one set don't skip starts.
        let rotation = self
            .counters
            .entry(key)
            .or_insert_with(|| Rotation::new(self.next_start.fetch_add(1, Ordering::Relaxed), now));
        rotation.next_at(now)
    }

    fn select_admitted(
        &self,
        workers: &[Arc<dyn Worker>],
        info: &SelectWorkerInfo,
    ) -> Option<usize> {
        if workers.is_empty() {
            return None;
        }
        let mut hasher = FxHasher::default();
        if is_pre_admitted() {
            for worker in workers {
                hasher.write_usize(Arc::as_ptr(worker).addr());
            }
            return Some(self.advance(hasher.finish()) % workers.len());
        }
        let mut iter = workers.iter().enumerate();
        while let Some((idx, worker)) = iter.next() {
            if info.admits(worker.routing_state()) {
                hasher.write_usize(Arc::as_ptr(worker).addr());
            } else {
                return self.select_admitted_after_refusal(workers.len(), info, idx, iter, hasher);
            }
        }
        Some(self.advance(hasher.finish()) % workers.len())
    }

    fn select_admitted_after_refusal<'a>(
        &self,
        total: usize,
        info: &SelectWorkerInfo,
        first_refused: usize,
        rest: impl Iterator<Item = (usize, &'a Arc<dyn Worker>)>,
        mut hasher: FxHasher,
    ) -> Option<usize> {
        if total <= INLINE_ADMITTED_CAP {
            let mut inline = [0u16; INLINE_ADMITTED_CAP];
            for (slot, entry) in inline[..first_refused].iter_mut().enumerate() {
                *entry = slot as u16;
            }
            let mut admitted = first_refused;
            for (idx, worker) in rest {
                if info.admits(worker.routing_state()) {
                    hasher.write_usize(Arc::as_ptr(worker).addr());
                    inline[admitted] = idx as u16;
                    admitted += 1;
                }
            }
            if admitted == 0 {
                return None;
            }
            let selected = self.advance(hasher.finish()) % admitted;
            return Some(usize::from(inline[selected]));
        }
        let mut kept: Vec<usize> = (0..first_refused).collect();
        for (idx, worker) in rest {
            if info.admits(worker.routing_state()) {
                hasher.write_usize(Arc::as_ptr(worker).addr());
                kept.push(idx);
            }
        }
        if kept.is_empty() {
            return None;
        }
        let selected = self.advance(hasher.finish()) % kept.len();
        Some(kept[selected])
    }
}

impl LoadBalancingPolicy for RoundRobinPolicy {
    fn select_worker(&self, workers: &[Arc<dyn Worker>], info: &SelectWorkerInfo) -> Option<usize> {
        if let Some(named) = info.named.filter(|named| named.positions.is_none()) {
            debug_assert!(
                std::ptr::eq(&named.list[..], workers),
                "a list named whole is the slice handed"
            );
            if !workers.is_empty() {
                let row = self.advance(Self::list_key(named.list)) % workers.len();
                if info.admits(workers[row].routing_state()) {
                    return Some(row);
                }
            }
        }

        self.select_admitted(workers, info)
    }

    fn hears_request_complete(&self) -> bool {
        false
    }

    fn name(&self) -> &'static str {
        "round_robin"
    }

    fn reset(&self) {
        self.counters.clear();
        self.next_start.store(0, Ordering::Relaxed);
        self.tick.store(0, Ordering::Relaxed);
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/round_robin/tests.rs"]
mod tests;
