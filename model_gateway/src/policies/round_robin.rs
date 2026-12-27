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

use super::{get_healthy_worker_indices, LoadBalancingPolicy, SelectWorkerInfo};

const MAX_TRACKED_SETS: usize = 4096;

#[derive(Debug)]
struct Rotation {
    next: AtomicUsize,
    last_used: AtomicU64,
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
            rotation
                .last_used
                .fetch_max(self.tick.load(Ordering::Relaxed), Ordering::Relaxed);
            return rotation.next.fetch_add(1, Ordering::Relaxed);
        }
        let now = self.tick.fetch_add(1, Ordering::Relaxed) + 1;
        if self.counters.len() >= MAX_TRACKED_SETS {
            // Drop the iterator's shard guards before removal takes a shard write lock.
            let stale = self
                .counters
                .iter()
                .min_by_key(|entry| entry.last_used.load(Ordering::Relaxed))
                .map(|entry| *entry.key());
            if let Some(stale) = stale {
                self.counters.remove(&stale);
            }
        }
        // Only the inserter advances the shared start so races on one set don't skip starts.
        let rotation = self.counters.entry(key).or_insert_with(|| Rotation {
            next: AtomicUsize::new(self.next_start.fetch_add(1, Ordering::Relaxed)),
            last_used: AtomicU64::new(now),
        });
        rotation.last_used.fetch_max(now, Ordering::Relaxed);
        rotation.next.fetch_add(1, Ordering::Relaxed)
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

        let healthy_indices = get_healthy_worker_indices(workers, info);

        if healthy_indices.is_empty() {
            return None;
        }

        let count = self.advance(Self::set_key(workers, &healthy_indices));
        let selected_idx = count % healthy_indices.len();

        Some(healthy_indices[selected_idx])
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
