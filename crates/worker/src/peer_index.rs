//! O(1) worker-owned healthy-peer eligibility index for breaker-veto substitution.

use std::{
    collections::BTreeSet,
    mem, ptr,
    sync::{atomic::Ordering, Arc},
};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::time::Instant;

use crate::identity::basic::{BasicWorker, Worker};

const WIRE_MASK: u8 = 0b111;

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static PEER_BUCKET_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(any(test, feature = "test-util"))]
pub fn take_peer_bucket_probes() -> usize {
    PEER_BUCKET_PROBES.with(|p| p.replace(0))
}

/// Host row id, wire-mode bitmask (`0..8`), and optional gateway restriction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PeerEntry(pub u64, pub u8, pub Option<u64>);

type Query = (u8, Option<u64>, u64, Instant);
type Bucket = BTreeSet<(Option<Instant>, u64)>;

#[derive(Debug, Default)]
struct State {
    source: usize,
    slots: FxHashMap<u64, (usize, PeerEntry, bool, Option<Instant>)>,
    excluded: FxHashSet<u64>,
    buckets: FxHashMap<(Option<u64>, u8), Bucket>,
}

impl State {
    fn toggle(
        &mut self,
        PeerEntry(row, wires, from): PeerEntry,
        until: Option<Instant>,
        add: bool,
    ) {
        let key = (from, wires & WIRE_MASK);
        if add {
            self.buckets.entry(key).or_default().insert((until, row));
        } else if let Some(b) = self.buckets.get_mut(&key) {
            b.remove(&(until, row));
            if b.is_empty() {
                self.buckets.remove(&key);
            }
        }
    }

    fn set_excluded(&mut self, row: u64, new_until: Option<Instant>) {
        if let Some(&mut (_, entry, healthy, ref mut until)) = self.slots.get_mut(&row) {
            if *until != new_until {
                let old = mem::replace(until, new_until);
                if new_until.is_some() {
                    self.excluded.insert(row);
                } else {
                    self.excluded.remove(&row);
                }
                if healthy {
                    self.toggle(entry, old, false);
                    self.toggle(entry, new_until, true);
                }
            }
        }
    }

    fn pick(&self, (wires, gw, exclude, now): Query) -> Option<u64> {
        let need = wires & WIRE_MASK;
        for from in [None, gw] {
            for w in 0..8u8 {
                if (w & need) != need {
                    continue;
                }
                let Some(b) = self.buckets.get(&(from, w)) else {
                    continue;
                };
                #[cfg(any(test, feature = "test-util"))]
                PEER_BUCKET_PROBES.with(|p| p.set(p.get() + 1));
                for &(until, row) in b.iter().take(2) {
                    if until.is_some_and(|t| t > now) {
                        break;
                    }
                    if row != exclude {
                        return Some(row);
                    }
                }
            }
            if gw.is_none() {
                break;
            }
        }
        None
    }
}

/// O(1) healthy-peer eligibility index over [`BasicWorker`]s carrying [`PeerEntry`] keys.
#[derive(Debug, Default)]
pub struct PoolPeerIndex(Mutex<State>);

pub(crate) fn basic_peer_entry(worker: &dyn Worker) -> Option<(&BasicWorker, PeerEntry)> {
    let basic = worker.as_any().downcast_ref::<BasicWorker>()?;
    Some((basic, basic.peer_entry?))
}

impl PoolPeerIndex {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn from_workers(workers: &[Arc<dyn Worker>]) -> Option<Arc<Self>> {
        workers
            .iter()
            .any(|w| basic_peer_entry(w.as_ref()).is_some())
            .then(|| {
                let index = Self::new();
                workers.iter().for_each(|w| index.insert_worker(w));
                index
            })
    }

    pub fn is_empty(&self) -> bool {
        self.0.lock().slots.is_empty()
    }

    pub fn insert_worker(self: &Arc<Self>, worker: &Arc<dyn Worker>) {
        if let Some((b, entry)) = basic_peer_entry(worker.as_ref()) {
            if !b.superseded.load(Ordering::Acquire) {
                b.runtime.load().attach_peer_index(
                    self,
                    ptr::from_ref(b).addr(),
                    entry,
                    &b.superseded,
                );
            }
        }
    }

    pub(crate) fn insert_slot(&self, ptr: usize, mut entry: PeerEntry, healthy: bool) {
        entry.1 &= WIRE_MASK;
        let mut st = self.0.lock();
        if st.slots.get(&entry.0).is_some_and(|s| s.0 == ptr) {
            return;
        }
        let until = match st.slots.remove(&entry.0) {
            Some((_, old, was_h, until)) => {
                if was_h {
                    st.toggle(old, until, false);
                }
                until
            }
            None => {
                st.source = 0;
                None
            }
        };
        st.slots.insert(entry.0, (ptr, entry, healthy, until));
        if healthy {
            st.toggle(entry, until, true);
        }
    }

    pub(crate) fn remove_worker(&self, row: u64, ptr: usize) {
        let mut st = self.0.lock();
        if st.slots.get(&row).is_some_and(|s| s.0 == ptr) {
            if let Some((_, entry, healthy, until)) = st.slots.remove(&row) {
                if healthy {
                    st.toggle(entry, until, false);
                }
                st.excluded.remove(&row);
            }
        }
    }

    pub(crate) fn set_worker_healthy(&self, row: u64, ptr: usize, now_healthy: bool) {
        let mut st = self.0.lock();
        if let Some(&mut (p, entry, ref mut healthy, until)) = st.slots.get_mut(&row) {
            if p == ptr && *healthy != now_healthy {
                *healthy = now_healthy;
                st.toggle(entry, until, now_healthy);
            }
        }
    }

    pub fn set_excluded_until(&self, source: usize, row: u64, until: Option<Instant>) {
        let mut st = self.0.lock();
        if st.source == source {
            st.set_excluded(row, until);
        }
    }

    pub fn try_find_peer(&self, source: usize, q: Query) -> Option<Option<u64>> {
        let st = self.0.lock();
        (st.source == source).then(|| st.pick(q))
    }

    pub fn sync_and_find_peer(
        &self,
        source: usize,
        q: Query,
        active: impl Iterator<Item = (u64, Instant)>,
    ) -> Option<u64> {
        let mut st = self.0.lock();
        if st.source != source {
            for r in mem::take(&mut st.excluded) {
                st.set_excluded(r, None);
            }
            st.source = source;
            for (r, end) in active.filter(|&(_, end)| end > q.3) {
                st.set_excluded(r, Some(end));
            }
        }
        st.pick(q)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::{
        connection::engine::NoConnector,
        identity::builder::BasicWorkerBuilder,
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
    };

    fn peer_worker(url: &str, entry: PeerEntry, models: &[&str]) -> Arc<dyn Worker> {
        let cards: Vec<_> = models.iter().map(|m| ModelCard::new(*m)).collect();
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::<NoConnector>::new(url)
                .models(cards)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..HealthCheckConfig::default()
                })
                .peer_entry(entry)
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    }

    #[tokio::test(start_paused = true)]
    async fn pool_peer_index_tracks_health_wires_gateway_and_timed_exclusions_in_o1() {
        const N: usize = 256;
        let workers: Vec<Arc<dyn Worker>> = (0..N)
            .map(|i| {
                let wires = if i == 0 || i == N - 1 { 0b011 } else { 0b001 };
                let gw = if i == N - 1 { Some(42) } else { None };
                peer_worker(
                    &format!("http://w-{i}:8000"),
                    PeerEntry(i as u64 + 1, wires, gw),
                    &["m"],
                )
            })
            .collect();
        let index = PoolPeerIndex::from_workers(&workers).expect("index built");
        let now = Instant::now();

        // Only the last worker covers both wires for gateway 42; other gateways see none.
        let _ = take_peer_bucket_probes();
        assert_eq!(
            index.sync_and_find_peer(1, (0b011, Some(42), 1, now), std::iter::empty()),
            Some(N as u64)
        );
        assert!(take_peer_bucket_probes() <= 8);
        assert_eq!(
            index.try_find_peer(1, (0b011, Some(99), 1, now)),
            Some(None)
        );

        // Marking the last worker unhealthy removes it immediately; restoring brings it back.
        workers[N - 1].set_status(WorkerStatus::NotReady);
        assert_eq!(
            index.try_find_peer(1, (0b011, Some(42), 1, now)),
            Some(None)
        );
        workers[N - 1].set_status(WorkerStatus::Ready);
        assert_eq!(
            index.try_find_peer(1, (0b011, Some(42), 1, now)),
            Some(Some(N as u64))
        );

        // Timed exclusion hides the peer until expiry and discovers expiry in O(1).
        index.set_excluded_until(1, N as u64, Some(now + Duration::from_secs(30)));
        assert_eq!(
            index.try_find_peer(1, (0b011, Some(42), 1, now)),
            Some(None)
        );
        tokio::time::advance(Duration::from_secs(31)).await;
        let _ = take_peer_bucket_probes();
        assert_eq!(
            index.try_find_peer(1, (0b011, Some(42), 1, Instant::now())),
            Some(Some(N as u64))
        );
        assert!(take_peer_bucket_probes() <= 8);

        // Retiring the worker via abort_background_tasks removes it from the index.
        workers[N - 1].abort_background_tasks();
        assert_eq!(
            index.try_find_peer(1, (0b011, Some(42), 1, Instant::now())),
            Some(None)
        );
    }
}
