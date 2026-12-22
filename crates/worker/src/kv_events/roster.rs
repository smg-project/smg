use std::sync::Arc;

#[cfg(test)]
use arc_swap::ArcSwap;
use rustc_hash::FxHashMap;
use tokio::sync::watch;

use crate::identity::basic::Worker;

const DENSE_RANK_CAP: usize = 256;

#[derive(Default)]
struct GateState {
    active: usize,
    closed: bool,
    drained: Option<watch::Sender<()>>,
}

/// Fences in-flight load deliveries for one slot member across leave/stop/replace.
#[derive(Default)]
pub(super) struct DeliveryGate {
    state: parking_lot::Mutex<GateState>,
}

pub(super) struct DeliveryGuard<'a>(&'a DeliveryGate);

impl Drop for DeliveryGuard<'_> {
    fn drop(&mut self) {
        let mut s = self.0.state.lock();
        s.active -= 1;
        if s.closed && s.active == 0 {
            s.drained.take();
        }
    }
}

impl DeliveryGate {
    pub(super) fn enter(&self) -> Option<DeliveryGuard<'_>> {
        let mut s = self.state.lock();
        if s.closed {
            return None;
        }
        s.active += 1;
        Some(DeliveryGuard(self))
    }

    pub(super) fn close(&self) -> Option<watch::Receiver<()>> {
        let mut s = self.state.lock();
        s.closed = true;
        if s.active == 0 {
            s.drained.take();
            return None;
        }
        Some(
            s.drained
                .get_or_insert_with(|| watch::channel(()).0)
                .subscribe(),
        )
    }
}

#[derive(Default)]
pub(super) struct EngineRoster {
    by_rank: Vec<Option<usize>>,
    overflow: FxHashMap<usize, Vec<usize>>,
    unpinned: Vec<usize>,
    all: Vec<Arc<dyn Worker>>,
    /// Paired 1:1 with `all`: `gauges[i]` is `all[i]`'s enrollment availability gauge.
    gauges: Vec<Option<metrics::Gauge>>,
    /// Paired 1:1 with `all`: `gates[i]` fences in-flight load delivery for `all[i]`.
    gates: Vec<Arc<DeliveryGate>>,
    /// Filed `Events` members no longer held by the registry, retained until purged.
    retained: Vec<Arc<dyn Worker>>,
}

pub(super) type RosterEntry<'a> = (
    &'a Arc<dyn Worker>,
    Option<metrics::Gauge>,
    Arc<DeliveryGate>,
);

impl EngineRoster {
    pub(super) fn from_entries<'a>(entries: impl IntoIterator<Item = RosterEntry<'a>>) -> Self {
        let mut roster = Self::default();
        for (worker, gauge, gate) in entries {
            let idx = roster.all.len();
            roster.all.push(Arc::clone(worker));
            roster.gauges.push(gauge);
            roster.gates.push(gate);
            match worker.dp_rank() {
                Some(rank) if rank < DENSE_RANK_CAP => {
                    if roster.by_rank.len() <= rank {
                        roster.by_rank.resize(rank + 1, None);
                    }
                    if roster.by_rank[rank].is_none() {
                        roster.by_rank[rank] = Some(idx);
                    } else {
                        roster.overflow.entry(rank).or_default().push(idx);
                    }
                }
                Some(rank) => {
                    roster.overflow.entry(rank).or_default().push(idx);
                }
                None => roster.unpinned.push(idx),
            }
        }
        roster
    }

    pub(super) fn with_retained(mut self, retained: Vec<Arc<dyn Worker>>) -> Self {
        self.retained = retained;
        self
    }

    #[cfg(test)]
    pub(super) fn single_cell(worker: &Arc<dyn Worker>) -> Arc<ArcSwap<Self>> {
        Arc::new(ArcSwap::from_pointee(Self::from_workers(std::iter::once(
            worker,
        ))))
    }

    pub(super) fn all(&self) -> &[Arc<dyn Worker>] {
        &self.all
    }

    pub(super) fn contains_url(&self, url: &str) -> bool {
        self.all.iter().any(|w| w.url() == url)
    }

    pub(super) fn contains_gate(&self, gate: &Arc<DeliveryGate>) -> bool {
        self.gates.iter().any(|g| Arc::ptr_eq(g, gate))
    }

    pub(super) fn gates(&self) -> impl Iterator<Item = (&Arc<dyn Worker>, &Arc<DeliveryGate>)> {
        self.all.iter().zip(self.gates.iter())
    }

    pub(super) fn members(
        &self,
    ) -> impl Iterator<Item = (&Arc<dyn Worker>, Option<&metrics::Gauge>)> {
        self.all.iter().zip(self.gauges.iter().map(Option::as_ref))
    }

    /// Visit every worker subscribed to `dp_rank` in O(1) lookup time.
    /// Unpinned members receive every non-negative rank.
    pub(super) fn for_rank(&self, dp_rank: i32, mut visit: impl FnMut(&Arc<dyn Worker>)) -> bool {
        self.for_rank_with_gate(dp_rank, |worker, _| visit(worker))
    }

    pub(super) fn for_rank_with_gate(
        &self,
        dp_rank: i32,
        mut visit: impl FnMut(&Arc<dyn Worker>, &DeliveryGate),
    ) -> bool {
        let Ok(rank) = usize::try_from(dp_rank) else {
            return false;
        };
        let mut hit = false;
        if let Some(idx) = self.by_rank.get(rank).copied().flatten() {
            visit(&self.all[idx], &self.gates[idx]);
            hit = true;
        }
        if !self.overflow.is_empty() {
            if let Some(indices) = self.overflow.get(&rank) {
                for &idx in indices {
                    visit(&self.all[idx], &self.gates[idx]);
                    hit = true;
                }
            }
        }
        for &idx in &self.unpinned {
            visit(&self.all[idx], &self.gates[idx]);
            hit = true;
        }
        hit
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{DeliveryGate, EngineRoster};
    use crate::{
        identity::basic::{ConnectionMode, Worker},
        metrics::writers::Metrics,
        test_support::{no_health_check, BasicWorkerBuilder},
    };

    impl EngineRoster {
        pub(in crate::kv_events) fn from_workers<'a>(
            workers: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
        ) -> Self {
            Self::from_entries(workers.into_iter().map(|w| {
                (
                    w,
                    Some(Metrics::kv_events_unavailable_gauge(w.url())),
                    Arc::new(DeliveryGate::default()),
                )
            }))
        }
    }

    fn rank_worker(base: &str, rank: usize, size: usize) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(base)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .dp_config(rank, size)
                .build(),
        )
    }

    #[test]
    fn roster_routes_dense_sparse_and_negative_ranks() {
        let dense: Vec<Arc<dyn Worker>> =
            (0..4).map(|r| rank_worker("grpc://e:9000", r, 4)).collect();

        let unpinned: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://u:9000").build());
        let unpinned_roster = EngineRoster::from_workers(std::iter::once(&unpinned));
        let mut hits = Vec::new();
        assert!(unpinned_roster.for_rank(3, |w| hits.push(w.url().to_owned())));
        assert_eq!(hits, ["grpc://u:9000"]);

        let sparse_worker = rank_worker("grpc://e:9000", 300, 301);
        let mut mixed = dense.clone();
        mixed.push(Arc::clone(&sparse_worker));
        let roster = EngineRoster::from_workers(&mixed);

        for (rank, expected) in dense.iter().enumerate() {
            let mut seen = Vec::new();
            assert!(roster.for_rank(rank as i32, |w| seen.push(w.url().to_owned())));
            assert_eq!(seen, [expected.url()]);
        }
        let mut sparse_seen = Vec::new();
        assert!(roster.for_rank(300, |w| sparse_seen.push(w.url().to_owned())));
        assert_eq!(sparse_seen, [sparse_worker.url()]);
        assert!(!roster.for_rank(-1, |_| {}));
        assert!(!roster.for_rank(99, |_| {}));
    }

    #[test]
    fn roster_routes_mixed_unpinned_and_duplicate_ranks() {
        let rank0 = rank_worker("grpc://e:9000", 0, 4);
        let rank1_a = rank_worker("grpc://e:9000", 1, 4);
        let rank1_b = rank_worker("grpc://e:9000", 1, 4);
        let rank2 = rank_worker("grpc://e:9000", 2, 4);
        let sparse_a = rank_worker("grpc://e:9000", 300, 301);
        let sparse_b = rank_worker("grpc://e:9000", 300, 301);
        let unpinned_a: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::new("grpc://e:9000").build());
        let unpinned_b: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::new("grpc://e:9000").build());

        let roster = EngineRoster::from_workers(&[
            Arc::clone(&rank0),
            Arc::clone(&rank1_a),
            Arc::clone(&rank1_b),
            Arc::clone(&rank2),
            Arc::clone(&sparse_a),
            Arc::clone(&sparse_b),
            Arc::clone(&unpinned_a),
            Arc::clone(&unpinned_b),
        ]);
        let ptrs_for = |rank: i32| {
            let mut seen = Vec::new();
            roster.for_rank(rank, |w| seen.push(Arc::as_ptr(w).addr()));
            seen
        };

        assert_eq!(
            ptrs_for(0),
            [
                Arc::as_ptr(&rank0).addr(),
                Arc::as_ptr(&unpinned_a).addr(),
                Arc::as_ptr(&unpinned_b).addr(),
            ]
        );
        assert_eq!(
            ptrs_for(1),
            [
                Arc::as_ptr(&rank1_a).addr(),
                Arc::as_ptr(&rank1_b).addr(),
                Arc::as_ptr(&unpinned_a).addr(),
                Arc::as_ptr(&unpinned_b).addr(),
            ]
        );
        assert_eq!(
            ptrs_for(2),
            [
                Arc::as_ptr(&rank2).addr(),
                Arc::as_ptr(&unpinned_a).addr(),
                Arc::as_ptr(&unpinned_b).addr(),
            ]
        );
        assert_eq!(
            ptrs_for(300),
            [
                Arc::as_ptr(&sparse_a).addr(),
                Arc::as_ptr(&sparse_b).addr(),
                Arc::as_ptr(&unpinned_a).addr(),
                Arc::as_ptr(&unpinned_b).addr(),
            ]
        );
        assert_eq!(
            ptrs_for(99),
            [
                Arc::as_ptr(&unpinned_a).addr(),
                Arc::as_ptr(&unpinned_b).addr(),
            ]
        );
        assert!(!roster.for_rank(-1, |_| {}));
        assert_eq!(roster.overflow.get(&1).map(Vec::len), Some(1));
        assert!(!roster.overflow.contains_key(&2));
        assert_eq!(roster.overflow.get(&300).map(Vec::len), Some(2));
        assert_eq!(roster.unpinned.len(), 2);
    }
}
