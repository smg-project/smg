use std::sync::Arc;

#[cfg(test)]
use arc_swap::ArcSwap;
use rustc_hash::FxHashMap;

use crate::identity::basic::Worker;

const DENSE_RANK_CAP: usize = 256;

#[derive(Default)]
pub(super) struct EngineRoster {
    by_rank: Vec<Option<Arc<dyn Worker>>>,
    overflow: FxHashMap<usize, Vec<Arc<dyn Worker>>>,
    unpinned: Vec<Arc<dyn Worker>>,
    all: Vec<Arc<dyn Worker>>,
    /// Paired 1:1 with `all`: `gauges[i]` is `all[i]`'s enrollment availability gauge.
    gauges: Vec<Option<metrics::Gauge>>,
    /// Filed `Events` members no longer held by the registry, retained until purged.
    retained: Vec<Arc<dyn Worker>>,
}

impl EngineRoster {
    pub(super) fn from_entries<'a>(
        entries: impl IntoIterator<Item = (&'a Arc<dyn Worker>, Option<metrics::Gauge>)>,
    ) -> Self {
        let mut roster = Self::default();
        for (worker, gauge) in entries {
            roster.all.push(Arc::clone(worker));
            roster.gauges.push(gauge);
            match worker.dp_rank() {
                Some(rank) if rank < DENSE_RANK_CAP => {
                    if roster.by_rank.len() <= rank {
                        roster.by_rank.resize(rank + 1, None);
                    }
                    if roster.by_rank[rank].is_none() {
                        roster.by_rank[rank] = Some(Arc::clone(worker));
                    } else {
                        roster
                            .overflow
                            .entry(rank)
                            .or_default()
                            .push(Arc::clone(worker));
                    }
                }
                Some(rank) => {
                    roster
                        .overflow
                        .entry(rank)
                        .or_default()
                        .push(Arc::clone(worker));
                }
                None => roster.unpinned.push(Arc::clone(worker)),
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

    pub(super) fn members(
        &self,
    ) -> impl Iterator<Item = (&Arc<dyn Worker>, Option<&metrics::Gauge>)> {
        self.all.iter().zip(self.gauges.iter().map(Option::as_ref))
    }

    /// Visit every worker subscribed to `dp_rank` in O(1) lookup time.
    /// Unpinned members receive every non-negative rank.
    pub(super) fn for_rank(&self, dp_rank: i32, mut visit: impl FnMut(&Arc<dyn Worker>)) -> bool {
        let Ok(rank) = usize::try_from(dp_rank) else {
            return false;
        };
        let mut hit = false;
        if let Some(worker) = self.by_rank.get(rank).and_then(Option::as_ref) {
            visit(worker);
            hit = true;
        }
        if !self.overflow.is_empty() {
            if let Some(workers) = self.overflow.get(&rank) {
                for worker in workers {
                    visit(worker);
                    hit = true;
                }
            }
        }
        for worker in &self.unpinned {
            visit(worker);
            hit = true;
        }
        hit
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::EngineRoster;
    use crate::{
        identity::basic::{ConnectionMode, Worker},
        metrics::writers::Metrics,
        test_support::{no_health_check, BasicWorkerBuilder},
    };

    impl EngineRoster {
        pub(in crate::kv_events) fn from_workers<'a>(
            workers: impl IntoIterator<Item = &'a Arc<dyn Worker>>,
        ) -> Self {
            Self::from_entries(
                workers
                    .into_iter()
                    .map(|w| (w, Some(Metrics::kv_events_unavailable_gauge(w.url())))),
            )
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
