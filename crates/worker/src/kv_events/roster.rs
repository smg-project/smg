#[cfg(test)]
use std::sync::mpsc;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

#[cfg(test)]
use arc_swap::ArcSwap;
use rustc_hash::FxHashMap;
#[cfg(test)]
use tokio::sync::oneshot;

use super::slots::DeliveryGate;
use crate::identity::basic::Worker;

const DENSE_RANK_CAP: usize = 256;

#[cfg(test)]
type DeliverPause = (i32, oneshot::Sender<()>, mpsc::Receiver<()>);

#[derive(Default)]
pub(super) struct EngineRoster {
    by_rank: Vec<Option<usize>>,
    overflow: FxHashMap<usize, Vec<usize>>,
    unpinned: Vec<usize>,
    all: Vec<Arc<dyn Worker>>,
    /// Paired 1:1 with `all`: `gauges[i]` is `all[i]`'s enrollment availability gauge.
    gauges: Vec<Option<metrics::Gauge>>,
    gates: Vec<DeliveryGate>,
    /// Paired 1:1 with `all`: set when this task connects or delivers a load record to `all[i]`.
    connected: Vec<Arc<AtomicBool>>,
    /// Filed `Events` members no longer held by the registry, retained until purged.
    retained: Vec<Arc<dyn Worker>>,
    #[cfg(test)]
    before_deliver: parking_lot::Mutex<Option<DeliverPause>>,
}

impl EngineRoster {
    pub(super) fn from_entries<'a>(
        entries: impl IntoIterator<
            Item = (
                &'a Arc<dyn Worker>,
                Option<metrics::Gauge>,
                DeliveryGate,
                Arc<AtomicBool>,
            ),
        >,
    ) -> Self {
        let mut roster = Self::default();
        for (worker, gauge, gate, connected) in entries {
            let idx = roster.all.len();
            roster.all.push(Arc::clone(worker));
            roster.gauges.push(gauge);
            roster.gates.push(gate);
            roster.connected.push(connected);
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

    /// Empty delivery tables retaining current members plus `extra` through sink purge.
    pub(super) fn purge_retained(&self, extra: Option<Arc<dyn Worker>>) -> Self {
        let mut retained =
            Vec::with_capacity(self.all.len() + self.retained.len() + usize::from(extra.is_some()));
        retained.extend(self.all.iter().cloned());
        retained.extend(self.retained.iter().cloned());
        retained.extend(extra);
        Self::default().with_retained(retained)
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

    pub(super) fn visit_if_live(
        &self,
        worker: &Arc<dyn Worker>,
        mut visit: impl FnMut(&Arc<dyn Worker>),
    ) -> bool {
        let Some(idx) = self
            .all
            .iter()
            .position(|m| std::ptr::addr_eq(Arc::as_ptr(m), Arc::as_ptr(worker)))
        else {
            return false;
        };
        let live = self.gates[idx].read();
        if *live {
            visit(&self.all[idx]);
            return true;
        }
        false
    }

    /// The reader's connect turn, under `avail_lock`. Marks a membership behind a closed gate
    /// too: a same-URL replacement reads the replaced flag once it has published its roster.
    pub(super) fn mark_connected(&self) {
        for connected in &self.connected {
            mark_flag_connected(connected);
        }
    }

    /// Visit every worker subscribed to `dp_rank` in O(1) lookup time.
    /// Unpinned members receive every non-negative rank.
    pub(super) fn for_rank(&self, dp_rank: i32, mut visit: impl FnMut(&Arc<dyn Worker>)) -> bool {
        self.visit_rank(dp_rank, false, &mut visit)
    }

    /// Like [`Self::for_rank`], marking each live visited membership connected before `visit`.
    pub(super) fn for_rank_connected(
        &self,
        dp_rank: i32,
        mut visit: impl FnMut(&Arc<dyn Worker>),
    ) -> bool {
        self.visit_rank(dp_rank, true, &mut visit)
    }

    fn visit_rank(
        &self,
        dp_rank: i32,
        mark_connected: bool,
        visit: &mut impl FnMut(&Arc<dyn Worker>),
    ) -> bool {
        #[cfg(test)]
        if let Some((_, entered, release)) = self.take_deliver_pause(dp_rank) {
            let _ = entered.send(());
            let _ = release.recv();
        }
        let Ok(rank) = usize::try_from(dp_rank) else {
            return false;
        };
        let mut hit = false;
        let mut deliver = |idx: usize| {
            let live = self.gates[idx].read();
            if *live {
                if mark_connected {
                    mark_flag_connected(&self.connected[idx]);
                }
                visit(&self.all[idx]);
                hit = true;
            }
        };
        if let Some(&Some(idx)) = self.by_rank.get(rank) {
            deliver(idx);
        }
        if !self.overflow.is_empty() {
            if let Some(indices) = self.overflow.get(&rank) {
                for &idx in indices {
                    deliver(idx);
                }
            }
        }
        for &idx in &self.unpinned {
            deliver(idx);
        }
        hit
    }
}

#[inline]
fn mark_flag_connected(connected: &AtomicBool) {
    if !connected.load(Ordering::SeqCst) {
        connected.store(true, Ordering::SeqCst);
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
            Self::from_entries(workers.into_iter().map(|w| {
                (
                    w,
                    Some(Metrics::kv_events_unavailable_gauge(w.url())),
                    Arc::new(parking_lot::RwLock::new(true)),
                    Arc::new(super::AtomicBool::new(false)),
                )
            }))
        }

        pub(in crate::kv_events) fn pause_before_deliver(
            &self,
            dp_rank: i32,
            entered: super::oneshot::Sender<()>,
            release: super::mpsc::Receiver<()>,
        ) {
            *self.before_deliver.lock() = Some((dp_rank, entered, release));
        }

        pub(super) fn take_deliver_pause(&self, dp_rank: i32) -> Option<super::DeliverPause> {
            let mut slot = self.before_deliver.lock();
            slot.as_ref()
                .is_some_and(|(rank, _, _)| *rank == dp_rank)
                .then(|| slot.take())
                .flatten()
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

#[cfg(test)]
mod connected_guard_tests;
