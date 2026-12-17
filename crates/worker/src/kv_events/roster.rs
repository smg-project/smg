//! Lock-free engine member roster for O(1) per-rank dispatch from one shared
//! engine subscription stream.

use std::{collections::hash_map::Entry, sync::Arc};

use arc_swap::ArcSwap;
use rustc_hash::FxHashMap;

use crate::identity::basic::Worker;

/// Dense array bound for O(1) rank indexing before overflowing to `sparse`.
const DENSE_RANK_CAP: usize = 256;

/// Immutable snapshot of an engine's currently subscribed workers.
#[derive(Default)]
pub(super) struct EngineRoster {
    by_rank: Vec<Option<Arc<dyn Worker>>>,
    sparse: FxHashMap<usize, Arc<dyn Worker>>,
    unpinned: Option<Arc<dyn Worker>>,
    extra: Vec<(Option<usize>, Arc<dyn Worker>)>,
    all: Vec<Arc<dyn Worker>>,
}

impl EngineRoster {
    pub(super) fn from_workers<'a>(workers: impl IntoIterator<Item = &'a Arc<dyn Worker>>) -> Self {
        let mut roster = Self::default();
        for worker in workers {
            roster.all.push(Arc::clone(worker));
            match worker.dp_rank() {
                Some(rank) if rank < DENSE_RANK_CAP => {
                    if roster.by_rank.len() <= rank {
                        roster.by_rank.resize(rank + 1, None);
                    }
                    if roster.by_rank[rank].is_none() {
                        roster.by_rank[rank] = Some(Arc::clone(worker));
                    } else {
                        roster.extra.push((Some(rank), Arc::clone(worker)));
                    }
                }
                Some(rank) => {
                    if let Entry::Vacant(entry) = roster.sparse.entry(rank) {
                        entry.insert(Arc::clone(worker));
                    } else {
                        roster.extra.push((Some(rank), Arc::clone(worker)));
                    }
                }
                None => {
                    if roster.unpinned.is_none() {
                        roster.unpinned = Some(Arc::clone(worker));
                    } else {
                        roster.extra.push((None, Arc::clone(worker)));
                    }
                }
            }
        }
        roster
    }

    pub(super) fn single_cell(worker: &Arc<dyn Worker>) -> Arc<ArcSwap<Self>> {
        Arc::new(ArcSwap::from_pointee(Self::from_workers(std::iter::once(
            worker,
        ))))
    }

    pub(super) fn all(&self) -> &[Arc<dyn Worker>] {
        &self.all
    }

    /// Rank pin for `subscribe_load_records_for`: pins only when this roster
    /// holds a single rank-pinned worker; multi-rank or unpinned rosters ask
    /// for all ranks (`None`).
    pub(super) fn single_dp_rank(&self) -> Option<usize> {
        match self.all.as_slice() {
            [only] => only.dp_rank(),
            _ => None,
        }
    }

    fn has_pinned(&self) -> bool {
        !self.by_rank.is_empty() || !self.sparse.is_empty()
    }

    /// Visit every subscribed worker that receives records for `dp_rank` in O(1).
    pub(super) fn for_rank(&self, dp_rank: i32, mut visit: impl FnMut(&Arc<dyn Worker>)) -> bool {
        let Ok(rank) = usize::try_from(dp_rank) else {
            return false;
        };
        let mut hit = false;
        if let Some(worker) = self
            .by_rank
            .get(rank)
            .and_then(Option::as_ref)
            .or_else(|| self.sparse.get(&rank))
        {
            visit(worker);
            hit = true;
        }
        let unpinned_takes = rank == 0 || !self.has_pinned();
        if unpinned_takes {
            if let Some(worker) = &self.unpinned {
                visit(worker);
                hit = true;
            }
        }
        if !self.extra.is_empty() {
            for (slot, worker) in &self.extra {
                if match slot {
                    Some(r) => *r == rank,
                    None => unpinned_takes,
                } {
                    visit(worker);
                    hit = true;
                }
            }
        }
        hit
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Weak};

    use arc_swap::ArcSwap;

    use super::EngineRoster;
    use crate::{
        common_proto::{EngineLoad, KvEventBatch},
        identity::basic::{ConnectionMode, StallReason, Worker},
        kv_events::{
            port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
            subscription::{PushedLoadSink, Role, Rounds, WorkerSubscription},
        },
        test_support::{
            no_health_check, BasicWorkerBuilder, LoadReaders, WorkerMonitor, WorkerRegistry,
        },
    };

    struct NoopSink;

    impl KvEventSink for NoopSink {
        type Batch = KvEventBatch;
        type Id = ();

        fn admit(&self, (): (), _: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
            BatchOutcome::Skipped
        }
        fn reconnected(&self, (): ()) {}
        fn resync(&self, (): (), _: Option<u16>, _: ResyncReason) {}
        fn cursor(&self, (): (), _: u16) -> Option<KvCursor> {
            None
        }
        fn removed(&self, (): ()) {}
        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
        fn set_block_size(&self, _: &str, _: u32) {}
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
    fn roster_routes_dense_sparse_negative_and_single_dp_rank() {
        let dense: Vec<Arc<dyn Worker>> =
            (0..4).map(|r| rank_worker("grpc://e:9000", r, 4)).collect();
        let single = EngineRoster::from_workers(std::iter::once(&dense[2]));
        assert_eq!(single.single_dp_rank(), Some(2));

        let unpinned: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("grpc://u:9000").build());
        let unpinned_roster = EngineRoster::from_workers(std::iter::once(&unpinned));
        assert_eq!(unpinned_roster.single_dp_rank(), None);
        let mut hits = Vec::new();
        assert!(unpinned_roster.for_rank(3, |w| hits.push(w.url().to_owned())));
        assert_eq!(hits, ["grpc://u:9000"]);

        let sparse_worker = rank_worker("grpc://e:9000", 300, 301);
        let mut mixed = dense.clone();
        mixed.push(Arc::clone(&sparse_worker));
        let roster = EngineRoster::from_workers(&mixed);
        assert_eq!(roster.single_dp_rank(), None);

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

    #[tokio::test]
    async fn forward_record_fans_out_pushed_loads_and_liveness_across_all_ranks() {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|rank| {
                let w = rank_worker("grpc://dp-fanout:9000", rank, 4);
                w.set_stall(Some(StallReason::Unreachable));
                registry.register(Arc::clone(&w)).expect("register rank");
                w
            })
            .collect();
        let roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&workers)));
        let sink = Arc::downgrade(&monitor);
        let sink: Weak<dyn PushedLoadSink> = sink;
        let sub = WorkerSubscription {
            worker: &workers[0],
            worker_url: workers[0].url(),
            roster,
            role: Role::<NoopSink>::Loads,
            model_id: "m",
            load_sink: Some(&sink),
            wake: None,
        };

        for rank in 0..4_i32 {
            let load = EngineLoad {
                running_requests: (rank as u32) + 10,
                load_only: true,
                ..Default::default()
            };
            let batch = KvEventBatch {
                sequence_number: 1,
                dp_rank: Some(rank),
                load: Some(load.clone()),
                ..Default::default()
            };
            Rounds::forward_record(&sub, &batch, &load);
        }

        monitor.flush_pushed_for_test();
        let snap = monitor.load_snapshot();
        for (rank, w) in workers.iter().enumerate() {
            assert!(
                w.stall_reason().is_none(),
                "rank {rank} stall cleared on contact"
            );
            let report = snap.get(w.url()).expect("pushed report for rank");
            assert_eq!(report.version, "pushed");
            assert!(report
                .loads
                .iter()
                .any(|l| { l.dp_rank == rank as i32 && l.num_running_reqs == (rank as i32) + 10 }));
        }
    }
}
