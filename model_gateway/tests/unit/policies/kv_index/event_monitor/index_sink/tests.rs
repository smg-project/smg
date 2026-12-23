use std::time::Duration;

use openai_protocol::worker::ConnectionMode;
use smg_grpc_client::common_proto::{KvBlock, KvBlocksStored, KvCacheEvent, KvSnapshotChunk};
use smg_worker::{
    identity::basic::Worker,
    kv_events::{batch_facts, batch_rank, KvEventCollector, SubscriptionKind},
};

use super::{super::IndexHost, *};
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

mod capacity_resync;
mod connection_reset;
mod memory_reclaim;
mod partitions;
mod stream_recovery;

fn test_worker(url: &str) -> Arc<dyn Worker> {
    Arc::new(BasicWorkerBuilder::new(url).build())
}

impl IndexSink {
    pub(in crate::policies::kv_index::event_monitor) fn open(
        self: &Arc<Self>,
        index: Arc<KvIndex>,
        model_id: &str,
        worker_url: &str,
        rank: Option<usize>,
        pending: Option<PendingEngine>,
    ) -> Result<OpenRow, WorkerIdExhausted> {
        self.open_with_worker(
            index,
            model_id,
            worker_url,
            rank,
            test_worker(worker_url),
            pending,
        )
    }

    pub(in crate::policies::kv_index::event_monitor) fn enroll_member_checked(
        &self,
        engine_key: &str,
        worker_url: &str,
        rank: Option<usize>,
    ) -> MemberEnroll {
        self.enroll_member_with_worker(engine_key, worker_url, rank, test_worker(worker_url))
    }
}

fn stored(sequence: u64, first_token: u32, rank: Option<i32>) -> KvEventBatch {
    KvEventBatch {
        sequence_number: sequence,
        dp_rank: rank,
        events: vec![KvCacheEvent {
            event_id: sequence,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash: i64::from(first_token),
                    token_ids: (first_token..first_token + 16).collect(),
                    block_size: 16,
                    ..Default::default()
                }],
                ..Default::default()
            })),
        }],
        ..Default::default()
    }
}

fn opened(rank: Option<usize>) -> (Arc<KvIndex>, Arc<IndexSink>, OpenRow, RowId) {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let row = sink
        .open(Arc::clone(&index), "m", "grpc://w1:9000", rank, None)
        .expect("the index interns the worker");
    let id = row.id;
    (index, sink, row, id)
}

fn admit(sink: &IndexSink, id: RowId, batch: &KvEventBatch) -> BatchOutcome {
    let rank = batch_rank(batch).expect("the case's rank is a rank");
    sink.admit(id, rank, batch_facts(batch), batch)
}

fn applied(sink: &IndexSink, id: RowId, rank: u16) -> Option<u64> {
    sink.cursor(id, rank).map(|cursor| cursor.applied)
}

#[test]
fn a_removed_worker_leaves_no_cursor_and_starts_from_nothing_when_added_again() {
    let (index, sink, _row, id) = opened(None);
    assert_eq!(
        admit(&sink, id, &stored(7, 1_000, None)),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, id, &stored(8, 2_000, None)),
        BatchOutcome::Applied
    );
    assert_eq!(applied(&sink, id, 0), Some(8));
    assert_ne!(index.current_size(), 0);

    sink.removed(id);
    assert_eq!(sink.cursor(id, 0), None, "no cursor is left under the id");
    assert_eq!(sink.rows.len(), 0);
    assert_eq!(index.current_size(), 0, "its blocks left the index");
    assert_eq!(
        admit(&sink, id, &stored(9, 3_000, None)),
        BatchOutcome::Skipped
    );
    sink.reconnected(id);
    sink.resync(id, None, ResyncReason::DataLoss);
    assert_eq!(index.current_size(), 0);

    let again = sink
        .open(Arc::clone(&index), "m", "grpc://w1:9000", None, None)
        .expect("the index interns the worker again");
    let next = again.id;
    assert_ne!(next, id);
    assert_eq!(sink.cursor(next, 0), None, "the new row has heard no rank");
    // Sequence 3 is below the old cursor: a row that had kept it would
    // drop the batch as a duplicate.
    assert_eq!(
        admit(&sink, next, &stored(3, 4_000, None)),
        BatchOutcome::Applied
    );
    assert_eq!(applied(&sink, next, 0), Some(3));
}

#[test]
fn the_cursor_stands_across_a_reconnect_and_starts_over_at_a_resync() {
    let (index, sink, _row, id) = opened(None);
    assert_eq!(
        admit(&sink, id, &stored(7, 1_000, None)),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, id, &stored(8, 2_000, None)),
        BatchOutcome::Applied
    );
    sink.reconnected(id);
    assert_eq!(applied(&sink, id, 0), Some(8));

    assert_eq!(
        admit(&sink, id, &stored(11, 3_000, None)),
        BatchOutcome::Gap {
            expected: 9,
            received: 11
        }
    );
    assert_eq!(
        sink.cursor(id, 0),
        Some(KvCursor {
            applied: 8,
            replay_pending: true,
            degraded: false
        })
    );

    sink.resync(id, None, ResyncReason::OutOfRange);
    assert_eq!(sink.cursor(id, 0), Some(KvCursor::default()));
    assert_eq!(index.current_size(), 0);
}

#[test]
fn a_resync_checks_its_rank_and_an_abandoned_snapshot_keeps_its_blocks() {
    let (index, sink, _row, id) = opened(Some(1));
    assert_eq!(
        admit(&sink, id, &stored(4, 1_000, Some(1))),
        BatchOutcome::Applied
    );
    sink.resync(id, Some(0), ResyncReason::DataLoss);
    assert_eq!(applied(&sink, id, 1), Some(4), "rank 0 is not the row's");
    assert_ne!(index.current_size(), 0);

    let chunk = KvEventBatch {
        snapshot: Some(KvSnapshotChunk {
            index: 0,
            count: 2,
            ..Default::default()
        }),
        ..stored(9, 2_000, Some(1))
    };
    assert_eq!(admit(&sink, id, &chunk), BatchOutcome::Applied);
    assert_eq!(applied(&sink, id, 1), Some(9));
    let blocks = index.current_size();
    assert_ne!(blocks, 0);
    sink.resync(id, Some(1), ResyncReason::SnapshotAbandoned);
    assert_eq!(sink.cursor(id, 1), Some(KvCursor::default()));
    assert_eq!(index.current_size(), blocks, "the chunk's blocks stay");

    sink.resync(id, Some(1), ResyncReason::DataLoss);
    assert_eq!(index.current_size(), 0);
}

#[test]
fn an_abandoned_snapshot_resets_cursors_after_the_sink_closed_its_snapshot() {
    let (index, sink, _row, id) = opened(None);
    let chunk = KvEventBatch {
        snapshot: Some(KvSnapshotChunk {
            index: 0,
            count: 1,
            ..Default::default()
        }),
        ..stored(6, 1_000, None)
    };
    assert_eq!(admit(&sink, id, &chunk), BatchOutcome::Applied);
    assert_eq!(applied(&sink, id, 0), Some(6));
    let blocks = index.current_size();
    assert_ne!(blocks, 0);

    sink.resync(id, None, ResyncReason::SnapshotAbandoned);

    assert_eq!(sink.cursor(id, 0), Some(KvCursor::default()));
    assert_eq!(
        index.current_size(),
        blocks,
        "the completed chunk's blocks stay"
    );
}

#[test]
fn a_snapshots_start_said_ahead_changes_nothing_by_itself() {
    let (index, sink, _row, id) = opened(None);
    assert_eq!(
        admit(&sink, id, &stored(4, 1_000, None)),
        BatchOutcome::Applied
    );
    let blocks = index.current_size();
    assert_ne!(blocks, 0);
    sink.resync(id, None, ResyncReason::Snapshot);
    assert_eq!(applied(&sink, id, 0), Some(4));
    assert_eq!(index.current_size(), blocks);
}

#[test]
fn a_row_dropped_without_a_removal_leaves_its_blocks() {
    let (index, sink, row, id) = opened(None);
    assert_eq!(
        admit(&sink, id, &stored(1, 1_000, None)),
        BatchOutcome::Applied
    );
    drop(row);
    assert_eq!(sink.rows.len(), 0);
    assert_eq!(sink.cursor(id, 0), None);
    assert_ne!(index.current_size(), 0);
}

#[test]
fn a_dispatched_removal_holds_its_row_past_its_task() {
    let (index, sink, row, id) = opened(None);
    assert_eq!(
        admit(&sink, id, &stored(1, 1_000, None)),
        BatchOutcome::Applied
    );
    let (feed, id) = row.into_feed();
    std::thread::spawn(move || feed.removed(id))
        .join()
        .expect("the job runs");
    assert_eq!(index.current_size(), 0);
    assert_eq!(sink.rows.len(), 0, "the row went with the job's hold");
}

#[test]
fn the_outcome_says_whether_the_cursor_took_the_batch() {
    let (index, sink, _row, id) = opened(Some(1));
    let other = stored(5, 1_000, Some(0));
    assert_eq!(admit(&sink, id, &other), BatchOutcome::Applied);
    assert_eq!(index.current_size(), 0, "rank 0's block is not the row's");
    assert_eq!(applied(&sink, id, 0), Some(5));
    assert_eq!(sink.block_size("m"), Some(16));
    assert_eq!(admit(&sink, id, &other), BatchOutcome::Skipped);
}

#[test]
fn a_registrations_block_size_is_provisional() {
    let (_index, sink, _row, id) = opened(None);
    assert_eq!(sink.block_size("m"), None);
    sink.set_block_size("m", 64);
    assert_eq!(sink.block_size("m"), Some(64));
    assert_eq!(
        admit(&sink, id, &stored(1, 1_000, None)),
        BatchOutcome::Applied
    );
    assert_eq!(sink.block_size("m"), Some(16));
    sink.set_block_size("m", 64);
    assert_eq!(sink.block_size("m"), Some(16));
}

#[test]
fn removing_a_degraded_row_resets_degraded_ranks_before_reopen() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let degraded_gauge = || {
        series_value(
            &handle,
            "smg_kv_event_degraded_ranks",
            &["worker=\"grpc://w1:9000\""],
        )
    };

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let (index, sink, _row, id) = opened(None);
        assert_eq!(
            admit(&sink, id, &stored(1, 1_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(3, 2_000, Some(0))),
            BatchOutcome::Gap {
                expected: 2,
                received: 3,
            }
        );
        sink.reconnected(id);
        assert_eq!(
            admit(&sink, id, &stored(3, 2_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(degraded_gauge(), Some(1.0), "rank 0 degraded on old row");

        // Relay failure discards the old row, then reopen opens a fresh row without re-running
        // `init_kv_event_series`. Healthy sequential batches do not republish degraded_ranks.
        sink.removed(id);
        let reopened = sink
            .open(Arc::clone(&index), "m", "grpc://w1:9000", None, None)
            .expect("the index interns the worker again");
        assert_eq!(
            admit(&sink, reopened.id, &stored(1, 3_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(
            degraded_gauge(),
            Some(0.0),
            "reopened healthy row must not retain stale degraded_ranks from the discarded row"
        );
    });
}

#[test]
fn an_engine_row_indexes_all_attached_ranks_and_purges_members_independently() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let engine = "grpc://dp-engine:9000";
        let urls: Vec<String> = (0..4).map(|r| format!("{engine}@{r}")).collect();
        let index = Arc::new(KvIndex::chain());
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

        let pending = sink.prepare_engine(engine);
        assert_eq!(
            sink.enroll_member_checked(engine, &urls[1], Some(1)),
            MemberEnroll::Attached
        );
        let _row = sink
            .open(Arc::clone(&index), "m", &urls[0], Some(0), Some(pending))
            .expect("intern rank 0");
        let id = _row.id;
        assert_eq!(
            sink.enroll_member_checked(engine, &urls[2], Some(2)),
            MemberEnroll::Attached
        );
        assert_eq!(
            sink.enroll_member_checked(engine, &urls[3], Some(3)),
            MemberEnroll::Attached
        );

        for rank in 0..4_i32 {
            let token_base = (rank as u32 + 1) * 1_000;
            assert_eq!(
                admit(&sink, id, &stored(1, token_base, Some(rank))),
                BatchOutcome::Applied
            );
        }
        for url in &urls {
            let wid = index.worker_id(url).expect("rank interned");
            assert_eq!(index.worker_block_count(wid), 1, "{url}");
        }
        assert!(
            !handle.render().contains("disposition=\"other_rank\""),
            "no other_rank drops across four attached ranks"
        );

        sink.resync(id, Some(9), ResyncReason::DataLoss);
        for url in &urls {
            let wid = index.worker_id(url).unwrap();
            assert_eq!(index.worker_block_count(wid), 1, "unattached rank ignored");
        }
        sink.resync(id, Some(1), ResyncReason::DataLoss);
        for (rank, url) in urls.iter().enumerate() {
            let wid = index.worker_id(url).unwrap();
            assert_eq!(index.worker_block_count(wid), 0, "rank {rank} cleared");
        }

        assert_eq!(
            admit(&sink, id, &stored(2, 4_000, Some(3))),
            BatchOutcome::Applied
        );
        assert_eq!(
            index.worker_block_count(index.worker_id(&urls[3]).unwrap()),
            1
        );

        let chunk0 = KvEventBatch {
            snapshot: Some(KvSnapshotChunk {
                index: 0,
                count: 2,
                blocks: 2,
                ..Default::default()
            }),
            ..stored(10, 5_000, Some(0))
        };
        let chunk1 = KvEventBatch {
            snapshot: Some(KvSnapshotChunk {
                index: 1,
                count: 2,
                blocks: 2,
                ..Default::default()
            }),
            ..stored(11, 6_000, Some(2))
        };
        assert_eq!(admit(&sink, id, &chunk0), BatchOutcome::Applied);
        assert_eq!(admit(&sink, id, &chunk1), BatchOutcome::Applied);
        assert_eq!(
            index.worker_block_count(index.worker_id(&urls[0]).unwrap()),
            1
        );
        assert_eq!(
            index.worker_block_count(index.worker_id(&urls[2]).unwrap()),
            1
        );
        assert_eq!(
            index.worker_block_count(index.worker_id(&urls[3]).unwrap()),
            0
        );

        sink.remove_member(engine, &urls[2]);
        assert!(index.worker_id(&urls[2]).is_none());
        assert_eq!(
            index.worker_block_count(index.worker_id(&urls[0]).unwrap()),
            1
        );
        assert_eq!(
            admit(&sink, id, &stored(12, 7_000, Some(2))),
            BatchOutcome::Applied
        );
        assert_eq!(sink.resync_requested(id), 0);
        assert_eq!(
            sink.enroll_member_checked(engine, &urls[2], Some(2)),
            MemberEnroll::Attached,
            "late re-join must attach without requesting a task-level Resync restart"
        );
        assert_eq!(
            sink.resync_requested(id),
            1,
            "late re-join after rank 2 batches arrived schedules an in-place resync"
        );

        sink.removed(id);
        assert_eq!(index.current_size(), 0);
        for url in &urls {
            assert!(index.worker_id(url).is_none(), "{url} purged");
        }
    });
}

#[test]
fn a_late_joining_rank_zero_after_unranked_batches_requests_resync_and_upper_rank_does_not() {
    let engine_a = "grpc://dp-unranked-a:9000";
    let a0 = format!("{engine_a}@0");
    let a1 = format!("{engine_a}@1");
    let index_a = Arc::new(KvIndex::chain());
    let sink_a = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let pending_a = sink_a.prepare_engine(engine_a);
    let _row_a = sink_a
        .open(Arc::clone(&index_a), "m", &a1, Some(1), Some(pending_a))
        .expect("intern rank 1");
    assert_eq!(
        admit(&sink_a, _row_a.id, &stored(1, 1_000, None)),
        BatchOutcome::Applied
    );
    let a1_id = index_a.worker_id(&a1).unwrap();
    assert_eq!(
        index_a.worker_block_count(a1_id),
        0,
        "shared nonzero carrier must not index unranked batches"
    );
    assert_eq!(
        sink_a.enroll_member_checked(engine_a, &a0, Some(0)),
        MemberEnroll::Attached
    );
    assert_eq!(
        sink_a.resync_requested(_row_a.id),
        1,
        "rank 0 joining after unranked batches moved cursor 0 must schedule in-place resync"
    );

    let engine_b = "grpc://dp-unranked-b:9000";
    let b0 = format!("{engine_b}@0");
    let b1 = format!("{engine_b}@1");
    let index_b = Arc::new(KvIndex::chain());
    let sink_b = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let pending_b = sink_b.prepare_engine(engine_b);
    let _row_b = sink_b
        .open(Arc::clone(&index_b), "m", &b0, Some(0), Some(pending_b))
        .expect("intern rank 0");
    assert_eq!(
        admit(&sink_b, _row_b.id, &stored(1, 2_000, None)),
        BatchOutcome::Applied
    );
    assert_eq!(
        sink_b.enroll_member_checked(engine_b, &b1, Some(1)),
        MemberEnroll::Attached,
        "upper rank joining after rank-0 unranked batch attaches without resync"
    );
    assert_eq!(
        sink_b.resync_requested(_row_b.id),
        0,
        "upper rank joining after rank-0 unranked batch schedules no in-place resync"
    );
}

/// `open` holds `row.state` before publishing `Open(id)` so a concurrent
/// `remove_member` waits until pending members are attached and cannot leave them behind.
#[test]
fn open_holds_row_state_before_publishing_open_so_concurrent_remove_member_cannot_miss() {
    let engine = "grpc://dp-race:9000";
    let rank0 = format!("{engine}@0");
    let rank1 = format!("{engine}@1");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    let pending = sink.prepare_engine(engine);
    assert_eq!(
        sink.enroll_member_checked(engine, &rank1, Some(1)),
        MemberEnroll::Attached
    );

    let engine_guard = sink.engine_rows.lock();
    let open_handle = {
        let sink = Arc::clone(&sink);
        let index = Arc::clone(&index);
        let rank0 = rank0.clone();
        std::thread::spawn(move || sink.open(index, "m", &rank0, Some(0), Some(pending)))
    };

    let row = loop {
        if let Some(entry) = sink.rows.iter().next() {
            break Arc::clone(entry.value());
        }
        std::thread::yield_now();
    };
    let locked_before_open = row.state.try_lock().is_none();
    let remove_handle = {
        let sink = Arc::clone(&sink);
        let rank1 = rank1.clone();
        std::thread::spawn(move || sink.remove_member(engine, &rank1))
    };
    drop(engine_guard);

    let _open_row = open_handle
        .join()
        .expect("open thread completes")
        .expect("intern rank 0");
    remove_handle
        .join()
        .expect("remove_member thread completes");

    assert!(
        locked_before_open,
        "open must hold row.state before publishing Open(id)"
    );
    assert!(index.worker_id(&rank1).is_none());
    let state = row.state.lock();
    assert!(
        state.targets.as_ref().is_some_and(|t| !t.contains_key(&1)),
        "rank 1 is left unattached whichever thread takes engine_rows first"
    );
}

fn series_value(
    handle: &metrics_exporter_prometheus::PrometheusHandle,
    name: &str,
    labels: &[&str],
) -> Option<f64> {
    handle
        .render()
        .lines()
        .find(|line| {
            line.starts_with(&format!("{name}{{"))
                && labels.iter().all(|label| line.contains(label))
        })
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|value| value.parse().ok())
}

#[test]
fn an_unranked_restart_on_a_shared_row_routes_to_rank_zero_and_keeps_rank_ones_blocks() {
    let engine = "grpc://dp-restart:9000";
    let rank0 = format!("{engine}@0");
    let rank1 = format!("{engine}@1");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    let pending = sink.prepare_engine(engine);
    let _row = sink
        .open(Arc::clone(&index), "m", &rank0, Some(0), Some(pending))
        .expect("intern rank 0");
    let id = _row.id;
    assert_eq!(
        sink.enroll_member_checked(engine, &rank1, Some(1)),
        MemberEnroll::Attached
    );

    assert_eq!(
        admit(&sink, id, &stored(5, 1_000, Some(0))),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, id, &stored(5, 2_000, Some(1))),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, id, &stored(1, 3_000, Some(1))),
        BatchOutcome::Applied
    );
    let rank0_id = index.worker_id(&rank0).unwrap();
    let rank1_id = index.worker_id(&rank1).unwrap();
    let rank1_after_restart: Vec<_> = index
        .debug_blocks()
        .into_iter()
        .filter(|(wid, _, _, _)| *wid == rank1_id)
        .collect();
    assert_eq!(rank1_after_restart.len(), 1);

    assert_eq!(
        admit(&sink, id, &stored(1, 4_000, None)),
        BatchOutcome::Applied
    );

    assert_eq!(index.worker_block_count(rank0_id), 1);
    assert_eq!(index.worker_block_count(rank1_id), 1);
    assert_eq!(
        applied(&sink, id, 1),
        Some(1),
        "rank 1's cursor must not be reset by an unranked restart"
    );
    let rank1_after_unranked: Vec<_> = index
        .debug_blocks()
        .into_iter()
        .filter(|(wid, _, _, _)| *wid == rank1_id)
        .collect();
    assert_eq!(
        rank1_after_unranked, rank1_after_restart,
        "unranked seq-1 restart must not erase rank 1's fresh block"
    );
}

#[test]
fn a_rank_rejoining_immediately_after_removal_requests_resync() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let engine = "grpc://dp-rejoin:9000";
        let rank0 = format!("{engine}@0");
        let rank1 = format!("{engine}@1");
        let rank2 = format!("{engine}@2");
        let rank0_label = format!("worker=\"{rank0}\"");
        Metrics::init_kv_event_series(&rank0);

        let index = Arc::new(KvIndex::chain());
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

        let pending = sink.prepare_engine(engine);
        let _row = sink
            .open(Arc::clone(&index), "m", &rank0, Some(0), Some(pending))
            .expect("intern rank 0");
        let id = _row.id;
        assert_eq!(
            sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );
        assert_eq!(
            sink.enroll_member_checked(engine, &rank2, Some(2)),
            MemberEnroll::Attached
        );

        // Sequence 0 (first batch on SGLang/vLLM) and sequence 1 both count as seen.
        assert_eq!(
            admit(&sink, id, &stored(0, 1_000, Some(1))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(1, 2_000, Some(2))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(5, 3_000, Some(2))),
            BatchOutcome::Gap {
                expected: 2,
                received: 5
            }
        );

        sink.remove_member(engine, &rank1);
        sink.remove_member(engine, &rank2);
        assert!(index.worker_id(&rank1).is_none());
        assert!(index.worker_id(&rank2).is_none());

        assert_eq!(
            sink.enroll_member_checked(engine, &rank2, Some(2)),
            MemberEnroll::Attached
        );
        assert_eq!(
            sink.resync_requested(id),
            1,
            "immediate rejoin without an intervening batch must schedule in-place resync"
        );
        assert_eq!(
            sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );
        assert_eq!(
            sink.resync_requested(id),
            2,
            "immediate rejoin after a seq-0 batch must schedule in-place resync"
        );

        assert_eq!(
            admit(&sink, id, &stored(6, 4_000, Some(2))),
            BatchOutcome::Gap {
                expected: 2,
                received: 6
            }
        );
        sink.remove_member(engine, &rank2);
        sink.resync(id, None, ResyncReason::OutOfRange);
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_missed_batches_total",
                &[&rank0_label],
            ),
            Some(0.0),
            "detached rank's pending replay must not charge carrier on resync"
        );
    });
}

#[test]
fn an_unranked_gap_and_ranked_zero_recovery_leave_no_stuck_sibling_degraded_gauge() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let engine = "grpc://dp-degraded:9000";
        let rank0 = format!("{engine}@0");
        let rank1 = format!("{engine}@1");
        let rank0_label = format!("worker=\"{rank0}\"");
        let rank1_label = format!("worker=\"{rank1}\"");
        Metrics::init_kv_event_series(&rank0);
        Metrics::init_kv_event_series(&rank1);

        let index = Arc::new(KvIndex::chain());
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
        let pending = sink.prepare_engine(engine);
        let _row = sink
            .open(Arc::clone(&index), "m", &rank0, Some(0), Some(pending))
            .expect("intern rank 0");
        let id = _row.id;
        assert_eq!(
            sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );

        assert_eq!(
            admit(&sink, id, &stored(1, 1_000, None)),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(4, 2_000, None)),
            BatchOutcome::Gap {
                expected: 2,
                received: 4
            }
        );
        assert_eq!(
            admit(&sink, id, &stored(4, 2_000, None)),
            BatchOutcome::Applied
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank0_label]),
            Some(1.0),
            "unranked unrecovered gap degrades rank 0"
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank1_label]),
            Some(0.0),
            "unranked gap routes strictly to rank 0 and never degrades sibling rank 1"
        );
        assert_eq!(
            admit(&sink, id, &stored(1, 3_000, Some(0))),
            BatchOutcome::Applied
        );

        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank0_label]),
            Some(0.0),
            "rank 0 recovered"
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank1_label]),
            Some(0.0),
            "sibling gauge must not stay stuck above zero after ranked-0 recovery"
        );
    });
}

#[test]
fn an_unranked_restart_does_not_charge_sibling_pending_gap_to_carrier() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let engine = "grpc://dp-misses:9000";
        let rank0 = format!("{engine}@0");
        let rank1 = format!("{engine}@1");
        let rank0_label = format!("worker=\"{rank0}\"");
        let rank1_label = format!("worker=\"{rank1}\"");
        Metrics::init_kv_event_series(&rank0);
        Metrics::init_kv_event_series(&rank1);

        let index = Arc::new(KvIndex::chain());
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
        let pending = sink.prepare_engine(engine);
        let _row = sink
            .open(Arc::clone(&index), "m", &rank0, Some(0), Some(pending))
            .expect("intern rank 0");
        let id = _row.id;
        assert_eq!(
            sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );

        assert_eq!(
            admit(&sink, id, &stored(5, 1_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(2, 2_000, Some(1))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(6, 3_000, Some(1))),
            BatchOutcome::Gap {
                expected: 3,
                received: 6
            }
        );
        assert_eq!(
            admit(&sink, id, &stored(1, 4_000, None)),
            BatchOutcome::Applied
        );
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_missed_batches_total",
                &[&rank0_label],
            ),
            Some(0.0),
            "rank 1's pending gap must not be charged to rank 0"
        );
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_resyncs_total",
                &[&rank0_label, "reason=\"publisher_restart\""],
            ),
            Some(1.0)
        );
        assert_eq!(
            sink.cursor(id, 1),
            Some(KvCursor {
                applied: 2,
                replay_pending: true,
                degraded: false,
            })
        );

        assert_eq!(
            admit(&sink, id, &stored(1, 5_000, Some(1))),
            BatchOutcome::Applied
        );
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_missed_batches_total",
                &[&rank1_label],
            ),
            Some(3.0)
        );
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_resyncs_total",
                &[&rank1_label, "reason=\"publisher_restart\""],
            ),
            Some(1.0)
        );
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_missed_batches_total",
                &[&rank0_label],
            ),
            Some(0.0)
        );
    });
}

#[test]
fn a_shared_nonzero_carrier_ignores_unranked_batches_and_standalone_rows_do_not_promote() {
    let engine = "grpc://dp-nonzero-unranked:9000";
    let rank1 = format!("{engine}@1");
    let rank2 = format!("{engine}@2");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    let pending = sink.prepare_engine(engine);
    let _row = sink
        .open(Arc::clone(&index), "m", &rank1, Some(1), Some(pending))
        .expect("intern rank 1");
    assert_eq!(
        admit(&sink, _row.id, &stored(1, 1_000, None)),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, _row.id, &stored(1, 2_000, Some(1))),
        BatchOutcome::Applied
    );
    let rank1_id = index.worker_id(&rank1).unwrap();
    assert_eq!(
        index.worker_block_count(rank1_id),
        1,
        "only rank 1's own block enters rank 1's index"
    );

    assert_eq!(
        sink.enroll_member_checked(engine, &rank2, Some(2)),
        MemberEnroll::Attached,
        "unseen upper rank joining a shared nonzero carrier attaches without resync"
    );
    assert_eq!(
        index.worker_block_count(rank1_id),
        1,
        "rank 1's block stays intact when rank 2 joins"
    );

    let solo_engine = "grpc://solo-no-promote:9000";
    let solo1 = format!("{solo_engine}@1");
    let solo2 = format!("{solo_engine}@2");
    let solo_row = sink
        .open(Arc::clone(&index), "m", &solo1, Some(1), None)
        .expect("intern standalone rank 1");
    assert_eq!(
        sink.enroll_member_checked(solo_engine, &solo2, Some(2)),
        MemberEnroll::Unavailable
    );
    assert!(index.worker_id(&solo2).is_none());
    assert!(sink
        .row(solo_row.id)
        .unwrap()
        .state
        .lock()
        .targets
        .is_none());
}

#[test]
fn a_late_joining_rank_requests_resync_after_cursor_reset_and_preserves_pending_replays() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let engine = "grpc://dp-cleared-seen:9000";
        let rank0 = format!("{engine}@0");
        let rank1 = format!("{engine}@1");
        let rank2 = format!("{engine}@2");
        let rank0_label = format!("worker=\"{rank0}\"");
        Metrics::init_kv_event_series(&rank0);

        let index = Arc::new(KvIndex::chain());
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

        let pending = sink.prepare_engine(engine);
        let _row = sink
            .open(Arc::clone(&index), "m", &rank0, Some(0), Some(pending))
            .expect("intern rank 0");
        let id = _row.id;

        assert_eq!(
            admit(&sink, id, &stored(1, 1_000, Some(1))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(1, 2_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(4, 3_000, Some(0))),
            BatchOutcome::Gap {
                expected: 2,
                received: 4
            }
        );
        assert_eq!(
            sink.enroll_member_checked(engine, &rank2, Some(2)),
            MemberEnroll::Attached
        );
        sink.resync(id, Some(0), ResyncReason::OutOfRange);
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_missed_batches_total",
                &[&rank0_label],
            ),
            Some(2.0),
            "rank 0's pending replay misses must survive sibling enrollment"
        );
        assert_eq!(
            sink.cursor(id, 1),
            Some(KvCursor::default()),
            "resync reset rank 1's cursor in place while keeping its seen entry"
        );
        assert_eq!(
            sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );
        assert_eq!(
            sink.resync_requested(id),
            1,
            "late-joining rank 1 must still schedule in-place resync after cursor reset"
        );
    });
}

#[test]
fn a_detached_rank_with_pending_gap_does_not_request_another_replay() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let engine = "grpc://dp-detach-gap:9000";
        let rank0 = format!("{engine}@0");
        let rank1 = format!("{engine}@1");
        let rank0_label = format!("worker=\"{rank0}\"");
        Metrics::init_kv_event_series(&rank0);

        let index = Arc::new(KvIndex::chain());
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

        let pending = sink.prepare_engine(engine);
        let _row = sink
            .open(Arc::clone(&index), "m", &rank0, Some(0), Some(pending))
            .expect("intern rank 0");
        let id = _row.id;
        assert_eq!(
            sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );

        assert_eq!(
            admit(&sink, id, &stored(1, 1_000, Some(1))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(4, 2_000, Some(1))),
            BatchOutcome::Gap {
                expected: 2,
                received: 4
            }
        );

        sink.remove_member(engine, &rank1);

        assert_eq!(
            admit(&sink, id, &stored(4, 2_000, Some(1))),
            BatchOutcome::Applied,
            "detached rank must not request a second replay for the same gap"
        );
        assert_eq!(
            admit(&sink, id, &stored(8, 3_000, Some(1))),
            BatchOutcome::Applied,
            "detached rank must not request a replay for a later gap either"
        );
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_gaps_total",
                &[&rank0_label, "outcome=\"replay_requested\""],
            ),
            Some(0.0),
            "detached rank gaps must not be recorded against the carrier"
        );
        assert_eq!(
            sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );
        assert_eq!(
            sink.resync_requested(id),
            1,
            "rejoining after detach still schedules in-place resync"
        );
    });
}

#[test]
fn detaching_rank_zero_preserves_resume_sequence_while_canceling_pending_replay() {
    let engine = "grpc://dp-detach-rank0:9000";
    let rank0 = format!("{engine}@0");
    let rank1 = format!("{engine}@1");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    let pending = sink.prepare_engine(engine);
    let row = sink
        .open(Arc::clone(&index), "m", &rank0, Some(0), Some(pending))
        .expect("intern rank 0");
    let id = row.id;
    assert_eq!(
        sink.enroll_member_checked(engine, &rank1, Some(1)),
        MemberEnroll::Attached
    );

    assert_eq!(
        admit(&sink, id, &stored(10, 1_000, Some(0))),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, id, &stored(20, 2_000, Some(1))),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, id, &stored(14, 1_500, Some(0))),
        BatchOutcome::Gap {
            expected: 11,
            received: 14
        }
    );

    sink.remove_member(engine, &rank0);

    assert_eq!(
        sink.cursor(id, 0),
        Some(KvCursor {
            applied: 10,
            replay_pending: false,
            degraded: false,
        }),
        "detaching rank 0 must preserve its resume sequence while clearing pending replay"
    );
    let rank1_id = index.worker_id(&rank1).unwrap();
    assert_eq!(index.worker_block_count(rank1_id), 1);
    assert_eq!(
        sink.enroll_member_checked(engine, &rank0, Some(0)),
        MemberEnroll::Attached
    );
    assert_eq!(
        sink.resync_requested(id),
        1,
        "rejoining rank 0 still schedules in-place resync"
    );
}

#[test]
fn unattached_rank_on_shared_row_skips_stale_duplicates_without_rewinding_cursor() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let engine = "grpc://dp-unattached-stale:9000";
        let rank1 = format!("{engine}@1");
        let rank2 = format!("{engine}@2");
        let rank1_label = format!("worker=\"{rank1}\"");
        Metrics::init_kv_event_series(&rank1);

        let index = Arc::new(KvIndex::chain());
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
        let pending = sink.prepare_engine(engine);
        let row = sink
            .open(Arc::clone(&index), "m", &rank1, Some(1), Some(pending))
            .expect("intern rank 1");
        let id = row.id;
        assert_eq!(
            sink.enroll_member_checked(engine, &rank2, Some(2)),
            MemberEnroll::Attached
        );

        assert_eq!(
            admit(&sink, id, &stored(1, 1_000, Some(1))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(1, 2_000, Some(2))),
            BatchOutcome::Applied
        );

        assert_eq!(
            admit(&sink, id, &stored(8, 3_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(9, 4_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(8, 3_000, Some(0))),
            BatchOutcome::Skipped,
            "duplicate batch on unattached rank must be skipped, not applied"
        );
        assert_eq!(
            applied(&sink, id, 0),
            Some(9),
            "stale batch must not rewind the stream's rank-0 resume cursor"
        );

        assert_eq!(
            admit(&sink, id, &stored(15, 5_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(applied(&sink, id, 0), Some(15));
        assert_eq!(
            admit(&sink, id, &stored(14, 5_100, Some(0))),
            BatchOutcome::Skipped
        );
        assert_eq!(applied(&sink, id, 0), Some(15));
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_gaps_total",
                &[&rank1_label, "outcome=\"replay_requested\""],
            ),
            Some(0.0),
            "unattached rank forward gap must not request replay"
        );

        sink.reconnected(id);
        assert_eq!(
            admit(&sink, id, &stored(2, 6_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(applied(&sink, id, 0), Some(2));
        assert_eq!(
            index.worker_block_count(index.worker_id(&rank1).unwrap()),
            1
        );
        assert_eq!(
            index.worker_block_count(index.worker_id(&rank2).unwrap()),
            1
        );
    });
}

/// A stop or a drop that ends an add's task ahead of its first poll leaves no
/// pending entry of the worker's engine, though no open is left to take it.
#[tokio::test]
async fn an_add_ended_ahead_of_its_open_leaves_no_pending_engine() {
    let mut pending = Vec::new();
    for stops in [true, false] {
        let block_sizes = Arc::new(DashMap::new());
        let host = Arc::new(IndexHost {
            indexers: Arc::new(DashMap::new()),
            sink: Arc::new(IndexSink::new(Arc::clone(&block_sizes))),
            block_sizes,
            shared_engines: true,
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:2")
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(0, 2)
                .build(),
        );
        collector
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
        assert_eq!(host.sink.engine_rows.lock().len(), 1, "the add's enroll");
        if stops {
            collector.stop().await;
            pending.push(host.sink.engine_rows.lock().len());
        } else {
            drop(collector);
            let mut released = false;
            for _ in 0..200 {
                if Arc::strong_count(&host) == 1 {
                    released = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert!(
                released,
                "timed out waiting until the aborted task lets go of the host"
            );
            pending.push(host.sink.engine_rows.lock().len());
        }
        assert_eq!(
            host.sink.next_row.load(Ordering::Relaxed),
            0,
            "the task ended ahead of any open"
        );
    }
    assert_eq!(pending, [0, 0], "behind a stop, and behind a drop");
}

#[test]
fn non_shared_enroll_leaves_engine_rows_empty_and_preserves_existing_engine_row() {
    use smg_worker::kv_events::KvEventHost as _;

    let block_sizes = Arc::new(DashMap::new());
    let host = IndexHost {
        indexers: Arc::new(DashMap::new()),
        sink: Arc::new(IndexSink::new(Arc::clone(&block_sizes))),
        block_sizes,
        shared_engines: false,
    };
    let engine = "grpc://non-shared-engine:9000";
    let rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(engine)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(0, 2)
            .build(),
    );
    let rank1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(engine)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(1, 2)
            .build(),
    );

    let ticket = host.enroll(&rank0, "m");
    assert_eq!(
        host.sink.engine_rows.lock().len(),
        0,
        "non-shared enroll must not insert an EngineRow::Pending entry"
    );
    drop(ticket);
    assert_eq!(host.sink.engine_rows.lock().len(), 0);

    let shared_index = Arc::new(KvIndex::chain());
    let pending = host.sink.prepare_engine(engine);
    let shared_row = host
        .sink
        .open(
            Arc::clone(&shared_index),
            "m",
            rank0.url(),
            Some(0),
            Some(pending),
        )
        .expect("intern rank 0");
    let unopened = host.enroll(&rank1, "m");
    drop(unopened);
    assert!(
        matches!(
            host.sink.engine_rows.lock().get(engine),
            Some(EngineRow::Open(id)) if *id == shared_row.id
        ),
        "non-shared enroll/drop must not clobber an existing EngineRow::Open"
    );
    let opened = host.enroll(&rank1, "m");
    let (feed, row_id) = host
        .open(opened, &rank1, "m")
        .expect("non-shared open succeeds");
    assert!(
        matches!(
            host.sink.engine_rows.lock().get(engine),
            Some(EngineRow::Open(id)) if *id == shared_row.id
        ),
        "non-shared open must not clobber an existing EngineRow::Open"
    );
    assert_eq!(
        admit(&host.sink, row_id, &stored(1, 1_000, Some(1))),
        BatchOutcome::Applied
    );
    let model_index = host.indexers.get("m").map(|r| Arc::clone(&r)).unwrap();
    let rank1_id = model_index.worker_id(rank1.url()).expect("rank 1 interned");
    assert_eq!(model_index.worker_block_count(rank1_id), 1);
    feed.removed(row_id);
    assert_eq!(model_index.current_size(), 0);
    assert!(matches!(
        host.sink.engine_rows.lock().get(engine),
        Some(EngineRow::Open(id)) if *id == shared_row.id
    ));
}

#[test]
fn dropping_a_stale_unopened_ticket_leaves_newer_pending_enrollment_and_members_intact() {
    use smg_worker::kv_events::KvEventHost as _;

    let block_sizes = Arc::new(DashMap::new());
    let host = IndexHost {
        indexers: Arc::new(DashMap::new()),
        sink: Arc::new(IndexSink::new(Arc::clone(&block_sizes))),
        block_sizes,
        shared_engines: true,
    };
    let unranked: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://solo-shared-host:9000")
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let solo_ticket = host.enroll(&unranked, "solo");
    assert_eq!(
        host.sink.engine_rows.lock().len(),
        0,
        "unranked worker on a shared host needs no EngineRow::Pending"
    );
    let (solo_feed, solo_id) = host
        .open(solo_ticket, &unranked, "solo")
        .expect("unranked open succeeds");
    solo_feed.removed(solo_id);

    let engine = "grpc://stale-drop:9000";
    let rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(engine)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(0, 2)
            .build(),
    );
    let rank1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(engine)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(1, 2)
            .build(),
    );

    let stale_before_open = host.enroll(&rank0, "m");
    let stale_after_open = host.enroll(&rank0, "m");
    let current = host.enroll(&rank0, "m");
    assert_eq!(
        host.enroll_member_checked(engine, &rank1, "m"),
        MemberEnroll::Attached
    );

    drop(stale_before_open);
    assert_eq!(
        host.sink.engine_rows.lock().len(),
        1,
        "dropping a stale ticket must not remove a newer enrollment's Pending entry"
    );

    let (feed, row_id) = host
        .open(current, &rank0, "m")
        .expect("open current shared row");
    assert!(matches!(
        host.sink.engine_rows.lock().get(engine),
        Some(EngineRow::Open(id)) if *id == row_id
    ));
    drop(stale_after_open);
    assert!(
        matches!(
            host.sink.engine_rows.lock().get(engine),
            Some(EngineRow::Open(id)) if *id == row_id
        ),
        "dropping a stale ticket after open must not remove EngineRow::Open"
    );
    let index = host.indexers.get("m").map(|r| Arc::clone(&r)).unwrap();
    let id0 = index.worker_id(rank0.url()).expect("rank 0 interned");
    let id1 = index.worker_id(rank1.url()).expect("rank 1 attached");
    assert_eq!(
        admit(&host.sink, row_id, &stored(1, 1_000, Some(0))),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&host.sink, row_id, &stored(1, 2_000, Some(1))),
        BatchOutcome::Applied
    );
    assert_eq!(index.worker_block_count(id0), 1);
    assert_eq!(index.worker_block_count(id1), 1);
    host.remove_member(engine, rank1.url());
    assert!(index.worker_id(rank1.url()).is_none());
    assert_eq!(
        host.enroll_member_checked(engine, &rank1, "m"),
        MemberEnroll::Attached
    );
    assert_eq!(host.sink.resync_requested(row_id), 1);
    assert!(index.worker_id(rank1.url()).is_some());
    feed.removed(row_id);
    assert_eq!(host.sink.engine_rows.lock().len(), 0);
    assert_eq!(index.current_size(), 0);
}

#[test]
fn dropping_an_unopened_prepare_engine_leaves_no_pending_entry() {
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let engine = "grpc://prepare-drop:9000";
    {
        let _guard = sink.prepare_engine(engine);
        assert_eq!(
            sink.enroll_member_checked(engine, &format!("{engine}@1"), Some(1)),
            MemberEnroll::Attached
        );
        assert_eq!(sink.engine_rows.lock().len(), 1);
    }
    assert_eq!(
        sink.engine_rows.lock().len(),
        0,
        "dropping an unopened prepare_engine result must clear EngineRow::Pending"
    );

    let index = Arc::new(KvIndex::chain());
    let pending = sink.prepare_engine(engine);
    let _row = sink
        .open(Arc::clone(&index), "m", engine, None, Some(pending))
        .expect("unranked open clears its pending reservation");
    assert_eq!(sink.engine_rows.lock().len(), 0);
}

#[test]
fn stale_shared_open_does_not_steal_or_overwrite_newer_pending_enrollment() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let engine = "grpc://stale-open:9000";
        let rank0 = format!("{engine}@0");
        let rank1 = format!("{engine}@1");
        let rank1_label = format!("worker=\"{rank1}\"");
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
        let full_index = Arc::new(KvIndex::chain());
        let mut filled = 0;
        while full_index
            .intern_worker(&format!("grpc://full:{filled}"))
            .is_ok()
        {
            filled += 1;
        }

        let stale_err = sink.prepare_engine(engine);
        let current_err = sink.prepare_engine(engine);
        assert_eq!(
            sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );

        assert!(sink
            .open(
                Arc::clone(&full_index),
                "m",
                &rank0,
                Some(0),
                Some(stale_err)
            )
            .is_err());
        assert_eq!(
            sink.engine_rows.lock().len(),
            1,
            "failed stale open must not take a newer enrollment's Pending entry"
        );
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_subscription_failures_total",
                &[&rank1_label, "reason=\"intern_failed\""],
            ),
            None,
            "failed stale open must not charge intern_failed to the newer enrollment's member"
        );

        assert!(sink
            .open(
                Arc::clone(&full_index),
                "m",
                &rank0,
                Some(0),
                Some(current_err),
            )
            .is_err());
        assert_eq!(sink.engine_rows.lock().len(), 0);
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_subscription_failures_total",
                &[&rank1_label, "reason=\"intern_failed\""],
            ),
            Some(1.0),
            "matching failed open drops and counts its own queued member"
        );

        let index = Arc::new(KvIndex::chain());
        let stale_ok = sink.prepare_engine(engine);
        let stale_err_after_open = sink.prepare_engine(engine);
        let stale_ok_after_open = sink.prepare_engine(engine);
        let current_ok = sink.prepare_engine(engine);
        assert_eq!(
            sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );

        let stale_row = sink
            .open(Arc::clone(&index), "m", &rank0, Some(0), Some(stale_ok))
            .expect("stale row interns carrier");
        assert!(
            index.worker_id(&rank1).is_none(),
            "stale open must not hijack queued members from a newer enrollment"
        );
        assert!(
            matches!(
                sink.engine_rows.lock().get(engine),
                Some(EngineRow::Pending(..))
            ),
            "stale open must leave the newer Pending entry in place"
        );

        let current_row = sink
            .open(Arc::clone(&index), "m", &rank0, Some(0), Some(current_ok))
            .expect("current row interns carrier");
        assert!(
            index.worker_id(&rank1).is_some(),
            "current open must attach its queued member"
        );
        assert!(matches!(
            sink.engine_rows.lock().get(engine),
            Some(EngineRow::Open(id)) if *id == current_row.id
        ));

        assert!(sink
            .open(
                Arc::clone(&full_index),
                "m",
                &rank0,
                Some(0),
                Some(stale_err_after_open),
            )
            .is_err());
        assert!(
            matches!(
                sink.engine_rows.lock().get(engine),
                Some(EngineRow::Open(id)) if *id == current_row.id
            ),
            "failed stale open after current opened must not remove EngineRow::Open"
        );

        let stale_after_row = sink
            .open(
                Arc::clone(&index),
                "m",
                &rank0,
                Some(0),
                Some(stale_ok_after_open),
            )
            .expect("stale open after current opened returns standalone row");
        assert!(
            sink.row(stale_after_row.id)
                .unwrap()
                .state
                .lock()
                .targets
                .is_none(),
            "stale open after current opened falls back to standalone"
        );
        assert!(
            matches!(
                sink.engine_rows.lock().get(engine),
                Some(EngineRow::Open(id)) if *id == current_row.id
            ),
            "successful stale open after current opened must not overwrite EngineRow::Open"
        );

        drop(stale_row);
        drop(stale_after_row);
        assert!(
            matches!(
                sink.engine_rows.lock().get(engine),
                Some(EngineRow::Open(id)) if *id == current_row.id
            ),
            "dropping stale rows must not clear current row's EngineRow::Open"
        );
        drop(current_row);
        assert_eq!(sink.engine_rows.lock().len(), 0);
    });
}

#[test]
fn re_preparing_a_pending_engine_carries_over_queued_members() {
    let engine = "grpc://re-prepare:9000";
    let rank0 = format!("{engine}@0");
    let rank1 = format!("{engine}@1");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    let first = sink.prepare_engine(engine);
    assert_eq!(
        sink.enroll_member_checked(engine, &rank1, Some(1)),
        MemberEnroll::Attached
    );
    let second = sink.prepare_engine(engine);
    drop(first);

    let row = sink
        .open(Arc::clone(&index), "m", &rank0, Some(0), Some(second))
        .expect("open second reservation");
    assert!(
        index.worker_id(&rank1).is_some(),
        "members queued before re-prepare must carry over to the new reservation"
    );
    drop(row);
    assert_eq!(sink.engine_rows.lock().len(), 0);
}

#[test]
fn preparing_over_an_open_row_warns_and_leaves_a_pending_reservation() {
    use crate::observability::logging::test_support::every_line;

    let logs = every_line();
    let engine = "grpc://prepare-over-open:9000";
    let rank0 = format!("{engine}@0");
    let rank1 = format!("{engine}@1");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    let initial = sink.prepare_engine(engine);
    let row = sink
        .open(Arc::clone(&index), "m", &rank0, Some(0), Some(initial))
        .expect("open initial shared row");

    let replacement = sink.prepare_engine(engine);
    assert!(
        matches!(
            sink.engine_rows.lock().get(engine),
            Some(EngineRow::Pending(..))
        ),
        "prepare_engine over an Open row must leave a Pending reservation"
    );
    assert_eq!(
        sink.enroll_member_checked(engine, &rank1, Some(1)),
        MemberEnroll::Attached
    );
    assert!(
        index.worker_id(&rank1).is_none(),
        "member must queue on the new Pending reservation rather than attach to the displaced Open row"
    );

    drop(row);
    assert!(
        matches!(
            sink.engine_rows.lock().get(engine),
            Some(EngineRow::Pending(..))
        ),
        "dropping the displaced row must not clear the newer Pending"
    );

    let replacement_index = Arc::new(KvIndex::chain());
    let new_row = sink
        .open(
            Arc::clone(&replacement_index),
            "m",
            &rank0,
            Some(0),
            Some(replacement),
        )
        .expect("open replacement shared row");
    assert!(
        matches!(
            sink.engine_rows.lock().get(engine),
            Some(EngineRow::Open(id)) if *id == new_row.id
        ),
        "replacement open must promote its Pending reservation to Open"
    );
    assert!(
        replacement_index.worker_id(&rank1).is_some(),
        "queued member must attach to the replacement row"
    );

    let unopened = sink.prepare_engine(engine);
    drop(new_row);
    assert!(
        matches!(
            sink.engine_rows.lock().get(engine),
            Some(EngineRow::Pending(..))
        ),
        "dropping the displaced replacement row must not clear the unopened Pending"
    );
    drop(unopened);
    assert_eq!(sink.engine_rows.lock().len(), 0);

    logs.assert(|lines: &[&str]| {
        if lines
            .iter()
            .any(|line| line.contains("WARN") && line.contains("Overwriting open engine row"))
        {
            Ok(())
        } else {
            Err("expected warning when prepare_engine overwrites an Open row".to_string())
        }
    });
}

#[test]
fn superseded_shared_open_falls_back_to_standalone_row() {
    use crate::observability::logging::test_support::every_line;

    let logs = every_line();
    let engine = "grpc://superseded-standalone:9000";
    let rank1 = format!("{engine}@1");
    let rank2 = format!("{engine}@2");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    let stale = sink.prepare_engine(engine);
    let current = sink.prepare_engine(engine);
    assert_eq!(
        sink.enroll_member_checked(engine, &rank2, Some(2)),
        MemberEnroll::Attached
    );

    let stale_row = sink
        .open(Arc::clone(&index), "m", &rank1, Some(1), Some(stale))
        .expect("stale open returns standalone row");
    assert!(
        sink.row(stale_row.id)
            .unwrap()
            .state
            .lock()
            .targets
            .is_none(),
        "superseded shared open must fall back to standalone admission"
    );
    assert_eq!(
        admit(&sink, stale_row.id, &stored(1, 1_000, None)),
        BatchOutcome::Applied
    );
    assert_eq!(
        index.worker_block_count(index.worker_id(&rank1).unwrap()),
        1,
        "standalone fallback indexes unranked batches on a nonzero rank"
    );
    drop(current);
    assert_eq!(sink.engine_rows.lock().len(), 0);
    logs.assert(|lines: &[&str]| {
        if lines.iter().any(|line| {
            line.contains("WARN") && line.contains("Shared engine reservation superseded")
        }) {
            Ok(())
        } else {
            Err("expected warning when a superseded shared open falls back".to_string())
        }
    });
}

#[test]
fn enroll_member_checked_reports_full_and_open_records_refused_queued_members() {
    let index = Arc::new(KvIndex::chain());
    // Fill 1022 of 1024 worker IDs, leaving space for only carrier rank 0 + rank 1.
    let mut fillers = Vec::new();
    for i in 0..1022 {
        let url = format!("grpc://filler-{i}:9000");
        let id = index.intern_worker(&url).expect("within cap");
        fillers.push((url, id));
    }
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let engine = "grpc://cap-engine:9000";
    let urls: Vec<_> = (0..5).map(|r| format!("{engine}@{r}")).collect();

    let pending = sink.prepare_engine(engine);
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[1], Some(1)),
        MemberEnroll::Attached
    );
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[2], Some(2)),
        MemberEnroll::Attached
    );
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[3], Some(3)),
        MemberEnroll::Attached
    );
    let row = sink
        .open(Arc::clone(&index), "m", &urls[0], Some(0), Some(pending))
        .expect("carrier takes slot 1023, rank 1 takes slot 1024");
    assert!(index.worker_id(&urls[0]).is_some());
    assert!(index.worker_id(&urls[1]).is_some());
    assert!(index.worker_id(&urls[2]).is_none());
    assert!(index.worker_id(&urls[3]).is_none());

    assert_eq!(sink.remove_member_count(engine, &urls[2]), 0);
    assert_eq!(
        sink.take_refused_members(engine),
        vec![urls[3].clone()],
        "removing a refused member before draining clears only that URL"
    );
    assert!(sink.take_refused_members(engine).is_empty());

    assert_eq!(
        sink.enroll_member_checked(engine, &urls[4], Some(4)),
        MemberEnroll::Full,
        "live join on full index returns Full"
    );
    let id0 = index.worker_id(&urls[0]).expect("rank 0 interned");
    let id1 = index.worker_id(&urls[1]).expect("rank 1 interned");
    assert_eq!(
        admit(&sink, row.id, &stored(1, 1_000, Some(0))),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, row.id, &stored(1, 1_500, Some(1))),
        BatchOutcome::Applied
    );
    assert_eq!(index.worker_block_count(id0), 1);
    assert_eq!(index.worker_block_count(id1), 1);
    assert_eq!(
        admit(&sink, row.id, &stored(1, 2_000, Some(2))),
        BatchOutcome::Applied
    );
    index.remove_worker(fillers[0].1, Default::default());
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[2], Some(2)),
        MemberEnroll::Attached,
        "retry attaches without Resync teardown after other_rank batches passed"
    );
    let id2 = index.worker_id(&urls[2]).expect("rank 2 interned");
    assert_eq!(
        sink.resync_requested(row.id),
        1,
        "retry schedules an in-place resync for missed rank-2 batches"
    );
    let watch = row
        .take_resync(row.id)
        .expect("shared row exposes in-place resync watch");
    assert!(watch.resynced);
    assert_eq!(watch.applied, 1);
    assert_eq!(
        *watch.changes.borrow(),
        watch.applied,
        "watch value must match applied even when request arrived with no receiver"
    );
    for rank in 0..3_u16 {
        assert_eq!(
            row.cursor(row.id, rank),
            Some(KvCursor::default()),
            "rank {rank} cursor reset to default"
        );
    }
    for (url, wid) in [(&urls[0], id0), (&urls[1], id1), (&urls[2], id2)] {
        assert_eq!(index.worker_id(url), Some(wid), "{url} stays interned");
        assert_eq!(index.worker_block_count(wid), 0, "{url} blocks cleared");
    }

    assert_eq!(
        admit(&sink, row.id, &stored(1, 3_000, Some(0))),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, row.id, &stored(1, 3_500, Some(2))),
        BatchOutcome::Applied
    );
    assert_eq!(index.worker_block_count(id0), 1);
    assert_eq!(index.worker_block_count(id2), 1);
    let second = row
        .take_resync(row.id)
        .expect("second take_resync returns watch");
    assert!(!second.resynced, "second take_resync is a no-op");
    assert_eq!(second.applied, 1);
    assert_eq!(*second.changes.borrow(), second.applied);
    assert_eq!(index.worker_block_count(id0), 1, "rank 0 blocks kept");
    assert_eq!(index.worker_block_count(id2), 1, "rank 2 blocks kept");
    assert_eq!(row.cursor(row.id, 0).map(|c| c.applied), Some(1));
    assert_eq!(row.cursor(row.id, 2).map(|c| c.applied), Some(1));

    index.remove_worker(fillers[1].1, Default::default());
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[4], Some(4)),
        MemberEnroll::Attached,
        "retry succeeds with Attached when no batches passed"
    );
    assert_eq!(
        sink.resync_requested(row.id),
        1,
        "unseen rank schedules no additional resync"
    );
    assert_eq!(row.removed_count(row.id), 4);
}

#[test]
fn in_place_take_resync_records_member_joined_metric_once() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let engine = "grpc://dp-in-place-metric:9000";
        let rank0 = format!("{engine}@0");
        let rank1 = format!("{engine}@1");
        let rank0_label = format!("worker=\"{rank0}\"");
        let rank1_label = format!("worker=\"{rank1}\"");
        let index = Arc::new(KvIndex::chain());
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
        let pending = sink.prepare_engine(engine);
        let row = sink
            .open(Arc::clone(&index), "m", &rank0, Some(0), Some(pending))
            .expect("intern rank 0");
        assert_eq!(
            admit(&sink, row.id, &stored(1, 1_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, row.id, &stored(1, 2_000, Some(1))),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );

        let watch = row.take_resync(row.id).expect("shared row watch");
        assert!(watch.resynced);
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_resyncs_total",
                &[&rank0_label, "reason=\"member_joined\""],
            ),
            Some(1.0)
        );
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_resyncs_total",
                &[&rank1_label, "reason=\"member_joined\""],
            ),
            Some(1.0)
        );

        let second = row.take_resync(row.id).expect("shared row watch");
        assert!(!second.resynced);
        assert_eq!(
            series_value(
                &handle,
                "smg_kv_event_resyncs_total",
                &[&rank0_label, "reason=\"member_joined\""],
            ),
            Some(1.0)
        );
    });
}

#[test]
fn fresh_subscription_publishes_member_joined_resync_at_zero() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_worker::test_support::{Script, ScriptedEngine};

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");

    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let block_sizes = Arc::new(DashMap::new());
            let host = Arc::new(IndexHost {
                indexers: Arc::new(DashMap::new()),
                sink: Arc::new(IndexSink::new(Arc::clone(&block_sizes))),
                block_sizes,
                shared_engines: true,
            });
            let collector = KvEventCollector::new(Arc::clone(&host));
            let engine = ScriptedEngine::new(Script::Open);
            let worker = engine.rank_worker("grpc://fresh-sub-member-joined:9000", 0, 2);
            let worker_label = format!("worker=\"{}\"", worker.url());

            collector
                .on_worker_added(&worker, SubscriptionKind::Events)
                .await;
            assert_eq!(
                series_value(
                    &handle,
                    "smg_kv_event_resyncs_total",
                    &[&worker_label, "reason=\"member_joined\""],
                ),
                Some(0.0)
            );

            collector.stop().await;
        });
    });
}

#[test]
fn enroll_member_checked_unavailable_and_refused_member_cleanups() {
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    assert_eq!(
        sink.enroll_member_checked("grpc://missing:9000", "grpc://missing:9000@1", Some(1)),
        MemberEnroll::Unavailable
    );

    let engine = "grpc://unavail-engine:9000";
    let urls: Vec<_> = (0..4).map(|r| format!("{engine}@{r}")).collect();
    let pending = sink.prepare_engine(engine);
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[1], None),
        MemberEnroll::Unavailable
    );
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[1], Some(usize::MAX)),
        MemberEnroll::Unavailable
    );

    let index = Arc::new(KvIndex::chain());
    let mut fillers = Vec::new();
    for i in 0..1022 {
        let id = index
            .intern_worker(&format!("grpc://u-filler-{i}:9000"))
            .expect("within cap");
        fillers.push(id);
    }
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[1], Some(1)),
        MemberEnroll::Attached
    );
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[2], Some(2)),
        MemberEnroll::Attached
    );
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[3], Some(3)),
        MemberEnroll::Attached
    );
    let row = sink
        .open(Arc::clone(&index), "m", &urls[0], Some(0), Some(pending))
        .expect("carrier and rank 1 fill index");

    assert_eq!(
        sink.enroll_member_checked(engine, &urls[2], Some(2)),
        MemberEnroll::Full
    );
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[2], None),
        MemberEnroll::Unavailable
    );
    assert_eq!(
        sink.row(row.id)
            .expect("open row")
            .refused_members
            .lock()
            .as_slice(),
        [urls[2].as_str(), urls[3].as_str()],
        "Full and Unavailable must not clear pending refusals"
    );

    index.remove_worker(fillers[0], Default::default());
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[2], Some(2)),
        MemberEnroll::Attached
    );
    assert_eq!(
        sink.take_refused_members(engine),
        vec![urls[3].clone()],
        "successful re-enroll clears only the attached URL"
    );
    assert_eq!(row.removed_count(row.id), 3);
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[1], Some(1)),
        MemberEnroll::Unavailable
    );

    let index_b = Arc::new(KvIndex::chain());
    for i in 0..1023 {
        index_b
            .intern_worker(&format!("grpc://b-filler-{i}:9000"))
            .expect("within cap");
    }
    let engine_b = "grpc://clear-engine:9000";
    let b0 = format!("{engine_b}@0");
    let b1 = format!("{engine_b}@1");
    let pending_b = sink.prepare_engine(engine_b);
    assert_eq!(
        sink.enroll_member_checked(engine_b, &b1, Some(1)),
        MemberEnroll::Attached
    );
    let row_b = sink
        .open(Arc::clone(&index_b), "m", &b0, Some(0), Some(pending_b))
        .expect("carrier takes final slot");
    let raw_row_b = sink.row(row_b.id).expect("open row");

    let saved_targets = raw_row_b.state.lock().targets.take();
    assert_eq!(
        sink.enroll_member_checked(engine_b, &b1, Some(1)),
        MemberEnroll::Unavailable
    );
    assert_eq!(
        raw_row_b.refused_members.lock().as_slice(),
        [b1.as_str()],
        "missing target map must not clear pending refusal"
    );
    raw_row_b.state.lock().targets = saved_targets;

    assert_eq!(row_b.removed_count(row_b.id), 1);
    assert!(
        raw_row_b.refused_members.lock().is_empty(),
        "removed_count clears undrained refusals"
    );
}

#[test]
fn remove_member_count_and_removed_count_report_exact_freed_ids() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    // Pending-only removal releases 0 IDs and drops the queued entry.
    let pending_engine = "grpc://pending-count:9000";
    let pending = sink.prepare_engine(pending_engine);
    let p_url = format!("{pending_engine}@1");
    assert_eq!(
        sink.enroll_member_checked(pending_engine, &p_url, Some(1)),
        MemberEnroll::Attached
    );
    assert_eq!(sink.remove_member_count(pending_engine, &p_url), 0);
    drop(pending);

    // Shared row with 3 targets: remove_member_count returns 1 once, 0 on repeat, removed_count returns 2.
    let engine = "grpc://shared-count:9000";
    let urls: Vec<_> = (0..3).map(|r| format!("{engine}@{r}")).collect();
    let res = sink.prepare_engine(engine);
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[1], Some(1)),
        MemberEnroll::Attached
    );
    assert_eq!(
        sink.enroll_member_checked(engine, &urls[2], Some(2)),
        MemberEnroll::Attached
    );
    let row = sink
        .open(Arc::clone(&index), "m", &urls[0], Some(0), Some(res))
        .expect("shared row opens");
    assert_eq!(sink.remove_member_count(engine, &urls[1]), 1);
    assert_eq!(sink.remove_member_count(engine, &urls[1]), 0);
    assert_eq!(sink.remove_member_count(engine, "grpc://nobody:9000@9"), 0);
    assert_eq!(row.removed_count(row.id), 2);
    assert_eq!(row.removed_count(row.id), 0);

    // Standalone row returns 1 on removed_count, 0 on repeat.
    let solo = sink
        .open(
            Arc::clone(&index),
            "m",
            "grpc://solo-count:9000",
            None,
            None,
        )
        .expect("standalone row opens");
    assert_eq!(solo.removed_count(solo.id), 1);
    assert_eq!(solo.removed_count(solo.id), 0);
}

#[test]
fn enroll_member_checked_validates_u16_dp_rank_bounds() {
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let engine = "grpc://rank-bounds:9000";
    let carrier_url = format!("{engine}@0");
    let max_url = format!("{engine}@65535");
    let over_url = format!("{engine}@65536");

    let pending = sink.prepare_engine(engine);
    assert_eq!(
        sink.enroll_member_checked(engine, &over_url, Some(65_536)),
        MemberEnroll::Unavailable
    );
    let row = sink
        .open(
            Arc::clone(&index),
            "m",
            &carrier_url,
            Some(0),
            Some(pending),
        )
        .expect("shared row opens");

    assert_eq!(
        sink.enroll_member_checked(engine, &over_url, Some(65_536)),
        MemberEnroll::Unavailable
    );
    assert!(index.worker_id(&over_url).is_none());

    assert_eq!(
        sink.enroll_member_checked(engine, &max_url, Some(65_535)),
        MemberEnroll::Attached
    );
    let max_id = index.worker_id(&max_url).expect("rank 65_535 interned");
    assert_eq!(
        admit(&sink, row.id, &stored(1, 2_000, Some(65_535))),
        BatchOutcome::Applied
    );
    assert_eq!(applied(&sink, row.id, u16::MAX), Some(1));
    assert_eq!(index.worker_block_count(max_id), 1);
    assert_eq!(row.removed_count(row.id), 2);
}

#[test]
fn concurrent_remove_member_waits_for_in_progress_removed_count_and_keeps_retired_series_absent() {
    use std::sync::mpsc;

    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_worker::{
        kv_events::KvEventHost as _,
        metrics::series::{self as worker_series, WorkerSeriesRecorder},
    };

    struct PauseGaugeRecorder<R> {
        inner: Arc<R>,
        metric: &'static str,
        worker_url: String,
        entered: Mutex<Option<mpsc::Sender<()>>>,
        release: Mutex<Option<mpsc::Receiver<()>>>,
    }

    impl<R: metrics::Recorder> metrics::Recorder for PauseGaugeRecorder<R> {
        fn describe_counter(
            &self,
            key: metrics::KeyName,
            unit: Option<metrics::Unit>,
            description: metrics::SharedString,
        ) {
            self.inner.describe_counter(key, unit, description);
        }

        fn describe_gauge(
            &self,
            key: metrics::KeyName,
            unit: Option<metrics::Unit>,
            description: metrics::SharedString,
        ) {
            self.inner.describe_gauge(key, unit, description);
        }

        fn describe_histogram(
            &self,
            key: metrics::KeyName,
            unit: Option<metrics::Unit>,
            description: metrics::SharedString,
        ) {
            self.inner.describe_histogram(key, unit, description);
        }

        fn register_counter(
            &self,
            key: &metrics::Key,
            metadata: &metrics::Metadata<'_>,
        ) -> metrics::Counter {
            self.inner.register_counter(key, metadata)
        }

        fn register_gauge(
            &self,
            key: &metrics::Key,
            metadata: &metrics::Metadata<'_>,
        ) -> metrics::Gauge {
            if key.name() == self.metric
                && key
                    .labels()
                    .any(|label| label.key() == "worker" && label.value() == self.worker_url)
            {
                if let Some(entered) = self.entered.lock().take() {
                    let _ = entered.send(());
                }
                if let Some(release) = self.release.lock().take() {
                    let _ = release.recv();
                }
            }
            self.inner.register_gauge(key, metadata)
        }

        fn register_histogram(
            &self,
            key: &metrics::Key,
            metadata: &metrics::Metadata<'_>,
        ) -> metrics::Histogram {
            self.inner.register_histogram(key, metadata)
        }
    }

    const ENGINE: &str = "grpc://removed-count-race-14024:9000";
    let series = worker_series::installed_or_default();
    let recorder = Arc::new(WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    ));
    let listed = |url: &str| {
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        let label = format!("worker=\"{url}\"");
        rendered.lines().any(|line| line.contains(&label))
    };

    let block_sizes = Arc::new(DashMap::new());
    let host = Arc::new(IndexHost {
        indexers: Arc::new(DashMap::new()),
        sink: Arc::new(IndexSink::new(Arc::clone(&block_sizes))),
        block_sizes,
        shared_engines: true,
    });
    let rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(ENGINE)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(0, 2)
            .build(),
    );
    let rank1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(ENGINE)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(1, 2)
            .build(),
    );
    let rank1_url = rank1.url().to_string();

    metrics::with_local_recorder(&*recorder, || {
        Metrics::init_kv_event_series(rank0.url());
        Metrics::init_kv_event_series(&rank1_url);
        let ticket = host.enroll(&rank0, "m");
        assert_eq!(
            host.enroll_member_checked(ENGINE, &rank1, "m"),
            MemberEnroll::Attached
        );
        let (feed, row_id) = host.open(ticket, &rank0, "m").expect("shared row opens");
        let index = host.indexers.get("m").map(|r| Arc::clone(&r)).unwrap();
        assert_eq!(
            admit(&host.sink, row_id, &stored(1, 1_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&host.sink, row_id, &stored(1, 2_000, Some(1))),
            BatchOutcome::Applied
        );
        assert!(listed(&rank1_url), "rank 1 publishes its KV index series");
        assert!(index.worker_id(&rank1_url).is_some());

        let witness = Arc::downgrade(&rank1);
        Metrics::remove_worker_metrics(&rank1_url, Arc::downgrade(&rank1));
        assert!(!listed(&rank1_url), "retiring drops existing series");

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let pause_recorder = Arc::new(PauseGaugeRecorder {
            inner: Arc::clone(&recorder),
            metric: "smg_kv_event_degraded_ranks",
            worker_url: rank1_url.clone(),
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(Some(release_rx)),
        });
        let remove_row = std::thread::spawn(move || {
            metrics::with_local_recorder(&*pause_recorder, || feed.removed_count(row_id))
        });

        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("removed_count did not reach rank 1's final gauge write");

        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let host_b = Arc::clone(&host);
        let recorder_b = Arc::clone(&recorder);
        let url_b = rank1_url.clone();
        let remove_member = std::thread::spawn(move || {
            let writer = rank1;
            let _ = started_tx.send(());
            let freed = metrics::with_local_recorder(&*recorder_b, || {
                host_b.remove_member_count(ENGINE, &url_b)
            });
            drop(writer);
            let _ = done_tx.send(freed);
        });
        started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("member cleanup thread started");

        let returned_early = done_rx.recv_timeout(Duration::from_millis(100));
        series.run_upkeep();
        let retired_before_purge = series.is_retired(&rank1_url);
        let _ = release_tx.send(());

        let purged = remove_row.join().expect("removed_count thread joins");
        remove_member.join().expect("remove_member thread joins");
        let member_freed = returned_early
            .or_else(|_| done_rx.recv_timeout(Duration::from_secs(5)))
            .expect("remove_member_count finishes");

        assert!(
            !listed(&rank1_url),
            "purge_worker must not recreate retired series for departing non-carrier"
        );
        assert!(
            retired_before_purge,
            "retired state must survive upkeep until target purge completes"
        );
        assert!(
            returned_early.is_err(),
            "remove_member_count must wait for an in-progress row purge before returning"
        );
        assert_eq!(purged, 2);
        assert_eq!(member_freed, 0);
        assert_eq!(index.current_size(), 0);
        assert!(index.worker_id(&rank1_url).is_none());
        assert_eq!(witness.strong_count(), 0);
        series.run_upkeep();
        assert!(!series.is_retired(&rank1_url));
    });
}

#[test]
fn removed_count_retains_target_worker_handles_through_purge_without_member_removal() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_worker::{
        kv_events::KvEventHost as _,
        metrics::series::{self as worker_series, WorkerSeriesRecorder},
    };

    const ENGINE: &str = "grpc://target-guard-14024:9000";
    let series = worker_series::installed_or_default();
    let recorder = Arc::new(WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    ));
    let listed = |url: &str| {
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        let label = format!("worker=\"{url}\"");
        rendered.lines().any(|line| line.contains(&label))
    };

    let block_sizes = Arc::new(DashMap::new());
    let host = IndexHost {
        indexers: Arc::new(DashMap::new()),
        sink: Arc::new(IndexSink::new(Arc::clone(&block_sizes))),
        block_sizes,
        shared_engines: true,
    };
    let rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(ENGINE)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(0, 2)
            .build(),
    );
    let rank1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(ENGINE)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(1, 2)
            .build(),
    );
    let rank1_url = rank1.url().to_string();

    metrics::with_local_recorder(&*recorder, || {
        Metrics::init_kv_event_series(rank0.url());
        Metrics::init_kv_event_series(&rank1_url);
        let ticket = host.enroll(&rank0, "m");
        assert_eq!(
            host.enroll_member_checked(ENGINE, &rank1, "m"),
            MemberEnroll::Attached
        );
        let (feed, row_id) = host.open(ticket, &rank0, "m").expect("shared row opens");
        assert_eq!(
            admit(&host.sink, row_id, &stored(1, 2_000, Some(1))),
            BatchOutcome::Applied
        );
        assert!(listed(&rank1_url));

        let witness = Arc::downgrade(&rank1);
        Metrics::remove_worker_metrics(&rank1_url, Arc::downgrade(&rank1));
        drop(rank1);
        series.run_upkeep();

        assert_eq!(feed.removed_count(row_id), 2);
        assert!(
            !listed(&rank1_url),
            "target worker handle must keep retired state alive through purge_worker"
        );
        assert_eq!(witness.strong_count(), 0);
        series.run_upkeep();
        assert!(!series.is_retired(&rank1_url));
    });
}

#[test]
fn in_progress_removed_count_does_not_block_enroll_and_same_url_replaces_worker_handle() {
    use std::sync::mpsc;

    use smg_worker::kv_events::KvEventHost as _;

    const ENGINE: &str = "grpc://mid-purge-enroll-14024:9000";
    let block_sizes = Arc::new(DashMap::new());
    let host = Arc::new(IndexHost {
        indexers: Arc::new(DashMap::new()),
        sink: Arc::new(IndexSink::new(Arc::clone(&block_sizes))),
        block_sizes,
        shared_engines: true,
    });
    let make_worker = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(ENGINE)
                .connection_mode(ConnectionMode::Grpc)
                .dp_config(rank, 3)
                .build(),
        )
    };

    let rank0 = make_worker(0);
    let rank1_pending_v1 = make_worker(1);
    let rank1_pending_v2 = make_worker(1);
    let rank1_open_v3 = make_worker(1);
    let rank2 = make_worker(2);

    let ticket = host.enroll(&rank0, "m");
    let weak_v1 = Arc::downgrade(&rank1_pending_v1);
    assert_eq!(
        host.enroll_member_checked(ENGINE, &rank1_pending_v1, "m"),
        MemberEnroll::Attached
    );
    drop(rank1_pending_v1);
    assert_eq!(weak_v1.strong_count(), 1, "pending queue retains worker");
    assert_eq!(
        host.enroll_member_checked(ENGINE, &rank1_pending_v2, "m"),
        MemberEnroll::Attached
    );
    assert_eq!(
        weak_v1.strong_count(),
        0,
        "re-enrolling same URL in pending queue releases replaced worker"
    );

    let weak_v2 = Arc::downgrade(&rank1_pending_v2);
    let (feed, row_id) = host.open(ticket, &rank0, "m").expect("shared row opens");
    drop(rank1_pending_v2);
    assert_eq!(weak_v2.strong_count(), 1, "open target retains worker");
    assert_eq!(
        host.enroll_member_checked(ENGINE, &rank1_open_v3, "m"),
        MemberEnroll::Attached
    );
    assert_eq!(
        weak_v2.strong_count(),
        0,
        "same-URL replacement on open row releases previous worker handle"
    );
    drop(rank1_open_v3);

    let index = host.indexers.get("m").map(|r| Arc::clone(&r)).unwrap();
    assert_eq!(
        admit(&host.sink, row_id, &stored(1, 1_000, Some(0))),
        BatchOutcome::Applied
    );
    let raw_row = host.sink.row(row_id).expect("open row");
    let hold_purge = raw_row.refused_members.lock();
    let sink_for_purge = Arc::clone(&host.sink);
    let remove_row = std::thread::spawn(move || sink_for_purge.removed_count(row_id));

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !raw_row.state.lock().removed {
        assert!(
            std::time::Instant::now() < deadline,
            "removed_count did not mark row removed"
        );
        std::thread::yield_now();
    }

    drop(feed);
    let (enroll_tx, enroll_rx) = mpsc::channel();
    let host_for_enroll = Arc::clone(&host);
    let enroll_probe = std::thread::spawn(move || {
        let outcome = host_for_enroll.enroll_member_checked(ENGINE, &rank2, "m");
        let _ = enroll_tx.send(outcome);
    });
    let enroll_result = enroll_rx.recv_timeout(Duration::from_secs(5));
    let admit_outcome = admit(&host.sink, row_id, &stored(2, 2_000, Some(0)));
    let cursor = host.sink.cursor(row_id, 0);
    host.sink.reconnected(row_id);
    host.sink.resync(row_id, None, ResyncReason::DataLoss);
    let rows_during_purge = host.sink.rows.len();
    let engine_row_open = matches!(
        host.sink.engine_rows.lock().get(ENGINE),
        Some(EngineRow::Open(id)) if *id == row_id
    );

    drop(hold_purge);
    drop(raw_row);
    let purged = remove_row.join().expect("removed_count joins");
    enroll_probe.join().expect("enroll probe joins");

    assert_eq!(
        enroll_result.expect("enroll_member_checked must not block on an in-progress row purge"),
        MemberEnroll::Unavailable,
        "enroll_member_checked must return Unavailable without blocking on row purge"
    );
    assert_eq!(admit_outcome, BatchOutcome::Skipped);
    assert_eq!(cursor, None);
    assert_eq!(
        rows_during_purge, 1,
        "row stays indexed until purge finishes"
    );
    assert!(engine_row_open);
    assert_eq!(purged, 2);
    assert_eq!(host.sink.rows.len(), 0);
    assert_eq!(host.sink.engine_rows.lock().len(), 0);
    assert_eq!(index.current_size(), 0);
}

#[test]
fn removing_a_worker_degraded_by_a_large_gap_resets_degraded_ranks() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::policies::kv_index::event_monitor::recovery::GAP_CLEAR_THRESHOLD;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let far = 2 + GAP_CLEAR_THRESHOLD + 1;

    metrics::with_local_recorder(&recorder, || {
        let standalone_label = "worker=\"grpc://w1:9000\"";
        Metrics::init_kv_event_series("grpc://w1:9000");
        let (index, sink, _row, id) = opened(None);
        assert_eq!(
            admit(&sink, id, &stored(1, 1_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&sink, id, &stored(far, 2_000, Some(0))),
            BatchOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        sink.reconnected(id);
        assert_eq!(
            admit(&sink, id, &stored(far, 2_000, Some(0))),
            BatchOutcome::Applied
        );
        assert!(sink.cursor(id, 0).expect("rank 0 cursor").degraded);
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[standalone_label]),
            Some(1.0)
        );
        sink.removed(id);
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[standalone_label]),
            Some(0.0)
        );
        assert_eq!(index.worker_id("grpc://w1:9000"), None);

        let engine = "grpc://dp-large-gap:9000";
        let rank0 = format!("{engine}@0");
        let rank1 = format!("{engine}@1");
        let rank0_label = format!("worker=\"{rank0}\"");
        let rank1_label = format!("worker=\"{rank1}\"");
        Metrics::init_kv_event_series(&rank0);
        Metrics::init_kv_event_series(&rank1);
        let shared_index = Arc::new(KvIndex::chain());
        let shared_sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
        let pending = shared_sink.prepare_engine(engine);
        let _shared_row = shared_sink
            .open(
                Arc::clone(&shared_index),
                "m",
                &rank0,
                Some(0),
                Some(pending),
            )
            .expect("intern rank 0");
        let shared_id = _shared_row.id;
        assert_eq!(
            shared_sink.enroll_member_checked(engine, &rank1, Some(1)),
            MemberEnroll::Attached
        );

        assert_eq!(
            admit(&shared_sink, shared_id, &stored(1, 3_000, Some(0))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&shared_sink, shared_id, &stored(1, 4_000, Some(1))),
            BatchOutcome::Applied
        );
        assert_eq!(
            admit(&shared_sink, shared_id, &stored(far, 5_000, Some(1))),
            BatchOutcome::Gap {
                expected: 2,
                received: far,
            }
        );
        assert_eq!(
            admit(&shared_sink, shared_id, &stored(far, 5_000, Some(1))),
            BatchOutcome::Applied
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank0_label]),
            Some(0.0)
        );
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank1_label]),
            Some(1.0)
        );
        shared_sink.remove_member(engine, &rank1);
        assert_eq!(
            series_value(&handle, "smg_kv_event_degraded_ranks", &[&rank1_label]),
            Some(0.0)
        );
    });
}
