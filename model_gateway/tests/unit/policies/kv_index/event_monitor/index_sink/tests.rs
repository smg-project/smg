use std::time::Duration;

use openai_protocol::worker::ConnectionMode;
use smg_grpc_client::common_proto::{KvBlock, KvBlocksStored, KvCacheEvent, KvSnapshotChunk};
use smg_worker::{
    identity::basic::Worker,
    kv_events::{batch_facts, batch_rank, KvEventCollector, SubscriptionKind},
};

use super::{super::IndexHost, *};
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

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
        .open(
            Arc::clone(&index),
            "m",
            "grpc://w1:9000",
            "grpc://w1:9000",
            rank,
            false,
        )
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

/// Reopening the same worker creates a new row that accepts any first sequence.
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
        .open(
            Arc::clone(&index),
            "m",
            "grpc://w1:9000",
            "grpc://w1:9000",
            None,
            false,
        )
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

/// A subscription resumes from the last applied sequence even while replay is pending.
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

/// A resync naming a different rank leaves a pinned row alone.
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

/// Abandoning a malformed snapshot resets every cursor even if the sink saw it as complete.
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

/// The sink clears on the first chunk's batch.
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

/// A task panic can drop the row without removing the worker.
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

/// At dispatch, the removal job must take the collector's hold on the row so it can still
/// remove the blocks if the task is aborted before the job runs.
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

/// `Applied` means the cursor took the batch. Even an unindexed rank's stored block can
/// confirm the model's block size.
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

/// Registration can seed a size but cannot override one learned from stored blocks.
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

/// Discarding a degraded row zeroes `smg_kv_event_degraded_ranks` so a reopened feed
/// receiving healthy sequential batches does not retain the stale count.
#[test]
fn removing_a_degraded_row_resets_degraded_ranks_before_reopen() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let degraded_gauge = || {
        handle
            .render()
            .lines()
            .find(|line| {
                line.starts_with("smg_kv_event_degraded_ranks{")
                    && line.contains("worker=\"grpc://w1:9000\"")
            })
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse::<f64>().ok())
    };

    metrics::with_local_recorder(&recorder, || {
        Metrics::init_kv_event_series("grpc://w1:9000");
        let (index, sink, _row, id) = opened(None);
        assert_eq!(
            admit(&sink, id, &stored(1, 1_000, Some(0))),
            BatchOutcome::Applied
        );
        // Skipping seq 2 starts gap recovery; failing to replay seq 2 after reconnect degrades rank 0.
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
            .open(
                Arc::clone(&index),
                "m",
                "grpc://w1:9000",
                "grpc://w1:9000",
                None,
                false,
            )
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

/// One engine row indexes all four attached DP ranks with zero `other_rank` drops,
/// guards resyncs, isolates member removals, and flags late-joining ranks for resync.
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

        sink.prepare_engine(engine);
        // Rank 1 enrolled while engine row is pending; ranks 2 & 3 enrolled after open.
        assert!(!sink.enroll_member(engine, &urls[1], Some(1)));
        let _row = sink
            .open(Arc::clone(&index), "m", engine, &urls[0], Some(0), true)
            .expect("intern rank 0");
        let id = _row.id;
        assert!(!sink.enroll_member(engine, &urls[2], Some(2)));
        assert!(!sink.enroll_member(engine, &urls[3], Some(3)));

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

        // Resync guards against unattached ranks and resets the whole row for an attached rank.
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

        // Re-populate rank 3 so snapshot chunk 0 proves it clears all ranks before chunk 0 & 1 populate 0 and 2.
        assert_eq!(
            admit(&sink, id, &stored(2, 4_000, Some(3))),
            BatchOutcome::Applied
        );
        assert_eq!(
            index.worker_block_count(index.worker_id(&urls[3]).unwrap()),
            1
        );

        // Snapshot chunk 0 clears all ranks, then chunk 0 & 1 populate ranks 0 and 2.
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

        // Removing rank 2 evicts only rank 2; a later batch for rank 2 moves its cursor
        // so re-enrolling rank 2 asks the collector to resync (`true`).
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
        assert!(
            sink.enroll_member(engine, &urls[2], Some(2)),
            "late re-join after rank 2 batches arrived requests resync"
        );

        sink.removed(id);
        assert_eq!(index.current_size(), 0);
        for url in &urls {
            assert!(index.worker_id(url).is_none(), "{url} purged");
        }
    });
}

/// Unranked batches route to rank 0 on shared rows: rank 0 joining after an unranked
/// batch requests a resync, while an upper rank joining after one does not.
#[test]
fn a_late_joining_rank_zero_after_unranked_batches_requests_resync_and_upper_rank_does_not() {
    // Carrier is rank 1; unranked batch moves cursor 0 without entering rank 1's index, so late-joining rank 0 resyncs.
    let engine_a = "grpc://dp-unranked-a:9000";
    let a0 = format!("{engine_a}@0");
    let a1 = format!("{engine_a}@1");
    let index_a = Arc::new(KvIndex::chain());
    let sink_a = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    sink_a.prepare_engine(engine_a);
    let _row_a = sink_a
        .open(Arc::clone(&index_a), "m", engine_a, &a1, Some(1), true)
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
    assert!(
        sink_a.enroll_member(engine_a, &a0, Some(0)),
        "rank 0 joining after unranked batches moved cursor 0 must request resync"
    );

    // Carrier is rank 0; unranked batch belongs to rank 0, so late-joining rank 1 does not resync.
    let engine_b = "grpc://dp-unranked-b:9000";
    let b0 = format!("{engine_b}@0");
    let b1 = format!("{engine_b}@1");
    let index_b = Arc::new(KvIndex::chain());
    let sink_b = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    sink_b.prepare_engine(engine_b);
    let _row_b = sink_b
        .open(Arc::clone(&index_b), "m", engine_b, &b0, Some(0), true)
        .expect("intern rank 0");
    assert_eq!(
        admit(&sink_b, _row_b.id, &stored(1, 2_000, None)),
        BatchOutcome::Applied
    );
    assert!(
        !sink_b.enroll_member(engine_b, &b1, Some(1)),
        "upper rank joining after rank-0 unranked batch needs no resync"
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

    sink.prepare_engine(engine);
    assert!(!sink.enroll_member(engine, &rank1, Some(1)));

    let engine_guard = sink.engine_rows.lock();
    let open_handle = {
        let sink = Arc::clone(&sink);
        let index = Arc::clone(&index);
        let rank0 = rank0.clone();
        std::thread::spawn(move || sink.open(index, "m", engine, &rank0, Some(0), true))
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

/// On a shared row, an unranked seq-1 restart routes strictly to rank 0 and must not
/// erase a sibling rank's fresh post-restart block or reset its cursor.
#[test]
fn an_unranked_restart_on_a_shared_row_routes_to_rank_zero_and_keeps_rank_ones_blocks() {
    let engine = "grpc://dp-restart:9000";
    let rank0 = format!("{engine}@0");
    let rank1 = format!("{engine}@1");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    sink.prepare_engine(engine);
    let _row = sink
        .open(Arc::clone(&index), "m", engine, &rank0, Some(0), true)
        .expect("intern rank 0");
    let id = _row.id;
    assert!(!sink.enroll_member(engine, &rank1, Some(1)));

    assert_eq!(
        admit(&sink, id, &stored(5, 1_000, Some(0))),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(&sink, id, &stored(5, 2_000, Some(1))),
        BatchOutcome::Applied
    );
    // Rank 1 restarts at seq 1 and stores fresh block 3_000.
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

    // Unranked seq 1 triggers rank 0's restart and must leave rank 1 untouched.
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

/// Removing a rank after batches were admitted and immediately re-enrolling it with
/// no intervening batch must still request a resync, without leaking a detached
/// rank's pending replay gap onto the carrier on a later stream resync.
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

        sink.prepare_engine(engine);
        let _row = sink
            .open(Arc::clone(&index), "m", engine, &rank0, Some(0), true)
            .expect("intern rank 0");
        let id = _row.id;
        assert!(!sink.enroll_member(engine, &rank1, Some(1)));
        assert!(!sink.enroll_member(engine, &rank2, Some(2)));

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

        assert!(
            sink.enroll_member(engine, &rank2, Some(2)),
            "immediate rejoin without an intervening batch must request resync"
        );
        assert!(
            sink.enroll_member(engine, &rank1, Some(1)),
            "immediate rejoin after a seq-0 batch must request resync"
        );

        // Detach rank 2 again with a pending gap; a subsequent stream resync must not
        // fold rank 2's dropped replay onto rank 0.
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

/// On a shared row, an unranked gap and ranked-0 recovery affect only rank 0's
/// degraded gauge and never leave a sibling's gauge stuck above zero.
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
        sink.prepare_engine(engine);
        let _row = sink
            .open(Arc::clone(&index), "m", engine, &rank0, Some(0), true)
            .expect("intern rank 0");
        let id = _row.id;
        assert!(!sink.enroll_member(engine, &rank1, Some(1)));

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

/// On a shared row, an unranked restart on rank 0 must not aggregate a sibling's
/// pending replay gap onto the carrier; each rank charges its own misses and resync.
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
        sink.prepare_engine(engine);
        let _row = sink
            .open(Arc::clone(&index), "m", engine, &rank0, Some(0), true)
            .expect("intern rank 0");
        let id = _row.id;
        assert!(!sink.enroll_member(engine, &rank1, Some(1)));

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
        // Unranked seq 1 restarts only rank 0 (which has 0 pending batches).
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

        // Rank 1's own restart (seq 1 < cursor 2) charges its 3 pending batches and resync to rank 1.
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

/// A shared row opened with a nonzero carrier routes unranked batches strictly to rank 0
/// from batch 0, so its own ranked blocks survive an upper rank joining without resync;
/// a standalone row (`shared = false`) is never lazily promoted.
#[test]
fn a_shared_nonzero_carrier_ignores_unranked_batches_and_standalone_rows_do_not_promote() {
    let engine = "grpc://dp-nonzero-unranked:9000";
    let rank1 = format!("{engine}@1");
    let rank2 = format!("{engine}@2");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    sink.prepare_engine(engine);
    let _row = sink
        .open(Arc::clone(&index), "m", engine, &rank1, Some(1), true)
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

    assert!(
        !sink.enroll_member(engine, &rank2, Some(2)),
        "unseen upper rank joining a shared nonzero carrier needs no resync"
    );
    assert_eq!(
        index.worker_block_count(rank1_id),
        1,
        "rank 1's block stays intact when rank 2 joins"
    );

    // Standalone rows stay unshared and ignore member enrollment.
    let solo_engine = "grpc://solo-no-promote:9000";
    let solo1 = format!("{solo_engine}@1");
    let solo2 = format!("{solo_engine}@2");
    sink.prepare_engine(solo_engine);
    let solo_row = sink
        .open(Arc::clone(&index), "m", solo_engine, &solo1, Some(1), false)
        .expect("intern standalone rank 1");
    assert!(!sink.enroll_member(solo_engine, &solo2, Some(2)));
    assert!(index.worker_id(&solo2).is_none());
    assert!(sink
        .row(solo_row.id)
        .unwrap()
        .state
        .lock()
        .targets
        .is_none());
}

/// A rank whose batch arrived on a shared row still requests a resync when it joins
/// after a stream resync resets its cursor in place, and enrolling a sibling preserves
/// attached ranks' pending replays so a refused resume counts their missed batches.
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

        sink.prepare_engine(engine);
        let _row = sink
            .open(Arc::clone(&index), "m", engine, &rank0, Some(0), true)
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
        // Enrolling rank 2 leaves rank 0's pending replay intact for OUT_OF_RANGE accounting.
        assert!(!sink.enroll_member(engine, &rank2, Some(2)));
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
        assert!(
            sink.enroll_member(engine, &rank1, Some(1)),
            "late-joining rank 1 must still request resync after cursor reset"
        );
    });
}

/// Detaching a rank with a pending gap must not cause the retried or later skipped
/// batches of that rank to request another engine-wide replay or charge the carrier.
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

        sink.prepare_engine(engine);
        let _row = sink
            .open(Arc::clone(&index), "m", engine, &rank0, Some(0), true)
            .expect("intern rank 0");
        let id = _row.id;
        assert!(!sink.enroll_member(engine, &rank1, Some(1)));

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
        assert!(
            sink.enroll_member(engine, &rank1, Some(1)),
            "rejoining after detach still requests resync"
        );
    });
}

/// Detaching rank 0 cancels any pending replay without resetting rank 0's live sequence,
/// so a reconnect before another rank-0 batch still resumes with a nonzero cursor.
#[test]
fn detaching_rank_zero_preserves_resume_sequence_while_canceling_pending_replay() {
    let engine = "grpc://dp-detach-rank0:9000";
    let rank0 = format!("{engine}@0");
    let rank1 = format!("{engine}@1");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    sink.prepare_engine(engine);
    let row = sink
        .open(Arc::clone(&index), "m", engine, &rank0, Some(0), true)
        .expect("intern rank 0");
    let id = row.id;
    assert!(!sink.enroll_member(engine, &rank1, Some(1)));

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
    assert!(
        sink.enroll_member(engine, &rank0, Some(0)),
        "rejoining rank 0 still requests resync"
    );
}

/// On a shared row, an unattached rank skips stale duplicates without rewinding its cursor
/// and detects restarts on reconnect, while still suppressing forward-gap replay requests.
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
        sink.prepare_engine(engine);
        let row = sink
            .open(Arc::clone(&index), "m", engine, &rank1, Some(1), true)
            .expect("intern rank 1");
        let id = row.id;
        assert!(!sink.enroll_member(engine, &rank2, Some(2)));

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

        // Forward gap on unattached rank advances without requesting replay.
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

        // Restart on reconnect moves rank 0's cursor without clearing attached ranks.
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
        });
        let collector = KvEventCollector::new(Arc::clone(&host));
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:2")
                .connection_mode(ConnectionMode::Grpc)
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
