use smg_grpc_client::common_proto::{KvBlock, KvBlocksStored, KvCacheEvent, KvSnapshotChunk};
use smg_worker::kv_events::{batch_facts, batch_rank};

use super::*;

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
        .open(Arc::clone(&index), "m", "grpc://w1:9000", rank)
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
        .open(Arc::clone(&index), "m", "grpc://w1:9000", None)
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
            .open_engine(Arc::clone(&index), "m", engine, &urls[0], Some(0))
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

/// A rank joining after unranked batches already moved cursor 0 must request a resync.
#[test]
fn a_late_joining_rank_after_unranked_batches_requests_resync() {
    let engine = "grpc://dp-unranked:9000";
    let rank0 = format!("{engine}@0");
    let rank1 = format!("{engine}@1");
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));

    sink.prepare_engine(engine);
    let _row = sink
        .open_engine(Arc::clone(&index), "m", engine, &rank0, Some(0))
        .expect("intern rank 0");
    assert_eq!(
        admit(&sink, _row.id, &stored(1, 1_000, None)),
        BatchOutcome::Applied
    );
    assert!(
        sink.enroll_member(engine, &rank1, Some(1)),
        "late rank joining after unranked batches must request resync"
    );
}

/// `open_engine` holds `row.state` before publishing `Open(id)` so a concurrent
/// `remove_member` waits until pending members are attached and cannot leave them behind.
#[test]
fn open_engine_holds_row_state_before_publishing_open_so_concurrent_remove_member_cannot_miss() {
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
        std::thread::spawn(move || sink.open_engine(index, "m", engine, &rank0, Some(0)))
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
        .expect("open_engine thread completes")
        .expect("intern rank 0");
    remove_handle
        .join()
        .expect("remove_member thread completes");

    assert!(
        locked_before_open,
        "open_engine must hold row.state before publishing Open(id)"
    );
    assert!(index.worker_id(&rank1).is_none());
    assert!(row.state.lock().extra_ranks.is_empty());
}
