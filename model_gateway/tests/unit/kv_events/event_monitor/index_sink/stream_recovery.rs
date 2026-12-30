use std::sync::Arc;

use kv_index::ReferenceIndexer;
use metrics_exporter_prometheus::PrometheusBuilder;
use smg_worker::{
    kv_events::{
        port::{KvCursor, ResyncReason},
        KvEventCollector, SubscriptionKind,
    },
    test_support::{Script, ScriptedEngine},
};
use tonic::Status;

use super::{
    connection_reset::{
        apply_to_reference, assert_matches_reference, content_hash, event_batch, snapshot_chunks,
        stored_event, TestHost,
    },
    series_value,
};

/// When a lagged subscriber receives `DATA_LOSS`, the sink clears stale blocks and resets
/// its cursor immediately, reconnects from sequence 0, and rebuilds exact index state from
/// the replacement snapshot and subsequent live batch without degrading the rank.
#[tokio::test(start_paused = true)]
async fn slow_subscriber_data_loss_rebuilds_index_from_snapshot() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = Arc::new(recorder.handle());
    let _guard = metrics::set_default_local_recorder(&recorder);

    let b1 = event_batch(1, vec![stored_event(None, &[1, 2])]);
    let b2 = event_batch(2, vec![stored_event(None, &[10, 11])]);
    let b3 = event_batch(3, vec![stored_event(Some(2), &[3])]);

    let snapshot = snapshot_chunks(
        49,
        &[
            vec![stored_event(None, &[10, 11])],
            vec![stored_event(None, &[20, 21])],
        ],
        4,
        0,
    );
    let b50 = event_batch(50, vec![stored_event(Some(21), &[22, 23])]);

    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Stream(vec![
            Ok(b1),
            Ok(b2),
            Ok(b3),
            Err(Status::data_loss("subscriber fell behind")),
        ]),
        Script::StreamOpen(vec![
            Ok(snapshot[0].clone()),
            Ok(snapshot[1].clone()),
            Ok(b50.clone()),
        ]),
    ]));

    let worker_url = "grpc://stream-recovery-data-loss:9000";
    let worker_label = format!("worker=\"{worker_url}\"");
    let worker = engine.worker(worker_url);

    let host = Arc::new(TestHost::new(Arc::clone(&handle), worker_label.clone()));
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    host.wait_for("snapshot rebuild and live seq 50", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 50)
    })
    .await;

    let cursors: Vec<u64> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.start_sequence_number)
        .collect();
    assert_eq!(cursors, [0, 0], "data loss must reconnect from sequence 0");
    assert_eq!(host.applied_at(3), (5, Some(3), Some(5.0)));
    assert_eq!(host.applied_at(48), (2, Some(48), Some(2.0)));
    assert_eq!(host.applied_at(49), (4, Some(49), Some(4.0)));
    assert_eq!(host.applied_at(50), (6, Some(50), Some(6.0)));
    assert!(
        host.resyncs().contains(&(
            ResyncReason::DataLoss,
            0,
            Some(KvCursor::default()),
            Some(0.0),
        )),
        "data-loss resync must clear stale pre-gap blocks and reset cursor immediately"
    );

    let worker_id = host.index().worker_id(worker_url).expect("worker interned");
    let mut reference = ReferenceIndexer::new();
    for batch in [&snapshot[0], &snapshot[1], &b50] {
        apply_to_reference(&mut reference, worker_id, batch);
    }

    let evicted_chain_a = vec![content_hash(1), content_hash(2), content_hash(3)];
    let retained_chain_b = vec![content_hash(10), content_hash(11)];
    let rebuilt_chain_cd = vec![
        content_hash(20),
        content_hash(21),
        content_hash(22),
        content_hash(23),
    ];
    let unstored = vec![content_hash(99)];

    assert!(reference.find_matches(&evicted_chain_a).is_empty());
    assert_eq!(
        reference.find_matches(&retained_chain_b).get(&worker_id),
        Some(&2)
    );
    assert_eq!(
        reference.find_matches(&rebuilt_chain_cd).get(&worker_id),
        Some(&4)
    );
    assert_matches_reference(
        host.index(),
        &reference,
        worker_id,
        &[
            evicted_chain_a,
            retained_chain_b,
            rebuilt_chain_cd,
            unstored,
        ],
    );

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 50,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert!(!host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 0);
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(6.0)
    );
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(0.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_stream_errors_total",
            &[&worker_label, "error=\"data_loss\""],
        ),
        Some(1.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"data_loss\""],
        ),
        Some(1.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"snapshot\""],
        ),
        Some(1.0)
    );

    collector.on_worker_removed(worker_url).await;
    assert_eq!(host.index().current_size(), 0);
}

/// Both a mid-snapshot EOF and an out-of-order chunk abandon the incomplete snapshot and reset
/// the cursor to reconnect at sequence 0 after backoff. Partial blocks stay until the next
/// snapshot's chunk 0 clears them (`admit_snapshot_chunk`), whether or not that snapshot
/// completes, reclaiming partial runs and arena words before converging to reference state.
#[tokio::test(start_paused = true)]
async fn abandoned_snapshot_reclaims_partial_blocks_and_recovers_on_retry() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = Arc::new(recorder.handle());
    let _guard = metrics::set_default_local_recorder(&recorder);

    let eof_snapshot = snapshot_chunks(
        10,
        &[vec![stored_event(None, &[1, 2])], vec![], vec![]],
        6,
        0,
    );
    let malformed_snapshot = snapshot_chunks(
        20,
        &[
            vec![stored_event(None, &[3, 4, 5])],
            vec![stored_event(Some(5), &[6])],
            vec![stored_event(Some(6), &[7])],
        ],
        5,
        0,
    );
    let complete_snapshot = snapshot_chunks(
        30,
        &[
            vec![stored_event(None, &[10, 11, 12, 13])],
            vec![stored_event(Some(13), &[14])],
        ],
        5,
        0,
    );
    let b31 = event_batch(31, vec![stored_event(Some(14), &[15])]);

    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Stream(vec![Ok(eof_snapshot[0].clone())]),
        Script::StreamOpen(vec![
            Ok(malformed_snapshot[0].clone()),
            Ok(malformed_snapshot[2].clone()),
        ]),
        Script::StreamOpen(vec![
            Ok(complete_snapshot[0].clone()),
            Ok(complete_snapshot[1].clone()),
            Ok(b31.clone()),
        ]),
    ]));

    let worker_url = "grpc://stream-recovery-abandoned-snapshot:9000";
    let worker_label = format!("worker=\"{worker_url}\"");
    let worker = engine.worker(worker_url);

    let host = Arc::new(TestHost::new(Arc::clone(&handle), worker_label.clone()));
    let baseline_arena_bytes = host.index().chain_stats().expect("chain stats").arena_bytes;
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    host.wait_for("complete snapshot and live seq 31", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 31)
    })
    .await;

    let at_8 = host.applied_instant(8);
    let at_18 = host.applied_instant(18);
    let at_29 = host.applied_instant(29);
    assert!(
        at_18 > at_8,
        "mid-snapshot EOF retry must back off on virtual time ({at_18:?} <= {at_8:?})"
    );
    assert!(
        at_29 > at_18,
        "malformed-snapshot retry must back off on virtual time ({at_29:?} <= {at_18:?})"
    );
    let cursors: Vec<u64> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.start_sequence_number)
        .collect();
    assert_eq!(
        cursors,
        [0, 0, 0],
        "each abandoned snapshot must reconnect from sequence 0"
    );
    assert_eq!(host.applied_at(8), (2, Some(8), Some(2.0)));
    assert_eq!(host.applied_at(18), (3, Some(18), Some(3.0)));
    assert_eq!(host.applied_at(29), (4, Some(29), Some(4.0)));
    assert_eq!(host.applied_at(30), (5, Some(30), Some(5.0)));
    assert_eq!(host.applied_at(31), (6, Some(31), Some(6.0)));
    assert_eq!(
        host.resyncs(),
        vec![
            (ResyncReason::Snapshot, 0, None, None),
            (
                ResyncReason::SnapshotAbandoned,
                2,
                Some(KvCursor::default()),
                Some(2.0),
            ),
            (
                ResyncReason::Snapshot,
                2,
                Some(KvCursor::default()),
                Some(2.0),
            ),
            (
                ResyncReason::SnapshotAbandoned,
                3,
                Some(KvCursor::default()),
                Some(3.0),
            ),
            (
                ResyncReason::Snapshot,
                3,
                Some(KvCursor::default()),
                Some(3.0),
            ),
        ],
        "partial blocks must survive abandonment and reconnect until the next snapshot's chunk 0 clears them"
    );

    let worker_id = host.index().worker_id(worker_url).expect("worker interned");
    let mut reference = ReferenceIndexer::new();
    for batch in [&complete_snapshot[0], &complete_snapshot[1], &b31] {
        apply_to_reference(&mut reference, worker_id, batch);
    }

    let abandoned_eof_chain = vec![content_hash(1), content_hash(2)];
    let abandoned_malformed_chain = vec![content_hash(3), content_hash(4), content_hash(5)];
    let rejected_chunk_block = vec![content_hash(7)];
    let recovered_chain = vec![
        content_hash(10),
        content_hash(11),
        content_hash(12),
        content_hash(13),
        content_hash(14),
        content_hash(15),
    ];

    assert!(reference.find_matches(&abandoned_eof_chain).is_empty());
    assert!(reference
        .find_matches(&abandoned_malformed_chain)
        .is_empty());
    assert!(reference.find_matches(&rejected_chunk_block).is_empty());
    assert_eq!(
        reference.find_matches(&recovered_chain).get(&worker_id),
        Some(&6)
    );
    assert_matches_reference(
        host.index(),
        &reference,
        worker_id,
        &[
            abandoned_eof_chain,
            abandoned_malformed_chain,
            rejected_chunk_block,
            recovered_chain,
        ],
    );

    let stats = host.index().chain_stats().expect("chain stats");
    assert_eq!(stats.blocks_live, 6);
    assert_eq!(
        stats.runs_live, 1,
        "only the recovered chain's run may remain live: {stats:?}"
    );
    assert_eq!(
        stats.runs_died, 2,
        "runs from both abandoned snapshots must be reclaimed: {stats:?}"
    );

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 31,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert!(!host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 0);
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(6.0)
    );
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(0.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"snapshot\""],
        ),
        Some(3.0)
    );

    collector.on_worker_removed(worker_url).await;
    assert_eq!(host.index().current_size(), 0);
    let after_removal = host.index().chain_stats().expect("chain stats");
    assert_eq!(after_removal.runs_live, 0);
    assert_eq!(after_removal.blocks_live, 0);
    assert_eq!(after_removal.runs_died, stats.runs_died + stats.runs_live);
    assert_eq!(after_removal.runs_allocated, stats.runs_allocated);
    assert_eq!(after_removal.runs_free, stats.runs_free + stats.runs_live);
    assert!(after_removal.arena_free_bytes > 0);
    assert_eq!(
        after_removal
            .arena_bytes
            .checked_sub(after_removal.arena_free_bytes),
        Some(baseline_arena_bytes),
        "all allocated arena words must return to free lists: {after_removal:?}"
    );
}
