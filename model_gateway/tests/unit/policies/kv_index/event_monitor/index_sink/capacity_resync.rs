use std::{sync::Arc, time::Duration};

use dashmap::DashMap;
use kv_index::ContentHash;
use openai_protocol::UNKNOWN_MODEL_ID;
use smg_grpc_client::common_proto::{KvCacheEvent, KvEventBatch, KvSnapshotChunk};
use smg_worker::{
    kv_events::{
        port::KvEventSink as _, KvEventCollector, KvEventHost as _, MemberEnroll, SubscriptionKind,
    },
    test_support::{Script, ScriptedEngine},
};
use tokio::time::timeout;

use super::{
    connection_reset::{cleared_event, content_hash, removed_event, stored_event},
    EngineRow, IndexHost, IndexSink, KvIndex, RowId,
};

fn ranked_batch(sequence: u64, dp_rank: i32, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        sequence_number: sequence,
        dp_rank: Some(dp_rank),
        events,
        ..Default::default()
    }
}

fn ranked_snapshot_chunk(
    sequence: u64,
    dp_rank: i32,
    index: u32,
    count: u32,
    blocks: u64,
    events: Vec<KvCacheEvent>,
) -> KvEventBatch {
    KvEventBatch {
        sequence_number: sequence,
        dp_rank: Some(dp_rank),
        events,
        snapshot: Some(KvSnapshotChunk {
            index,
            count,
            blocks,
            unknown_before: 0,
        }),
        ..Default::default()
    }
}

fn open_row_id(sink: &IndexSink, engine: &str) -> Option<RowId> {
    match sink.engine_rows.lock().get(engine) {
        Some(EngineRow::Open(id)) => Some(*id),
        _ => None,
    }
}

async fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
    timeout(Duration::from_secs(10), async {
        while !condition() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting until {what}"));
}

#[tokio::test(start_paused = true)]
async fn over_capacity_retry_resyncs_in_place_without_multi_engine_churn_or_missing_blocks() {
    let index = Arc::new(KvIndex::chain());
    // Fill 1021 of 1024 worker IDs, leaving space for a0, a1, and b0 while a2 and b1 wait.
    let mut fillers = Vec::with_capacity(1021);
    for i in 0..1021 {
        fillers.push(
            index
                .intern_worker(&format!("grpc://cap-filler-{i}:9000"))
                .expect("within chain index worker cap"),
        );
    }

    let indexers = Arc::new(DashMap::new());
    indexers.insert(UNKNOWN_MODEL_ID.to_string(), Arc::clone(&index));
    let block_sizes = Arc::new(DashMap::new());
    let sink = Arc::new(IndexSink::new(Arc::clone(&block_sizes)));
    let host = Arc::new(IndexHost {
        indexers,
        block_sizes,
        sink: Arc::clone(&sink),
        shared_engines: true,
    });
    let collector = KvEventCollector::new(Arc::clone(&host));

    let engine_a_url = "grpc://cap-engine-a:9000";
    let engine_a = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![
            Ok(ranked_batch(1, 0, vec![stored_event(None, &[101])])),
            Ok(ranked_batch(1, 1, vec![stored_event(None, &[201])])),
            Ok(ranked_batch(1, 2, vec![stored_event(None, &[301])])),
        ]),
        Script::StreamOpen(vec![
            Ok(ranked_snapshot_chunk(
                8,
                0,
                0,
                3,
                3,
                vec![cleared_event(), stored_event(None, &[101])],
            )),
            Ok(ranked_snapshot_chunk(
                9,
                1,
                1,
                3,
                3,
                vec![stored_event(None, &[201])],
            )),
            Ok(ranked_snapshot_chunk(
                10,
                2,
                2,
                3,
                3,
                vec![stored_event(None, &[301])],
            )),
            Ok(ranked_batch(11, 2, vec![stored_event(Some(301), &[302])])),
        ]),
    ]));

    let engine_b_url = "grpc://cap-engine-b:9000";
    let engine_b = ScriptedEngine::new(Script::Sequence(vec![
        Script::StreamOpen(vec![
            Ok(ranked_batch(1, 0, vec![stored_event(None, &[401])])),
            Ok(ranked_batch(1, 1, vec![stored_event(None, &[501])])),
        ]),
        Script::StreamOpen(vec![
            Ok(ranked_batch(1, 0, vec![stored_event(None, &[401])])),
            Ok(ranked_batch(1, 1, vec![stored_event(None, &[501])])),
            Ok(ranked_batch(2, 0, vec![removed_event(&[401])])),
        ]),
    ]));

    let a0 = engine_a.rank_worker(engine_a_url, 0, 3);
    let a1 = engine_a.rank_worker(engine_a_url, 1, 3);
    let a2 = engine_a.rank_worker(engine_a_url, 2, 3);
    let b0 = engine_b.rank_worker(engine_b_url, 0, 2);
    let b1 = engine_b.rank_worker(engine_b_url, 1, 2);

    collector
        .on_worker_added(&a0, SubscriptionKind::Events)
        .await;
    assert_eq!(
        host.enroll_member_checked(engine_a_url, &a1, UNKNOWN_MODEL_ID),
        MemberEnroll::Attached
    );
    timeout(Duration::from_secs(5), engine_a.wait_calls(1))
        .await
        .expect("engine A subscribes");
    let row_a = open_row_id(&sink, engine_a_url).expect("engine A row open");

    collector
        .on_worker_added(&b0, SubscriptionKind::Events)
        .await;
    timeout(Duration::from_secs(5), engine_b.wait_calls(1))
        .await
        .expect("engine B subscribes");
    let row_b = open_row_id(&sink, engine_b_url).expect("engine B row open");

    assert_eq!(
        host.enroll_member_checked(engine_a_url, &a2, UNKNOWN_MODEL_ID),
        MemberEnroll::Full,
        "a2 waits while index is at 1024-worker cap"
    );
    assert_eq!(
        host.enroll_member_checked(engine_b_url, &b1, UNKNOWN_MODEL_ID),
        MemberEnroll::Full,
        "b1 waits while index is at 1024-worker cap"
    );

    let a0_id = index.worker_id(a0.url()).expect("a0 interned");
    let a1_id = index.worker_id(a1.url()).expect("a1 interned");
    let b0_id = index.worker_id(b0.url()).expect("b0 interned");

    wait_until(
        "initial and other_rank batches pass on both engines",
        || {
            index.worker_block_count(a0_id) == 1
                && index.worker_block_count(a1_id) == 1
                && sink.cursor(row_a, 2).is_some_and(|c| c.applied == 1)
                && index.worker_block_count(b0_id) == 1
                && sink.cursor(row_b, 1).is_some_and(|c| c.applied == 1)
        },
    )
    .await;

    let slot_a = collector.slot_ids(a0.url()).await;
    let slot_b = collector.slot_ids(b0.url()).await;

    index.remove_worker(fillers[0], Default::default());
    assert_eq!(
        host.enroll_member_checked(engine_a_url, &a2, UNKNOWN_MODEL_ID),
        MemberEnroll::Attached,
        "capacity retry after other_rank batches must attach and resync in place without Resync teardown"
    );
    let a2_id = index.worker_id(a2.url()).expect("a2 interned");
    assert_eq!(
        host.enroll_member_checked(engine_b_url, &b1, UNKNOWN_MODEL_ID),
        MemberEnroll::Full,
        "engine A resync must not release worker IDs for engine B to steal"
    );

    let calls_a = timeout(Duration::from_secs(5), engine_a.wait_calls(2))
        .await
        .expect("engine A reconnects in place");
    assert_eq!(
        calls_a[1].start_sequence_number, 0,
        "in-place resync must request a fresh snapshot/history from sequence 0"
    );

    wait_until("engine A snapshot and follow-up delta index a2", || {
        index.worker_block_count(a0_id) == 1
            && index.worker_block_count(a1_id) == 1
            && index.worker_block_count(a2_id) == 2
    })
    .await;

    let a2_blocks: Vec<(usize, ContentHash)> = index
        .debug_blocks()
        .into_iter()
        .filter(|(wid, _, _, _)| *wid == a2_id)
        .map(|(_, pos, content, _)| (pos, content))
        .collect();
    assert_eq!(
        a2_blocks,
        vec![(0, content_hash(301)), (1, content_hash(302))],
        "a2 must recover pre-attach block 301 at position 0 and chain 302 at position 1"
    );
    assert_eq!(
        index
            .find_matches(&[content_hash(301), content_hash(302)], false)
            .scores
            .get(&a2_id),
        Some(&2),
        "a2 matches the full two-block prefix chain with zero missing blocks"
    );
    assert_eq!(index.worker_id(a0.url()), Some(a0_id));
    assert_eq!(index.worker_id(a1.url()), Some(a1_id));
    assert_eq!(index.worker_id(a2.url()), Some(a2_id));
    assert_eq!(collector.slot_ids(a0.url()).await, slot_a);
    assert_eq!(engine_b.calls().len(), 1, "engine B saw zero restarts");
    assert_eq!(index.worker_block_count(b0_id), 1);

    index.remove_worker(fillers[1], Default::default());
    assert_eq!(
        host.enroll_member_checked(engine_b_url, &b1, UNKNOWN_MODEL_ID),
        MemberEnroll::Attached,
        "engine B capacity retry must attach and resync in place"
    );
    let b1_id = index.worker_id(b1.url()).expect("b1 interned");

    let calls_b = timeout(Duration::from_secs(5), engine_b.wait_calls(2))
        .await
        .expect("engine B reconnects in place");
    assert_eq!(calls_b[1].start_sequence_number, 0);

    wait_until(
        "engine B history replay indexes b1 and removes b0 cleanly",
        || index.worker_block_count(b1_id) == 1 && index.worker_block_count(b0_id) == 0,
    )
    .await;

    assert_eq!(
        engine_a.calls().len(),
        2,
        "engine A undisturbed by engine B"
    );
    assert_eq!(index.worker_block_count(a0_id), 1);
    assert_eq!(index.worker_block_count(a1_id), 1);
    assert_eq!(index.worker_block_count(a2_id), 2);
    assert_eq!(collector.slot_ids(b0.url()).await, slot_b);

    collector.stop().await;
    for worker in [&a0, &a1, &a2, &b0, &b1] {
        assert!(
            index.worker_id(worker.url()).is_none(),
            "{} purged on stop without leaking worker IDs",
            worker.url()
        );
    }
}

#[tokio::test(start_paused = true)]
async fn in_place_resync_cancels_in_flight_subscribe_and_coalesces_concurrent_joins() {
    let index = Arc::new(KvIndex::chain());
    let indexers = Arc::new(DashMap::new());
    indexers.insert(UNKNOWN_MODEL_ID.to_string(), Arc::clone(&index));
    let block_sizes = Arc::new(DashMap::new());
    let sink = Arc::new(IndexSink::new(Arc::clone(&block_sizes)));
    let host = Arc::new(IndexHost {
        indexers,
        block_sizes,
        sink: Arc::clone(&sink),
        shared_engines: true,
    });
    let collector = KvEventCollector::new(Arc::clone(&host));

    let engine_url = "grpc://cap-hang-engine:9000";
    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Stream(vec![
            Ok(ranked_batch(1, 0, vec![stored_event(None, &[11])])),
            Ok(ranked_batch(1, 1, vec![stored_event(None, &[21])])),
            Ok(ranked_batch(1, 2, vec![stored_event(None, &[31])])),
        ]),
        Script::Hang,
        Script::StreamOpen(vec![
            Ok(ranked_snapshot_chunk(
                5,
                0,
                0,
                3,
                3,
                vec![cleared_event(), stored_event(None, &[11])],
            )),
            Ok(ranked_snapshot_chunk(
                6,
                1,
                1,
                3,
                3,
                vec![stored_event(None, &[21])],
            )),
            Ok(ranked_snapshot_chunk(
                7,
                2,
                2,
                3,
                3,
                vec![stored_event(None, &[31])],
            )),
        ]),
    ]));

    let r0 = engine.rank_worker(engine_url, 0, 3);
    let r1 = engine.rank_worker(engine_url, 1, 3);
    let r2 = engine.rank_worker(engine_url, 2, 3);

    collector
        .on_worker_added(&r0, SubscriptionKind::Events)
        .await;
    let calls = timeout(Duration::from_secs(5), engine.wait_calls(2))
        .await
        .expect("stream 1 ended and stream 2 entered in-flight subscribe");
    assert_eq!(calls[1].start_sequence_number, 1);

    let r0_id = index.worker_id(r0.url()).expect("r0 interned");
    assert_eq!(
        host.enroll_member_checked(engine_url, &r1, UNKNOWN_MODEL_ID),
        MemberEnroll::Attached
    );
    assert_eq!(
        host.enroll_member_checked(engine_url, &r2, UNKNOWN_MODEL_ID),
        MemberEnroll::Attached
    );
    let r1_id = index.worker_id(r1.url()).expect("r1 interned");
    let r2_id = index.worker_id(r2.url()).expect("r2 interned");

    let calls = timeout(Duration::from_secs(1), engine.wait_calls(3))
        .await
        .expect("in-place resync cancels hanging subscribe ahead of its 2s deadline");
    assert_eq!(calls[2].start_sequence_number, 0);

    wait_until("all three ranks recover their snapshot blocks", || {
        index.worker_block_count(r0_id) == 1
            && index.worker_block_count(r1_id) == 1
            && index.worker_block_count(r2_id) == 1
    })
    .await;

    collector.stop().await;
}
