use std::time::Duration;

use engine_zmq_client::mock_engine::MOCK_DEADLINE;
use futures::StreamExt;
use smg_grpc_client::common_proto::kv_cache_event;
use tonic::Code;
use zeromq::{
    prelude::{Socket, SocketRecv, SocketSend},
    PubSocket, RouterSocket, ZmqMessage,
};

use super::*;

fn batch_at(seq: u64) -> common::KvEventBatch {
    common::KvEventBatch {
        sequence_number: seq,
        timestamp: 1.0,
        events: Vec::new(),
        dp_rank: Some(0),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    }
}

fn stored_hashes(batch: &common::KvEventBatch) -> Vec<(Option<i64>, Vec<i64>)> {
    batch
        .events
        .iter()
        .filter_map(|event| match &event.data {
            Some(kv_cache_event::Data::Stored(stored)) => Some((
                stored.parent_block_hash,
                stored.blocks.iter().map(|block| block.block_hash).collect(),
            )),
            _ => None,
        })
        .collect()
}

async fn read_batch(stream: &mut BoxStream<common::KvEventBatch>) -> common::KvEventBatch {
    tokio::time::timeout(MOCK_DEADLINE, stream.next())
        .await
        .expect("batch arrived in time")
        .expect("stream yields batch")
        .expect("ok batch")
}

async fn read_error(stream: &mut BoxStream<common::KvEventBatch>) -> Status {
    tokio::time::timeout(MOCK_DEADLINE, stream.next())
        .await
        .expect("status arrived in time")
        .expect("stream yields status")
        .expect_err("error status")
}

async fn bind_relay(
    history_batches: usize,
    with_replay: bool,
) -> (PubSocket, Option<RouterSocket>, Arc<KvEventRelay>) {
    let mut publisher = PubSocket::new();
    let endpoint = publisher
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("publisher binds")
        .to_string();
    let (router, replay_endpoint) = if with_replay {
        let mut router = RouterSocket::new();
        let endpoint = router
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("router binds")
            .to_string();
        (Some(router), Some(endpoint))
    } else {
        (None, None)
    };
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint,
            replay_endpoint,
            topic: None,
        }],
        topic: "kv".to_string(),
        history_batches,
        history_bytes: 64 << 20,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: DEFAULT_LOAD_TICK,
        heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
        heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
    });
    relay.start();
    tokio::time::timeout(MOCK_DEADLINE, async {
        while !relay.subscribed() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("relay subscribed");
    (publisher, router, relay)
}

async fn answer_replay(router: &mut RouterSocket, expected_from: u64, batches: &[(u64, &[u8])]) {
    let request = tokio::time::timeout(MOCK_DEADLINE, router.recv())
        .await
        .expect("replay request arrived")
        .expect("router recv");
    assert_eq!(request.len(), 3, "[identity, empty, start]");
    let identity = request.get(0).expect("identity frame").clone();
    assert!(request.get(1).expect("empty delimiter frame").is_empty());
    let asked = request.get(2).expect("start sequence frame").as_ref();
    assert_eq!(asked, expected_from.to_be_bytes());
    for &(seq, payload) in batches {
        let mut msg = ZmqMessage::from(identity.clone());
        msg.push_back(Vec::new().into());
        msg.push_back(seq.to_be_bytes().to_vec().into());
        msg.push_back(payload.to_vec().into());
        router.send(msg).await.expect("send replay batch");
    }
    let mut end = ZmqMessage::from(identity);
    end.push_back(Vec::new().into());
    end.push_back(END_SEQUENCE.to_vec().into());
    end.push_back(Vec::new().into());
    router.send(end).await.expect("send end marker");
}

async fn prime_at(
    publisher: &mut PubSocket,
    stream: &mut BoxStream<common::KvEventBatch>,
    seq: u64,
    payload: &[u8],
) -> common::KvEventBatch {
    tokio::time::timeout(MOCK_DEADLINE, async {
        loop {
            publisher
                .send(golden::frame(b"kv", seq, payload))
                .await
                .expect("publish initial batch");
            match tokio::time::timeout(Duration::from_millis(25), stream.next()).await {
                Ok(Some(Ok(batch))) => return batch,
                Ok(Some(Err(status))) => panic!("stream failed while priming: {status:?}"),
                Ok(None) => panic!("stream ended while priming"),
                Err(_) => {}
            }
        }
    })
    .await
    .expect("subscriber received initial batch")
}

#[test]
fn admit_at_u64_max_classifies_restart_regression_and_duplicate() {
    let mut record = RankRecord {
        cursor: Some(u64::MAX),
        started_at: Some(u64::MAX),
        ..RankRecord::new(10, usize::MAX)
    };
    let restart = |reason| Admission::Restart {
        reason,
        last: u64::MAX,
    };

    assert_eq!(
        record.admit(0, false),
        restart(RestartReason::CounterRestarted)
    );
    assert_eq!(
        record.admit(1, false),
        restart(RestartReason::CounterRestarted)
    );
    assert_eq!(
        record.admit(1, true),
        restart(RestartReason::CounterRestarted)
    );
    assert_eq!(
        record.admit(2, false),
        restart(RestartReason::SequenceRegression)
    );
    assert_eq!(
        record.admit(u64::MAX - 1, false),
        restart(RestartReason::SequenceRegression)
    );
    assert_eq!(record.admit(u64::MAX, false), Admission::Duplicate);
    assert_eq!(
        record.admit(u64::MAX, true),
        restart(RestartReason::StartupClear)
    );

    record.cursor = Some(u64::MAX - 1);
    assert_eq!(record.admit(u64::MAX, false), Admission::Accept);
    assert_eq!(record.admit(u64::MAX - 1, false), Admission::Duplicate);

    record.cursor = Some(u64::MAX - 2);
    assert_eq!(
        record.admit(u64::MAX, false),
        Admission::Gap {
            from: u64::MAX - 1,
            to: u64::MAX - 1,
        }
    );

    record.cursor = Some(500);
    assert_eq!(record.admit(501, false), Admission::Accept);
    assert_eq!(record.admit(500, false), Admission::Duplicate);
    assert_eq!(
        record.admit(503, false),
        Admission::Gap { from: 501, to: 502 }
    );
}

#[test]
fn history_handles_u64_max_without_overflow() {
    let mut history = History::new(4, usize::MAX);
    history.push(u64::MAX - 1, EncodedBatch::new(&batch_at(u64::MAX - 1)));
    history.push(u64::MAX, EncodedBatch::new(&batch_at(u64::MAX)));
    assert_eq!(history.oldest(), Some(u64::MAX - 1));
    assert_eq!(history.newest(), Some(u64::MAX));
    assert!(history.after(u64::MAX).expect("caught up").is_empty());
    assert!(history
        .unbroken_after(u64::MAX)
        .expect("caught up")
        .is_empty());
    assert_eq!(history.after(u64::MAX - 1).expect("one after").len(), 1);
    assert_eq!(history.after(u64::MAX - 2).expect("two after").len(), 2);
    assert_eq!(
        history.after(u64::MAX - 3),
        Err(Window::Behind {
            oldest: u64::MAX - 1
        })
    );

    // Non-contiguous wrap to 0 or duplicate u64::MAX must be ignored.
    history.push(0, EncodedBatch::new(&batch_at(0)));
    history.push(u64::MAX, EncodedBatch::new(&batch_at(u64::MAX)));
    assert_eq!(history.newest(), Some(u64::MAX));
    assert_eq!(history.len(), 2);

    let mut single = History::new(1, usize::MAX);
    single.push(u64::MAX, EncodedBatch::new(&batch_at(u64::MAX)));
    assert_eq!(single.oldest(), Some(u64::MAX));
    assert_eq!(single.newest(), Some(u64::MAX));
    assert!(single.after(u64::MAX).expect("single caught up").is_empty());

    // Exact boundary `to - from == max_batches` must clear stale non-contiguous state,
    // while `to - from == max_batches - 1` keeps the existing non-contiguous window untouched.
    let mut non_contiguous = History::new(4, usize::MAX);
    non_contiguous.push(0, EncodedBatch::new(&batch_at(0)));
    non_contiguous.push_lost_range(10, 13);
    assert_eq!(non_contiguous.oldest(), Some(0));
    assert_eq!(non_contiguous.newest(), Some(0));
    assert_eq!((non_contiguous.len(), non_contiguous.holes()), (1, 0));

    let mut boundary = History::new(4, usize::MAX);
    boundary.push(0, EncodedBatch::new(&batch_at(0)));
    boundary.push_lost_range(10, 14);
    assert_eq!(boundary.oldest(), Some(11));
    assert_eq!(boundary.newest(), Some(14));
    assert_eq!((boundary.len(), boundary.holes()), (4, 4));

    let mut pair = History::new(2, usize::MAX);
    pair.push_lost_range(0, 2);
    assert_eq!(pair.oldest(), Some(1));
    assert_eq!(pair.newest(), Some(2));
    assert_eq!((pair.len(), pair.holes()), (2, 2));

    // Below the boundary (`to - from < max_batches - 1`), contiguous append retains all entries.
    let mut contiguous = History::new(4, usize::MAX);
    contiguous.push(9, EncodedBatch::new(&batch_at(9)));
    contiguous.push_lost_range(10, 12);
    assert_eq!(contiguous.oldest(), Some(9));
    assert_eq!(contiguous.newest(), Some(12));
    assert_eq!((contiguous.len(), contiguous.holes()), (4, 3));

    let mut lost = History::new(4, usize::MAX);
    lost.push_lost_range(0, u64::MAX);
    assert_eq!(lost.oldest(), Some(u64::MAX - 3));
    assert_eq!(lost.newest(), Some(u64::MAX));
    assert_eq!((lost.len(), lost.holes()), (4, 4));
}

#[test]
fn counts_and_unknown_before_saturate_on_max_sequence_ranges() {
    let core = RelayCore::new(2, 4, usize::MAX);
    {
        let mut global = core.global();
        let mut rank0 = core.rank(0);
        assert!(global.lose_range(&mut rank0, Some(0), 0, u64::MAX - 1));
        assert_eq!(rank0.unknown_before(), u64::MAX);
        assert_eq!(rank0.counts.gap_batches_lost, u64::MAX);
        assert!(!global.lose_range(&mut rank0, Some(0), 0, 5));
        assert_eq!(rank0.unknown_before(), u64::MAX);
        assert_eq!(rank0.counts.gap_batches_lost, u64::MAX);
    }
    {
        let mut rank0 = core.rank(0);
        let mut rank1 = core.rank(1);
        rank0.unknown_before = 3;
        rank1.unknown_before = 5;
        rank0.counts.unknown_before_start = u64::MAX;
        rank1.counts.gap_batches_lost = 7;
        rank1.counts.unknown_before_start = 9;
    }
    assert_eq!(core.lock_all().unknown_before(), 8);
    {
        let mut rank0 = core.rank(0);
        rank0.unknown_before = u64::MAX;
    }
    assert_eq!(core.lock_all().unknown_before(), u64::MAX);

    let totals = core.counts();
    assert_eq!(totals.gap_batches_lost, u64::MAX);
    assert_eq!(totals.unknown_before_start, u64::MAX);
}

#[tokio::test]
async fn fill_computes_lost_and_unknown_before_without_overflow() {
    let payload = golden::bytes(golden::BATCH2);
    let mut router = RouterSocket::new();
    let replay_endpoint = router
        .bind("tcp://127.0.0.1:0")
        .await
        .expect("router binds")
        .to_string();

    let config_no_replay = RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint: "tcp://127.0.0.1:1".to_string(),
            replay_endpoint: None,
            topic: None,
        }],
        topic: "kv".to_string(),
        history_batches: 4,
        history_bytes: 64 << 20,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: DEFAULT_LOAD_TICK,
        heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
        heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
    };
    let shared = Arc::new(RelayCore::new(1, 4, 64 << 20));
    let (live, _) = broadcast::channel(16);
    let load_source = Arc::new(LoadSourceSlot::new());
    let mut relay = Relaying {
        config: &config_no_replay,
        source: &config_no_replay.sources[0],
        index: 0,
        shared: &shared,
        live: &live,
        normalizer: Normalizer::from_env(),
        progress: &load_source,
        event_ids: (0, 0),
    };

    let full = relay.fill(0..=u64::MAX).await;
    assert_eq!(full.recovered, 0);
    assert_eq!(full.lost, u64::MAX);
    assert_eq!(full.unknown_before, u64::MAX);
    assert_eq!(shared.rank(0).cursor, Some(u64::MAX));

    let counts = relay.record_start(u64::MAX, 0);
    assert_eq!(counts.unknown_before_start, u64::MAX);
    let counts = relay.record_start(5, 0);
    assert_eq!(counts.unknown_before_start, u64::MAX);

    shared.restart_rank(&live, 0, Some(0));
    let slice = relay.fill(10..=15).await;
    assert_eq!(slice.recovered, 0);
    assert_eq!(slice.lost, 6);
    assert_eq!(slice.unknown_before, 6);

    let config_with_replay = RelayConfig {
        sources: vec![RankSource {
            rank: 0,
            endpoint: "tcp://127.0.0.1:1".to_string(),
            replay_endpoint: Some(replay_endpoint),
            topic: None,
        }],
        ..config_no_replay
    };
    let shared2 = Arc::new(RelayCore::new(1, 8, 64 << 20));
    let mut relay2 = Relaying {
        config: &config_with_replay,
        source: &config_with_replay.sources[0],
        index: 0,
        shared: &shared2,
        live: &live,
        normalizer: Normalizer::from_env(),
        progress: &load_source,
        event_ids: (0, 0),
    };

    let (partial, ()) = tokio::join!(relay2.fill(10..=15), async {
        answer_replay(&mut router, 10, &[(12, &payload), (14, &payload)]).await;
        answer_replay(&mut router, 13, &[(14, &payload)]).await;
    });
    assert_eq!(partial.recovered, 2);
    assert_eq!(partial.lost, 4);
    assert_eq!(partial.unknown_before, 2);

    shared2.restart_rank(&live, 0, Some(0));
    let (near_max, ()) = tokio::join!(relay2.fill((u64::MAX - 2)..=(u64::MAX - 1)), async {
        answer_replay(&mut router, u64::MAX - 2, &[(u64::MAX - 1, &payload)]).await;
    });
    assert_eq!(near_max.recovered, 1);
    assert_eq!(near_max.lost, 1);
    assert_eq!(near_max.unknown_before, 1);
    assert_eq!(shared2.rank(0).cursor, Some(u64::MAX - 1));

    shared2.restart_rank(&live, 0, Some(0));
    let (at_zero, ()) = tokio::join!(relay2.fill(0..=1), async {
        answer_replay(&mut router, 0, &[(0, &payload)]).await;
    });
    assert_eq!(at_zero.recovered, 1);
    assert_eq!(at_zero.lost, 1);
    assert_eq!(at_zero.unknown_before, 0);
}

#[tokio::test]
async fn live_u64_max_duplicate_snapshot_resume_and_restart_end_to_end() {
    let (mut publisher, _, relay) = bind_relay(8, false).await;
    let payload = golden::bytes(golden::BATCH2);
    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("subscribe from zero");

    let first = prime_at(&mut publisher, &mut stream, u64::MAX - 1, &payload).await;
    assert_eq!(first.sequence_number, u64::MAX - 1);

    publisher
        .send(golden::frame(b"kv", u64::MAX, &payload))
        .await
        .expect("publish u64::MAX");
    let max_batch = read_batch(&mut stream).await;
    assert_eq!(max_batch.sequence_number, u64::MAX);

    let duplicates_before = relay.counts().live_duplicates;
    publisher
        .send(golden::frame(b"kv", u64::MAX, &payload))
        .await
        .expect("publish duplicate u64::MAX");
    tokio::time::timeout(MOCK_DEADLINE, async {
        while relay.counts().live_duplicates == duplicates_before {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("duplicate u64::MAX counted");
    assert_eq!(relay.counts().publisher_restarts, 0);
    assert_eq!(relay.counts().publisher_gaps, 0);

    // A subscriber from zero gets a snapshot cut at u64::MAX without overflowing.
    let mut snapshot_stream = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("subscribe snapshot at u64::MAX");
    let snap = read_batch(&mut snapshot_stream).await;
    assert!(snap.snapshot.is_some());
    assert_eq!(snap.sequence_number, u64::MAX);

    // A subscriber resuming at u64::MAX is caught up rather than overflowing to Behind.
    let mut resumed = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: u64::MAX,
            ..Default::default()
        })
        .expect("resume at u64::MAX");

    let old_incarnation = relay.incarnation();
    publisher
        .send(golden::frame(b"kv", 0, &payload))
        .await
        .expect("publish 0 after u64::MAX");

    for (name, sub) in [("live", &mut stream), ("resumed", &mut resumed)] {
        let ended = read_error(sub).await;
        assert_eq!(
            ended.code(),
            Code::DataLoss,
            "{name} subscriber sees DATA_LOSS on restart"
        );
    }
    assert_eq!(relay.counts().publisher_restarts, 1);
    assert_ne!(relay.incarnation(), old_incarnation);

    let mut after = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("resubscribe after restart");
    let restarted = read_batch(&mut after).await;
    assert_eq!(restarted.sequence_number, 0);

    // A second jump to u64::MAX saturates loss counters and restarts cleanly on sequence 1.
    publisher
        .send(golden::frame(b"kv", u64::MAX, &payload))
        .await
        .expect("publish second u64::MAX");
    let second_max = read_batch(&mut after).await;
    assert_eq!(second_max.sequence_number, u64::MAX);
    assert_eq!(relay.counts().gap_batches_lost, u64::MAX);

    publisher
        .send(golden::frame(b"kv", 1, &payload))
        .await
        .expect("publish 1 after second u64::MAX");
    let second_end = read_error(&mut after).await;
    assert_eq!(second_end.code(), Code::DataLoss);
    assert_eq!(relay.counts().publisher_restarts, 2);
}

#[tokio::test]
async fn live_gap_to_u64_max_recovers_u64_max_minus_one_from_replay() {
    let (mut publisher, router, relay) = bind_relay(8, true).await;
    let mut router = router.expect("replay router");
    let payload = golden::bytes(golden::BATCH2);
    answer_replay(&mut router, 0, &[(u64::MAX - 2, &payload)]).await;

    tokio::time::timeout(MOCK_DEADLINE, async {
        while relay.counts().relayed < 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("start replay relayed u64::MAX - 2");

    // Confirm ZMQ PUB/SUB delivery with a live copy of the primed sequence before sending the gap.
    tokio::time::timeout(MOCK_DEADLINE, async {
        while relay.counts().live_duplicates == 0 {
            publisher
                .send(golden::frame(b"kv", u64::MAX - 2, &payload))
                .await
                .expect("publish live copy of u64::MAX - 2");
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("live PUB/SUB connected");

    let mut stream = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: u64::MAX - 2,
            ..Default::default()
        })
        .expect("subscribe at u64::MAX - 2");

    let lost_before = relay.counts().gap_batches_lost;
    publisher
        .send(golden::frame(b"kv", u64::MAX, &payload))
        .await
        .expect("publish u64::MAX across gap");

    let reply = [(u64::MAX - 1, payload.as_slice())];
    let (received, ()) = tokio::join!(
        async {
            let mut batches = Vec::with_capacity(2);
            for _ in 0..2 {
                batches.push(read_batch(&mut stream).await);
            }
            batches
        },
        answer_replay(&mut router, u64::MAX - 1, &reply),
    );
    assert_eq!(
        received
            .iter()
            .map(|batch| batch.sequence_number)
            .collect::<Vec<_>>(),
        vec![u64::MAX - 1, u64::MAX]
    );
    assert_eq!(stored_hashes(&received[0]), vec![(Some(41), vec![42])]);
    assert_eq!(stored_hashes(&received[1]), vec![(Some(41), vec![42])]);
    let counts = relay.counts();
    assert_eq!(counts.publisher_gaps, 1);
    assert_eq!(counts.gap_batches_recovered, 1);
    assert_eq!(counts.gap_batches_lost, lost_before);
    assert_eq!(counts.undecodable_batches, 0);
}
