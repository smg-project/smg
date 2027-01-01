use super::*;

#[tokio::test(start_paused = true)]
async fn replayed_mark_survives_rate_limited_stamps_deferrals_and_load_only_paths() {
    struct ToggleLoads {
        available: AtomicBool,
        running: AtomicU64,
    }
    impl LoadSource for ToggleLoads {
        fn load(&self, _dp_rank: Option<i32>) -> Option<common::EngineLoad> {
            if !self.available.load(Ordering::Relaxed) {
                return None;
            }
            let running = u32::try_from(self.running.load(Ordering::Relaxed)).ok()?;
            Some(common::EngineLoad {
                running_requests: running,
                max_total_num_tokens: Some(4_096),
                ..Default::default()
            })
        }
    }

    let loads = Arc::new(ToggleLoads {
        available: AtomicBool::new(true),
        running: AtomicU64::new(3),
    });
    let relay = KvEventRelay::new(RelayConfig {
        sources: vec![
            RankSource {
                rank: 0,
                endpoint: "tcp://127.0.0.1:1".to_string(),
                replay_endpoint: None,
                topic: None,
            },
            RankSource {
                rank: 1,
                endpoint: "tcp://127.0.0.1:2".to_string(),
                replay_endpoint: None,
                topic: None,
            },
        ],
        topic: "kv".to_string(),
        history_batches: 16,
        history_bytes: 1 << 20,
        replay_timeout: Duration::from_secs(1),
        replay_idle: Duration::from_millis(50),
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(2),
        heartbeat_backoff: Duration::from_secs(4),
    });
    let enc = |rank: i32, seq: u64, replayed: bool| {
        EncodedBatch::new(&common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            replayed,
            ..Default::default()
        })
    };

    let (tx, rx) = broadcast::channel(32);
    let t0 = tokio::time::Instant::now();
    let (source, source_installed) = load_slot(Some(Arc::clone(&loads) as Arc<dyn LoadSource>));
    let mut sub = Subscriber {
        snapshot: SnapshotPhase::None,
        replay: VecDeque::from([
            enc(0, 0, false),
            enc(0, 1, false),
            enc(0, 2, false),
            enc(0, 3, false),
            enc(0, 4, false),
            enc(1, 0, false),
            enc(0, 5, false),
        ]),
        refilled: false,
        pending_live: None,
        rx,
        generation: 0,
        incarnation: 77,
        sent: BTreeMap::new(),
        ranks: vec![0, 1],
        shared: Arc::clone(&relay.shared),
        endpoint: "test".to_string(),
        done: false,
        source,
        source_installed,
        engine_closed: None,
        engine_closed_checked: true,
        records_before_first_batch: true,
        load_tick: Duration::from_secs(1),
        heartbeat_interval: Duration::from_secs(2),
        heartbeat_backoff: Duration::from_secs(4),
        clocks: vec![RankClock::new(), RankClock::new()],
        subscribed_at: t0,
        next_tick: Some(t0 + Duration::from_secs(1)),
        tick_sleep: None,
        due: VecDeque::new(),
        prefer_live: false,
        sample: 0,
        last_telemetry_at: BTreeMap::new(),
        yield_before_next: false,
        has_unstamped_buffered: false,
    };

    let r0 = next_batch(&mut sub).await;
    assert_eq!((r0.dp_rank, r0.sequence_number), (Some(0), 0));
    assert!(r0.load.is_some() && !load_only_marker(&r0));
    assert!(r0.replayed);

    tokio::time::advance(Duration::from_millis(4)).await;
    let r1 = next_batch(&mut sub).await;
    assert_eq!((r1.dp_rank, r1.sequence_number), (Some(0), 1));
    assert!(r1.load.is_none());
    assert!(r1.replayed);

    tokio::time::advance(Duration::from_millis(8)).await;
    let r2 = next_batch(&mut sub).await;
    assert_eq!((r2.dp_rank, r2.sequence_number), (Some(0), 2));
    assert!(r2.load.is_none());
    assert!(r2.replayed);

    loads.running.store(7, Ordering::Relaxed);
    tokio::time::advance(Duration::from_millis(2)).await;
    let r3 = next_batch(&mut sub).await;
    assert_eq!((r3.dp_rank, r3.sequence_number), (Some(0), 3));
    assert!(r3.load.is_some() && !load_only_marker(&r3));
    assert!(r3.replayed);

    tokio::time::advance(Duration::from_millis(3)).await;
    let r4 = next_batch(&mut sub).await;
    assert_eq!((r4.dp_rank, r4.sequence_number), (Some(0), 4));
    assert!(r4.load.is_none());
    assert!(r4.replayed);

    loads.running.store(9, Ordering::Relaxed);
    tokio::time::advance(Duration::from_millis(22)).await;
    let preempted_refresh = next_batch(&mut sub).await;
    assert_eq!(
        (preempted_refresh.dp_rank, preempted_refresh.sequence_number),
        (Some(0), 4)
    );
    assert!(load_only_marker(&preempted_refresh));
    assert!(!preempted_refresh.replayed);

    let r1_0 = next_batch(&mut sub).await;
    assert_eq!((r1_0.dp_rank, r1_0.sequence_number), (Some(1), 0));
    assert!(r1_0.load.is_some() && !load_only_marker(&r1_0));
    assert!(r1_0.replayed);

    loads.available.store(false, Ordering::Relaxed);
    tokio::time::advance(Duration::from_millis(25)).await;
    let r5_no_sample = next_batch(&mut sub).await;
    assert_eq!(
        (r5_no_sample.dp_rank, r5_no_sample.sequence_number),
        (Some(0), 5)
    );
    assert!(r5_no_sample.load.is_none());
    assert!(r5_no_sample.replayed);

    loads.available.store(true, Ordering::Relaxed);
    let send_live = |rank: i32, seq: u64, replayed: bool| {
        let batch = common::KvEventBatch {
            sequence_number: seq,
            dp_rank: Some(rank),
            replayed,
            ..Default::default()
        };
        let _ = tx.send(Live::Batch(EncodedBatch::new(&batch)));
    };

    send_live(0, 6, false);
    let live_stamped = next_batch(&mut sub).await;
    assert_eq!(live_stamped.sequence_number, 6);
    assert!(live_stamped.load.is_some() && !load_only_marker(&live_stamped));
    assert!(!live_stamped.replayed);

    tokio::time::advance(Duration::from_millis(3)).await;
    send_live(0, 7, false);
    let live_skipped = next_batch(&mut sub).await;
    assert_eq!(live_skipped.sequence_number, 7);
    assert!(live_skipped.load.is_none());
    assert!(!live_skipped.replayed);

    tokio::time::advance(Duration::from_millis(2)).await;
    send_live(0, 8, true);
    let engine_replayed_skipped = next_batch(&mut sub).await;
    assert_eq!(engine_replayed_skipped.sequence_number, 8);
    assert!(engine_replayed_skipped.load.is_none());
    assert!(engine_replayed_skipped.replayed);

    loads.running.store(12, Ordering::Relaxed);
    tokio::time::advance(Duration::from_millis(10)).await;
    send_live(0, 9, true);
    let engine_replayed_deferred = next_batch(&mut sub).await;
    assert_eq!(engine_replayed_deferred.sequence_number, 9);
    assert!(
        engine_replayed_deferred.load.is_some() && !load_only_marker(&engine_replayed_deferred)
    );
    assert!(engine_replayed_deferred.replayed);

    sub.refilled = true;
    sub.replay = VecDeque::from([
        enc(0, 10, false),
        enc(0, 11, true),
        enc(0, 12, false),
        enc(0, 13, true),
    ]);
    tokio::time::advance(Duration::from_millis(25)).await;
    let refill0 = next_batch(&mut sub).await;
    assert_eq!(refill0.sequence_number, 10);
    assert!(refill0.load.is_some() && !load_only_marker(&refill0));
    assert!(!refill0.replayed);

    tokio::time::advance(Duration::from_millis(3)).await;
    let refill1 = next_batch(&mut sub).await;
    assert_eq!(refill1.sequence_number, 11);
    assert!(refill1.load.is_none());
    assert!(refill1.replayed);

    tokio::time::advance(Duration::from_millis(9)).await;
    let refill2 = next_batch(&mut sub).await;
    assert_eq!(refill2.sequence_number, 12);
    assert!(refill2.load.is_none());
    assert!(!refill2.replayed);

    loads.running.store(15, Ordering::Relaxed);
    tokio::time::advance(Duration::from_millis(2)).await;
    let refill3 = next_batch(&mut sub).await;
    assert_eq!(refill3.sequence_number, 13);
    assert!(refill3.load.is_some() && !load_only_marker(&refill3));
    assert!(refill3.replayed);

    tokio::time::advance(Duration::from_millis(3)).await;
    send_live(0, 14, false);
    let tail = next_batch(&mut sub).await;
    assert!(tail.load.is_none() && !tail.replayed);

    let trailing = wire_to_batch(
        timeout(Duration::from_millis(50), sub.next())
            .await
            .expect("trailing refresh arrived before next load tick")
            .expect("stream open")
            .expect("refresh batch"),
    );
    assert!(load_only_marker(&trailing));
    assert_eq!((trailing.dp_rank, trailing.sequence_number), (Some(0), 14));
    assert!(!trailing.replayed);

    let tick = next_batch(&mut sub).await;
    assert!(load_only_marker(&tick));
    assert!(!tick.replayed);
}

#[tokio::test]
async fn replayed_mark_holds_across_load_sourced_catchup_and_multichunk_snapshot() {
    let snap_lab = rank_lab(
        1,
        2,
        [
            Duration::from_millis(100),
            Duration::from_secs(5),
            Duration::from_secs(10),
        ],
    )
    .await;
    tokio::time::pause();

    snap_lab.relay.set_load_source(StubLoads::new(4, 1));
    snap_lab.relay.start();
    let total_blocks = i64::try_from(CHUNK_BLOCKS + 128).expect("block count fits i64");
    let mid = total_blocks / 2;
    let stored = |seq: u64, range: RangeInclusive<i64>| common::KvEventBatch {
        sequence_number: seq,
        dp_rank: Some(0),
        events: vec![common::KvCacheEvent {
            event_id: seq,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                blocks: range
                    .map(|block_hash| common::KvBlock {
                        block_hash,
                        block_size: 16,
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            })),
        }],
        ..Default::default()
    };
    snap_lab.relay.preload([
        stored(0, 1..=1),
        stored(1, 2..=mid),
        stored(2, (mid + 1)..=total_blocks),
        common::KvEventBatch {
            sequence_number: 3,
            dp_rank: Some(0),
            ..Default::default()
        },
    ]);

    let mut first = snap_lab.subscribe(0).expect("first snapshot subscriber");
    for seq in 4..=5 {
        emit_batch(
            &snap_lab.relay,
            &common::KvEventBatch {
                sequence_number: seq,
                dp_rank: Some(0),
                ..Default::default()
            },
        );
    }
    let mut late = snap_lab.subscribe(0).expect("late snapshot joiner");
    assert_eq!(snap_lab.relay.counts().snapshots_built, 1);

    const MAX_SNAPSHOT_CHUNKS: u32 = 16;
    for (stream, post_cut_replayed) in [(&mut first, false), (&mut late, true)] {
        let mut expected_count = None;
        let mut chunk_count = 0u32;
        let mut saw_unstamped_chunk = false;
        loop {
            let batch = read(stream).await;
            assert!(!load_only_marker(&batch));
            assert!(!batch.replayed);
            let marker = batch.snapshot.expect("snapshot chunk");
            let count = *expected_count.get_or_insert(marker.count);
            assert!((2..=MAX_SNAPSHOT_CHUNKS).contains(&count));
            assert_eq!(marker.count, count);
            assert_eq!(marker.index, chunk_count);
            if chunk_count == 0 {
                assert!(batch.load.is_some());
            } else if batch.load.is_none() {
                saw_unstamped_chunk = true;
            }
            chunk_count += 1;
            if chunk_count == count {
                break;
            }
        }
        assert!(chunk_count >= 2 && saw_unstamped_chunk);
        for expected in 4..=5 {
            let batch = read(stream).await;
            assert_eq!(batch.sequence_number, expected);
            assert!(batch.load.is_none());
            assert_eq!(batch.replayed, post_cut_replayed);
        }
        let refresh = timeout(Duration::from_millis(50), stream.next())
            .await
            .expect("trailing refresh arrived before first load tick")
            .expect("stream open")
            .expect("refresh batch");
        assert!(load_only_marker(&refresh));
        assert_eq!(refresh.sequence_number, 5);
        assert!(!refresh.replayed);
    }
}
