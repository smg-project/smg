use std::collections::{BTreeMap, BTreeSet};

use super::*;

/// Restores `LIVE_CHANNEL_FOR_TEST` on drop, including during a panic unwind.
struct LiveChannelGuard(usize);

impl LiveChannelGuard {
    fn set(capacity: usize) -> Self {
        Self(LIVE_CHANNEL_FOR_TEST.with(|cell| cell.replace(capacity)))
    }
}

impl Drop for LiveChannelGuard {
    fn drop(&mut self) {
        LIVE_CHANNEL_FOR_TEST.with(|cell| cell.set(self.0));
    }
}

async fn start_relay(ranks: i32, history_batches: usize, live_capacity: usize) -> RankLab {
    let lab = {
        let _guard = LiveChannelGuard::set(live_capacity);
        start_rank_lab(ranks, history_batches).await
    };
    assert_eq!(live_channel_capacity(), LIVE_CHANNEL);
    lab
}

fn kv_block(hash: i64) -> common::KvBlock {
    let base = (hash as u32).wrapping_mul(16);
    common::KvBlock {
        block_hash: hash,
        token_ids: vec![base, base + 1, base + 2, base + 3],
        block_size: 4,
        ..Default::default()
    }
}

fn store_batch(
    rank: i32,
    seq: u64,
    parent_block_hash: Option<i64>,
    hashes: &[i64],
) -> common::KvEventBatch {
    common::KvEventBatch {
        sequence_number: seq,
        timestamp: seq as f64,
        events: vec![common::KvCacheEvent {
            event_id: seq + 1,
            data: Some(kv_cache_event::Data::Stored(common::KvBlocksStored {
                blocks: hashes.iter().map(|&hash| kv_block(hash)).collect(),
                parent_block_hash,
                tier: Some(KvCacheTier::Device as i32),
                medium: Some("GPU".to_string()),
                ..Default::default()
            })),
        }],
        dp_rank: Some(rank),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    }
}

fn remove_batch(rank: i32, seq: u64, hashes: &[i64]) -> common::KvEventBatch {
    common::KvEventBatch {
        sequence_number: seq,
        timestamp: seq as f64,
        events: vec![common::KvCacheEvent {
            event_id: seq + 1,
            data: Some(kv_cache_event::Data::Removed(common::KvBlocksRemoved {
                block_hashes: hashes.to_vec(),
                tier: Some(KvCacheTier::Device as i32),
                medium: Some("GPU".to_string()),
                ..Default::default()
            })),
        }],
        dp_rank: Some(rank),
        snapshot: None,
        load: None,
        publisher_incarnation: 0,
        replayed: false,
    }
}

async fn read_snapshot(stream: &mut BoxStream<common::KvEventBatch>) -> Vec<common::KvEventBatch> {
    let mut chunks = Vec::new();
    let mut expected_count = None;
    let mut expected_blocks = None;
    loop {
        let chunk = read(stream).await;
        let marker = chunk.snapshot.expect("snapshot chunk marker");
        let index = u32::try_from(chunks.len()).expect("chunk count fits u32");
        assert_eq!(marker.index, index);
        assert_eq!(
            marker.count,
            *expected_count.get_or_insert(marker.count),
            "chunk count must stay constant across the snapshot"
        );
        assert_eq!(
            marker.blocks,
            *expected_blocks.get_or_insert(marker.blocks),
            "block total must stay constant across the snapshot"
        );
        assert_eq!(marker.unknown_before, 0);
        if index == 0 {
            assert!(
                chunk.events.first().is_some_and(is_cleared),
                "chunk 0 must open with KvCacheCleared"
            );
        } else {
            assert!(
                !chunk.events.iter().any(is_cleared),
                "only chunk 0 may carry KvCacheCleared"
            );
        }
        chunks.push(chunk);
        if marker.index + 1 == marker.count {
            return chunks;
        }
    }
}

fn stored_block_hashes(chunks: &[common::KvEventBatch]) -> Vec<i64> {
    chunks
        .iter()
        .flat_map(|chunk| {
            stored_hashes(chunk)
                .into_iter()
                .flat_map(|(_, hashes)| hashes)
        })
        .collect()
}

fn assert_consecutive_rank_stamps(chunks: &[common::KvEventBatch], expected_cuts: &[(i32, u64)]) {
    let mut by_rank: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for chunk in chunks {
        let rank = chunk.dp_rank.expect("snapshot chunk carries dp_rank");
        by_rank.entry(rank).or_default().push(chunk.sequence_number);
    }
    let expected: BTreeMap<i32, u64> = expected_cuts.iter().copied().collect();
    assert_eq!(
        by_rank.keys().copied().collect::<Vec<_>>(),
        expected.keys().copied().collect::<Vec<_>>()
    );
    for (rank, stamps) in by_rank {
        let cut = expected[&rank];
        for pair in stamps.windows(2) {
            assert_eq!(
                pair[0] + 1,
                pair[1],
                "rank {rank} snapshot stamps must be consecutive: {stamps:?}"
            );
        }
        assert_eq!(stamps.last().copied(), Some(cut));
    }
}

fn assert_batch_eq(
    got: common::KvEventBatch,
    expected: &common::KvEventBatch,
    relay: &KvEventRelay,
) {
    assert_eq!(
        got,
        common::KvEventBatch {
            publisher_incarnation: relay.incarnation(),
            ..expected.clone()
        }
    );
}

#[tokio::test(flavor = "current_thread")]
async fn slow_subscriber_evicted_past_live_and_history_gets_data_loss_and_rebuilds_snapshot() {
    let lab = start_relay(1, 2, 2).await;
    let mut fast = lab.subscribe(0).expect("fast subscriber");
    let mut slow = lab.subscribe(0).expect("slow subscriber");

    let initial = store_batch(0, 0, None, &[10, 11]);
    emit_batch(&lab.relay, &initial);
    assert_batch_eq(read(&mut fast).await, &initial, &lab.relay);
    assert_batch_eq(read(&mut slow).await, &initial, &lab.relay);

    let bulk_hashes: Vec<i64> = (1_000..1_000 + CHUNK_BLOCKS as i64).collect();
    let burst = [
        store_batch(0, 1, Some(11), &[12]),
        store_batch(0, 2, None, &[20]),
        remove_batch(0, 3, &[20]),
        store_batch(0, 4, None, &bulk_hashes),
        remove_batch(0, 5, &[12]),
        store_batch(0, 6, None, &[21, 22]),
    ];
    for batch in &burst {
        emit_batch(&lab.relay, batch);
        assert_batch_eq(read(&mut fast).await, batch, &lab.relay);
    }

    let status = read_error(&mut slow).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    read_end(&mut slow).await;
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
    assert_eq!(lab.relay.counts().out_of_range, 0);

    let mut rebuilt = lab.subscribe(0).expect("snapshot rebuild");
    let chunks = read_snapshot(&mut rebuilt).await;
    assert_eq!(chunks.len(), 2);
    assert_eq!(
        chunks[0].snapshot.expect("chunk 0").blocks,
        (CHUNK_BLOCKS + 4) as u64
    );
    assert_consecutive_rank_stamps(&chunks, &[(0, 6)]);

    let seen = stored_block_hashes(&chunks);
    let unique: BTreeSet<i64> = seen.iter().copied().collect();
    assert_eq!(seen.len(), unique.len());
    assert!(!unique.contains(&12));
    assert!(!unique.contains(&20));

    let mut expected: BTreeSet<i64> = bulk_hashes.into_iter().collect();
    expected.extend([10, 11, 21, 22]);
    assert_eq!(unique, expected);

    let next_live = store_batch(0, 7, Some(22), &[23]);
    emit_batch(&lab.relay, &next_live);
    assert_batch_eq(read(&mut fast).await, &next_live, &lab.relay);
    assert_batch_eq(read(&mut rebuilt).await, &next_live, &lab.relay);
    assert_eq!(lab.relay.counts().served_snapshots, 1);
}

#[tokio::test(flavor = "current_thread")]
async fn a_lag_refill_keeps_the_mark_of_an_engine_replayed_batch() {
    let lab = start_relay(1, 8, 2).await;
    let mut fast = lab.subscribe(0).expect("fast subscriber");
    let mut slow = lab.subscribe(0).expect("slow subscriber");

    let initial = store_batch(0, 0, None, &[100, 101]);
    emit_batch(&lab.relay, &initial);
    assert_batch_eq(read(&mut fast).await, &initial, &lab.relay);
    assert_batch_eq(read(&mut slow).await, &initial, &lab.relay);

    // The relay stores a batch that it took from the engine's replay with its mark, between two
    // live ones. Three batches overflow the slow subscriber's two-slot channel.
    let mut from_engine_replay = store_batch(0, 2, Some(102), &[103]);
    from_engine_replay.replayed = true;
    let burst = [
        store_batch(0, 1, Some(101), &[102]),
        from_engine_replay,
        store_batch(0, 3, Some(103), &[104]),
    ];
    for batch in &burst {
        emit_batch(&lab.relay, batch);
        assert_batch_eq(read(&mut fast).await, batch, &lab.relay);
    }

    let mut refilled = Vec::new();
    for _ in &burst {
        refilled.push(read(&mut slow).await);
    }
    assert_eq!(
        refilled
            .iter()
            .map(|batch| batch.replayed)
            .collect::<Vec<_>>(),
        [false, true, false],
        "a lag refill adds no mark of its own and keeps the one of the engine's replay"
    );
    for (got, expected) in refilled.into_iter().zip(&burst) {
        assert_batch_eq(got, expected, &lab.relay);
    }
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
}

#[tokio::test(flavor = "current_thread")]
async fn slow_subscriber_lagging_past_live_channel_only_recovers_via_history_refill() {
    let lab = start_relay(1, 8, 2).await;
    let mut fast = lab.subscribe(0).expect("fast subscriber");
    let mut slow = lab.subscribe(0).expect("slow subscriber");

    let initial = store_batch(0, 0, None, &[100, 101]);
    emit_batch(&lab.relay, &initial);
    assert_batch_eq(read(&mut fast).await, &initial, &lab.relay);
    assert_batch_eq(read(&mut slow).await, &initial, &lab.relay);

    let burst = [
        store_batch(0, 1, Some(101), &[102]),
        store_batch(0, 2, None, &[200, 201]),
        remove_batch(0, 3, &[200]),
        store_batch(0, 4, Some(201), &[202]),
    ];
    for batch in &burst {
        emit_batch(&lab.relay, batch);
        assert_batch_eq(read(&mut fast).await, batch, &lab.relay);
    }

    for expected in &burst {
        let got = read(&mut slow).await;
        assert!(
            !got.replayed,
            "a lag refill carries no mark: its age is the subscriber's own delay"
        );
        assert_batch_eq(got, expected, &lab.relay);
    }
    assert!(futures::poll!(slow.next()).is_pending());

    let resumed = store_batch(0, 5, Some(202), &[203]);
    emit_batch(&lab.relay, &resumed);
    assert_batch_eq(read(&mut fast).await, &resumed, &lab.relay);
    assert_batch_eq(read(&mut slow).await, &resumed, &lab.relay);
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
    assert_eq!(lab.relay.counts().served_snapshots, 0);
}

#[tokio::test(flavor = "current_thread")]
async fn multi_rank_slow_subscriber_data_loss_rebuilds_independent_rank_snapshots() {
    let lab = start_relay(2, 2, 2).await;
    let mut fast = lab.subscribe(0).expect("fast subscriber");
    let mut slow = lab.subscribe(0).expect("slow subscriber");

    let initial = [
        store_batch(0, 0, None, &[1_000, 1_001]),
        store_batch(1, 0, None, &[2_000, 2_001]),
    ];
    for batch in &initial {
        emit_batch(&lab.relay, batch);
        assert_batch_eq(read(&mut fast).await, batch, &lab.relay);
        assert_batch_eq(read(&mut slow).await, batch, &lab.relay);
    }

    let burst = [
        store_batch(0, 1, Some(1_001), &[1_002]),
        store_batch(1, 1, None, &[2_002]),
        remove_batch(0, 2, &[1_002]),
        remove_batch(1, 2, &[2_001]),
        store_batch(0, 3, None, &[1_003]),
        store_batch(1, 3, Some(2_002), &[2_003]),
        store_batch(0, 4, Some(1_003), &[1_004]),
    ];
    for batch in &burst {
        emit_batch(&lab.relay, batch);
        assert_batch_eq(read(&mut fast).await, batch, &lab.relay);
    }

    let status = read_error(&mut slow).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    read_end(&mut slow).await;
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
    assert_eq!(lab.relay.counts().out_of_range, 0);

    let mut rebuilt = lab.subscribe(0).expect("multi-rank snapshot");
    let chunks = read_snapshot(&mut rebuilt).await;
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].snapshot.expect("chunk 0").blocks, 7);
    assert_consecutive_rank_stamps(&chunks, &[(0, 4), (1, 3)]);

    assert_eq!(chunks[0].dp_rank, Some(0));
    assert_eq!(
        stored_hashes(&chunks[0]),
        vec![(None, vec![1_000, 1_001]), (None, vec![1_003, 1_004])]
    );
    assert_eq!(chunks[1].dp_rank, Some(1));
    assert_eq!(
        stored_hashes(&chunks[1]),
        vec![(None, vec![2_000]), (None, vec![2_002, 2_003])]
    );

    let follow_up = [
        store_batch(0, 5, Some(1_004), &[1_005]),
        store_batch(1, 4, Some(2_003), &[2_004]),
    ];
    for batch in &follow_up {
        emit_batch(&lab.relay, batch);
        assert_batch_eq(read(&mut fast).await, batch, &lab.relay);
        assert_batch_eq(read(&mut rebuilt).await, batch, &lab.relay);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn unpolled_slow_subscriber_evicted_before_first_read_gets_data_loss_and_snapshot() {
    let lab = start_relay(1, 3, 2).await;
    let mut fast = lab.subscribe(0).expect("fast subscriber");
    let mut slow = lab.subscribe(0).expect("slow subscriber");

    let burst = [
        store_batch(0, 0, None, &[50, 51]),
        store_batch(0, 1, None, &[52]),
        remove_batch(0, 2, &[51]),
        store_batch(0, 3, Some(52), &[53]),
    ];
    for batch in &burst {
        emit_batch(&lab.relay, batch);
        assert_batch_eq(read(&mut fast).await, batch, &lab.relay);
    }

    let status = read_error(&mut slow).await;
    assert_eq!(status.code(), tonic::Code::DataLoss);
    read_end(&mut slow).await;
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
    assert_eq!(lab.relay.counts().out_of_range, 0);

    let mut rebuilt = lab.subscribe(0).expect("snapshot rebuild");
    let chunks = read_snapshot(&mut rebuilt).await;
    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0].snapshot.expect("chunk 0").blocks, 3);
    assert_consecutive_rank_stamps(&chunks, &[(0, 3)]);
    assert_eq!(
        stored_hashes(&chunks[0]),
        vec![(None, vec![50]), (None, vec![52, 53])]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn unpolled_slow_subscriber_within_history_is_refilled_from_sequence_zero() {
    let lab = start_relay(1, 8, 2).await;
    let mut fast = lab.subscribe(0).expect("fast subscriber");
    let mut slow = lab.subscribe(0).expect("slow subscriber");

    let burst = [
        store_batch(0, 0, None, &[60, 61]),
        store_batch(0, 1, Some(61), &[62]),
        remove_batch(0, 2, &[60]),
        store_batch(0, 3, Some(62), &[63]),
    ];
    for batch in &burst {
        emit_batch(&lab.relay, batch);
        assert_batch_eq(read(&mut fast).await, batch, &lab.relay);
    }

    for expected in &burst {
        let got = read(&mut slow).await;
        assert!(
            !got.replayed,
            "a lag refill carries no mark: its age is the subscriber's own delay"
        );
        assert_batch_eq(got, expected, &lab.relay);
    }
    assert!(futures::poll!(slow.next()).is_pending());

    let resumed = store_batch(0, 4, Some(63), &[64]);
    emit_batch(&lab.relay, &resumed);
    assert_batch_eq(read(&mut fast).await, &resumed, &lab.relay);
    assert_batch_eq(read(&mut slow).await, &resumed, &lab.relay);
    assert_eq!(lab.relay.counts().subscribers_lagged, 1);
    assert_eq!(lab.relay.counts().served_snapshots, 0);
}
