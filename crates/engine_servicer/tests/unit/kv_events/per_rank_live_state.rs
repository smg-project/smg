use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, Write},
    sync::{mpsc as sync_mpsc, Arc, Barrier},
    thread,
    time::Duration,
};

use futures::StreamExt;
use tokio::time::timeout;
use tonic::Code;

use super::*;

const DEADLINE: Duration = Duration::from_secs(5);

type EventSummary = (u8, Vec<i64>);
type BatchRecord = (u64, Vec<EventSummary>);

struct Prng(u64);

impl Prng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn config_for(ranks: &[i32], history_batches: usize) -> RelayConfig {
    RelayConfig {
        sources: ranks
            .iter()
            .map(|&rank| RankSource {
                rank,
                endpoint: format!("tcp://127.0.0.1:{}", 29_000 + rank),
                replay_endpoint: None,
                topic: None,
            })
            .collect(),
        topic: "kv".to_string(),
        history_batches,
        history_bytes: DEFAULT_HISTORY_BYTES,
        replay_timeout: Duration::from_secs(2),
        replay_idle: Duration::from_millis(250),
        load_tick: Duration::from_secs(3_600),
        heartbeat_interval: Duration::from_secs(3_600),
        heartbeat_backoff: Duration::from_secs(3_600),
    }
}

/// Keeps `KvEventRelay::start` from spawning live ZMQ connect tasks when tests drive `Relaying`
/// directly.
fn hold_tasks(relay: &KvEventRelay) {
    #[expect(
        clippy::disallowed_methods,
        reason = "dummy handle keeps start() from opening sockets; aborted when relay drops"
    )]
    let handle = tokio::spawn(std::future::pending());
    relay.tasks.lock().expect("tasks").push(handle);
}

fn make_relaying<'a>(relay: &'a KvEventRelay, index: usize) -> Relaying<'a> {
    Relaying {
        config: &relay.config,
        source: &relay.config.sources[index],
        index,
        shared: &relay.shared,
        live: &relay.live,
        normalizer: Normalizer::new(),
        progress: &relay.load_source,
        event_ids: (0, 0),
    }
}

fn store_payload(rank: i32, hashes: &[i64], group_idx: Option<u32>, kind: Option<&str>) -> Vec<u8> {
    let token_ids: Vec<u32> = (0..(hashes.len() * 2) as u32).collect();
    let mut ev = serde_json::json!({
        "type": "BlockStored",
        "block_hashes": hashes,
        "parent_block_hash": null,
        "token_ids": token_ids,
        "block_size": 2,
        "lora_id": null,
        "medium": "GPU",
    });
    if let Some(group) = group_idx {
        ev["group_idx"] = serde_json::json!(group);
    }
    if let Some(spec) = kind {
        ev["kv_cache_spec_kind"] = serde_json::json!(spec);
    }
    rmp_serde::to_vec_named(&serde_json::json!([1_700_000_000.0, [ev], rank])).expect("encodes")
}

fn remove_payload_group(rank: i32, hashes: &[i64], group_idx: Option<u32>) -> Vec<u8> {
    let mut ev = serde_json::json!({
        "type": "BlockRemoved",
        "block_hashes": hashes,
        "medium": "GPU",
    });
    if let Some(group) = group_idx {
        ev["group_idx"] = serde_json::json!(group);
    }
    rmp_serde::to_vec_named(&serde_json::json!([1_700_000_000.0, [ev], rank])).expect("encodes")
}

fn remove_payload(rank: i32, hashes: &[i64]) -> Vec<u8> {
    remove_payload_group(rank, hashes, None)
}

fn clear_payload(rank: i32) -> Vec<u8> {
    let ev = serde_json::json!({ "type": "AllBlocksCleared" });
    rmp_serde::to_vec_named(&serde_json::json!([1_700_000_000.0, [ev], rank])).expect("encodes")
}

fn relay_bytes(relaying: &mut Relaying<'_>, seq: u64, payload: &[u8]) {
    relaying.relay_live(seq, decode(payload, seq));
}

async fn next_batch(stream: &mut BoxStream<common::KvEventBatch>) -> common::KvEventBatch {
    timeout(DEADLINE, stream.next())
        .await
        .expect("batch within deadline")
        .expect("stream open")
        .expect("batch ok")
}

async fn next_err(stream: &mut BoxStream<common::KvEventBatch>) -> Status {
    timeout(DEADLINE, stream.next())
        .await
        .expect("status within deadline")
        .expect("stream open")
        .expect_err("expected error status")
}

fn summarize_events(batch: &common::KvEventBatch) -> Vec<EventSummary> {
    batch
        .events
        .iter()
        .filter_map(|ev| match &ev.data {
            Some(common::kv_cache_event::Data::Stored(s)) => {
                Some((1u8, s.blocks.iter().map(|b| b.block_hash).collect()))
            }
            Some(common::kv_cache_event::Data::Removed(r)) => Some((2u8, r.block_hashes.clone())),
            Some(common::kv_cache_event::Data::Cleared(_)) => Some((3u8, Vec::new())),
            None => None,
        })
        .collect()
}

#[test]
fn zero_subscriber_publish_skips_global_lock_and_other_rank_locks() {
    let relay = KvEventRelay::new(config_for(&[0, 1], 64));
    assert!(!relay.shared.has_subscribers());

    let global_guard = relay.shared.global();
    let rank0_guard = relay.shared.rank(0);

    let (done_tx, done_rx) = sync_mpsc::channel();
    let relay_t = Arc::clone(&relay);
    let publisher = thread::spawn(move || {
        let mut rlg = make_relaying(&relay_t, 1);
        for seq in 0..8u64 {
            let body = store_payload(1, &[1_000 + seq as i64], None, None);
            relay_bytes(&mut rlg, seq, &body);
        }
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(DEADLINE)
        .expect("rank 1 publish must not block on global or rank 0 lock with 0 subscribers");
    publisher.join().expect("publisher joined");

    drop(rank0_guard);
    drop(global_guard);

    let all = relay.shared.lock_all();
    assert_eq!(all.ranks[0].cursor, None);
    assert_eq!(all.ranks[1].cursor, Some(7));
    assert_eq!(all.ranks[1].state.blocks(), 8);
    assert_eq!(all.live_blocks(), 8);
    assert_eq!(all.live_entries(), 8);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn subscriber_counter_tracks_joins_errors_drops_and_live_seam() {
    let relay = KvEventRelay::new(config_for(&[0, 1], 256));
    hold_tasks(&relay);

    assert!(!relay.shared.has_subscribers());

    // Rejected subscribe (stale incarnation / multi-rank non-zero cursor) does not bump counter.
    let err = relay
        .subscribe_wire(common::SubscribeKvEventsRequest {
            start_sequence_number: 1,
            ..Default::default()
        })
        .err()
        .expect("multi-rank cursor rejected");
    assert_eq!(err.code(), Code::OutOfRange);
    assert!(!relay.shared.has_subscribers());

    let wrong_inc = relay.incarnation().wrapping_add(1).max(1);
    let err = relay
        .subscribe_wire(common::SubscribeKvEventsRequest {
            publisher_incarnation: wrong_inc,
            ..Default::default()
        })
        .err()
        .expect("wrong incarnation rejected");
    assert_eq!(err.code(), Code::OutOfRange);
    assert!(!relay.shared.has_subscribers());

    let s1 = relay
        .subscribe_wire(common::SubscribeKvEventsRequest::default())
        .expect("s1");
    let s2 = relay
        .subscribe_wire(common::SubscribeKvEventsRequest::default())
        .expect("s2");
    assert!(relay.shared.has_subscribers());
    drop(s1);
    assert!(relay.shared.has_subscribers());
    drop(s2);
    assert!(!relay.shared.has_subscribers());

    // Real-thread seam test: two publisher threads race subscribers cycling 0 -> 1 -> 2 -> 1 -> 0
    // -> 1 -> 0, crossing both history-to-live seams and concurrent 2-subscriber delivery.
    let phases: [(u64, u64); 6] = [
        (0, 10),    // 0 subs
        (10, 50),   // 0 -> 1 seam, s1 crosses history -> live
        (50, 90),   // 1 -> 2 seam, s1 and s2 both cross live concurrently
        (90, 110),  // 2 -> 1 drop, s2 continues live alone
        (110, 120), // 1 -> 0 drop, 0 subs again
        (120, 140), // second 0 -> 1 seam, s3 crosses history -> live
    ];
    let phase_gates: Vec<(Arc<Barrier>, Arc<Barrier>)> = (0..phases.len())
        .map(|_| (Arc::new(Barrier::new(3)), Arc::new(Barrier::new(3))))
        .collect();
    let mut producers = Vec::new();
    for rank_index in 0..2usize {
        let relay_t = Arc::clone(&relay);
        let gates = phase_gates.clone();
        producers.push(thread::spawn(move || {
            let mut rlg = make_relaying(&relay_t, rank_index);
            for ((start, end), (go, done)) in phases.into_iter().zip(gates) {
                go.wait();
                for seq in start..end {
                    let hash = ((rank_index as i64 + 1) << 20) + seq as i64;
                    let body = store_payload(rank_index as i32, &[hash], None, None);
                    relay_bytes(&mut rlg, seq, &body);
                    if seq % 4 == 0 {
                        thread::yield_now();
                    }
                }
                done.wait();
            }
        }));
    }

    async fn drain_through(
        stream: &mut BoxStream<common::KvEventBatch>,
        seen: &mut BTreeMap<i32, Vec<u64>>,
        target_len: usize,
    ) {
        while seen.get(&0).map_or(0, Vec::len) < target_len
            || seen.get(&1).map_or(0, Vec::len) < target_len
        {
            let batch = next_batch(stream).await;
            assert!(batch.snapshot.is_none());
            seen.entry(batch.dp_rank.expect("dp_rank"))
                .or_default()
                .push(batch.sequence_number);
        }
        let expected: Vec<u64> = (0..target_len as u64).collect();
        assert_eq!(seen[&0], expected, "rank 0 contiguous through {target_len}");
        assert_eq!(seen[&1], expected, "rank 1 contiguous through {target_len}");
    }

    // Phase 0: publish 0..10 on both ranks with 0 subscribers.
    phase_gates[0].0.wait();
    phase_gates[0].1.wait();
    assert!(!relay.shared.has_subscribers());

    // Phase 1: join s1 (0 -> 1), drain history 0..10, then publish 10..50 live on 2 threads.
    let mut s1 = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("s1 join");
    assert!(relay.shared.has_subscribers());
    let mut seen1 = BTreeMap::new();
    drain_through(&mut s1, &mut seen1, 10).await;
    phase_gates[1].0.wait();
    drain_through(&mut s1, &mut seen1, 50).await;
    phase_gates[1].1.wait();

    // Phase 2: publish 50..90 concurrently while joining s2 alongside s1 (1 -> 2), drain both.
    phase_gates[2].0.wait();
    let mut s2 = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("s2 join");
    assert!(relay.shared.has_subscribers());
    let mut seen2 = BTreeMap::new();
    tokio::join!(
        drain_through(&mut s1, &mut seen1, 90),
        drain_through(&mut s2, &mut seen2, 90),
    );
    phase_gates[2].1.wait();

    // Phase 3: drop s1 (2 -> 1), publish 90..110 live, drain s2.
    drop(s1);
    assert!(relay.shared.has_subscribers());
    phase_gates[3].0.wait();
    drain_through(&mut s2, &mut seen2, 110).await;
    phase_gates[3].1.wait();

    // Phase 4: drop s2 (1 -> 0), publish 110..120 with 0 subscribers.
    drop(s2);
    assert!(!relay.shared.has_subscribers());
    phase_gates[4].0.wait();
    phase_gates[4].1.wait();
    assert!(!relay.shared.has_subscribers());

    // Phase 5: race second 0 -> 1 join (s3) against active concurrent publishing of 120..140.
    phase_gates[5].0.wait();
    let mut s3 = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("s3 join");
    assert!(relay.shared.has_subscribers());
    let mut seen3 = BTreeMap::new();
    drain_through(&mut s3, &mut seen3, 140).await;
    phase_gates[5].1.wait();

    for producer in producers {
        producer.join().expect("producer joined");
    }
    drop(s3);
    assert!(!relay.shared.has_subscribers());
}

#[tokio::test]
async fn multi_rank_stream_matches_for_1_2_and_8_subscribers() {
    for sub_count in [1usize, 2, 8] {
        let relay = KvEventRelay::new(config_for(&[0, 1, 2, 3], 128));
        hold_tasks(&relay);

        let mut streams: Vec<_> = (0..sub_count)
            .map(|_| {
                relay
                    .subscribe(common::SubscribeKvEventsRequest::default())
                    .expect("sub")
            })
            .collect();

        let mut relayings: Vec<_> = (0..4).map(|i| make_relaying(&relay, i)).collect();
        let mut expected_by_rank: BTreeMap<i32, Vec<BatchRecord>> = BTreeMap::new();
        let mut next_seq = [0u64; 4];

        for step in 0..48usize {
            let r = (step * 3 + 1) % 4;
            let seq = next_seq[r];
            next_seq[r] += 1;
            let base_hash = ((r as i64 + 1) << 20) + seq as i64 * 2;
            let (body, expect_ev) = if step % 11 == 10 {
                (clear_payload(r as i32), vec![(3u8, Vec::new())])
            } else if step % 5 == 4 && seq > 0 {
                let old = base_hash - 2;
                (remove_payload(r as i32, &[old]), vec![(2u8, vec![old])])
            } else {
                let hashes = vec![base_hash, base_hash + 1];
                (
                    store_payload(r as i32, &hashes, None, None),
                    vec![(1u8, hashes)],
                )
            };
            relay_bytes(&mut relayings[r], seq, &body);
            expected_by_rank
                .entry(r as i32)
                .or_default()
                .push((seq, expect_ev));
        }

        for (sub_idx, stream) in streams.iter_mut().enumerate() {
            let mut got_by_rank: BTreeMap<i32, Vec<BatchRecord>> = BTreeMap::new();
            for _ in 0..48 {
                let batch = next_batch(stream).await;
                let rank = batch.dp_rank.expect("dp_rank");
                got_by_rank
                    .entry(rank)
                    .or_default()
                    .push((batch.sequence_number, summarize_events(&batch)));
            }
            assert_eq!(
                got_by_rank, expected_by_rank,
                "subscriber {sub_idx} of {sub_count} diverged"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn midstream_snapshot_join_hands_off_to_live_without_loss_or_duplicate() {
    const RANKS: usize = 4;
    const PRELOAD: u64 = 16;
    const LIVE: u64 = 40;
    let relay = KvEventRelay::new(config_for(&[0, 1, 2, 3], 6));
    hold_tasks(&relay);

    for r in 0..RANKS {
        let mut rlg = make_relaying(&relay, r);
        for seq in 0..PRELOAD {
            let hash = ((r as i64 + 1) << 20) + seq as i64;
            let body = store_payload(r as i32, &[hash], None, None);
            relay_bytes(&mut rlg, seq, &body);
        }
    }

    let barrier = Arc::new(Barrier::new(RANKS + 1));
    let mut producers = Vec::new();
    for r in 0..RANKS {
        let relay_t = Arc::clone(&relay);
        let barrier_t = Arc::clone(&barrier);
        producers.push(thread::spawn(move || {
            let mut rlg = make_relaying(&relay_t, r);
            barrier_t.wait();
            for seq in PRELOAD..(PRELOAD + LIVE) {
                let hash = ((r as i64 + 1) << 20) + seq as i64;
                let body = store_payload(r as i32, &[hash], None, None);
                relay_bytes(&mut rlg, seq, &body);
                if seq % 3 == 0 {
                    thread::yield_now();
                }
            }
        }));
    }
    barrier.wait();

    let mut sub = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("snapshot sub");

    let mut cut_seq: BTreeMap<i32, u64> = BTreeMap::new();
    let mut live_blocks: BTreeMap<i32, BTreeSet<i64>> = BTreeMap::new();
    loop {
        let batch = next_batch(&mut sub).await;
        let marker = batch.snapshot.expect("snapshot chunk");
        let rank = batch.dp_rank.expect("dp_rank");
        cut_seq.insert(rank, batch.sequence_number);
        for ev in &batch.events {
            if let Some(common::kv_cache_event::Data::Stored(s)) = &ev.data {
                for b in &s.blocks {
                    live_blocks.entry(rank).or_default().insert(b.block_hash);
                }
            }
        }
        if marker.index + 1 == marker.count {
            break;
        }
    }

    assert_eq!(cut_seq.len(), RANKS);
    for r in 0..RANKS as i32 {
        let cut = cut_seq[&r];
        let expected_blocks: BTreeSet<i64> = (0..=cut)
            .map(|seq| ((i64::from(r) + 1) << 20) + seq as i64)
            .collect();
        assert_eq!(
            live_blocks[&r], expected_blocks,
            "rank {r} snapshot blocks at cut {cut}"
        );
    }

    let mut last_seen = cut_seq.clone();
    let remaining: u64 = (0..RANKS as i32)
        .map(|r| (PRELOAD + LIVE - 1).saturating_sub(cut_seq[&r]))
        .sum();
    for _ in 0..remaining {
        let batch = next_batch(&mut sub).await;
        assert!(batch.snapshot.is_none());
        let rank = batch.dp_rank.expect("dp_rank");
        let prev = last_seen[&rank];
        assert_eq!(
            batch.sequence_number,
            prev + 1,
            "rank {rank} gap or duplicate at snapshot-to-live seam"
        );
        last_seen.insert(rank, batch.sequence_number);
    }

    for producer in producers {
        producer.join().expect("producer joined");
    }
    for r in 0..RANKS as i32 {
        assert_eq!(last_seen[&r], PRELOAD + LIVE - 1);
    }
    let counts = relay.counts();
    assert_eq!(counts.served_snapshots, 1);
    assert_eq!(counts.snapshots_built, 1);
    assert_eq!(relay.shared.copies_in_flight(), 0);
}

#[tokio::test]
async fn lagged_multi_rank_subscriber_recovers_and_reports_data_loss_when_behind() {
    // Regression for multi-rank lag recovery with small live channel (4 slots) and 3-entry history:
    // publish rank 0 seqs 0..=2 and rank 1 seq 0, read (0,0), (1,0), (0,1), then burst rank 0
    // seqs 3..=5; subscriber must recover (0,2)..=(0,5) without spurious DATA_LOSS.
    let relay = KvEventRelay::new_with_capacity(config_for(&[0, 1], 3), 4);
    hold_tasks(&relay);

    let mut sub = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("sub");

    let mut r0 = make_relaying(&relay, 0);
    let mut r1 = make_relaying(&relay, 1);
    relay_bytes(&mut r0, 0, &store_payload(0, &[10], None, None));
    relay_bytes(&mut r1, 0, &store_payload(1, &[100], None, None));
    relay_bytes(&mut r0, 1, &store_payload(0, &[11], None, None));
    relay_bytes(&mut r0, 2, &store_payload(0, &[12], None, None));

    assert_eq!(
        (
            next_batch(&mut sub).await.dp_rank,
            next_batch(&mut sub).await.dp_rank
        ),
        (Some(0), Some(1))
    );
    let b01 = next_batch(&mut sub).await;
    assert_eq!((b01.dp_rank, b01.sequence_number), (Some(0), 1));

    // Burst rank 0 seqs 3..=5: channel capacity 4 still holds (0,2)..=(0,5) cleanly.
    for seq in 3..=5u64 {
        relay_bytes(
            &mut r0,
            seq,
            &store_payload(0, &[10 + seq as i64], None, None),
        );
    }
    let mut got = Vec::new();
    for _ in 0..4 {
        let b = next_batch(&mut sub).await;
        got.push((b.dp_rank, b.sequence_number));
    }
    assert_eq!(
        got,
        vec![(Some(0), 2), (Some(0), 3), (Some(0), 4), (Some(0), 5)]
    );

    // Overflow past both live channel (4) and history (3) triggers genuine DATA_LOSS.
    for seq in 6..=14u64 {
        relay_bytes(
            &mut r0,
            seq,
            &store_payload(0, &[10 + seq as i64], None, None),
        );
    }
    let status = next_err(&mut sub).await;
    assert_eq!(status.code(), Code::DataLoss);
}

#[tokio::test]
async fn cross_rank_removal_then_store_preserves_publication_order() {
    // Regression for cross-rank ordering: rank 1's BlockRemoved(H) published before rank 0's
    // BlockStored(H) must be delivered in publication order, not reordered by rank index.
    let relay = KvEventRelay::new(config_for(&[0, 1], 16));
    hold_tasks(&relay);

    let mut sub = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("sub");

    let mut r0 = make_relaying(&relay, 0);
    let mut r1 = make_relaying(&relay, 1);
    let shared_hash = 42_000i64;
    relay_bytes(&mut r1, 0, &remove_payload(1, &[shared_hash]));
    relay_bytes(&mut r0, 0, &store_payload(0, &[shared_hash], None, None));

    let first = next_batch(&mut sub).await;
    let second = next_batch(&mut sub).await;
    assert_eq!(first.dp_rank, Some(1));
    assert_eq!(summarize_events(&first), vec![(2, vec![shared_hash])]);
    assert_eq!(second.dp_rank, Some(0));
    assert_eq!(summarize_events(&second), vec![(1, vec![shared_hash])]);
}

#[tokio::test]
async fn startup_clear_behind_priming_holes_recovers_on_lag_with_larger_history() {
    // Regression for larger history retaining priming holes 0..=1 behind a startup clear at seq 2:
    // lagging behind seq 2 must recover intact suffix 3..=4 from history rather than DATA_LOSS.
    let relay = KvEventRelay::new_with_capacity(config_for(&[0], 5), 1);
    hold_tasks(&relay);

    {
        let mut global = relay.shared.global();
        let mut record = relay.shared.rank(0);
        global.lose_range(&mut record, Some(0), 0, 1);
    }

    let mut r0 = make_relaying(&relay, 0);
    relay_bytes(&mut r0, 2, &clear_payload(0));

    let mut sub = relay
        .subscribe(common::SubscribeKvEventsRequest {
            start_sequence_number: 2,
            ..Default::default()
        })
        .expect("resume from startup clear");

    // Push 3 and 4 into a 1-slot live channel so the subscriber lags and refills from history.
    relay_bytes(&mut r0, 3, &store_payload(0, &[301], None, None));
    relay_bytes(&mut r0, 4, &store_payload(0, &[302], None, None));

    let b3 = next_batch(&mut sub).await;
    let b4 = next_batch(&mut sub).await;
    assert_eq!(b3.sequence_number, 3);
    assert_eq!(b4.sequence_number, 4);
    assert_eq!(relay.counts().subscribers_lagged, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clear_on_one_rank_while_another_rank_publishes_preserves_other_rank() {
    let relay = KvEventRelay::new(config_for(&[0, 1], 128));
    hold_tasks(&relay);

    let mut sub = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("sub");

    let barrier = Arc::new(Barrier::new(3));
    let relay0 = Arc::clone(&relay);
    let b0 = Arc::clone(&barrier);
    let t0 = thread::spawn(move || {
        let mut r0 = make_relaying(&relay0, 0);
        b0.wait();
        for seq in 0..30u64 {
            let body = if seq % 3 == 2 {
                clear_payload(0)
            } else {
                store_payload(0, &[10_000 + seq as i64], None, None)
            };
            relay_bytes(&mut r0, seq, &body);
        }
    });

    let relay1 = Arc::clone(&relay);
    let b1 = Arc::clone(&barrier);
    let t1 = thread::spawn(move || {
        let mut r1 = make_relaying(&relay1, 1);
        b1.wait();
        for seq in 0..30u64 {
            let body = store_payload(1, &[20_000 + seq as i64], None, None);
            relay_bytes(&mut r1, seq, &body);
        }
    });

    barrier.wait();

    let mut seqs: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
    for _ in 0..60 {
        let batch = next_batch(&mut sub).await;
        seqs.entry(batch.dp_rank.expect("dp_rank"))
            .or_default()
            .push(batch.sequence_number);
    }
    t0.join().expect("rank 0 joined");
    t1.join().expect("rank 1 joined");

    let expected: Vec<u64> = (0..30).collect();
    assert_eq!(seqs[&0], expected);
    assert_eq!(seqs[&1], expected);

    // Rank 0 ended on a clear (seq 29 -> 29 % 3 == 2); rank 1 kept all 30 blocks intact.
    let all = relay.shared.lock_all();
    assert_eq!(all.ranks[0].state.blocks(), 0);
    assert_eq!(all.ranks[0].unknown_before(), 0);
    assert_eq!(all.ranks[1].state.blocks(), 30);
    assert_eq!(all.live_blocks(), 30);
    assert_eq!(all.live_entries(), 30);
}

#[tokio::test]
async fn per_rank_state_counts_blocks_entries_log_summary_and_sorted_snapshot_merge() {
    // Out-of-order sources [2, 0, 1] with rank 1 left empty to pin skipping empty ranks in
    // `begin_snapshots` and sorted rank merge in `PendingCopy::build`.
    let relay = KvEventRelay::new(config_for(&[2, 0, 1], 2));
    hold_tasks(&relay);

    let mut r2 = make_relaying(&relay, 0);
    let mut r0 = make_relaying(&relay, 1);

    // Rank 2: hybrid main + non-main groups, store, remove, remove unknown, clear, store again.
    relay_bytes(
        &mut r2,
        0,
        &store_payload(2, &[201, 202], Some(0), Some("full_attention")),
    );
    relay_bytes(
        &mut r2,
        1,
        &store_payload(2, &[203], Some(1), Some("sliding_window")),
    );
    relay_bytes(&mut r2, 2, &remove_payload(2, &[202, 999_999]));
    relay_bytes(&mut r2, 3, &clear_payload(2));
    relay_bytes(
        &mut r2,
        4,
        &store_payload(2, &[210, 211], Some(0), Some("full_attention")),
    );
    relay_bytes(
        &mut r2,
        5,
        &store_payload(2, &[212], Some(1), Some("sliding_window")),
    );

    // Rank 0: window-only group signal plus normal blocks, capped copies, and token overflow.
    relay_bytes(
        &mut r0,
        0,
        &store_payload(0, &[101, 102], Some(1), Some("sliding_window")),
    );
    relay_bytes(
        &mut r0,
        1,
        &remove_payload_group(0, &[102, 888_888], Some(1)),
    );
    relay_bytes(
        &mut r0,
        2,
        &store_payload(0, &[103], Some(1), Some("sliding_window")),
    );
    // Trigger `capped` (> COPIES_CAP copies of hash 103) and `token_overflow` (> 4096 tokens) on
    // both ranks so `AllRanks::state_counts` sums non-zero values for every field across ranks.
    let overflow_payload = |rank: i32, hash: i64, group: u32, kind: &str| {
        let ev = serde_json::json!({
            "type": "BlockStored",
            "block_hashes": [hash],
            "parent_block_hash": null,
            "token_ids": vec![1u32; 4_097],
            "block_size": 4_097,
            "lora_id": null,
            "medium": "GPU",
            "group_idx": group,
            "kv_cache_spec_kind": kind,
        });
        rmp_serde::to_vec_named(&serde_json::json!([1_700_000_000.0, [ev], rank])).expect("encodes")
    };
    relay_bytes(&mut r0, 3, &overflow_payload(0, 104, 1, "sliding_window"));
    relay_bytes(&mut r2, 6, &overflow_payload(2, 213, 0, "full_attention"));
    for step in 0..9u64 {
        relay_bytes(
            &mut r0,
            4 + step,
            &store_payload(0, &[103], Some(1), Some("sliding_window")),
        );
        relay_bytes(
            &mut r2,
            7 + step,
            &store_payload(2, &[210], Some(0), Some("full_attention")),
        );
    }

    // Exercise `live_ranks`, `log_summary` (with INFO captured), and `AllRanks` aggregators.
    assert_eq!(relay.live_ranks(), 2);
    let log_buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let make_writer = {
        let log_buf = Arc::clone(&log_buf);
        move || {
            struct BufWriter(Arc<Mutex<Vec<u8>>>);
            impl Write for BufWriter {
                fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                    self.0.lock().expect("buf").extend_from_slice(buf);
                    Ok(buf.len())
                }
                fn flush(&mut self) -> io::Result<()> {
                    Ok(())
                }
            }
            BufWriter(Arc::clone(&log_buf))
        }
    };
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_ansi(false)
        .with_writer(make_writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        relay.shared.log_summary("per-rank-test");
    });
    let summary_log = String::from_utf8(log_buf.lock().expect("buf").clone()).expect("utf8");
    assert!(
        summary_log.contains("live_blocks=21") && summary_log.contains("live_entries=7"),
        "expected summary live counts in log: {summary_log}"
    );

    {
        let mut all = relay.shared.lock_all();
        assert_eq!(all.live_blocks(), 21);
        assert_eq!(all.live_entries(), 7);
        let counts = all.state_counts();
        assert_eq!(counts.stored, 29);
        assert_eq!(counts.removed, 2);
        assert_eq!(counts.removed_unknown, 2);
        assert_eq!(counts.capped, 4);
        assert_eq!(counts.cleared, 1);
        assert_eq!(counts.token_overflow, 2);

        let copies = all.begin_snapshots();
        // Rank index 2 (dp_rank 1) has 0 entries and is skipped by `begin_snapshots`.
        let indices: Vec<usize> = copies.iter().map(|(i, _)| *i).collect();
        assert_eq!(indices, vec![0, 1]);
        for (idx, copy) in copies {
            let retired = all.ranks[idx].state.abandon_snapshot(&copy);
            drop(retired);
        }
    }
    assert_eq!(relay.shared.copies_in_flight(), 0);

    // Now take a real snapshot via `subscribe` and check chunks are sorted (rank 0 before rank 2)
    // and contain the exact live blocks of each non-empty rank.
    let mut sub = relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("snapshot sub");
    let mut ranks_seen = Vec::new();
    let mut blocks_by_rank: BTreeMap<Option<i32>, BTreeSet<i64>> = BTreeMap::new();
    loop {
        let batch = next_batch(&mut sub).await;
        let marker = batch.snapshot.expect("snapshot chunk");
        assert_eq!(marker.blocks, 21);
        ranks_seen.push(batch.dp_rank);
        for ev in &batch.events {
            if let Some(common::kv_cache_event::Data::Stored(s)) = &ev.data {
                for b in &s.blocks {
                    blocks_by_rank
                        .entry(batch.dp_rank)
                        .or_default()
                        .insert(b.block_hash);
                }
            }
        }
        if marker.index + 1 == marker.count {
            break;
        }
    }
    assert_eq!(blocks_by_rank[&Some(0)], BTreeSet::from([101, 103, 104]));
    assert_eq!(
        blocks_by_rank[&Some(2)],
        BTreeSet::from([210, 211, 212, 213])
    );
    assert!(!blocks_by_rank.contains_key(&Some(1)));
    // Hybrid rank 2 carries a non-main group lane so SnapshotChunks orders it ahead of window-only
    // rank 0.
    assert_eq!(ranks_seen, vec![Some(2), Some(0)]);

    // Pure main-lane out-of-order sources [2, 0, 1] must merge in ascending dp_rank order [0, 2].
    let sorted_relay = KvEventRelay::new(config_for(&[2, 0, 1], 1));
    hold_tasks(&sorted_relay);
    let mut sr2 = make_relaying(&sorted_relay, 0);
    let mut sr0 = make_relaying(&sorted_relay, 1);
    relay_bytes(&mut sr2, 0, &store_payload(2, &[501], None, None));
    relay_bytes(&mut sr2, 1, &store_payload(2, &[502], None, None));
    relay_bytes(&mut sr0, 0, &store_payload(0, &[601], None, None));
    relay_bytes(&mut sr0, 1, &store_payload(0, &[602], None, None));
    let mut sorted_sub = sorted_relay
        .subscribe(common::SubscribeKvEventsRequest::default())
        .expect("sorted sub");
    let mut sorted_ranks = Vec::new();
    loop {
        let batch = next_batch(&mut sorted_sub).await;
        let marker = batch.snapshot.expect("snapshot chunk");
        sorted_ranks.push(batch.dp_rank);
        if marker.index + 1 == marker.count {
            break;
        }
    }
    assert_eq!(sorted_ranks, vec![Some(0), Some(2)]);

    // Drop `relay` with INFO captured so `Drop for KvEventRelay` logs the aggregated live counts.
    drop(sub);
    drop(r2);
    drop(r0);
    let drop_subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_ansi(false)
        .with_writer(make_writer)
        .finish();
    tracing::subscriber::with_default(drop_subscriber, || {
        drop(relay);
    });
    let all_logs = String::from_utf8(log_buf.lock().expect("buf").clone()).expect("utf8");
    assert!(
        all_logs.contains("KV event relay closed"),
        "expected Drop summary log: {all_logs}"
    );
}

#[tokio::test]
async fn pending_copy_abandon_and_lose_range_and_restart_rank_are_per_rank() {
    let relay = KvEventRelay::new(config_for(&[0, 1, 2], 16));
    hold_tasks(&relay);

    for r in 0..3 {
        let mut rlg = make_relaying(&relay, r);
        for seq in 0..4u64 {
            let hash = ((r as i64 + 1) << 16) + seq as i64;
            relay_bytes(&mut rlg, seq, &store_payload(r as i32, &[hash], None, None));
        }
    }

    // Abandoning a 3-rank PendingCopy before stepping releases every rank's copy log.
    {
        let mut all = relay.shared.lock_all();
        let (done, built) = watch::channel(None);
        let build = Arc::new(SnapshotBuild {
            cuts: BTreeMap::new(),
            generation: all.generation,
            timestamp: 0.0,
            built,
        });
        let pending = PendingCopy {
            shared: Arc::clone(&relay.shared),
            copies: all.begin_snapshots(),
            build: Arc::downgrade(&build),
            done,
            endpoint: "abandon-test".to_string(),
            oldest: None,
            holes: 0,
            unknown_before: 0,
        };
        drop(all);
        drop(build);
        assert_eq!(relay.shared.copies_in_flight(), 3);
        pending.run();
    }
    assert_eq!(relay.shared.copies_in_flight(), 0);
    assert_eq!(relay.counts().snapshots_abandoned, 1);

    // `lose_range` past `GAP_CLEAR_THRESHOLD` clears only rank 0's LiveState, leaving ranks 1 & 2.
    {
        let mut global = relay.shared.global();
        let mut r0 = relay.shared.rank(0);
        let cleared = global.lose_range(&mut r0, Some(0), 10, 10 + GAP_CLEAR_THRESHOLD + 5);
        assert!(cleared);
    }
    {
        let all = relay.shared.lock_all();
        assert_eq!(all.ranks[0].state.blocks(), 0);
        assert_eq!(all.ranks[1].state.blocks(), 4);
        assert_eq!(all.ranks[2].state.blocks(), 4);
    }

    // `restart_rank` clears only rank 1's LiveState, leaving rank 2 intact.
    let generation = relay.shared.restart_rank(1, Some(1));
    assert_eq!(generation, 1);
    {
        let all = relay.shared.lock_all();
        assert_eq!(all.ranks[1].state.blocks(), 0);
        assert_eq!(all.ranks[2].state.blocks(), 4);
    }
}

/// Independent reference check across 200 random sequences of publishes, clears, joins, and leaves
/// over 2 to 4 ranks (exercising live, history, and snapshot join paths).
#[tokio::test]
async fn random_multi_rank_sequences_match_independent_reference_model() {
    let mut differences = 0usize;
    const SEQUENCES: u64 = 200;

    for seed in 0..SEQUENCES {
        let mut rng = Prng::new(seed + 1);
        let num_ranks = 2 + rng.range(3); // 2..=4 ranks
        let ranks: Vec<i32> = (0..num_ranks as i32).collect();
        let history_batches = 3 + rng.range(4); // 3..=6 so both history & snapshot joins trigger
        let relay = KvEventRelay::new(config_for(&ranks, history_batches));
        hold_tasks(&relay);

        let mut relayings: Vec<_> = (0..num_ranks).map(|i| make_relaying(&relay, i)).collect();
        let mut next_seq = vec![0u64; num_ranks];
        // Independent ledger: per-rank live hashes and published (seq, summary) list.
        let mut model_live: Vec<BTreeSet<i64>> = vec![BTreeSet::new(); num_ranks];
        let mut model_log: Vec<Vec<BatchRecord>> = vec![Vec::new(); num_ranks];

        struct SubState {
            stream: BoxStream<common::KvEventBatch>,
            got_by_rank: Vec<Vec<BatchRecord>>,
            live_state: Vec<BTreeSet<i64>>,
            snapshot_cuts: Option<BTreeMap<i32, u64>>,
            pending_batches: usize,
        }
        let mut subs: Vec<SubState> = Vec::new();
        let mut finished_ok = true;

        async fn drain_pending(s: &mut SubState) {
            while s.pending_batches > 0 {
                let batch = next_batch(&mut s.stream).await;
                assert!(batch.snapshot.is_none(), "expected live/history batch");
                let rank = batch.dp_rank.expect("dp_rank") as usize;
                let summary = summarize_events(&batch);
                for (kind, hashes) in &summary {
                    match kind {
                        1 => {
                            for &h in hashes {
                                s.live_state[rank].insert(h);
                            }
                        }
                        2 => {
                            for &h in hashes {
                                s.live_state[rank].remove(&h);
                            }
                        }
                        3 => s.live_state[rank].clear(),
                        _ => {}
                    }
                }
                s.got_by_rank[rank].push((batch.sequence_number, summary));
                s.pending_batches -= 1;
            }
        }

        let check_sub =
            |s: &SubState, model_log: &[Vec<BatchRecord>], model_live: &[BTreeSet<i64>]| -> bool {
                for r in 0..num_ranks {
                    if s.live_state[r] != model_live[r] {
                        return false;
                    }
                    if let Some(cuts) = &s.snapshot_cuts {
                        if let Some(&cut) = cuts.get(&(r as i32)) {
                            let expected_tail: Vec<_> = model_log[r]
                                .iter()
                                .filter(|(seq, _)| *seq > cut)
                                .cloned()
                                .collect();
                            if s.got_by_rank[r] != expected_tail {
                                return false;
                            }
                        } else if s.got_by_rank[r] != model_log[r] {
                            return false;
                        }
                    } else if s.got_by_rank[r] != model_log[r] {
                        return false;
                    }
                }
                true
            };

        for step in 0..48usize {
            let op = rng.range(100);
            if op < 55 {
                // Publish store or remove on random rank.
                let r = rng.range(num_ranks);
                let seq = next_seq[r];
                next_seq[r] += 1;
                let do_remove = op >= 42 && !model_live[r].is_empty();
                let (body, summary) = if do_remove {
                    let target = *model_live[r].iter().next().expect("non-empty");
                    model_live[r].remove(&target);
                    (remove_payload(r as i32, &[target]), vec![(2, vec![target])])
                } else {
                    let h = ((r as i64 + 1) << 20) + (step as i64) * 4 + 1;
                    model_live[r].insert(h);
                    (
                        store_payload(r as i32, &[h], None, None),
                        vec![(1, vec![h])],
                    )
                };
                relay_bytes(&mut relayings[r], seq, &body);
                model_log[r].push((seq, summary));
                for s in &mut subs {
                    s.pending_batches += 1;
                }
            } else if op < 68 {
                // Clear on random rank.
                let r = rng.range(num_ranks);
                let seq = next_seq[r];
                next_seq[r] += 1;
                model_live[r].clear();
                relay_bytes(&mut relayings[r], seq, &clear_payload(r as i32));
                model_log[r].push((seq, vec![(3, Vec::new())]));
                for s in &mut subs {
                    s.pending_batches += 1;
                }
            } else if op < 86 && subs.len() < 4 {
                // Subscriber join from cursor 0 (live, history, or snapshot).
                let is_snapshot = {
                    let all = relay.shared.lock_all();
                    !all.complete_from_start() && all.relayed_anything()
                };
                let mut stream = relay
                    .subscribe(common::SubscribeKvEventsRequest::default())
                    .expect("join");
                let mut live_state = vec![BTreeSet::new(); num_ranks];
                let mut snapshot_cuts = None;
                let pending_batches = if is_snapshot {
                    let mut cuts: BTreeMap<i32, u64> = BTreeMap::new();
                    loop {
                        let batch = next_batch(&mut stream).await;
                        let marker = batch.snapshot.expect("snapshot chunk");
                        if let Some(rank) = batch.dp_rank {
                            cuts.insert(rank, batch.sequence_number);
                            for ev in &batch.events {
                                if let Some(common::kv_cache_event::Data::Stored(st)) = &ev.data {
                                    for b in &st.blocks {
                                        live_state[rank as usize].insert(b.block_hash);
                                    }
                                }
                            }
                        }
                        if marker.index + 1 == marker.count {
                            break;
                        }
                    }
                    let tail: usize = (0..num_ranks)
                        .map(|r| match cuts.get(&(r as i32)) {
                            Some(&cut) => model_log[r].iter().filter(|(seq, _)| *seq > cut).count(),
                            None => model_log[r].len(),
                        })
                        .sum();
                    snapshot_cuts = Some(cuts);
                    tail
                } else {
                    model_log.iter().map(Vec::len).sum()
                };
                let mut sub = SubState {
                    stream,
                    got_by_rank: vec![Vec::new(); num_ranks],
                    live_state,
                    snapshot_cuts,
                    pending_batches,
                };
                drain_pending(&mut sub).await;
                if !check_sub(&sub, &model_log, &model_live) {
                    finished_ok = false;
                }
                subs.push(sub);
            } else if !subs.is_empty() {
                let idx = rng.range(subs.len());
                let mut s = subs.swap_remove(idx);
                drain_pending(&mut s).await;
                if !check_sub(&s, &model_log, &model_live) {
                    finished_ok = false;
                }
            }
        }

        for mut s in subs {
            drain_pending(&mut s).await;
            if !check_sub(&s, &model_log, &model_live) {
                finished_ok = false;
            }
        }

        if !finished_ok {
            differences += 1;
        }
        assert!(!relay.shared.has_subscribers());
        assert_eq!(relay.shared.copies_in_flight(), 0);
    }

    assert_eq!(
        differences, 0,
        "{differences} of {SEQUENCES} sequences differed from independent model"
    );
}
