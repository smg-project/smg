//! What a subscriber that joins by a state snapshot reads from a rank whose model has a main
//! attention group and a sliding-window group, once the rank holds window blocks alone.

use std::time::Duration;

use engine_zmq_client::mock_engine::MOCK_DEADLINE;
use futures::StreamExt;
use serde_json::json;
use smg_grpc_client::common_proto::{kv_cache_event::Data, KvCacheTier};
use zeromq::{
    prelude::{Socket, SocketSend},
    PubSocket,
};

use super::*;
use crate::kv_state::Snapshot;

const MAIN: u32 = 0;
const WINDOW: u32 = 1;
const RANK: Option<i32> = Some(0);
const OTHER_RANK: Option<i32> = Some(1);

/// A snapshot's stored blocks as `(rank, group, hash, tokens)`, sorted.
type Blocks = Vec<(Option<i32>, Option<u32>, i64, Vec<u32>)>;

fn tokens_of(hash: i64) -> Vec<u32> {
    let base = u32::try_from(hash).expect("a small hash") * 4;
    (base..base + 4).collect()
}

fn kind_of(group: u32) -> &'static str {
    if group == MAIN {
        "full_attention"
    } else {
        "sliding_window"
    }
}

fn store_as(kind: Option<&str>, group: u32, hashes: &[i64]) -> Data {
    Data::Stored(common::KvBlocksStored {
        blocks: hashes
            .iter()
            .map(|&hash| common::KvBlock {
                block_hash: hash,
                token_ids: tokens_of(hash),
                block_size: 4,
                ..Default::default()
            })
            .collect(),
        tier: Some(KvCacheTier::Device as i32),
        group_idx: Some(group),
        kv_cache_spec_kind: kind.map(str::to_string),
        ..Default::default()
    })
}

fn store(group: u32, hashes: &[i64]) -> Data {
    store_as(Some(kind_of(group)), group, hashes)
}

fn remove(group: u32, hashes: &[i64]) -> Data {
    Data::Removed(common::KvBlocksRemoved {
        block_hashes: hashes.to_vec(),
        tier: Some(KvCacheTier::Device as i32),
        group_idx: Some(group),
        ..Default::default()
    })
}

fn apply(state: &mut LiveState, rank: Option<i32>, events: impl IntoIterator<Item = Data>) {
    for data in events {
        state.apply(&common::KvEventBatch {
            dp_rank: rank,
            events: vec![common::KvCacheEvent {
                event_id: 0,
                data: Some(data),
            }],
            ..Default::default()
        });
    }
}

/// Window blocks 1 and 2 stored ahead of the main group's, then every main block evicted.
fn hybrid_without_main_blocks(state: &mut LiveState, rank: Option<i32>) {
    apply(
        state,
        rank,
        [
            store(WINDOW, &[1, 2]),
            store(MAIN, &[1, 2]),
            remove(MAIN, &[2, 1]),
        ],
    );
}

fn stepped(state: &mut LiveState) -> Snapshot {
    let mut copy = state.begin_snapshot();
    while !state.copy_snapshot(&mut copy, 1).0 {}
    copy.finish()
}

fn chunks(snapshot: Snapshot) -> Vec<common::KvEventBatch> {
    SnapshotChunks::at(snapshot, 9, 1.0, 0).collect()
}

/// The state's snapshot, taken in one pass and in steps of one slot; both must read the same.
fn snapshot_of(state: &mut LiveState) -> Vec<common::KvEventBatch> {
    let whole = chunks(state.snapshot());
    assert_eq!(chunks(stepped(state)), whole);
    whole
}

fn stores(
    chunks: &[common::KvEventBatch],
) -> impl Iterator<Item = (Option<i32>, &common::KvBlocksStored)> {
    chunks.iter().flat_map(|chunk| {
        chunk.events.iter().filter_map(|event| match &event.data {
            Some(Data::Stored(stored)) => Some((chunk.dp_rank, stored)),
            _ => None,
        })
    })
}

fn blocks(chunks: &[common::KvEventBatch]) -> Blocks {
    let mut blocks: Blocks = stores(chunks)
        .flat_map(|(rank, stored)| {
            stored.blocks.iter().map(move |block| {
                (
                    rank,
                    stored.group_idx,
                    block.block_hash,
                    block.token_ids.clone(),
                )
            })
        })
        .collect();
    blocks.sort_unstable();
    blocks
}

/// The blocks a subscriber with nothing learned yet indexes as prefixes: those that carry tokens
/// and belong to the main group, or to any group where the snapshot names no main group.
fn indexed(chunks: &[common::KvEventBatch]) -> Vec<i64> {
    let is_main = |stored: &common::KvBlocksStored| {
        stored.group_idx.is_none() || stored.kv_cache_spec_kind.as_deref() == Some(kind_of(MAIN))
    };
    let main_named = stores(chunks).any(|(_, stored)| is_main(stored));
    let mut hashes: Vec<i64> = stores(chunks)
        .filter(|(_, stored)| is_main(stored) || !main_named)
        .flat_map(|(_, stored)| &stored.blocks)
        .filter(|block| !block.token_ids.is_empty())
        .map(|block| block.block_hash)
        .collect();
    hashes.sort_unstable();
    hashes
}

#[test]
fn window_blocks_carry_no_tokens_once_every_main_block_is_evicted() {
    let mut state = LiveState::new();
    hybrid_without_main_blocks(&mut state, RANK);
    let snapshot = snapshot_of(&mut state);
    assert_eq!(
        blocks(&snapshot),
        [
            (RANK, Some(WINDOW), 1, vec![]),
            (RANK, Some(WINDOW), 2, vec![]),
        ]
    );
    assert!(stores(&snapshot)
        .all(|(_, stored)| stored.kv_cache_spec_kind.as_deref() == Some(kind_of(WINDOW))));
    assert_eq!(indexed(&snapshot), [0i64; 0]);
}

#[test]
fn a_main_block_left_is_the_only_one_indexed() {
    let mut state = LiveState::new();
    apply(
        &mut state,
        RANK,
        [
            store(WINDOW, &[1, 2]),
            store(MAIN, &[1, 2]),
            remove(MAIN, &[2]),
        ],
    );
    let snapshot = snapshot_of(&mut state);
    assert_eq!(
        blocks(&snapshot),
        [
            (RANK, Some(MAIN), 1, tokens_of(1)),
            (RANK, Some(WINDOW), 1, vec![]),
            (RANK, Some(WINDOW), 2, vec![]),
        ]
    );
    assert_eq!(indexed(&snapshot), [1]);
}

#[test]
fn a_window_only_rank_keeps_its_tokens_across_a_clear() {
    let mut state = LiveState::new();
    apply(&mut state, RANK, [store(WINDOW, &[1, 2])]);
    assert_eq!(indexed(&snapshot_of(&mut state)), [1, 2]);

    apply(
        &mut state,
        RANK,
        [
            Data::Cleared(common::KvCacheCleared::default()),
            store(WINDOW, &[3]),
        ],
    );
    assert_eq!(
        blocks(&snapshot_of(&mut state)),
        [(RANK, Some(WINDOW), 3, tokens_of(3))]
    );
}

#[test]
fn a_clear_keeps_the_rank_hybrid() {
    let mut state = LiveState::new();
    hybrid_without_main_blocks(&mut state, RANK);
    apply(
        &mut state,
        RANK,
        [
            Data::Cleared(common::KvCacheCleared::default()),
            store(WINDOW, &[3]),
        ],
    );
    assert_eq!(
        blocks(&snapshot_of(&mut state)),
        [(RANK, Some(WINDOW), 3, vec![])]
    );
}

#[test]
fn a_restarted_rank_forgets_its_groups_and_the_other_rank_keeps_its_own() {
    let mut state = LiveState::new();
    hybrid_without_main_blocks(&mut state, RANK);
    hybrid_without_main_blocks(&mut state, OTHER_RANK);
    let before = chunks(state.snapshot());
    let mut copy = state.begin_snapshot();

    state.restart_rank(OTHER_RANK);
    apply(&mut state, OTHER_RANK, [store(WINDOW, &[3, 4])]);

    while !state.copy_snapshot(&mut copy, 1).0 {}
    assert_eq!(
        chunks(copy.finish()),
        before,
        "a copy under way is the state at its cut"
    );
    assert_eq!(
        blocks(&snapshot_of(&mut state)),
        [
            (RANK, Some(WINDOW), 1, vec![]),
            (RANK, Some(WINDOW), 2, vec![]),
            (OTHER_RANK, Some(WINDOW), 3, tokens_of(3)),
            (OTHER_RANK, Some(WINDOW), 4, tokens_of(4)),
        ]
    );
}

#[test]
fn a_restarted_rank_reads_a_group_without_a_kind_as_its_main_group() {
    let mut state = LiveState::new();
    hybrid_without_main_blocks(&mut state, OTHER_RANK);
    state.restart_rank(OTHER_RANK);
    apply(&mut state, OTHER_RANK, [store_as(None, WINDOW, &[3])]);
    assert_eq!(
        blocks(&snapshot_of(&mut state)),
        [(OTHER_RANK, Some(WINDOW), 3, tokens_of(3))]
    );
    assert_eq!(state.copies(OTHER_RANK, KvCacheTier::Device, 3), 1);
}

/// One rank's publisher and a relay that keeps one batch of history, so a subscriber from zero is
/// served a snapshot as soon as two batches were relayed.
struct Publisher {
    socket: PubSocket,
    relay: Arc<KvEventRelay>,
    relayed: u64,
}

impl Publisher {
    async fn start(first: serde_json::Value) -> Self {
        let mut socket = PubSocket::new();
        let endpoint = socket
            .bind("tcp://127.0.0.1:0")
            .await
            .expect("publisher binds")
            .to_string();
        let relay = KvEventRelay::new(RelayConfig {
            sources: vec![RankSource {
                rank: 0,
                endpoint,
                replay_endpoint: None,
                topic: None,
            }],
            topic: "kv".to_string(),
            history_batches: 1,
            history_bytes: 64 << 20,
            replay_timeout: Duration::from_secs(2),
            replay_idle: Duration::from_millis(250),
            load_tick: DEFAULT_LOAD_TICK,
            heartbeat_interval: DEFAULT_HEARTBEAT_INTERVAL,
            heartbeat_backoff: DEFAULT_HEARTBEAT_BACKOFF,
        });
        let mut live = relay
            .subscribe(common::SubscribeKvEventsRequest::default())
            .expect("subscribe from zero");
        let mut publisher = Self {
            socket,
            relay,
            relayed: 1,
        };
        // Sent again until read: a publisher drops what it sends before the relay has joined.
        tokio::time::timeout(MOCK_DEADLINE, async {
            loop {
                publisher.send(0, &first).await;
                if let Ok(read) = tokio::time::timeout(Duration::from_millis(25), live.next()).await
                {
                    return read.expect("stream open").expect("a batch");
                }
            }
        })
        .await
        .expect("the relay reads the first batch");
        publisher
    }

    async fn send(&mut self, sequence: u64, event: &serde_json::Value) {
        let payload = rmp_serde::to_vec_named(&json!([1.0, [event], 0])).expect("encodes");
        self.socket
            .send(golden::frame(b"kv", sequence, &payload))
            .await
            .expect("publish");
    }

    async fn publish(&mut self, sequence: u64, event: serde_json::Value) {
        self.send(sequence, &event).await;
        self.relayed += 1;
        tokio::time::timeout(MOCK_DEADLINE, async {
            while self.relay.counts().relayed < self.relayed {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the relay reads the batch");
    }

    async fn join(&self) -> Vec<common::KvEventBatch> {
        let mut stream = self
            .relay
            .subscribe(common::SubscribeKvEventsRequest::default())
            .expect("subscribe from zero");
        let mut chunks = Vec::new();
        loop {
            let chunk = tokio::time::timeout(MOCK_DEADLINE, stream.next())
                .await
                .expect("a chunk in time")
                .expect("stream open")
                .expect("a chunk");
            let marker = chunk.snapshot.expect("a snapshot chunk");
            chunks.push(chunk);
            if marker.index + 1 == marker.count {
                return chunks;
            }
        }
    }
}

fn wire_store(group: u32, hashes: &[i64]) -> serde_json::Value {
    json!({
        "type": "BlockStored",
        "block_hashes": hashes,
        "parent_block_hash": null,
        "token_ids": hashes.iter().flat_map(|&hash| tokens_of(hash)).collect::<Vec<_>>(),
        "block_size": 4,
        "lora_id": null,
        "medium": "GPU",
        "group_idx": group,
        "kv_cache_spec_kind": kind_of(group),
        "kv_cache_spec_sliding_window": (group == WINDOW).then_some(128),
    })
}

#[tokio::test]
async fn a_late_subscriber_follows_a_hybrid_publisher_through_a_clear_and_a_window_only_restart() {
    let mut publisher = Publisher::start(wire_store(WINDOW, &[1, 2])).await;
    publisher.publish(1, wire_store(MAIN, &[1, 2])).await;
    assert_eq!(indexed(&publisher.join().await), [1, 2]);

    let evicted = json!({
        "type": "BlockRemoved", "block_hashes": [2, 1], "medium": "GPU", "group_idx": MAIN,
    });
    publisher.publish(2, evicted).await;
    assert_eq!(
        blocks(&publisher.join().await),
        [
            (RANK, Some(WINDOW), 1, vec![]),
            (RANK, Some(WINDOW), 2, vec![]),
        ]
    );

    publisher
        .publish(3, json!({"type": "AllBlocksCleared"}))
        .await;
    publisher.publish(4, wire_store(WINDOW, &[3])).await;
    assert_eq!(
        blocks(&publisher.join().await),
        [(RANK, Some(WINDOW), 3, vec![])]
    );

    publisher.publish(0, wire_store(WINDOW, &[4])).await;
    publisher.publish(1, wire_store(WINDOW, &[5])).await;
    assert_eq!(publisher.relay.counts().publisher_restarts, 1);
    let snapshot = publisher.join().await;
    assert_eq!(
        blocks(&snapshot),
        [
            (RANK, Some(WINDOW), 4, tokens_of(4)),
            (RANK, Some(WINDOW), 5, tokens_of(5)),
        ]
    );
    assert_eq!(indexed(&snapshot), [4, 5]);
}
