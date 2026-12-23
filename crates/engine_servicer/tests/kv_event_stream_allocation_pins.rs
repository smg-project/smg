#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stderr,
    reason = "a test that stops on a broken setup and prints the counts it pins"
)]

mod common;

use std::{sync::Arc, time::Duration};

use common::counting_alloc::{self, Counting};
use engine_servicer::kv_events::{
    KvEventRelay, RankSource, RelayConfig, DEFAULT_HISTORY_BATCHES, DEFAULT_HISTORY_BYTES,
};
use futures::StreamExt;
use prost::Message;
use serde_json::json;
use smg_grpc_client::common_proto;
use zeromq::{prelude::*, PubSocket, ZmqMessage};

#[global_allocator]
static GLOBAL: Counting = Counting;

const BLOCKS_PER_BATCH: usize = 64;
const BLOCK_SIZE: usize = 16;
const BATCHES: u64 = 64;
const TAKER_CEILING: usize = 4;
const COPIER_CEILING: usize = 70;

fn hashes(chain: u64) -> Vec<i64> {
    let first = chain * BLOCKS_PER_BATCH as u64 + 1;
    (first..first + BLOCKS_PER_BATCH as u64)
        .map(|hash| hash as i64)
        .collect()
}

fn token(seed: u64) -> u32 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 32;
    (x & 0x7FFF) as u32
}

fn payload_with_bs(chain: u64, block_size: usize) -> Vec<u8> {
    let token_ids: Vec<u32> = (0..(BLOCKS_PER_BATCH * block_size) as u64)
        .map(|i| token(chain * 4_096 + i))
        .collect();
    let events = vec![json!({
        "type": "BlockStored",
        "block_hashes": hashes(chain),
        "parent_block_hash": null,
        "token_ids": token_ids,
        "block_size": block_size,
        "lora_id": null,
        "medium": "GPU",
        "lora_name": null,
        "group_idx": 0,
        "kv_cache_spec_kind": "full_attention",
    })];
    rmp_serde::to_vec_named(&json!([1_700_000_000.0, events, 0])).expect("encodes")
}

fn payload(chain: u64) -> Vec<u8> {
    payload_with_bs(chain, BLOCK_SIZE)
}

fn frame(seq: u64, body: &[u8]) -> ZmqMessage {
    let mut message = ZmqMessage::from(b"kv".to_vec());
    message.push_back(seq.to_be_bytes().to_vec().into());
    message.push_back(body.to_vec().into());
    message
}

/// A relay joined to a publisher of this test's own, with the sequence the
/// next published batch takes.
struct Bed {
    publisher: PubSocket,
    relay: Arc<KvEventRelay>,
    next_seq: u64,
    ring: Vec<Vec<u8>>,
}

impl Bed {
    async fn start() -> Self {
        let mut publisher = PubSocket::new();
        let endpoint = publisher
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
            history_batches: DEFAULT_HISTORY_BATCHES,
            history_bytes: DEFAULT_HISTORY_BYTES,
            replay_timeout: Duration::from_secs(2),
            replay_idle: Duration::from_millis(250),
            load_tick: Duration::from_millis(100),
            heartbeat_interval: Duration::from_secs(1),
            heartbeat_backoff: Duration::from_secs(5),
        });
        relay.start();
        let ring: Vec<Vec<u8>> = (0..512u64).map(payload).collect();
        // The subscription lands a moment after the connect.
        for _ in 0..500 {
            publisher.send(frame(0, &ring[0])).await.expect("publish");
            if relay.counts().relayed >= 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(relay.counts().relayed, 1, "the relay joined the publisher");
        Self {
            publisher,
            relay,
            next_seq: 1,
            ring,
        }
    }

    async fn publish(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        let body = &self.ring[(seq % 512) as usize];
        self.publisher
            .send(frame(seq, body))
            .await
            .expect("publish");
        seq
    }

    async fn drained(&self) {
        for _ in 0..2_000 {
            if self.relay.counts().relayed >= self.next_seq {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!(
            "the relay took {} of {} batches",
            self.relay.counts().relayed,
            self.next_seq
        );
    }
}

type Stream =
    futures::stream::BoxStream<'static, Result<common_proto::KvEventBatch, tonic::Status>>;

const UNTIL_DEADLINE: Duration = Duration::from_secs(10);

async fn until(stream: &mut Stream, seq: u64) -> common_proto::KvEventBatch {
    let wait = async {
        loop {
            let batch = stream.next().await.expect("stream open").expect("a batch");
            if batch.sequence_number == seq && !batch.events.is_empty() {
                return batch;
            }
        }
    };
    let Ok(batch) = tokio::time::timeout(UNTIL_DEADLINE, wait).await else {
        panic!("the batch of sequence {seq} did not arrive within {UNTIL_DEADLINE:?}");
    };
    batch
}

async fn calls_per_window(bed: &mut Bed, streams: &mut [Stream]) -> usize {
    let sync = bed.publish().await;
    for stream in streams.iter_mut() {
        until(stream, sync).await;
    }
    bed.drained().await;
    let before = counting_alloc::total_calls();
    for _ in 0..BATCHES {
        let seq = bed.publish().await;
        for stream in streams.iter_mut() {
            until(stream, seq).await;
        }
    }
    if streams.is_empty() {
        bed.drained().await;
    }
    counting_alloc::total_calls() - before
}

#[test]
fn a_subscriber_stream_allocates_this_much_per_relayed_batch() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("runtime");
    let mut per_batch = Vec::new();
    runtime.block_on(async {
        let mut bed = Bed::start().await;
        let mut streams: Vec<Stream> = Vec::new();
        for subscribers in 0..=2usize {
            while streams.len() < subscribers {
                let stream = bed
                    .relay
                    .subscribe(common_proto::SubscribeKvEventsRequest::default())
                    .expect("subscribed");
                streams.push(Box::pin(stream));
            }
            let calls = calls_per_window(&mut bed, &mut streams).await;
            per_batch.push(calls / BATCHES as usize);
            eprintln!(
                "allocation calls per relayed batch of {BLOCKS_PER_BATCH} blocks at {subscribers} \
                 subscriber(s): {}",
                calls / BATCHES as usize
            );
        }
    });
    let relay_alone = per_batch[0];
    let first = per_batch[1].saturating_sub(relay_alone);
    let second = per_batch[2].saturating_sub(per_batch[1]);
    eprintln!(
        "per batch: the relay alone {relay_alone}; the first subscriber adds {first}, the second \
         {second}"
    );
    assert!(
        first <= TAKER_CEILING,
        "the one stream of a relay adds {first} allocation calls per batch (ceiling \
         {TAKER_CEILING}: the batch goes out as it is, uncopied)"
    );
    assert!(
        second <= COPIER_CEILING,
        "a second stream adds {second} allocation calls per batch (ceiling {COPIER_CEILING}: \
         one copy of the batch)"
    );
    runtime.block_on(pin_flat_wire());
}

async fn pin_flat_wire() {
    for block_size in [16usize, 64] {
        let mut bed = Bed::start().await;
        let mut legacy = Box::pin(
            bed.relay
                .subscribe(common_proto::SubscribeKvEventsRequest::default())
                .expect("legacy"),
        );
        let mut fast = Box::pin(
            bed.relay
                .subscribe(common_proto::SubscribeKvEventsRequest {
                    content_hashes_only: true,
                    ..Default::default()
                })
                .expect("fast"),
        );
        let _ = until(&mut legacy, 0).await;
        let _ = until(&mut fast, 0).await;
        let body = payload_with_bs(1, block_size);
        bed.publisher.send(frame(1, &body)).await.expect("publish");
        let legacy_batch = until(&mut legacy, 1).await;
        let fast_batch = until(&mut fast, 1).await;

        let legacy_wire = legacy_batch.encode_to_vec();
        let fast_wire = fast_batch.encode_to_vec();
        let before = counting_alloc::total_calls();
        let dec_legacy =
            common_proto::KvEventBatch::decode(legacy_wire.as_slice()).expect("decode legacy");
        let legacy_dec_calls = counting_alloc::total_calls() - before;
        drop(dec_legacy);

        let before = counting_alloc::total_calls();
        let dec_fast =
            common_proto::KvEventBatch::decode(fast_wire.as_slice()).expect("decode fast");
        let fast_dec_calls = counting_alloc::total_calls() - before;
        drop(dec_fast);

        eprintln!(
            "flat_wire bs={block_size}: wire bytes legacy={} fast={} ({:.2}x smaller); \
             prost decode allocs legacy={} fast={} ({:.1}x fewer)",
            legacy_wire.len(),
            fast_wire.len(),
            legacy_wire.len() as f64 / fast_wire.len() as f64,
            legacy_dec_calls,
            fast_dec_calls,
            legacy_dec_calls as f64 / fast_dec_calls.max(1) as f64,
        );
        assert!(
            fast_wire.len() * 5 < legacy_wire.len() * 2,
            "expected flat wire ({}) to be >2.5x smaller than legacy ({})",
            fast_wire.len(),
            legacy_wire.len()
        );
        if block_size >= 64 {
            assert!(
                fast_wire.len() * 8 < legacy_wire.len(),
                "expected bs={block_size} flat wire ({}) to be >8x smaller than legacy ({})",
                fast_wire.len(),
                legacy_wire.len()
            );
        }
        assert!(fast_dec_calls * 8 < legacy_dec_calls);
    }

    let mut bed = Bed::start().await;
    let mut fast_streams: Vec<Stream> = vec![bed
        .relay
        .subscribe(common_proto::SubscribeKvEventsRequest {
            content_hashes_only: true,
            ..Default::default()
        })
        .expect("fast")];
    let flat_1 = calls_per_window(&mut bed, &mut fast_streams).await / BATCHES as usize;
    fast_streams.push(
        bed.relay
            .subscribe(common_proto::SubscribeKvEventsRequest {
                content_hashes_only: true,
                ..Default::default()
            })
            .expect("fast 2"),
    );
    let flat_2 = calls_per_window(&mut bed, &mut fast_streams).await / BATCHES as usize;
    eprintln!(
        "content_hashes_only relay allocs/batch: 1 sub={flat_1}, 2 subs={flat_2} \
         (second sub adds {})",
        flat_2.saturating_sub(flat_1)
    );
    assert!(flat_2.saturating_sub(flat_1) <= 16);
}
