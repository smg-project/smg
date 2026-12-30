//! One KV event batch on its way through the servicer, a row a step: 88 blocks stored and 88
//! removed, of 16 and of 64 tokens. The gateway's steps are `smg-worker`'s bench of this name.
//!
//! Run: `cargo bench -p engine-servicer --bench kv_event_batch`. A row leaves its state as it found
//! it and is timed with `iter`, so a count of its instructions reads the step and its result's drop.
#![expect(
    clippy::expect_used,
    reason = "a benchmark stops on a batch it cannot build"
)]

use std::hint::black_box;

use bytes::BytesMut;
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use engine_servicer::{
    kv_history::EncodedBatch,
    kv_state::LiveState,
    kv_wire::{Normalizer, WireBatch},
};
use engine_zmq_client::codec::TrailingTolerant;
use prost::Message;
use serde_json::json;
use smg_grpc_client::common_proto::KvEventBatch;

const BLOCKS: u64 = 88;
/// Chains the batches go round; each batch stores one and removes the one half a round behind.
const RING: u64 = 32;
/// Tokens a block, and the bytes of a batch as sent: `smg-worker`'s bench reads this size.
const SIZES: [(u64, usize); 2] = [(16, 6_430), (64, 18_837)];

fn mix(seed: u64) -> u64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 32)
}

fn block_hashes(chain: u64) -> Vec<i64> {
    (0..BLOCKS)
        .map(|block| mix(chain * BLOCKS + block + 1) as i64)
        .collect()
}

fn payload(chain: u64, block_size: u64) -> Vec<u8> {
    let token_ids: Vec<u64> = (0..BLOCKS * block_size)
        .map(|token| mix((chain + 1) << 32 | token) % 150_000)
        .collect();
    let events = json!([
        {
            "type": "BlockStored",
            "block_hashes": block_hashes(chain),
            "parent_block_hash": null,
            "token_ids": token_ids,
            "block_size": block_size,
            "lora_id": null,
            "medium": "GPU",
            "lora_name": null,
            "group_idx": 0,
            "kv_cache_spec_kind": "full_attention",
        },
        {
            "type": "BlockRemoved",
            "block_hashes": block_hashes((chain + RING / 2) % RING),
            "medium": "GPU",
            "group_idx": 0,
        },
    ]);
    rmp_serde::to_vec_named(&json!([1_700_000_000.0, events, 0])).expect("encodes")
}

fn decode(payload: &[u8]) -> WireBatch {
    rmp_serde::from_slice::<TrailingTolerant<WireBatch>>(payload)
        .expect("decodes")
        .0
}

fn batch(normalizer: &mut Normalizer, payload: &[u8]) -> KvEventBatch {
    normalizer.normalize_batch(decode(payload), 1, &mut 0)
}

fn benches(c: &mut Criterion) {
    for (block_size, wire_bytes) in SIZES {
        let payloads: Vec<Vec<u8>> = (0..RING).map(|chain| payload(chain, block_size)).collect();
        let mut normalizer = Normalizer::new();
        let batches: Vec<KvEventBatch> = payloads
            .iter()
            .map(|payload| batch(&mut normalizer, payload))
            .collect();
        let first = &batches[0];

        let mut group = c.benchmark_group("kv_event_batch");
        group.throughput(Throughput::Elements(BLOCKS * 2));
        let row = |step: &str| format!("{step}/{block_size}_tokens");
        group.bench_function(row("decode"), |b| b.iter(|| decode(&payloads[0])));
        let mut turn = 0;
        group.bench_function(row("decode_and_normalize"), |b| {
            b.iter(|| {
                let normalized = batch(&mut normalizer, &payloads[turn]);
                turn = (turn + 1) % payloads.len();
                normalized
            });
        });
        // A block stored again was taken out half a round before, so both of a block's paths ran.
        assert_eq!(normalizer.counts().duplicate_stores, 0);
        group.bench_function(row("history_encode"), |b| {
            b.iter(|| EncodedBatch::new(first));
        });

        let mut state = LiveState::new();
        batches.iter().for_each(|batch| state.apply(batch));
        let held = state.blocks();
        assert_eq!(held, BLOCKS * RING / 2);
        let mut turn = 0;
        group.bench_function(row("relay_state"), |b| {
            b.iter(|| {
                state.apply(&batches[turn]);
                turn = (turn + 1) % batches.len();
            });
        });
        assert_eq!(state.blocks(), held);

        // As sent: the relay stamps the batch, and the stream's codec measures it and then writes it.
        let sent = KvEventBatch {
            publisher_incarnation: mix(0),
            ..first.clone()
        };
        assert_eq!(sent.encoded_len(), wire_bytes);
        let mut frame = BytesMut::with_capacity(wire_bytes);
        group.bench_function(row("stream_encode"), |b| {
            b.iter(|| {
                frame.clear();
                sent.encode(&mut frame).expect("fits");
                black_box(&frame[..]);
            });
        });
        group.bench_function(row("copy_for_another_stream"), |b| b.iter(|| first.clone()));
        group.finish();
    }
}

criterion_group!(kv_event_batch, benches);
criterion_main!(kv_event_batch);
