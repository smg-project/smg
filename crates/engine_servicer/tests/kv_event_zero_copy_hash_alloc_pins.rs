#![expect(
    clippy::expect_used,
    clippy::print_stderr,
    reason = "an allocation-pin test stops on setup failure and prints the counts it measures"
)]

mod common;

use common::counting_alloc::{self, Counting};
use engine_servicer::kv_wire::{BlockHash, WireBatch, WireEvent};
use rmpv::Value;

#[global_allocator]
static GLOBAL: Counting = Counting;

const BLOCKS: usize = 88;
const DIGEST_LEN: usize = 32;

fn digest(seed: u64) -> Vec<u8> {
    let mut buf = vec![0u8; DIGEST_LEN];
    buf[..8].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    buf[24..32].copy_from_slice(&seed.to_be_bytes());
    buf
}

fn encode_value(value: &Value) -> Vec<u8> {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, value).expect("encodes msgpack");
    bytes
}

fn raw_hashes(start: u64, count: usize) -> Value {
    Value::Array(
        (0..count as u64)
            .map(|i| Value::Binary(digest(start + i)))
            .collect(),
    )
}

fn token_ids(count: usize) -> Value {
    Value::Array((0..count as u64).map(Value::from).collect())
}

fn map_stored_event(parent: Value) -> Value {
    Value::Map(vec![
        (Value::from("type"), Value::from("BlockStored")),
        (Value::from("block_hashes"), raw_hashes(100, BLOCKS)),
        (Value::from("parent_block_hash"), parent),
        (Value::from("token_ids"), token_ids(BLOCKS * 16)),
        (Value::from("block_size"), Value::from(16)),
        (Value::from("lora_id"), Value::Nil),
        (Value::from("medium"), Value::from("GPU")),
        (Value::from("lora_name"), Value::Nil),
        (Value::from("group_idx"), Value::from(0)),
        (
            Value::from("kv_cache_spec_kind"),
            Value::from("full_attention"),
        ),
        (Value::from("locality"), Value::from("LOCAL")),
    ])
}

fn map_removed_event() -> Value {
    Value::Map(vec![
        (Value::from("type"), Value::from("BlockRemoved")),
        (Value::from("block_hashes"), raw_hashes(500, BLOCKS)),
        (Value::from("medium"), Value::from("GPU")),
        (Value::from("group_idx"), Value::from(0)),
        (Value::from("locality"), Value::from("LOCAL")),
    ])
}

fn pos_stored_event(parent: Value) -> Value {
    Value::Array(vec![
        Value::from("BlockStored"),
        raw_hashes(100, BLOCKS),
        parent,
        token_ids(BLOCKS * 16),
        Value::from(16),
        Value::Nil,
        Value::from("GPU"),
        Value::Nil,
        Value::Nil,
        Value::from(0),
        Value::from("full_attention"),
        Value::Nil,
        Value::from("LOCAL"),
    ])
}

fn pos_removed_event() -> Value {
    Value::Array(vec![
        Value::from("BlockRemoved"),
        raw_hashes(500, BLOCKS),
        Value::from("GPU"),
        Value::from(0),
        Value::from("LOCAL"),
    ])
}

#[test]
fn raw_bytes_block_hashes_and_parent_allocate_no_per_hash_buffers() {
    let single_store = encode_value(&Value::Array(vec![
        Value::F64(1_700_000_000.0),
        Value::Array(vec![map_stored_event(Value::Binary(digest(99)))]),
        Value::from(0),
    ]));
    let before = counting_alloc::total_calls();
    let batch: WireBatch = rmp_serde::from_slice(&single_store).expect("decodes single store");
    let calls = counting_alloc::total_calls() - before;
    eprintln!("single 88-block raw-digest BlockStored + raw parent: {calls} allocations");
    match &batch.events[0] {
        WireEvent::BlockStored(stored) => {
            assert_eq!(stored.block_hashes.len(), BLOCKS);
            assert_eq!(stored.block_hashes[0], BlockHash(100));
            assert_eq!(
                stored.block_hashes[BLOCKS - 1],
                BlockHash(100 + BLOCKS as i64 - 1)
            );
            assert_eq!(stored.parent_block_hash, Some(BlockHash(99)));
        }
        other => panic!("expected BlockStored, got {other:?}"),
    }
    assert_eq!(
        calls, 3,
        "expected exactly 3 allocations (events vec, block_hashes vec, token_ids vec), got {calls}"
    );

    let map_batch = encode_value(&Value::Array(vec![
        Value::F64(1_700_000_000.0),
        Value::Array(vec![
            map_stored_event(Value::Binary(digest(99))),
            map_removed_event(),
        ]),
        Value::from(0),
    ]));
    let pos_batch = encode_value(&Value::Array(vec![
        Value::F64(1_700_000_000.0),
        Value::Array(vec![
            pos_stored_event(Value::Binary(digest(99))),
            pos_removed_event(),
        ]),
        Value::from(0),
    ]));
    for (label, bytes) in [("map", &map_batch), ("positional", &pos_batch)] {
        let before = counting_alloc::total_calls();
        let batch: WireBatch = rmp_serde::from_slice(bytes).expect("decodes two-event batch");
        let calls = counting_alloc::total_calls() - before;
        eprintln!("{label} 88-block stored+removed raw-digest batch: {calls} allocations");
        assert_eq!(batch.events.len(), 2);
        match &batch.events[1] {
            WireEvent::BlockRemoved(removed) => {
                assert_eq!(removed.block_hashes.len(), BLOCKS);
                assert_eq!(removed.block_hashes[0], BlockHash(500));
            }
            other => panic!("{label}: expected BlockRemoved, got {other:?}"),
        }
        assert_eq!(
            calls, 4,
            "{label}: expected 4 allocations (events, stored hashes, tokens, removed hashes), got {calls}"
        );
    }
}
