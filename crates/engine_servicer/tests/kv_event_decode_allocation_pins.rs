#![expect(
    clippy::expect_used,
    clippy::print_stderr,
    reason = "a test that stops on a broken setup and prints the counts it reads"
)]

mod common;

use common::counting_alloc::{self, Counting};
use engine_servicer::kv_wire::WireBatch;
use serde_json::{json, Value};

#[global_allocator]
static GLOBAL: Counting = Counting;

fn calls_to_decode(event: &Value, events: usize) -> usize {
    let list: Vec<_> = (0..events).map(|_| event.clone()).collect();
    let bytes = rmp_serde::to_vec_named(&json!([1_700_000_000.0, list, 0])).expect("encodes");
    let before = counting_alloc::total_calls();
    let batch: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
    let calls = counting_alloc::total_calls() - before;
    assert_eq!(batch.events.len(), events);
    calls
}

#[test]
fn a_key_of_a_tagged_map_event_allocates_nothing() {
    let bare = json!({
        "type": "BlockStored",
        "block_hashes": [11, 12, 13, 14],
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        "block_size": 4,
    });
    let mut keyed = bare.clone();
    for (key, value) in [
        ("parent_block_hash", Value::Null),
        ("lora_id", Value::Null),
        ("lora_name", Value::Null),
        ("group_idx", json!(0)),
        ("group_mask", json!(0)),
        ("a_key_of_a_newer_engine", json!(0)),
    ] {
        keyed[key] = value;
    }
    let full = json!({
        "type": "BlockStored",
        "block_hashes": [11, 12, 13, 14],
        "parent_block_hash": null,
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        "block_size": 4,
        "lora_id": null,
        "medium": "GPU",
        "lora_name": null,
        "group_idx": 0,
        "kv_cache_spec_kind": "full_attention",
    });
    for events in [1_usize, 8] {
        let bare_calls = calls_to_decode(&bare, events);
        let keyed_calls = calls_to_decode(&keyed, events);
        let full_calls = calls_to_decode(&full, events);
        eprintln!(
            "allocation calls to decode a batch of {events} tagged-map events: {bare_calls} \
             under four keys, {keyed_calls} under ten keys, {full_calls} for a full store"
        );
        assert_eq!(
            keyed_calls, bare_calls,
            "six more keys an event allocate nothing: one call a key with owned keys"
        );
        assert_eq!(
            full_calls, bare_calls,
            "interned medium and kv_cache_spec_kind allocate nothing during decode"
        );
        assert_eq!(
            bare_calls,
            1 + 2 * events,
            "exactly one events vec plus one block_hashes vec and one token_ids vec per event"
        );
    }

    let hashes: Vec<i64> = (1..=64).collect();
    let tokens: Vec<u32> = (0..1024).collect();
    let map_batch = json!([
        1_700_000_000.0,
        [
            {
                "type": "BlockStored",
                "block_hashes": hashes,
                "parent_block_hash": null,
                "token_ids": tokens,
                "block_size": 16,
                "lora_id": null,
                "medium": "GPU",
                "lora_name": null,
                "group_idx": 0,
                "kv_cache_spec_kind": "full_attention",
                "locality": "LOCAL",
            },
            {
                "type": "BlockRemoved",
                "block_hashes": hashes,
                "medium": "GPU",
                "group_idx": 0,
                "locality": "LOCAL",
            }
        ],
        0
    ]);
    let pos_batch = json!([
        1_700_000_000.0,
        [
            [
                "BlockStored",
                hashes,
                null,
                tokens,
                16,
                null,
                "GPU",
                null,
                null,
                0,
                "full_attention",
                null,
                "LOCAL"
            ],
            ["BlockRemoved", hashes, "GPU", 0, "LOCAL"]
        ],
        0
    ]);
    for (label, value) in [("map", map_batch), ("positional", pos_batch)] {
        let bytes = rmp_serde::to_vec_named(&value).expect("encodes");
        let before = counting_alloc::total_calls();
        let batch: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
        let calls = counting_alloc::total_calls() - before;
        assert_eq!(batch.events.len(), 2);
        assert_eq!(
            calls, 4,
            "{label}: expected 4 exact allocations (events, stored hashes, tokens, removed hashes), got {calls}"
        );
    }
}
