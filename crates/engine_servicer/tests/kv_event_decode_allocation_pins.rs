//! What the decode of a publisher batch allocates for the keys of its
//! events: nothing. vLLM and SGLang publish an event as a tagged map
//! (`{"type": "BlockStored", ...}`); the relay tells each key in place, so
//! an event costs what its values cost, however many keys it carries.
//! Pinned by reading one store in two spellings, so the pin holds no figure
//! of a dependency; the counts of a full event are printed beside it. A
//! separate executable, so it can declare the counting allocator.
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

/// The allocation calls of decoding one batch of `events` copies of `event`.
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
    // The fields a store carries, and nothing else.
    let bare = json!({
        "type": "BlockStored",
        "block_hashes": [11, 12, 13, 14],
        "token_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        "block_size": 4,
    });
    // The same store under six more keys whose values allocate nothing:
    // three named fields, two of the tail and one the relay ignores.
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
    // A store as an engine publishes it, for the printed counts.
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
    }
}
