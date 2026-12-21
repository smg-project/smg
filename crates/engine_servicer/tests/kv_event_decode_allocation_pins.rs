#![expect(
    clippy::expect_used,
    clippy::print_stderr,
    reason = "a test that stops on a broken setup and prints the counts it reads"
)]
#![expect(
    unsafe_code,
    reason = "a thread-local counting global allocator isolates each pin from parallel test threads"
)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

use engine_servicer::kv_wire::{tier_of, WireBatch};
use serde_json::{json, Value};

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: forwarded to the system allocator with the same layout contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        CALLS.with(|calls| calls.set(calls.get() + 1));
        // SAFETY: `ptr` came from `alloc` with this layout; caller upholds `new_size`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn calls_to_decode(event: &Value, events: usize) -> usize {
    let list: Vec<_> = (0..events).map(|_| event.clone()).collect();
    let bytes = rmp_serde::to_vec_named(&json!([1_700_000_000.0, list, 0])).expect("encodes");
    let before = CALLS.with(Cell::get);
    let batch: WireBatch = rmp_serde::from_slice(&bytes).expect("decodes");
    let calls = CALLS.with(Cell::get) - before;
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
    }
}

#[test]
fn tier_lookup_allocates_nothing() {
    let before = CALLS.with(Cell::get);
    for medium in [
        None,
        Some("GPU"),
        Some("cpu_pinned"),
        Some("STORAGE"),
        Some("MARS"),
    ] {
        let _ = std::hint::black_box(tier_of(medium));
    }
    let calls = CALLS.with(Cell::get) - before;
    assert_eq!(calls, 0, "tier_of must not allocate");
}
