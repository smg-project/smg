#![expect(
    clippy::print_stderr,
    reason = "the count a pin reads is printed for the Numbers table"
)]

mod common;

use bytes::Bytes;
use common::counting_alloc::{calls, Counting};
use smg_external_router::sse::SseEncoder;

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = calls();
    let out = work();
    (out, calls() - before)
}

fn delta(i: usize) -> serde_json::Value {
    serde_json::json!({
        "type": "response.output_text.delta",
        "sequence_number": i,
        "item_id": "msg_0123456789abcdef0123456789abcdef",
        "output_index": 0,
        "content_index": 0,
        "delta": "a dozen words of answer text that a model streams per step ",
    })
}

fn terminal() -> serde_json::Value {
    serde_json::json!({"type": "response.completed", "text": "x".repeat(40 * 1024)})
}

#[test]
fn delta_frames_are_cut_from_one_block() {
    let mut enc = SseEncoder::new();
    let deltas: Vec<serde_json::Value> = (0..=10).map(delta).collect();
    let mut frames: Vec<Bytes> = Vec::with_capacity(deltas.len());
    frames.push(enc.encode_data(&deltas[0]).expect("a frame"));
    let ((), allocations) = allocations_during(|| {
        for value in &deltas[1..] {
            frames.push(enc.encode_data(value).expect("a frame"));
        }
    });
    assert_eq!(frames.len(), 11);
    assert!(frames[0].len() > 200, "the delta is a realistic frame");
    eprintln!("allocation calls for ten delta frames after the first: {allocations}");
    assert_eq!(allocations, 0, "allocation calls for ten delta frames");
}

#[test]
fn delta_frames_after_a_large_frame_are_cut_from_one_block() {
    let mut enc = SseEncoder::new();
    let _large = enc.encode_data(&terminal()).expect("a frame");
    let deltas: Vec<serde_json::Value> = (0..=10).map(delta).collect();
    let mut frames: Vec<Bytes> = Vec::with_capacity(deltas.len());
    frames.push(enc.encode_data(&deltas[0]).expect("a frame"));
    let ((), allocations) = allocations_during(|| {
        for value in &deltas[1..] {
            frames.push(enc.encode_data(value).expect("a frame"));
        }
    });
    assert_eq!(frames.len(), 11);
    eprintln!("allocation calls for ten delta frames after a large frame: {allocations}");
    assert_eq!(
        allocations, 0,
        "allocation calls for ten delta frames after a large frame"
    );
}

/// The second frame wraps the first, so it is a little longer than the length the reservation is
/// keyed on; the block's headroom takes it.
#[test]
fn a_longer_frame_after_a_large_frame_takes_one_block() {
    let mut enc = SseEncoder::new();
    let text = "x".repeat(40 * 1024);
    let first = enc
        .encode_data(&serde_json::json!({"type": "response.output_text.done", "text": text}))
        .expect("a frame");
    let wrapped = serde_json::json!({
        "type": "response.content_part.done",
        "part": {"type": "output_text", "text": text}
    });
    let (second, allocations) = allocations_during(|| enc.encode_data(&wrapped).expect("a frame"));
    assert!(
        second.len() > first.len(),
        "the second frame wraps the first"
    );
    eprintln!("allocation calls for a longer frame after a large frame: {allocations}");
    assert_eq!(
        allocations, 2,
        "allocation calls for a longer frame after a large frame"
    );
}

/// The second frame is a little longer than the first and leaves a tail under a block; reserving
/// the last frame's length and a block more on that tail would reallocate the dead block, one call.
#[test]
fn a_frame_after_dropped_large_frames_takes_their_block_back() {
    let mut enc = SseEncoder::new();
    let text = "x".repeat(100 * 1024);
    let first = enc
        .encode_data(&serde_json::json!({"type": "response.output_text.done", "text": text}))
        .expect("a frame");
    let second = enc
        .encode_data(&serde_json::json!({
            "type": "response.content_part.done",
            "part": {"type": "output_text", "text": text}
        }))
        .expect("a frame");
    assert!(
        second.len() > first.len(),
        "the second frame wraps the first"
    );
    drop(first);
    drop(second);
    let next = delta(0);
    let (frame, allocations) = allocations_during(|| enc.encode_data(&next).expect("a frame"));
    assert!(!frame.is_empty(), "a frame");
    eprintln!("allocation calls for a frame after dropped large frames: {allocations}");
    assert_eq!(
        allocations, 0,
        "allocation calls for a frame after dropped large frames"
    );
}
