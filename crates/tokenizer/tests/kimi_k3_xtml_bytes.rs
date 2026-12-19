//! Byte pin for Kimi K3 XTML rendering on a 100 KB turn: unchanged messages
//! stay on the no-clone road, so rendering allocates at most one segment copy
//! plus the flattened output string and never clones message payloads.

mod common;

use std::sync::atomic::Ordering;

use common::counting_alloc::{Counting, ALLOCATED};
use llm_tokenizer::{
    chat_template::ChatTemplateParams,
    encoders::kimi_k3_xtml::{apply_kimi_k3_xtml_with_effort_default, KimiXtml},
};
use serde_json::json;

#[global_allocator]
static GLOBAL: Counting = Counting;

/// A 100 KB turn allocates at most one segment copy plus the joined output, and
/// a 100 KB ignored field on the same message adds 0 allocated bytes.
#[test]
fn kimi_k3_xtml_100kb_turn_stays_on_no_clone_road() {
    const BODY_LEN: usize = 102_400;
    let body = "a".repeat(BODY_LEN);
    let plain = vec![json!({"role": "user", "content": body})];
    let with_unused = vec![json!({
        "role": "user",
        "content": body,
        "unused_payload": "b".repeat(BODY_LEN),
    })];
    let params = ChatTemplateParams {
        add_generation_prompt: true,
        ..Default::default()
    };

    // Warm once so allocator/lazy setup does not skew the byte delta.
    let _ =
        apply_kimi_k3_xtml_with_effort_default(KimiXtml::K3, &plain, &params).expect("warm render");

    let before = ALLOCATED.load(Ordering::Relaxed);
    let out_plain = apply_kimi_k3_xtml_with_effort_default(KimiXtml::K3, &plain, &params)
        .expect("plain render");
    let plain_bytes = ALLOCATED.load(Ordering::Relaxed) - before;

    let before = ALLOCATED.load(Ordering::Relaxed);
    let out_unused = apply_kimi_k3_xtml_with_effort_default(KimiXtml::K3, &with_unused, &params)
        .expect("unused-payload render");
    let unused_bytes = ALLOCATED.load(Ordering::Relaxed) - before;

    assert_eq!(out_plain, out_unused);
    // One segment copy plus flattened output growth and tag overhead; any
    // full-message clone adds at least another full `BODY_LEN` copy, and the
    // lower bound rejects a silent/zero counter.
    assert!(
        (2 * BODY_LEN..340_000).contains(&plain_bytes),
        "100 KB render allocated {plain_bytes} bytes (expected in {}..340000)",
        2 * BODY_LEN
    );
    assert_eq!(
        unused_bytes, plain_bytes,
        "100 KB ignored field must allocate 0 extra bytes ({unused_bytes} vs {plain_bytes})"
    );
}
