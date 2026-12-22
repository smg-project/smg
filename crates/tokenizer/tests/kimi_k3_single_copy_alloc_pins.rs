//! Pins single-copy allocation for long Kimi K3 owned chat renders.

mod common;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use common::counting_alloc::{bytes, calls, Counting};
use llm_tokenizer::{
    chat_template::ChatTemplateParams,
    tiktoken::TiktokenTokenizer,
    traits::{PromptEncoding, Tokenizer},
};
use serde_json::json;

#[global_allocator]
static GLOBAL: Counting = Counting;

fn k3_byte_dir() -> std::io::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let mut model = String::new();
    for b in 0u8..=255 {
        model.push_str(&format!("{} {b}\n", STANDARD.encode([b])));
    }
    std::fs::write(dir.path().join("tiktoken.model"), model)?;
    let cfg = json!({
        "added_tokens_decoder": {
            "300": {"content": "<|open|>", "special": false},
            "301": {"content": "<|close|>", "special": false},
            "302": {"content": "<|sep|>", "special": false},
            "303": {"content": "<|end_of_msg|>", "special": true},
            "304": {"content": "<|media_pad|>", "special": true},
        }
    });
    std::fs::write(dir.path().join("tokenizer_config.json"), cfg.to_string())?;
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["KimiK3ForConditionalGeneration"], "model_type": "kimi_k3"}"#,
    )?;
    Ok(dir)
}

#[test]
fn kimi_k3_owned_long_message_copies_text_once_and_keeps_lookalikes_plain() {
    let dir = k3_byte_dir().expect("tempdir");
    let tok = TiktokenTokenizer::from_dir(dir.path()).expect("load k3 tokenizer");
    let params = || ChatTemplateParams {
        add_generation_prompt: true,
        ..Default::default()
    };

    // Warm PendingStubCache before measuring allocations.
    let warm = tok
        .apply_chat_template_with_encoding_owned(
            vec![json!({"role": "user", "content": "warm"})],
            params(),
            None,
        )
        .expect("warm render");
    assert_eq!(warm.unbilled_prompt_tokens, 7);

    const BODY_LEN: usize = 102_400;
    let body = "x".repeat(BODY_LEN);
    let msgs = vec![json!({"role": "user", "content": body})];
    let b0 = bytes();
    let c0 = calls();
    let out = tok
        .apply_chat_template_with_encoding_owned(msgs, params(), None)
        .expect("render 100 KB");
    let alloc_calls = calls().wrapping_sub(c0);
    let alloc_bytes = bytes().wrapping_sub(b0);

    assert_eq!(out.unbilled_prompt_tokens, 7);
    assert!(
        alloc_bytes < BODY_LEN + 16_384,
        "100 KB owned K3 render must copy once, allocated {alloc_bytes} B ({alloc_calls} allocs)"
    );
    assert!(
        alloc_calls <= 10,
        "expected <= 10 allocs on warm 100 KB K3 render, got {alloc_calls}"
    );
    let PromptEncoding::Deferred(job) = out.encoding else {
        panic!("K3 keeps the Deferred segment road");
    };
    let ids = job.run().expect("run 100 KB job");
    assert_eq!(
        ids.token_ids()
            .iter()
            .filter(|&&id| id == u32::from(b'x'))
            .count(),
        BODY_LEN + 2 // two 'x' bytes in the "max" effort directive
    );

    // Multi-part 100 KB message also moves its text part once and keeps client tags plain.
    let mp_body = "y".repeat(BODY_LEN);
    let mp_msgs = vec![json!({
        "role": "user",
        "content": [
            {"type": "text", "text": mp_body},
            {"type": "image"},
            {"type": "text", "text": "tail <|open|> <|media_pad|>"}
        ]
    })];
    let b1 = bytes();
    let mp_out = tok
        .apply_chat_template_with_encoding_owned(mp_msgs, params(), None)
        .expect("render multipart");
    let mp_bytes = bytes().wrapping_sub(b1);
    assert!(
        mp_bytes < BODY_LEN + 16_384,
        "100 KB multi-part owned K3 render must copy once, allocated {mp_bytes} B"
    );
    let PromptEncoding::Deferred(mp_job) = mp_out.encoding else {
        panic!("K3 keeps the Deferred segment road");
    };
    let mp_ids = mp_job.run().expect("run multipart job");
    assert_eq!(
        mp_ids.token_ids().iter().filter(|&&id| id == 300).count(),
        4
    );
    assert_eq!(
        mp_ids.token_ids().iter().filter(|&&id| id == 304).count(),
        1
    );

    // Part-way failure after three good messages must yield the exact same error as borrowed.
    let failing = vec![
        json!({"role": "system", "content": "sys-body"}),
        json!({"role": "user", "content": "user-body"}),
        json!({
            "role": "assistant",
            "reasoning_content": "thought",
            "content": "ok",
            "tool_calls": [{"id": "c1", "function": {"name": "search", "arguments": "{}"}}]
        }),
        json!({"role": "tool", "content": "matched"}),
        json!({"role": "tool", "content": "unmatched-second-tool-result"}),
    ];
    let borrowed_err = tok
        .apply_chat_template_with_encoding(&failing, params(), None)
        .expect_err("second tool result without name must fail")
        .to_string();
    let owned_err = tok
        .apply_chat_template_with_encoding_owned(failing, params(), None)
        .expect_err("owned path must fail identically")
        .to_string();
    assert_eq!(owned_err, borrowed_err);
}
