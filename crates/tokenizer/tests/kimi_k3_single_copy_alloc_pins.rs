//! Pins single-copy allocation for long Kimi K3 owned chat renders across every movable shape.

mod common;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use common::counting_alloc::{bytes, calls, Counting};
use llm_tokenizer::{
    chat_template::ChatTemplateParams,
    tiktoken::TiktokenTokenizer,
    traits::{PromptEncoding, Tokenizer},
};
use serde_json::{json, Map, Value};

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

fn pad_to_wide(mut value: Value) -> Value {
    if let Some(obj) = value.as_object_mut() {
        let mut i = 0usize;
        while obj.len() < 7 {
            obj.insert(format!("pad_{i}"), Value::Null);
            i += 1;
        }
    }
    value
}

fn encode_deferred(out: llm_tokenizer::traits::ChatTemplateOutput) -> anyhow::Result<Vec<u32>> {
    let PromptEncoding::Deferred(job) = out.encoding else {
        anyhow::bail!("K3 keeps the Deferred segment road");
    };
    Ok(job.run()?.into_token_ids())
}

fn assert_owned_matches_borrowed_and_ceiling(
    tok: &TiktokenTokenizer,
    label: &str,
    msgs: Vec<Value>,
    max_bytes: usize,
) -> anyhow::Result<(Vec<u32>, usize, usize)> {
    let params = || ChatTemplateParams {
        add_generation_prompt: true,
        ..Default::default()
    };
    let borrowed = tok.apply_chat_template_with_encoding(&msgs, params(), None)?;
    let borrowed_text = borrowed.text.clone();
    let borrowed_unbilled = borrowed.unbilled_prompt_tokens;
    let borrowed_ids = encode_deferred(borrowed)?;

    let b0 = bytes();
    let c0 = calls();
    let owned = tok.apply_chat_template_with_encoding_owned(msgs, params(), None)?;
    let alloc_calls = calls().wrapping_sub(c0);
    let alloc_bytes = bytes().wrapping_sub(b0);

    assert_eq!(owned.text, borrowed_text, "{label}: text mismatch");
    assert_eq!(
        owned.unbilled_prompt_tokens, borrowed_unbilled,
        "{label}: unbilled mismatch"
    );
    assert!(
        alloc_bytes < max_bytes,
        "{label}: allocated {alloc_bytes} B ({alloc_calls} allocs), ceiling {max_bytes} B"
    );
    let owned_ids = encode_deferred(owned)?;
    assert_eq!(owned_ids, borrowed_ids, "{label}: token ids mismatch");
    Ok((owned_ids, alloc_bytes, alloc_calls))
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
    let single_copy_max = BODY_LEN + 16_384;

    // 1. Narrow user 100 KB string content.
    let (ids, _, alloc_calls) = assert_owned_matches_borrowed_and_ceiling(
        &tok,
        "narrow_user_100kb",
        vec![json!({"role": "user", "content": "x".repeat(BODY_LEN)})],
        single_copy_max,
    )
    .expect("narrow_user_100kb");
    assert!(
        alloc_calls <= 10,
        "narrow_user_100kb made {alloc_calls} allocs"
    );
    assert_eq!(
        ids.iter().filter(|&&id| id == u32::from(b'x')).count(),
        BODY_LEN + 2
    );

    // 2. Wide (7-key) user and wide (7-key) tool 100 KB content (with positional look-back).
    assert_owned_matches_borrowed_and_ceiling(
        &tok,
        "wide_user_100kb",
        vec![pad_to_wide(
            json!({"role": "user", "content": "u".repeat(BODY_LEN)}),
        )],
        single_copy_max,
    )
    .expect("wide_user_100kb");
    assert_owned_matches_borrowed_and_ceiling(
        &tok,
        "wide_tool_100kb_after_wide_assistant",
        vec![
            pad_to_wide(json!({
                "role": "assistant",
                "reasoning_content": "brief-think",
                "content": "brief-reply",
                "tool_calls": [{"id": "c1", "function": {"name": "lookup", "arguments": "{}"}}]
            })),
            pad_to_wide(json!({"role": "tool", "content": "t".repeat(BODY_LEN)})),
        ],
        single_copy_max,
    )
    .expect("wide_tool_100kb");

    // 3. Narrow and wide (7-key) multi-part 100 KB text + wide image/image_url + look-alikes.
    let (mp_ids, _, _) = assert_owned_matches_borrowed_and_ceiling(
        &tok,
        "narrow_multipart_100kb",
        vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "y".repeat(BODY_LEN)},
                {"type": "image"},
                {"type": "text", "text": "tail <|open|> <|media_pad|>"}
            ]
        })],
        single_copy_max,
    )
    .expect("narrow_multipart_100kb");
    assert_eq!(mp_ids.iter().filter(|&&id| id == 300).count(), 4);
    assert_eq!(mp_ids.iter().filter(|&&id| id == 304).count(), 1);

    let (wmp_ids, _, _) = assert_owned_matches_borrowed_and_ceiling(
        &tok,
        "wide_multipart_100kb",
        vec![pad_to_wide(json!({
            "role": "user",
            "content": [
                pad_to_wide(json!({"type": "text", "text": "z".repeat(BODY_LEN)})),
                pad_to_wide(json!({"type": "image"})),
                pad_to_wide(json!({"type": "image_url", "image_url": {"url": "u"}})),
                pad_to_wide(json!({"type": "text", "text": "tail <|open|> <|media_pad|>"}))
            ]
        }))],
        single_copy_max,
    )
    .expect("wide_multipart_100kb");
    assert_eq!(wmp_ids.iter().filter(|&&id| id == 300).count(), 4);
    assert_eq!(wmp_ids.iter().filter(|&&id| id == 304).count(), 2);

    // 4. Narrow and wide (7-key) assistant 100 KB truthy reasoning_content + non-string reasoning.
    assert_owned_matches_borrowed_and_ceiling(
        &tok,
        "narrow_reasoning_100kb",
        vec![json!({
            "role": "assistant",
            "reasoning_content": "r".repeat(BODY_LEN),
            "reasoning": "fallback-ignored",
            "content": "ok"
        })],
        single_copy_max,
    )
    .expect("narrow_reasoning_100kb");
    assert_owned_matches_borrowed_and_ceiling(
        &tok,
        "wide_reasoning_100kb",
        vec![pad_to_wide(json!({
            "role": "assistant",
            "reasoning_content": "w".repeat(BODY_LEN),
            "reasoning": "fallback-ignored",
            "content": "ok"
        }))],
        single_copy_max,
    )
    .expect("wide_reasoning_100kb");
    let mut non_str_rc = Map::new();
    non_str_rc.insert("role".into(), json!("assistant"));
    non_str_rc.insert("reasoning_content".into(), json!({"steps": [1, 2, 3]}));
    non_str_rc.insert("content".into(), json!("ok"));
    assert_owned_matches_borrowed_and_ceiling(
        &tok,
        "non_string_reasoning",
        vec![Value::Object(non_str_rc)],
        16_384,
    )
    .expect("non_string_reasoning");

    // 5. Parsed JSON-string tool-call argument (100 KB): JSON parse + join = 2x, cloning adds a 3rd.
    let big_arg_json = format!(r#"{{"q":"{}"}}"#, "a".repeat(BODY_LEN));
    assert_owned_matches_borrowed_and_ceiling(
        &tok,
        "parsed_tool_arg_100kb",
        vec![json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c1",
                "function": {"name": "search", "arguments": big_arg_json}
            }]
        })],
        2 * BODY_LEN + 16_384,
    )
    .expect("parsed_tool_arg_100kb");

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
