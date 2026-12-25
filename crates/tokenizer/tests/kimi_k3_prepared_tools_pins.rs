//! Pins Kimi K3 warm and cold `PreparedTools` native-text allocations and look-alike token IDs.

#![expect(clippy::expect_used, reason = "test fixtures and assertions")]

mod common;

use std::sync::atomic::Ordering;

use common::{
    counting_alloc::{bytes, calls, Counting, LIVE},
    kimi_k3_byte_dir, make_deepseek_tools, resolve_prompt_ids,
};
use llm_tokenizer::{
    chat_template::{ChatTemplateParams, PreparedTools},
    tiktoken::TiktokenTokenizer,
    traits::{PromptEncoding, Tokenizer},
};
use serde_json::json;

#[global_allocator]
static GLOBAL: Counting = Counting;

fn kimi_k3_tokenizer() -> TiktokenTokenizer {
    let dir = kimi_k3_byte_dir(json!({
        "256": {"content": "<|open|>", "special": true},
        "257": {"content": "<|close|>", "special": true},
        "258": {"content": "<|sep|>", "special": true},
        "259": {"content": "<|end_of_msg|>", "special": true}
    }))
    .expect("create kimi k3 tempdir");
    TiktokenTokenizer::from_dir(dir.path()).expect("load kimi k3 tokenizer")
}

#[test]
fn kimi_k3_prepared_tools_warm_skips_declare_and_cold_matches_uncached() {
    let tok = kimi_k3_tokenizer();
    let tools = make_deepseek_tools(4);
    let msgs = [
        json!({"role": "system", "content": "Be terse."}),
        json!({"role": "user", "content": "check metrics"}),
    ];

    let _ = tok
        .apply_chat_template_with_encoding(
            &msgs,
            ChatTemplateParams {
                add_generation_prompt: true,
                tools: Some(&tools),
                ..Default::default()
            },
            None,
        )
        .expect("warm pending stub cache");

    let c0 = calls();
    let b0 = bytes();
    let uncached = tok
        .apply_chat_template_with_encoding(
            &msgs,
            ChatTemplateParams {
                add_generation_prompt: true,
                tools: Some(&tools),
                ..Default::default()
            },
            None,
        )
        .expect("uncached");
    let uncached_calls = calls() - c0;
    let uncached_bytes = bytes().wrapping_sub(b0);

    let prep = PreparedTools::new(tools);
    let c1 = calls();
    let b1 = bytes();
    let cold = tok
        .apply_chat_template_with_encoding(
            &msgs,
            ChatTemplateParams {
                add_generation_prompt: true,
                tools: Some(prep.tools()),
                prepared_tools: Some(&prep),
                ..Default::default()
            },
            None,
        )
        .expect("cold prepared");
    let cold_calls = calls() - c1;
    let cold_bytes = bytes().wrapping_sub(b1);

    assert_eq!(cold.text, uncached.text);
    assert!(matches!(cold.encoding, PromptEncoding::Deferred(_)));

    let c2 = calls();
    let b2 = bytes();
    let warm = tok
        .apply_chat_template_with_encoding(
            &msgs,
            ChatTemplateParams {
                add_generation_prompt: true,
                tools: Some(prep.tools()),
                prepared_tools: Some(&prep),
                ..Default::default()
            },
            None,
        )
        .expect("warm prepared");
    let warm_calls = calls() - c2;
    let warm_bytes = bytes().wrapping_sub(b2);

    assert_eq!(warm.text, uncached.text);
    assert!(matches!(warm.encoding, PromptEncoding::Deferred(_)));
    let uncached_ids = resolve_prompt_ids(&tok, uncached);
    assert_eq!(
        resolve_prompt_ids(&tok, cold),
        uncached_ids,
        "cold resolved IDs"
    );
    assert_eq!(
        resolve_prompt_ids(&tok, warm),
        uncached_ids,
        "warm resolved IDs"
    );
    assert_eq!(
        (uncached_calls, cold_calls, warm_calls),
        (64, 65, 13),
        "warm Kimi K3 render must skip tool sorting and serialization (uncached={uncached_calls}A/{uncached_bytes}B cold={cold_calls}A/{cold_bytes}B warm={warm_calls}A/{warm_bytes}B)"
    );
    assert_eq!(
        (uncached_bytes, cold_bytes, warm_bytes),
        (18_761, 18_761, 11_593),
        "warm Kimi K3 render byte counts drifted"
    );

    // Verify retained heap bytes equal exact serialized length without spare capacity
    // across plain JSON, float fallback, and the slot-cap boundary.
    type RetainedCase = (&'static str, fn() -> Vec<serde_json::Value>, Option<usize>);
    fn four_plain_tools() -> Vec<serde_json::Value> {
        make_deepseek_tools(4)
    }
    fn float_fallback_tools() -> Vec<serde_json::Value> {
        vec![json!({"z": 1, "a": 2, "m": {"y": 1e-6, "b": 2}})]
    }
    fn at_128k_cap_tools() -> Vec<serde_json::Value> {
        let overhead =
            r#"[{"function":{"description":"","name":"sz","parameters":{"type":"object"}},"type":"function"}]"#
                .len();
        vec![json!({
            "type": "function",
            "function": {
                "name": "sz",
                "description": "z".repeat(128 * 1024 - overhead),
                "parameters": {"type": "object"}
            }
        })]
    }
    let cases: [RetainedCase; 3] = [
        ("four_plain", four_plain_tools, None),
        ("float_fallback", float_fallback_tools, Some(37)),
        ("at_128k_cap", at_128k_cap_tools, Some(128 * 1024)),
    ];
    for (label, build_tools, expected_exact) in cases {
        let prep_unwarmed = PreparedTools::new(build_tools());
        let prep_warm = PreparedTools::new(build_tools());
        let rendered = tok
            .apply_chat_template(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(prep_warm.tools()),
                    prepared_tools: Some(&prep_warm),
                    ..Default::default()
                },
            )
            .expect("retained-bytes cold render");
        let start = rendered
            .find("```json\n")
            .expect("tool declare fence start")
            + "```json\n".len();
        let end = rendered[start..]
            .find("\n```")
            .expect("tool declare fence end")
            + start;
        let json_len = end - start;
        if let Some(exact) = expected_exact {
            assert_eq!(json_len, exact, "{label}: unexpected fixture JSON length");
        }
        drop(rendered);
        let before_unwarmed = LIVE.load(Ordering::SeqCst);
        drop(prep_unwarmed);
        let freed_unwarmed = before_unwarmed - LIVE.load(Ordering::SeqCst);
        let before_warm = LIVE.load(Ordering::SeqCst);
        drop(prep_warm);
        let freed_warm = before_warm - LIVE.load(Ordering::SeqCst);
        let retained = freed_warm - freed_unwarmed;
        assert_eq!(
            retained, json_len,
            "{label}: retained heap bytes must match exact serialized length without spare capacity"
        );
    }

    let lookalike_tools = vec![json!({
        "type": "function",
        "function": {
            "name": "probe",
            "description": "lit <|open|> <|end_of_msg|> \u{FDD0}m\u{FDD1}",
            "parameters": {"type": "object"}
        }
    })];
    let want_out = tok
        .apply_chat_template_with_encoding(
            &msgs,
            ChatTemplateParams {
                add_generation_prompt: true,
                tools: Some(&lookalike_tools),
                ..Default::default()
            },
            None,
        )
        .expect("uncached lookalike");
    let want_ids = resolve_prompt_ids(&tok, want_out);
    let prep_la = PreparedTools::new(lookalike_tools);
    for pass in ["cold", "warm"] {
        let got_out = tok
            .apply_chat_template_with_encoding(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(prep_la.tools()),
                    prepared_tools: Some(&prep_la),
                    ..Default::default()
                },
                None,
            )
            .expect("prepared lookalike");
        assert!(
            matches!(got_out.encoding, PromptEncoding::Deferred(_)),
            "{pass} Deferred"
        );
        let got_ids = resolve_prompt_ids(&tok, got_out);
        assert_eq!(got_ids, want_ids, "lookalike token IDs {pass}");
        assert_eq!(
            got_ids.iter().filter(|&&id| id == 259).count(),
            4,
            "lookalike <|end_of_msg|> forged control token {pass}"
        );
        assert_eq!(
            got_ids.iter().filter(|&&id| id == 256).count(),
            6,
            "lookalike <|open|> forged control token {pass}"
        );
    }
}
