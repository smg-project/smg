//! Pins Kimi K3 warm and cold `PreparedTools` native-text allocations and look-alike token IDs.

#![expect(clippy::expect_used, reason = "test fixtures and assertions")]

mod common;

use common::{
    counting_alloc::{bytes, calls, Counting},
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
        (64, 64, 13),
        "warm Kimi K3 render must skip tool sorting and serialization (uncached={uncached_calls}A/{uncached_bytes}B cold={cold_calls}A/{cold_bytes}B warm={warm_calls}A/{warm_bytes}B)"
    );
    assert_eq!(
        (uncached_bytes, cold_bytes, warm_bytes),
        (18_761, 18_761, 11_593),
        "warm Kimi K3 render byte counts drifted"
    );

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
