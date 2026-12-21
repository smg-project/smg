//! Single-family allocation pins for DeepSeek V4.1 direct control-span rendering.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

mod common;

use std::sync::Arc;

use common::counting_alloc::{calls, Counting};
use llm_tokenizer::{chat_template::ChatTemplateParams, traits::Tokenizer, HuggingFaceTokenizer};
use serde_json::json;

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = calls();
    let out = work();
    (out, calls() - before)
}

fn load_v41_tokenizer() -> (tempfile::TempDir, Arc<HuggingFaceTokenizer>) {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["DeepseekV41ForCausalLM"]}"#,
    )
    .expect("write config.json");
    let specials = [
        "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
        "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
        "<\u{ff5c}User\u{ff5c}>",
        "<\u{ff5c}Assistant\u{ff5c}>",
        "<\u{ff5c}System\u{ff5c}>",
        "<think>",
        "</think>",
    ];
    let hf_raw = common::byte_level_bpe(&common::FEW_MERGES, &specials);
    let tok_path = dir.path().join("tokenizer.json");
    hf_raw.save(&tok_path, false).expect("save tokenizer.json");
    let tok = Arc::new(
        HuggingFaceTokenizer::from_file(tok_path.to_str().expect("utf8 path"))
            .expect("load deepseek v4.1 tokenizer"),
    );
    (dir, tok)
}

#[test]
fn deepseek_v41_chat_direct_spans_and_prefix_take_two_allocations() {
    let (_dir, tok) = load_v41_tokenizer();
    std::thread::spawn(move || {
        let msgs = vec![json!({ "role": "user", "content": "Hello" })];
        let chat = || ChatTemplateParams {
            add_generation_prompt: true,
            thinking: Some(false),
            ..ChatTemplateParams::default()
        };
        let _ = tok
            .apply_chat_template_with_encoding(&msgs, chat(), None)
            .expect("warm chat");
        let (base, base_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&msgs, chat(), None)
                .expect("base chat")
        });
        let p64 = "p".repeat(64);
        let (cont, cont_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&msgs, chat(), Some(&p64))
                .expect("prefix chat")
        });
        assert_eq!(cont.text, format!("{}{p64}", base.text));
        assert_eq!(
            base_calls, 2,
            "1-turn V4.1 chat direct-span render allocated {base_calls} (expected SpanPrompt text + controls)"
        );
        assert_eq!(
            cont_calls, 2,
            "1-turn V4.1 chat continuation with 64-byte prefix allocated {cont_calls} vs 2"
        );

        let cont_msgs = vec![
            json!({ "role": "user", "content": "u".repeat(4_096) }),
            json!({ "role": "assistant", "content": "a".repeat(4_096) }),
        ];
        let cont_params = || ChatTemplateParams {
            add_generation_prompt: false,
            continue_final_message: true,
            thinking: Some(false),
            ..ChatTemplateParams::default()
        };
        let _ = tok
            .apply_chat_template_with_encoding(&cont_msgs, cont_params(), None)
            .expect("warm wo_eos");
        let (wo_out, wo_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&cont_msgs, cont_params(), None)
                .expect("borrowed wo_eos")
        });
        assert!(wo_out.continued_final_message);
        assert!(!wo_out.generation_prompt);
        assert_eq!(
            wo_calls, 2,
            "borrowed V4.1 wo_eos continuation allocated {wo_calls} (expected 2 without cloning messages)"
        );
    })
    .join()
    .expect("v41 pin thread");
}
