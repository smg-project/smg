//! Single-family allocation pins for DeepSeek V4.1 direct control-span rendering.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

mod common;

use std::{collections::HashMap, sync::Arc};

use common::counting_alloc::{calls, Counting};
use llm_tokenizer::{
    chat_template::ChatTemplateParams, encoders::deepseek_v41, traits::Tokenizer,
    HuggingFaceTokenizer,
};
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
        // The headers beyond a user turn's own: the closing one after a final assistant
        // message, and the one an assistant message writes at the start or after another.
        let opening_msgs: Vec<_> = cont_msgs.iter().rev().cloned().collect();
        let mut repeated_msgs = cont_msgs.clone();
        repeated_msgs.push(cont_msgs[1].clone());
        for (shape, messages, headers) in [
            ("closed", &cont_msgs, 2),
            ("opening", &opening_msgs, 2),
            ("repeated", &repeated_msgs, 3),
        ] {
            for thinking in [false, true] {
                let headed = || ChatTemplateParams {
                    add_generation_prompt: true,
                    thinking: Some(thinking),
                    ..ChatTemplateParams::default()
                };
                let _ = tok
                    .apply_chat_template_with_encoding(messages, headed(), None)
                    .expect("warm headed");
                let (out, headed_calls) = allocations_during(|| {
                    tok.apply_chat_template_with_encoding(messages, headed(), None)
                        .expect("headed")
                });
                assert!(out.generation_prompt);
                assert_eq!(
                    out.text.matches("<\u{ff5c}Assistant\u{ff5c}>").count(),
                    headers
                );
                assert_eq!(
                    headed_calls, 2,
                    "V4.1 {shape} assistant message, thinking {thinking}: allocated {headed_calls} \
                     (expected 2)"
                );
            }
        }

        let thinking_default = || ChatTemplateParams {
            add_generation_prompt: true,
            thinking: Some(true),
            ..ChatTemplateParams::default()
        };
        let _ = tok
            .apply_chat_template_with_encoding(&msgs, thinking_default(), None)
            .expect("warm thinking default");
        let (th_out, th_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&msgs, thinking_default(), None)
                .expect("thinking default")
        });
        assert!(th_out.text.contains("Reasoning Effort: 75 "));
        assert_eq!(
            th_calls, 2,
            "1-turn V4.1 thinking default allocated {th_calls} (expected 2 without effort String)"
        );

        let mut low_kwargs = HashMap::new();
        low_kwargs.insert("reasoning_effort".to_string(), json!("low"));
        let thinking_low = || ChatTemplateParams {
            add_generation_prompt: true,
            thinking: Some(true),
            template_kwargs: Some(&low_kwargs),
            ..ChatTemplateParams::default()
        };
        let (low_out, low_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&msgs, thinking_low(), None)
                .expect("thinking low")
        });
        assert!(low_out.text.contains("Reasoning Effort: 50 "));
        assert_eq!(
            low_calls, 2,
            "1-turn V4.1 thinking low allocated {low_calls} (expected 2)"
        );

        for effort in [
            deepseek_v41::ReasoningEffort::High,
            deepseek_v41::ReasoningEffort::Budget(42),
            deepseek_v41::ReasoningEffort::Budget(255),
        ] {
            let ep = deepseek_v41::EncodeParams {
                reasoning_effort: Some(effort),
                ..Default::default()
            };
            let _ = deepseek_v41::encode_messages(&msgs, deepseek_v41::ThinkingMode::Thinking, &ep)
                .expect("warm thinking encode_messages");
            let (out, enc_calls) = allocations_during(|| {
                deepseek_v41::encode_messages(&msgs, deepseek_v41::ThinkingMode::Thinking, &ep)
                    .expect("thinking encode_messages")
            });
            assert!(out.contains("Reasoning Effort: "));
            assert_eq!(
                enc_calls, 6,
                "thinking encode_messages effort={effort:?} allocated {enc_calls} (expected 6)"
            );
        }

        let make_array_conv = |turns: usize| -> Vec<serde_json::Value> {
            let mut v = Vec::with_capacity(turns);
            for i in 0..turns {
                let role = if i % 2 == 0 { "user" } else { "assistant" };
                v.push(json!({
                    "role": role,
                    "content": [{"type": "text", "text": format!("turn-{i}-payload")}]
                }));
            }
            v
        };
        let warm_arr = make_array_conv(20);
        let _ = tok
            .apply_chat_template_with_encoding_owned(warm_arr, thinking_default(), None)
            .expect("warm 20-turn text array");
        let owned_arr = make_array_conv(20);
        let (arr_out, arr_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding_owned(owned_arr, thinking_default(), None)
                .expect("owned 20-turn text array")
        });
        assert!(arr_out.text.contains("turn-19-payload"));
        assert_eq!(
            arr_calls, 2,
            "owned 20-turn V4.1 thinking text-array render allocated {arr_calls} (expected 2)"
        );
    })
    .join()
    .expect("v41 pin thread");
}

#[test]
fn deepseek_v41_image_fallback_clones_json_schema_once() {
    use serde_json::{Map, Value};

    let (_dir, tok) = load_v41_tokenizer();
    std::thread::spawn(move || {
        let make_kwargs = |n_props: usize| {
            let mut props = Map::new();
            for i in 0..n_props {
                props.insert(
                    format!("field_{i:02}"),
                    json!({ "type": "string", "description": format!("desc-{i:02}") }),
                );
            }
            let mut m = HashMap::new();
            m.insert(
                "response_format".to_string(),
                json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": "resp",
                        "schema": { "type": "object", "properties": Value::Object(props) }
                    }
                }),
            );
            m
        };
        let kwargs = make_kwargs(40);
        let img_msgs = vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "https://example.invalid/i.png"}}
            ]
        })];
        let text_msgs = vec![json!({
            "role": "user",
            "content": [{"type": "text", "text": "describe"}]
        })];
        let mk = || ChatTemplateParams {
            add_generation_prompt: true,
            thinking: Some(false),
            template_kwargs: Some(&kwargs),
            ..ChatTemplateParams::default()
        };
        let mk_no_rf = || ChatTemplateParams {
            add_generation_prompt: true,
            thinking: Some(false),
            ..ChatTemplateParams::default()
        };
        let schema = &kwargs["response_format"]["json_schema"]["schema"];
        let (_, schema_clone_calls) = allocations_during(|| schema.clone());
        let _ = tok
            .apply_chat_template_with_encoding(&img_msgs, mk(), None)
            .expect("warm img");
        let _ = tok
            .apply_chat_template_with_encoding(&text_msgs, mk(), None)
            .expect("warm text");
        let (_, no_rf_img_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&img_msgs, mk_no_rf(), None)
                .expect("img without response_format")
        });
        let (_, no_rf_text_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&text_msgs, mk_no_rf(), None)
                .expect("text without response_format")
        });
        let (img_out, img_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&img_msgs, mk(), None)
                .expect("img json_schema")
        });
        let (text_out, text_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&text_msgs, mk(), None)
                .expect("text json_schema")
        });
        assert!(img_out.text.contains("field_39") && text_out.text.contains("field_39"));
        const FORMAT_SLACK: usize = 60;
        let text_ceiling = no_rf_text_calls + schema_clone_calls + FORMAT_SLACK;
        let img_ceiling = no_rf_img_calls + schema_clone_calls + FORMAT_SLACK;
        assert!(
            text_calls <= text_ceiling && img_calls <= img_ceiling,
            "40-property json_schema must be cloned at most once per request \
             (direct={text_calls} <= {text_ceiling}, img={img_calls} <= {img_ceiling}; \
              no_rf=({no_rf_text_calls},{no_rf_img_calls}), clone={schema_clone_calls})"
        );
        assert!(
            img_calls <= text_calls + FORMAT_SLACK,
            "image fallback cloned 40-property json_schema twice ({img_calls} vs direct {text_calls})"
        );
    })
    .join()
    .expect("v41 json_schema fallback pin thread");
}

#[test]
fn deepseek_v41_marked_road_tool_calls_reuse_scratch() {
    let (_dir, tok) = load_v41_tokenizer();
    std::thread::spawn(move || {
        let plain_msgs = vec![
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "a"}),
        ];
        let tc_msgs = vec![
            json!({"role": "user", "content": "q"}),
            json!({
                "role": "assistant",
                "content": "a",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": {"query": "hello", "limit": 5}}
                }]
            }),
        ];
        let p = deepseek_v41::EncodeParams::default();
        let _ = deepseek_v41::encode_messages(&tc_msgs, deepseek_v41::ThinkingMode::Chat, &p)
            .expect("warm tc");
        let (_, plain_calls) = allocations_during(|| {
            deepseek_v41::encode_messages(&plain_msgs, deepseek_v41::ThinkingMode::Chat, &p)
                .expect("plain")
        });
        let (tc_out, tc_calls) = allocations_during(|| {
            deepseek_v41::encode_messages(&tc_msgs, deepseek_v41::ThinkingMode::Chat, &p)
                .expect("tc")
        });
        assert!(tc_out.contains("name=\"search\"") && tc_out.contains("name=\"query\""));
        let img_tc = vec![
            json!({
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/i.png"}}]
            }),
            json!({
                "role": "assistant",
                "content": "a",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f1", "arguments": {"a": "x".repeat(512)}}},
                    {"id": "c2", "type": "function", "function": {"name": "f2", "arguments": {"b": "y".repeat(512)}}}
                ]
            }),
        ];
        let img_big_tc = vec![
            json!({
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/i.png"}}]
            }),
            json!({
                "role": "assistant",
                "content": "a",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f1", "arguments": {"a": "x".repeat(8_192)}}},
                    {"id": "c2", "type": "function", "function": {"name": "f2", "arguments": {"b": "y".repeat(8_192)}}}
                ]
            }),
        ];
        let chat = || ChatTemplateParams {
            add_generation_prompt: false,
            thinking: Some(false),
            ..ChatTemplateParams::default()
        };
        let _ = tok
            .apply_chat_template_with_encoding(&img_big_tc, chat(), None)
            .expect("warm big img tc");
        let (_, small_img_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&img_tc, chat(), None)
                .expect("small img tc")
        });
        let (big_img_out, big_img_calls) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&img_big_tc, chat(), None)
                .expect("big img tc")
        });
        assert!(big_img_out.text.len() > 16_000);
        assert_eq!(plain_calls, 5, "warm plain encode_messages allocs");
        assert_eq!(
            tc_calls, 26,
            "warm encode_messages with tool_calls must write into marked_buf()"
        );
        assert_eq!(
            small_img_calls, 123,
            "warm image fallback with tool_calls must write into marked_buf()"
        );
        assert_eq!(
            big_img_calls, small_img_calls,
            "16 KB vs 1 KB marked fallback tool_calls must add no nested scratch growths"
        );
    })
    .join()
    .expect("v41 marked tool_calls scratch pin thread");
}
