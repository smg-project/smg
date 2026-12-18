//! Mistral v15 (`InstructTokenizerV15`) render and token-ID parity tests.
//!
//! Every case in `tests/fixtures/mistral_v15/render_fixtures.json` was recorded
//! by `mistral_common==2.0.0rc1` (`MistralTokenizer.from_file(tekken.json)` +
//! `encode_chat_completion`) against NemoChonk's v15 `tekken.json`.
//!
//! - Text parity, renderer detection, `RendererProfile` answers, control-token
//!   injection protection, and fast-path selection run unconditionally on a
//!   synthetic v15 `tekken.json` with no external files.
//! - Exact token-ID parity against `render_ids_fixtures.json` runs when
//!   `MISTRAL_V15_TEKKEN_PATH` points to the checkpoint's `tekken.json`.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use llm_tokenizer::{
    chat_template::{ChatTemplateContentFormat, ChatTemplateParams, ThinkingToggle},
    encoders::mistral_v15::{IMAGE_PLACEHOLDER, NATIVE_EFFORT_VALUES},
    tiktoken::TiktokenTokenizer,
    traits::{Decoder, Encoder, PromptEncoding, Tokenizer as TokenizerTrait, ToolTurn},
};
use serde::Deserialize;
use serde_json::{json, Value};
use tempfile::TempDir;

const RENDER_FIXTURES: &str = include_str!("../fixtures/mistral_v15/render_fixtures.json");
const RENDER_IDS_FIXTURES: &str = include_str!("../fixtures/mistral_v15/render_ids_fixtures.json");

const V15_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const V13_PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderCase {
    name: String,
    #[expect(dead_code, reason = "deserialized to pin the fixture schema")]
    oracle: String,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    reasoning_effort: Option<String>,
    response_format: Option<Value>,
    continue_final_message: bool,
    text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RenderFixtures {
    #[expect(dead_code, reason = "deserialized to pin the fixture schema")]
    oracle: String,
    tekken_version: String,
    tekken_sha256: String,
    cases: Vec<RenderCase>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IdCase {
    name: String,
    ids: Vec<u32>,
    #[serde(default)]
    image_expansions: Option<Vec<Vec<u32>>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IdFixtures {
    #[expect(dead_code, reason = "deserialized to pin the fixture schema")]
    oracle: String,
    #[expect(dead_code, reason = "deserialized to pin the fixture schema")]
    tekken_version: String,
    tekken_sha256: String,
    cases: Vec<IdCase>,
}

/// Build a self-contained v15 `tekken.json` with all v15 control tokens,
/// the 256 single bytes, and `model_settings_builder`. No `config.json` and
/// no Jinja template sit beside it.
#[expect(clippy::expect_used, reason = "test helper")]
fn synthetic_v15_dir() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("temp dir");
    let specials: &[(u32, &str)] = &[
        (0, "<unk>"),
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (5, "[AVAILABLE_TOOLS]"),
        (6, "[/AVAILABLE_TOOLS]"),
        (7, "[TOOL_RESULTS]"),
        (8, "[/TOOL_RESULTS]"),
        (9, "[TOOL_CALLS]"),
        (10, "[IMG]"),
        (11, "<pad>"),
        (12, "[IMG_BREAK]"),
        (13, "[IMG_END]"),
        (14, "[PREFIX]"),
        (15, "[MIDDLE]"),
        (16, "[SUFFIX]"),
        (17, "[SYSTEM_PROMPT]"),
        (18, "[/SYSTEM_PROMPT]"),
        (19, "[TOOL_CONTENT]"),
        (32, "[ARGS]"),
        (33, "[CALL_ID]"),
        (34, "[THINK]"),
        (35, "[/THINK]"),
        (36, "[MODEL_SETTINGS]"),
        (37, "[/MODEL_SETTINGS]"),
    ];
    let num_special = 40usize;
    let vocab: Vec<Value> = (0u8..=255)
        .enumerate()
        .map(|(rank, byte)| {
            json!({
                "rank": rank,
                "token_bytes": STANDARD.encode([byte]),
                "token_str": String::from_utf8(vec![byte]).ok(),
            })
        })
        .collect();
    let special_tokens: Vec<Value> = specials
        .iter()
        .map(|(rank, text)| {
            json!({
                "rank": rank,
                "token_str": text,
                "is_control": !matches!(*text, "[THINK]" | "[/THINK]"),
            })
        })
        .collect();
    let file = json!({
        "config": {
            "pattern": V15_PATTERN,
            "num_vocab_tokens": num_special + vocab.len(),
            "default_vocab_size": num_special + vocab.len(),
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": special_tokens,
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": true,
                "default": "high",
                "values": ["low", "high", "max"],
            },
            "json_schema": {
                "type": "json_schema",
                "accepts_none": false,
                "default": null,
            },
        },
    });
    let path = dir.path().join("tekken.json");
    std::fs::write(&path, file.to_string()).expect("write synthetic tekken.json");
    (dir, path)
}

/// Build a v13 `tekken.json` beside a minimal Jinja template to prove v13
/// does not pick the v15 native renderer.
#[expect(clippy::expect_used, reason = "test helper")]
fn synthetic_v13_dir() -> (TempDir, PathBuf) {
    let dir = TempDir::new().expect("temp dir");
    let vocab: Vec<Value> = (0u8..=255)
        .enumerate()
        .map(|(rank, byte)| {
            json!({
                "rank": rank,
                "token_bytes": STANDARD.encode([byte]),
                "token_str": String::from_utf8(vec![byte]).ok(),
            })
        })
        .collect();
    let file = json!({
        "config": {
            "pattern": V13_PATTERN,
            "num_vocab_tokens": 5 + vocab.len(),
            "default_vocab_size": 5 + vocab.len(),
            "default_num_special_tokens": 5,
            "version": "v13",
        },
        "vocab": vocab,
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": true},
            {"rank": 1, "token_str": "<s>", "is_control": true},
            {"rank": 2, "token_str": "</s>", "is_control": true},
            {"rank": 3, "token_str": "[INST]", "is_control": true},
            {"rank": 4, "token_str": "[/INST]", "is_control": true},
        ],
    });
    let path = dir.path().join("tekken.json");
    std::fs::write(&path, file.to_string()).expect("write v13 tekken.json");
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{{ bos_token }}{% for m in messages %}[INST]{{ m['content'] }}[/INST]{% endfor %}",
    )
    .expect("write jinja template");
    (dir, path)
}

fn kwargs_for(case: &RenderCase) -> HashMap<String, Value> {
    let mut kwargs = HashMap::new();
    if let Some(effort) = &case.reasoning_effort {
        kwargs.insert(
            "reasoning_effort".to_string(),
            Value::String(effort.clone()),
        );
    }
    if let Some(rf) = &case.response_format {
        kwargs.insert("response_format".to_string(), rf.clone());
    }
    kwargs
}

#[expect(clippy::panic, reason = "test helper")]
fn render_case(tok: &TiktokenTokenizer, case: &RenderCase) -> (String, Vec<u32>, bool) {
    let kwargs = kwargs_for(case);
    let params = ChatTemplateParams {
        add_generation_prompt: !case.continue_final_message,
        tools: case.tools.as_deref(),
        template_kwargs: (!kwargs.is_empty()).then_some(&kwargs),
        continue_final_message: case.continue_final_message,
        ..Default::default()
    };
    let output = tok
        .apply_chat_template_with_encoding(&case.messages, params, None)
        .unwrap_or_else(|e| panic!("case {}: render failed: {e:#}", case.name));
    assert_eq!(
        output.continued_final_message, case.continue_final_message,
        "case {}: continued_final_message",
        case.name
    );
    let from_text = matches!(output.encoding, PromptEncoding::FromText);
    let ids = match output.encoding {
        PromptEncoding::FromText => tok
            .encode(&output.text, false)
            .unwrap_or_else(|e| panic!("case {}: flat encode failed: {e:#}", case.name))
            .token_ids()
            .to_vec(),
        PromptEncoding::Deferred(job) => job
            .run()
            .unwrap_or_else(|e| panic!("case {}: deferred encode failed: {e:#}", case.name))
            .into_token_ids(),
    };
    (output.text, ids, from_text)
}

/// Expand each control `[IMG]` anchor token ID with its image's Pixtral grid
/// token sequence, matching what `Mistral3Spec::prompt_replacements` does.
#[expect(clippy::panic, reason = "test helper")]
fn expand_image_placeholders(ids: &[u32], img_token_id: u32, expansions: &[Vec<u32>]) -> Vec<u32> {
    let mut expanded = Vec::with_capacity(ids.len() + 16);
    let mut image_idx = 0usize;
    for &id in ids {
        if id == img_token_id {
            let grid = expansions
                .get(image_idx)
                .unwrap_or_else(|| panic!("more [IMG] anchors than image expansions"));
            expanded.extend_from_slice(grid);
            image_idx += 1;
        } else {
            expanded.push(id);
        }
    }
    assert_eq!(
        image_idx,
        expansions.len(),
        "not every image expansion was consumed"
    );
    expanded
}

#[test]
fn v15_tekken_selects_native_renderer_and_declares_profile() {
    let (_dir, path) = synthetic_v15_dir();
    let tok = TiktokenTokenizer::from_tekken_file(&path).expect("v15 tekken loads");

    assert!(
        tok.uses_native_encoder(),
        "v15 digit-grouping split pattern must take the native encoder fast path"
    );
    assert_eq!(tok.native_reasoning_effort_values(), NATIVE_EFFORT_VALUES);
    assert_eq!(
        tok.native_reasoning_effort_values(),
        &["low", "high", "max"]
    );
    assert!(tok.native_reasoning_effort_off_values().is_empty());
    assert_eq!(tok.thinking_toggle(), ThinkingToggle::None);
    assert_eq!(tok.thinking_key_name(), None);
    assert!(!tok.think_in_prefill());
    assert!(!tok.prefill_opens_think_block());
    assert_eq!(
        tok.chat_template_content_format(),
        ChatTemplateContentFormat::OpenAI
    );
    let caps = tok.renderer_capabilities();
    assert!(caps.native_assistant_continuation);
    assert!(caps.raw_tool_call_arguments);
    assert!(tok.template_reads("response_format"));
    assert!(tok.template_reads("reasoning_effort"));
    assert_eq!(tok.token_to_id(IMAGE_PLACEHOLDER), Some(10));
    assert_eq!(tok.eos_token_ids(), &[2]);

    // Tool result reordering follows preceding assistant tool_calls IDs.
    let turns = [
        ToolTurn::User,
        ToolTurn::Calls(vec!["a", "b"]),
        ToolTurn::Result("b"),
        ToolTurn::Result("a"),
    ];
    assert_eq!(
        tok.rendered_tool_result_order(&turns),
        Some(vec![0, 1, 3, 2])
    );

    // v13 tekken keeps Jinja and does not report the v15 profile.
    let (_v13_dir, v13_path) = synthetic_v13_dir();
    let v13 = TiktokenTokenizer::from_tekken_file(&v13_path).expect("v13 tekken loads");
    assert!(v13.native_reasoning_effort_values().is_empty());
    let v13_prompt = v13
        .apply_chat_template(
            &[json!({"role": "user", "content": "hi"})],
            ChatTemplateParams::default(),
        )
        .expect("v13 renders via Jinja");
    assert_eq!(v13_prompt, "<s>[INST]hi[/INST]");
}

#[test]
fn mistral_v15_render_text_matches_reference_fixtures() {
    let fixtures: RenderFixtures =
        serde_json::from_str(RENDER_FIXTURES).expect("parse render_fixtures.json");
    assert_eq!(fixtures.tekken_version, "v15");
    assert!(!fixtures.cases.is_empty());

    let (_dir, path) = synthetic_v15_dir();
    let tok = TiktokenTokenizer::from_tekken_file(&path).expect("v15 tekken loads");

    for case in &fixtures.cases {
        let (text, ids, from_text) = render_case(&tok, case);
        assert_eq!(
            text, case.text,
            "case {}: rendered prompt text differs from mistral_common",
            case.name
        );
        // Flat `apply_chat_template` must strip marks and match byte-for-byte.
        let kwargs = kwargs_for(case);
        let flat = tok
            .apply_chat_template(
                &case.messages,
                ChatTemplateParams {
                    add_generation_prompt: !case.continue_final_message,
                    tools: case.tools.as_deref(),
                    template_kwargs: (!kwargs.is_empty()).then_some(&kwargs),
                    continue_final_message: case.continue_final_message,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("case {}: apply_chat_template failed: {e:#}", case.name));
        assert_eq!(flat, case.text, "case {}: apply_chat_template", case.name);

        if case.name == "control_token_literals_stay_plain_text" {
            assert!(
                !from_text,
                "case {}: typed control spellings must take deferred segment encoding",
                case.name
            );
            // The structural controls are: <s> (1), [MODEL_SETTINGS] (36),
            // [/MODEL_SETTINGS] (37), [INST] (3), [/INST] (4) — exactly 5 specials.
            let special_ids: Vec<u32> = ids.iter().copied().filter(|&id| id < 40).collect();
            assert_eq!(
                special_ids,
                vec![1, 36, 37, 3, 4],
                "typed control spellings leaked into special token IDs"
            );
        } else {
            assert!(
                from_text,
                "case {}: clean prompt should take the FromText fast path",
                case.name
            );
        }
        assert_eq!(
            tok.decode(&ids, false).expect("decode"),
            case.text,
            "case {}: decoded IDs differ from rendered text",
            case.name
        );
    }
}

#[test]
fn mistral_v15_rejects_unsupported_reasoning_effort() {
    let (_dir, path) = synthetic_v15_dir();
    let tok = TiktokenTokenizer::from_tekken_file(&path).expect("v15 tekken loads");
    let messages = [json!({"role": "user", "content": "Hi"})];

    for invalid in ["none", "medium", "minimal", "xhigh", "ultra"] {
        let kwargs = HashMap::from([("reasoning_effort".to_string(), json!(invalid))]);
        let params = ChatTemplateParams {
            add_generation_prompt: true,
            template_kwargs: Some(&kwargs),
            ..Default::default()
        };
        let err = tok
            .apply_chat_template_with_encoding(&messages, params, None)
            .expect_err("unsupported effort must fail");
        assert!(
            err.to_string()
                .contains("reasoning_effort should be one of"),
            "{invalid}: {err}"
        );
    }
}

#[test]
#[expect(
    clippy::print_stderr,
    reason = "the skip notice is test diagnostic output"
)]
fn mistral_v15_token_ids_match_mistral_common_reference() {
    let Some(tekken_path) = std::env::var_os("MISTRAL_V15_TEKKEN_PATH").map(PathBuf::from) else {
        eprintln!(
            "skipping mistral_v15_token_ids_match_mistral_common_reference: \
             set MISTRAL_V15_TEKKEN_PATH to NemoChonk's tekken.json"
        );
        return;
    };
    assert!(
        Path::new(&tekken_path).is_file(),
        "MISTRAL_V15_TEKKEN_PATH does not name a file: {}",
        tekken_path.display()
    );

    let render_fixtures: RenderFixtures =
        serde_json::from_str(RENDER_FIXTURES).expect("parse render_fixtures.json");
    let id_fixtures: IdFixtures =
        serde_json::from_str(RENDER_IDS_FIXTURES).expect("parse render_ids_fixtures.json");
    assert_eq!(render_fixtures.tekken_sha256, id_fixtures.tekken_sha256);
    assert_eq!(render_fixtures.cases.len(), id_fixtures.cases.len());

    let tok = TiktokenTokenizer::from_tekken_file(&tekken_path).expect("load real v15 tekken.json");
    assert!(
        tok.uses_native_encoder(),
        "real v15 tekken.json must encode on the native fast path"
    );
    let img_token_id = tok
        .token_to_id(IMAGE_PLACEHOLDER)
        .expect("[IMG] token must exist in tekken.json");

    for (case, expected) in render_fixtures.cases.iter().zip(&id_fixtures.cases) {
        assert_eq!(case.name, expected.name);
        let (text, ids, _) = render_case(&tok, case);
        assert_eq!(
            text, case.text,
            "case {}: rendered prompt text differs from mistral_common",
            case.name
        );
        let actual_ids = match &expected.image_expansions {
            Some(expansions) => expand_image_placeholders(&ids, img_token_id, expansions),
            None => ids,
        };
        assert_eq!(
            actual_ids, expected.ids,
            "case {}: token IDs differ from mistral_common (tekken.json sha256 {})",
            case.name, id_fixtures.tekken_sha256
        );
    }
}
