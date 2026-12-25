//! Official GLM historical tool-call argument fallback tests.

use std::{path::Path, sync::Arc};

use llm_tokenizer::traits::ToolCallArgumentsPolicies;
use serde_json::json;

use super::*;

const MINIMAL_TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#;

const TOJSON_TEMPLATE: &str = "{% for m in messages %}{% for tc in m.tool_calls | default([]) %}\
        tool={{ tc.function.name }};args={{ tc.function.arguments | tojson }};\
        {% endfor %}{% endfor %}";

fn glm53_fixture(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../crates/tokenizer/tests/fixtures/glm53")
        .join(name);
    std::fs::read_to_string(path).unwrap()
}

/// Load a minimal checkpoint from a standalone template or named templates.
fn load_checkpoint(
    config: Value,
    file: &str,
    contents: &str,
) -> llm_tokenizer::HuggingFaceTokenizer {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, MINIMAL_TOKENIZER_JSON).unwrap();
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    std::fs::write(dir.path().join(file), contents).unwrap();
    llm_tokenizer::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap()
}

/// Exercise both direct rendering and capability forwarding through the cache.
fn maybe_cached(
    tokenizer: llm_tokenizer::HuggingFaceTokenizer,
    cached: bool,
) -> Arc<dyn Tokenizer> {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    if cached {
        Arc::new(llm_tokenizer::CachedTokenizer::new(
            tokenizer,
            llm_tokenizer::CacheConfig::default(),
        ))
    } else {
        tokenizer
    }
}

fn tool_arguments_request(model: &str, arguments: Option<Value>) -> ChatCompletionRequest {
    let mut function = json!({"name": "weather_lookup"});
    if let Some(arguments) = arguments {
        function["arguments"] = arguments;
    }
    serde_json::from_value(json!({
        "model": model,
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "call_weather", "type": "function",
                "function": function}]},
            {"role": "tool", "tool_call_id": "call_weather", "content": "晴朗"}
        ]
    }))
    .unwrap()
}

/// Render the history through the gateway's normal template preparation.
fn render_history(request: &ChatCompletionRequest, tokenizer: &dyn Tokenizer) -> String {
    process_chat_messages_with_placeholders(
        request,
        tokenizer,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .unwrap()
    .0
    .text
}

#[test]
fn historical_tool_arguments_follow_official_glm_renderer_through_cached_tokenizers() {
    let text_template = glm53_fixture("chat_template.jinja");
    let flash_template = glm53_fixture("chat_template_flash.jinja");

    for cached in [false, true] {
        for (glm, config, template) in [
            (
                false,
                json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "_name_or_path": "glm-5.3"}),
                text_template.as_str(),
            ),
            (
                true,
                json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
                text_template.as_str(),
            ),
            (
                true,
                json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"]}),
                flash_template.as_str(),
            ),
        ] {
            let tokenizer = maybe_cached(
                load_checkpoint(config.clone(), "chat_template.jinja", template),
                cached,
            );
            let model = if glm { "arbitrary-alias" } else { "glm-5.3" };
            for (arguments, glm_fragment, generic_fragment) in [
                (None, "", ""),
                (Some(Value::Null), "", ""),
                (Some(json!("")), "", ""),
                (Some(json!("   ")), "", ""),
                (Some(json!("\t\n")), "", ""),
                (
                    Some(json!("not-json")),
                    "<arg_key>arguments</arg_key><arg_value>not-json</arg_value>",
                    "",
                ),
                (
                    Some(json!("[]")),
                    "<arg_key>arguments</arg_key><arg_value>[]</arg_value>",
                    "",
                ),
                (
                    Some(json!("null")),
                    "<arg_key>arguments</arg_key><arg_value>null</arg_value>",
                    "",
                ),
                (
                    Some(json!("42")),
                    "<arg_key>arguments</arg_key><arg_value>42</arg_value>",
                    "",
                ),
                (
                    Some(json!("{\"city\":\"北京\"}")),
                    "<arg_key>city</arg_key><arg_value>北京</arg_value>",
                    "<arg_key>city</arg_key><arg_value>北京</arg_value>",
                ),
                (
                    Some(json!(" \t\n{\"city\":\"北京\"}\r")),
                    "<arg_key>city</arg_key><arg_value>北京</arg_value>",
                    "<arg_key>city</arg_key><arg_value>北京</arg_value>",
                ),
                (
                    Some(json!(" {broken")),
                    "<arg_key>arguments</arg_key><arg_value> {broken</arg_value>",
                    "",
                ),
                (
                    Some(json!("\u{c}{}")),
                    "<arg_key>arguments</arg_key><arg_value>\u{c}{}</arg_value>",
                    "",
                ),
                (Some(json!("{}")), "", ""),
                (
                    Some(json!("{} trailing")),
                    "<arg_key>arguments</arg_key><arg_value>{} trailing</arg_value>",
                    "",
                ),
            ] {
                let request = tool_arguments_request(model, arguments.clone());
                let original = serde_json::to_value(&request).unwrap();
                let rendered = render_history(&request, tokenizer.as_ref());
                let expected = format!(
                    "<tool_call>weather_lookup{}</tool_call>",
                    if glm { glm_fragment } else { generic_fragment }
                );
                assert!(
                    rendered.contains(&expected),
                    "rendered tool arguments should follow official GLM renderer (glm={glm}, cached={cached}, config={config}, arguments={arguments:?}), expected {expected:?} in:\n{rendered}"
                );
                assert_eq!(
                    serde_json::to_value(&request).unwrap(),
                    original,
                    "rendering must not mutate the original request (glm={glm}, cached={cached}, arguments={arguments:?})"
                );
            }
        }
    }
}

#[test]
fn argument_policies_normalize_non_object_and_blank_values() {
    for arguments in [
        None,
        Some(json!(null)),
        Some(json!("")),
        Some(json!("   ")),
        Some(json!("\t\n")),
        Some(json!([])),
        Some(json!(42)),
        Some(json!(true)),
        Some(json!({"x": 1})),
    ] {
        let mut function = json!({"name": "lookup"});
        if let Some(arguments) = &arguments {
            function["arguments"] = arguments.clone();
        }
        let original = vec![json!({"role": "assistant", "tool_calls": [{"function": function}]})];

        let mut glm = original.clone();
        process_tool_call_arguments(&mut glm, ToolCallArgumentsPolicy::GlmObjectFallback);
        let expected_glm = match &arguments {
            None | Some(Value::Null) => json!({}),
            Some(Value::String(text)) if text.trim().is_empty() => json!({}),
            Some(object @ Value::Object(_)) => object.clone(),
            Some(other) => json!({"arguments": other}),
        };
        assert_eq!(
            glm[0]["tool_calls"][0]["function"]["arguments"], expected_glm,
            "GlmObjectFallback should normalize missing/null/blank to {{}} and wrap other non-objects for {arguments:?}"
        );

        let mut generic = original;
        process_tool_call_arguments(&mut generic, ToolCallArgumentsPolicy::StrictJson);
        let expected_generic = arguments
            .as_ref()
            .filter(|value| value.is_object())
            .cloned()
            .unwrap_or_else(|| json!({}));
        assert_eq!(
            generic[0]["tool_calls"][0]["function"]["arguments"], expected_generic,
            "StrictJson should keep objects and normalize non-objects/missing to {{}} for {arguments:?}"
        );
    }
}

#[test]
fn swapping_glm_template_to_tojson_drops_back_to_strict_json() {
    let text_template = glm53_fixture("chat_template.jinja");
    let mut tokenizer = load_checkpoint(
        json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
        "chat_template.jinja",
        &text_template,
    );
    assert_eq!(
        tokenizer
            .renderer_capabilities()
            .tool_call_arguments_policies,
        ToolCallArgumentsPolicies::uniform(ToolCallArgumentsPolicy::GlmObjectFallback)
    );

    tokenizer
        .set_chat_template(TOJSON_TEMPLATE.to_string())
        .unwrap();
    assert_eq!(
        tokenizer
            .renderer_capabilities()
            .tool_call_arguments_policies,
        ToolCallArgumentsPolicies::uniform(ToolCallArgumentsPolicy::StrictJson)
    );

    let request = tool_arguments_request("arbitrary-alias", Some(json!("not-json")));
    let rendered = render_history(&request, &tokenizer);
    assert_eq!(rendered, "tool=weather_lookup;args={};");

    tokenizer
        .set_chat_template(format!("{text_template}{{# custom #}}"))
        .unwrap();
    assert_eq!(
        tokenizer
            .renderer_capabilities()
            .tool_call_arguments_policies,
        ToolCallArgumentsPolicies::uniform(ToolCallArgumentsPolicy::StrictJson)
    );
    let rendered = render_history(&request, &tokenizer);
    assert!(
        rendered.contains("<tool_call>weather_lookup</tool_call>"),
        "modified GLM template should render an empty argument object, got {rendered}"
    );
}

/// A reserved kwarg may send rendering through Jinja. The request field
/// still controls whether the official template appends a generation header.
fn assert_slot_render(
    request: &mut ChatCompletionRequest,
    tokenizer: &dyn Tokenizer,
    expected: ToolCallArgumentsPolicy,
) {
    use ToolCallArgumentsPolicy::{GlmObjectFallback, StrictJson};

    for (prompt, kwarg, expect_header) in [
        (None, None, true),
        (None, Some(false), true),
        (Some(false), None, false),
        (Some(false), Some(true), false),
    ] {
        request.add_generation_prompt = prompt;
        request.chat_template_kwargs =
            kwarg.map(|value| HashMap::from([("add_generation_prompt".into(), json!(value))]));
        let rendered = render_history(request, tokenizer);
        match expected {
            StrictJson => assert_eq!(rendered, "tool=weather_lookup;args={};"),
            GlmObjectFallback => {
                assert!(
                    rendered.contains(
                        "<tool_call>weather_lookup<arg_key>arguments</arg_key><arg_value>[]</arg_value></tool_call>"
                    ),
                    "official template should preserve [] with tools={:?}, got {rendered}",
                    request.tools
                );
                assert_eq!(
                    rendered.ends_with("<|assistant|><think>"),
                    expect_header,
                    "unexpected generation header with prompt={prompt:?}, kwarg={kwarg:?}, got {rendered}"
                );
            }
        }
    }
}

/// Only the selected official template should receive wrapped arguments,
/// regardless of whether the request asks for a generation prompt.
#[test]
fn historical_arguments_follow_the_selected_glm_template_slot() {
    use ToolCallArgumentsPolicy::{GlmObjectFallback, StrictJson};

    let text_template = glm53_fixture("chat_template.jinja");
    let flash_template = glm53_fixture("chat_template_flash.jinja");
    let one_tool = json!([{
        "type": "function",
        "function": {
            "name": "weather_lookup",
            "description": "Look up weather.",
            "parameters": {"type": "object", "properties": {}}
        }
    }]);

    for (config, official) in [
        (
            json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
            text_template.as_str(),
        ),
        (
            json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"]}),
            flash_template.as_str(),
        ),
    ] {
        for (default, tool_use, without_tools, with_tools) in [
            (
                Some(TOJSON_TEMPLATE),
                official,
                StrictJson,
                GlmObjectFallback,
            ),
            (None, official, StrictJson, GlmObjectFallback),
            // Matching slots take the native path unless a reserved kwarg selects Jinja.
            (
                Some(official),
                official,
                GlmObjectFallback,
                GlmObjectFallback,
            ),
            (
                Some(official),
                TOJSON_TEMPLATE,
                GlmObjectFallback,
                StrictJson,
            ),
        ] {
            let mut templates = Vec::new();
            if let Some(source) = default {
                templates.push(json!({"name": "default", "template": source}));
            }
            templates.push(json!({"name": "tool_use", "template": tool_use}));
            let contents = json!({"chat_template": templates}).to_string();
            for cached in [false, true] {
                let tokenizer = maybe_cached(
                    load_checkpoint(config.clone(), "tokenizer_config.json", &contents),
                    cached,
                );
                assert_eq!(
                    tokenizer
                        .renderer_capabilities()
                        .tool_call_arguments_policies,
                    ToolCallArgumentsPolicies {
                        without_tools,
                        with_tools
                    },
                    "wrong slot policies for {config}, cached={cached}"
                );

                let mut request = tool_arguments_request("arbitrary-alias", Some(json!("[]")));
                for (tools, expected) in [
                    (None, without_tools),
                    (Some(json!([])), with_tools),
                    (Some(one_tool.clone()), with_tools),
                ] {
                    if tools.is_none() && default.is_none() {
                        continue;
                    }
                    request.tools = tools.map(|value| serde_json::from_value(value).unwrap());
                    assert_slot_render(&mut request, tokenizer.as_ref(), expected);
                }
            }
        }
    }
}

const RAW: &str = "{% for m in messages %}{% for c in m.tool_calls or [] %}\
                   {{ 'args=' + c.function.arguments }}{% endfor %}{% endfor %}";

/// Bind a pair without a standalone template that could mask the named slots.
fn named_pair(default: &str, tool_use: &str) -> Arc<dyn Tokenizer> {
    let templates = json!({
        "bos_token": "<s>",
        "chat_template": [
            {"name": "default", "template": default},
            {"name": "tool_use", "template": tool_use},
        ]
    });
    maybe_cached(
        load_checkpoint(
            json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
            "tokenizer_config.json",
            &templates.to_string(),
        ),
        true,
    )
}

/// A raw `tool_use` template cannot opt an official default out of object handling.
#[test]
fn official_default_wraps_history_beside_a_raw_tool_use_template() {
    let tokenizer = named_pair(&glm53_fixture("chat_template.jinja"), RAW);
    let mut request = tool_arguments_request("arbitrary-alias", Some(json!("not-json")));
    let rendered = render_history(&request, tokenizer.as_ref());
    assert!(
        rendered.contains("<arg_key>arguments</arg_key><arg_value>not-json</arg_value>"),
        "expected wrapped arguments in the official template, got {rendered}"
    );
    request.tools = Some(Arc::from([]));
    assert_eq!(
        render_history(&request, tokenizer.as_ref()),
        "args=not-json"
    );
}

/// A non-generating render of the default alone would select raw arguments.
#[test]
fn generation_keeps_parsed_arguments_for_a_custom_default() {
    let default =
        format!("{{% if add_generation_prompt %}}{TOJSON_TEMPLATE}{{% else %}}{RAW}{{% endif %}}");
    let tokenizer = named_pair(&default, &glm53_fixture("chat_template.jinja"));
    let request = tool_arguments_request("arbitrary-alias", Some(json!("{}")));
    assert_eq!(
        render_history(&request, tokenizer.as_ref()),
        "tool=weather_lookup;args={};"
    );
}

/// The default needs the checkpoint's BOS token before it can concatenate text.
#[test]
fn a_custom_default_requiring_bos_keeps_raw_arguments() {
    let needs_bos = "{% if bos_token is not defined %}{{ raise_exception('no bos_token') }}{% endif %}{{ bos_token }}";
    let tokenizer = named_pair(&format!("{needs_bos}{RAW}"), RAW);
    let request = tool_arguments_request("arbitrary-alias", Some(json!("not-json")));
    assert_eq!(
        render_history(&request, tokenizer.as_ref()),
        "<s>args=not-json"
    );
}

#[test]
fn glm_fallback_warns_only_when_wrapping_non_object_or_malformed_arguments() {
    use crate::observability::logging::test_support::every_line;

    let logs = every_line();

    for silent in [
        json!(""),
        json!("   "),
        json!("\t\n"),
        json!("{}"),
        json!({"x": 1}),
        Value::Null,
    ] {
        let mut messages = vec![json!({
            "role": "assistant",
            "tool_calls": [{"function": {"name": "lookup", "arguments": silent}}]
        })];
        process_tool_call_arguments(&mut messages, ToolCallArgumentsPolicy::GlmObjectFallback);
    }
    logs.assert(|lines| {
        if lines.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "blank, null, and object arguments must not warn: {lines:?}"
            ))
        }
    });

    for (seen, (raw, expected_substrings)) in [
        (
            json!(" {broken"),
            &["WARN", "not valid JSON; wrapped under arguments key"][..],
        ),
        (
            json!("\n{broken"),
            &[
                "WARN",
                "not valid JSON; wrapped under arguments key",
                "line 2",
            ][..],
        ),
        (
            json!("[]"),
            &["WARN", "not a JSON object; wrapped under arguments key"][..],
        ),
        (
            json!([1, 2]),
            &["WARN", "not a JSON object; wrapped under arguments key"][..],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut messages = vec![json!({
            "role": "assistant",
            "tool_calls": [{"function": {"name": "lookup", "arguments": raw}}]
        })];
        process_tool_call_arguments(&mut messages, ToolCallArgumentsPolicy::GlmObjectFallback);
        logs.assert(|lines| {
            if lines.len() != seen + 1 {
                return Err(format!(
                    "expected {} warnings for {raw:?}, got {lines:?}",
                    seen + 1
                ));
            }
            for expected_substring in expected_substrings {
                if !lines[seen].contains(expected_substring) {
                    return Err(format!(
                        "expected warning containing {expected_substring:?}, got {:?}",
                        lines[seen]
                    ));
                }
            }
            Ok(())
        });
    }
}
