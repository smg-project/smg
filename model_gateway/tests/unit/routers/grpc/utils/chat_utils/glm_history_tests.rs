//! Official GLM historical tool-call argument fallback tests.

use std::{path::Path, sync::Arc};

use llm_tokenizer::traits::ToolCallArgumentsPolicies;
use serde_json::json;

use super::*;

const MINIMAL_TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#;

fn glm53_fixture(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../crates/tokenizer/tests/fixtures/glm53")
        .join(name);
    std::fs::read_to_string(path).unwrap()
}

fn build_hf_tokenizer(config: Value, template: &str) -> llm_tokenizer::HuggingFaceTokenizer {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, MINIMAL_TOKENIZER_JSON).unwrap();
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    std::fs::write(dir.path().join("chat_template.jinja"), template).unwrap();
    llm_tokenizer::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap()
}

fn build_hf_tokenizer_with_config(
    config: Value,
    tokenizer_config: Value,
) -> llm_tokenizer::HuggingFaceTokenizer {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, MINIMAL_TOKENIZER_JSON).unwrap();
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        tokenizer_config.to_string(),
    )
    .unwrap();
    llm_tokenizer::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap()
}

fn build_tokenizer(config: Value, template: &str, cached: bool) -> Arc<dyn Tokenizer> {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(build_hf_tokenizer(config, template));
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
            let tokenizer = build_tokenizer(config.clone(), template, cached);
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
                let rendered = process_chat_messages_with_placeholders(
                    &request,
                    tokenizer.as_ref(),
                    None,
                    MediaPartOrder::MediaFirst,
                    ProviderProfile::for_model(&request.model),
                )
                .unwrap()
                .0
                .text;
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
    let mut tokenizer = build_hf_tokenizer(
        json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
        &text_template,
    );
    assert_eq!(
        tokenizer
            .renderer_capabilities()
            .tool_call_arguments_policies,
        ToolCallArgumentsPolicies::uniform(ToolCallArgumentsPolicy::GlmObjectFallback)
    );

    tokenizer
        .set_chat_template(
            "{% for m in messages %}{% for tc in m.tool_calls | default([]) %}\
             tool={{ tc.function.name }};args={{ tc.function.arguments | tojson }};\
             {% endfor %}{% endfor %}"
                .to_string(),
        )
        .unwrap();
    assert_eq!(
        tokenizer
            .renderer_capabilities()
            .tool_call_arguments_policies,
        ToolCallArgumentsPolicies::uniform(ToolCallArgumentsPolicy::StrictJson)
    );

    let request = tool_arguments_request("arbitrary-alias", Some(json!("not-json")));
    let rendered = process_chat_messages_with_placeholders(
        &request,
        &tokenizer,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .unwrap()
    .0
    .text;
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
}

#[test]
fn tool_use_only_glm_template_applies_fallback_only_when_tools_declared() {
    const PLAIN_DEFAULT: &str = "{% for m in messages %}{% for tc in m.tool_calls | default([]) %}\
        tool={{ tc.function.name }};args={{ tc.function.arguments | tojson }};\
        {% endfor %}{% endfor %}";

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

    let make_request = |tools: Option<Value>| -> ChatCompletionRequest {
        let mut body = json!({
            "model": "arbitrary-alias",
            "messages": [
                {"role": "assistant", "tool_calls": [{
                    "id": "call_weather",
                    "type": "function",
                    "function": {"name": "weather_lookup", "arguments": "[]"}
                }]},
                {"role": "tool", "tool_call_id": "call_weather", "content": "晴朗"}
            ]
        });
        if let Some(tools) = tools {
            body["tools"] = tools;
        }
        serde_json::from_value(body).unwrap()
    };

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
        for (has_default, templates) in [
            (
                true,
                json!([
                    {"name": "default", "template": PLAIN_DEFAULT},
                    {"name": "tool_use", "template": official},
                ]),
            ),
            (false, json!([{"name": "tool_use", "template": official}])),
        ] {
            for cached in [false, true] {
                let hf: Arc<dyn Tokenizer> = Arc::new(build_hf_tokenizer_with_config(
                    config.clone(),
                    json!({"chat_template": templates}),
                ));
                let tokenizer: Arc<dyn Tokenizer> = if cached {
                    Arc::new(llm_tokenizer::CachedTokenizer::new(
                        hf,
                        llm_tokenizer::CacheConfig::default(),
                    ))
                } else {
                    hf
                };
                assert_eq!(
                    tokenizer.renderer_capabilities().tool_call_arguments_policies,
                    ToolCallArgumentsPolicies {
                        without_tools: ToolCallArgumentsPolicy::StrictJson,
                        with_tools: ToolCallArgumentsPolicy::GlmObjectFallback,
                    },
                    "tool_use-only official GLM template should split policies (has_default={has_default}, cached={cached}, config={config})"
                );

                if has_default {
                    let without_tools = make_request(None);
                    let rendered = process_chat_messages_with_placeholders(
                        &without_tools,
                        tokenizer.as_ref(),
                        None,
                        MediaPartOrder::MediaFirst,
                        ProviderProfile::for_model(&without_tools.model),
                    )
                    .unwrap()
                    .0
                    .text;
                    assert_eq!(
                        rendered, "tool=weather_lookup;args={};",
                        "request without tools must render plain default with StrictJson (cached={cached}, config={config})"
                    );
                }

                for tools in [json!([]), one_tool.clone()] {
                    let with_tools = make_request(Some(tools.clone()));
                    let rendered = process_chat_messages_with_placeholders(
                        &with_tools,
                        tokenizer.as_ref(),
                        None,
                        MediaPartOrder::MediaFirst,
                        ProviderProfile::for_model(&with_tools.model),
                    )
                    .unwrap()
                    .0
                    .text;
                    assert!(
                        rendered.contains(
                            "<tool_call>weather_lookup<arg_key>arguments</arg_key><arg_value>[]</arg_value></tool_call>"
                        ),
                        "request with tools must render official GLM tool_use with GlmObjectFallback (has_default={has_default}, cached={cached}, tools={tools}, config={config}), got:\n{rendered}"
                    );
                }
            }
        }
    }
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
