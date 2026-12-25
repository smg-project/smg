//! Metadata-based GLM historical tool-call argument fallback tests.

use std::{path::Path, sync::Arc};

use serde_json::json;

use super::*;

fn build_tokenizer(config: Value, template: &str, cached: bool) -> Arc<dyn Tokenizer> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#).unwrap();
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    std::fs::write(dir.path().join("chat_template.jinja"), template).unwrap();
    let tokenizer = llm_tokenizer::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap();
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

// A real HF tokenizer + Jinja template that iterates `arguments.items()`,
// requiring mapping arguments just like GLM templates.
fn tool_arguments_tokenizer(config: Value, cached: bool) -> Arc<dyn Tokenizer> {
    let template = concat!(
        "{% for message in messages %}{% for call in message.tool_calls | default([]) %}",
        "tool={{ call.function.name }};",
        "{% for key, value in call.function.arguments.items() %}",
        "{{ key }}={{ value | tojson }};{% endfor %}",
        "{% endfor %}{% endfor %}",
    );
    build_tokenizer(config, template, cached)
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

// Model metadata, including through CachedTokenizer, decides the argument policy.
// Use aliases that contradict that metadata; generic JSON parsing is covered by
// chat_utils/tests.rs.
#[test]
fn historical_tool_arguments_follow_metadata_through_cached_tokenizers() {
    for cached in [false, true] {
        for (glm, config) in [
            (
                false,
                json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "_name_or_path": "glm-5.3"}),
            ),
            (
                true,
                json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
            ),
            (
                true,
                json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"]}),
            ),
        ] {
            let tokenizer = tool_arguments_tokenizer(config.clone(), cached);
            let model = if glm { "arbitrary-alias" } else { "glm-5.3" };
            for (raw, glm_expected, generic_expected) in [
                ("", "", ""),
                ("   ", "", ""),
                ("\t\n", "", ""),
                ("not-json", "arguments=\"not-json\";", ""),
                ("[]", "arguments=\"[]\";", ""),
                ("null", "arguments=\"null\";", ""),
                ("42", "arguments=\"42\";", ""),
                ("{\"city\":\"北京\"}", "city=\"北京\";", "city=\"北京\";"),
                (
                    " \t\n{\"city\":\"北京\"}\r",
                    "city=\"北京\";",
                    "city=\"北京\";",
                ),
                (" {broken", "arguments=\" {broken\";", ""),
                ("\u{c}{}", r#"arguments="\f{}";"#, ""),
                ("{}", "", ""),
                ("{} trailing", "arguments=\"{} trailing\";", ""),
            ] {
                let request = tool_arguments_request(model, Some(json!(raw)));
                let original = serde_json::to_value(&request).unwrap();
                let result = process_chat_messages_with_placeholders(
                    &request,
                    tokenizer.as_ref(),
                    None,
                    MediaPartOrder::MediaFirst,
                    ProviderProfile::for_model(&request.model),
                );
                let expected = if glm { glm_expected } else { generic_expected };
                assert_eq!(
                    result.unwrap().0.text,
                    format!("tool=weather_lookup;{expected}"),
                    "rendered tool arguments should follow checkpoint metadata (glm={glm}, cached={cached}, config={config}, raw={raw:?})"
                );
                assert_eq!(
                    serde_json::to_value(&request).unwrap(),
                    original,
                    "rendering must not mutate the original request (glm={glm}, cached={cached}, raw={raw:?})"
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
    let fixture_dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/tokenizer/tests/fixtures/glm53");
    let text_template = std::fs::read_to_string(fixture_dir.join("chat_template.jinja")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}).to_string(),
    )
    .unwrap();
    std::fs::write(dir.path().join("chat_template.jinja"), text_template).unwrap();

    let mut tokenizer =
        llm_tokenizer::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap();
    assert_eq!(
        tokenizer
            .renderer_capabilities()
            .tool_call_arguments_policies,
        llm_tokenizer::traits::ToolCallArgumentsPolicies::uniform(
            ToolCallArgumentsPolicy::GlmObjectFallback
        )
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
        llm_tokenizer::traits::ToolCallArgumentsPolicies::uniform(
            ToolCallArgumentsPolicy::StrictJson
        )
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
}

#[test]
fn named_default_and_tool_use_templates_select_policy_per_request_tools() {
    const TOJSON_TEMPLATE: &str =
        "{% for m in messages %}{% for tc in m.tool_calls | default([]) %}\
        tool={{ tc.function.name }};args={{ tc.function.arguments | tojson }};\
        {% endfor %}{% endfor %}";
    const ITEMS_TEMPLATE: &str =
        "{% for m in messages %}{% for tc in m.tool_calls | default([]) %}\
        tool={{ tc.function.name }};\
        {% for k, v in tc.function.arguments.items() %}{{ k }}={{ v | tojson }};{% endfor %}\
        {% endfor %}{% endfor %}";

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({
            "chat_template": [
                {"name": "default", "template": TOJSON_TEMPLATE},
                {"name": "tool_use", "template": ITEMS_TEMPLATE}
            ]
        })
        .to_string(),
    )
    .unwrap();

    let tokenizer = llm_tokenizer::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap();
    assert_eq!(
        tokenizer
            .renderer_capabilities()
            .tool_call_arguments_policies,
        llm_tokenizer::traits::ToolCallArgumentsPolicies::new(
            [ToolCallArgumentsPolicy::StrictJson; 2],
            [ToolCallArgumentsPolicy::GlmObjectFallback; 2],
            [ToolCallArgumentsPolicy::GlmObjectFallback; 2],
        )
    );

    let without_tools = tool_arguments_request("arbitrary-alias", Some(json!("not-json")));
    let rendered_without = process_chat_messages_with_placeholders(
        &without_tools,
        &tokenizer,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&without_tools.model),
    )
    .unwrap()
    .0
    .text;
    assert_eq!(rendered_without, "tool=weather_lookup;args={};");

    for tools in [
        json!([]),
        json!([{
            "type": "function",
            "function": {
                "name": "weather_lookup",
                "description": "Look up weather.",
                "parameters": {"type": "object", "properties": {}}
            }
        }]),
    ] {
        let with_tools: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "arbitrary-alias",
            "tools": tools,
            "messages": [
                {"role": "assistant", "tool_calls": [{"id": "call_weather", "type": "function",
                    "function": {"name": "weather_lookup", "arguments": "not-json"}}]},
                {"role": "tool", "tool_call_id": "call_weather", "content": "晴朗"}
            ]
        }))
        .unwrap();
        let rendered_with = process_chat_messages_with_placeholders(
            &with_tools,
            &tokenizer,
            None,
            MediaPartOrder::MediaFirst,
            ProviderProfile::for_model(&with_tools.model),
        )
        .unwrap()
        .0
        .text;
        assert_eq!(rendered_with, "tool=weather_lookup;arguments=\"not-json\";");
    }
}

#[test]
fn generation_prompt_gated_object_template_selects_policy_per_generation_mode() {
    let template = concat!(
        "{% for message in messages %}",
        "{% for call in message.tool_calls | default([]) %}",
        "tool={{ call.function.name }};",
        "{% if add_generation_prompt %}",
        "{% for key, value in call.function.arguments.items() %}",
        "{{ key }}={{ value | tojson }};{% endfor %}",
        "{% else %}args={{ call.function.arguments | tojson }};{% endif %}",
        "{% endfor %}",
        "{% if message.role == 'assistant' and message.content %}{{ message.content }}{% endif %}",
        "{% endfor %}",
    );
    let tokenizer = build_tokenizer(
        json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
        template,
        false,
    );
    assert_eq!(
        tokenizer
            .renderer_capabilities()
            .tool_call_arguments_policies,
        llm_tokenizer::traits::ToolCallArgumentsPolicies::new(
            [
                ToolCallArgumentsPolicy::StrictJson,
                ToolCallArgumentsPolicy::GlmObjectFallback,
            ],
            [
                ToolCallArgumentsPolicy::StrictJson,
                ToolCallArgumentsPolicy::GlmObjectFallback,
            ],
            [
                ToolCallArgumentsPolicy::StrictJson,
                ToolCallArgumentsPolicy::GlmObjectFallback,
            ],
        )
    );

    let default_gen = tool_arguments_request("arbitrary-alias", Some(json!("not-json")));
    let rendered_default = process_chat_messages_with_placeholders(
        &default_gen,
        tokenizer.as_ref(),
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&default_gen.model),
    )
    .unwrap()
    .0
    .text;
    assert_eq!(
        rendered_default,
        "tool=weather_lookup;arguments=\"not-json\";"
    );

    let no_gen: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "arbitrary-alias",
        "add_generation_prompt": false,
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "call_weather", "type": "function",
                "function": {"name": "weather_lookup", "arguments": "not-json"}}]},
            {"role": "tool", "tool_call_id": "call_weather", "content": "晴朗"}
        ]
    }))
    .unwrap();
    let rendered_no_gen = process_chat_messages_with_placeholders(
        &no_gen,
        tokenizer.as_ref(),
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&no_gen.model),
    )
    .unwrap()
    .0
    .text;
    assert_eq!(rendered_no_gen, "tool=weather_lookup;args={};");

    let continued: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "arbitrary-alias",
        "continue_final_message": true,
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "call_weather", "type": "function",
                "function": {"name": "weather_lookup", "arguments": "not-json"}}]},
            {"role": "tool", "tool_call_id": "call_weather", "content": "晴朗"},
            {"role": "assistant", "content": "partial"}
        ]
    }))
    .unwrap();
    let rendered_continued = process_chat_messages_with_placeholders(
        &continued,
        tokenizer.as_ref(),
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&continued.model),
    )
    .unwrap()
    .0
    .text;
    assert_eq!(rendered_continued, "tool=weather_lookup;args={};partial");
}

#[test]
fn tools_truthiness_and_system_required_tool_use_select_matching_policy() {
    let tools_gated = concat!(
        "{% for message in messages %}{% for call in message.tool_calls | default([]) %}",
        "tool={{ call.function.name }};",
        "{% if tools %}",
        "{% for key, value in call.function.arguments.items() %}",
        "{{ key }}={{ value | tojson }};{% endfor %}",
        "{% else %}args={{ call.function.arguments | tojson }};{% endif %}",
        "{% endfor %}{% endfor %}",
    );
    let gated_tokenizer = build_tokenizer(
        json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
        tools_gated,
        false,
    );
    let one_tool = json!([{
        "type": "function",
        "function": {
            "name": "weather_lookup",
            "description": "Look up weather.",
            "parameters": {"type": "object", "properties": {}}
        }
    }]);
    for (tools, expected) in [
        (None, "tool=weather_lookup;args={};"),
        (Some(json!([])), "tool=weather_lookup;args={};"),
        (
            Some(one_tool.clone()),
            "tool=weather_lookup;arguments=\"not-json\";",
        ),
    ] {
        let mut payload = json!({
            "model": "arbitrary-alias",
            "messages": [
                {"role": "assistant", "tool_calls": [{"id": "call_weather", "type": "function",
                    "function": {"name": "weather_lookup", "arguments": "not-json"}}]},
                {"role": "tool", "tool_call_id": "call_weather", "content": "晴朗"}
            ]
        });
        if let Some(tools) = tools {
            payload["tools"] = tools;
        }
        let request: ChatCompletionRequest = serde_json::from_value(payload).unwrap();
        let rendered = process_chat_messages_with_placeholders(
            &request,
            gated_tokenizer.as_ref(),
            None,
            MediaPartOrder::MediaFirst,
            ProviderProfile::for_model(&request.model),
        )
        .unwrap()
        .0
        .text;
        assert_eq!(rendered, expected);
    }

    const TOJSON_TEMPLATE: &str =
        "{% for m in messages %}{% for tc in m.tool_calls | default([]) %}\
        tool={{ tc.function.name }};args={{ tc.function.arguments | tojson }};\
        {% endfor %}{% endfor %}";
    const SYSTEM_ITEMS_TEMPLATE: &str =
        "{% if messages[0].role != 'system' %}{{ raise_exception('system required') }}{% endif %}\
        {% for m in messages %}{% for tc in m.tool_calls | default([]) %}\
        tool={{ tc.function.name }};\
        {% for k, v in tc.function.arguments.items() %}{{ k }}={{ v | tojson }};{% endfor %}\
        {% endfor %}{% endfor %}";

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({
            "chat_template": [
                {"name": "default", "template": TOJSON_TEMPLATE},
                {"name": "tool_use", "template": SYSTEM_ITEMS_TEMPLATE}
            ]
        })
        .to_string(),
    )
    .unwrap();

    let system_tokenizer =
        llm_tokenizer::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap();
    assert_eq!(
        system_tokenizer
            .renderer_capabilities()
            .tool_call_arguments_policies,
        llm_tokenizer::traits::ToolCallArgumentsPolicies::new(
            [ToolCallArgumentsPolicy::StrictJson; 2],
            [ToolCallArgumentsPolicy::GlmObjectFallback; 2],
            [ToolCallArgumentsPolicy::GlmObjectFallback; 2],
        )
    );

    let system_with_tools: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "arbitrary-alias",
        "tools": one_tool,
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Check weather."},
            {"role": "assistant", "tool_calls": [{"id": "call_weather", "type": "function",
                "function": {"name": "weather_lookup", "arguments": "not-json"}}]},
            {"role": "tool", "tool_call_id": "call_weather", "content": "晴朗"}
        ]
    }))
    .unwrap();
    let rendered = process_chat_messages_with_placeholders(
        &system_with_tools,
        &system_tokenizer,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&system_with_tools.model),
    )
    .unwrap()
    .0
    .text;
    assert_eq!(rendered, "tool=weather_lookup;arguments=\"not-json\";");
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

#[test]
fn real_glm53_templates_render_omitted_null_and_non_object_historical_tool_arguments() {
    let fixture_dir =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../crates/tokenizer/tests/fixtures/glm53");
    let text_template = std::fs::read_to_string(fixture_dir.join("chat_template.jinja")).unwrap();
    let flash_template =
        std::fs::read_to_string(fixture_dir.join("chat_template_flash.jinja")).unwrap();
    // Adding a trailing Jinja comment forces the MiniJinja renderer instead of the native glm53
    // renderer, so both rendering paths are verified against the real checkpoint templates.
    let jinja_text = format!("{text_template}{{# jinja-fallback #}}");
    let jinja_flash = format!("{flash_template}{{# jinja-fallback #}}");

    let configs = [
        (
            "native-text",
            json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
            text_template.as_str(),
        ),
        (
            "jinja-text",
            json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
            jinja_text.as_str(),
        ),
        (
            "native-flash",
            json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"]}),
            flash_template.as_str(),
        ),
        (
            "jinja-flash",
            json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"]}),
            jinja_flash.as_str(),
        ),
    ];

    for (label, config, template) in configs {
        let tokenizer = build_tokenizer(config, template, false);
        for (case, arguments, expected_fragment) in [
            ("omitted", None, "<tool_call>weather_lookup</tool_call>"),
            (
                "null",
                Some(Value::Null),
                "<tool_call>weather_lookup</tool_call>",
            ),
            (
                "empty",
                Some(json!("")),
                "<tool_call>weather_lookup</tool_call>",
            ),
            (
                "spaces",
                Some(json!("   ")),
                "<tool_call>weather_lookup</tool_call>",
            ),
            (
                "whitespace",
                Some(json!("\t\n")),
                "<tool_call>weather_lookup</tool_call>",
            ),
            (
                "raw-text",
                Some(json!("not-json")),
                "<tool_call>weather_lookup<arg_key>arguments</arg_key><arg_value>not-json</arg_value></tool_call>",
            ),
            (
                "json-array",
                Some(json!("[]")),
                "<tool_call>weather_lookup<arg_key>arguments</arg_key><arg_value>[]</arg_value></tool_call>",
            ),
            (
                "json-object",
                Some(json!("{\"city\":\"北京\"}")),
                "<tool_call>weather_lookup<arg_key>city</arg_key><arg_value>北京</arg_value></tool_call>",
            ),
        ] {
            let request = tool_arguments_request("arbitrary-alias", arguments);
            let rendered = process_chat_messages_with_placeholders(
                &request,
                tokenizer.as_ref(),
                None,
                MediaPartOrder::MediaFirst,
                ProviderProfile::for_model(&request.model),
            )
            .unwrap_or_else(|err| {
                panic!("{label} should render historical tool call ({case}): {err}")
            })
            .0
            .text;
            assert!(
                rendered.contains(expected_fragment),
                "{label} ({case}) rendered prompt should contain {expected_fragment:?}, got:\n{rendered}"
            );
        }
    }
}
