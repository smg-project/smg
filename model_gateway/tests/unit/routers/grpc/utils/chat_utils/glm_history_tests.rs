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

// A real HF tokenizer + Jinja template that reads tool names and argument items.
// The non-mapping branch also makes the original array/scalar behavior observable.
fn tool_arguments_tokenizer(config: Value, cached: bool) -> Arc<dyn Tokenizer> {
    let template = concat!(
        "{% for message in messages %}{% for call in message.tool_calls | default([]) %}",
        "tool={{ call.function.name }};",
        "{% if call.function.arguments is mapping %}",
        "{% for key, value in call.function.arguments.items() %}",
        "{{ key }}={{ value | tojson }};{% endfor %}",
        "{% else %}raw={{ call.function.arguments | tojson }};{% endif %}",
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
                ("", "arguments=\"\";", ""),
                ("   ", "arguments=\"   \";", ""),
                ("\t\n", r#"arguments="\t\n";"#, ""),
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
fn argument_policies_normalize_missing_and_null_and_preserve_other_non_strings() {
    for arguments in [
        None,
        Some(json!(null)),
        Some(json!([])),
        Some(json!(42)),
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
            Some(other) => other.clone(),
        };
        assert_eq!(
            glm[0]["tool_calls"][0]["function"]["arguments"], expected_glm,
            "GlmObjectFallback should normalize missing/null to {{}} and preserve other non-strings for {arguments:?}"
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
                "spaces",
                Some(json!("   ")),
                "<tool_call>weather_lookup<arg_key>arguments</arg_key><arg_value>   </arg_value></tool_call>",
            ),
            (
                "whitespace",
                Some(json!("\t\n")),
                "<tool_call>weather_lookup<arg_key>arguments</arg_key><arg_value>\t\n</arg_value></tool_call>",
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
