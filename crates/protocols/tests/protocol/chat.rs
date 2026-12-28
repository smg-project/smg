use openai_protocol::{
    chat::{ChatCompletionRequest, ChatMessage},
    common::{FunctionCallResponse, ToolCall},
    profile::ProviderProfile,
    validated::Normalizable,
};
use serde_json::{json, Value};
use validator::Validate;

#[test]
fn empty_user_content_is_valid() {
    for content in [json!(""), json!([])] {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": content}]
        }))
        .unwrap();

        request.validate().unwrap();
        assert_eq!(
            serde_json::to_value(&request).unwrap()["messages"][0]["content"],
            content
        );
    }
}

#[test]
fn empty_messages_are_invalid() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": []
    }))
    .unwrap();

    let errors = request.validate().unwrap_err();
    assert_eq!(errors.field_errors()["messages"][0].code, "empty_array");
}

#[test]
fn bounds_crossed_are_named_as_the_public_api_names_them() {
    let base = json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]});
    for (field, value, code, excerpt) in [
        (
            "top_p",
            json!(1.5),
            "decimal_above_max_value",
            "Expected a value <= 1.0, but got 1.5",
        ),
        (
            "top_p",
            json!(0.0),
            "decimal_below_min_value",
            "Expected a value > 0.0, but got 0",
        ),
        (
            "stop",
            json!(["a", "b", "c", "d", "e"]),
            "array_above_max_length",
            "Expected an array with maximum length 4, but got an array with length 5",
        ),
        (
            "stop",
            json!(["a", "s".repeat(1025)]),
            "stop_sequence_too_long",
            "each stop sequence must be at most 1024 bytes, but one is 1025 bytes",
        ),
        (
            "stop",
            json!("s".repeat(1025)),
            "stop_sequence_too_long",
            "each stop sequence must be at most 1024 bytes, but one is 1025 bytes",
        ),
        (
            "messages",
            json!([]),
            "empty_array",
            "Expected an array with minimum length 1",
        ),
    ] {
        let mut body = base.clone();
        body[field] = value;
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let errors = request.validate().unwrap_err();
        let error = &errors.field_errors()[field][0];
        assert_eq!(error.code, code, "{field}");
        assert!(
            error
                .message
                .as_deref()
                .is_some_and(|m| m.contains(excerpt)),
            "{field}: {:?}",
            error.message
        );
    }
    for (field, value) in [
        ("top_p", json!(1.0)),
        ("top_p", json!(0.1)),
        ("stop", json!(["a", "b", "c", "d"])),
        ("stop", json!(["s".repeat(1024)])),
    ] {
        let mut body = base.clone();
        body[field] = value;
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        assert!(request.validate().is_ok(), "{field} within its bound");
    }
}

fn assistant(spellings: Value) -> Value {
    let mut message = json!({"role": "assistant", "content": ""});
    if let (Value::Object(message), Value::Object(spellings)) = (&mut message, spellings) {
        message.extend(spellings);
    }
    message
}

fn request(messages: Vec<Value>) -> Result<ChatCompletionRequest, serde_json::Error> {
    serde_json::from_value(json!({"model": "test-model", "messages": messages}))
}

#[test]
fn assistant_reasoning_is_read_from_either_spelling_or_both() {
    const TEXT: &str = "I should run ls.";
    for (spellings, expected) in [
        (json!({"reasoning_content": TEXT}), Some(TEXT)),
        (json!({"reasoning": TEXT}), Some(TEXT)),
        (
            json!({"reasoning": TEXT, "reasoning_content": TEXT}),
            Some(TEXT),
        ),
        (
            json!({"reasoning": "", "reasoning_content": TEXT}),
            Some(TEXT),
        ),
        (
            json!({"reasoning": TEXT, "reasoning_content": ""}),
            Some(TEXT),
        ),
        (json!({"reasoning": null, "reasoning_content": null}), None),
        (json!({}), None),
    ] {
        let message = assistant(spellings);
        let request = request(vec![message.clone()]).unwrap();
        let ChatMessage::Assistant { reasoning, .. } = &request.messages[0] else {
            panic!("{message}: not an assistant message");
        };
        assert_eq!(reasoning.text.as_deref(), expected, "{message}");
    }
}

#[test]
fn assistant_reasoning_in_both_spellings_with_different_text_is_refused() {
    let error = request(vec![assistant(json!({
        "reasoning": "I should run ls.",
        "reasoning_content": "I should run pwd."
    }))])
    .unwrap_err()
    .to_string();
    // Opens with serde's words, so the public code is `invalid_value`.
    assert!(
        error.starts_with("invalid value: `reasoning_content` and `reasoning` disagree"),
        "{error}"
    );
}

#[test]
fn a_repeated_reasoning_key_is_refused() {
    for key in ["reasoning_content", "reasoning"] {
        let body = format!(
            r#"{{"model":"test-model","messages":[{{"role":"assistant","content":"","{key}":"a","{key}":"b"}}]}}"#
        );
        let error = serde_json::from_str::<ChatCompletionRequest>(&body)
            .unwrap_err()
            .to_string();
        assert!(
            error.starts_with(&format!("duplicate field `{key}`")),
            "{key}: {error}"
        );
    }
}

#[test]
fn assistant_reasoning_round_trips_as_reasoning_content_only() {
    let request = request(vec![
        assistant(json!({"reasoning": "I should run ls."})),
        assistant(json!({})),
    ])
    .unwrap();
    let messages = &serde_json::to_value(&request).unwrap()["messages"];
    assert_eq!(
        messages[0],
        json!({"role": "assistant", "content": "", "reasoning_content": "I should run ls."})
    );
    assert_eq!(messages[1], json!({"role": "assistant", "content": ""}));
}

#[test]
fn a_provider_extension_survives_beside_both_reasoning_spellings() {
    // The reasoning reader takes only its two keys, so the Kimi extension still reads `tools`.
    let request = request(vec![assistant(json!({
        "reasoning": "x",
        "reasoning_content": "x",
        "tools": [{"type": "function", "function": {"name": "f"}}]
    }))])
    .unwrap();
    let ChatMessage::Assistant { reasoning, ext, .. } = &request.messages[0] else {
        panic!("not an assistant message");
    };
    assert_eq!(reasoning.text.as_deref(), Some("x"));
    assert!(ext.tools.is_some(), "{:?}", ext.tools);
}

fn message_schemas<'a>(value: &'a Value, role: &str, found: &mut Vec<&'a Value>) {
    match value {
        Value::Object(object) => {
            if object
                .get("properties")
                .and_then(|p| p["role"]["const"].as_str())
                == Some(role)
            {
                found.push(value);
            }
            for child in object.values() {
                message_schemas(child, role, found);
            }
        }
        Value::Array(items) => {
            for child in items {
                message_schemas(child, role, found);
            }
        }
        _ => {}
    }
}

#[test]
fn the_schema_keeps_reasoning_content_on_the_assistant_message() {
    let schema = serde_json::to_value(schemars::schema_for!(ChatCompletionRequest)).unwrap();
    let mut assistants = Vec::new();
    message_schemas(&schema, "assistant", &mut assistants);
    assert_eq!(assistants.len(), 1, "{schema}");
    let properties = assistants[0]["properties"].as_object().unwrap();
    assert_eq!(
        properties["reasoning_content"]["type"],
        json!(["string", "null"]),
        "{properties:?}"
    );
    assert!(!properties.contains_key("reasoning"), "{properties:?}");
    assert!(!properties.contains_key("text"), "{properties:?}");
}

#[test]
fn an_assistant_turns_refusal_audio_and_function_call_are_written_back() {
    let turn = json!({
        "role": "assistant",
        "content": null,
        "refusal": "I can't help with that.",
        "audio": {"id": "audio_abc123"},
        "function_call": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
    });
    let request = request(vec![
        json!({"role": "user", "content": "What is the weather in Paris?"}),
        turn.clone(),
        json!({"role": "function", "name": "get_weather", "content": "18C"}),
    ])
    .unwrap();
    request.validate().unwrap();

    let ChatMessage::Assistant {
        refusal,
        audio,
        function_call,
        ..
    } = &request.messages[1]
    else {
        panic!("not an assistant message");
    };
    assert_eq!(refusal.as_deref(), Some("I can't help with that."));
    assert_eq!(
        audio.as_ref().map(|audio| audio.id.as_str()),
        Some("audio_abc123")
    );
    assert_eq!(
        function_call.as_ref().map(|call| call.name.as_str()),
        Some("get_weather")
    );

    let written = &serde_json::to_value(&request).unwrap()["messages"][1];
    for key in ["refusal", "audio", "function_call"] {
        assert_eq!(written[key], turn[key], "{key}");
    }
}

#[test]
fn an_audio_reference_without_its_id_or_a_function_call_without_its_name_is_refused() {
    for (turn, missing) in [
        (json!({"audio": {}}), "`id`"),
        (json!({"function_call": {"arguments": "{}"}}), "`name`"),
    ] {
        let error = request(vec![
            json!({"role": "user", "content": "hi"}),
            assistant(turn.clone()),
        ])
        .unwrap_err()
        .to_string();
        assert!(error.contains(missing), "{turn}: {error}");
    }
}

#[test]
fn an_assistant_turn_without_them_is_written_back_unchanged() {
    let request = request(vec![
        json!({"role": "user", "content": "hi"}),
        json!({"role": "assistant", "content": "Hello."}),
    ])
    .unwrap();
    assert_eq!(
        serde_json::to_value(&request).unwrap()["messages"][1],
        json!({"role": "assistant", "content": "Hello."})
    );
}

#[test]
fn the_schema_carries_the_assistant_turns_refusal_audio_and_function_call() {
    let schema = serde_json::to_value(schemars::schema_for!(ChatCompletionRequest)).unwrap();
    let mut assistants = Vec::new();
    message_schemas(&schema, "assistant", &mut assistants);
    assert_eq!(assistants.len(), 1, "{schema}");
    let properties = assistants[0]["properties"].as_object().unwrap();
    for key in ["refusal", "audio", "function_call"] {
        assert!(properties.contains_key(key), "{key}: {properties:?}");
    }
}

#[test]
fn a_json_schema_response_formats_description_is_written_back() {
    let with = json!({"type": "json_schema", "json_schema": {
        "name": "city", "description": "A city and its country.",
        "schema": {"type": "object"}, "strict": true
    }});
    let mut without = with.clone();
    without["json_schema"]
        .as_object_mut()
        .unwrap()
        .remove("description");
    for format in [with, without] {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "Name a city."}],
            "response_format": format.clone()
        }))
        .unwrap();
        request.validate().unwrap();
        assert!(!request.other.contains_key("response_format"));
        assert_eq!(
            serde_json::to_value(&request).unwrap()["response_format"],
            format
        );
    }
}

/// `normalize` migrates the deprecated fields before the profile's rewrites, so a profile rule
/// reads the tools and the choice in one spelling.
#[test]
fn deprecated_tool_fields_normalize_as_their_replacements_under_every_profile() {
    let get_time = json!({"name": "get_time", "parameters": {"type": "object", "properties": {}}});
    let tool_lists = [
        Some((
            json!([get_time]),
            json!([{"type": "function", "function": get_time}]),
        )),
        Some((json!([]), json!([]))),
        None,
    ];
    let choices = [
        Some((json!("none"), json!("none"))),
        Some((json!("auto"), json!("auto"))),
        Some((
            json!({"name": "get_time"}),
            json!({"type": "function", "function": {"name": "get_time"}}),
        )),
        None,
    ];
    let normalized = |body: &Value| {
        let mut request: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        request.normalize();
        serde_json::to_value(&request).unwrap()
    };
    for (model, profile) in [
        ("deepseek-v4-pro", ProviderProfile::DeepSeek),
        ("deepseek-v4.1-flash", ProviderProfile::DeepSeek),
        ("kimi-k3", ProviderProfile::Kimi),
        ("MiniMax-M3", ProviderProfile::Minimax),
        ("glm-5.3-flash", ProviderProfile::Zai),
        ("gpt-4o", ProviderProfile::OpenAi),
        ("Qwen/Qwen3-8B", ProviderProfile::Generic),
    ] {
        assert_eq!(
            ProviderProfile::for_model(model),
            profile,
            "{model} selects the {profile:?} profile"
        );
        for tools in &tool_lists {
            for choice in &choices {
                let mut deprecated = json!({
                    "model": model,
                    "messages": [{"role": "user", "content": "What time is it?"}]
                });
                let mut current = deprecated.clone();
                if let Some((old, new)) = tools {
                    deprecated["functions"] = old.clone();
                    current["tools"] = new.clone();
                }
                if let Some((old, new)) = choice {
                    deprecated["function_call"] = old.clone();
                    current["tool_choice"] = new.clone();
                }
                assert_eq!(
                    normalized(&deprecated),
                    normalized(&current),
                    "{deprecated} normalizes as {current}"
                );
            }
        }
    }
}

/// A function declared with both an empty name and non-object parameters is
/// refused for its empty name first; once named, the parameters rule refuses
/// the non-object schema, and an object schema passes.
#[test]
fn an_unnamed_function_is_refused_for_its_name_before_its_parameters() {
    let tool = |name: &str, parameters: Value| json!({"type": "function", "function": {"name": name, "parameters": parameters}});
    let valid_params = json!({"type": "object", "properties": {}});
    for (tools, at) in [
        (json!([tool("", json!("not-an-object"))]), 0),
        (
            json!([
                tool("f", valid_params.clone()),
                tool("", json!("not-an-object"))
            ]),
            1,
        ),
    ] {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": tools
        }))
        .unwrap();
        let errors = req.validate().unwrap_err();
        let error = &errors.field_errors()["__all__"][0];
        let field = format!("tools[{at}].function.name");
        assert_eq!(error.code, "empty_string", "{field}");
        assert_eq!(error.params["field"], field.as_str(), "{field}");
        assert_eq!(
            error.message.as_deref(),
            Some(
                format!(
                    "Invalid '{field}': empty string. Expected a string with minimum length 1, \
                     but got an empty string instead."
                )
                .as_str()
            ),
            "{field}"
        );
    }

    let named_bad_params: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [tool("f", json!("not-an-object"))]
    }))
    .unwrap();
    let errors = named_bad_params.validate().unwrap_err();
    let error = &errors.field_errors()["__all__"][0];
    assert_eq!(error.code, "invalid_type");
    assert_eq!(error.params["field"], "tools[0].function.parameters");

    let valid: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [tool("f", valid_params)]
    }))
    .unwrap();
    assert!(valid.validate().is_ok());
}

#[test]
fn tool_call_and_function_call_response_custom_deserialize_cover_all_fields_and_errors() {
    let reordered = r#"{
        "function": {"arguments": {"z": 1, "a": 2}, "name": "get_weather", "extra_fn": [1, 2]},
        "type": "function",
        "extra_tc": {"ignored": true},
        "id": "call_1"
    }"#;
    let call: ToolCall = serde_json::from_str(reordered).expect("reordered tool call parses");
    assert_eq!(call.id, "call_1");
    assert_eq!(call.tool_type, "function");
    assert_eq!(call.function.name, "get_weather");
    assert_eq!(call.function.arguments.as_deref(), Some(r#"{"z":1,"a":2}"#));

    let from_val: ToolCall =
        serde_json::from_value(serde_json::from_str::<Value>(reordered).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_string(&from_val).unwrap(),
        serde_json::to_string(&call).unwrap()
    );

    let big_obj = (0..20)
        .map(|i| format!(r#""k{i}":{i}"#))
        .collect::<Vec<_>>()
        .join(",");
    let big_body = format!(r#"{{"name":"big","arguments":{{{big_obj},"k0":99,"k19":199}}}}"#);
    let big: FunctionCallResponse = serde_json::from_str(&big_body).unwrap();
    let expected_big = format!(
        "{{{}}}",
        (0..20)
            .map(|i| format!(
                r#""k{i}":{}"#,
                if i == 0 {
                    99
                } else if i == 19 {
                    199
                } else {
                    i
                }
            ))
            .collect::<Vec<_>>()
            .join(",")
    );
    assert_eq!(big.arguments.as_deref(), Some(expected_big.as_str()));

    let escaped: ToolCall = serde_json::from_str(
        r#"{"\u0069d":"c2","\u0074ype":"function","fun\u0063tion":{"\u006eame":"f","ar\u0067uments":"{\"k\":\"v\"}"}}"#,
    )
    .expect("escaped keys parse");
    assert_eq!(escaped.id, "c2");
    assert_eq!(escaped.function.name, "f");
    assert_eq!(escaped.function.arguments.as_deref(), Some(r#"{"k":"v"}"#));

    let seq_fcr: FunctionCallResponse = serde_json::from_str(r#"["f"]"#).unwrap();
    assert_eq!(seq_fcr.name, "f");
    assert_eq!(seq_fcr.arguments, None);
    let seq_tc: ToolCall =
        serde_json::from_str(r#"["c3","function",{"name":"f","arguments":{"z":1,"a":2}}]"#)
            .unwrap();
    assert_eq!(seq_tc.id, "c3");
    assert_eq!(seq_tc.tool_type, "function");
    assert_eq!(
        seq_tc.function.arguments.as_deref(),
        Some(r#"{"z":1,"a":2}"#)
    );

    for (body, expected) in [
        ("{}", "missing field `name`"),
        (r#"{"arguments":"{}"}"#, "missing field `name`"),
        ("[]", "struct FunctionCallResponse with 2 elements"),
        (r#"{"name":"a","name":"b"}"#, "duplicate field `name`"),
        (
            r#"{"name":"a","arguments":null,"arguments":"{}"}"#,
            "duplicate field `arguments`",
        ),
        (
            r#"{"name":"a","arguments":"{}","arguments":null}"#,
            "duplicate field `arguments`",
        ),
        (
            r#"{"name":"a","arguments":null,"arguments":null}"#,
            "duplicate field `arguments`",
        ),
        (
            r#"{"name":"a","arguments":[1,2]}"#,
            "expected a JSON string or an object",
        ),
        (
            r#"{"name":"a","arguments":["\uD800"]}"#,
            "unexpected end of hex escape",
        ),
        (
            r#"{"name":"a","arguments":true}"#,
            "expected a JSON string or an object",
        ),
        (
            r#"{"name":"a","arguments":-7}"#,
            "invalid type: a number, expected a JSON string or an object",
        ),
        (
            r#"{"name":"a","arguments":1.5}"#,
            "invalid type: a number, expected a JSON string or an object",
        ),
    ] {
        let err = serde_json::from_str::<FunctionCallResponse>(body)
            .expect_err(body)
            .to_string();
        assert!(err.contains(expected), "{body}: {err}");
    }

    for (body, expected) in [
        ("{}", "missing field `id`"),
        (r#"{"id":"c1"}"#, "missing field `type`"),
        (
            r#"{"id":"c1","type":"function"}"#,
            "missing field `function`",
        ),
        (r#"["c1","function"]"#, "struct ToolCall with 3 elements"),
        (
            r#"{"id":"c1","id":"c2","type":"function","function":{"name":"f"}}"#,
            "duplicate field `id`",
        ),
        (
            r#"{"id":"c1","type":"a","type":"b","function":{"name":"f"}}"#,
            "duplicate field `type`",
        ),
        (
            r#"{"id":"c1","type":"function","function":{"name":"f"},"function":{"name":"g"}}"#,
            "duplicate field `function`",
        ),
    ] {
        let err = serde_json::from_str::<ToolCall>(body)
            .expect_err(body)
            .to_string();
        assert!(err.contains(expected), "{body}: {err}");
    }

    let strict_surrogate = r#"{"model":"m","messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}","bad":"\uD800"}}]}]}"#;
    let err = serde_json::from_str::<ChatCompletionRequest>(strict_surrogate)
        .expect_err("lone surrogate in ignored tool_call field must fail")
        .to_string();
    assert!(err.contains("unexpected end of hex escape"), "{err}");
}

#[test]
fn validate_tool_choice_fast_path_and_non_trivial_choices_hold() {
    for body in [
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tool_choice": "auto"}),
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tool_choice": "none"}),
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [], "tool_choice": "auto"}),
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "auto"}),
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": "required"}),
        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": {"type": "function", "function": {"name": "f"}}}),
    ] {
        let req: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        assert!(req.validate().is_ok(), "{body}");
    }

    for (body, code) in [
        (
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"}),
            "tool_choice_requires_tools",
        ),
        (
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [], "tool_choice": "required"}),
            "tool_choice_requires_tools",
        ),
        (
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function", "function": {"name": "f"}}], "tool_choice": {"type": "function", "function": {"name": "missing"}}}),
            "tool_choice_function_not_found",
        ),
    ] {
        let req: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let errs = req.validate().expect_err("invalid tool_choice refused");
        assert!(
            errs.field_errors()
                .values()
                .flat_map(|v| v.iter())
                .any(|e| e.code == code),
            "{body}: {errs:?}"
        );
    }
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn chat_tool_call_arguments_and_tool_choice_preserve_validated_json_envelopes() {
    use axum::{
        body::{to_bytes, Body},
        extract::FromRequest,
        http::{Request, StatusCode},
    };
    use openai_protocol::validated::ValidatedJson;

    async fn extract_err(body: &'static str) -> (StatusCode, Value) {
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = ValidatedJson::<ChatCompletionRequest>::from_request(req, &())
            .await
            .err()
            .expect("request should be refused");
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    let (status, err) = extract_err(
        r#"{"model":"m","messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":[1,2]}}]}]}"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "invalid_type");

    let (status, err) = extract_err(
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "tool_choice_requires_tools");
}

#[test]
fn message_content_deserialize_covers_strings_parts_and_indexed_errors() {
    use openai_protocol::chat::{ChatMessage, MessageContent};

    let borrowed: MessageContent =
        serde_json::from_str(r#""plain text""#).expect("borrowed string deserializes");
    assert_eq!(borrowed, MessageContent::Text("plain text".to_string()));

    let escaped: MessageContent =
        serde_json::from_str(r#""line1\n\"line2\"""#).expect("escaped string deserializes");
    assert_eq!(
        escaped,
        MessageContent::Text("line1\n\"line2\"".to_string())
    );

    let owned: MessageContent =
        serde_json::from_value(json!("owned text")).expect("owned string deserializes");
    assert_eq!(owned, MessageContent::Text("owned text".to_string()));

    let empty: MessageContent = serde_json::from_str("[]").expect("empty array deserializes");
    match empty {
        MessageContent::Parts(parts) => {
            assert!(parts.is_empty());
            assert_eq!(parts.capacity(), 0);
        }
        MessageContent::Text(_) => panic!("expected empty parts"),
    }

    let multi: MessageContent = serde_json::from_str(
        r#"[
            {"type":"text","text":"hi"},
            {"type":"image_url","image_url":{"url":"https://example.com/a.png","detail":"auto"}},
            {"type":"vendor_part","payload":{"k":1}}
        ]"#,
    )
    .expect("multi-part array deserializes");
    assert!(matches!(multi, MessageContent::Parts(ref parts) if parts.len() == 3));

    let assistant_null: ChatMessage =
        serde_json::from_str(r#"{"role":"assistant","content":null}"#)
            .expect("assistant null content deserializes");
    assert!(matches!(
        assistant_null,
        ChatMessage::Assistant { content: None, .. }
    ));

    for bad in ["null", "true", "42", "-7", "1.5", "{}"] {
        let err = serde_json::from_str::<MessageContent>(bad)
            .expect_err("non-string non-array must fail")
            .to_string();
        assert!(
            err.contains("expected a string or a list of content parts"),
            "unexpected error for {bad}: {err}"
        );
    }

    for malformed in [
        r#"[{"type":"text","text":1e400}]"#,
        r#"[{"type":"text","text":"\udc00"}]"#,
        r#"[{"type":"text","text":"ok"}, 1e400]"#,
    ] {
        assert!(
            serde_json::from_str::<MessageContent>(malformed).is_err(),
            "malformed JSON must fail: {malformed}"
        );
    }

    let dup_err = serde_json::from_str::<MessageContent>(
        r#"[{"type":"text","text":"a"},{"type":"text","text":"x","text":"y"}]"#,
    )
    .expect_err("duplicate key inside part must fail")
    .to_string();
    assert!(
        dup_err.starts_with("duplicate field `text`") && dup_err.contains(", in `content[1]`"),
        "unexpected duplicate-field error: {dup_err}"
    );

    let scalar_err =
        serde_json::from_str::<MessageContent>(r#"[{"type":"text","text":"ok"}, 123]"#)
            .expect_err("non-object part must fail")
            .to_string();
    assert!(
        scalar_err.contains(", in `content[1]`"),
        "unexpected scalar-part error: {scalar_err}"
    );

    let missing_err = serde_json::from_str::<MessageContent>(
        r#"[{"type":"image_url","image_url":{"detail":"high"}}]"#,
    )
    .expect_err("missing url field must fail")
    .to_string();
    assert!(
        missing_err.starts_with("missing field `content[0].image_url.url`"),
        "unexpected missing-field error: {missing_err}"
    );
}

/// Custom `Deserialize` for `ChatCompletionRequest` reads all 52 known fields,
/// wire defaults, explicit nulls, escaped keys, and unknown keys in `other`
/// while preserving missing-field, duplicate-field, and non-map refusals.
#[test]
fn chat_completion_request_deserialize_covers_all_fields_defaults_and_refusals() {
    // Minimal request gets exact wire defaults (true for the three reasoning/special-token bools).
    let minimal: ChatCompletionRequest =
        serde_json::from_str(r#"{"\u006dodel":"m","messages":[{"role":"user","content":"hi"}]}"#)
            .expect("escaped known key deserializes");
    assert_eq!(minimal.model, "m");
    assert_eq!(minimal.messages.len(), 1);
    assert!(!minimal.logprobs);
    assert!(!minimal.stream);
    assert!(!minimal.no_stop_trim);
    assert!(!minimal.ignore_eos);
    assert!(!minimal.continue_final_message);
    assert!(!minimal.return_hidden_states);
    assert!(!minimal.return_prompt_text);
    assert!(minimal.skip_special_tokens);
    assert!(minimal.separate_reasoning);
    assert!(minimal.stream_reasoning);
    assert!(minimal.other.is_empty());

    // Explicit `null` on all null-defaulted bools and `reasoning_effort` maps to wire defaults.
    let nulled: ChatCompletionRequest = serde_json::from_str(
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
            "logprobs":null,"stream":null,"no_stop_trim":null,"ignore_eos":null,
            "continue_final_message":null,"return_hidden_states":null,"return_prompt_text":null,
            "skip_special_tokens":null,"separate_reasoning":null,"stream_reasoning":null,
            "reasoning_effort":null,"temperature":null}"#,
    )
    .expect("explicit nulls map to wire defaults");
    assert!(!nulled.logprobs && !nulled.stream && !nulled.no_stop_trim && !nulled.ignore_eos);
    assert!(
        !nulled.continue_final_message
            && !nulled.return_hidden_states
            && !nulled.return_prompt_text
    );
    assert!(nulled.skip_special_tokens && nulled.separate_reasoning && nulled.stream_reasoning);
    assert_eq!(nulled.reasoning_effort, None);
    assert_eq!(nulled.temperature, None);

    // Every one of the 52 known fields plus unknown keys in `other` round-trips across
    // `from_str`, `from_slice`, and `from_value`.
    let full_text = r#"{
        "messages": [{"role": "user", "content": "hi"}],
        "model": "m",
        "frequency_penalty": 0.5,
        "function_call": "auto",
        "functions": [{"name": "f", "parameters": {"type": "object"}}],
        "logit_bias": {"1": 2.0},
        "logprobs": true,
        "max_tokens": 16,
        "max_completion_tokens": 32,
        "metadata": {"k": "v"},
        "modalities": ["text"],
        "return_audio": true,
        "n": 2,
        "parallel_tool_calls": false,
        "presence_penalty": -0.25,
        "prompt_cache_key": "pk",
        "reasoning_effort": 3,
        "thinking": {"type": "enabled", "effort": "high"},
        "response_format": {"type": "json_object"},
        "safety_identifier": "sid",
        "seed": 42,
        "service_tier": "auto",
        "stop": ["END"],
        "stream": true,
        "stream_options": {"include_usage": true},
        "temperature": 0.75,
        "tool_choice": "auto",
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "top_logprobs": 3,
        "top_p": 0.9,
        "verbosity": "low",
        "top_k": 40,
        "min_p": 0.05,
        "min_tokens": 1,
        "repetition_penalty": 1.1,
        "regex": "[a-z]+",
        "ebnf": "root ::= \"a\"",
        "stop_token_ids": [1, 2],
        "no_stop_trim": true,
        "ignore_eos": true,
        "continue_final_message": true,
        "add_generation_prompt": false,
        "skip_special_tokens": false,
        "lora_path": "adapter",
        "session_params": {"id": "s1"},
        "separate_reasoning": false,
        "stream_reasoning": false,
        "chat_template_kwargs": {"enable_thinking": true},
        "return_hidden_states": true,
        "return_prompt_text": true,
        "sampling_seed": 99,
        "rid": "req_1",
        "ext_first": {"nested": [1, 2]},
        "ext_second": "tail"
    }"#;
    let full: Value = serde_json::from_str(full_text).unwrap();
    let from_str: ChatCompletionRequest = serde_json::from_str(full_text).unwrap();
    let from_slice: ChatCompletionRequest = serde_json::from_slice(full_text.as_bytes()).unwrap();
    let from_value: ChatCompletionRequest = serde_json::from_value(full.clone()).unwrap();
    let ser_str = serde_json::to_value(&from_str).unwrap();
    assert_eq!(ser_str, serde_json::to_value(&from_slice).unwrap());
    assert_eq!(ser_str, serde_json::to_value(&from_value).unwrap());
    // Independently assert every one of the 52 known fields and 2 unknown keys survived
    // deserialization against the raw input JSON (accounting for `reasoning_effort: 3 -> "3"`).
    let ser_obj = ser_str
        .as_object()
        .expect("serialized request is an object");
    for (key, expected) in full.as_object().expect("input is an object") {
        let actual = ser_obj
            .get(key)
            .unwrap_or_else(|| panic!("field `{key}` dropped during deserialization"));
        if key == "reasoning_effort" {
            assert_eq!(actual, &json!("3"), "field `{key}`");
        } else if let (Some(a), Some(e)) = (actual.as_f64(), expected.as_f64()) {
            assert_eq!(a as f32, e as f32, "field `{key}`");
        } else {
            assert_eq!(actual, expected, "field `{key}`");
        }
    }
    assert_eq!(
        from_str.modalities.as_deref(),
        Some(&["text".to_string()][..])
    );
    assert_eq!(from_str.reasoning_effort.as_deref(), Some("3"));
    assert!(
        !from_str.skip_special_tokens && !from_str.separate_reasoning && !from_str.stream_reasoning
    );
    assert_eq!(
        from_str
            .other
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        vec!["ext_first", "ext_second"]
    );

    // Duplicate unknown keys keep the last value while preserving insertion (not sorted) order.
    let dup_unknown: ChatCompletionRequest = serde_json::from_str(
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"z":1,"a":2,"z":3}"#,
    )
    .expect("duplicate unknown keys keep last value");
    assert_eq!(
        dup_unknown
            .other
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        vec!["z", "a"]
    );
    assert_eq!(dup_unknown.other["z"], json!(3));

    // Optional key before `messages` and `model` exercises the second loop's required-field arms.
    let opt_first: ChatCompletionRequest = serde_json::from_str(
        r#"{"stream":true,"messages":[{"role":"user","content":"hi"}],"model":"m"}"#,
    )
    .expect("optional key before required fields parses");
    assert!(opt_first.stream);
    assert_eq!(opt_first.model, "m");
    assert_eq!(opt_first.messages.len(), 1);

    // Duplicate known keys (including null-then-value, bools, and required keys after optional
    // keys in the second loop) are refused.
    for (body, field) in [
        (r#"{"model":"a","model":"b","messages":[]}"#, "model"),
        (r#"{"model":"a","messages":[],"messages":[]}"#, "messages"),
        (
            r#"{"model":"a","messages":[],"temperature":null,"temperature":0.5}"#,
            "temperature",
        ),
        (
            r#"{"model":"a","messages":[],"logprobs":false,"logprobs":true}"#,
            "logprobs",
        ),
        (
            r#"{"temperature":1,"model":"a","messages":[],"messages":[]}"#,
            "messages",
        ),
        (
            r#"{"temperature":1,"model":"a","model":"b","messages":[]}"#,
            "model",
        ),
    ] {
        let err = serde_json::from_str::<ChatCompletionRequest>(body)
            .expect_err("duplicate known key must fail")
            .to_string();
        assert!(
            err.contains(&format!("duplicate field `{field}`")),
            "{body}: {err}"
        );
    }

    // Missing required fields check `messages` before `model` in both loops, and non-maps name
    // the struct.
    assert!(serde_json::from_str::<ChatCompletionRequest>("{}")
        .unwrap_err()
        .to_string()
        .contains("missing field `messages`"));
    assert!(
        serde_json::from_str::<ChatCompletionRequest>(r#"{"messages":[]}"#)
            .unwrap_err()
            .to_string()
            .contains("missing field `model`")
    );
    assert!(
        serde_json::from_str::<ChatCompletionRequest>(r#"{"temperature":1,"messages":[]}"#)
            .unwrap_err()
            .to_string()
            .contains("missing field `model`")
    );
    assert!(
        serde_json::from_str::<ChatCompletionRequest>(r#"{"temperature":1,"model":"m"}"#)
            .unwrap_err()
            .to_string()
            .contains("missing field `messages`")
    );
    for bad in ["[]", "\"text\"", "123", "null"] {
        let err = serde_json::from_str::<ChatCompletionRequest>(bad)
            .expect_err("non-map must fail")
            .to_string();
        assert!(
            err.contains("expected struct ChatCompletionRequest"),
            "{bad}: {err}"
        );
    }

    // Invalid `reasoning_effort` keeps exact custom error wording.
    assert!(serde_json::from_str::<ChatCompletionRequest>(
        r#"{"model":"m","messages":[],"reasoning_effort":true}"#
    )
    .unwrap_err()
    .to_string()
    .contains("reasoning_effort must be a string, number, or null"));
}

#[cfg(feature = "axum")]
#[test]
fn chat_completion_request_entry_check_preserves_refusal_paths() {
    use axum::{
        body::{to_bytes, Body},
        extract::FromRequest,
        http::{Request, StatusCode},
    };
    use openai_protocol::validated::ValidatedJson;

    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("runtime");
    let reject = |body: &'static str| -> Value {
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .expect("request");
        let resp = rt
            .block_on(ValidatedJson::<ChatCompletionRequest>::from_request(
                req,
                &(),
            ))
            .err()
            .expect("must refuse");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let bytes = rt.block_on(to_bytes(resp.into_body(), usize::MAX)).unwrap();
        serde_json::from_slice(&bytes).unwrap()
    };

    let bad_temp =
        reject(r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":"hot"}"#);
    assert_eq!(bad_temp["error"]["code"], "invalid_type");
    assert_eq!(bad_temp["error"]["param"], "temperature");

    let bad_meta =
        reject(r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"metadata":{"k":5}}"#);
    assert_eq!(bad_meta["error"]["code"], "invalid_type");
    assert_eq!(bad_meta["error"]["param"], "metadata.k");

    let bad_effort = reject(
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":true}"#,
    );
    assert_eq!(bad_effort["error"]["code"], "json_parse_error");
    assert_eq!(bad_effort["error"]["param"], "reasoning_effort");

    let missing_model = reject(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
    assert_eq!(missing_model["error"]["code"], "missing_required_parameter");
    assert_eq!(missing_model["error"]["param"], "model");
}

#[test]
fn chat_response_and_stream_direct_serialize_matches_wire_layout_and_roundtrips() {
    use openai_protocol::{
        chat::{
            ChatChoice, ChatCompletionMessage, ChatCompletionResponse,
            ChatCompletionStreamResponse, ChatMessageDelta, ChatStreamChoice,
        },
        common::{
            ChatLogProbs, ChatLogProbsContent, FunctionCallDelta, FunctionCallResponse, ToolCall,
            ToolCallDelta, TopLogProb, Usage,
        },
    };

    let usage: Usage = serde_json::from_value(json!({
        "prompt_tokens": 18,
        "completion_tokens": 9,
        "total_tokens": 27,
        "prompt_tokens_details": {"cached_tokens": 0, "audio_tokens": 0},
        "completion_tokens_details": {
            "reasoning_tokens": 4,
            "audio_tokens": 0,
            "accepted_prediction_tokens": 0,
            "rejected_prediction_tokens": 0
        }
    }))
    .unwrap();
    let logprobs = ChatLogProbs::Detailed {
        content: Some(vec![ChatLogProbsContent {
            token: "Hello".into(),
            logprob: -0.25,
            bytes: Some(vec![72, 101]),
            top_logprobs: vec![TopLogProb {
                token: "Hi".into(),
                logprob: -1.5,
                bytes: None,
            }],
        }]),
        refusal: None,
    };
    let tool_calls = vec![ToolCall {
        id: "call_1".into(),
        tool_type: "function".into(),
        function: FunctionCallResponse {
            name: "weather".into(),
            arguments: Some(r#"{"city":"Boston"}"#.into()),
        },
    }];
    let tool_deltas = vec![ToolCallDelta {
        index: 0,
        id: Some("call_1".into()),
        tool_type: Some("function".into()),
        function: Some(FunctionCallDelta {
            name: Some("weather".into()),
            arguments: Some(r#"{"city":"Boston"}"#.into()),
        }),
    }];

    // Minimal response: exact key order, null nullable fields, empty annotations, skipped None optionals.
    let minimal = ChatCompletionResponse {
        id: "chatcmpl-1".into(),
        object: "chat.completion".into(),
        created: 1_700_000_000,
        model: "m".into(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatCompletionMessage {
                role: "assistant".into(),
                content: Some("Hello!".into()),
                refusal: None,
                annotations: vec![],
                tool_calls: None,
                reasoning_content: None,
            },
            logprobs: None,
            finish_reason: Some("stop".into()),
            matched_stop: None,
            hidden_states: None,
        }],
        usage: None,
        system_fingerprint: None,
        service_tier: "default".into(),
        prompt_text: None,
    };
    let min_json = serde_json::to_string(&minimal).unwrap();
    assert_eq!(
        min_json,
        r#"{"id":"chatcmpl-1","object":"chat.completion","created":1700000000,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"Hello!","refusal":null,"annotations":[],"reasoning_content":null},"logprobs":null,"finish_reason":"stop"}],"service_tier":"default"}"#
    );
    assert_eq!(min_json.as_bytes(), serde_json::to_vec(&minimal).unwrap());
    assert_eq!(
        serde_json::to_value(&minimal).unwrap(),
        serde_json::from_str::<Value>(&min_json).unwrap()
    );

    // Populated response with null content and every other optional field set + round-trip.
    let mut populated = ChatCompletionResponse {
        id: "chatcmpl-2".into(),
        object: "chat.completion".into(),
        created: 1_700_000_001,
        model: "m".into(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatCompletionMessage {
                role: "assistant".into(),
                content: None,
                refusal: Some("no".into()),
                annotations: vec![json!({"k": "v"})],
                tool_calls: Some(tool_calls),
                reasoning_content: Some("think".into()),
            },
            logprobs: Some(logprobs.clone()),
            finish_reason: Some("tool_calls".into()),
            matched_stop: Some(json!("</s>")),
            hidden_states: Some(vec![0.5, -0.25]),
        }],
        usage: Some(usage.clone()),
        system_fingerprint: Some("fp_1".into()),
        service_tier: "default".into(),
        prompt_text: Some("<|user|>hi".into()),
    };
    let pop_json = serde_json::to_string(&populated).unwrap();
    assert_eq!(pop_json.as_bytes(), serde_json::to_vec(&populated).unwrap());
    let pop_rt: ChatCompletionResponse = serde_json::from_str(&pop_json).unwrap();
    assert_eq!(serde_json::to_string(&pop_rt).unwrap(), pop_json);
    assert_eq!(
        serde_json::to_value(&populated).unwrap(),
        serde_json::from_str::<Value>(&pop_json).unwrap()
    );

    populated.choices[0].message.content = Some("Full text".into());
    let pop_all_json = serde_json::to_string(&populated).unwrap();
    assert!(pop_all_json.contains(r#""content":"Full text""#));
    let pop_all_rt: ChatCompletionResponse = serde_json::from_str(&pop_all_json).unwrap();
    assert_eq!(serde_json::to_string(&pop_all_rt).unwrap(), pop_all_json);

    // Stream chunks: empty choices + usage, minimal delta, and fully populated delta.
    let final_chunk = ChatCompletionStreamResponse {
        id: "chatcmpl-s0".into(),
        object: "chat.completion.chunk".into(),
        created: 1_700_000_000,
        model: "m".into(),
        system_fingerprint: Some("fp_1".into()),
        prompt_text: Some("p".into()),
        choices: vec![],
        usage: Some(usage),
    };
    let fc_json = serde_json::to_string(&final_chunk).unwrap();
    let fc_rt: ChatCompletionStreamResponse = serde_json::from_str(&fc_json).unwrap();
    assert_eq!(serde_json::to_string(&fc_rt).unwrap(), fc_json);

    let minimal_chunk = ChatCompletionStreamResponse {
        id: "chatcmpl-smin".into(),
        object: "chat.completion.chunk".into(),
        created: 1_700_000_000,
        model: "m".into(),
        system_fingerprint: None,
        prompt_text: None,
        choices: vec![ChatStreamChoice {
            index: 0,
            delta: ChatMessageDelta {
                role: None,
                content: None,
                tool_calls: None,
                reasoning_content: None,
            },
            logprobs: None,
            finish_reason: None,
            matched_stop: None,
        }],
        usage: None,
    };
    let min_chunk_json = serde_json::to_string(&minimal_chunk).unwrap();
    assert_eq!(
        min_chunk_json,
        r#"{"id":"chatcmpl-smin","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,"delta":{},"logprobs":null,"finish_reason":null}]}"#
    );
    assert_eq!(
        min_chunk_json.as_bytes(),
        serde_json::to_vec(&minimal_chunk).unwrap()
    );
    let min_chunk_rt: ChatCompletionStreamResponse = serde_json::from_str(&min_chunk_json).unwrap();
    assert_eq!(
        serde_json::to_string(&min_chunk_rt).unwrap(),
        min_chunk_json
    );
    assert_eq!(
        serde_json::to_value(&minimal_chunk).unwrap(),
        serde_json::from_str::<Value>(&min_chunk_json).unwrap()
    );

    let full_chunk = ChatCompletionStreamResponse {
        id: "chatcmpl-s1".into(),
        object: "chat.completion.chunk".into(),
        created: 1_700_000_000,
        model: "m".into(),
        system_fingerprint: None,
        prompt_text: None,
        choices: vec![ChatStreamChoice {
            index: 0,
            delta: ChatMessageDelta {
                role: Some("assistant".into()),
                content: Some("Hello".into()),
                tool_calls: Some(tool_deltas),
                reasoning_content: Some("step".into()),
            },
            logprobs: Some(logprobs),
            finish_reason: Some("stop".into()),
            matched_stop: Some(json!(2)),
        }],
        usage: None,
    };
    let chunk_json = serde_json::to_string(&full_chunk).unwrap();
    assert_eq!(
        chunk_json.as_bytes(),
        serde_json::to_vec(&full_chunk).unwrap()
    );
    let chunk_rt: ChatCompletionStreamResponse = serde_json::from_str(&chunk_json).unwrap();
    assert_eq!(serde_json::to_string(&chunk_rt).unwrap(), chunk_json);
    assert_eq!(
        serde_json::to_value(&full_chunk).unwrap(),
        serde_json::from_str::<Value>(&chunk_json).unwrap()
    );
}

#[test]
fn chat_response_and_stream_serialize_matches_derived_serde_events_hr_and_bin() {
    use std::fmt;

    use openai_protocol::{
        chat::{
            ChatChoice, ChatCompletionMessage, ChatCompletionResponse,
            ChatCompletionStreamResponse, ChatMessageDelta, ChatStreamChoice,
        },
        common::{
            ChatLogProbs, ChatLogProbsContent, FunctionCallDelta, FunctionCallResponse, ToolCall,
            ToolCallDelta, TopLogProb, Usage,
        },
    };
    use serde::{
        ser::{
            self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, Serializer,
        },
        Serialize,
    };

    #[serde_with::skip_serializing_none]
    #[derive(Serialize)]
    #[serde(rename = "ChatCompletionResponse")]
    struct DerivedResponse {
        id: String,
        object: String,
        created: u64,
        model: String,
        choices: Vec<DerivedChoice>,
        usage: Option<Usage>,
        system_fingerprint: Option<String>,
        service_tier: String,
        prompt_text: Option<String>,
    }

    #[derive(Serialize)]
    #[serde(rename = "ChatCompletionMessage")]
    struct DerivedMessage {
        role: String,
        content: Option<String>,
        refusal: Option<String>,
        annotations: Vec<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_calls: Option<Vec<ToolCall>>,
        reasoning_content: Option<String>,
    }

    #[derive(Serialize)]
    #[serde(rename = "ChatChoice")]
    struct DerivedChoice {
        index: u32,
        message: DerivedMessage,
        logprobs: Option<ChatLogProbs>,
        finish_reason: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        matched_stop: Option<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        hidden_states: Option<Vec<f32>>,
    }

    #[serde_with::skip_serializing_none]
    #[derive(Serialize)]
    #[serde(rename = "ChatCompletionStreamResponse")]
    struct DerivedStreamResponse {
        id: String,
        object: String,
        created: u64,
        model: String,
        system_fingerprint: Option<String>,
        prompt_text: Option<String>,
        choices: Vec<DerivedStreamChoice>,
        usage: Option<Usage>,
    }

    #[derive(Serialize)]
    #[serde(rename = "ChatMessageDelta")]
    struct DerivedDelta {
        #[serde(skip_serializing_if = "Option::is_none")]
        role: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_calls: Option<Vec<ToolCallDelta>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning_content: Option<String>,
    }

    #[derive(Serialize)]
    #[serde(rename = "ChatStreamChoice")]
    struct DerivedStreamChoice {
        index: u32,
        delta: DerivedDelta,
        logprobs: Option<ChatLogProbs>,
        finish_reason: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        matched_stop: Option<Value>,
    }

    fn mirror_response(r: &ChatCompletionResponse) -> DerivedResponse {
        DerivedResponse {
            id: r.id.clone(),
            object: r.object.clone(),
            created: r.created,
            model: r.model.clone(),
            choices: r
                .choices
                .iter()
                .map(|c| DerivedChoice {
                    index: c.index,
                    message: DerivedMessage {
                        role: c.message.role.clone(),
                        content: c.message.content.clone(),
                        refusal: c.message.refusal.clone(),
                        annotations: c.message.annotations.clone(),
                        tool_calls: c.message.tool_calls.clone(),
                        reasoning_content: c.message.reasoning_content.clone(),
                    },
                    logprobs: c.logprobs.clone(),
                    finish_reason: c.finish_reason.clone(),
                    matched_stop: c.matched_stop.clone(),
                    hidden_states: c.hidden_states.clone(),
                })
                .collect(),
            usage: r.usage.clone(),
            system_fingerprint: r.system_fingerprint.clone(),
            service_tier: r.service_tier.clone(),
            prompt_text: r.prompt_text.clone(),
        }
    }

    fn mirror_stream(r: &ChatCompletionStreamResponse) -> DerivedStreamResponse {
        DerivedStreamResponse {
            id: r.id.clone(),
            object: r.object.clone(),
            created: r.created,
            model: r.model.clone(),
            system_fingerprint: r.system_fingerprint.clone(),
            prompt_text: r.prompt_text.clone(),
            choices: r
                .choices
                .iter()
                .map(|c| DerivedStreamChoice {
                    index: c.index,
                    delta: DerivedDelta {
                        role: c.delta.role.clone(),
                        content: c.delta.content.clone(),
                        tool_calls: c.delta.tool_calls.clone(),
                        reasoning_content: c.delta.reasoning_content.clone(),
                    },
                    logprobs: c.logprobs.clone(),
                    finish_reason: c.finish_reason.clone(),
                    matched_stop: c.matched_stop.clone(),
                })
                .collect(),
            usage: r.usage.clone(),
        }
    }

    #[derive(Debug, PartialEq)]
    enum Ev {
        Bool(bool),
        I64(i64),
        U8(u8),
        U32(u32),
        U64(u64),
        F32(u32),
        F64(u64),
        Str(String),
        None,
        Some,
        Unit,
        Seq(Option<usize>),
        SeqEnd,
        Map(Option<usize>),
        MapKey,
        MapVal,
        MapEnd,
        Struct(&'static str, usize),
        Field(&'static str),
        Skip(&'static str),
        StructEnd,
        StructVar(&'static str, u32, &'static str, usize),
        StructVarEnd,
    }

    #[derive(Debug)]
    struct RecErr(String);
    impl fmt::Display for RecErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }
    impl std::error::Error for RecErr {}
    impl ser::Error for RecErr {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct Rec {
        hr: bool,
        ev: Vec<Ev>,
    }

    struct StructRec<'a> {
        rec: &'a mut Rec,
        expected: usize,
        seen: usize,
        variant: bool,
    }

    impl SerializeStruct for StructRec<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), RecErr> {
            self.seen += 1;
            self.rec.ev.push(Ev::Field(key));
            value.serialize(&mut *self.rec)
        }
        fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
            self.rec.ev.push(Ev::Skip(key));
            Ok(())
        }
        fn end(self) -> Result<(), RecErr> {
            assert_eq!(self.seen, self.expected, "struct len hint mismatch");
            self.rec.ev.push(if self.variant {
                Ev::StructVarEnd
            } else {
                Ev::StructEnd
            });
            Ok(())
        }
    }

    impl SerializeStructVariant for StructRec<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), RecErr> {
            SerializeStruct::serialize_field(self, key, value)
        }
        fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
            SerializeStruct::skip_field(self, key)
        }
        fn end(self) -> Result<(), RecErr> {
            SerializeStruct::end(self)
        }
    }

    impl SerializeSeq for &mut Rec {
        type Ok = ();
        type Error = RecErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut **self)
        }
        fn end(self) -> Result<(), RecErr> {
            self.ev.push(Ev::SeqEnd);
            Ok(())
        }
    }

    impl SerializeMap for &mut Rec {
        type Ok = ();
        type Error = RecErr;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), RecErr> {
            self.ev.push(Ev::MapKey);
            k.serialize(&mut **self)
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            self.ev.push(Ev::MapVal);
            v.serialize(&mut **self)
        }
        fn end(self) -> Result<(), RecErr> {
            self.ev.push(Ev::MapEnd);
            Ok(())
        }
    }

    impl<'a> Serializer for &'a mut Rec {
        type Ok = ();
        type Error = RecErr;
        type SerializeSeq = Self;
        type SerializeTuple = ser::Impossible<(), RecErr>;
        type SerializeTupleStruct = ser::Impossible<(), RecErr>;
        type SerializeTupleVariant = ser::Impossible<(), RecErr>;
        type SerializeMap = Self;
        type SerializeStruct = StructRec<'a>;
        type SerializeStructVariant = StructRec<'a>;

        fn is_human_readable(&self) -> bool {
            self.hr
        }
        fn serialize_bool(self, v: bool) -> Result<(), RecErr> {
            self.ev.push(Ev::Bool(v));
            Ok(())
        }
        fn serialize_i8(self, v: i8) -> Result<(), RecErr> {
            self.serialize_i64(i64::from(v))
        }
        fn serialize_i16(self, v: i16) -> Result<(), RecErr> {
            self.serialize_i64(i64::from(v))
        }
        fn serialize_i32(self, v: i32) -> Result<(), RecErr> {
            self.serialize_i64(i64::from(v))
        }
        fn serialize_i64(self, v: i64) -> Result<(), RecErr> {
            self.ev.push(Ev::I64(v));
            Ok(())
        }
        fn serialize_u8(self, v: u8) -> Result<(), RecErr> {
            self.ev.push(Ev::U8(v));
            Ok(())
        }
        fn serialize_u16(self, v: u16) -> Result<(), RecErr> {
            self.serialize_u64(u64::from(v))
        }
        fn serialize_u32(self, v: u32) -> Result<(), RecErr> {
            self.ev.push(Ev::U32(v));
            Ok(())
        }
        fn serialize_u64(self, v: u64) -> Result<(), RecErr> {
            self.ev.push(Ev::U64(v));
            Ok(())
        }
        fn serialize_f32(self, v: f32) -> Result<(), RecErr> {
            self.ev.push(Ev::F32(v.to_bits()));
            Ok(())
        }
        fn serialize_f64(self, v: f64) -> Result<(), RecErr> {
            self.ev.push(Ev::F64(v.to_bits()));
            Ok(())
        }
        fn serialize_char(self, v: char) -> Result<(), RecErr> {
            self.serialize_str(&v.to_string())
        }
        fn serialize_str(self, v: &str) -> Result<(), RecErr> {
            self.ev.push(Ev::Str(v.to_owned()));
            Ok(())
        }
        fn serialize_bytes(self, _v: &[u8]) -> Result<(), RecErr> {
            Err(ser::Error::custom("unexpected bytes"))
        }
        fn serialize_none(self) -> Result<(), RecErr> {
            self.ev.push(Ev::None);
            Ok(())
        }
        fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), RecErr> {
            self.ev.push(Ev::Some);
            v.serialize(self)
        }
        fn serialize_unit(self) -> Result<(), RecErr> {
            self.ev.push(Ev::Unit);
            Ok(())
        }
        fn serialize_unit_struct(self, _n: &'static str) -> Result<(), RecErr> {
            Err(ser::Error::custom("unexpected unit_struct"))
        }
        fn serialize_unit_variant(
            self,
            _n: &'static str,
            _i: u32,
            _v: &'static str,
        ) -> Result<(), RecErr> {
            Err(ser::Error::custom("unexpected unit_variant"))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _n: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            v.serialize(self)
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _n: &'static str,
            _i: u32,
            _v: &'static str,
            _val: &T,
        ) -> Result<(), RecErr> {
            Err(ser::Error::custom("unexpected newtype_variant"))
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, RecErr> {
            self.ev.push(Ev::Seq(len));
            Ok(self)
        }
        fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, RecErr> {
            Err(ser::Error::custom("unexpected tuple"))
        }
        fn serialize_tuple_struct(
            self,
            _n: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleStruct, RecErr> {
            Err(ser::Error::custom("unexpected tuple_struct"))
        }
        fn serialize_tuple_variant(
            self,
            _n: &'static str,
            _i: u32,
            _v: &'static str,
            _len: usize,
        ) -> Result<Self::SerializeTupleVariant, RecErr> {
            Err(ser::Error::custom("unexpected tuple_variant"))
        }
        fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, RecErr> {
            self.ev.push(Ev::Map(len));
            Ok(self)
        }
        fn serialize_struct(
            self,
            name: &'static str,
            len: usize,
        ) -> Result<Self::SerializeStruct, RecErr> {
            self.ev.push(Ev::Struct(name, len));
            Ok(StructRec {
                rec: self,
                expected: len,
                seen: 0,
                variant: false,
            })
        }
        fn serialize_struct_variant(
            self,
            name: &'static str,
            idx: u32,
            var: &'static str,
            len: usize,
        ) -> Result<Self::SerializeStructVariant, RecErr> {
            self.ev.push(Ev::StructVar(name, idx, var, len));
            Ok(StructRec {
                rec: self,
                expected: len,
                seen: 0,
                variant: true,
            })
        }
    }

    fn record<T: Serialize>(v: &T, hr: bool) -> Vec<Ev> {
        let mut r = Rec { hr, ev: Vec::new() };
        v.serialize(&mut r).expect("record events");
        r.ev
    }

    let usage: Usage = serde_json::from_value(json!({
        "prompt_tokens": 18,
        "completion_tokens": 9,
        "total_tokens": 27
    }))
    .unwrap();
    let logprobs = ChatLogProbs::Detailed {
        content: Some(vec![ChatLogProbsContent {
            token: "Hi".into(),
            logprob: -0.5,
            bytes: Some(vec![72, 105]),
            top_logprobs: vec![TopLogProb {
                token: "Hey".into(),
                logprob: -1.25,
                bytes: None,
            }],
        }]),
        refusal: Some(vec![ChatLogProbsContent {
            token: "No".into(),
            logprob: -0.125,
            bytes: None,
            top_logprobs: vec![],
        }]),
    };
    let logprobs_prod = ChatLogProbs::Detailed {
        content: Some(vec![ChatLogProbsContent {
            token: "Hi".into(),
            logprob: -0.5,
            bytes: None,
            top_logprobs: vec![TopLogProb {
                token: "Hey".into(),
                logprob: -1.25,
                bytes: Some(vec![72, 101, 121]),
            }],
        }]),
        refusal: None,
    };
    let logprobs_empty = ChatLogProbs::Detailed {
        content: None,
        refusal: None,
    };

    let responses = [
        ChatCompletionResponse {
            id: "chatcmpl-min".into(),
            object: "chat.completion".into(),
            created: 1_700_000_000,
            model: "m".into(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatCompletionMessage {
                    role: "assistant".into(),
                    content: Some("Hello!".into()),
                    refusal: None,
                    annotations: vec![],
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
                finish_reason: Some("stop".into()),
                matched_stop: None,
                hidden_states: None,
            }],
            usage: None,
            system_fingerprint: None,
            service_tier: "default".into(),
            prompt_text: None,
        },
        ChatCompletionResponse {
            id: "chatcmpl-empty".into(),
            object: "chat.completion".into(),
            created: 1_700_000_001,
            model: "m".into(),
            choices: vec![],
            usage: Some(usage.clone()),
            system_fingerprint: None,
            service_tier: "default".into(),
            prompt_text: None,
        },
        ChatCompletionResponse {
            id: "chatcmpl-full".into(),
            object: "chat.completion".into(),
            created: 1_700_000_002,
            model: "m".into(),
            choices: vec![
                ChatChoice {
                    index: 0,
                    message: ChatCompletionMessage {
                        role: "assistant".into(),
                        content: None,
                        refusal: Some("nope".into()),
                        annotations: vec![json!({"url": "https://example.com"})],
                        tool_calls: Some(vec![ToolCall {
                            id: "call_1".into(),
                            tool_type: "function".into(),
                            function: FunctionCallResponse {
                                name: "weather".into(),
                                arguments: Some(r#"{"city":"Boston"}"#.into()),
                            },
                        }]),
                        reasoning_content: Some("think".into()),
                    },
                    logprobs: Some(logprobs.clone()),
                    finish_reason: Some("tool_calls".into()),
                    matched_stop: Some(json!("</s>")),
                    hidden_states: Some(vec![0.25, -0.5]),
                },
                ChatChoice {
                    index: 1,
                    message: ChatCompletionMessage {
                        role: "assistant".into(),
                        content: Some("Hi".into()),
                        refusal: None,
                        annotations: vec![],
                        tool_calls: None,
                        reasoning_content: None,
                    },
                    logprobs: Some(logprobs_prod.clone()),
                    finish_reason: Some("stop".into()),
                    matched_stop: None,
                    hidden_states: None,
                },
                ChatChoice {
                    index: 2,
                    message: ChatCompletionMessage {
                        role: "assistant".into(),
                        content: Some(String::new()),
                        refusal: None,
                        annotations: vec![],
                        tool_calls: None,
                        reasoning_content: None,
                    },
                    logprobs: Some(logprobs_empty.clone()),
                    finish_reason: Some("stop".into()),
                    matched_stop: None,
                    hidden_states: None,
                },
            ],
            usage: Some(usage.clone()),
            system_fingerprint: Some("fp_1".into()),
            service_tier: "default".into(),
            prompt_text: Some("<|user|>hi".into()),
        },
    ];

    for resp in &responses {
        let derived = mirror_response(resp);
        assert_eq!(
            serde_json::to_string(resp).unwrap(),
            serde_json::to_string(&derived).unwrap()
        );
        assert_eq!(
            serde_json::to_vec(resp).unwrap(),
            serde_json::to_vec(&derived).unwrap()
        );
        assert_eq!(
            serde_json::to_string_pretty(resp).unwrap(),
            serde_json::to_string_pretty(&derived).unwrap()
        );
        assert_eq!(
            serde_json::to_value(resp).unwrap(),
            serde_json::to_value(&derived).unwrap()
        );
        for hr in [true, false] {
            assert_eq!(record(resp, hr), record(&derived, hr), "hr={hr}");
        }
    }

    let chunks = [
        ChatCompletionStreamResponse {
            id: "chatcmpl-s0".into(),
            object: "chat.completion.chunk".into(),
            created: 1_700_000_000,
            model: "m".into(),
            system_fingerprint: None,
            prompt_text: None,
            choices: vec![ChatStreamChoice {
                index: 0,
                delta: ChatMessageDelta {
                    role: None,
                    content: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                logprobs: None,
                finish_reason: None,
                matched_stop: None,
            }],
            usage: None,
        },
        ChatCompletionStreamResponse {
            id: "chatcmpl-s1".into(),
            object: "chat.completion.chunk".into(),
            created: 1_700_000_001,
            model: "m".into(),
            system_fingerprint: Some("fp_1".into()),
            prompt_text: Some("p".into()),
            choices: vec![],
            usage: Some(usage.clone()),
        },
        ChatCompletionStreamResponse {
            id: "chatcmpl-s2".into(),
            object: "chat.completion.chunk".into(),
            created: 1_700_000_002,
            model: "m".into(),
            system_fingerprint: Some("fp_2".into()),
            prompt_text: Some("prompt".into()),
            choices: vec![ChatStreamChoice {
                index: 0,
                delta: ChatMessageDelta {
                    role: Some("assistant".into()),
                    content: Some("Hello".into()),
                    tool_calls: Some(vec![ToolCallDelta {
                        index: 0,
                        id: Some("call_1".into()),
                        tool_type: Some("function".into()),
                        function: Some(FunctionCallDelta {
                            name: Some("weather".into()),
                            arguments: Some(r#"{"city":"Boston"}"#.into()),
                        }),
                    }]),
                    reasoning_content: Some("step".into()),
                },
                logprobs: Some(ChatLogProbs::Raw(json!({"tokens": ["Hello"]}))),
                finish_reason: Some("stop".into()),
                matched_stop: Some(json!(2)),
            }],
            usage: Some(usage.clone()),
        },
        ChatCompletionStreamResponse {
            id: "chatcmpl-s3".into(),
            object: "chat.completion.chunk".into(),
            created: 1_700_000_003,
            model: "m".into(),
            system_fingerprint: None,
            prompt_text: None,
            choices: vec![
                ChatStreamChoice {
                    index: 0,
                    delta: ChatMessageDelta {
                        role: None,
                        content: Some("Hi".into()),
                        tool_calls: None,
                        reasoning_content: None,
                    },
                    logprobs: Some(logprobs_prod),
                    finish_reason: None,
                    matched_stop: None,
                },
                ChatStreamChoice {
                    index: 1,
                    delta: ChatMessageDelta {
                        role: None,
                        content: None,
                        tool_calls: None,
                        reasoning_content: None,
                    },
                    logprobs: Some(logprobs_empty),
                    finish_reason: None,
                    matched_stop: None,
                },
                ChatStreamChoice {
                    index: 2,
                    delta: ChatMessageDelta {
                        role: None,
                        content: Some("No".into()),
                        tool_calls: None,
                        reasoning_content: None,
                    },
                    logprobs: Some(logprobs),
                    finish_reason: None,
                    matched_stop: None,
                },
            ],
            usage: Some(usage),
        },
    ];

    for chunk in &chunks {
        let derived = mirror_stream(chunk);
        assert_eq!(
            serde_json::to_string(chunk).unwrap(),
            serde_json::to_string(&derived).unwrap()
        );
        assert_eq!(
            serde_json::to_vec(chunk).unwrap(),
            serde_json::to_vec(&derived).unwrap()
        );
        assert_eq!(
            serde_json::to_string_pretty(chunk).unwrap(),
            serde_json::to_string_pretty(&derived).unwrap()
        );
        assert_eq!(
            serde_json::to_value(chunk).unwrap(),
            serde_json::to_value(&derived).unwrap()
        );
        for hr in [true, false] {
            assert_eq!(record(chunk, hr), record(&derived, hr), "hr={hr}");
        }
    }

    for mask in 0u8..16 {
        let delta = ChatMessageDelta {
            role: (mask & 1 != 0).then(|| "assistant".into()),
            content: (mask & 2 != 0).then(|| "tok".into()),
            tool_calls: (mask & 4 != 0).then(|| {
                vec![ToolCallDelta {
                    index: 0,
                    id: Some("c1".into()),
                    tool_type: Some("function".into()),
                    function: None,
                }]
            }),
            reasoning_content: (mask & 8 != 0).then(|| "r".into()),
        };
        let derived = DerivedDelta {
            role: delta.role.clone(),
            content: delta.content.clone(),
            tool_calls: delta.tool_calls.clone(),
            reasoning_content: delta.reasoning_content.clone(),
        };
        assert_eq!(
            serde_json::to_string(&delta).unwrap(),
            serde_json::to_string(&derived).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&delta).unwrap(),
            serde_json::to_value(&derived).unwrap()
        );
        for hr in [true, false] {
            assert_eq!(
                record(&delta, hr),
                record(&derived, hr),
                "mask={mask} hr={hr}"
            );
        }
    }
}

#[cfg(feature = "axum")]
#[test]
fn chat_message_direct_by_kind_matches_derived_across_all_roles_and_edges() {
    use axum::{body::Body, extract::FromRequest, http::Request};
    use openai_protocol::validated::ValidatedJson;
    use tokio::runtime::Builder;

    let runtime = Builder::new_current_thread().build().unwrap();
    let extract = |body: String| {
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(body))
            .unwrap();
        runtime.block_on(ValidatedJson::<ChatCompletionRequest>::from_request(
            req,
            &(),
        ))
    };

    let accepted = [
        ("m", r#"{"role":"user","content":"hello"}"#),
        ("m", r#"{"role":"user","content":"hello","name":"u1"}"#),
        (
            "m",
            r#"{"role":"user","content":"hello","name":null,"tools":null}"#,
        ),
        (
            "m",
            r#"{"role":"user","content":"hello","unknown":1,"unknown":2,"nested":{"a":[1,null]}}"#,
        ),
        ("m", r#"{"content":"role last","name":"u2","role":"user"}"#),
        (
            "m",
            r#"{"\u0072ole":"\u0075ser","\u0063ontent":"escaped","\u006eame":"n"}"#,
        ),
        (
            "m",
            r#"{"role":"user","content":[{"type":"text","text":"part"}]}"#,
        ),
        ("m", r#"{"role":"system","content":"be brief"}"#),
        ("m", r#"{"role":"system"}"#),
        (
            "m",
            r#"{"role":"system","name":"sys","content":"x","tools":null}"#,
        ),
        (
            "kimi-k3",
            r#"{"role":"system","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}"#,
        ),
        (
            "m",
            r#"{"tools":7,"role":"system","content":"x","extra":true}"#,
        ),
        ("m", r#"{"role":"assistant"}"#),
        (
            "m",
            r#"{"role":"assistant","content":"hi","refusal":null,"name":"a"}"#,
        ),
        (
            "m",
            r#"{"role":"assistant","content":null,"audio":{"id":"a1"},"function_call":{"name":"f","arguments":"{}"},"tools":{"k":1}}"#,
        ),
        (
            "m",
            r#"{"role":"assistant","reasoning_content":"why","reasoning":"why"}"#,
        ),
        (
            "m",
            r#"{"role":"assistant","reasoning_content":"","reasoning":"why"}"#,
        ),
        (
            "m",
            r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}"#,
        ),
        ("m", r#"{"role":"tool","content":"ok","tool_call_id":"c1"}"#),
        (
            "m",
            r#"{"tool_call_id":"c1","content":[{"type":"text","text":"p"}],"role":"tool","zz":1}"#,
        ),
        ("m", r#"["tool","result","c1"]"#),
        ("m", r#"{"role":"function","name":"fn1","content":"res"}"#),
        ("m", r#"{"role":"function","name":"fn1","content":null}"#),
        ("m", r#"{"role":"function","name":"fn1"}"#),
        ("m", r#"["function","text","f"]"#),
        ("m", r#"{"role":"developer","content":"rules","name":"d"}"#),
        (
            "kimi-k3",
            r#"{"role":"developer","content":"","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}"#,
        ),
        ("minimax-m3", r#"{"role":"root","content":"top"}"#),
        (
            "minimax-m3",
            r#"{"role":"root","content":"top","name":"r","current_date":"2026-12-21","current_location":"NYC"}"#,
        ),
        (
            "minimax-m3",
            r#"{"role":"root","content":"top","current_date":123,"current_location":true}"#,
        ),
        ("minimax-m3", r#"["root","r","n"]"#),
    ];

    for (model, msg) in accepted {
        let body = format!(r#"{{"model":"{model}","messages":[{msg}]}}"#);
        let mut derived: ChatCompletionRequest = serde_json::from_str(&body).unwrap();
        derived.normalize();
        let direct = extract(body)
            .unwrap_or_else(|_| panic!("direct read rejected {msg}"))
            .0;
        assert_eq!(
            serde_json::to_value(&direct.messages).unwrap(),
            serde_json::to_value(&derived.messages).unwrap(),
            "direct vs derived mismatch for {msg}"
        );
    }

    let refused = [
        r#"{"role":"nobody","content":"x"}"#,
        r#"{"content":"x","role":"nobody"}"#,
        r#"{"content":"x"}"#,
        "{}",
        r#"{"role":1,"content":"x"}"#,
        r#"{"role":null,"content":"x"}"#,
        r#"{"role":"user"}"#,
        r#"{"role":"user","content":5}"#,
        r#"{"role":"user","content":"a","content":"b"}"#,
        r#"{"role":"user","name":null,"name":null,"content":"a"}"#,
        r#"{"role":"user","tools":null,"tools":null,"content":"a"}"#,
        r#"{"role":"user","role":"user","content":"x"}"#,
        r#"{"content":"x","role":"user","role":"user"}"#,
        r#"{"role":"system","content":"a","content":"b"}"#,
        r#"{"role":"system","name":null,"name":null}"#,
        r#"{"role":"system","tools":null,"tools":null}"#,
        r#"{"role":"developer"}"#,
        r#"{"role":"developer","content":"a","content":"b"}"#,
        r#"{"role":"assistant","reasoning":"a","reasoning_content":"b"}"#,
        r#"{"role":"assistant","content":null,"content":null}"#,
        r#"{"role":"tool","content":"x"}"#,
        r#"{"role":"tool","tool_call_id":"c1"}"#,
        r#"{"role":"tool","content":"a","content":"b","tool_call_id":"c1"}"#,
        r#"{"role":"function","content":"x"}"#,
        r#"{"role":"root"}"#,
        r#"["user","x"]"#,
        r#"["system","x"]"#,
        r#"["assistant","x"]"#,
        r#"["developer","x"]"#,
        r#"["tool","only_one"]"#,
        r#"["tool","a","b","extra"]"#,
    ];

    for msg in refused {
        let body = format!(r#"{{"model":"m","messages":[{msg}]}}"#);
        assert!(
            serde_json::from_str::<ChatCompletionRequest>(&body).is_err(),
            "derived unexpectedly accepted {msg}"
        );
        assert!(extract(body).is_err(), "direct unexpectedly accepted {msg}");
    }
}

#[test]
fn chat_request_in_place_visitor_preserves_defaults_owned_keys_and_cross_loop_handoff() {
    // Minimal re-serialization pins every field's wire default in `wire_default_chat_request`.
    let minimal: ChatCompletionRequest =
        serde_json::from_str(r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#)
            .expect("minimal request deserializes");
    let min_val = serde_json::to_value(&minimal).unwrap();
    let mut keys: Vec<&str> = min_val
        .as_object()
        .expect("serialized object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(keys, vec!["logprobs", "messages", "model", "stream"]);
    assert_eq!(min_val["logprobs"], json!(false));
    assert_eq!(min_val["stream"], json!(false));

    // Rust `Default::default()` stays distinct from wire defaults.
    let rust_default = ChatCompletionRequest::default();
    assert!(!rust_default.skip_special_tokens);
    assert!(!rust_default.separate_reasoning);
    assert!(!rust_default.stream_reasoning);

    // Owned `Value` keys with an unknown key before any optional field exercise
    // `ChatRequestKeySeed::<true>::visit_string` and `lookup_optional_or_store_owned_chat_key`.
    let from_val: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "x_custom": 7,
        "temperature": 0.5
    }))
    .expect("from_value keys deserialize through visit_string");
    assert_eq!(from_val.model, "m");
    assert_eq!(from_val.messages.len(), 1);
    assert_eq!(from_val.temperature, Some(0.5));
    assert_eq!(from_val.other.get("x_custom"), Some(&json!(7)));

    // Duplicate required keys crossing from the fast loop into `finish_chat_request_with_optional_fields`
    // must be refused against the handed-off `seen` mask, and type errors after allocated fields still fail.
    for (body, expected_substr) in [
        (
            r#"{"model":"m","stream":true,"model":"m2","messages":[{"role":"user","content":"hi"}]}"#,
            "duplicate field `model`",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":1.0,"model":"m2"}"#,
            "duplicate field `model`",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":1.0,"messages":[]}"#,
            "duplicate field `messages`",
        ),
        (
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":"hot"}"#,
            "invalid type",
        ),
    ] {
        let err = serde_json::from_str::<ChatCompletionRequest>(body)
            .expect_err("invalid input must error");
        assert!(
            err.to_string().contains(expected_substr),
            "expected `{expected_substr}` in `{err}` for `{body}`"
        );
    }
}

#[test]
fn chat_cross_parameter_rules_ordering_tool_choice_and_profiles() {
    let parse_validate = |body: Value| {
        let mut req: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        req.normalize();
        req.validate()
    };

    let code_of = |body: Value| -> (String, Option<String>) {
        let errs = parse_validate(body).unwrap_err();
        let err = &errs.field_errors()["__all__"][0];
        let field = err
            .params
            .get("field")
            .and_then(Value::as_str)
            .map(str::to_owned);
        (err.code.to_string(), field)
    };

    for (key, value) in [("regex", "[a-z]+"), ("ebnf", "root ::= \"a\"")] {
        let mut body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}]
        });
        body[key] = json!(value);
        assert!(parse_validate(body).is_ok(), "a lone {key} is accepted");
    }

    assert_eq!(
        code_of(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "regex": "[a-z]+",
            "ebnf": "root ::= \"a\""
        })),
        ("multiple_constraints".to_string(), Some("ebnf".to_string()))
    );
    assert_eq!(
        code_of(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "regex": "[a-z]+",
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}}
        })),
        (
            "regex_conflicts_with_json".to_string(),
            Some("regex".to_string())
        )
    );
    assert_eq!(
        code_of(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "ebnf": "root ::= \"a\"",
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}}
        })),
        (
            "ebnf_conflicts_with_json".to_string(),
            Some("ebnf".to_string())
        )
    );

    assert_eq!(
        code_of(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "", "parameters": 123}}],
            "tool_choice": {"type": "function", "function": {"name": "missing"}}
        })),
        (
            "empty_string".to_string(),
            Some("tools[0].function.name".to_string())
        )
    );
    assert_eq!(
        code_of(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": 123}}],
            "tool_choice": {"type": "function", "function": {"name": "missing"}}
        })),
        (
            "tool_choice_function_not_found".to_string(),
            Some("tool_choice".to_string())
        )
    );
    assert_eq!(
        code_of(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": 123}}],
            "tool_choice": "auto"
        })),
        (
            "invalid_type".to_string(),
            Some("tools[0].function.parameters".to_string())
        )
    );

    let normalized = |body: Value| {
        let mut req: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        req.normalize();
        serde_json::to_value(&req).unwrap()
    };
    let user = json!([{"role": "user", "content": "hi"}]);
    let tools = json!([{"type": "function", "function": {"name": "f"}}]);
    assert_eq!(
        normalized(json!({"model": "m", "messages": user, "tools": tools}))["tool_choice"],
        "auto",
        "non-empty tools default tool_choice to auto"
    );
    assert_eq!(
        normalized(json!({"model": "m", "messages": user, "tools": []}))["tool_choice"],
        "none",
        "empty tools default tool_choice to none"
    );
    assert!(
        normalized(json!({"model": "m", "messages": user}))
            .get("tool_choice")
            .is_none(),
        "absent tools leave tool_choice unset"
    );

    for choice in ["none", "auto"] {
        parse_validate(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": choice
        }))
        .unwrap();
    }
    assert_eq!(
        code_of(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": "required"
        })),
        (
            "tool_choice_requires_tools".to_string(),
            Some("tool_choice".to_string())
        )
    );

    for (model, expects_ok) in [
        ("MiniMax-M3", true),
        ("m", false),
        ("gpt-4o", false),
        ("kimi-k3", false),
        ("glm-5.3-flash", false),
        ("deepseek-v4-pro", false),
    ] {
        let res = parse_validate(json!({
            "model": model,
            "messages": [{"role": "root", "content": "top"}, {"role": "user", "content": "hi"}]
        }));
        assert_eq!(res.is_ok(), expects_ok, "root message under {model}");
        if !expects_ok {
            assert_eq!(
                res.unwrap_err().field_errors()["__all__"][0].code,
                "invalid_role"
            );
        }
    }

    assert_eq!(
        code_of(json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 10,
            "max_completion_tokens": 20
        }))
        .0,
        "invalid_parameter_combination"
    );
    assert_eq!(
        code_of(json!({
            "model": "deepseek-v4-pro",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"thinking": "yes"}
        }))
        .0,
        "invalid_thinking_override"
    );
}

#[test]
fn tool_choice_direct_deserialize_covers_strings_objects_fallbacks_and_refusals() {
    use openai_protocol::common::{ToolChoice, ToolChoiceValue, ToolReference};

    for (raw, expected) in [
        (r#""auto""#, "\"auto\""),
        (r#""\u0061uto""#, "\"auto\""),
        (r#""required""#, "\"required\""),
        (r#""none""#, "\"none\""),
        (r#"{"auto":null}"#, "\"auto\""),
        (r#"{"\u0061uto":null}"#, "\"auto\""),
        (r#"{"required":null}"#, "\"required\""),
        (r#"{"none":null}"#, "\"none\""),
        (
            r#"{"auto":null,"type":"function","function":{"name":"get_weather"}}"#,
            r#"{"type":"function","function":{"name":"get_weather"}}"#,
        ),
        (
            r#"{"type":"function","function":{"name":"get_weather"}}"#,
            r#"{"type":"function","function":{"name":"get_weather"}}"#,
        ),
        (
            r#"{"function":{"name":"get_weather","extra":1},"type":"function","mode":99}"#,
            r#"{"type":"function","function":{"name":"get_weather"}}"#,
        ),
        (
            r#"{"type":"function","function":["get_weather"]}"#,
            r#"{"type":"function","function":{"name":"get_weather"}}"#,
        ),
        (
            r#"{"type":"function","function":{"name":"a"},"allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"b"}}]}}"#,
            r#"{"type":"function","function":{"name":"a"}}"#,
        ),
        (
            r#"{"type":"function","function":123,"allowed_tools":{"mode":"auto","tools":[]}}"#,
            r#"{"type":"function","allowed_tools":{"mode":"auto","tools":[]}}"#,
        ),
        (
            r#"{"type":"function","function":{"name":"a"},"function":{"name":"b"},"allowed_tools":{"mode":"required","tools":[{"type":"file_search"}]}}"#,
            r#"{"type":"function","allowed_tools":{"mode":"required","tools":[{"type":"file_search"}]}}"#,
        ),
        (
            r#"{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","name":"a"},{"type":"function"},{"type":"function","name":"c"}]},"mode":"required","tools":[{"type":"function","name":"b"}]}"#,
            r#"{"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"function","function":{"name":"b"}}]}}"#,
        ),
        (
            r#"{"type":"allowed_tools","allowed_tools":"bad","mode":"auto","tools":[{"type":"function","name":"w"}]}"#,
            r#"{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"w"}}]}}"#,
        ),
        (
            r#"{"type":"allowed_tools","allowed_tools":["required",[["function","w"],[2]]] }"#,
            r#"{"type":"allowed_tools","allowed_tools":{"mode":"required","tools":[{"type":"function","function":{"name":"w"}},{"type":"file_search"}]}}"#,
        ),
    ] {
        let parsed: ToolChoice = serde_json::from_str(raw).expect(raw);
        assert_eq!(serde_json::to_string(&parsed).unwrap(), expected, "{raw}");
    }

    assert!(matches!(
        serde_json::from_str::<ToolChoice>(r#""auto""#).unwrap(),
        ToolChoice::Value(ToolChoiceValue::Auto)
    ));
    assert!(matches!(
        serde_json::from_str::<ToolChoice>(
            r#"{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"mcp","server_label":"s","name":null}]}}"#
        )
        .unwrap(),
        ToolChoice::AllowedTools { tools, .. } if matches!(tools.as_slice(), [ToolReference::Mcp { server_label, name: None }] if server_label == "s")
    ));

    for bad in [
        r#""AUTO""#,
        "null",
        "true",
        "0",
        "[]",
        r#"["function",{"name":"f"}]"#,
        "{}",
        r#"{"auto":1}"#,
        r#"{"auto":null,"extra":1}"#,
        r#"{"auto":null,"auto":null}"#,
        r#"{"type":"function","type":"function","function":{"name":"f"}}"#,
        r#"{"type":"function","function":{"name":"a","name":"b"}}"#,
        r#"{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":0,"function":{"name":"f"}}]}}"#,
    ] {
        let err = serde_json::from_str::<ToolChoice>(bad).unwrap_err();
        assert!(!err.is_syntax(), "{bad}: {err}");
        assert_eq!(
            err.to_string(),
            "data did not match any variant of untagged enum ToolChoice",
            "{bad}"
        );
    }

    for malformed in [
        r#"{"type":"function","function":{"name":"f"},"extra":BAD}"#,
        r#"{"type":1,"extra":BAD}"#,
        r#"{"type":"function","function":{"name":"f","zz":"\udc00"}}"#,
        r#"{"type":"function","function":{"name":"f"},"zz":"\udc00"}"#,
        r#"{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[],"zz":"\udc00"}}"#,
        r#"["auto","\udc00"]"#,
    ] {
        let err = serde_json::from_str::<ToolChoice>(malformed).unwrap_err();
        assert!(err.is_syntax(), "{malformed}: {err}");
    }

    for overflow_in_ref in [
        r#"{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"f"},"x":1e400}]},"mode":"auto","tools":[]}"#,
        r#"{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[["function",{"name":"f"},1e400]]},"mode":"auto","tools":[]}"#,
    ] {
        let err = serde_json::from_str::<ToolChoice>(overflow_in_ref).unwrap_err();
        assert!(err.is_syntax(), "{overflow_in_ref}: {err}");
        assert!(
            err.to_string().contains("number out of range"),
            "{overflow_in_ref}: {err}"
        );
    }
}

#[test]
fn function_direct_deserialize_covers_fields_extras_nulls_duplicates_and_paths() {
    use openai_protocol::common::Function;

    let f: Function = serde_json::from_str(
        r#"{"vendor_a":1,"strict":true,"parameters":{"type":"object"},"description":"d","name":"f","vendor_a":2,"\u0065xt_b":"ok"}"#,
    )
    .unwrap();
    assert_eq!(f.name, "f");
    assert_eq!(f.description.as_deref(), Some("d"));
    assert_eq!(f.parameters, Some(json!({"type": "object"})));
    assert_eq!(f.strict, Some(true));
    assert_eq!(f.extra.len(), 2);
    assert_eq!(
        f.extra.keys().map(String::as_str).collect::<Vec<_>>(),
        vec!["vendor_a", "ext_b"]
    );
    assert_eq!(f.extra.get("vendor_a"), Some(&json!(2)));
    assert_eq!(f.extra.get("ext_b"), Some(&json!("ok")));

    let null_params: Function = serde_json::from_str(
        r#"{"\u006eame":"f","description":null,"parameters":null,"strict":null}"#,
    )
    .unwrap();
    assert_eq!(null_params.name, "f");
    assert_eq!(null_params.description, None);
    assert_eq!(null_params.parameters, None);
    assert_eq!(null_params.strict, None);
    assert!(null_params.extra.is_empty());

    let empty_params: Function = serde_json::from_str(r#"{"name":"f","parameters":{}}"#).unwrap();
    assert_eq!(empty_params.parameters, Some(json!({})));

    for (bad, needle) in [
        ("{}", "missing field `name`"),
        (r#"{"name":"a","name":"b"}"#, "duplicate field `name`"),
        (
            r#"{"name":"a","description":null,"description":null}"#,
            "duplicate field `description`",
        ),
        (
            r#"{"name":"a","parameters":null,"parameters":null}"#,
            "duplicate field `parameters`",
        ),
        (
            r#"{"name":"a","strict":null,"strict":null}"#,
            "duplicate field `strict`",
        ),
        (r#"["f",null,null,null]"#, "expected struct Function"),
        ("123", "expected struct Function"),
    ] {
        let err = serde_json::from_str::<Function>(bad).unwrap_err();
        assert!(
            err.to_string().contains(needle),
            "{bad}: expected {needle:?}, got {err}"
        );
    }

    let from_val: Function = serde_json::from_value(json!({
        "name": "g",
        "parameters": null,
        "response": {"type": "string"}
    }))
    .unwrap();
    assert_eq!(from_val.name, "g");
    assert_eq!(from_val.parameters, None);
    assert_eq!(
        from_val.extra.get("response"),
        Some(&json!({"type": "string"}))
    );
}

#[cfg(feature = "axum")]
#[test]
fn chat_normalize_and_validate_single_pass_generic_and_field_parity() {
    use axum::{body::Body, extract::FromRequest, http::Request};
    use openai_protocol::validated::ValidatedJson;
    use tokio::runtime::Builder;

    let runtime = Builder::new_current_thread().build().unwrap();
    let extract = |body: &Value| {
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(body).unwrap()))
            .unwrap();
        runtime.block_on(ValidatedJson::<ChatCompletionRequest>::from_request(
            req,
            &(),
        ))
    };

    // Populated valid optional fields (including 18-entry logit_bias exercising HashSet branch).
    let mut big_bias = serde_json::Map::new();
    for i in 0..18 {
        big_bias.insert(i.to_string(), json!(0.5));
    }
    let populated = json!({
        "model": "m",
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
        "frequency_penalty": -1.5,
        "presence_penalty": 1.5,
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": -1,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "max_tokens": 64,
        "max_completion_tokens": 128,
        "min_tokens": 4,
        "n": 2,
        "logprobs": true,
        "top_logprobs": 5,
        "stream": true,
        "stream_options": {"include_usage": true},
        "verbosity": "medium",
        "stop": ["END", "STOP"],
        "logit_bias": Value::Object(big_bias)
    });
    assert!(extract(&populated).is_ok());

    // Foreign extension beside root message under Generic: extension stripped, root still refused.
    let tool =
        json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    for msgs in [
        json!([{"role": "system", "content": "s", "tools": tool}, {"role": "root", "content": "r"}]),
        json!([{"role": "root", "content": "r"}, {"role": "system", "content": "s", "tools": tool}]),
    ] {
        let body = json!({"model": "m", "messages": msgs});
        assert!(extract(&body).is_err());
        let mut req: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        req.normalize();
        assert_eq!(
            req.validate().unwrap_err().field_errors()["__all__"][0].code,
            "invalid_role"
        );
    }

    // Foreign extension alone under Generic is stripped and accepted.
    let stripped = extract(&json!({
        "model": "m",
        "messages": [{"role": "system", "content": "s", "tools": tool}, {"role": "user", "content": "hi"}]
    }))
    .expect("foreign extension stripped on Generic")
    .0;
    assert_eq!(
        serde_json::to_value(&stripped.messages[0])
            .unwrap()
            .get("tools"),
        None
    );

    // Invalid field error takes precedence over root-role cross-parameter error.
    let both = json!({
        "model": "m",
        "messages": [{"role": "root", "content": "r"}],
        "temperature": 99.0
    });
    assert!(extract(&both).is_err());
    let mut both_req: ChatCompletionRequest = serde_json::from_value(both).unwrap();
    both_req.normalize();
    let errs = both_req.validate().unwrap_err();
    assert!(errs.field_errors().contains_key("temperature"));
    assert!(!errs.field_errors().contains_key("__all__"));

    // Spot-check invalid scalar & custom fields hit the exact cold error collector.
    for (field, patch) in [
        ("frequency_penalty", json!({"frequency_penalty": 3.0})),
        ("presence_penalty", json!({"presence_penalty": -3.0})),
        ("temperature", json!({"temperature": -0.1})),
        ("top_p", json!({"top_p": 0.0})),
        ("top_k", json!({"top_k": 0})),
        ("min_p", json!({"min_p": 1.5})),
        ("repetition_penalty", json!({"repetition_penalty": 2.5})),
        ("max_tokens", json!({"max_tokens": 0})),
        ("max_completion_tokens", json!({"max_completion_tokens": 0})),
        ("n", json!({"n": 0})),
        (
            "top_logprobs",
            json!({"logprobs": true, "top_logprobs": 21}),
        ),
        ("verbosity", json!({"verbosity": "loud"})),
        ("stop", json!({"stop": ""})),
        ("logit_bias", json!({"logit_bias": {"01": 1.0, "1": 2.0}})),
        ("logit_bias", json!({"logit_bias": {"abc": 1.0}})),
        ("logit_bias", json!({"logit_bias": {"1": 101.0}})),
    ] {
        let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        for (k, v) in patch.as_object().unwrap() {
            body[k] = v.clone();
        }
        assert!(extract(&body).is_err(), "ValidatedJson must refuse {field}");
        let mut req: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        req.normalize();
        assert!(
            req.validate()
                .unwrap_err()
                .field_errors()
                .contains_key(field),
            "validate must name {field}"
        );
    }

    // All five vendor profiles accept valid requests through normalize_and_validate.
    for (model, msgs) in [
        ("gpt-4o", json!([{"role": "user", "content": "hi"}])),
        (
            "kimi-k3",
            json!([{"role": "system", "content": "", "tools": tool}, {"role": "user", "content": "hi"}]),
        ),
        (
            "MiniMax-M3",
            json!([{"role": "root", "content": "r"}, {"role": "user", "content": "hi"}]),
        ),
        ("glm-5.3-flash", json!([{"role": "user", "content": "hi"}])),
        (
            "deepseek-v4-pro",
            json!([{"role": "user", "content": "hi"}]),
        ),
    ] {
        assert!(
            extract(&json!({"model": model, "messages": msgs})).is_ok(),
            "vendor profile {model} must accept valid request"
        );
    }
}

#[cfg(feature = "axum")]
#[test]
fn resolved_chat_extractor_applies_vendor_profiles_for_empty_aliased_and_shadowed_models() {
    use std::sync::Arc;

    use axum::{
        body::{to_bytes, Body},
        http::{Request, StatusCode},
        response::Response,
    };
    use openai_protocol::{
        chat::ChatMessage,
        profile::ProviderProfile,
        validated::{
            extract_resolved_chat, parameter_rejection, ChatIngressResolver, ChatModelResolution,
            ResolvedChatJson,
        },
    };

    #[derive(Clone)]
    struct StubResolver {
        needs_lookup: bool,
        sole_model: Option<String>,
        canonical: Option<(String, String)>,
        direct_served: Option<String>,
    }

    impl ChatIngressResolver for StubResolver {
        fn needs_model_lookup(&self) -> bool {
            self.needs_lookup
        }

        fn resolve_empty_model(&self, _omitted: bool) -> Result<String, Response> {
            self.sole_model.clone().ok_or_else(|| {
                parameter_rejection(
                    "missing_required_parameter",
                    "model",
                    "model is required when multiple models are served",
                )
            })
        }

        fn resolve_model(&self, model: &str) -> ChatModelResolution {
            if let Some((alias, target)) = &self.canonical {
                if alias == model {
                    return ChatModelResolution {
                        canonical: Some(Arc::from(target.as_str())),
                        direct_served: false,
                    };
                }
            }
            if self.direct_served.as_deref() == Some(model) {
                return ChatModelResolution {
                    canonical: None,
                    direct_served: true,
                };
            }
            ChatModelResolution::default()
        }
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("runtime");
    let run =
        |resolver: StubResolver, body: Value| -> Result<ResolvedChatJson, (StatusCode, Value)> {
            let req = Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request");
            rt.block_on(extract_resolved_chat(req, resolver))
                .map_err(|resp| {
                    let status = resp.status();
                    let bytes = rt.block_on(to_bytes(resp.into_body(), usize::MAX)).unwrap();
                    (status, serde_json::from_slice(&bytes).unwrap())
                })
        };

    let kimi_tool = json!([{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]);

    let kimi_sole = StubResolver {
        needs_lookup: false,
        sole_model: Some("moonshotai/Kimi-K3".to_string()),
        canonical: None,
        direct_served: Some("moonshotai/Kimi-K3".to_string()),
    };
    for body in [
        json!({"model": "", "messages": [{"role": "system", "content": "", "tools": kimi_tool}, {"role": "user", "content": "hi"}]}),
        json!({"model": "   ", "messages": [{"role": "system", "content": "", "tools": kimi_tool}, {"role": "user", "content": "hi"}]}),
        json!({"messages": [{"role": "system", "content": "", "tools": kimi_tool}, {"role": "user", "content": "hi"}]}),
    ] {
        let ResolvedChatJson(req, _) = run(kimi_sole.clone(), body).expect("sole Kimi K3 accepts");
        assert_eq!(req.model, "moonshotai/Kimi-K3");
        assert_eq!(req.temperature, Some(1.0));
        assert_eq!(req.top_p, Some(0.95));
        assert!(matches!(
            &req.messages[0],
            ChatMessage::System { ext, .. } if ext.tools.is_some()
        ));
    }
    let (status, err) = run(
        kimi_sole,
        json!({"model": "", "messages": [{"role": "user", "content": "hi"}], "top_p": 0.8}),
    )
    .err()
    .expect("K3 rejects top_p 0.8");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "top_p_not_allowed");

    let minimax_card = StubResolver {
        needs_lookup: true,
        sole_model: None,
        canonical: Some(("card-alias/fast".to_string(), "MiniMax-M2".to_string())),
        direct_served: None,
    };
    let ResolvedChatJson(req, res) = run(
        minimax_card,
        json!({
            "model": "card-alias/fast",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "root", "content": "rules"}
            ]
        }),
    )
    .expect("card alias of MiniMax accepts root");
    assert_eq!(res.canonical.as_deref(), Some("MiniMax-M2"));
    assert!(matches!(&req.messages[0], ChatMessage::Root { .. }));

    let flash_card = StubResolver {
        needs_lookup: true,
        sole_model: None,
        canonical: Some((
            "card-alias/flash-fast".to_string(),
            "zai-org/GLM-5.3-Flash".to_string(),
        )),
        direct_served: None,
    };
    let ResolvedChatJson(req, _) = run(
        flash_card,
        json!({
            "model": "card-alias/flash-fast",
            "messages": [{"role": "user", "content": "hi"}],
            "do_sample": false,
            "reasoning_effort": "minimal"
        }),
    )
    .expect("card alias of GLM-5.3-Flash accepts");
    assert_eq!(req.temperature, Some(0.0));
    assert_eq!(req.top_p, Some(1.0));
    assert_eq!(req.top_k, Some(1));
    assert_eq!(req.reasoning_effort.as_deref(), Some("low"));
    assert!(ProviderProfile::Zai.supports_chat_tool_references_for(&req));

    const SHADOWED_GPT: &str = "shadowed-ingress/gpt-5.4";
    const SHADOWED_K31: &str = "shadowed-ingress/kimi-k3.1";
    ProviderProfile::register_model_aliases([
        (SHADOWED_GPT, "deepseek-v4-pro"),
        (SHADOWED_K31, "moonshotai/Kimi-K3"),
    ]);
    let shadowed_gpt = StubResolver {
        needs_lookup: true,
        sole_model: None,
        canonical: None,
        direct_served: Some(SHADOWED_GPT.to_string()),
    };
    let ResolvedChatJson(req, _) = run(
        shadowed_gpt,
        json!({
            "model": SHADOWED_GPT,
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "ultra"
        }),
    )
    .expect("directly served gpt-5.4 ignores DeepSeek alias");
    assert_eq!(req.reasoning_effort.as_deref(), Some("ultra"));

    let shadowed_k31 = StubResolver {
        needs_lookup: true,
        sole_model: None,
        canonical: None,
        direct_served: Some(SHADOWED_K31.to_string()),
    };
    let ResolvedChatJson(_, _) = run(
        shadowed_k31,
        json!({
            "model": SHADOWED_K31,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "effort": "medium"}
        }),
    )
    .expect("directly served K3.1 accepts medium despite shadowed K3 alias");

    let multi = StubResolver {
        needs_lookup: false,
        sole_model: None,
        canonical: None,
        direct_served: None,
    };
    let (status, err) = run(
        multi.clone(),
        json!({"messages": [{"role": "user", "content": "hi"}]}),
    )
    .err()
    .expect("multiple models refuse omitted model");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "missing_required_parameter");
    assert_eq!(err["error"]["param"], "model");

    let (status, err) = run(multi.clone(), json!({}))
        .err()
        .expect("empty object still reports missing messages first");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "missing_required_parameter");
    assert_eq!(err["error"]["param"], "messages");

    let (status, err) = run(
        multi,
        json!({"model": null, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .err()
    .expect("null model is invalid_type");
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "invalid_type");
    assert_eq!(err["error"]["param"], "model");
}
