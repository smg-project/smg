use openai_protocol::{
    chat::{ChatCompletionRequest, ChatMessage},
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

/// The three rules the public API answers with the bound crossed: the code
/// names it (`error.code`), the field is the param, as the gateway's own
/// range and length rules already do.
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

/// An assistant message with the given reasoning keys: `reasoning_content`,
/// `reasoning`, or both.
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

/// Issue #5092: an agent client sends the model's reasoning under both keys.
/// A serde alias between the two keys refused the message as a duplicate field.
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
        // An empty text does not count and cannot disagree.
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
    // Opens with serde's words, so the public code is `invalid_value`. The
    // HTTP path to the message is tested in `validated.rs`.
    assert!(
        error.starts_with("invalid value: `reasoning_content` and `reasoning` disagree"),
        "{error}"
    );
}

/// A repeated reasoning key is refused, as a repeated key of any other field
/// of the message is. A raw body, because `json!` cannot hold a repeated key.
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
    // The reasoning reader takes only its two keys, so the Kimi extension
    // still reads `tools`.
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

/// The object schemas in `value` whose `role` constant is `role`.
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

/// The published schema, the source of the generated clients, keeps
/// `reasoning_content` on the assistant message. It shows neither the
/// `reasoning` key (input only, as before) nor the Rust field name.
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

/// A replayed assistant turn keeps its refusal, its audio reference and its
/// deprecated function call when the request is written back for an upstream.
/// The crate dropped all three while reading the message, so a provider
/// received a refused turn as a bare `{"role": "assistant"}`.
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

/// The public API requires an audio reference's id and a function call's
/// name: a turn that carries either without it is refused while the request
/// is read, where the crate used to drop the key unread.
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

/// An assistant turn without them is written back as before: none of the
/// three keys appears, not even as a null.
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

/// The published schema names the three fields on the assistant message, so
/// the generated clients can send them.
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

/// A `json_schema` response format keeps its description when the request is
/// written back for an upstream; the crate dropped it while reading the
/// format. Without one, the format is written as before.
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

/// Under every provider profile, a request that sends the deprecated
/// `functions` and `function_call` normalizes to exactly the request that
/// sends `tools` and the matching `tool_choice`. That holds with one tool, an
/// empty list or none, and for `none`, `auto`, a named function or no choice.
/// `normalize` migrates the deprecated fields before the profile's rewrites,
/// so a profile rule reads the tools and the choice in one spelling. No
/// profile reads these fields yet, so the old order, the migration after the
/// profile, passes too. It pins the order that profile rules reading the
/// tools rely on.
#[test]
fn deprecated_tool_fields_normalize_as_their_replacements_under_every_profile() {
    let get_time = json!({"name": "get_time", "parameters": {"type": "object", "properties": {}}});
    // Each deprecated spelling beside its replacement. `None` sends neither.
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
