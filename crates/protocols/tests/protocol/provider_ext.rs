//! Provider extension fields must survive the HTTP router's
//! deserialize→serialize round trip, and tool_choice validation must
//! accept "auto"/"none" without tools.

use std::borrow::Cow;

use openai_protocol::{
    chat::{ChatCompletionRequest, ChatMessage},
    common::{ImageUrl, ToolChoice, ToolChoiceValue, VideoUrl},
    validated::Normalizable,
};
use serde_json::{json, Value};
use validator::Validate;

#[expect(clippy::expect_used, reason = "test helper")]
fn roundtrip(value: Value) -> Value {
    let req: ChatCompletionRequest = serde_json::from_value(value).expect("request deserializes");
    serde_json::to_value(&req).expect("request serializes")
}

#[test]
fn image_url_preserves_max_long_side_pixel() {
    let image: ImageUrl = serde_json::from_value(json!({
        "url": "data:image/png;base64,AAAA",
        "detail": "high",
        "max_long_side_pixel": 448
    }))
    .unwrap();
    assert_eq!(image.max_long_side_pixel, Some(448));

    let out = serde_json::to_value(&image).unwrap();
    assert_eq!(out["max_long_side_pixel"], json!(448));
    assert_eq!(out["detail"], json!("high"));
}

#[test]
fn video_url_preserves_sizing_and_fps() {
    let video: VideoUrl = serde_json::from_value(json!({
        "url": "https://example.com/clip.mp4",
        "max_long_side_pixel": 896,
        "fps": 2.5
    }))
    .unwrap();
    assert_eq!(video.max_long_side_pixel, Some(896));
    assert_eq!(video.fps, Some(2.5));

    let out = serde_json::to_value(&video).unwrap();
    assert_eq!(out["max_long_side_pixel"], json!(896));
    assert_eq!(out["fps"], json!(2.5));
}

#[test]
fn media_parts_without_ext_stay_wire_identical() {
    let image: ImageUrl = serde_json::from_value(json!({"url": "u"})).unwrap();
    let out = serde_json::to_value(&image).unwrap();
    assert_eq!(out, json!({"url": "u"}));

    let video: VideoUrl = serde_json::from_value(json!({"url": "v"})).unwrap();
    let out = serde_json::to_value(&video).unwrap();
    assert_eq!(out, json!({"url": "v"}));
}

#[test]
fn system_message_preserves_dynamic_tools() {
    let request = json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "system", "content": "", "tools": [
                {"type": "function", "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }}
            ]},
            {"role": "user", "content": "what is the weather in beijing?"}
        ],
        "tool_choice": "required"
    });
    let out = roundtrip(request);

    let system = &out["messages"][0];
    assert_eq!(system["role"], json!("system"));
    assert_eq!(
        system["tools"][0]["function"]["name"],
        json!("get_weather"),
        "dynamic tools must survive the round trip: {system}"
    );
}

#[test]
fn system_message_without_tools_has_no_tools_key() {
    let out = roundtrip(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"}
        ]
    }));
    let system = out["messages"][0].as_object().unwrap();
    assert!(!system.contains_key("tools"));
}

#[test]
fn parsed_system_message_exposes_dynamic_tools() {
    let msg: ChatMessage = serde_json::from_value(json!({
        "role": "system",
        "content": "",
        "tools": [{"type": "function", "function": {"name": "get_time"}}]
    }))
    .unwrap();
    match msg {
        ChatMessage::System { ext, .. } => {
            let tools = ext.tools.expect("tools parsed");
            let tools = tools.typed().expect("declaration parsed as tools");
            assert_eq!(tools.len(), 1);
            assert_eq!(tools[0].function.name, "get_time");
        }
        other => panic!("expected system message, got {other:?}"),
    }
}

#[expect(clippy::expect_used, reason = "test helper")]
fn request_with_tool_choice(tool_choice: ToolChoice) -> ChatCompletionRequest {
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "kimi-k3",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("request deserializes");
    req.tool_choice = Some(tool_choice);
    req
}

#[test]
fn tool_choice_auto_and_none_valid_without_tools() {
    for value in [ToolChoiceValue::Auto, ToolChoiceValue::None] {
        let req = request_with_tool_choice(ToolChoice::Value(value));
        assert!(
            req.validate().is_ok(),
            "{:?} must not require tools",
            req.tool_choice
        );
    }
}

#[test]
fn tool_choice_required_and_function_still_require_tools() {
    let required = request_with_tool_choice(ToolChoice::Value(ToolChoiceValue::Required));
    assert!(required.validate().is_err());

    let named: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "kimi-k3",
        "messages": [{"role": "user", "content": "hi"}],
        "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
    }))
    .expect("request deserializes");
    assert!(named.validate().is_err());
}

#[test]
fn tool_choice_required_valid_with_only_dynamic_tools() {
    for role in ["system", "developer"] {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "kimi-k3",
            "messages": [
                {"role": role, "content": "", "tools": [
                    {"type": "function", "function": {"name": "get_weather"}}
                ]},
                {"role": "user", "content": "weather in beijing?"}
            ],
            "tool_choice": "required"
        }))
        .expect("request deserializes");
        assert!(
            req.validate().is_ok(),
            "dynamic tools on {role} must satisfy tool_choice=required"
        );
    }
}

#[test]
fn system_message_without_content_defaults_to_empty() {
    let msg: ChatMessage = serde_json::from_value(json!({
        "role": "system",
        "tools": [{"type": "function", "function": {"name": "get_weather"}}]
    }))
    .expect("tools-only system message deserializes");
    match msg {
        ChatMessage::System { content, ext, .. } => {
            assert_eq!(content.to_simple_string(), "");
            assert!(ext.tools.is_some());
        }
        other => panic!("expected system message, got {other:?}"),
    }
}

#[expect(clippy::expect_used, reason = "test helper")]
fn request_with_tools_on_role(model: &str, role: &str) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": model,
        "messages": [
            {"role": role, "content": "hi", "tools": [
                {"type": "function", "function": {"name": "get_weather"}}
            ]},
            {"role": "user", "content": "hello"}
        ]
    }))
    .expect("request deserializes")
}

/// Every validation error code the request produced, schema-level ones included.
fn error_codes(req: &ChatCompletionRequest) -> Vec<String> {
    match req.validate() {
        Ok(()) => Vec::new(),
        Err(errors) => errors
            .field_errors()
            .values()
            .flat_map(|errs| errs.iter().map(|e| e.code.to_string()))
            .collect(),
    }
}

#[test]
fn kimi_profile_rejects_tools_on_user_and_assistant() {
    for role in ["user", "assistant"] {
        let mut req = request_with_tools_on_role("kimi-k3", role);
        req.normalize();
        assert!(
            error_codes(&req).contains(&"tools_role_restricted".to_string()),
            "kimi profile must reject tools on role {role} with its own code, got {:?}",
            error_codes(&req)
        );
    }
}

#[test]
fn non_kimi_models_ignore_message_tools_of_any_shape() {
    // The capture is raw JSON, so a malformed value on a role that only the
    // Kimi profile inspects is dropped as before rather than failing parsing.
    for model in ["gpt-4o-mini", "MiniMax-M3"] {
        for role in ["user", "assistant", "system", "developer"] {
            for tools in [json!({"name": "x"}), json!([{}]), json!("x"), json!(null)] {
                let mut req: ChatCompletionRequest = serde_json::from_value(json!({
                    "model": model,
                    "messages": [{"role": role, "content": "hi", "tools": tools}]
                }))
                .unwrap_or_else(|e| panic!("{model}/{role}/{tools}: {e}"));
                req.normalize();
                assert!(req.validate().is_ok(), "{model}/{role}/{tools}");
                let out = serde_json::to_value(&req).expect("serializes");
                assert!(
                    out["messages"][0].get("tools").is_none(),
                    "{model}/{role}/{tools}"
                );
            }
        }
    }
}

#[test]
fn kimi_profile_treats_null_tools_as_absent() {
    for role in ["user", "assistant", "system", "developer"] {
        let mut req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "kimi-k3",
            "messages": [{"role": role, "content": "hi", "tools": null}]
        }))
        .expect("request deserializes");
        req.normalize();
        assert!(req.validate().is_ok(), "{role}: {:?}", error_codes(&req));
    }
}

#[test]
fn kimi_profile_rejects_malformed_tools_on_system_and_developer() {
    for role in ["system", "developer"] {
        for tools in [json!({"name": "x"}), json!([{}]), json!("x")] {
            let mut req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "kimi-k3",
                "messages": [{"role": role, "content": "", "tools": tools}]
            }))
            .expect("request deserializes");
            req.normalize();
            assert!(
                error_codes(&req).contains(&"tools_malformed".to_string()),
                "{role}/{tools}: {:?}",
                error_codes(&req)
            );
        }
    }
}

#[test]
fn kimi_profile_rejects_tools_of_any_shape_on_user_and_assistant() {
    for role in ["user", "assistant"] {
        for tools in [json!({"name": "x"}), json!([{}]), json!("x"), json!([])] {
            let mut req: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "kimi-k3",
                "messages": [{"role": role, "content": "hi", "tools": tools}]
            }))
            .expect("request deserializes");
            req.normalize();
            assert!(
                error_codes(&req).contains(&"tools_role_restricted".to_string()),
                "{role}/{tools}: {:?}",
                error_codes(&req)
            );
        }
    }
}

#[test]
fn kimi_profile_allows_tools_on_developer_like_system() {
    // `developer` supersedes `system` in the OpenAI spec, and the verifier
    // has no case for it, so it follows the system rule.
    let req = kimi_request(json!([declaring(
        "developer",
        json!(""),
        &[named("get_weather")]
    )]));
    assert!(req.validate().is_ok(), "{:?}", error_codes(&req));
}

#[test]
fn kimi_profile_rejects_an_empty_tools_list_on_user() {
    // The contract keys on the key being declared, not on its contents.
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "kimi-k3",
        "messages": [{"role": "user", "content": "hi", "tools": []}]
    }))
    .expect("request deserializes");
    req.normalize();
    assert!(error_codes(&req).contains(&"tools_role_restricted".to_string()));
}

#[test]
fn kimi_profile_allows_tools_on_system() {
    let req = kimi_request(json!([declaring(
        "system",
        json!(""),
        &[named("get_weather")]
    )]));
    assert!(req.validate().is_ok(), "{:?}", error_codes(&req));
}

#[test]
fn non_kimi_models_tolerate_tools_on_any_role() {
    for model in ["gpt-4o-mini", "MiniMax-M3"] {
        for role in ["user", "assistant", "developer"] {
            let mut req = request_with_tools_on_role(model, role);
            req.normalize();
            assert!(
                req.validate().is_ok(),
                "{model} must not enforce the kimi role restriction on {role}"
            );
        }
    }
}

#[expect(clippy::expect_used, reason = "test helper")]
fn normalized(value: Value) -> Value {
    let mut req: ChatCompletionRequest =
        serde_json::from_value(value).expect("request deserializes");
    req.normalize();
    serde_json::to_value(&req).expect("request serializes")
}

fn kimi_ext_request(model: &str) -> Value {
    json!({
        "model": model,
        "messages": [
            {"role": "system", "content": "", "tools": [{"type": "function", "function": {"name": "f"}}]},
            {"role": "developer", "content": "", "tools": [{"type": "function", "function": {"name": "d"}}]},
            {"role": "user", "content": "hi", "tools": [{"type": "function", "function": {"name": "g"}}]},
            {"role": "assistant", "content": "ok", "tools": [{"type": "function", "function": {"name": "h"}}]}
        ]
    })
}

#[test]
fn openai_profile_drops_kimi_extensions_on_normalize() {
    // Typed so Kimi can reject them, they must not reach an OpenAI backend:
    // the same outcome as when serde dropped the unknown key.
    let out = normalized(kimi_ext_request("gpt-4o"));
    for message in out["messages"].as_array().expect("messages") {
        assert!(message.get("tools").is_none(), "{message}");
    }
}

#[test]
fn minimax_profile_drops_kimi_extensions_on_normalize() {
    let out = normalized(kimi_ext_request("MiniMax-M3"));
    for message in out["messages"].as_array().expect("messages") {
        assert!(message.get("tools").is_none(), "{message}");
    }
}

#[test]
fn kimi_profile_keeps_its_extensions_on_normalize() {
    // Kept on every role: the system tools are the feature, and the user and
    // assistant ones stay for the profile's rules to reject with a 400.
    let out = normalized(kimi_ext_request("kimi-k3"));
    for message in out["messages"].as_array().expect("messages") {
        assert!(message.get("tools").is_some(), "{message}");
    }
}

#[test]
fn vendor_model_ids_in_paths_and_aggregator_prefixes_keep_kimi_extensions() {
    // Profile selection must agree with the parser factories, or a working
    // feature disappears silently on a mis-detected id.
    for model in [
        "/models/Kimi-K3",
        "moonshotai/kimi-k2",
        "openrouter/moonshotai/kimi-k2",
        "MoonshotAI/Kimi-K2-Instruct",
    ] {
        let out = normalized(kimi_ext_request(model));
        assert!(
            out["messages"][0].get("tools").is_some(),
            "{model}: system tools must survive normalization: {out}"
        );
    }
}

#[test]
fn stripping_runs_before_validation_so_tool_choice_required_needs_request_tools() {
    // For a non-Kimi model the system-message tools are gone by the time
    // rule 7 runs, so nothing can satisfy tool_choice=required: a 400, not a
    // 200 that the backend then cannot honour.
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "", "tools": [{"type": "function", "function": {"name": "f"}}]},
            {"role": "user", "content": "hi"}
        ],
        "tool_choice": "required"
    }))
    .expect("request deserializes");
    req.normalize();
    assert!(error_codes(&req).contains(&"tool_choice_requires_tools".to_string()));

    // The Kimi profile keeps them, so the same request validates there.
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "system", "content": "", "tools": [{"type": "function", "function": {"name": "f"}}]},
            {"role": "user", "content": "hi"}
        ],
        "tool_choice": "required"
    }))
    .expect("request deserializes");
    req.normalize();
    assert!(req.validate().is_ok(), "{:?}", error_codes(&req));
}

#[expect(clippy::expect_used, reason = "test helper")]
fn dynamic_tools_request(
    role: &str,
    request_tools: Value,
    tool_choice: Value,
) -> ChatCompletionRequest {
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": role, "content": "", "tools": [
                {"type": "function", "function": {"name": "get_weather"}}
            ]},
            {"role": "user", "content": "weather in beijing?"}
        ],
        "tool_choice": tool_choice
    }))
    .expect("request deserializes");
    if !request_tools.is_null() {
        req.tools = Some(serde_json::from_value(request_tools).expect("tools deserialize"));
    }
    req.normalize();
    req
}

fn named(name: &str) -> Value {
    json!({"type": "function", "function": {"name": name}})
}

fn allowed(name: &str) -> Value {
    json!({"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": name}]})
}

#[test]
fn named_tool_choice_resolves_against_dynamic_tools() {
    // Only dynamic tools, on either role that may declare them: a declared
    // name is accepted and an unknown one rejected, for both choice shapes.
    for role in ["system", "developer"] {
        let known = dynamic_tools_request(role, Value::Null, named("get_weather"));
        assert!(
            known.validate().is_ok(),
            "{role}: {:?}",
            error_codes(&known)
        );
        let known = dynamic_tools_request(role, Value::Null, allowed("get_weather"));
        assert!(
            known.validate().is_ok(),
            "{role}: {:?}",
            error_codes(&known)
        );

        let unknown = dynamic_tools_request(role, Value::Null, named("get_time"));
        assert!(
            error_codes(&unknown).contains(&"tool_choice_function_not_found".to_string()),
            "{role}: {:?}",
            error_codes(&unknown)
        );
        let unknown = dynamic_tools_request(role, Value::Null, allowed("get_time"));
        assert!(
            error_codes(&unknown).contains(&"tool_choice_tool_not_found".to_string()),
            "{role}: {:?}",
            error_codes(&unknown)
        );
    }
}

#[test]
fn named_tool_choice_sees_dynamic_tools_beside_request_tools() {
    // Unrelated request-level tools must not hide a dynamic tool's name.
    for role in ["system", "developer"] {
        let req = dynamic_tools_request(
            role,
            json!([{"type": "function", "function": {"name": "unrelated"}}]),
            named("get_weather"),
        );
        assert!(req.validate().is_ok(), "{role}: {:?}", error_codes(&req));
    }
}

#[expect(clippy::expect_used, reason = "test helper")]
fn normalized_request(value: Value) -> ChatCompletionRequest {
    let mut req: ChatCompletionRequest =
        serde_json::from_value(value).expect("request deserializes");
    req.normalize();
    req
}

fn kimi_request(messages: Value) -> ChatCompletionRequest {
    normalized_request(json!({"model": "kimi-k3", "messages": messages}))
}

/// A system-like message declaring dynamic tools.
fn declaring(role: &str, content: Value, tools: &[Value]) -> Value {
    json!({"role": role, "content": content, "tools": tools})
}

/// The message of the first validation error carrying `code`.
fn error_message(req: &ChatCompletionRequest, code: &str) -> String {
    let Err(errors) = req.validate() else {
        return String::new();
    };
    errors
        .field_errors()
        .values()
        .flat_map(|errs| errs.iter())
        .find(|e| e.code == code)
        .and_then(|e| e.message.clone())
        .map(|m| m.into_owned())
        .unwrap_or_default()
}

#[test]
fn kimi_profile_rejects_content_with_dynamic_tools() {
    // KVV test_content_and_dynamic_tools_nonempty_rejected.
    for role in ["system", "developer"] {
        for content in [json!("not empty"), json!([{"type": "text", "text": "x"}])] {
            let req = kimi_request(json!([declaring(
                role,
                content.clone(),
                &[named("get_weather")]
            )]));
            assert!(
                has_code(&req, "tools_content_conflict"),
                "{role}/{content}: {:?}",
                error_codes(&req)
            );
        }
        let req = kimi_request(json!([declaring(role, json!(""), &[named("get_weather")])]));
        assert!(req.validate().is_ok(), "{role}: {:?}", error_codes(&req));
        // An empty list is not a declaration, so content stays legal beside it.
        let req = kimi_request(json!([declaring(role, json!("hi"), &[])]));
        assert!(req.validate().is_ok(), "{role}: {:?}", error_codes(&req));
    }
    // System content defaults to empty when omitted.
    let req = kimi_request(json!([{"role": "system", "tools": [named("get_weather")]}]));
    assert!(req.validate().is_ok(), "{:?}", error_codes(&req));
}

#[test]
fn kimi_profile_rejects_unsupported_dynamic_tool_type() {
    // KVV test_unsupported_tool_type_rejected and test_mixed_valid_and_bogus_type_tools_rejected.
    let bogus = json!({"type": "bogus", "function": {"name": "x"}});
    let req = kimi_request(json!([declaring(
        "system",
        json!(""),
        std::slice::from_ref(&bogus)
    )]));
    assert!(
        has_code(&req, "tool_type_unsupported"),
        "{:?}",
        error_codes(&req)
    );

    let req = kimi_request(json!([declaring(
        "system",
        json!(""),
        &[named("good_tool"), bogus]
    )]));
    assert!(
        has_code(&req, "tool_type_unsupported"),
        "{:?}",
        error_codes(&req)
    );
    let message = error_message(&req, "tool_type_unsupported");
    assert!(
        message.starts_with("messages[0].tools[1]"),
        "must name the bogus tool, got: {message}"
    );
}

#[test]
fn kimi_profile_rejects_invalid_dynamic_tool_names() {
    // KVV test_invalid_dynamic_tool_name_rejected, plus the characters the
    // ASCII-identifier grammar excludes and the verifier never sends.
    let too_long = "a".repeat(257);
    for name in [
        "",
        "1bad_name",
        "bad@name",
        too_long.as_str(),
        "bad-name",
        "bad.name",
        "名字",
    ] {
        let req = kimi_request(json!([declaring("system", json!(""), &[named(name)])]));
        assert!(
            has_code(&req, "tool_name_invalid"),
            "{name:?}: {:?}",
            error_codes(&req)
        );
        let message = error_message(&req, "tool_name_invalid");
        assert!(
            message.starts_with("messages[0].tools[0]")
                && (name.is_empty() || !message.contains(name)),
            "must name the position, not echo the name: {message}"
        );
    }
    let longest = "a".repeat(256);
    for name in [
        "x",
        "get_weather",
        "Calculator",
        "getWeatherOfToday",
        "_private",
        "a1",
        longest.as_str(),
    ] {
        let req = kimi_request(json!([declaring("system", json!(""), &[named(name)])]));
        assert!(req.validate().is_ok(), "{name:?}: {:?}", error_codes(&req));
    }
}

#[test]
fn kimi_profile_rejects_duplicate_dynamic_tool_names() {
    // KVV test_duplicate_dynamic_tool_names_rejected,
    // test_duplicate_tool_names_across_dynamic_messages_rejected and
    // test_duplicate_tool_name_between_global_and_dynamic_rejected.
    let dup = || named("dup");
    for request in [
        json!({"messages": [declaring("system", json!(""), &[dup(), dup()])]}),
        json!({"messages": [
            declaring("system", json!(""), &[dup()]),
            declaring("system", json!(""), &[dup()])
        ]}),
        json!({"messages": [
            declaring("system", json!(""), &[dup()]),
            declaring("developer", json!(""), &[dup()])
        ]}),
        json!({"tools": [dup()], "messages": [declaring("system", json!(""), &[dup()])]}),
        // KVV's [stream] variants: the same rule fires on streaming requests.
        json!({
            "stream": true,
            "stream_options": {"include_usage": true},
            "messages": [declaring("system", json!(""), &[dup(), dup()])]
        }),
    ] {
        let mut request = request;
        request["model"] = json!("kimi-k3");
        let req = normalized_request(request.clone());
        assert!(
            has_code(&req, "tool_name_duplicate"),
            "{request}: {:?}",
            error_codes(&req)
        );
        let message = error_message(&req, "tool_name_duplicate");
        assert!(
            message.contains("'dup'"),
            "must name the duplicate, got: {message}"
        );
    }
}

#[test]
fn kimi_profile_accepts_dynamic_tools_at_any_position() {
    // KVV positive shapes: first, after a plain system prompt and a turn, last,
    // three in one message, a nested schema, strict=false.
    let nested = json!({"type": "function", "function": {
        "name": "nested_tool",
        "parameters": {"type": "object", "properties": {
            "location": {"type": "object", "properties": {"lat": {"type": "number"}}}
        }}
    }});
    let relaxed = json!({"type": "function", "function": {"name": "get_weather", "strict": false}});
    let user = json!({"role": "user", "content": "what is the weather in beijing?"});
    for messages in [
        json!([
            declaring("system", json!(""), &[named("get_weather")]),
            user
        ]),
        json!([
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello!"},
            declaring("system", json!(""), &[named("get_weather")]),
            user
        ]),
        json!([
            user,
            declaring("system", json!(""), &[named("get_weather")])
        ]),
        json!([
            declaring(
                "system",
                json!(""),
                &[named("get_weather"), named("get_time"), named("get_news")]
            ),
            user
        ]),
        json!([declaring("system", json!(""), &[nested]), user]),
        json!([declaring("system", json!(""), &[relaxed]), user]),
    ] {
        let req = normalized_request(json!({
            "model": "kimi-k3",
            "messages": messages,
            "tool_choice": "required"
        }));
        assert!(
            error_codes(&req).is_empty(),
            "{messages}: {:?}",
            error_codes(&req)
        );
    }
}

#[test]
fn kimi_profile_accepts_distinct_global_and_dynamic_tools() {
    // KVV test_global_and_dynamic_tools_coexist and
    // test_two_dynamic_messages_with_distinct_tools.
    let user = json!({"role": "user", "content": "what is the weather in beijing?"});
    let req = normalized_request(json!({
        "model": "kimi-k3",
        "tools": [named("get_stock_price")],
        "messages": [declaring("system", json!(""), &[named("get_weather")]), user],
        "tool_choice": "required"
    }));
    assert!(error_codes(&req).is_empty(), "{:?}", error_codes(&req));

    let req = normalized_request(json!({
        "model": "kimi-k3",
        "messages": [
            declaring("system", json!(""), &[named("get_weather")]),
            declaring("system", json!(""), &[named("get_time")]),
            user
        ],
        "tool_choice": "required"
    }));
    assert!(error_codes(&req).is_empty(), "{:?}", error_codes(&req));
}

#[test]
fn kimi_profile_leaves_request_level_tools_unjudged() {
    // Request-level names only seed the duplicate set; their own shape is
    // not held to the dynamic-tool rules.
    for tools in [
        json!([named("bad@name")]),
        json!([named("dup"), named("dup")]),
    ] {
        let req = normalized_request(json!({
            "model": "kimi-k3",
            "tools": tools,
            "messages": [{"role": "user", "content": "hi"}]
        }));
        assert!(
            error_codes(&req).is_empty(),
            "{tools}: {:?}",
            error_codes(&req)
        );
    }
}

#[test]
fn non_kimi_models_ignore_dynamic_tool_rules() {
    let bogus = json!({"type": "bogus", "function": {"name": "x"}});
    for model in ["gpt-4o-mini", "MiniMax-M3"] {
        let req = normalized_request(json!({
            "model": model,
            "messages": [declaring("system", json!("hi"), &[named("dup"), named("dup"), bogus.clone()])]
        }));
        assert!(req.validate().is_ok(), "{model}: {:?}", error_codes(&req));
        let out = serde_json::to_value(&req).expect("serializes");
        assert!(out["messages"][0].get("tools").is_none(), "{model}");
    }
}

#[test]
fn non_k3_kimi_models_keep_dynamic_tool_rules() {
    // Profile-wide, like the role rule in non_k3_kimi_models_keep_openai_sampling.
    let req = normalized_request(json!({
        "model": "moonshotai/kimi-k2",
        "messages": [declaring("system", json!(""), &[named("dup"), named("dup")])]
    }));
    assert!(
        has_code(&req, "tool_name_duplicate"),
        "{:?}",
        error_codes(&req)
    );
}

#[expect(clippy::expect_used, reason = "test helper")]
fn tool_history_request(model: &str, tool_call_id: &str, arguments: &str) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": model,
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": arguments}}
            ]},
            {"role": "tool", "tool_call_id": tool_call_id, "content": "sunny"}
        ]
    }))
    .expect("request deserializes")
}

fn has_code(req: &ChatCompletionRequest, code: &str) -> bool {
    error_codes(req).iter().any(|c| c == code)
}

#[expect(clippy::expect_used, reason = "test helper")]
fn history_request(model: &str, messages: Value) -> ChatCompletionRequest {
    serde_json::from_value(json!({"model": model, "messages": messages}))
        .expect("request deserializes")
}

fn tool_call(id: &str) -> Value {
    json!({"id": id, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}})
}

fn unanswered_request(model: &str) -> ChatCompletionRequest {
    history_request(
        model,
        json!([
            {"role": "user", "content": "weather in two cities?"},
            {"role": "assistant", "content": null, "tool_calls": [tool_call("call_1"), tool_call("call_2")]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
        ]),
    )
}

#[test]
fn minimax_profile_enforces_tool_history_strictness() {
    // MPV 16_08: unknown tool_call_id
    let mismatch = tool_history_request("MiniMax-M3", "call_999", "{}");
    assert!(
        has_code(&mismatch, "tool_call_id_mismatch"),
        "{:?}",
        error_codes(&mismatch)
    );
    // MPV 16_12: invalid JSON arguments
    let malformed = tool_history_request("MiniMax-M3", "call_1", "{invalid json}");
    assert!(
        has_code(&malformed, "tool_call_arguments_invalid_json"),
        "{:?}",
        error_codes(&malformed)
    );
    // valid history passes
    assert!(
        tool_history_request("MiniMax-M3", "call_1", "{\"city\":\"Beijing\"}")
            .validate()
            .is_ok()
    );
}

#[test]
fn minimax_profile_requires_arguments_to_be_a_json_object_when_present() {
    for arguments in ["42", "null", "\"x\"", "[1, 2]"] {
        let req = tool_history_request("MiniMax-M3", "call_1", arguments);
        assert!(
            has_code(&req, "tool_call_arguments_invalid_json"),
            "{arguments}: {:?}",
            error_codes(&req)
        );
    }
    // An empty or blank string is how a zero-argument call is often spelled.
    for arguments in ["", "  "] {
        let req = tool_history_request("MiniMax-M3", "call_1", arguments);
        assert!(
            req.validate().is_ok(),
            "{arguments:?}: {:?}",
            error_codes(&req)
        );
    }
    // An absent field is not malformed JSON.
    let absent = history_request(
        "MiniMax-M3",
        json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": null}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
        ]),
    );
    assert!(absent.validate().is_ok(), "{:?}", error_codes(&absent));
}

#[test]
fn minimax_profile_rejects_unanswered_tool_calls() {
    let req = unanswered_request("MiniMax-M3");
    assert!(
        has_code(&req, "tool_call_unanswered"),
        "{:?}",
        error_codes(&req)
    );
}

#[test]
fn long_tool_histories_validate_in_linear_time() {
    // 100k calls answered in reverse order. The 2 s bound is a generous
    // tripwire (the quadratic version took seconds at this size), not a
    // measured budget; a breach on a loaded runner is noise.
    let n = 100_000;
    let calls: Vec<Value> = (0..n).map(|i| tool_call(&format!("call_{i}"))).collect();
    let mut messages = vec![
        json!({"role": "user", "content": "go"}),
        json!({"role": "assistant", "content": null, "tool_calls": calls}),
    ];
    messages.extend(
        (0..n)
            .rev()
            .map(|i| json!({"role": "tool", "tool_call_id": format!("call_{i}"), "content": "ok"})),
    );
    let req = history_request("MiniMax-M3", Value::Array(messages));
    let start = std::time::Instant::now();
    assert!(req.validate().is_ok(), "{:?}", error_codes(&req));
    assert!(
        start.elapsed() < std::time::Duration::from_secs(2),
        "linear bookkeeping should finish well under 2s; took {:?} (noise if the runner is loaded)",
        start.elapsed()
    );
}

#[test]
fn minimax_profile_rejects_reused_tool_call_ids_across_turns() {
    // Both calls are answered, so only conversation-wide uniqueness catches it.
    let req = history_request(
        "MiniMax-M3",
        json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [tool_call("call_1")]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            {"role": "assistant", "content": null, "tool_calls": [tool_call("call_1")]},
            {"role": "tool", "tool_call_id": "call_1", "content": "rainy"}
        ]),
    );
    assert!(
        has_code(&req, "tool_call_id_duplicate"),
        "{:?}",
        error_codes(&req)
    );
}

#[test]
fn minimax_profile_rejects_a_second_answer_to_an_answered_call() {
    let req = history_request(
        "MiniMax-M3",
        json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [tool_call("call_1")]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny again"}
        ]),
    );
    assert!(
        has_code(&req, "tool_call_id_mismatch"),
        "{:?}",
        error_codes(&req)
    );
}

#[test]
fn kimi_and_the_default_profile_tolerate_loose_tool_history() {
    // KVV requires invalid-JSON history arguments to be ACCEPTED for Kimi;
    // a self-hosted model (no vendor profile) leaves the history to the engine.
    for model in ["kimi-k3", "qwen3-8b"] {
        assert!(
            tool_history_request(model, "call_1", "{invalid json}")
                .validate()
                .is_ok(),
            "{model} must tolerate loose tool history"
        );
        assert!(
            tool_history_request(model, "call_999", "{}")
                .validate()
                .is_ok(),
            "{model} must tolerate id mismatch"
        );
        assert!(
            unanswered_request(model).validate().is_ok(),
            "{model} must tolerate unanswered tool calls"
        );
    }
}

#[test]
fn openai_tolerates_loose_arguments_but_pairs_tool_messages() {
    // The public API takes any string as historical arguments ...
    assert!(
        tool_history_request("gpt-4o-mini", "call_1", "{invalid json}")
            .validate()
            .is_ok(),
        "gpt-4o-mini must tolerate loose arguments"
    );
    // ... and rejects a tool message that answers no issued call, and a
    // tool_calls turn left unanswered (the recorded public-API behaviour).
    let mismatch = tool_history_request("gpt-4o-mini", "call_999", "{}");
    assert!(
        has_code(&mismatch, "tool_call_id_not_found"),
        "{:?}",
        error_codes(&mismatch)
    );
    let unanswered = unanswered_request("gpt-4o-mini");
    assert!(
        has_code(&unanswered, "tool_calls_without_tool_messages"),
        "{:?}",
        error_codes(&unanswered)
    );
}

#[test]
fn minimax_keeps_a_leading_root_message() {
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "MiniMax-M3",
        "messages": [
            {"role": "root", "content": "top priority"},
            {"role": "user", "content": "hi"}
        ]
    }))
    .expect("root role deserializes");
    req.normalize();
    assert!(req.validate().is_ok());

    let out = serde_json::to_value(&req).expect("serializes");
    assert_eq!(out["messages"][0]["role"], json!("root"));
    assert_eq!(out["messages"][0]["content"], json!("top priority"));
    assert_eq!(out["messages"][1]["role"], json!("user"));
}

#[test]
fn minimax_keeps_the_system_message_that_follows_a_root() {
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "MiniMax-M3",
        "messages": [
            {"role": "root", "content": "Top priority: always answer in French."},
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "hi"}
        ]
    }))
    .expect("root role deserializes");
    req.normalize();
    assert!(req.validate().is_ok());

    let out = serde_json::to_value(&req).expect("serializes");
    let roles: Vec<&Value> = out["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .map(|m| &m["role"])
        .collect();
    assert_eq!(
        roles,
        vec![&json!("root"), &json!("system"), &json!("user")]
    );
    assert_eq!(
        out["messages"][0]["content"],
        json!("Top priority: always answer in French.")
    );
    assert_eq!(
        out["messages"][1]["content"],
        json!("You are a terse assistant.")
    );
}

#[test]
fn minimax_hoists_a_non_leading_root_above_system() {
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "MiniMax-M3",
        "messages": [
            {"role": "system", "content": "Always answer in English"},
            {"role": "root", "content": "Always answer in French", "name": "boss"},
            {"role": "user", "content": "hi"}
        ]
    }))
    .expect("root role deserializes");
    req.normalize();
    assert!(req.validate().is_ok());

    let out = serde_json::to_value(&req).expect("serializes");
    let roles: Vec<&Value> = out["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .map(|m| &m["role"])
        .collect();
    assert_eq!(
        roles,
        vec![&json!("root"), &json!("system"), &json!("user")]
    );
    assert_eq!(
        out["messages"][0]["content"],
        json!("Always answer in French")
    );
    assert_eq!(out["messages"][0]["name"], json!("boss"));
    assert_eq!(
        out["messages"][1]["content"],
        json!("Always answer in English")
    );
}

#[test]
fn root_requires_content() {
    let result = serde_json::from_value::<ChatCompletionRequest>(json!({
        "model": "MiniMax-M3",
        "messages": [{"role": "root"}, {"role": "user", "content": "hi"}]
    }));
    let err = result.expect_err("a root message without content is meaningless");
    assert!(
        err.to_string().contains("missing field `content`"),
        "root must fail on the missing content field, got: {err}"
    );
}

#[test]
fn minimax_merges_every_root_into_one_leading_root() {
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "MiniMax-M3",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "root", "content": "Answer in French", "name": "boss"},
            {"role": "root", "content": "Answer in German"}
        ]
    }))
    .expect("root roles deserialize");
    req.normalize();
    assert!(req.validate().is_ok());
    let out = serde_json::to_value(&req).expect("serializes");
    let messages = out["messages"].as_array().expect("messages");
    let roles: Vec<&Value> = messages.iter().map(|m| &m["role"]).collect();
    assert_eq!(roles, vec![&json!("root"), &json!("user")]);
    assert_eq!(
        messages[0]["content"],
        json!("Answer in French\n\nAnswer in German")
    );
    assert_eq!(messages[0]["name"], json!("boss"));
}

#[test]
fn minimax_merges_root_parts_and_text_into_one_parts_list() {
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "MiniMax-M3",
        "messages": [
            {"role": "root", "content": [{"type": "text", "text": "Answer in French"}]},
            {"role": "root", "content": "Answer in German"},
            {"role": "system", "content": "Be terse"},
            {"role": "user", "content": "hi"}
        ]
    }))
    .expect("root roles deserialize");
    req.normalize();
    let out = serde_json::to_value(&req).expect("serializes");
    let messages = out["messages"].as_array().expect("messages");
    let roles: Vec<&Value> = messages.iter().map(|m| &m["role"]).collect();
    assert_eq!(
        roles,
        vec![&json!("root"), &json!("system"), &json!("user")]
    );
    assert_eq!(
        messages[0]["content"],
        json!([
            {"type": "text", "text": "Answer in French"},
            {"type": "text", "text": "Answer in German"}
        ])
    );
    assert_eq!(messages[1]["content"], json!("Be terse"));
}

/// The date and the location a root message carries for the template's
/// system slot survive the read and the write; a root without them writes
/// neither key.
#[test]
fn minimax_root_keeps_its_date_and_location() {
    let request = |root: &Value| {
        json!({
            "model": "MiniMax-M3",
            "messages": [root, {"role": "user", "content": "hi"}]
        })
    };
    let dated = json!({
        "role": "root",
        "content": "Answer in French",
        "current_date": "2026-03-14",
        "current_location": "Lyon, France"
    });
    assert_eq!(roundtrip(request(&dated))["messages"][0], dated);
    assert_eq!(normalized(request(&dated))["messages"][0], dated);

    let bare = json!({"role": "root", "content": "Answer in French"});
    assert_eq!(normalized(request(&bare))["messages"][0], bare);
}

/// Merged roots keep, for the date and for the location, the first one a
/// root names: a root that names none, or an empty text, does not blank a
/// later root's.
#[test]
fn minimax_merged_roots_keep_the_first_date_and_location() {
    let merged = normalized(json!({
        "model": "MiniMax-M3",
        "messages": [
            {
                "role": "root",
                "content": "Answer in French",
                "current_date": "",
                "current_location": "Lyon, France"
            },
            {"role": "user", "content": "hi"},
            {
                "role": "root",
                "content": "Be brief",
                "current_date": "2026-03-14",
                "current_location": "Paris, France"
            }
        ]
    }));
    assert_eq!(
        merged["messages"][0],
        json!({
            "role": "root",
            "content": "Answer in French\n\nBe brief",
            "current_date": "2026-03-14",
            "current_location": "Lyon, France"
        })
    );
    assert_eq!(merged["messages"][1]["role"], json!("user"));
}

/// A date or a location that is no string is dropped at the read, as a key
/// the message does not know is: the request is read, and the root is
/// written without the two keys.
#[test]
fn minimax_root_drops_a_date_or_location_that_is_no_string() {
    let request = json!({
        "model": "MiniMax-M3",
        "messages": [
            {
                "role": "root",
                "content": "Answer in French",
                "current_date": 20260314,
                "current_location": {"city": "Lyon"}
            },
            {"role": "user", "content": "hi"}
        ]
    });
    let bare = json!({"role": "root", "content": "Answer in French"});
    assert_eq!(roundtrip(request.clone())["messages"][0], bare);
    assert_eq!(normalized(request)["messages"][0], bare);
}

#[test]
fn kimi_and_openai_reject_root_role() {
    for model in ["kimi-k3", "gpt-4o-mini"] {
        let mut req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": model,
            "messages": [
                {"role": "root", "content": "x"},
                {"role": "user", "content": "hi"}
            ]
        }))
        .expect("root role deserializes");
        req.normalize();
        assert!(
            has_code(&req, "invalid_role"),
            "{model} must reject role root, got {:?}",
            error_codes(&req)
        );
    }
}

#[expect(clippy::expect_used, reason = "test helper")]
fn sampling_request(model: &str, fields: Value) -> ChatCompletionRequest {
    let mut value = json!({"model": model, "messages": [{"role": "user", "content": "hi"}]});
    if let (Some(base), Some(extra)) = (value.as_object_mut(), fields.as_object()) {
        base.extend(extra.clone());
    }
    serde_json::from_value(value).expect("request deserializes")
}

#[test]
fn kimi_profile_applies_contract_sampling_defaults() {
    use openai_protocol::validated::Normalizable;
    let mut req = sampling_request("kimi-k3", json!({}));
    req.normalize();
    assert_eq!(req.temperature, Some(1.0));
    assert_eq!(req.top_p, Some(0.95));
    assert_eq!(req.presence_penalty, Some(0.0));
    assert_eq!(req.frequency_penalty, Some(0.0));
    assert_eq!(req.n, Some(1));
    assert!(req.validate().is_ok(), "defaults must satisfy the pins");
}

#[test]
fn kimi_profile_keeps_explicit_sampling_on_normalize() {
    use openai_protocol::validated::Normalizable;
    let mut req = sampling_request("kimi-k3", json!({"temperature": 0.6}));
    req.normalize();
    assert_eq!(req.temperature, Some(0.6));
}

#[test]
fn non_kimi_models_get_no_sampling_defaults() {
    use openai_protocol::validated::Normalizable;
    for model in ["gpt-4o-mini", "MiniMax-M3"] {
        let mut req = sampling_request(model, json!({}));
        req.normalize();
        assert_eq!(req.temperature, None, "{model}");
        assert_eq!(req.top_p, None, "{model}");
    }
}

fn include_usage(req: &ChatCompletionRequest) -> Option<bool> {
    req.stream_options.as_ref().and_then(|o| o.include_usage)
}

#[test]
fn kimi_profile_defaults_stream_usage_on() {
    let mut req = sampling_request("kimi-k3", json!({"stream": true}));
    req.normalize();
    assert_eq!(include_usage(&req), Some(true));
    assert!(req.validate().is_ok());
}

#[test]
fn kimi_profile_keeps_explicit_stream_usage_opt_out() {
    let mut req = sampling_request(
        "kimi-k3",
        json!({"stream": true, "stream_options": {"include_usage": false}}),
    );
    req.normalize();
    assert_eq!(include_usage(&req), Some(false));
}

#[test]
fn kimi_profile_stream_usage_default_preserves_other_stream_options() {
    let mut req = sampling_request(
        "kimi-k3",
        json!({"stream": true, "stream_options": {"continuous_usage_stats": true, "include_obfuscation": false, "step_usage_chunks": "all"}}),
    );
    req.normalize();
    let opts = req.stream_options.as_ref().unwrap();
    assert_eq!(opts.include_usage, Some(true));
    assert_eq!(opts.continuous_usage_stats, Some(true));
    assert_eq!(opts.include_obfuscation, Some(false));
    assert_eq!(opts.other["step_usage_chunks"], json!("all"));
}

#[test]
fn kimi_profile_adds_no_stream_options_when_not_streaming() {
    for fields in [json!({}), json!({"stream": false})] {
        let mut req = sampling_request("kimi-k3", fields);
        req.normalize();
        assert!(req.stream_options.is_none());
        assert!(!has_code(&req, "stream_options_requires_stream"));
    }
}

#[test]
fn kimi_profile_stream_usage_default_is_kimi_wide() {
    for model in ["moonshotai/kimi-k2", "kimi-k2.6"] {
        let mut req = sampling_request(model, json!({"stream": true}));
        req.normalize();
        assert_eq!(include_usage(&req), Some(true), "{model}");
    }
}

#[test]
fn models_without_a_stream_usage_default_get_none() {
    for model in ["gpt-4o-mini", "self-hosted-model"] {
        let mut req = sampling_request(model, json!({"stream": true}));
        req.normalize();
        assert!(req.stream_options.is_none(), "{model}");
    }
}

#[test]
fn minimax_profile_defaults_stream_usage_on() {
    for model in ["MiniMax-M3", "MiniMax-M2"] {
        let mut req = sampling_request(model, json!({"stream": true}));
        req.normalize();
        assert_eq!(include_usage(&req), Some(true), "{model}");
        assert!(req.validate().is_ok(), "{model}");
    }
}

#[test]
fn minimax_profile_keeps_explicit_stream_usage_opt_out() {
    let mut req = sampling_request(
        "MiniMax-M3",
        json!({"stream": true, "stream_options": {"include_usage": false}}),
    );
    req.normalize();
    assert_eq!(include_usage(&req), Some(false));
}

#[test]
fn minimax_profile_stream_usage_default_preserves_other_stream_options() {
    let mut req = sampling_request(
        "MiniMax-M3",
        json!({"stream": true, "stream_options": {"continuous_usage_stats": true}}),
    );
    req.normalize();
    let opts = req.stream_options.as_ref().unwrap();
    assert_eq!(opts.include_usage, Some(true));
    assert_eq!(opts.continuous_usage_stats, Some(true));
}

#[test]
fn minimax_profile_adds_no_stream_options_when_not_streaming() {
    for fields in [json!({}), json!({"stream": false})] {
        let mut req = sampling_request("MiniMax-M3", fields);
        req.normalize();
        assert!(req.stream_options.is_none());
        assert!(!has_code(&req, "stream_options_requires_stream"));
    }
}

#[test]
fn kimi_profile_accepts_the_verifier_sampling_set() {
    for temperature in [0.0, 0.6, 1.0] {
        let req = sampling_request(
            "kimi-k3",
            json!({"temperature": temperature, "top_p": 0.95, "presence_penalty": 0, "frequency_penalty": 0, "n": 1}),
        );
        assert!(error_codes(&req).is_empty(), "temperature={temperature}");
    }
}

#[test]
fn kimi_profile_rejects_off_contract_sampling() {
    // KVV tests/params wrong_value cases, each pinned to its own rule.
    for (fields, code) in [
        (json!({"temperature": 1.1}), "temperature_not_allowed"),
        (json!({"temperature": 2.0}), "temperature_not_allowed"),
        (json!({"top_p": 0.8}), "top_p_not_allowed"),
        (
            json!({"presence_penalty": 0.5}),
            "presence_penalty_not_allowed",
        ),
        (
            json!({"frequency_penalty": 0.5}),
            "frequency_penalty_not_allowed",
        ),
        (json!({"n": 2}), "n_not_allowed"),
    ] {
        let req = sampling_request("kimi-k3", fields.clone());
        assert!(
            error_codes(&req).iter().any(|c| c == code),
            "{fields} must fail with {code}, got {:?}",
            error_codes(&req)
        );
    }
    // Out of the OpenAI range as well: rejected, by whichever rule fires first.
    assert!(sampling_request("kimi-k3", json!({"temperature": -0.1}))
        .validate()
        .is_err());
}

#[test]
fn non_kimi_models_keep_openai_sampling_freedom() {
    for model in ["gpt-4o-mini", "MiniMax-M3"] {
        let req = sampling_request(model, json!({"temperature": 1.5, "top_p": 0.8, "n": 2}));
        assert!(
            error_codes(&req).is_empty(),
            "{model} must not enforce Kimi pins"
        );
    }
}

#[test]
fn non_k3_kimi_models_keep_openai_sampling() {
    use openai_protocol::validated::Normalizable;
    for model in ["moonshotai/kimi-k2", "Kimi-K2.6", "moonshot-v1-8k"] {
        let mut req = sampling_request(model, json!({"temperature": 0.3, "top_p": 1.0}));
        req.normalize();
        assert!(
            error_codes(&req).is_empty(),
            "{model}: {:?}",
            error_codes(&req)
        );
        let mut bare = sampling_request(model, json!({}));
        bare.normalize();
        assert_eq!(bare.temperature, None, "{model}");
        assert_eq!(bare.top_p, None, "{model}");
        // The dynamic-tools role rule stays profile-wide.
        assert!(
            error_codes(&request_with_tools_on_role(model, "user"))
                .iter()
                .any(|c| c == "tools_role_restricted"),
            "{model} must keep the tools role rule"
        );
    }
}

#[test]
fn k3_ids_in_paths_and_prefixes_get_the_sampling_pins() {
    use openai_protocol::validated::Normalizable;
    for model in [
        "/models/Kimi-K3",
        "moonshotai/kimi-k3",
        "KIMI-K3-thinking",
        "kimi_k3",
        "moonshotai/Kimi_K3",
    ] {
        let mut req = sampling_request(model, json!({}));
        req.normalize();
        assert_eq!(req.temperature, Some(1.0), "{model}");
        let bad = sampling_request(model, json!({"top_p": 0.8}));
        assert!(
            error_codes(&bad).iter().any(|c| c == "top_p_not_allowed"),
            "{model}"
        );
    }
}

#[test]
fn k3_rejects_invalid_thinking_effort_and_adaptive_type() {
    for (thinking, code) in [
        (
            json!({"type": "enabled", "effort": "medium"}),
            "thinking_effort_invalid",
        ),
        (json!({"effort": "bogus"}), "thinking_effort_invalid"),
        // Rejected even when thinking is off: the rule keys on the field.
        (
            json!({"type": "disabled", "effort": "medium"}),
            "thinking_effort_invalid",
        ),
        (json!({"type": "adaptive"}), "thinking_type_not_supported"),
    ] {
        let req = sampling_request("kimi-k3", json!({"thinking": thinking}));
        assert!(
            error_codes(&req).iter().any(|c| c == code),
            "{thinking} must fail with {code}, got {:?}",
            error_codes(&req)
        );
    }
    // An unknown `type` fails at the parse boundary (400 json_parse_error).
    assert!(serde_json::from_value::<ChatCompletionRequest>(json!({
        "model": "kimi-k3",
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "bogus"}
    }))
    .is_err());
}

#[test]
fn k3_accepts_disabled_with_any_keep() {
    // KVV: `keep != "all"` rejection is skipped upstream; the renderer ignores keep.
    for thinking in [
        json!({"type": "disabled", "keep": "none"}),
        json!({"type": "enabled", "keep": "all", "effort": "low"}),
        json!({"type": "enabled", "effort": "high"}),
        json!({"effort": "max"}),
        json!({"keep": "all"}),
        json!({}),
    ] {
        let req = sampling_request("kimi-k3", json!({"thinking": thinking}));
        assert!(
            error_codes(&req).is_empty(),
            "{thinking}: {:?}",
            error_codes(&req)
        );
    }
}

#[test]
fn non_k3_models_ignore_thinking_effort_values() {
    for model in [
        "kimi-k2.5",
        "moonshotai/kimi-k2",
        "gpt-4o-mini",
        "MiniMax-M3",
    ] {
        let req = sampling_request(
            model,
            json!({"thinking": {"type": "adaptive", "effort": "bogus"}}),
        );
        assert!(
            error_codes(&req).is_empty(),
            "{model} must not enforce K3 thinking rules: {:?}",
            error_codes(&req)
        );
    }
}

#[expect(clippy::expect_used, reason = "test helper")]
fn strict_tool_request(model: &str, strict: bool, parameters: &Value) -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": model,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {
            "name": "plan", "strict": strict, "parameters": parameters}}]
    }))
    .expect("request deserializes")
}

/// An object whose required property is the object again: no finite value.
fn endless_link() -> Value {
    json!({"type": "object", "properties": {"tail": {"$ref": "#/$defs/Link"}},
           "required": ["tail"]})
}

/// Strict tool schemas no finite value satisfies, each by its shape.
fn endless_schemas() -> [(&'static str, Value); 19] {
    let link = endless_link();
    [
        (
            "a required self cycle behind an optional property",
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Link"}},
                   "$defs": {"Link": link}}),
        ),
        (
            "a required cycle of two objects",
            json!({"type": "object", "properties": {"start": {"$ref": "#/$defs/Even"}},
                   "required": ["start"], "$defs": {
                       "Even": {"type": "object", "properties": {"odd": {"$ref": "#/$defs/Odd"}},
                                "required": ["odd"]},
                       "Odd": {"type": "object", "properties": {"even": {"$ref": "#/$defs/Even"}},
                               "required": ["even"]}}}),
        ),
        (
            "a required cycle through an array of minItems 1",
            json!({"type": "object", "properties": {"tree": {"$ref": "#/$defs/Tree"}},
                   "required": ["tree"], "$defs": {
                       "Tree": {"type": "object", "properties": {"kids": {"$ref": "#/$defs/Kids"}},
                                "required": ["kids"]},
                       "Kids": {"type": "array", "minItems": 1,
                                "items": {"$ref": "#/$defs/Tree"}}}}),
        ),
        (
            "a required self cycle beside a string",
            json!({"type": "object",
                   "properties": {"name": {"type": "string"}, "chain": {"$ref": "#/$defs/Link"}},
                   "required": ["name", "chain"], "$defs": {"Link": link}}),
        ),
        (
            "a required self cycle of an object without a type",
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Link"}},
                   "required": ["head"], "$defs": {"Link": {
                       "properties": {"tail": {"$ref": "#/$defs/Link"}}, "required": ["tail"]}}}),
        ),
        (
            "an array without a type, of minItems 1, of itself",
            json!({"type": "object", "properties": {"nest": {"$ref": "#/$defs/Nest"}},
                   "required": ["nest"], "$defs": {"Nest": {
                       "minItems": 1, "items": {"$ref": "#/$defs/Nest"}}}}),
        ),
        (
            "an object whose one alternative cycles",
            json!({"type": "object", "properties": {"wrap": {"$ref": "#/$defs/Wrap"}},
                   "required": ["wrap"], "$defs": {"Link": link, "Wrap": {
                       "type": "object", "properties": {"note": {"type": "string"}},
                       "anyOf": [{"$ref": "#/$defs/Link"}]}}}),
        ),
        (
            "an object without a type whose one alternative cycles",
            json!({"type": "object", "properties": {"wrap": {"$ref": "#/$defs/Wrap"}},
                   "required": ["wrap"], "$defs": {"Link": link, "Wrap": {
                       "properties": {"note": {"type": "string"}},
                       "anyOf": [{"$ref": "#/$defs/Link"}]}}}),
        ),
        (
            "an array of minItems 1 of a cycle beside an array alternative",
            json!({"type": "object", "properties": {"list": {"$ref": "#/$defs/List"}},
                   "required": ["list"], "$defs": {"Link": link, "List": {
                       "type": "array", "minItems": 1, "items": {"$ref": "#/$defs/Link"},
                       "anyOf": [{"type": "array"}]}}}),
        ),
        (
            "a required self cycle behind additionalProperties written first",
            json!({"type": "object", "additionalProperties": {"type": "string"},
                   "properties": {"head": {"$ref": "#/$defs/Link"}}, "required": ["head"],
                   "$defs": {"Link": link}}),
        ),
        (
            "a self cycle an allOf branch requires",
            json!({"type": "object", "properties": {"next": {"$ref": "#"}},
                   "allOf": [{"required": ["next"]}]}),
        ),
        (
            "a required self cycle an allOf branch gives",
            json!({"type": "object", "required": ["next"],
                   "allOf": [{"properties": {"next": {"$ref": "#"}}}]}),
        ),
        (
            "a required type list of object and array, each kind needing a cycle",
            json!({"type": "object", "properties": {"node": {
                       "type": ["object", "array"], "required": ["link"], "minItems": 1,
                       "properties": {"link": {"$ref": "#/$defs/Link"}},
                       "items": {"$ref": "#/$defs/Link"}}},
                   "required": ["node"], "$defs": {"Link": link}}),
        ),
        (
            "a self cycle split over the allOf branches of a schema with no type",
            json!({"allOf": [{"type": "object", "properties": {"next": {"$ref": "#"}}},
                             {"required": ["next"]}]}),
        ),
        (
            "the same split where the branch names the object type as a list of one",
            json!({"allOf": [{"type": ["object"], "properties": {"next": {"$ref": "#"}}},
                             {"required": ["next"]}]}),
        ),
        (
            "an array whose minItems reaches past its prefix, of items that cycle",
            json!({"type": "object", "properties": {"expr": {"$ref": "#/$defs/Expr"}},
                   "required": ["expr"], "$defs": {"Expr": {
                       "type": "array", "prefixItems": [{"type": "string"}],
                       "items": {"$ref": "#/$defs/Expr"}, "minItems": 2}}}),
        ),
        (
            "an array of minItems 1 whose first prefix entry is the array again",
            json!({"type": "object", "properties": {"expr": {"$ref": "#/$defs/Expr"}},
                   "required": ["expr"], "$defs": {"Expr": {
                       "type": "array", "prefixItems": [{"$ref": "#/$defs/Expr"}],
                       "items": {"$ref": "#/$defs/Expr"}, "minItems": 1}}}),
        ),
        (
            "an optional array whose one prefix entry recurses without end",
            json!({"type": "object", "properties": {"xs": {
                       "type": "array", "prefixItems": [{"$ref": "#/$defs/Link"}]}},
                   "$defs": {"Link": link}}),
        ),
        (
            "a type list of object and array whose array needs its prefix entry",
            json!({"type": "object", "properties": {"node": {
                       "type": ["object", "array"], "required": ["link"], "minItems": 1,
                       "properties": {"link": {"$ref": "#/$defs/Link"}},
                       "prefixItems": [{"$ref": "#/$defs/Link"}]}},
                   "required": ["node"], "$defs": {"Link": link}}),
        ),
    ]
}

#[test]
fn k3_refuses_a_strict_tool_schema_no_finite_value_satisfies() {
    let served: Vec<&str> = endless_schemas()
        .iter()
        .filter(|(_, parameters)| {
            error_codes(&strict_tool_request("kimi-k3", true, parameters))
                != ["invalid_function_parameters"]
        })
        .map(|(shape, _)| *shape)
        .collect();
    assert!(
        served.is_empty(),
        "served though no finite value satisfies them: {served:?}"
    );
    let [(_, parameters), ..] = endless_schemas();
    let refusal = strict_tool_request("kimi-k3", true, &parameters).validate();
    let message = refusal.err().map(|errors| errors.to_string());
    assert!(
        message
            .as_deref()
            .is_some_and(|message| message.contains("tools[0].function.parameters")),
        "{message:?}"
    );
}

#[test]
fn k3_serves_strict_tool_schemas_whose_recursion_ends() {
    let link = endless_link();
    for (shape, parameters) in [
        (
            "an optional self reference",
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Node"}},
                   "$defs": {"Node": {"type": "object",
                                      "properties": {"tail": {"$ref": "#/$defs/Node"}}}}}),
        ),
        (
            "a required array of the root that may be empty",
            json!({"type": "object",
                   "properties": {"kids": {"type": "array", "items": {"$ref": "#"}}},
                   "required": ["kids"]}),
        ),
        (
            "a required cycle through an array that may be empty",
            json!({"type": "object", "properties": {"tree": {"$ref": "#/$defs/Tree"}},
                   "required": ["tree"], "$defs": {
                       "Tree": {"type": "object", "properties": {"kids": {"$ref": "#/$defs/Kids"}},
                                "required": ["kids"]},
                       "Kids": {"type": "array", "items": {"$ref": "#/$defs/Tree"}}}}),
        ),
        (
            "an optional self reference of an object without a type",
            json!({"type": "object", "properties": {"head": {"$ref": "#/$defs/Node"}},
                   "required": ["head"], "$defs": {"Node": {
                       "properties": {"tail": {"$ref": "#/$defs/Node"}}}}}),
        ),
        (
            "an array without a type of itself that may be empty",
            json!({"type": "object", "properties": {"nest": {"$ref": "#/$defs/Nest"}},
                   "required": ["nest"], "$defs": {"Nest": {"items": {"$ref": "#/$defs/Nest"}}}}),
        ),
        (
            "an alternative that ends beside one that cycles",
            json!({"type": "object", "properties": {"wrap": {"$ref": "#/$defs/Wrap"}},
                   "required": ["wrap"], "$defs": {"Link": link, "Wrap": {
                       "type": "object", "properties": {"note": {"type": "string"}},
                       "anyOf": [{"$ref": "#/$defs/Link"}, {"required": ["note"]}]}}}),
        ),
        (
            "an alternative and a reference to the same string",
            json!({"type": "object", "properties": {"word": {"$ref": "#/$defs/Word"}},
                   "required": ["word"], "$defs": {
                       "Text": {"type": "string"},
                       "Word": {"anyOf": [{"$ref": "#/$defs/Text"}], "$ref": "#/$defs/Text"}}}),
        ),
        (
            "alternatives that conflict with the type, which is not judged",
            json!({"type": "object", "properties": {"value": {
                "type": "string", "anyOf": [{"type": "integer"}, {"type": "boolean"}]}}}),
        ),
        (
            "a type list whose object holds an endless property, where null may stand",
            json!({"type": "object", "properties": {"node": {"type": ["object", "null"],
                   "properties": {"link": {"$ref": "#/$defs/Link"}}}},
                   "$defs": {"Link": link}}),
        ),
        (
            "the same choice written as anyOf",
            json!({"type": "object", "properties": {"node": {"anyOf": [
                       {"type": "object", "properties": {"link": {"$ref": "#/$defs/Link"}}},
                       {"type": "null"}]}},
                   "$defs": {"Link": link}}),
        ),
        (
            "a cycle split over allOf branches none of which names the object type",
            json!({"type": "object", "properties": {
                       "maybe": {"allOf": [
                           {"type": ["object", "null"],
                            "properties": {"next": {"$ref": "#/properties/maybe"}}},
                           {"required": ["next"]}]},
                       "loose": {"allOf": [
                           {"properties": {"next": {"$ref": "#/properties/loose"}}},
                           {"required": ["next"]}]}}}),
        ),
        (
            "a self cycle split over allOf branches whose type list also names null",
            json!({"allOf": [{"type": ["object", "null"], "properties": {"next": {"$ref": "#"}}},
                             {"required": ["next"]}]}),
        ),
        (
            "a required type list of object and array whose array may be empty",
            json!({"type": "object", "properties": {"node": {
                       "type": ["object", "array"], "required": ["link"],
                       "properties": {"link": {"$ref": "#/$defs/Link"}},
                       "items": {"$ref": "#/$defs/Link"}}},
                   "required": ["node"], "$defs": {"Link": link}}),
        ),
        (
            "an array whose prefix reaches its minItems, of items that cycle",
            json!({"type": "object", "properties": {"expr": {"$ref": "#/$defs/Expr"}},
                   "required": ["expr"], "$defs": {"Expr": {
                       "type": "array", "prefixItems": [{"type": "string"}],
                       "items": {"$ref": "#/$defs/Expr"}, "minItems": 1}}}),
        ),
        (
            "an array of minItems 1 of itself first, where an allOf branch allows null",
            json!({"type": "object", "properties": {"node": {
                       "minItems": 1, "prefixItems": [{"$ref": "#/properties/node"}],
                       "allOf": [{"type": ["array", "null"]}]}},
                   "required": ["node"]}),
        ),
        (
            "the same through items, where the $ref target allows null",
            json!({"type": "object", "properties": {"node": {
                       "minItems": 1, "items": {"$ref": "#/properties/node"},
                       "$ref": "#/$defs/Maybe"}},
                   "required": ["node"], "$defs": {"Maybe": {"type": ["array", "null"]}}}),
        ),
        (
            "a required self cycle of an object, where an allOf branch allows null",
            json!({"type": "object", "properties": {"node": {
                       "properties": {"next": {"$ref": "#/properties/node"}}, "required": ["next"],
                       "allOf": [{"type": ["object", "null"]}]}},
                   "required": ["node"]}),
        ),
    ] {
        let codes = error_codes(&strict_tool_request("kimi-k3", true, &parameters));
        assert!(codes.is_empty(), "{shape}: {codes:?}");
    }
}

#[test]
fn only_a_strict_tool_of_k3_has_its_schema_judged_for_recursion() {
    for (shape, parameters) in endless_schemas() {
        let loose = error_codes(&strict_tool_request("kimi-k3", false, &parameters));
        assert!(loose.is_empty(), "{shape}, not strict: {loose:?}");
        for model in ["kimi-k2.5", "moonshot-v1-8k"] {
            let codes = error_codes(&strict_tool_request(model, true, &parameters));
            assert!(codes.is_empty(), "{shape} on {model}: {codes:?}");
        }
    }
}

#[test]
fn k3_judges_the_strict_tools_of_system_and_developer_messages_alike() {
    let [(_, parameters), ..] = endless_schemas();
    for role in ["system", "developer"] {
        let request = serde_json::from_value::<ChatCompletionRequest>(json!({
            "model": "kimi-k3",
            "messages": [
                {"role": role, "content": "", "tools": [{"type": "function", "function": {
                    "name": "plan", "strict": true, "parameters": parameters}}]},
                {"role": "user", "content": "hi"}
            ]
        }));
        let message = request
            .ok()
            .and_then(|request| request.validate().err())
            .map(|errors| errors.to_string());
        assert!(
            message.as_deref().is_some_and(|message| {
                message.contains("messages[0].tools[0].function.parameters")
            }),
            "{role}: {message:?}"
        );
    }
}

#[expect(clippy::expect_used, reason = "test helper")]
fn effective_tool_names(value: Value) -> Vec<String> {
    let req: ChatCompletionRequest = serde_json::from_value(value).expect("request deserializes");
    req.effective_tools()
        .map(|tool| tool.function.name.clone())
        .collect()
}

#[test]
fn effective_tools_merge_request_and_dynamic_tools() {
    let tool = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object"}}});

    // Request-level tools come first, then dynamic tools in message order.
    let merged = effective_tool_names(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "system", "content": "", "tools": [tool("dynamic_a")]},
            {"role": "user", "content": "hi"},
            {"role": "developer", "content": "", "tools": [tool("dynamic_b")]}
        ],
        "tools": [tool("global")]
    }));
    assert_eq!(merged, ["global", "dynamic_a", "dynamic_b"]);

    // Dynamic tools alone are still tools.
    let dynamic_only = effective_tool_names(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather")]},
            {"role": "user", "content": "weather?"}
        ]
    }));
    assert_eq!(dynamic_only, ["get_weather"]);

    // Tools on other roles are not part of the set.
    let none = effective_tool_names(json!({
        "model": "kimi-k3",
        "messages": [{"role": "user", "content": "hi"}]
    }));
    assert!(none.is_empty());
}

#[expect(clippy::expect_used, reason = "test helper")]
fn callable_tool_names(value: Value) -> Vec<String> {
    let req: ChatCompletionRequest = serde_json::from_value(value).expect("request deserializes");
    req.callable_tools()
        .iter()
        .map(|tool| tool.function.name.clone())
        .collect()
}

#[test]
fn tool_lists_are_borrowed_from_the_request_where_nothing_narrows_them() {
    let tool = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object"}}});
    let request = |value: Value| -> ChatCompletionRequest {
        serde_json::from_value(value).expect("request deserializes")
    };

    // Request-level tools and a choice that narrows nothing: the request's own list, as it is.
    let plain = request(json!({
        "model": "self-hosted-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [tool("a"), tool("b")],
        "tool_choice": "auto"
    }));
    assert!(matches!(plain.effective_tool_list(), Cow::Borrowed(tools) if tools.len() == 2));
    assert!(matches!(plain.callable_tools(), Cow::Borrowed(tools) if tools.len() == 2));

    // A named choice narrows: the narrowed list is the request's subset.
    let named = request(json!({
        "model": "self-hosted-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [tool("a"), tool("b")],
        "tool_choice": {"type": "function", "function": {"name": "b"}}
    }));
    assert!(matches!(named.effective_tool_list(), Cow::Borrowed(_)));
    assert!(
        matches!(named.callable_tools(), Cow::Owned(tools) if tools.len() == 1 && tools[0].function.name == "b")
    );

    // A tool declared on a message joins the request's: one list that chains both.
    let dynamic = request(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather")]},
            {"role": "user", "content": "hi"}
        ],
        "tools": [tool("a")]
    }));
    assert!(
        matches!(dynamic.effective_tool_list(), Cow::Owned(tools) if tools.len() == 2 && tools[1].function.name == "get_weather")
    );

    // No tools anywhere: an empty list, borrowed.
    let none = request(json!({
        "model": "self-hosted-model",
        "messages": [{"role": "user", "content": "hi"}]
    }));
    assert!(matches!(none.callable_tools(), Cow::Borrowed(tools) if tools.is_empty()));
}

#[test]
fn callable_tools_follow_tool_choice_across_request_and_dynamic_tools() {
    let tool = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object"}}});

    // `required` keeps every tool: request-level first, then dynamic.
    let required = callable_tool_names(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather")]},
            {"role": "user", "content": "what is the weather in beijing?"}
        ],
        "tools": [tool("get_stock_price")],
        "tool_choice": "required"
    }));
    assert_eq!(required, ["get_stock_price", "get_weather"]);

    // A named choice narrows dynamic tools the same way as request-level ones.
    let named = callable_tool_names(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather"), tool("get_time")]},
            {"role": "user", "content": "what time is it?"}
        ],
        "tool_choice": {"type": "function", "function": {"name": "get_time"}}
    }));
    assert_eq!(named, ["get_time"]);

    // `allowed_tools` keeps the listed functions from either origin.
    let allowed = callable_tool_names(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "developer", "content": "", "tools": [tool("get_weather")]},
            {"role": "user", "content": "hi"}
        ],
        "tools": [tool("get_stock_price"), tool("get_news")],
        "tool_choice": {"type": "allowed_tools", "mode": "required", "tools": [
            {"type": "function", "name": "get_news"},
            {"type": "function", "name": "get_weather"}
        ]}
    }));
    assert_eq!(allowed, ["get_news", "get_weather"]);

    // No tools anywhere: nothing the choice could force.
    let none = callable_tool_names(json!({
        "model": "kimi-k3",
        "messages": [{"role": "user", "content": "hi"}],
        "tool_choice": "auto"
    }));
    assert!(none.is_empty());
}

/// `declares_tools` on a request as the HTTP layer hands it on (normalized).
#[expect(clippy::expect_used, reason = "test helper")]
fn declares_tools(value: Value) -> bool {
    let mut req: ChatCompletionRequest =
        serde_json::from_value(value).expect("request deserializes");
    req.normalize();
    req.declares_tools()
}

#[test]
fn declares_tools_reads_request_and_message_declarations_alike() {
    let tool = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object"}}});
    let user = json!({"role": "user", "content": "hi"});

    // Request-level only.
    assert!(declares_tools(json!({
        "model": "kimi-k3",
        "messages": [user],
        "tools": [tool("get_time")]
    })));

    // Message-level only: not a request without tools.
    assert!(declares_tools(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather")]},
            user
        ]
    })));

    // Both.
    assert!(declares_tools(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "developer", "content": "", "tools": [tool("get_weather")]},
            user
        ],
        "tools": [tool("get_time")]
    })));

    // No declaration anywhere.
    assert!(!declares_tools(
        json!({"model": "kimi-k3", "messages": [user]})
    ));
}

#[test]
fn declares_tools_resolves_conflicting_declarations_as_effective_tools_does() {
    let tool = |name: &str| json!({"type": "function", "function": {"name": name, "parameters": {"type": "object"}}});
    let user = json!({"role": "user", "content": "hi"});

    // An empty request-level list beside a message's declaration still declares
    // tools, and the message's tool is the effective set; the empty list
    // switches the calls off through the normalizer's `tool_choice: none`, as
    // it does without the message.
    let mut empty_list: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "kimi-k3",
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather")]},
            user
        ],
        "tools": []
    }))
    .expect("request deserializes");
    empty_list.normalize();
    assert!(empty_list.declares_tools());
    assert_eq!(empty_list.effective_tools().count(), 1);
    assert!(matches!(
        empty_list.tool_choice,
        Some(ToolChoice::Value(ToolChoiceValue::None))
    ));

    // A message's declaration under a profile that reads none widens nothing,
    // with or without the normalizer's pass over foreign extensions.
    let unread: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "self-hosted-model",
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather")]},
            user
        ]
    }))
    .expect("request deserializes");
    assert!(!unread.declares_tools());
    assert_eq!(unread.effective_tools().count(), 0);
    assert!(!declares_tools(json!({
        "model": "self-hosted-model",
        "messages": [
            {"role": "system", "content": "", "tools": [tool("get_weather")]},
            user
        ]
    })));
}

#[test]
fn a_registered_alias_of_kimi_k3_takes_its_sampling_rules() {
    use openai_protocol::{profile::ProviderProfile, validated::Normalizable};
    // K3 is read from the names the served model is served under, not from
    // the name as sent: an opaque alias of a K3 model gets the contract's
    // sampling defaults and pins. Names unique to this test: the alias table
    // is process-wide.
    const ALIAS: &str = "chat-under-an-opaque-alias-of-k3";
    ProviderProfile::register_model_aliases([(ALIAS, "kimi-k3")]);
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Kimi);

    let mut req = sampling_request(ALIAS, json!({}));
    req.normalize();
    assert_eq!(req.temperature, Some(1.0));
    assert_eq!(req.top_p, Some(0.95));
    assert_eq!(req.presence_penalty, Some(0.0));
    assert_eq!(req.frequency_penalty, Some(0.0));
    assert_eq!(req.n, Some(1));
    assert!(req.validate().is_ok(), "defaults must satisfy the pins");

    let mut req = sampling_request(ALIAS, json!({"temperature": 0.3}));
    req.normalize();
    assert_eq!(
        error_codes(&req),
        vec!["temperature_not_allowed".to_string()],
        "the K3 temperature pin applies under the alias"
    );
}

#[test]
fn another_vendors_name_for_kimi_k3_takes_its_sampling_rules() {
    use openai_protocol::{profile::ProviderProfile, validated::Normalizable};
    // A GLM-named alias of `kimi-k3` takes the Kimi profile from the model it
    // reaches, and K3's pins with it: its own name carries no contract here.
    const ALIAS: &str = "glm-5-name-of-a-k3-model";
    ProviderProfile::register_model_aliases([(ALIAS, "kimi-k3")]);
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Kimi);

    let mut req = sampling_request(ALIAS, json!({}));
    req.normalize();
    assert_eq!(req.temperature, Some(1.0));
    let mut req = sampling_request(ALIAS, json!({"temperature": 0.3}));
    req.normalize();
    assert_eq!(
        error_codes(&req),
        vec!["temperature_not_allowed".to_string()]
    );
}
