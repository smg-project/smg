use openai_protocol::messages::CreateMessageRequest;
use serde_json::{json, Value};
use validator::Validate;

#[expect(clippy::expect_used, reason = "test helper")]
fn message_request(extra: Value) -> Result<CreateMessageRequest, serde_json::Error> {
    let mut body = json!({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}]
    });
    body.as_object_mut()
        .expect("object")
        .extend(extra.as_object().expect("object").clone());
    serde_json::from_value(body)
}

/// An `mcp_toolset` tool requires at least one entry in `mcp_servers`: both an
/// omitted list and an empty list are refused with `mcp_servers_required`, and
/// a configured server passes.
#[test]
fn an_mcp_toolset_requires_mcp_servers() {
    let toolset = json!([{"type": "mcp_toolset", "mcp_server_name": "brave"}]);
    for body in [
        json!({"tools": toolset}),
        json!({"tools": toolset, "mcp_servers": []}),
    ] {
        let req = message_request(body.clone()).unwrap();
        let Err(errors) = req.validate() else {
            panic!("{body} is accepted");
        };
        let error = &errors.field_errors()["__all__"][0];
        assert_eq!(error.code, "mcp_servers_required", "{body}");
        assert!(!error.params.contains_key("field"), "{body}");
        assert_eq!(
            error.message.as_deref(),
            Some("mcp_servers is required when mcp_toolset tools are present"),
            "{body}"
        );
    }

    let valid = message_request(json!({
        "tools": toolset,
        "mcp_servers": [{"type": "url", "name": "brave", "url": "https://example.com/mcp"}]
    }))
    .unwrap();
    assert!(valid.validate().is_ok());
}

/// A custom tool declared with an empty name is refused under
/// `invalid_tool_name` with its index in `tools`; a non-empty valid name
/// passes.
#[test]
fn a_custom_tool_name_cannot_be_empty() {
    let custom = |name: &str| json!({"name": name, "input_schema": {"type": "object"}});
    for (tools, index) in [
        (json!([custom("")]), 0),
        (json!([custom("get_weather"), custom("")]), 1),
    ] {
        let req = message_request(json!({"tools": tools})).unwrap();
        let Err(errors) = req.validate() else {
            panic!("index {index} is accepted");
        };
        let error = &errors.field_errors()["__all__"][0];
        assert_eq!(error.code, "invalid_tool_name", "index {index}");
        assert!(!error.params.contains_key("field"), "index {index}");
        assert_eq!(
            error.message.as_deref(),
            Some(
                format!(
                    "tools.{index}.custom.name: String should match pattern '^[a-zA-Z0-9_-]{{1,128}}$'"
                )
                .as_str()
            ),
            "index {index}"
        );
    }

    let valid = message_request(json!({"tools": [custom("get_weather")]})).unwrap();
    assert!(valid.validate().is_ok());
}

const BASE: &str =
    r#""model":"claude-3","messages":[{"role":"user","content":"Hello"}],"max_tokens":1024"#;

const OPT_FIELDS: &[(&str, &str)] = &[
    ("metadata", r#"{"user_id":"u1"}"#),
    ("service_tier", r#""auto""#),
    ("stop_sequences", r#"["STOP","END"]"#),
    ("stream", "true"),
    ("system", r#""Be concise.""#),
    ("temperature", "0.7"),
    ("thinking", r#"{"type":"enabled","budget_tokens":1024}"#),
    ("tool_choice", r#"{"type":"auto"}"#),
    (
        "tools",
        r#"[{"name":"get_weather","input_schema":{"type":"object"}}]"#,
    ),
    ("top_k", "40"),
    ("top_p", "0.9"),
    ("container", r#""ctr_123""#),
    (
        "mcp_servers",
        r#"[{"type":"url","name":"srv","url":"https://example.com"}]"#,
    ),
    ("thread", r#"{"type":"create"}"#),
    ("rid", r#""req-42""#),
    ("output_config", r#"{"effort":"high","extra_cfg":1}"#),
    (
        "output_format",
        r#"{"type":"json_schema","schema":{"type":"object"}}"#,
    ),
];

/// Every known field deserializes identically across `from_str`, `from_slice`,
/// and `from_value` in both required-first and optional-first key orders, and
/// unknown keys land in `other` preserving insertion order with last-value-wins.
#[test]
fn create_message_request_reads_all_known_and_unknown_fields() {
    let all_opts: String = OPT_FIELDS
        .iter()
        .map(|(k, v)| format!("\"{k}\":{v}"))
        .collect::<Vec<_>>()
        .join(",");
    let req_first = format!("{{{BASE},{all_opts},\"zz\":1,\"yy\":{{\"nested\":[true,null]}}}}");
    let opt_first =
        format!("{{{all_opts},\"zz\":0,\"zz\":1,\"yy\":{{\"nested\":[true,null]}},{BASE}}}");

    let a: CreateMessageRequest = serde_json::from_str(&req_first).expect("req-first");
    let b: CreateMessageRequest = serde_json::from_slice(opt_first.as_bytes()).expect("opt-first");
    let c: CreateMessageRequest =
        serde_json::from_value(serde_json::from_str::<Value>(&req_first).unwrap())
            .expect("from_value");

    let ja = serde_json::to_value(&a).unwrap();
    let jb = serde_json::to_value(&b).unwrap();
    let jc = serde_json::to_value(&c).unwrap();
    assert_eq!(ja, jb);
    assert_eq!(ja, jc);
    assert_eq!(a.model, "claude-3");
    assert_eq!(a.max_tokens, 1024);
    assert_eq!(a.messages.len(), 1);
    for &(k, v) in OPT_FIELDS {
        let expected: Value = serde_json::from_str(v).unwrap();
        assert_eq!(ja.get(k), Some(&expected), "optional field `{k}`");
    }
    assert_eq!(a.other.get("zz"), Some(&json!(1)));
    assert_eq!(a.other.get("yy"), Some(&json!({"nested": [true, null]})));
    assert_eq!(b.other.get("zz"), Some(&json!(1)));

    for body in [
        format!("{{{BASE},\"z\":1,\"a\":2,\"z\":3}}"),
        format!("{{\"stream\":true,{BASE},\"z\":1,\"a\":2,\"z\":3}}"),
        format!("{{{BASE},\"z\":1,\"stream\":true,\"a\":2,\"z\":3}}"),
    ] {
        let parsed: CreateMessageRequest = serde_json::from_str(&body).expect("other order");
        let keys: Vec<&str> = parsed.other.keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["z", "a"], "insertion order for {body}");
        assert_eq!(parsed.other.get("z"), Some(&json!(3)));
        assert_eq!(parsed.other.get("a"), Some(&json!(2)));
    }

    // Explicit `null` on every optional field deserializes as `None`.
    let all_nulls: String = OPT_FIELDS
        .iter()
        .map(|(k, _)| format!("\"{k}\":null"))
        .collect::<Vec<_>>()
        .join(",");
    let nulled: CreateMessageRequest =
        serde_json::from_str(&format!("{{{BASE},{all_nulls}}}")).expect("all nulls");
    let minimal: CreateMessageRequest =
        serde_json::from_str(&format!("{{{BASE}}}")).expect("minimal");
    assert_eq!(
        serde_json::to_value(&nulled).unwrap(),
        serde_json::to_value(&minimal).unwrap()
    );
    assert!(minimal.other.is_empty());
}

/// Every known field rejects duplicates (including `null` + value, `null` +
/// `null`, escaped key repeats, and duplicates after entering the optional loop),
/// missing required fields report in declaration order (`model`, `messages`,
/// `max_tokens`), and non-object roots are rejected.
#[test]
fn create_message_request_refuses_duplicates_missing_fields_and_non_maps() {
    for &(k, v) in OPT_FIELDS {
        for body in [
            format!("{{{BASE},\"{k}\":{v},\"{k}\":{v}}}"),
            format!("{{{BASE},\"{k}\":null,\"{k}\":{v}}}"),
            format!("{{{BASE},\"{k}\":{v},\"{k}\":null}}"),
            format!("{{{BASE},\"{k}\":null,\"{k}\":null}}"),
        ] {
            let err = serde_json::from_str::<CreateMessageRequest>(&body)
                .expect_err(&format!("duplicate {k} must fail: {body}"))
                .to_string();
            assert!(
                err.contains(&format!("duplicate field `{k}`")),
                "unexpected error for {k}: {err}"
            );
        }
    }

    for (name, body) in [
        ("model", format!("{{{BASE},\"\\u006dodel\":\"b\"}}")),
        ("messages", format!("{{{BASE},\"messages\":[]}}")),
        ("max_tokens", format!("{{{BASE},\"max_tokens\":2}}")),
        (
            "model",
            format!("{{\"stream\":true,{BASE},\"model\":\"b\"}}"),
        ),
        (
            "messages",
            format!("{{\"stream\":true,{BASE},\"messages\":[]}}"),
        ),
        (
            "max_tokens",
            format!("{{\"stream\":true,{BASE},\"max_tokens\":2}}"),
        ),
    ] {
        let err = serde_json::from_str::<CreateMessageRequest>(&body)
            .expect_err(&format!("duplicate {name} must fail"))
            .to_string();
        assert!(
            err.contains(&format!("duplicate field `{name}`")),
            "unexpected error for {name}: {err}"
        );
    }

    for (body, expected_missing) in [
        ("{}", "model"),
        (r#"{"max_tokens":1}"#, "model"),
        (r#"{"messages":[],"max_tokens":1}"#, "model"),
        (r#"{"model":"m"}"#, "messages"),
        (r#"{"model":"m","max_tokens":1}"#, "messages"),
        (r#"{"model":"m","messages":[]}"#, "max_tokens"),
        (r#"{"stream":true,"model":"m","messages":[]}"#, "max_tokens"),
    ] {
        let err = serde_json::from_str::<CreateMessageRequest>(body)
            .expect_err(&format!("missing {expected_missing} must fail"))
            .to_string();
        assert!(
            err.contains(&format!("missing field `{expected_missing}`")),
            "body {body} gave: {err}"
        );
    }

    for non_map in ["[]", r#"["m",[],1]"#, "null", "42", r#""hi""#] {
        let err = serde_json::from_str::<CreateMessageRequest>(non_map)
            .expect_err(&format!("non-map {non_map} must fail"))
            .to_string();
        assert!(
            err.contains("struct CreateMessageRequest"),
            "non-map {non_map} gave: {err}"
        );
    }
}
