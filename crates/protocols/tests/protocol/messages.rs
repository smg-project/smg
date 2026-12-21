use openai_protocol::messages::{
    CacheCreation, CharLocationCitation, Citation, ContentBlock, ContentBlockDelta,
    CreateMessageRequest, ErrorResponse, Message, MessageDelta, MessageDeltaUsage,
    MessageStreamEvent, OutputTokensDetails, ServerToolUsage, StopReason, ToolResultContent,
    ToolSearchToolResultContent, ToolSearchToolResultError, ToolSearchToolResultErrorCode,
    ToolUseCaller, Usage, WebSearchResultBlock, WebSearchToolResultContent,
};
use serde::Serialize;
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

fn assert_json_serializers_agree<T: Serialize + serde::de::DeserializeOwned>(
    value: &T,
) -> serde_json::Result<String> {
    let s = serde_json::to_string(value)?;
    assert_eq!(serde_json::to_vec(value)?, s.as_bytes());
    let val = serde_json::to_value(value)?;
    assert_eq!(serde_json::to_string(&val)?, s);
    let pretty = serde_json::to_string_pretty(value)?;
    assert_eq!(pretty, serde_json::to_string_pretty(&val)?);
    let back: T = serde_json::from_str(&s)?;
    assert_eq!(serde_json::to_string(&back)?, s);
    Ok(s)
}

#[test]
fn messages_response_usage_content_block_and_stream_event_direct_serialize_parity() {
    // All 128 bitmasks of messages::Usage: 5 #[serialize_always] options write null when None,
    // while server_tool_use and output_tokens_details are omitted when None.
    for mask in 0u8..128 {
        let usage = Usage {
            input_tokens: 12,
            output_tokens: 9,
            cache_creation_input_tokens: (mask & 1 != 0).then_some(3),
            cache_read_input_tokens: (mask & 2 != 0).then_some(4),
            cache_creation: (mask & 4 != 0).then_some(CacheCreation {
                ephemeral_5m_input_tokens: 5,
                ephemeral_1h_input_tokens: 6,
            }),
            server_tool_use: (mask & 8 != 0).then_some(ServerToolUsage {
                web_search_requests: 2,
            }),
            service_tier: (mask & 16 != 0).then(|| "standard".to_string()),
            inference_geo: (mask & 32 != 0).then(|| "not_available".to_string()),
            output_tokens_details: (mask & 64 != 0)
                .then_some(OutputTokensDetails { thinking_tokens: 8 }),
        };
        let s = assert_json_serializers_agree(&usage).unwrap();
        let mut expected =
            String::from(r#"{"input_tokens":12,"output_tokens":9,"cache_creation_input_tokens":"#);
        expected.push_str(if mask & 1 != 0 { "3" } else { "null" });
        expected.push_str(r#","cache_read_input_tokens":"#);
        expected.push_str(if mask & 2 != 0 { "4" } else { "null" });
        expected.push_str(r#","cache_creation":"#);
        expected.push_str(if mask & 4 != 0 {
            r#"{"ephemeral_5m_input_tokens":5,"ephemeral_1h_input_tokens":6}"#
        } else {
            "null"
        });
        if mask & 8 != 0 {
            expected.push_str(r#","server_tool_use":{"web_search_requests":2}"#);
        }
        expected.push_str(r#","service_tier":"#);
        expected.push_str(if mask & 16 != 0 {
            r#""standard""#
        } else {
            "null"
        });
        expected.push_str(r#","inference_geo":"#);
        expected.push_str(if mask & 32 != 0 {
            r#""not_available""#
        } else {
            "null"
        });
        if mask & 64 != 0 {
            expected.push_str(r#","output_tokens_details":{"thinking_tokens":8}"#);
        }
        expected.push('}');
        assert_eq!(s, expected, "usage mask {mask}");
    }

    // All 7 StopReason variants + None and Message always-written nullable fields.
    for (reason, expected_reason) in [
        (None, "null"),
        (Some(StopReason::EndTurn), r#""end_turn""#),
        (Some(StopReason::MaxTokens), r#""max_tokens""#),
        (Some(StopReason::StopSequence), r#""stop_sequence""#),
        (Some(StopReason::ToolUse), r#""tool_use""#),
        (Some(StopReason::PauseTurn), r#""pause_turn""#),
        (Some(StopReason::Refusal), r#""refusal""#),
        (
            Some(StopReason::ModelContextWindowExceeded),
            r#""model_context_window_exceeded""#,
        ),
    ] {
        let msg = Message {
            id: "msg_1".to_string(),
            message_type: "message".to_string(),
            role: "assistant".to_string(),
            content: vec![ContentBlock::Text {
                text: "hi".to_string(),
                citations: None,
            }],
            model: "m".to_string(),
            stop_reason: reason,
            stop_sequence: None,
            stop_details: None,
            usage: Usage::from_counts(1, 2),
            container: None,
        };
        let s = assert_json_serializers_agree(&msg).unwrap();
        assert_eq!(
            s,
            format!(
                r#"{{"id":"msg_1","type":"message","role":"assistant","content":[{{"type":"text","text":"hi"}}],"model":"m","stop_reason":{expected_reason},"stop_sequence":null,"stop_details":null,"usage":{{"input_tokens":1,"output_tokens":2,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0}},"service_tier":"standard","inference_geo":"not_available"}},"container":null}}"#
            )
        );
    }

    // Full golden Message with every nullable key populated (Some).
    let populated_msg = Message {
        id: "msg_full".to_string(),
        message_type: "message".to_string(),
        role: "assistant".to_string(),
        content: vec![ContentBlock::Text {
            text: "done".to_string(),
            citations: None,
        }],
        model: "m".to_string(),
        stop_reason: Some(StopReason::StopSequence),
        stop_sequence: Some("\nEND".to_string()),
        stop_details: Some(json!({"type": "refusal", "category": "cyber"})),
        usage: Usage::from_counts(3, 4),
        container: Some(json!({"id": "cntr_1", "expires_at": "2026-12-21T00:00:00Z"})),
    };
    assert_eq!(
        assert_json_serializers_agree(&populated_msg).unwrap(),
        r#"{"id":"msg_full","type":"message","role":"assistant","content":[{"type":"text","text":"done"}],"model":"m","stop_reason":"stop_sequence","stop_sequence":"\nEND","stop_details":{"type":"refusal","category":"cyber"},"usage":{"input_tokens":3,"output_tokens":4,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"service_tier":"standard","inference_geo":"not_available"},"container":{"id":"cntr_1","expires_at":"2026-12-21T00:00:00Z"}}"#
    );

    // All 11 ContentBlock variants, 3 ToolUseCaller variants, 5 ContentBlockDelta, 8 MessageStreamEvent.
    let citation = Citation::CharLocation(CharLocationCitation {
        cited_text: "abc".to_string(),
        document_index: 0,
        document_title: Some("doc".to_string()),
        start_char_index: 1,
        end_char_index: 4,
        file_id: None,
    });
    let blocks: Vec<(ContentBlock, &str)> = vec![
        (
            ContentBlock::Text {
                text: "hi".to_string(),
                citations: None,
            },
            r#"{"type":"text","text":"hi"}"#,
        ),
        (
            ContentBlock::Text {
                text: "hi".to_string(),
                citations: Some(vec![citation.clone()]),
            },
            r#"{"type":"text","text":"hi","citations":[{"type":"char_location","cited_text":"abc","document_index":0,"document_title":"doc","start_char_index":1,"end_char_index":4}]}"#,
        ),
        (
            ContentBlock::ToolUse {
                id: "t1".to_string(),
                name: "f".to_string(),
                input: json!({"a": 1}),
                caller: ToolUseCaller::Direct,
            },
            r#"{"type":"tool_use","id":"t1","name":"f","input":{"a":1},"caller":{"type":"direct"}}"#,
        ),
        (
            ContentBlock::ToolUse {
                id: "t2".to_string(),
                name: "f".to_string(),
                input: json!({}),
                caller: ToolUseCaller::CodeExecution20250825 {
                    tool_id: "srv_1".to_string(),
                },
            },
            r#"{"type":"tool_use","id":"t2","name":"f","input":{},"caller":{"type":"code_execution_20250825","tool_id":"srv_1"}}"#,
        ),
        (
            ContentBlock::ToolUse {
                id: "t3".to_string(),
                name: "f".to_string(),
                input: json!({}),
                caller: ToolUseCaller::Other(json!({"type": "future", "k": 1})),
            },
            r#"{"type":"tool_use","id":"t3","name":"f","input":{},"caller":{"type":"future","k":1}}"#,
        ),
        (
            ContentBlock::Thinking {
                thinking: "t".to_string(),
                signature: "s".to_string(),
            },
            r#"{"type":"thinking","thinking":"t","signature":"s"}"#,
        ),
        (
            ContentBlock::RedactedThinking {
                data: "d".to_string(),
            },
            r#"{"type":"redacted_thinking","data":"d"}"#,
        ),
        (
            ContentBlock::ServerToolUse {
                id: "s1".to_string(),
                name: "web_search".to_string(),
                input: json!({"q": "r"}),
            },
            r#"{"type":"server_tool_use","id":"s1","name":"web_search","input":{"q":"r"}}"#,
        ),
        (
            ContentBlock::WebSearchToolResult {
                tool_use_id: "s1".to_string(),
                content: WebSearchToolResultContent::Results(vec![WebSearchResultBlock {
                    block_type: "web_search_result".to_string(),
                    title: "T".to_string(),
                    url: "https://example.com".to_string(),
                    encrypted_content: "e".to_string(),
                    page_age: None,
                }]),
            },
            r#"{"type":"web_search_tool_result","tool_use_id":"s1","content":[{"type":"web_search_result","title":"T","url":"https://example.com","encrypted_content":"e","page_age":null}]}"#,
        ),
        (
            ContentBlock::ToolSearchToolResult {
                tool_use_id: "s2".to_string(),
                content: ToolSearchToolResultContent::Error(ToolSearchToolResultError {
                    error_type: "tool_search_tool_result_error".to_string(),
                    error_code: ToolSearchToolResultErrorCode::Unavailable,
                    error_message: None,
                }),
            },
            r#"{"type":"tool_search_tool_result","tool_use_id":"s2","content":{"type":"tool_search_tool_result_error","error_code":"unavailable"}}"#,
        ),
        (
            ContentBlock::ToolReference {
                tool_name: "calc".to_string(),
                description: None,
            },
            r#"{"type":"tool_reference","tool_name":"calc"}"#,
        ),
        (
            ContentBlock::ToolReference {
                tool_name: "calc".to_string(),
                description: Some("math".to_string()),
            },
            r#"{"type":"tool_reference","tool_name":"calc","description":"math"}"#,
        ),
        (
            ContentBlock::McpToolUse {
                id: "m1".to_string(),
                name: "s".to_string(),
                server_name: "brave".to_string(),
                input: json!({}),
            },
            r#"{"type":"mcp_tool_use","id":"m1","name":"s","server_name":"brave","input":{}}"#,
        ),
        (
            ContentBlock::McpToolResult {
                tool_use_id: "m1".to_string(),
                content: None,
                is_error: None,
            },
            r#"{"type":"mcp_tool_result","tool_use_id":"m1","content":null,"is_error":null}"#,
        ),
        (
            ContentBlock::McpToolResult {
                tool_use_id: "m1".to_string(),
                content: Some(ToolResultContent::String("ok".to_string())),
                is_error: Some(false),
            },
            r#"{"type":"mcp_tool_result","tool_use_id":"m1","content":"ok","is_error":false}"#,
        ),
        (
            ContentBlock::Other(json!({"type": "web_fetch_result", "ok": true})),
            r#"{"type":"web_fetch_result","ok":true}"#,
        ),
    ];
    for (block, expected) in &blocks {
        assert_eq!(assert_json_serializers_agree(block).unwrap(), *expected);
    }

    let events: Vec<(MessageStreamEvent, &str)> = vec![
        (
            MessageStreamEvent::MessageStop,
            r#"{"type":"message_stop"}"#,
        ),
        (MessageStreamEvent::Ping, r#"{"type":"ping"}"#),
        (
            MessageStreamEvent::ContentBlockStop { index: 2 },
            r#"{"type":"content_block_stop","index":2}"#,
        ),
        (
            MessageStreamEvent::ContentBlockStart {
                index: 0,
                content_block: blocks[0].0.clone(),
            },
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":"hi"}}"#,
        ),
        (
            MessageStreamEvent::ContentBlockDelta {
                index: 0,
                delta: ContentBlockDelta::TextDelta {
                    text: "Hello".to_string(),
                },
            },
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#,
        ),
        (
            MessageStreamEvent::ContentBlockDelta {
                index: 1,
                delta: ContentBlockDelta::InputJsonDelta {
                    partial_json: "{".to_string(),
                },
            },
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{"}}"#,
        ),
        (
            MessageStreamEvent::ContentBlockDelta {
                index: 2,
                delta: ContentBlockDelta::ThinkingDelta {
                    thinking: "t".to_string(),
                },
            },
            r#"{"type":"content_block_delta","index":2,"delta":{"type":"thinking_delta","thinking":"t"}}"#,
        ),
        (
            MessageStreamEvent::ContentBlockDelta {
                index: 3,
                delta: ContentBlockDelta::SignatureDelta {
                    signature: "s".to_string(),
                },
            },
            r#"{"type":"content_block_delta","index":3,"delta":{"type":"signature_delta","signature":"s"}}"#,
        ),
        (
            MessageStreamEvent::ContentBlockDelta {
                index: 4,
                delta: ContentBlockDelta::CitationsDelta { citation },
            },
            r#"{"type":"content_block_delta","index":4,"delta":{"type":"citations_delta","citation":{"type":"char_location","cited_text":"abc","document_index":0,"document_title":"doc","start_char_index":1,"end_char_index":4}}}"#,
        ),
        (
            MessageStreamEvent::MessageDelta {
                delta: MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    stop_sequence: None,
                    stop_details: None,
                    container: None,
                },
                usage: MessageDeltaUsage {
                    output_tokens: 9,
                    input_tokens: Some(10),
                    cache_creation_input_tokens: Some(0),
                    cache_read_input_tokens: Some(0),
                    server_tool_use: None,
                    output_tokens_details: Some(OutputTokensDetails { thinking_tokens: 3 }),
                },
            },
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"container":null},"usage":{"output_tokens":9,"input_tokens":10,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens_details":{"thinking_tokens":3}}}"#,
        ),
        (
            MessageStreamEvent::Error {
                error: ErrorResponse::new("overloaded_error", "busy"),
            },
            r#"{"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#,
        ),
    ];
    for (ev, expected) in &events {
        assert_eq!(assert_json_serializers_agree(ev).unwrap(), *expected);
    }
    let start = MessageStreamEvent::MessageStart {
        message: Message {
            id: "m1".to_string(),
            message_type: "message".to_string(),
            role: "assistant".to_string(),
            content: vec![],
            model: "m".to_string(),
            stop_reason: None,
            stop_sequence: None,
            stop_details: None,
            usage: Usage::from_counts(1, 0),
            container: None,
        },
    };
    let start_s = assert_json_serializers_agree(&start).unwrap();
    assert_eq!(
        start_s,
        r#"{"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","content":[],"model":"m","stop_reason":null,"stop_sequence":null,"stop_details":null,"usage":{"input_tokens":1,"output_tokens":0,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"service_tier":"standard","inference_geo":"not_available"},"container":null}}"#
    );
}

#[test]
fn messages_direct_serialize_preserves_non_json_option_and_enum_data_model() {
    use std::fmt;

    use serde::{
        de::{self, Deserialize, Deserializer, IntoDeserializer, SeqAccess, Visitor},
        ser::{self, SerializeMap, SerializeSeq, SerializeStruct, Serializer},
    };

    #[derive(Debug, Clone, PartialEq)]
    enum Tok {
        Bool(bool),
        U32(u32),
        Str(String),
        None,
        Some,
        UnitVariant(&'static str, u32, &'static str),
        SeqStart(usize),
        StructStart(&'static str, usize),
        Field(&'static str),
        SkipField(&'static str),
        StructEnd,
    }

    #[derive(Debug)]
    struct SerDeErr(String);
    impl fmt::Display for SerDeErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }
    impl std::error::Error for SerDeErr {}
    impl ser::Error for SerDeErr {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }
    impl de::Error for SerDeErr {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct Rec(Vec<Tok>);
    impl Serializer for &mut Rec {
        type Ok = ();
        type Error = SerDeErr;
        type SerializeSeq = Self;
        type SerializeTuple = ser::Impossible<(), SerDeErr>;
        type SerializeTupleStruct = ser::Impossible<(), SerDeErr>;
        type SerializeTupleVariant = ser::Impossible<(), SerDeErr>;
        type SerializeMap = Self;
        type SerializeStruct = Self;
        type SerializeStructVariant = ser::Impossible<(), SerDeErr>;

        fn serialize_bool(self, v: bool) -> Result<(), SerDeErr> {
            self.0.push(Tok::Bool(v));
            Ok(())
        }
        fn serialize_i8(self, _: i8) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_i16(self, _: i16) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_i32(self, _: i32) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_i64(self, _: i64) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_u8(self, _: u8) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_u16(self, _: u16) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_u32(self, v: u32) -> Result<(), SerDeErr> {
            self.0.push(Tok::U32(v));
            Ok(())
        }
        fn serialize_u64(self, _: u64) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_f32(self, _: f32) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_f64(self, _: f64) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_char(self, _: char) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_str(self, v: &str) -> Result<(), SerDeErr> {
            self.0.push(Tok::Str(v.to_owned()));
            Ok(())
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_none(self) -> Result<(), SerDeErr> {
            self.0.push(Tok::None);
            Ok(())
        }
        fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), SerDeErr> {
            self.0.push(Tok::Some);
            value.serialize(self)
        }
        fn serialize_unit(self) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_unit_variant(
            self,
            name: &'static str,
            variant_index: u32,
            variant: &'static str,
        ) -> Result<(), SerDeErr> {
            self.0.push(Tok::UnitVariant(name, variant_index, variant));
            Ok(())
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            value: &T,
        ) -> Result<(), SerDeErr> {
            value.serialize(self)
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<(), SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, SerDeErr> {
            self.0.push(Tok::SeqStart(len.unwrap_or(0)));
            Ok(self)
        }
        fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleStruct, SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleVariant, SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
        fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, SerDeErr> {
            Ok(self)
        }
        fn serialize_struct(
            self,
            name: &'static str,
            len: usize,
        ) -> Result<Self::SerializeStruct, SerDeErr> {
            self.0.push(Tok::StructStart(name, len));
            Ok(self)
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeStructVariant, SerDeErr> {
            Err(SerDeErr("unsupported".into()))
        }
    }
    impl SerializeSeq for &mut Rec {
        type Ok = ();
        type Error = SerDeErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerDeErr> {
            value.serialize(&mut **self)
        }
        fn end(self) -> Result<(), SerDeErr> {
            Ok(())
        }
    }
    impl SerializeMap for &mut Rec {
        type Ok = ();
        type Error = SerDeErr;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), SerDeErr> {
            key.serialize(&mut **self)
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), SerDeErr> {
            value.serialize(&mut **self)
        }
        fn end(self) -> Result<(), SerDeErr> {
            Ok(())
        }
    }
    impl SerializeStruct for &mut Rec {
        type Ok = ();
        type Error = SerDeErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            value: &T,
        ) -> Result<(), SerDeErr> {
            self.0.push(Tok::Field(key));
            value.serialize(&mut **self)
        }
        fn skip_field(&mut self, key: &'static str) -> Result<(), SerDeErr> {
            self.0.push(Tok::SkipField(key));
            Ok(())
        }
        fn end(self) -> Result<(), SerDeErr> {
            self.0.push(Tok::StructEnd);
            Ok(())
        }
    }

    // Strict positional non-JSON deserializer (bincode-style: reads Option tags & enum indices).
    struct PosDe<'a> {
        toks: &'a [Tok],
        pos: usize,
    }
    impl<'a> PosDe<'a> {
        fn next(&mut self) -> Result<&'a Tok, SerDeErr> {
            let t = self
                .toks
                .get(self.pos)
                .ok_or_else(|| SerDeErr("eof".into()))?;
            self.pos += 1;
            Ok(t)
        }
    }
    impl<'de> Deserializer<'de> for &mut PosDe<'de> {
        type Error = SerDeErr;
        fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, SerDeErr> {
            Err(SerDeErr(
                "positional deserializer forbids deserialize_any".into(),
            ))
        }
        fn deserialize_u32<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SerDeErr> {
            match self.next()? {
                Tok::U32(v) => visitor.visit_u32(*v),
                other => Err(SerDeErr(format!("expected U32, got {other:?}"))),
            }
        }
        fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SerDeErr> {
            match self.next()? {
                Tok::Str(s) => visitor.visit_str(s),
                other => Err(SerDeErr(format!("expected Str, got {other:?}"))),
            }
        }
        fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SerDeErr> {
            self.deserialize_str(visitor)
        }
        fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SerDeErr> {
            match self.next()? {
                Tok::None => visitor.visit_none(),
                Tok::Some => visitor.visit_some(self),
                other => Err(SerDeErr(format!("expected Option tag, got {other:?}"))),
            }
        }
        fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, SerDeErr> {
            let len = match self.next()? {
                Tok::SeqStart(n) => *n,
                other => return Err(SerDeErr(format!("expected SeqStart, got {other:?}"))),
            };
            struct Seq<'a, 'de> {
                de: &'a mut PosDe<'de>,
                rem: usize,
            }
            impl<'de> SeqAccess<'de> for Seq<'_, 'de> {
                type Error = SerDeErr;
                fn next_element_seed<T: de::DeserializeSeed<'de>>(
                    &mut self,
                    seed: T,
                ) -> Result<Option<T::Value>, SerDeErr> {
                    if self.rem == 0 {
                        return Ok(None);
                    }
                    self.rem -= 1;
                    seed.deserialize(&mut *self.de).map(Some)
                }
            }
            visitor.visit_seq(Seq { de: self, rem: len })
        }
        fn deserialize_struct<V: Visitor<'de>>(
            self,
            expected_name: &'static str,
            fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, SerDeErr> {
            match self.next()? {
                Tok::StructStart(name, len) if *name == expected_name && *len == fields.len() => {}
                other => {
                    return Err(SerDeErr(format!(
                        "expected StructStart({expected_name}, {}), got {other:?}",
                        fields.len()
                    )));
                }
            }
            struct StructSeq<'a, 'de> {
                de: &'a mut PosDe<'de>,
                fields: &'static [&'static str],
                idx: usize,
            }
            impl<'de> SeqAccess<'de> for StructSeq<'_, 'de> {
                type Error = SerDeErr;
                fn next_element_seed<T: de::DeserializeSeed<'de>>(
                    &mut self,
                    seed: T,
                ) -> Result<Option<T::Value>, SerDeErr> {
                    let Some(&expected_key) = self.fields.get(self.idx) else {
                        return Ok(None);
                    };
                    self.idx += 1;
                    match self.de.next()? {
                        Tok::Field(k) if *k == expected_key => {
                            seed.deserialize(&mut *self.de).map(Some)
                        }
                        other => Err(SerDeErr(format!(
                            "expected Field({expected_key}), got {other:?}"
                        ))),
                    }
                }
            }
            let out = visitor.visit_seq(StructSeq {
                de: self,
                fields,
                idx: 0,
            })?;
            match self.next()? {
                Tok::StructEnd => Ok(out),
                other => Err(SerDeErr(format!("expected StructEnd, got {other:?}"))),
            }
        }
        fn deserialize_enum<V: Visitor<'de>>(
            self,
            expected_name: &'static str,
            _variants: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, SerDeErr> {
            let idx = match self.next()? {
                Tok::UnitVariant(name, idx, _) if *name == expected_name => *idx,
                other => {
                    return Err(SerDeErr(format!(
                        "expected UnitVariant({expected_name}), got {other:?}"
                    )));
                }
            };
            visitor.visit_enum(idx.into_deserializer())
        }
        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 u8 u16 u64 f32 f64 char bytes byte_buf unit
            unit_struct newtype_struct tuple tuple_struct map identifier ignored_any
        }
    }

    // 1. Fully populated Usage (mask 127) must round-trip positionally with Some tags on every Option.
    let full_usage = Usage {
        input_tokens: 12,
        output_tokens: 9,
        cache_creation_input_tokens: Some(3),
        cache_read_input_tokens: Some(4),
        cache_creation: Some(CacheCreation {
            ephemeral_5m_input_tokens: 5,
            ephemeral_1h_input_tokens: 6,
        }),
        server_tool_use: Some(ServerToolUsage {
            web_search_requests: 2,
        }),
        service_tier: Some("standard".to_string()),
        inference_geo: Some("not_available".to_string()),
        output_tokens_details: Some(OutputTokensDetails { thinking_tokens: 8 }),
    };
    let mut rec = Rec(Vec::new());
    full_usage.serialize(&mut rec).unwrap();
    let mut de = PosDe {
        toks: &rec.0,
        pos: 0,
    };
    let back_usage = Usage::deserialize(&mut de).expect("mask-127 Usage positional round-trip");
    assert_eq!(de.pos, rec.0.len());
    assert_eq!(
        serde_json::to_string(&back_usage).unwrap(),
        serde_json::to_string(&full_usage).unwrap()
    );

    // 2. All-None Usage (mask 0) emits five Tok::None markers plus two SkipField markers;
    //    Usage::from_counts (mask 55) emits five Some markers plus the same two SkipField markers.
    let all_none_usage = Usage {
        input_tokens: 1,
        output_tokens: 2,
        cache_creation_input_tokens: None,
        cache_read_input_tokens: None,
        cache_creation: None,
        server_tool_use: None,
        service_tier: None,
        inference_geo: None,
        output_tokens_details: None,
    };
    let mut rec_none = Rec(Vec::new());
    all_none_usage.serialize(&mut rec_none).unwrap();
    for field in [
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "cache_creation",
        "service_tier",
        "inference_geo",
    ] {
        assert!(
            rec_none
                .0
                .windows(2)
                .any(|w| w == [Tok::Field(field), Tok::None]),
            "expected None marker for {field}"
        );
    }
    assert_eq!(rec_none.0.iter().filter(|t| **t == Tok::None).count(), 5);
    assert!(rec_none.0.contains(&Tok::SkipField("server_tool_use")));
    assert!(rec_none
        .0
        .contains(&Tok::SkipField("output_tokens_details")));

    let mut rec_from_counts = Rec(Vec::new());
    Usage::from_counts(1, 2)
        .serialize(&mut rec_from_counts)
        .unwrap();
    assert_eq!(
        rec_from_counts
            .0
            .iter()
            .filter(|t| **t == Tok::Some)
            .count(),
        5
    );
    assert!(rec_from_counts
        .0
        .contains(&Tok::SkipField("server_tool_use")));
    assert!(rec_from_counts
        .0
        .contains(&Tok::SkipField("output_tokens_details")));

    // 3. Message with every StopReason variant encodes UnitVariant (not bare Str) and round-trips.
    for (idx, (reason, variant)) in [
        (StopReason::EndTurn, "end_turn"),
        (StopReason::MaxTokens, "max_tokens"),
        (StopReason::StopSequence, "stop_sequence"),
        (StopReason::ToolUse, "tool_use"),
        (StopReason::PauseTurn, "pause_turn"),
        (StopReason::Refusal, "refusal"),
        (
            StopReason::ModelContextWindowExceeded,
            "model_context_window_exceeded",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let msg = Message {
            id: "msg_1".to_string(),
            message_type: "message".to_string(),
            role: "assistant".to_string(),
            content: vec![],
            model: "m".to_string(),
            stop_reason: Some(reason.clone()),
            stop_sequence: Some("STOP".to_string()),
            stop_details: None,
            usage: full_usage.clone(),
            container: None,
        };
        let mut r = Rec(Vec::new());
        msg.serialize(&mut r).unwrap();
        assert!(r
            .0
            .contains(&Tok::UnitVariant("StopReason", idx as u32, variant)));
        let mut d = PosDe { toks: &r.0, pos: 0 };
        let back = Message::deserialize(&mut d).expect("Message positional round-trip");
        assert_eq!(d.pos, r.0.len());
        assert_eq!(back.stop_reason, Some(reason));
        assert_eq!(back.stop_sequence.as_deref(), Some("STOP"));
    }

    // 4. ContentBlock optional fields preserve Some markers and skip_field on None.
    let mut r_tr_some = Rec(Vec::new());
    ContentBlock::ToolReference {
        tool_name: "calc".to_string(),
        description: Some("math".to_string()),
    }
    .serialize(&mut r_tr_some)
    .unwrap();
    assert!(r_tr_some
        .0
        .windows(2)
        .any(|w| w == [Tok::Field("description"), Tok::Some]));

    let mut r_tr_none = Rec(Vec::new());
    ContentBlock::ToolReference {
        tool_name: "calc".to_string(),
        description: None,
    }
    .serialize(&mut r_tr_none)
    .unwrap();
    assert!(r_tr_none.0.contains(&Tok::SkipField("description")));

    let mut r_txt_some = Rec(Vec::new());
    ContentBlock::Text {
        text: "hi".to_string(),
        citations: Some(vec![]),
    }
    .serialize(&mut r_txt_some)
    .unwrap();
    assert!(r_txt_some
        .0
        .windows(2)
        .any(|w| w == [Tok::Field("citations"), Tok::Some]));

    let mut r_txt_none = Rec(Vec::new());
    ContentBlock::Text {
        text: "hi".to_string(),
        citations: None,
    }
    .serialize(&mut r_txt_none)
    .unwrap();
    assert!(r_txt_none.0.contains(&Tok::SkipField("citations")));

    // 5. Fast-path vs full-path Message, ServerToolUsage inside fast Message,
    //    and all MessageStreamEvent, ContentBlockDelta, Citation, and ErrorResponse variants
    //    preserve exact serialized token sequences.
    fn rec_toks<T: Serialize>(v: &T) -> Vec<Tok> {
        let mut r = Rec(Vec::new());
        v.serialize(&mut r).unwrap();
        r.0
    }

    let fast_msg = Message {
        id: "msg_fast".to_string(),
        message_type: "message".to_string(),
        role: "assistant".to_string(),
        content: vec![
            ContentBlock::Thinking {
                thinking: "plan".to_string(),
                signature: "sig".to_string(),
            },
            ContentBlock::Text {
                text: "ok".to_string(),
                citations: None,
            },
            ContentBlock::ToolUse {
                id: "toolu_1".to_string(),
                name: "lookup".to_string(),
                input: json!({"k": "v"}),
                caller: ToolUseCaller::Direct,
            },
        ],
        model: "m".to_string(),
        stop_reason: Some(StopReason::ToolUse),
        stop_sequence: None,
        stop_details: None,
        usage: full_usage.clone(),
        container: None,
    };
    let fast_msg_toks = rec_toks(&fast_msg);
    let expected_fast_msg_toks = vec![
        Tok::StructStart("Message", 10),
        Tok::Field("id"),
        Tok::Str("msg_fast".to_string()),
        Tok::Field("type"),
        Tok::Str("message".to_string()),
        Tok::Field("role"),
        Tok::Str("assistant".to_string()),
        Tok::Field("content"),
        Tok::SeqStart(3),
        Tok::StructStart("ContentBlock", 3),
        Tok::Field("type"),
        Tok::Str("thinking".to_string()),
        Tok::Field("thinking"),
        Tok::Str("plan".to_string()),
        Tok::Field("signature"),
        Tok::Str("sig".to_string()),
        Tok::StructEnd,
        Tok::StructStart("ContentBlock", 2),
        Tok::Field("type"),
        Tok::Str("text".to_string()),
        Tok::Field("text"),
        Tok::Str("ok".to_string()),
        Tok::SkipField("citations"),
        Tok::StructEnd,
        Tok::StructStart("ContentBlock", 5),
        Tok::Field("type"),
        Tok::Str("tool_use".to_string()),
        Tok::Field("id"),
        Tok::Str("toolu_1".to_string()),
        Tok::Field("name"),
        Tok::Str("lookup".to_string()),
        Tok::Field("input"),
        Tok::Str("k".to_string()),
        Tok::Str("v".to_string()),
        Tok::Field("caller"),
        Tok::StructStart("ToolUseCaller", 1),
        Tok::Field("type"),
        Tok::Str("direct".to_string()),
        Tok::StructEnd,
        Tok::StructEnd,
        Tok::Field("model"),
        Tok::Str("m".to_string()),
        Tok::Field("stop_reason"),
        Tok::Some,
        Tok::UnitVariant("StopReason", 3, "tool_use"),
        Tok::Field("stop_sequence"),
        Tok::None,
        Tok::Field("stop_details"),
        Tok::None,
        Tok::Field("usage"),
        Tok::StructStart("Usage", 9),
        Tok::Field("input_tokens"),
        Tok::U32(12),
        Tok::Field("output_tokens"),
        Tok::U32(9),
        Tok::Field("cache_creation_input_tokens"),
        Tok::Some,
        Tok::U32(3),
        Tok::Field("cache_read_input_tokens"),
        Tok::Some,
        Tok::U32(4),
        Tok::Field("cache_creation"),
        Tok::Some,
        Tok::StructStart("CacheCreation", 2),
        Tok::Field("ephemeral_5m_input_tokens"),
        Tok::U32(5),
        Tok::Field("ephemeral_1h_input_tokens"),
        Tok::U32(6),
        Tok::StructEnd,
        Tok::Field("server_tool_use"),
        Tok::Some,
        Tok::StructStart("ServerToolUsage", 1),
        Tok::Field("web_search_requests"),
        Tok::U32(2),
        Tok::StructEnd,
        Tok::Field("service_tier"),
        Tok::Some,
        Tok::Str("standard".to_string()),
        Tok::Field("inference_geo"),
        Tok::Some,
        Tok::Str("not_available".to_string()),
        Tok::Field("output_tokens_details"),
        Tok::Some,
        Tok::StructStart("OutputTokensDetails", 1),
        Tok::Field("thinking_tokens"),
        Tok::U32(8),
        Tok::StructEnd,
        Tok::StructEnd,
        Tok::Field("container"),
        Tok::None,
        Tok::StructEnd,
    ];
    assert_eq!(fast_msg_toks, expected_fast_msg_toks);

    let mut mixed_msg = fast_msg.clone();
    mixed_msg.content.push(ContentBlock::RedactedThinking {
        data: "opaque".to_string(),
    });
    let mut expected_mixed_toks = expected_fast_msg_toks.clone();
    expected_mixed_toks[8] = Tok::SeqStart(4);
    expected_mixed_toks.splice(
        40..40,
        [
            Tok::StructStart("ContentBlock", 2),
            Tok::Field("type"),
            Tok::Str("redacted_thinking".to_string()),
            Tok::Field("data"),
            Tok::Str("opaque".to_string()),
            Tok::StructEnd,
        ],
    );
    assert_eq!(rec_toks(&mixed_msg), expected_mixed_toks);

    let mut expected_msg_start = vec![
        Tok::StructStart("MessageStreamEvent", 2),
        Tok::Field("type"),
        Tok::Str("message_start".to_string()),
        Tok::Field("message"),
    ];
    expected_msg_start.extend(fast_msg_toks);
    expected_msg_start.push(Tok::StructEnd);

    let char_cit_none = Citation::CharLocation(CharLocationCitation {
        cited_text: "c0".to_string(),
        document_index: 0,
        document_title: Some("Doc".to_string()),
        file_id: None,
        start_char_index: 1,
        end_char_index: 3,
    });
    let char_cit_file = Citation::CharLocation(CharLocationCitation {
        cited_text: "c1".to_string(),
        document_index: 0,
        document_title: None,
        file_id: Some("file_1".to_string()),
        start_char_index: 4,
        end_char_index: 6,
    });

    let cases: Vec<(&str, MessageStreamEvent, Vec<Tok>)> = vec![
        (
            "text_delta",
            MessageStreamEvent::ContentBlockDelta {
                index: 0,
                delta: ContentBlockDelta::TextDelta {
                    text: "hi".to_string(),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_delta".to_string()),
                Tok::Field("index"),
                Tok::U32(0),
                Tok::Field("delta"),
                Tok::StructStart("ContentBlockDelta", 2),
                Tok::Field("type"),
                Tok::Str("text_delta".to_string()),
                Tok::Field("text"),
                Tok::Str("hi".to_string()),
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "input_json_delta",
            MessageStreamEvent::ContentBlockDelta {
                index: 1,
                delta: ContentBlockDelta::InputJsonDelta {
                    partial_json: "{}".to_string(),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_delta".to_string()),
                Tok::Field("index"),
                Tok::U32(1),
                Tok::Field("delta"),
                Tok::StructStart("ContentBlockDelta", 2),
                Tok::Field("type"),
                Tok::Str("input_json_delta".to_string()),
                Tok::Field("partial_json"),
                Tok::Str("{}".to_string()),
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "thinking_delta",
            MessageStreamEvent::ContentBlockDelta {
                index: 2,
                delta: ContentBlockDelta::ThinkingDelta {
                    thinking: "t".to_string(),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_delta".to_string()),
                Tok::Field("index"),
                Tok::U32(2),
                Tok::Field("delta"),
                Tok::StructStart("ContentBlockDelta", 2),
                Tok::Field("type"),
                Tok::Str("thinking_delta".to_string()),
                Tok::Field("thinking"),
                Tok::Str("t".to_string()),
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "signature_delta",
            MessageStreamEvent::ContentBlockDelta {
                index: 3,
                delta: ContentBlockDelta::SignatureDelta {
                    signature: "s".to_string(),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_delta".to_string()),
                Tok::Field("index"),
                Tok::U32(3),
                Tok::Field("delta"),
                Tok::StructStart("ContentBlockDelta", 2),
                Tok::Field("type"),
                Tok::Str("signature_delta".to_string()),
                Tok::Field("signature"),
                Tok::Str("s".to_string()),
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "citations_delta_char_no_file_id",
            MessageStreamEvent::ContentBlockDelta {
                index: 0,
                delta: ContentBlockDelta::CitationsDelta {
                    citation: char_cit_none,
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_delta".to_string()),
                Tok::Field("index"),
                Tok::U32(0),
                Tok::Field("delta"),
                Tok::StructStart("ContentBlockDelta", 2),
                Tok::Field("type"),
                Tok::Str("citations_delta".to_string()),
                Tok::Field("citation"),
                Tok::StructStart("CharLocationCitation", 6),
                Tok::Field("type"),
                Tok::Str("char_location".to_string()),
                Tok::Field("cited_text"),
                Tok::Str("c0".to_string()),
                Tok::Field("document_index"),
                Tok::U32(0),
                Tok::Field("document_title"),
                Tok::Some,
                Tok::Str("Doc".to_string()),
                Tok::Field("start_char_index"),
                Tok::U32(1),
                Tok::Field("end_char_index"),
                Tok::U32(3),
                Tok::SkipField("file_id"),
                Tok::StructEnd,
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "citations_delta_char_file_id",
            MessageStreamEvent::ContentBlockDelta {
                index: 0,
                delta: ContentBlockDelta::CitationsDelta {
                    citation: char_cit_file.clone(),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_delta".to_string()),
                Tok::Field("index"),
                Tok::U32(0),
                Tok::Field("delta"),
                Tok::StructStart("ContentBlockDelta", 2),
                Tok::Field("type"),
                Tok::Str("citations_delta".to_string()),
                Tok::Field("citation"),
                Tok::StructStart("CharLocationCitation", 7),
                Tok::Field("type"),
                Tok::Str("char_location".to_string()),
                Tok::Field("cited_text"),
                Tok::Str("c1".to_string()),
                Tok::Field("document_index"),
                Tok::U32(0),
                Tok::Field("document_title"),
                Tok::None,
                Tok::Field("start_char_index"),
                Tok::U32(4),
                Tok::Field("end_char_index"),
                Tok::U32(6),
                Tok::Field("file_id"),
                Tok::Some,
                Tok::Str("file_1".to_string()),
                Tok::StructEnd,
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "citations_delta_page",
            MessageStreamEvent::ContentBlockDelta {
                index: 0,
                delta: ContentBlockDelta::CitationsDelta {
                    citation: Citation::PageLocation(
                        openai_protocol::messages::PageLocationCitation {
                            cited_text: "p1".to_string(),
                            document_index: 0,
                            document_title: Some("Doc".to_string()),
                            start_page_number: 1,
                            end_page_number: 2,
                        },
                    ),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_delta".to_string()),
                Tok::Field("index"),
                Tok::U32(0),
                Tok::Field("delta"),
                Tok::StructStart("ContentBlockDelta", 2),
                Tok::Field("type"),
                Tok::Str("citations_delta".to_string()),
                Tok::Field("citation"),
                Tok::StructStart("PageLocationCitation", 6),
                Tok::Field("type"),
                Tok::Str("page_location".to_string()),
                Tok::Field("cited_text"),
                Tok::Str("p1".to_string()),
                Tok::Field("document_index"),
                Tok::U32(0),
                Tok::Field("document_title"),
                Tok::Some,
                Tok::Str("Doc".to_string()),
                Tok::Field("start_page_number"),
                Tok::U32(1),
                Tok::Field("end_page_number"),
                Tok::U32(2),
                Tok::StructEnd,
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "citations_delta_block",
            MessageStreamEvent::ContentBlockDelta {
                index: 0,
                delta: ContentBlockDelta::CitationsDelta {
                    citation: Citation::ContentBlockLocation(
                        openai_protocol::messages::ContentBlockLocationCitation {
                            cited_text: "b1".to_string(),
                            document_index: 0,
                            document_title: None,
                            start_block_index: 0,
                            end_block_index: 1,
                        },
                    ),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_delta".to_string()),
                Tok::Field("index"),
                Tok::U32(0),
                Tok::Field("delta"),
                Tok::StructStart("ContentBlockDelta", 2),
                Tok::Field("type"),
                Tok::Str("citations_delta".to_string()),
                Tok::Field("citation"),
                Tok::StructStart("ContentBlockLocationCitation", 6),
                Tok::Field("type"),
                Tok::Str("content_block_location".to_string()),
                Tok::Field("cited_text"),
                Tok::Str("b1".to_string()),
                Tok::Field("document_index"),
                Tok::U32(0),
                Tok::Field("document_title"),
                Tok::None,
                Tok::Field("start_block_index"),
                Tok::U32(0),
                Tok::Field("end_block_index"),
                Tok::U32(1),
                Tok::StructEnd,
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "citations_delta_web",
            MessageStreamEvent::ContentBlockDelta {
                index: 0,
                delta: ContentBlockDelta::CitationsDelta {
                    citation: Citation::WebSearchResultLocation(
                        openai_protocol::messages::WebSearchResultLocationCitation {
                            cited_text: "w1".to_string(),
                            url: "https://example.com".to_string(),
                            title: Some("Ex".to_string()),
                            encrypted_index: "enc".to_string(),
                        },
                    ),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_delta".to_string()),
                Tok::Field("index"),
                Tok::U32(0),
                Tok::Field("delta"),
                Tok::StructStart("ContentBlockDelta", 2),
                Tok::Field("type"),
                Tok::Str("citations_delta".to_string()),
                Tok::Field("citation"),
                Tok::StructStart("WebSearchResultLocationCitation", 5),
                Tok::Field("type"),
                Tok::Str("web_search_result_location".to_string()),
                Tok::Field("cited_text"),
                Tok::Str("w1".to_string()),
                Tok::Field("url"),
                Tok::Str("https://example.com".to_string()),
                Tok::Field("title"),
                Tok::Some,
                Tok::Str("Ex".to_string()),
                Tok::Field("encrypted_index"),
                Tok::Str("enc".to_string()),
                Tok::StructEnd,
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "citations_delta_search",
            MessageStreamEvent::ContentBlockDelta {
                index: 0,
                delta: ContentBlockDelta::CitationsDelta {
                    citation: Citation::SearchResultLocation(
                        openai_protocol::messages::SearchResultLocationCitation {
                            cited_text: "s1".to_string(),
                            search_result_index: 0,
                            source: "src".to_string(),
                            title: Some("T".to_string()),
                            start_block_index: 1,
                            end_block_index: 2,
                        },
                    ),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_delta".to_string()),
                Tok::Field("index"),
                Tok::U32(0),
                Tok::Field("delta"),
                Tok::StructStart("ContentBlockDelta", 2),
                Tok::Field("type"),
                Tok::Str("citations_delta".to_string()),
                Tok::Field("citation"),
                Tok::StructStart("SearchResultLocationCitation", 7),
                Tok::Field("type"),
                Tok::Str("search_result_location".to_string()),
                Tok::Field("cited_text"),
                Tok::Str("s1".to_string()),
                Tok::Field("search_result_index"),
                Tok::U32(0),
                Tok::Field("source"),
                Tok::Str("src".to_string()),
                Tok::Field("title"),
                Tok::Some,
                Tok::Str("T".to_string()),
                Tok::Field("start_block_index"),
                Tok::U32(1),
                Tok::Field("end_block_index"),
                Tok::U32(2),
                Tok::StructEnd,
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "message_start",
            MessageStreamEvent::MessageStart { message: fast_msg },
            expected_msg_start,
        ),
        (
            "message_delta",
            MessageStreamEvent::MessageDelta {
                delta: MessageDelta {
                    stop_reason: Some(StopReason::EndTurn),
                    stop_sequence: Some("END".to_string()),
                    stop_details: None,
                    container: None,
                },
                usage: MessageDeltaUsage {
                    output_tokens: 9,
                    input_tokens: Some(12),
                    cache_creation_input_tokens: Some(0),
                    cache_read_input_tokens: Some(0),
                    server_tool_use: None,
                    output_tokens_details: Some(OutputTokensDetails { thinking_tokens: 4 }),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("message_delta".to_string()),
                Tok::Field("delta"),
                Tok::StructStart("MessageDelta", 4),
                Tok::Field("stop_reason"),
                Tok::Some,
                Tok::UnitVariant("StopReason", 0, "end_turn"),
                Tok::Field("stop_sequence"),
                Tok::Some,
                Tok::Str("END".to_string()),
                Tok::Field("stop_details"),
                Tok::None,
                Tok::Field("container"),
                Tok::None,
                Tok::StructEnd,
                Tok::Field("usage"),
                Tok::StructStart("MessageDeltaUsage", 5),
                Tok::Field("output_tokens"),
                Tok::U32(9),
                Tok::Field("input_tokens"),
                Tok::Some,
                Tok::U32(12),
                Tok::Field("cache_creation_input_tokens"),
                Tok::Some,
                Tok::U32(0),
                Tok::Field("cache_read_input_tokens"),
                Tok::Some,
                Tok::U32(0),
                Tok::SkipField("server_tool_use"),
                Tok::Field("output_tokens_details"),
                Tok::Some,
                Tok::StructStart("OutputTokensDetails", 1),
                Tok::Field("thinking_tokens"),
                Tok::U32(4),
                Tok::StructEnd,
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "message_stop",
            MessageStreamEvent::MessageStop,
            vec![
                Tok::StructStart("MessageStreamEvent", 1),
                Tok::Field("type"),
                Tok::Str("message_stop".to_string()),
                Tok::StructEnd,
            ],
        ),
        (
            "content_block_start_fast",
            MessageStreamEvent::ContentBlockStart {
                index: 0,
                content_block: ContentBlock::Text {
                    text: "start".to_string(),
                    citations: None,
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_start".to_string()),
                Tok::Field("index"),
                Tok::U32(0),
                Tok::Field("content_block"),
                Tok::StructStart("ContentBlock", 2),
                Tok::Field("type"),
                Tok::Str("text".to_string()),
                Tok::Field("text"),
                Tok::Str("start".to_string()),
                Tok::SkipField("citations"),
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "content_block_start_cited",
            MessageStreamEvent::ContentBlockStart {
                index: 1,
                content_block: ContentBlock::Text {
                    text: "cited".to_string(),
                    citations: Some(vec![char_cit_file]),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 3),
                Tok::Field("type"),
                Tok::Str("content_block_start".to_string()),
                Tok::Field("index"),
                Tok::U32(1),
                Tok::Field("content_block"),
                Tok::StructStart("ContentBlock", 3),
                Tok::Field("type"),
                Tok::Str("text".to_string()),
                Tok::Field("text"),
                Tok::Str("cited".to_string()),
                Tok::Field("citations"),
                Tok::Some,
                Tok::SeqStart(1),
                Tok::StructStart("CharLocationCitation", 7),
                Tok::Field("type"),
                Tok::Str("char_location".to_string()),
                Tok::Field("cited_text"),
                Tok::Str("c1".to_string()),
                Tok::Field("document_index"),
                Tok::U32(0),
                Tok::Field("document_title"),
                Tok::None,
                Tok::Field("start_char_index"),
                Tok::U32(4),
                Tok::Field("end_char_index"),
                Tok::U32(6),
                Tok::Field("file_id"),
                Tok::Some,
                Tok::Str("file_1".to_string()),
                Tok::StructEnd,
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "content_block_stop",
            MessageStreamEvent::ContentBlockStop { index: 0 },
            vec![
                Tok::StructStart("MessageStreamEvent", 2),
                Tok::Field("type"),
                Tok::Str("content_block_stop".to_string()),
                Tok::Field("index"),
                Tok::U32(0),
                Tok::StructEnd,
            ],
        ),
        (
            "ping",
            MessageStreamEvent::Ping,
            vec![
                Tok::StructStart("MessageStreamEvent", 1),
                Tok::Field("type"),
                Tok::Str("ping".to_string()),
                Tok::StructEnd,
            ],
        ),
        (
            "error_simple",
            MessageStreamEvent::Error {
                error: ErrorResponse::new("api_error", "boom"),
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 2),
                Tok::Field("type"),
                Tok::Str("error".to_string()),
                Tok::Field("error"),
                Tok::StructStart("ErrorResponse", 2),
                Tok::Field("type"),
                Tok::Str("api_error".to_string()),
                Tok::Field("message"),
                Tok::Str("boom".to_string()),
                Tok::SkipField("details"),
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "error_details_no_unsupported",
            MessageStreamEvent::Error {
                error: ErrorResponse {
                    error_type: "invalid_request_error".to_string(),
                    message: "mismatch".to_string(),
                    details: Some(openai_protocol::messages::ErrorDetails {
                        error_code: "thread_fingerprint_mismatch".to_string(),
                        unsupported: None,
                    }),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 2),
                Tok::Field("type"),
                Tok::Str("error".to_string()),
                Tok::Field("error"),
                Tok::StructStart("ErrorResponse", 3),
                Tok::Field("type"),
                Tok::Str("invalid_request_error".to_string()),
                Tok::Field("message"),
                Tok::Str("mismatch".to_string()),
                Tok::Field("details"),
                Tok::Some,
                Tok::StructStart("ErrorDetails", 1),
                Tok::Field("error_code"),
                Tok::Str("thread_fingerprint_mismatch".to_string()),
                Tok::SkipField("unsupported"),
                Tok::StructEnd,
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
        (
            "error_details_with_unsupported",
            MessageStreamEvent::Error {
                error: ErrorResponse {
                    error_type: "invalid_request_error".to_string(),
                    message: "bad".to_string(),
                    details: Some(openai_protocol::messages::ErrorDetails {
                        error_code: "thread_not_found".to_string(),
                        unsupported: Some(vec!["feature_a".to_string()]),
                    }),
                },
            },
            vec![
                Tok::StructStart("MessageStreamEvent", 2),
                Tok::Field("type"),
                Tok::Str("error".to_string()),
                Tok::Field("error"),
                Tok::StructStart("ErrorResponse", 3),
                Tok::Field("type"),
                Tok::Str("invalid_request_error".to_string()),
                Tok::Field("message"),
                Tok::Str("bad".to_string()),
                Tok::Field("details"),
                Tok::Some,
                Tok::StructStart("ErrorDetails", 2),
                Tok::Field("error_code"),
                Tok::Str("thread_not_found".to_string()),
                Tok::Field("unsupported"),
                Tok::Some,
                Tok::SeqStart(1),
                Tok::Str("feature_a".to_string()),
                Tok::StructEnd,
                Tok::StructEnd,
                Tok::StructEnd,
            ],
        ),
    ];

    for (label, ev, expected) in cases {
        assert_eq!(rec_toks(&ev), expected, "stream event {label}");
    }
}

#[test]
fn create_message_request_in_place_deserialize_and_max_tokens_parity() {
    let base_msg = r#"[{"role":"user","content":"hi"}]"#;

    // Boundary u32 values (0 and u32::MAX) across both fast and optional paths.
    for (label, raw, expected_max, expected_temp) in [
        (
            "fast_zero",
            format!(r#"{{"model":"m","messages":{base_msg},"max_tokens":0}}"#),
            0u32,
            None,
        ),
        (
            "fast_u32_max",
            format!(
                r#"{{"model":"m","messages":{base_msg},"max_tokens":{}}}"#,
                u32::MAX
            ),
            u32::MAX,
            None,
        ),
        (
            "opt_before_max_tokens",
            format!(
                r#"{{"temperature":0.5,"model":"m","messages":{base_msg},"max_tokens":{}}}"#,
                u32::MAX
            ),
            u32::MAX,
            Some(0.5),
        ),
        (
            "null_optional_fields",
            format!(
                r#"{{"model":"m","messages":{base_msg},"max_tokens":64,"temperature":null,"stream":null,"system":null}}"#
            ),
            64,
            None,
        ),
    ] {
        let from_str: CreateMessageRequest = serde_json::from_str(&raw).expect(label);
        assert_eq!(from_str.max_tokens, expected_max, "{label}");
        assert_eq!(from_str.temperature, expected_temp, "{label}");
        let val: Value = serde_json::from_str(&raw).unwrap();
        let from_val: CreateMessageRequest = serde_json::from_value(val).expect(label);
        assert_eq!(from_val.max_tokens, expected_max, "{label} from_value");
        assert_eq!(from_val.temperature, expected_temp, "{label} from_value");
    }

    // Unknown fields preserved both before and after optional fields.
    let unknown_raw = format!(
        r#"{{"extra_a":1,"model":"m","messages":{base_msg},"temperature":0.2,"extra_b":"x","max_tokens":16}}"#
    );
    let unknown_req: CreateMessageRequest = serde_json::from_str(&unknown_raw).unwrap();
    assert_eq!(unknown_req.other.get("extra_a"), Some(&json!(1)));
    assert_eq!(unknown_req.other.get("extra_b"), Some(&json!("x")));
    assert_eq!(unknown_req.max_tokens, 16);

    // Exact error parity for invalid max_tokens, missing fields (in order), and duplicate fields.
    for (label, raw, expected_substr) in [
        (
            "max_tokens_null",
            format!(r#"{{"model":"m","messages":{base_msg},"max_tokens":null}}"#),
            "invalid type: null, expected u32",
        ),
        (
            "max_tokens_negative",
            format!(r#"{{"model":"m","messages":{base_msg},"max_tokens":-1}}"#),
            "invalid value: integer `-1`, expected u32",
        ),
        (
            "max_tokens_overflow",
            format!(r#"{{"model":"m","messages":{base_msg},"max_tokens":4294967296}}"#),
            "invalid value: integer `4294967296`, expected u32",
        ),
        (
            "max_tokens_string_after_opt",
            format!(
                r#"{{"temperature":0.5,"model":"m","messages":{base_msg},"max_tokens":"100"}}"#
            ),
            r#"invalid type: string "100", expected u32"#,
        ),
        (
            "max_tokens_float",
            format!(r#"{{"model":"m","messages":{base_msg},"max_tokens":1.5}}"#),
            "invalid type: floating point `1.5`, expected u32",
        ),
        (
            "missing_model_first",
            "{}".to_string(),
            "missing field `model`",
        ),
        (
            "missing_messages_second",
            r#"{"model":"m"}"#.to_string(),
            "missing field `messages`",
        ),
        (
            "missing_max_tokens_third",
            format!(r#"{{"model":"m","messages":{base_msg}}}"#),
            "missing field `max_tokens`",
        ),
        (
            "missing_max_tokens_after_opt",
            format!(r#"{{"temperature":0.5,"model":"m","messages":{base_msg}}}"#),
            "missing field `max_tokens`",
        ),
        (
            "dup_model_fast",
            format!(r#"{{"model":"a","model":"b","messages":{base_msg},"max_tokens":8}}"#),
            "duplicate field `model`",
        ),
        (
            "dup_messages_after_opt",
            format!(
                r#"{{"model":"m","messages":{base_msg},"temperature":0.5,"messages":{base_msg},"max_tokens":8}}"#
            ),
            "duplicate field `messages`",
        ),
        (
            "dup_max_tokens_after_opt",
            format!(
                r#"{{"model":"m","max_tokens":8,"temperature":0.5,"max_tokens":9,"messages":{base_msg}}}"#
            ),
            "duplicate field `max_tokens`",
        ),
        (
            "dup_optional",
            format!(
                r#"{{"model":"m","messages":{base_msg},"max_tokens":8,"temperature":0.1,"temperature":0.2}}"#
            ),
            "duplicate field `temperature`",
        ),
    ] {
        let err = serde_json::from_str::<CreateMessageRequest>(&raw)
            .expect_err(label)
            .to_string();
        assert!(
            err.contains(expected_substr),
            "{label}: expected `{expected_substr}` in `{err}`"
        );
    }
}

#[test]
fn input_content_blocks_direct_derived_parity_strict_nested_and_forged_size_hint() {
    use openai_protocol::messages::InputContent;
    use serde::{de, Deserialize};

    struct ForgedSeq;
    impl<'de> de::SeqAccess<'de> for ForgedSeq {
        type Error = de::value::Error;
        fn next_element_seed<T: de::DeserializeSeed<'de>>(
            &mut self,
            _: T,
        ) -> Result<Option<T::Value>, Self::Error> {
            Ok(None)
        }
        fn size_hint(&self) -> Option<usize> {
            Some(usize::MAX)
        }
    }
    let empty = InputContent::deserialize(de::value::SeqAccessDeserializer::new(ForgedSeq))
        .expect("forged size_hint must cap preallocation");
    assert!(matches!(empty, InputContent::Blocks(ref b) if b.is_empty()));

    let good = [
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"a","cache_control":{"type":0},"citations":[{"type":"char_location","cited_text":"c","document_index":0,"document_title":null,"start_char_index":0,"end_char_index":1}]}]},{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"fn","input":{"k":1},"cache_control":null}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok","is_error":false}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"a","cache_control":{"type":0}},{"type":"document","source":{"type":1,"data":"plain"}}]}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}},{"type":"document","source":{"type":"content","content":[{"text":"nested","type":"text"}]}}]},{"role":"assistant","content":[{"type":"thinking","thinking":"s","signature":"sig"},{"type":"redacted_thinking","data":"d"},{"type":"web_fetch_tool_result","tool_use_id":"w1","content":"ok","caller":{"type":0}},{"type":"container_upload","file_id":"f1"}]},{"role":"user","content":[{"text":"late","type":"text","extra":[0,0,0]},{"source":"https://example.com","title":"T","content":[{"text":"b","type":{"text":null}}],"type":"search_result"}]}]}"#,
    ];
    let bad = [
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"a","type":"text"}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"a","text":123}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"a","extra":1e400}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"a","extra":"\udc00"}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"text":"ok","type":"text","extra":1e400}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"text":"ok","type":"text","extra":"\udc00"}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"a","extra":1e400}]}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"f","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"a","extra":"\udc00"}]}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"file","file_id":"f1"},"extra":1e400}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"type":"search_result","source":"https://example.com","title":"T","content":[{"text":"b","type":{"text":null,"extra":1}}]}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{"type":0,"text":"a"}]}]}"#,
        r#"{"model":"m","max_tokens":64,"messages":[{"role":"user","content":[{}]}]}"#,
    ];

    for body in good {
        let a: CreateMessageRequest = serde_json::from_str(body).unwrap();
        let b: CreateMessageRequest =
            serde_json::from_value(serde_json::from_str::<Value>(body).unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(&a).unwrap(),
            serde_json::to_value(&b).unwrap()
        );
    }
    for body in bad {
        assert!(serde_json::from_str::<CreateMessageRequest>(body).is_err());
    }

    #[cfg(feature = "axum")]
    {
        use axum::{body::Body, extract::FromRequest, http::Request};
        use openai_protocol::validated::ValidatedJson;

        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let post = |body: &str| {
            Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body.to_owned()))
                .unwrap()
        };
        for (idx, body) in good.iter().enumerate() {
            let direct = rt
                .block_on(ValidatedJson::<CreateMessageRequest>::from_request(
                    post(body),
                    &(),
                ))
                .unwrap()
                .0;
            let derived: CreateMessageRequest = serde_json::from_str(body).unwrap();
            assert_eq!(
                serde_json::to_value(&direct).unwrap(),
                serde_json::to_value(&derived).unwrap()
            );
            if idx == 0 {
                let InputContent::Blocks(ref blocks) = direct.messages[0].content else {
                    panic!("expected block content");
                };
                let openai_protocol::messages::InputContentBlock::Text(ref tb) = blocks[0] else {
                    panic!("expected text block");
                };
                let citations = tb.citations.as_ref().expect("citations present");
                assert_eq!(citations.len(), 1);
                assert_eq!(citations.capacity(), 1);
            }
        }
        for body in bad {
            let Err(err) = rt.block_on(ValidatedJson::<CreateMessageRequest>::from_request(
                post(body),
                &(),
            )) else {
                panic!("direct path must refuse: {body}");
            };
            assert_eq!(err.status().as_u16(), 400, "expected HTTP 400 for {body}");
            let err_bytes = rt
                .block_on(axum::body::to_bytes(err.into_body(), usize::MAX))
                .unwrap();
            let err_text = String::from_utf8_lossy(&err_bytes);
            if body.contains("1e400") {
                assert!(
                    err_text.contains("invalid_json") && err_text.contains("number out of range"),
                    "expected invalid_json number out of range for {body}, got: {err_text}"
                );
            } else if body.contains("\\udc00") {
                assert!(
                    err_text.contains("invalid_json")
                        && err_text.contains("lone leading surrogate"),
                    "expected invalid_json lone leading surrogate for {body}, got: {err_text}"
                );
            } else {
                assert!(
                    err_text.contains("invalid_request_error"),
                    "expected invalid_request_error envelope for {body}, got: {err_text}"
                );
            }
        }
    }
}
