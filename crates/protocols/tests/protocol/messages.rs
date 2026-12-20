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

fn assert_json_serializers_agree<T: Serialize>(value: &T) -> serde_json::Result<String> {
    let s = serde_json::to_string(value)?;
    assert_eq!(serde_json::to_vec(value)?, s.as_bytes());
    let val = serde_json::to_value(value)?;
    assert_eq!(serde_json::to_string(&val)?, s);
    let pretty = serde_json::to_string_pretty(value)?;
    assert_eq!(pretty, serde_json::to_string_pretty(&val)?);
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
        assert!(s.contains(&format!(
            r#""stop_reason":{expected_reason},"stop_sequence":null,"stop_details":null,"usage":"#
        )));
        assert!(s.ends_with(r#","container":null}"#));
    }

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
    assert!(start_s.starts_with(r#"{"type":"message_start","message":{"id":"m1","#));
}
