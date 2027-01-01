use openai_protocol::{
    common::{ConversationRef, Function},
    responses::{FunctionTool, McpTool, ResponseInput, ResponseTool, ResponsesRequest},
};
use serde_json::json;
use smg_mcp::{BuiltinToolType, Tool};

use super::{
    patch_response_with_request_metadata, restore_original_tools, rewrite_streaming_block,
};
use crate::openai::mcp::test_support;

fn test_tool(name: &str) -> Tool {
    let mut schema = serde_json::Map::new();
    schema.insert("type".to_string(), json!("object"));
    schema.insert(
        "properties".to_string(),
        json!({
            "query": { "type": "string" }
        }),
    );

    Tool::new(name.to_string(), "internal", schema)
}

fn hello_request() -> ResponsesRequest {
    ResponsesRequest {
        model: "gpt-5.4".to_string(),
        input: ResponseInput::Text("hello".to_string()),
        ..Default::default()
    }
}

#[tokio::test]
async fn restore_original_tools_strips_injected_internal_tool_when_request_had_no_tools() {
    let original_body = hello_request();
    let orchestrator =
        test_support::internal_orchestrator_serving(None, vec![test_tool("internal_search")]).await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "tools": [{
            "type": "function",
            "name": "internal_search",
            "description": "internal",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": ["query"]
            }
        }],
        "tool_choice": "auto"
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(response["tools"], serde_json::json!([]));
    assert_eq!(response["tool_choice"], "auto");
}

#[tokio::test]
async fn restore_original_tools_strips_injected_internal_nested_function_tool_shape() {
    let original_body = hello_request();
    let orchestrator =
        test_support::internal_orchestrator_serving(None, vec![test_tool("internal_search")]).await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "tools": [{
            "type": "function",
            "function": {
                "name": "internal_search",
                "description": "internal",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": ["query"]
                }
            }
        }]
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(response["tools"], serde_json::json!([]));
}

#[tokio::test]
async fn restore_original_tools_strips_internal_mcp_output_items() {
    let original_body = hello_request();
    let orchestrator =
        test_support::internal_orchestrator_serving(None, vec![test_tool("internal_search")]).await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "output": [
            {
                "type": "mcp_list_tools",
                "server_label": "internal-label",
                "tools": []
            },
            {
                "type": "mcp_call",
                "name": "internal_search",
                "server_label": "internal-label"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ]
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(
        response["output"],
        serde_json::json!([{
            "type": "message",
            "content": [{"type": "output_text", "text": "visible"}]
        }])
    );
}

#[tokio::test]
async fn restore_original_tools_strips_internal_function_tool_call_items() {
    let original_body = hello_request();
    let orchestrator =
        test_support::internal_orchestrator_serving(None, vec![test_tool("internal_search")]).await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "output": [
            {
                "type": "function_tool_call",
                "call_id": "call_123",
                "name": "internal_search",
                "arguments": "{\"query\":\"secret\"}"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ]
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(
        response["output"],
        serde_json::json!([{
            "type": "message",
            "content": [{"type": "output_text", "text": "visible"}]
        }])
    );
}

#[tokio::test]
async fn restore_original_tools_strips_internal_mcp_approval_request_items() {
    let original_body = hello_request();
    let orchestrator =
        test_support::internal_orchestrator_serving(None, vec![test_tool("internal_search")]).await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "output": [
            {
                "type": "mcp_approval_request",
                "name": "internal_search",
                "server_label": "internal-label"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ]
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(
        response["output"],
        serde_json::json!([{
            "type": "message",
            "content": [{"type": "output_text", "text": "visible"}]
        }])
    );
}

#[tokio::test]
async fn restore_original_tools_strips_internal_mcp_items_by_server_label_when_name_unknown() {
    let original_body = hello_request();
    let orchestrator = test_support::internal_orchestrator(None).await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "output": [
            {
                "type": "mcp_call",
                "name": "unknown_tool_name",
                "server_label": "internal-label"
            },
            {
                "type": "mcp_approval_request",
                "name": "unknown_tool_name",
                "server_label": "internal-label"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ]
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(
        response["output"],
        serde_json::json!([{
            "type": "message",
            "content": [{"type": "output_text", "text": "visible"}]
        }])
    );
}

#[tokio::test]
async fn restore_original_tools_keeps_builtin_output_items_visible() {
    let original_body = hello_request();
    let orchestrator = test_support::internal_orchestrator_serving(
        Some((BuiltinToolType::WebSearchPreview, "brave_web_search")),
        vec![test_tool("brave_web_search")],
    )
    .await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "output": [
            {
                "type": "web_search_call",
                "id": "ws_call_123",
                "server_label": "internal-label",
                "status": "completed",
                "action": {
                    "type": "search",
                    "query": "private query",
                    "queries": ["private query"],
                    "sources": []
                }
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ]
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(
        response["output"],
        serde_json::json!([
            {
                "type": "web_search_call",
                "id": "ws_call_123",
                "server_label": "internal-label",
                "status": "completed",
                "action": {
                    "type": "search",
                    "query": "private query",
                    "queries": ["private query"],
                    "sources": []
                }
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ])
    );
}

#[tokio::test]
async fn restore_original_tools_keeps_builtin_passthrough_mcp_call_visible() {
    let original_body = hello_request();
    let orchestrator = test_support::internal_orchestrator_serving(
        Some((BuiltinToolType::WebSearchPreview, "brave_web_search")),
        vec![test_tool("brave_web_search")],
    )
    .await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "output": [
            {
                "type": "mcp_call",
                "name": "brave_web_search",
                "server_label": "internal-label",
                "output": "{\"results\":[]}"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ]
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(
        response["output"],
        serde_json::json!([
            {
                "type": "mcp_call",
                "name": "brave_web_search",
                "server_label": "internal-label",
                "output": "{\"results\":[]}"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ])
    );
}

#[tokio::test]
async fn restore_original_tools_keeps_builtin_passthrough_mcp_call_visible_with_mixed_tools() {
    let original_body = hello_request();
    let orchestrator = test_support::internal_orchestrator_serving(
        Some((BuiltinToolType::WebSearchPreview, "brave_web_search")),
        vec![
            test_tool("brave_web_search"),
            test_tool("internal_non_builtin_tool"),
        ],
    )
    .await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "output": [
            {
                "type": "mcp_call",
                "name": "brave_web_search",
                "server_label": "internal-label",
                "output": "{\"results\":[]}"
            },
            {
                "type": "mcp_call",
                "name": "internal_non_builtin_tool",
                "server_label": "internal-label",
                "output": "{\"private\":true}"
            }
        ]
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(
        response["output"],
        serde_json::json!([{
            "type": "mcp_call",
            "name": "brave_web_search",
            "server_label": "internal-label",
            "output": "{\"results\":[]}"
        }])
    );
}

#[tokio::test]
async fn restore_original_tools_keeps_user_function_call_on_name_collision() {
    let original_body = ResponsesRequest {
        tools: Some(vec![
            ResponseTool::Function(FunctionTool {
                function: Function {
                    name: "internal_search".to_string(),
                    description: Some("user function".to_string()),
                    parameters: Some(json!({
                        "type": "object",
                        "properties": { "query": { "type": "string" } },
                    })),
                    strict: None,
                    extra: Default::default(),
                },
            }),
            ResponseTool::Mcp(McpTool {
                server_url: Some("http://localhost:3000/sse".to_string()),
                authorization: None,
                headers: None,
                server_label: "internal-label".to_string(),
                server_description: None,
                require_approval: None,
                allowed_tools: Some(openai_protocol::responses::McpAllowedTools::List(vec![
                    "internal_search".to_string(),
                ])),
                connector_id: None,
                defer_loading: None,
                allowed_callers: None,
                tunnel_id: None,
            }),
        ]),
        ..hello_request()
    };
    let orchestrator =
        test_support::internal_orchestrator_serving(None, vec![test_tool("internal_search")]).await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "output": [
            {
                "type": "function_call",
                "name": "internal_search",
                "arguments": "{\"query\":\"client\"}"
            },
            {
                "type": "mcp_call",
                "name": "internal_search",
                "server_label": "internal-label"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ]
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(
        response["output"],
        serde_json::json!([
            {
                "type": "function_call",
                "name": "internal_search",
                "arguments": "{\"query\":\"client\"}"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ])
    );
}

#[tokio::test]
async fn restore_original_tools_hides_builtin_list_tools_keeps_passthrough_call() {
    let original_body = hello_request();
    let orchestrator = test_support::internal_orchestrator_serving(
        Some((BuiltinToolType::WebSearchPreview, "brave_web_search")),
        vec![test_tool("brave_web_search")],
    )
    .await;
    let session = test_support::internal_session(&orchestrator);
    let mut response = serde_json::json!({
        "output": [
            {
                "type": "mcp_list_tools",
                "server_label": "internal-label",
                "tools": []
            },
            {
                "type": "mcp_call",
                "name": "brave_web_search",
                "server_label": "internal-label",
                "output": "{\"results\":[]}"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ]
    });

    restore_original_tools(&mut response, &original_body, Some(&session));

    assert_eq!(
        response["output"],
        serde_json::json!([
            {
                "type": "mcp_call",
                "name": "brave_web_search",
                "server_label": "internal-label",
                "output": "{\"results\":[]}"
            },
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "visible"}]
            }
        ])
    );
}

#[test]
fn patch_response_flattens_object_conversation_ref() {
    let original_body = ResponsesRequest {
        conversation: Some(ConversationRef::Object {
            id: "conv_abc".to_string(),
        }),
        ..hello_request()
    };
    let mut response = json!({});
    patch_response_with_request_metadata(&mut response, &original_body, None);

    assert_eq!(
        response.get("conversation"),
        Some(&json!({ "id": "conv_abc" })),
        "object-form conversation must emit flat {{id}}, not nested {{id:{{id}}}}"
    );
    let inner = response
        .get("conversation")
        .and_then(|v| v.get("id"))
        .expect("conversation.id present");
    assert!(
        inner.is_string(),
        "conversation.id must be a plain string, got {inner:?}"
    );
}

#[test]
fn rewrite_streaming_block_flattens_object_conversation_ref() {
    let original_body = ResponsesRequest {
        conversation: Some(ConversationRef::Object {
            id: "conv_xyz".to_string(),
        }),
        ..hello_request()
    };

    let block = "event: response.created\n\
                     data: {\"type\":\"response.created\",\"response\":{}}\n";

    let rewritten = rewrite_streaming_block(block, &original_body, None).expect("block rewritten");

    let data_line = rewritten
        .lines()
        .find(|l| l.starts_with("data: "))
        .expect("data line");
    let payload: serde_json::Value =
        serde_json::from_str(data_line.trim_start_matches("data: ")).expect("json");
    let conv = payload
        .get("response")
        .and_then(|r| r.get("conversation"))
        .expect("conversation attached");

    assert_eq!(
        conv,
        &json!({ "id": "conv_xyz" }),
        "streaming payload must flatten object-form conversation"
    );
    assert!(
        conv.get("id").unwrap().is_string(),
        "conversation.id must be a plain string, got {conv:?}"
    );
}

#[test]
fn delta_blocks_skip_dom_parse_with_or_without_event_header() {
    use super::DOM_PARSES;

    let body = hello_request();
    let cases = [
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\\n\\\"quoted\\\"\",\"seq\":42,\"neg\":-7,\"score\":1.5,\"ok\":true,\"none\":null,\"items\":[1,-2,3.5,false,null,\"x\",{\"k\":\"v\"}]}",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\\n\\\"quoted\\\"\"}",
        "event: message\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}",
        "event: response.created\ndata: {\"type\":\"response.output_text.delta\",\"response\":{\"store\":false}}",
        "data: {\"item\":{\"type\":\"response.created\"},\"response\":{\"store\":false}}",
        "data: {\"type\":null,\"response\":{\"store\":false}}",
    ];

    for block in cases {
        let before = DOM_PARSES.get();
        assert!(
            rewrite_streaming_block(block, &body, Some("resp_prev")).is_none(),
            "delta/non-lifecycle block must not be rewritten: {block}"
        );
        assert_eq!(
            DOM_PARSES.get() - before,
            0,
            "fast path must skip Value DOM parse for: {block}"
        );
    }
}

#[test]
fn lifecycle_blocks_rewrite_across_headers_multiline_escaped_and_duplicate_type() {
    use super::DOM_PARSES;

    let body = hello_request();

    for event_type in [
        "response.created",
        "response.queued",
        "response.in_progress",
        "response.completed",
        "response.incomplete",
        "response.failed",
    ] {
        let block = format!("data: {{\"type\":\"{event_type}\",\"response\":{{\"store\":false}}}}");
        let before = DOM_PARSES.get();
        let out = rewrite_streaming_block(&block, &body, Some("resp_prev"))
            .expect("headerless lifecycle block rewritten");
        assert_eq!(DOM_PARSES.get() - before, 1);
        let payload: serde_json::Value =
            serde_json::from_str(out.trim_start_matches("data: ")).expect("valid json");
        assert_eq!(payload["response"]["store"], true);
        assert_eq!(payload["response"]["previous_response_id"], "resp_prev");
    }

    for block in [
        "event: response.output_text.delta\ndata: {\"type\":\"response.created\",\"response\":{\"store\":false}}",
        "event: message\ndata: {\"type\":\"response.created\",\"response\":{\"store\":false}}",
        "event:\ndata: {\"type\":\"response.created\",\"response\":{\"store\":false}}",
        "data: {\"type\":\"response\\u002ecreated\",\"response\":{\"store\":false}}",
        "data: {\"type\":\"response.output_text.delta\",\"type\":\"response.created\",\"response\":{\"store\":false}}",
    ] {
        let out = rewrite_streaming_block(block, &body, Some("resp_prev"))
            .expect("lifecycle payload rewritten regardless of event header");
        let data_line = out
            .lines()
            .find(|l| l.starts_with("data: "))
            .expect("data line");
        let payload: serde_json::Value =
            serde_json::from_str(data_line.trim_start_matches("data: ")).expect("valid json");
        assert_eq!(payload["response"]["store"], true, "block={block}");
        assert_eq!(
            payload["response"]["previous_response_id"], "resp_prev",
            "block={block}"
        );
    }

    let multiline = "id: 7\nevent: response.completed\ndata: {\"type\":\"response.completed\",\ndata: \"response\":{\"store\":false}}\nretry: 1000";
    let out = rewrite_streaming_block(multiline, &body, None).expect("multiline rewritten");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0], "id: 7");
    assert_eq!(lines[1], "event: response.completed");
    assert!(lines[2].starts_with("data: "));
    assert_eq!(lines[3], "retry: 1000");
    let payload: serde_json::Value =
        serde_json::from_str(lines[2].trim_start_matches("data: ")).expect("valid json");
    assert_eq!(payload["response"]["store"], true);

    let unchanged = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"store\":true}}";
    assert!(rewrite_streaming_block(unchanged, &body, None).is_none());
}

#[test]
fn malformed_empty_and_non_object_blocks_return_none() {
    use super::DOM_PARSES;

    let body = hello_request();
    for block in [
        "   ",
        ": keep-alive",
        "event: response.created",
        "data: ",
        "data: {not json",
        "data: [1, 2]",
        "data: \"response.created\"",
        "data: {\"type\": 123, \"response\": {\"store\": false}}",
        "data: {\"type\": \"response\\u002eoutput_text.delta\", \"response\": {\"store\": false}}",
    ] {
        assert!(
            rewrite_streaming_block(block, &body, None).is_none(),
            "block={block}"
        );
    }

    let before = DOM_PARSES.get();
    assert!(rewrite_streaming_block(
        "event: response.output_text.delta\ndata: {not valid json",
        &body,
        None,
    )
    .is_none());
    assert_eq!(
        DOM_PARSES.get() - before,
        1,
        "malformed payload still reaches Value parse warning path regardless of event header"
    );
}

#[tracing_test::traced_test]
#[test]
fn lone_surrogate_in_discarded_delta_field_falls_through_and_warns() {
    use super::DOM_PARSES;

    let body = hello_request();
    for block in [
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"\\uD800\"}",
        "data: {\"type\":\"response.output_text.delta\",\"items\":[\"\\uDC00\"]}",
        "data: {\"type\":\"response.output_text.delta\",\"nested\":{\"\\uD800\":1}}",
    ] {
        let before = DOM_PARSES.get();
        assert!(rewrite_streaming_block(block, &body, None).is_none());
        assert_eq!(
            DOM_PARSES.get() - before,
            1,
            "lone surrogate must fail probe and reach Value warning path: {block}"
        );
    }
    assert!(logs_contain("Failed to parse streaming JSON payload"));

    use serde::de::{value::Error as DeError, Visitor};

    let probe_err = serde_json::from_str::<super::EventTypeProbe>("[]")
        .err()
        .expect("array rejected by EventTypeProbe")
        .to_string();
    assert!(probe_err.contains("a JSON object"), "{probe_err}");
    let valid_err = Visitor::visit_bytes::<DeError>(super::ValidJson, b"")
        .err()
        .expect("bytes rejected by ValidJson")
        .to_string();
    assert!(valid_err.contains("a JSON value"), "{valid_err}");
}

#[test]
fn rebuild_sse_block_preserves_exact_line_layout_for_all_shapes() {
    use super::rebuild_sse_block;

    assert_eq!(
        rebuild_sse_block(
            "id: 1\nevent: response.created\ndata: old\nretry: 500",
            "{\"ok\":true}"
        ),
        "id: 1\nevent: response.created\ndata: {\"ok\":true}\nretry: 500"
    );
    assert_eq!(
        rebuild_sse_block(
            "event: response.created\ndata: part1\ndata: part2\nid: 9",
            "{\"ok\":true}"
        ),
        "event: response.created\ndata: {\"ok\":true}\nid: 9"
    );
    assert_eq!(
        rebuild_sse_block("data: old\nid: 1", "{\"ok\":true}"),
        "data: {\"ok\":true}\nid: 1"
    );
    assert_eq!(
        rebuild_sse_block("event: response.created", "{}"),
        "event: response.created\ndata: {}"
    );
    assert_eq!(rebuild_sse_block("", "{}"), "data: {}");
    assert_eq!(
        rebuild_sse_block("event: x\ndata:old\nid: 1", "{}"),
        "event: x\ndata: {}\nid: 1"
    );
    assert_eq!(
        rebuild_sse_block("\nevent: x\ndata: a", "{}"),
        "\nevent: x\ndata: {}"
    );
}
