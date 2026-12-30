//! Request shapes from the Anthropic stable and beta Messages APIs.
#![expect(clippy::expect_used, reason = "integration test assertions")]

use openai_protocol::messages::{CountMessageTokensRequest, CreateMessageRequest};
use serde_json::{json, Value};
use validator::Validate;

fn round_trip(body: &Value) -> Value {
    let bytes = serde_json::to_vec(body).expect("serialize test request");
    let request: CreateMessageRequest =
        serde_json::from_slice(&bytes).expect("deserialize CreateMessageRequest");
    request.validate().expect("validate CreateMessageRequest");
    let count: CountMessageTokensRequest =
        serde_json::from_slice(&bytes).expect("deserialize CountMessageTokensRequest");
    count
        .validate()
        .expect("validate CountMessageTokensRequest");
    let written = serde_json::to_value(request).expect("re-serialize CreateMessageRequest");
    let counted = serde_json::to_value(count).expect("re-serialize CountMessageTokensRequest");
    for key in ["messages", "thinking", "tools", "output_config"] {
        assert_eq!(written[key], counted[key], "{key}");
    }
    written
}

#[test]
fn inline_system_effort_is_independent_of_request_effort() {
    let mut body = json!({
        "model": "m",
        "max_tokens": 64,
        "output_config": {"effort": "low"},
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "question"}]},
            {
                "role": "system",
                "content": [{
                    "type": "text",
                    "text": "brief",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"}
                }],
                "output_config": {"effort": "high"},
                "clear_at": "next_user_message"
            }
        ]
    });
    let written = round_trip(&body);
    assert_eq!(written["messages"], body["messages"]);
    assert_eq!(written["output_config"], body["output_config"]);
    body.as_object_mut()
        .expect("request object")
        .remove("output_config");
    body["messages"][1] = json!({"role": "system", "output_config": {"effort": "max"}});
    let written = round_trip(&body);
    assert!(written.get("output_config").is_none());
    assert_eq!(written["messages"][1]["content"], json!([]));
    assert_eq!(written["messages"][1]["output_config"]["effort"], "max");
    for bad in [
        json!({"role": "system", "output_config": {}}),
        json!({"role": "assistant"}),
        json!({"role": "user", "content": "question", "clear_at": "never"}),
        json!({"role": "system", "content": "brief", "output_confg": {}}),
    ] {
        body["messages"][1] = bad;
        assert!(serde_json::from_value::<CreateMessageRequest>(body.clone()).is_err());
    }
}

#[test]
fn provider_blocks_toolsets_and_thinking_survive_replay() {
    let body = json!({
        "model": "m",
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": "start"},
            {
                "role": "system",
                "clear_at": "never",
                "content": [
                    {
                        "type": "tool_addition",
                        "tool": {
                            "type": "tool_definition",
                            "definition": {"name": "a", "input_schema": {"type": "object"}}
                        }
                    },
                    {
                        "type": "tool_removal",
                        "tool": {"type": "tool_reference", "name": "a"}
                    }
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "compaction",
                        "content": null,
                        "encrypted_content": "opaque",
                        "signature": "s",
                        "tool_changes": []
                    },
                    {"type": "fallback", "from": {"model": "m"}, "to": {"model": "n"}},
                    {
                        "type": "advisor_tool_result",
                        "tool_use_id": "srv_1",
                        "content": {
                            "type": "advisor_tool_result_error",
                            "error_code": "unavailable"
                        }
                    },
                    {"type": "mcp_tool_listing", "mcp_server_name": "srv", "tools": []}
                ]
            },
            {"role": "user", "content": "continue"}
        ],
        "thinking": {
            "type": "adaptive",
            "display": "titles",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"}
        },
        "mcp_servers": [{"type": "url", "name": "srv", "url": "https://example.com/mcp"}],
        "container": {"skills": [{"type": "anthropic", "skill_id": "xlsx", "version": "latest"}]},
        "tools": [
            {"type": "browser_toolset_20260801"},
            {"type": "computer_toolset_20260801", "configs": {}},
            {"type": "mcp_toolset", "mcp_server_name": "srv", "tools": []}
        ]
    });
    let written = round_trip(&body);
    for key in ["messages", "tools", "thinking", "container"] {
        assert_eq!(written[key], body[key], "{key}");
    }
}

#[test]
fn running_tool_results_can_continue_until_completion() {
    let mut body = json!({
        "model": "m",
        "max_tokens": 64,
        "tools": [
            {"name": "job", "input_schema": {"type": "object"}},
            {"type": "wait_20261101", "name": "wait"}
        ],
        "messages": [
            {"role": "user", "content": "start"},
            {
                "role": "assistant",
                "content": [{
                    "type": "tool_use",
                    "id": "t",
                    "name": "job",
                    "input": {},
                    "caller": {"type": "direct"}
                }]
            },
            {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "t",
                    "status": "running",
                    "content": "started"
                }]
            },
            {"role": "assistant", "content": "waiting"},
            {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "t",
                    "status": "completed",
                    "content": [{"type": "browser_state", "tabs": [], "state_changes": []}]
                }]
            }
        ]
    });
    assert_eq!(round_trip(&body)["messages"], body["messages"]);
    for status in ["completed", "failed"] {
        body["messages"][2]["content"][0]["status"] = json!(status);
        let request: CreateMessageRequest =
            serde_json::from_value(body.clone()).expect("deserialize request");
        assert!(request.validate().is_err());
    }
}

#[test]
fn inline_tool_choice_uses_the_declared_definition() {
    let mut body = json!({
        "model": "m",
        "max_tokens": 64,
        "tool_choice": {"type": "tool", "name": "lookup"},
        "messages": [
            {"role": "user", "content": "search"},
            {
                "role": "system",
                "content": [{
                    "type": "tool_addition",
                    "tool": {
                        "type": "tool_definition",
                        "definition": {"name": "lookup", "input_schema": {"type": "object"}}
                    }
                }]
            }
        ]
    });
    assert_eq!(round_trip(&body)["messages"], body["messages"]);
    body["tool_choice"]["name"] = json!("missing");
    let request: CreateMessageRequest = serde_json::from_value(body).expect("deserialize request");
    assert!(request.validate().is_err());
}

#[test]
fn media_and_caller_fields_survive_relay() {
    let body = json!({
        "model": "m",
        "max_tokens": 64,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {"type": "text", "media_type": "text/plain", "data": "abc"}
                    },
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/image.png"},
                        "transformations": {}
                    }
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "server_tool_use",
                        "id": "s",
                        "name": "web_search",
                        "input": {},
                        "caller": {"type": "direct"}
                    },
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": "s",
                        "content": [],
                        "caller": {"type": "direct"}
                    },
                    {
                        "type": "tool_use",
                        "id": "t",
                        "name": "list_tabs",
                        "toolset_name": "browser",
                        "input": {}
                    }
                ]
            },
            {
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": "t",
                    "toolset_name": "browser",
                    "content": "ok"
                }]
            }
        ]
    });
    assert_eq!(round_trip(&body)["messages"], body["messages"]);
}

#[test]
fn enabled_thinking_allows_optional_budget_tokens() {
    let body = json!({
        "model": "m",
        "max_tokens": 64,
        "thinking": {"type": "enabled", "display": "titles"},
        "messages": [{"role": "user", "content": "hi"}]
    });
    let written = round_trip(&body);
    assert_eq!(written["thinking"], body["thinking"]);
}
