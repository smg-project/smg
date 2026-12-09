use axum::http::StatusCode;
use openai_protocol::{
    responses::{
        ResponseInput, ResponseInputOutputItem, ResponsesRequest, ResponsesToolChoice,
        ToolChoiceOptions,
    },
    validated::Normalizable,
};
use serde_json::{json, Value};
use validator::Validate;

use super::*;
use crate::routers::grpc::common::responses::utils::extract_tools_from_response_tools;

fn parse_request(body: Value) -> ResponsesRequest {
    serde_json::from_value(body).expect("request should deserialize")
}

#[test]
fn lowers_codex_subagent_request_with_additional_tools_and_agent_message() {
    let mut req = parse_request(json!({
        "model": "test-model",
        "stream": true,
        "tools": [],
        "input": [
            {
                "type": "additional_tools",
                "id": "at_1",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "functions",
                        "description": "",
                        "tools": [
                            {
                                "type": "function",
                                "name": "exec_command",
                                "description": "Run shell command",
                                "parameters": {"type": "object", "properties": {}},
                                "strict": false
                            },
                            {
                                "type": "custom",
                                "name": "apply_patch",
                                "description": "Patch files"
                            }
                        ]
                    },
                    {
                        "type": "namespace",
                        "name": "clock",
                        "description": "Clock tools",
                        "tools": [{
                            "type": "function",
                            "name": "now",
                            "description": "Current time",
                            "parameters": {"type": "object", "properties": {}}
                        }]
                    },
                    {
                        "type": "namespace",
                        "name": "collaboration",
                        "description": "Multi-agent tools",
                        "tools": [{
                            "type": "function",
                            "name": "send_message",
                            "description": "Send message",
                            "parameters": {"type": "object", "properties": {}}
                        }]
                    }
                ]
            },
            {
                "type": "message",
                "id": "msg_sys",
                "role": "developer",
                "content": [{"type": "input_text", "text": "Base instructions"}]
            },
            {
                "type": "agent_message",
                "id": "am_1",
                "author": "/root",
                "recipient": "/root/worker_1",
                "content": [{"type": "input_text", "text": "Reply with OK-123."}]
            }
        ]
    }));

    // ValidatedJson runs normalize() before routing; empty top-level tools: []
    // must default to auto (not none) when inline additional_tools exist.
    req.normalize();
    assert!(matches!(
        req.tool_choice,
        Some(ResponsesToolChoice::Options(ToolChoiceOptions::Auto))
    ));

    // Custom tool_choice targeting an unwrapped default-namespace tool must
    // strip the `functions.` qualifier to match the bare offered tool name.
    let mut custom_choice_req = req.clone();
    custom_choice_req.tool_choice = Some(
        serde_json::from_value(json!({"type": "custom", "name": "functions.apply_patch"})).unwrap(),
    );
    lower_responses_request_for_local_backend(&mut custom_choice_req)
        .expect("lowering succeeds with custom tool_choice");
    assert_eq!(
        serde_json::to_value(&custom_choice_req.tool_choice).unwrap(),
        json!({"type": "custom", "name": "apply_patch"})
    );

    // Literal top-level custom names with a `functions.` prefix must stay
    // intact when an unrelated inline `functions` namespace is unwrapped.
    let mut literal_custom_req = parse_request(json!({
        "model": "test-model",
        "tools": [{"type": "custom", "name": "functions.apply_patch"}],
        "tool_choice": {"type": "custom", "name": "functions.apply_patch"},
        "input": [
            {
                "type": "additional_tools",
                "tools": [{
                    "type": "namespace",
                    "name": "functions",
                    "description": "",
                    "tools": [{"type": "function", "name": "exec_command", "parameters": {"type": "object"}}]
                }]
            },
            {"role": "user", "content": "patch it"}
        ]
    }));
    lower_responses_request_for_local_backend(&mut literal_custom_req)
        .expect("lowering preserves literal dotted custom tool");
    assert_eq!(
        serde_json::to_value(&literal_custom_req.tool_choice).unwrap(),
        json!({"type": "custom", "name": "functions.apply_patch"})
    );

    // An unwrapped `functions.apply_patch` member must not block rewriting
    // `tool_choice: functions.apply_patch` to the unwrapped `apply_patch`.
    let mut collision_req = parse_request(json!({
        "model": "test-model",
        "tool_choice": {"type": "custom", "name": "functions.apply_patch"},
        "input": [
            {
                "type": "additional_tools",
                "tools": [{
                    "type": "namespace",
                    "name": "functions",
                    "description": "",
                    "tools": [
                        {"type": "custom", "name": "apply_patch"},
                        {"type": "custom", "name": "functions.apply_patch"}
                    ]
                }]
            },
            {"role": "user", "content": "patch it"}
        ]
    }));
    lower_responses_request_for_local_backend(&mut collision_req)
        .expect("lowering rewrites choice to unwrapped apply_patch");
    assert_eq!(
        serde_json::to_value(&collision_req.tool_choice).unwrap(),
        json!({"type": "custom", "name": "apply_patch"})
    );

    lower_responses_request_for_local_backend(&mut req).expect("lowering succeeds");

    let wire = serde_json::to_value(&req).unwrap();
    let tools = wire["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 4);
    assert_eq!(tools[0]["type"], "function");
    assert_eq!(tools[0]["name"], "exec_command");
    assert_eq!(tools[1]["type"], "custom");
    assert_eq!(tools[1]["name"], "apply_patch");
    assert_eq!(tools[2]["type"], "namespace");
    assert_eq!(tools[2]["name"], "clock");
    assert_eq!(tools[3]["type"], "namespace");
    assert_eq!(tools[3]["name"], "collaboration");

    let input = wire["input"].as_array().expect("input array");
    assert_eq!(input.len(), 2);
    assert_eq!(input[0]["type"], "message");
    assert_eq!(input[0]["role"], "developer");

    assert_eq!(input[1]["type"], "message");
    assert_eq!(input[1]["id"], "am_1");
    assert_eq!(input[1]["role"], "user");
    let text = input[1]["content"][0]["text"].as_str().unwrap();
    assert!(text.contains("Sender: /root"), "{text}");
    assert!(text.contains("Recipient: /root/worker_1"), "{text}");
    assert!(text.ends_with("Reply with OK-123."), "{text}");
}

#[test]
fn inline_tool_declarations_alone_leave_no_local_model_input() {
    let mut req = parse_request(json!({
        "model":"test-model",
        "input":[{"type":"additional_tools", "role":"developer",
            "tools":[{"type":"function","name":"exec_command"}]}]
    }));
    let response = lower_responses_request_for_local_backend(&mut req).unwrap_err();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[test]
fn rejects_encrypted_agent_message_for_local_backends() {
    let mut req = parse_request(json!({
        "model": "test-model",
        "input": [{
            "type": "agent_message",
            "id": "am_enc",
            "author": "/root",
            "recipient": "/root/worker_1",
            "content": [
                {"type": "input_text", "text": "Header"},
                {"type": "encrypted_content", "encrypted_content": "gAAAAB-secret"}
            ]
        }]
    }));

    let response = lower_responses_request_for_local_backend(&mut req)
        .expect_err("encrypted_content must be refused");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[test]
fn coalesces_duplicate_tools_and_keeps_explicit_functions_namespace_consistent() {
    // 1. Repeated inline declarations deduplicate by name (latest wins).
    let mut dedup = parse_request(json!({
        "model": "test-model",
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [{
                    "type": "namespace",
                    "name": "functions",
                    "description": "",
                    "tools": [{
                        "type": "function",
                        "name": "exec_command",
                        "description": "v1",
                        "parameters": {"type": "object"}
                    }]
                }, {
                    "type": "namespace",
                    "name": "collaboration",
                    "description": "Collab",
                    "tools": [{
                        "type": "function",
                        "name": "send_message",
                        "description": "v1",
                        "parameters": {"type": "object"}
                    }]
                }]
            },
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [{
                    "type": "namespace",
                    "name": "functions",
                    "description": "",
                    "tools": [{
                        "type": "function",
                        "name": "exec_command",
                        "description": "v2",
                        "parameters": {"type": "object"}
                    }]
                }, {
                    "type": "namespace",
                    "name": "collaboration",
                    "description": "Collab",
                    "tools": [{
                        "type": "function",
                        "name": "send_message",
                        "description": "v2",
                        "parameters": {"type": "object"}
                    }]
                }]
            },
            {"role": "user", "content": "run"},
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "exec_command",
                "namespace": "functions",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "ok"
            }
        ]
    }));
    lower_responses_request_for_local_backend(&mut dedup).unwrap();
    let wire = serde_json::to_value(&dedup).unwrap();
    let tools = wire["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0]["name"], "exec_command");
    assert_eq!(tools[0]["description"], "v2");
    assert_eq!(tools[1]["tools"].as_array().unwrap().len(), 1);
    assert_eq!(tools[1]["tools"][0]["description"], "v2");
    let ResponseInput::Items(items) = &dedup.input else {
        panic!("expected items");
    };
    assert!(matches!(
        &items[1],
        ResponseInputOutputItem::FunctionToolCall { namespace: None, name, .. } if name == "exec_command"
    ));

    // 2. When top-level tools already declare a `functions` namespace, inline
    // `functions` members coalesce into it so `tool_choice` targeting
    // `functions.<new>` remains valid.
    let mut mixed = parse_request(json!({
        "model": "test-model",
        "tools": [{
            "type": "namespace",
            "name": "functions",
            "description": "Explicit functions namespace",
            "tools": [{
                "type": "function",
                "name": "write_stdin",
                "parameters": {"type": "object"}
            }]
        }],
        "tool_choice": {"type": "function", "name": "exec_command", "namespace": "functions"},
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [{
                    "type": "namespace",
                    "name": "functions",
                    "description": "",
                    "tools": [{
                        "type": "function",
                        "name": "exec_command",
                        "parameters": {"type": "object"}
                    }, {"type": "custom", "name": "apply_patch"}]
                }]
            },
            {"role": "user", "content": "Run git status"}
        ]
    }));
    for (choice, expected) in [
        (
            json!({"type": "function", "name": "exec_command"}),
            "functions.exec_command",
        ),
        (
            json!({"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "exec_command"}]}),
            "functions.exec_command",
        ),
        (
            json!({"type": "custom", "name": "apply_patch"}),
            "functions.apply_patch",
        ),
    ] {
        let mut request = mixed.clone();
        request.tool_choice = Some(serde_json::from_value(choice).unwrap());
        request.validate().unwrap();
        lower_responses_request_for_local_backend(&mut request).unwrap();
        let tools = extract_tools_from_response_tools(request.tools.as_deref());
        let offered = request
            .tool_choice
            .unwrap()
            .to_chat_tool_choice()
            .narrow_tools(&tools)
            .unwrap();
        assert_eq!(offered.len(), 1);
        assert_eq!(offered[0].function.name, expected);
    }
    lower_responses_request_for_local_backend(&mut mixed).unwrap();
    let wire = serde_json::to_value(&mixed).unwrap();
    assert_eq!(wire["tools"].as_array().unwrap().len(), 1);
    assert_eq!(wire["tools"][0]["type"], "namespace");
    assert_eq!(wire["tools"][0]["name"], "functions");
    let members = wire["tools"][0]["tools"].as_array().unwrap();
    assert_eq!(members.len(), 3);
    assert_eq!(members[0]["name"], "write_stdin");
    assert_eq!(members[1]["name"], "exec_command");
    assert_eq!(wire["tool_choice"]["namespace"], "functions");
    assert_eq!(wire["tool_choice"]["name"], "exec_command");
}

#[test]
fn lowers_missing_reasoning_id_for_local_backends() {
    let mut req = parse_request(json!({
        "model": "test-model",
        "input": [
            {"role": "user", "content": "check status"},
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "thinking"}],
                "content": null
            },
            {
                "type": "reasoning",
                "id": null,
                "summary": []
            },
            {
                "type": "reasoning",
                "id": "rs_existing",
                "summary": [],
                "encrypted_content": "opaque"
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "exec_command",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "ok"
            }
        ]
    }));

    lower_responses_request_for_local_backend(&mut req)
        .expect("missing/null reasoning ids should be lowered");

    let wire = serde_json::to_value(&req).unwrap();
    let items = wire["input"].as_array().unwrap();
    let generated_1 = items[1]["id"].as_str().expect("missing id synthesized");
    let generated_2 = items[2]["id"].as_str().expect("null id synthesized");
    assert!(generated_1.starts_with("rs_"), "{generated_1}");
    assert!(generated_2.starts_with("rs_"), "{generated_2}");
    assert_ne!(generated_1, generated_2);
    assert!(items[1].get("content").is_none());
    assert_eq!(items[3]["id"], "rs_existing");
    assert_eq!(items[3]["encrypted_content"], "opaque");
}

#[test]
fn lowers_call_id_less_function_call_output_for_local_backends() {
    let mut req = parse_request(json!({
        "model": "test-model",
        "input": [
            {"role": "user", "content": "open the page"},
            {
                "type": "function_call_output",
                "name": "codex_apps_open_page",
                "namespace": "agent",
                "output": "{\"page_id\":null}"
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "exec_command",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "ok"
            }
        ]
    }));

    lower_responses_request_for_local_backend(&mut req)
        .expect("call_id-less function_call_output should lower cleanly");

    let wire = serde_json::to_value(&req).unwrap();
    let items = wire["input"].as_array().unwrap();
    assert_eq!(items[1]["type"], "message");
    assert_eq!(items[1]["role"], "user");
    assert_eq!(
        items[1]["content"][0]["text"],
        "[tool_output agent.codex_apps_open_page]\n{\"page_id\":null}"
    );
    // Normal call_id-bearing function_call_output stays untouched.
    assert_eq!(items[3]["type"], "function_call_output");
    assert_eq!(items[3]["call_id"], "call_1");
    assert_eq!(items[3]["output"], "ok");
}

#[test]
fn lowers_tool_search_and_web_search_items_for_local_backends() {
    let mut req = parse_request(json!({
        "model": "test-model",
        "tools": [],
        "input": [
            {"role": "user", "content": "check weather"},
            {
                "type": "tool_search_call",
                "call_id": "ts_1",
                "arguments": {"query": "weather"},
                "execution": "client"
            },
            {
                "type": "tool_search_output",
                "call_id": "ts_1",
                "execution": "client",
                "tools": [{
                    "type": "function",
                    "name": "get_weather",
                    "parameters": {"type": "object"}
                }]
            },
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "sf weather"}
            }
        ]
    }));

    let mut explicit = req.clone();
    explicit.tool_choice = Some(ResponsesToolChoice::Options(ToolChoiceOptions::None));
    explicit.normalize();
    lower_responses_request_for_local_backend(&mut explicit).unwrap();
    assert!(matches!(
        explicit.tool_choice,
        Some(ResponsesToolChoice::Options(ToolChoiceOptions::None))
    ));

    let mut named = req.clone();
    named.tool_choice = Some(
        serde_json::from_value(json!({
            "type": "function",
            "name": "get_weather"
        }))
        .unwrap(),
    );
    named
        .validate()
        .expect("a discovered function can be selected by name");

    req.validate().unwrap();
    req.normalize();
    assert!(matches!(
        req.tool_choice,
        Some(ResponsesToolChoice::Options(ToolChoiceOptions::Auto))
    ));
    lower_responses_request_for_local_backend(&mut req)
        .expect("tool_search and web_search_call should lower cleanly");

    let wire = serde_json::to_value(&req).unwrap();
    let tools = wire["tools"].as_array().expect("discovered tool lifted");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], "get_weather");
    let items = wire["input"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["role"], "user");
}

#[tokio::test]
async fn rejects_invalid_discovered_tools_with_their_input_path() {
    for (tool, code) in [
        (json!({"type": "function"}), "invalid_tool"),
        (
            json!({"type": "function", "name": "lookup", "parameters": []}),
            "invalid_type",
        ),
        (json!({"type": "local_shell"}), "tool_not_supported"),
    ] {
        let mut req = parse_request(json!({
            "model": "test-model",
            "input": [
                {"role": "user", "content": "hi"},
                {"type": "tool_search_output", "tools": [
                    {"type": "function", "name": "valid", "parameters": {}},
                    tool
                ]}
            ]
        }));
        let response = lower_responses_request_for_local_backend(&mut req).unwrap_err();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let payload: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(payload["error"]["code"], code);
        assert!(payload["error"]["message"]
            .as_str()
            .unwrap()
            .contains("input[1].tools[1]"));
    }
}

fn declared_function(name: &str, description: &str) -> Value {
    json!({
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {"type": "object"}
    })
}

/// Lowering a request whose input items declare many tools reads the standing
/// tools a number of times that grows with the declarations, not with their
/// square: the top-level tools once, and the members of a namespace once
/// where it is declared again. It leaves what a search from the head of the
/// list for every declaration leaves.
#[test]
fn inline_tool_declarations_read_the_standing_tools_once() {
    const DECLARED: usize = 1_024;
    // Twice the names the request holds: its 1,024 top-level tools and, in
    // each of its two input items, 1,025 tools and 1,024 members. A name is
    // read a fixed number of times, where it is declared and where it joins
    // the top-level tools.
    const READS: u64 = 2 * (1_024 + 2 * (1_025 + 1_024));
    // One input item: 1,024 tools, a namespace of 1,024 members, and the name
    // of the first top-level tool again.
    fn declarations(description: &str) -> Vec<Value> {
        let mut tools: Vec<Value> = (0..DECLARED)
            .map(|index| declared_function(&format!("inline_{index:04}"), description))
            .collect();
        let members: Vec<Value> = (0..DECLARED)
            .map(|index| declared_function(&format!("member_{index:04}"), description))
            .collect();
        tools.push(json!({
            "type": "namespace",
            "name": "pack",
            "description": "",
            "tools": members
        }));
        tools.push(declared_function("top_0000", description));
        tools
    }
    let top: Vec<Value> = (0..DECLARED)
        .map(|index| declared_function(&format!("top_{index:04}"), "top"))
        .collect();
    let mut req = parse_request(json!({
        "model": "test-model",
        "tools": top,
        "input": [
            {"type": "additional_tools", "role": "developer", "tools": declarations("first")},
            {"type": "additional_tools", "role": "developer", "tools": declarations("second")},
            {
                "type": "message",
                "id": "msg_user",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}]
            }
        ]
    }));

    let before = tools_read();
    lower_responses_request_for_local_backend(&mut req).unwrap();
    let read = tools_read() - before;

    assert!(
        read <= READS,
        "{read} names read for {DECLARED} top-level tools and two input items of {DECLARED} \
         tools and {DECLARED} members each"
    );

    let wire = serde_json::to_value(&req).unwrap();
    let tools = wire["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2 * DECLARED + 1);
    // The top-level tools keep their places. The one declared again inline
    // holds its latest declaration.
    for (index, tool) in tools.iter().take(DECLARED).enumerate() {
        assert_eq!(tool["name"], format!("top_{index:04}"));
        let description = if index == 0 { "second" } else { "top" };
        assert_eq!(tool["description"], description);
    }
    // The inline tools follow in the order of their first declaration, each
    // with its latest declaration.
    for (index, tool) in tools.iter().skip(DECLARED).take(DECLARED).enumerate() {
        assert_eq!(tool["name"], format!("inline_{index:04}"));
        assert_eq!(tool["description"], "second");
    }
    let pack = &tools[2 * DECLARED];
    assert_eq!(pack["name"], "pack");
    let members = pack["tools"].as_array().unwrap();
    assert_eq!(members.len(), DECLARED);
    for (index, member) in members.iter().enumerate() {
        assert_eq!(member["name"], format!("member_{index:04}"));
        assert_eq!(member["description"], "second");
    }
}

/// A request of `top` top-level functions and a top-level `functions`
/// namespace of one member, whose first input item declares `members` more
/// members of that namespace inline, where a request may name them bare.
fn request_with_inline_members(top: usize, members: usize, tool_choice: Value) -> ResponsesRequest {
    let mut tools: Vec<Value> = (0..top)
        .map(|index| declared_function(&format!("top_{index:04}"), "top"))
        .collect();
    tools.push(json!({
        "type": "namespace",
        "name": "functions",
        "description": "",
        "tools": [declared_function("standing_member", "member")]
    }));
    let inline: Vec<Value> = (0..members)
        .map(|index| declared_function(&format!("member_{index:04}"), "member"))
        .collect();
    parse_request(json!({
        "model": "test-model",
        "tools": tools,
        "tool_choice": tool_choice,
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [{
                    "type": "namespace",
                    "name": "functions",
                    "description": "",
                    "tools": inline
                }]
            },
            {
                "type": "message",
                "id": "msg_user",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}]
            }
        ]
    }))
}

/// An allowed list of the first `names` inline members, by their bare names.
fn allowed_members(names: usize) -> Value {
    let entries: Vec<Value> = (0..names)
        .map(|index| json!({"type": "function", "name": format!("member_{index:04}")}))
        .collect();
    json!({"type": "allowed_tools", "mode": "required", "tools": entries})
}

/// The names of tools and members the lowering of `req` reads.
fn names_read_lowering(req: &mut ResponsesRequest) -> u64 {
    let before = tools_read();
    lower_responses_request_for_local_backend(req).unwrap();
    tools_read() - before
}

/// Asserts that the allowed list of `req` names the first `names` inline
/// members, each with the `functions` prefix.
fn assert_members_prefixed(req: &ResponsesRequest, names: usize) {
    let wire = serde_json::to_value(req).unwrap();
    let allowed = wire["tool_choice"]["tools"].as_array().unwrap();
    assert_eq!(allowed.len(), names);
    for (index, entry) in allowed.iter().enumerate() {
        assert_eq!(entry["name"], format!("functions.member_{index:04}"));
    }
}

/// Lowering a request whose allowed list names many inline members of the
/// `functions` namespace reads the names of its tools a number of times that
/// grows with the request, not with the list times the tools: the record of
/// the top-level tools answers for the bare declarations, and each member is
/// read once for the list. The request is one the validation accepts.
#[test]
fn an_allowed_list_reads_the_standing_tools_once() {
    const COUNT: usize = 1_024;
    // Twice the names the request holds: 1,024 top-level tools, the one
    // standing member, 1,024 inline members and 1,024 allowed entries.
    const READS: u64 = 2 * (1_024 + 1 + 1_024 + 1_024);
    let mut req = request_with_inline_members(COUNT, COUNT, allowed_members(COUNT));
    assert!(req.validate().is_ok());

    let read = names_read_lowering(&mut req);

    assert!(
        read <= READS,
        "{read} names read for {COUNT} top-level tools, {COUNT} inline members and {COUNT} \
         allowed entries"
    );
    assert_members_prefixed(&req, COUNT);
}

/// The names an allowed list of the first `names` of 64 inline members adds
/// to those a lowering reads: the names read with the list, less the names
/// read with no list. Both requests are ones the validation accepts.
fn names_read_for_a_list_of(names: usize) -> u64 {
    const TOP: usize = 8;
    const MEMBERS: usize = 64;
    let mut listed = request_with_inline_members(TOP, MEMBERS, allowed_members(names));
    let mut plain = request_with_inline_members(TOP, MEMBERS, json!("auto"));
    assert!(listed.validate().is_ok());
    assert!(plain.validate().is_ok());

    let read = names_read_lowering(&mut listed) - names_read_lowering(&mut plain);

    assert_members_prefixed(&listed, names);
    read
}

/// A list of 16 names searches the members for each name: the entry of the
/// n-th inline member reads the one standing member and the n members up to
/// its own, 2 + 3 + ... + 17 names for the list.
#[test]
fn an_allowed_list_of_sixteen_names_searches_the_members() {
    assert_eq!(names_read_for_a_list_of(16), 152);
}

/// A list of 17 names reads each member once, as far as its names need them:
/// the one standing member and the 17 members asked, not the 64 declared. The
/// first name is found through the set, the last sixteen one by one.
#[test]
fn an_allowed_list_of_seventeen_names_reads_each_member_once() {
    assert_eq!(names_read_for_a_list_of(17), 18);
}

/// A list of 32 names reads each member once all the same: the one standing
/// member and the 32 members asked.
#[test]
fn an_allowed_list_of_thirty_two_names_reads_each_member_once() {
    assert_eq!(names_read_for_a_list_of(32), 33);
}

/// An allowed entry takes the `functions` prefix only where a member of a
/// `functions` namespace holds its name and no bare declaration does: a bare
/// declaration keeps its spelling, a top-level one and an inline one alike,
/// also where a member holds the same name; a member of a second `functions`
/// namespace counts like one of the first; a member that stands ahead of one
/// asked earlier takes the prefix like any other; a member of another
/// namespace and a name nothing declares are left as they are. A list that
/// searches the members and one that reads them once spell every entry alike.
#[test]
fn an_allowed_entry_is_prefixed_only_where_a_member_alone_holds_its_name() {
    // The name asked and its lowered spelling. The seventh entry asks a member
    // again, behind a name no member holds; the last asks a member that stands
    // ahead of `first_member` in its namespace, behind it.
    const ENTRIES: [(&str, &str); 8] = [
        ("both", "both"),
        ("inline_bare", "inline_bare"),
        ("first_member", "functions.first_member"),
        ("second_member", "functions.second_member"),
        ("elsewhere", "elsewhere"),
        ("undeclared", "undeclared"),
        ("first_member", "functions.first_member"),
        ("passed_member", "functions.passed_member"),
    ];
    // The eight names alone make a list that searches the members. With more
    // names nothing declares, the list reads the members once: nine more ask
    // 14 names no bare declaration holds, compared one by one; twelve ask 17,
    // one found through the set and the last two members one by one; twenty
    // ask 25, and the members run out while the set still holds them.
    for padding in [0, 9, 12, 20] {
        let padded = (0..padding).map(|index| format!("undeclared_{index}"));
        let asked: Vec<String> = ENTRIES
            .iter()
            .map(|(name, _)| (*name).to_owned())
            .chain(padded.clone())
            .collect();
        let lowered: Vec<String> = ENTRIES
            .iter()
            .map(|(_, lowered)| (*lowered).to_owned())
            .chain(padded)
            .collect();
        let allowed: Vec<Value> = asked
            .iter()
            .map(|name| json!({"type": "function", "name": name}))
            .collect();
        let mut req = parse_request(json!({
            "model": "test-model",
            "tools": [
                declared_function("both", "bare"),
                {
                    "type": "namespace",
                    "name": "functions",
                    "description": "",
                    "tools": [
                        declared_function("both", "member"),
                        declared_function("inline_bare", "member"),
                        declared_function("passed_member", "member"),
                        declared_function("first_member", "member")
                    ]
                },
                {
                    "type": "namespace",
                    "name": "functions",
                    "description": "",
                    "tools": [declared_function("second_member", "member")]
                },
                {
                    "type": "namespace",
                    "name": "other",
                    "description": "",
                    "tools": [declared_function("elsewhere", "member")]
                }
            ],
            "tool_choice": {"type": "allowed_tools", "mode": "required", "tools": allowed},
            "input": [
                {
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": [declared_function("inline_bare", "inline")]
                },
                {"role": "user", "content": "hi"}
            ]
        }));

        lower_responses_request_for_local_backend(&mut req).unwrap();

        let wire = serde_json::to_value(&req).unwrap();
        let names: Vec<&str> = wire["tool_choice"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, lowered, "a list of {} names", asked.len());
    }
}

/// A declaration finds the entry it replaces in the record of the list and by
/// no search of the list. Each list here holds a name twice and its record
/// names the second, as no record this module builds does: the declaration
/// lands on the second, where a search from the head of the list meets the
/// first. So it is for a namespace, for a member of a namespace declared again
/// and for a callable tool.
#[test]
fn a_declaration_lands_on_the_entry_its_record_names() {
    fn tool(declaration: Value) -> ResponseTool {
        serde_json::from_value(declaration).expect("tool should deserialize")
    }
    fn namespace(description: &str, members: &[Value]) -> ResponseTool {
        tool(json!({
            "type": "namespace",
            "name": "box",
            "description": description,
            "tools": members
        }))
    }
    fn descriptions(tools: &Value) -> Vec<Value> {
        let tools = tools.as_array().unwrap();
        tools
            .iter()
            .map(|entry| entry["description"].clone())
            .collect()
    }

    // A namespace: the record names the second of two namespaces of one name.
    let mut namespaces = vec![namespace("", &[]), namespace("", &[])];
    let mut positions = ToolPositions::default();
    positions.namespaces.insert("box".to_owned(), 1);
    push_or_replace_tool(&mut namespaces, &mut positions, namespace("inline", &[]));

    // A member: the record of its namespace names the second of two members
    // of one name.
    let twice = [
        declared_function("a", "first"),
        declared_function("a", "second"),
    ];
    let mut members = vec![namespace("", &twice)];
    let mut positions = ToolPositions::default();
    positions.namespaces.insert("box".to_owned(), 0);
    positions
        .members
        .insert(0, HashMap::from([("a".to_owned(), 1)]));
    let inline = [declared_function("a", "inline")];
    push_or_replace_tool(&mut members, &mut positions, namespace("", &inline));

    // A callable tool: the record names the second of two tools of one name.
    let mut callable = vec![
        tool(declared_function("a", "first")),
        tool(declared_function("a", "second")),
    ];
    let mut positions = ToolPositions::default();
    positions.callable.insert("a".to_owned(), 1);
    push_or_replace_tool(
        &mut callable,
        &mut positions,
        tool(declared_function("a", "inline")),
    );

    let namespaces = serde_json::to_value(&namespaces).unwrap();
    let members = serde_json::to_value(&members).unwrap();
    let callable = serde_json::to_value(&callable).unwrap();
    assert_eq!(
        json!({
            "namespace": descriptions(&namespaces),
            "member": descriptions(&members[0]["tools"]),
            "callable": descriptions(&callable)
        }),
        json!({
            "namespace": ["", "inline"],
            "member": ["first", "inline"],
            "callable": ["first", "inline"]
        }),
        "the descriptions of each list behind a declaration described as inline"
    );
}

/// Where the top-level tools hold a name twice, an inline declaration of that
/// name meets the first and leaves the second, for a callable tool and for a
/// namespace alike.
#[test]
fn an_inline_declaration_meets_the_first_standing_tool_of_its_name() {
    let mut req = parse_request(json!({
        "model": "test-model",
        "tools": [
            declared_function("twice", "first"),
            declared_function("twice", "second"),
            {
                "type": "namespace",
                "name": "box",
                "description": "",
                "tools": [declared_function("a", "first")]
            },
            {
                "type": "namespace",
                "name": "box",
                "description": "",
                "tools": [declared_function("a", "second")]
            }
        ],
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    declared_function("twice", "inline"),
                    {
                        "type": "namespace",
                        "name": "box",
                        "description": "",
                        "tools": [
                            declared_function("a", "inline"),
                            declared_function("b", "inline")
                        ]
                    }
                ]
            },
            {
                "type": "message",
                "id": "msg_user",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}]
            }
        ]
    }));

    lower_responses_request_for_local_backend(&mut req).unwrap();

    let wire = serde_json::to_value(&req).unwrap();
    let tools = wire["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 4);
    assert_eq!(tools[0]["description"], "inline");
    assert_eq!(tools[1]["description"], "second");
    let first_box = tools[2]["tools"].as_array().unwrap();
    assert_eq!(first_box.len(), 2);
    assert_eq!(first_box[0]["description"], "inline");
    assert_eq!(first_box[1]["name"], "b");
    let second_box = tools[3]["tools"].as_array().unwrap();
    assert_eq!(second_box.len(), 1);
    assert_eq!(second_box[0]["description"], "second");
}

/// Where a standing namespace holds a member name twice, an inline member of
/// that name meets the first and leaves the second.
#[test]
fn an_inline_member_meets_the_first_standing_member_of_its_name() {
    let mut req = parse_request(json!({
        "model": "test-model",
        "tools": [
            {
                "type": "namespace",
                "name": "box",
                "description": "",
                "tools": [
                    declared_function("a", "first"),
                    declared_function("a", "second")
                ]
            }
        ],
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "box",
                        "description": "",
                        "tools": [declared_function("a", "inline")]
                    }
                ]
            },
            {
                "type": "message",
                "id": "msg_user",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}]
            }
        ]
    }));

    lower_responses_request_for_local_backend(&mut req).unwrap();

    let wire = serde_json::to_value(&req).unwrap();
    let tools = wire["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    let members = tools[0]["tools"].as_array().unwrap();
    assert_eq!(members.len(), 2);
    assert_eq!(members[0]["description"], "inline");
    assert_eq!(members[1]["description"], "second");
}

/// Where an inline declaration adds a member to a namespace declared before
/// it, a later inline declaration of that member meets the added one: the
/// namespace keeps one member of that name.
#[test]
fn a_later_inline_member_meets_the_member_an_earlier_one_added() {
    let mut req = parse_request(json!({
        "model": "test-model",
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "box",
                        "description": "",
                        "tools": [declared_function("b", "kept")]
                    }
                ]
            },
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "box",
                        "description": "",
                        "tools": [declared_function("a", "first")]
                    }
                ]
            },
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    {
                        "type": "namespace",
                        "name": "box",
                        "description": "",
                        "tools": [declared_function("a", "second")]
                    }
                ]
            },
            {
                "type": "message",
                "id": "msg_user",
                "role": "user",
                "content": [{"type": "input_text", "text": "hi"}]
            }
        ]
    }));

    lower_responses_request_for_local_backend(&mut req).unwrap();

    let wire = serde_json::to_value(&req).unwrap();
    let tools = wire["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], "box");
    let members = tools[0]["tools"].as_array().unwrap();
    assert_eq!(members.len(), 2);
    assert_eq!(members[0]["name"], "b");
    assert_eq!(members[0]["description"], "kept");
    assert_eq!(members[1]["name"], "a");
    assert_eq!(members[1]["description"], "second");
}
