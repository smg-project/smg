use openai_protocol::{chat::ChatMessage, common::ConversationRef};

use super::{super::conversions, *};
use crate::routers::grpc::common::responses::{
    history::tests::{function_call_output, function_call_output_input, shape, Stores},
    load_history,
};

fn one_message_request() -> ResponsesRequest {
    ResponsesRequest {
        input: ResponseInput::Items(vec![ResponseInputOutputItem::Message {
            id: "msg_1".to_string(),
            role: "user".to_string(),
            content: vec![responses::ResponseContentPart::InputText {
                text: "What is 6*7?".to_string(),
            }],
            status: Some("completed".to_string()),
            phase: None,
        }]),
        ..Default::default()
    }
}

fn record_search_call(state: &mut ToolLoopState, request: &ResponsesRequest, tag: &str) {
    state.record_call(
        request.tools.as_deref(),
        format!("call_{tag}"),
        "search".to_string(),
        "{}".to_string(),
        "found".to_string(),
        ResponseOutputItem::new_function_tool_call(
            format!("fc_{tag}"),
            format!("call_{tag}"),
            "search".to_string(),
            "{}".to_string(),
            None,
            "completed".to_string(),
        ),
    );
}

#[tokio::test]
async fn the_tool_loop_rebuilds_on_the_loaded_history() {
    let stores = Stores::with_conversation().await;
    let turn_1 = ResponsesRequest {
        input: ResponseInput::Text("What is 6*7?".to_string()),
        conversation: Some(ConversationRef::Id("conv_1".to_string())),
        ..Default::default()
    };
    stores
        .store_turn("resp_1", &turn_1, function_call_output())
        .await;
    let turn_2 = ResponsesRequest {
        input: function_call_output_input(),
        conversation: Some(ConversationRef::Id("conv_1".to_string())),
        ..Default::default()
    };
    let loaded = load_history(stores.history(), &turn_2, None)
        .await
        .expect("the conversation loads");

    let chat = conversions::responses_to_chat(&loaded).expect("the loaded history converts");
    let turns: Vec<&str> = chat
        .messages
        .iter()
        .map(|message| match message {
            ChatMessage::User { .. } => "user",
            ChatMessage::Assistant {
                tool_calls: Some(_),
                ..
            } => "assistant+tool_calls",
            ChatMessage::Tool { .. } => "tool",
            _ => "other",
        })
        .collect();
    assert_eq!(turns, ["user", "assistant+tool_calls", "tool"]);

    let mut state = ToolLoopState::default();
    record_search_call(&mut state, &loaded, "B");
    let next = build_next_request(&mut state, loaded);

    let ResponseInput::Items(items) = &next.input else {
        panic!("the next request's input is an item list");
    };
    assert_eq!(
        shape(items),
        [
            "message:user",
            "function_call:call_A",
            "function_call_output:call_A",
            "function_call:call_B+output",
        ]
    );
    assert_eq!(next.conversation, None);
    assert_eq!(next.store, Some(false));
}

#[test]
fn the_rebuild_moves_the_loaded_items_instead_of_copying_them() {
    let loaded = one_message_request();
    let ResponseInput::Items(items) = &loaded.input else {
        panic!("the loaded request's input is an item list");
    };
    let ResponseInputOutputItem::Message { content, .. } = &items[0] else {
        panic!("the loaded message leads the loaded input");
    };
    let content_before = content.as_ptr();

    let mut state = ToolLoopState::default();
    record_search_call(&mut state, &loaded, "B");
    let next = build_next_request(&mut state, loaded);

    let ResponseInput::Items(items) = &next.input else {
        panic!("the next request's input is an item list");
    };
    assert_eq!(
        shape(items),
        ["message:user", "function_call:call_B+output"]
    );
    let ResponseInputOutputItem::Message { content, .. } = &items[0] else {
        panic!("the loaded message leads the next request's input");
    };
    assert!(
        std::ptr::eq(content.as_ptr(), content_before),
        "the loaded message's content was copied into the next request instead of moved"
    );
    assert!(
        state.calls_to_carry.is_empty(),
        "the executed call was copied into the next request instead of moved"
    );
}

#[test]
fn calls_recorded_in_earlier_iterations_stay_in_every_later_request() {
    let loaded = one_message_request();
    let mut state = ToolLoopState::default();

    record_search_call(&mut state, &loaded, "B");
    let second = build_next_request(&mut state, loaded);
    record_search_call(&mut state, &second, "C");
    let third = build_next_request(&mut state, second);

    let ResponseInput::Items(items) = &third.input else {
        panic!("the third request's input is an item list");
    };
    assert_eq!(
        shape(items),
        [
            "message:user",
            "function_call:call_B+output",
            "function_call:call_C+output",
        ]
    );
    assert!(
        state.calls_to_carry.is_empty(),
        "a call recorded before a build stayed in the state"
    );
}

/// A chain longer than the store keeps reloads as its newest turns; the loader leaves out the
/// result of a call the dropped turn issued.
#[tokio::test]
async fn a_chain_cut_at_the_stores_depth_cap_converts_without_the_dropped_calls_result() {
    use openai_protocol::responses::StringOrContentParts;
    use serde_json::json;

    let stores = Stores::with_conversation().await;
    let call = |k: usize| {
        json!([{
            "type": "function_call", "id": format!("fc_{k}"), "call_id": format!("call_{k}"),
            "name": "calc", "arguments": "{}", "status": "completed"
        }])
    };
    let result = |k: usize| {
        ResponseInput::Items(vec![ResponseInputOutputItem::FunctionCallOutput {
            id: None,
            call_id: Some(format!("call_{k}")),
            caller: None,
            name: None,
            namespace: None,
            output: StringOrContentParts::String("ok".to_string()),
            status: None,
        }])
    };
    // Turn 1 asks and gets call_1; turn k answers call_{k-1} and gets
    // call_k: 101 turns, one more than the memory store's chain keeps.
    stores
        .store_turn(
            "resp_1",
            &ResponsesRequest {
                model: "deepseek-flash".to_string(),
                input: ResponseInput::Text("Start.".to_string()),
                ..Default::default()
            },
            call(1),
        )
        .await;
    for k in 2..=101 {
        stores
            .store_turn(
                &format!("resp_{k}"),
                &ResponsesRequest {
                    model: "deepseek-flash".to_string(),
                    input: result(k - 1),
                    previous_response_id: Some(format!("resp_{}", k - 1)),
                    ..Default::default()
                },
                call(k),
            )
            .await;
    }
    let turn_102 = ResponsesRequest {
        model: "deepseek-flash".to_string(),
        input: result(101),
        previous_response_id: Some("resp_101".to_string()),
        ..Default::default()
    };

    let loaded = load_history(stores.history(), &turn_102, None)
        .await
        .expect("the chain loads");

    let ResponseInput::Items(items) = &loaded.input else {
        panic!("the loaded input is an item list");
    };
    let shapes = shape(items);
    assert_eq!(
        shapes.first().map(String::as_str),
        Some("function_call:call_2")
    );
    assert!(!shapes.iter().any(|s| s == "function_call_output:call_1"));
    assert_eq!(shapes.len(), 200);
    assert_eq!(
        shapes.last().map(String::as_str),
        Some("function_call_output:call_101")
    );
    let chat = conversions::responses_to_chat(&loaded)
        .expect("the reloaded chain converts under the contract");
    assert!(matches!(
        chat.messages.last(),
        Some(ChatMessage::Tool { tool_call_id, .. }) if tool_call_id == "call_101"
    ));
}

/// A client's own tool result with no call before it is not the loader's to drop; the contract
/// profile refuses it as the public API does.
#[tokio::test]
async fn a_clients_own_result_after_a_chain_keeps_its_refusal() {
    use openai_protocol::responses::StringOrContentParts;
    use serde_json::json;

    let stores = Stores::with_conversation().await;
    stores
        .store_turn(
            "resp_1",
            &ResponsesRequest {
                model: "deepseek-flash".to_string(),
                input: ResponseInput::Text("Start.".to_string()),
                ..Default::default()
            },
            json!([{
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "calc", "arguments": "{}", "status": "completed"
            }]),
        )
        .await;
    let turn_2 = ResponsesRequest {
        model: "deepseek-flash".to_string(),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::FunctionCallOutput {
            id: None,
            call_id: Some("call_unknown".to_string()),
            caller: None,
            name: None,
            namespace: None,
            output: StringOrContentParts::String("ok".to_string()),
            status: None,
        }]),
        previous_response_id: Some("resp_1".to_string()),
        ..Default::default()
    };

    let loaded = load_history(stores.history(), &turn_2, None)
        .await
        .expect("the chain loads");

    let ResponseInput::Items(items) = &loaded.input else {
        panic!("the loaded input is an item list");
    };
    let shapes = shape(items);
    assert_eq!(
        shapes.last().map(String::as_str),
        Some("function_call_output:call_unknown"),
        "{shapes:?}"
    );
    let refused = conversions::responses_to_chat(&loaded)
        .expect_err("a result no call before it issued is a malformed history")
        .to_string();
    assert!(refused.contains("call_unknown"), "{refused}");
}

#[tokio::test]
async fn a_stored_result_whose_call_sits_behind_a_reference_keeps_its_call() {
    use openai_protocol::responses::StringOrContentParts;
    use serde_json::json;

    let stores = Stores::with_conversation().await;
    stores
        .store_turn(
            "resp_1",
            &ResponsesRequest {
                model: "deepseek-flash".to_string(),
                input: ResponseInput::Text("Start.".to_string()),
                ..Default::default()
            },
            json!([{
                "type": "function_call", "id": "fc_1", "call_id": "call_1",
                "name": "calc", "arguments": "{}", "status": "completed"
            }]),
        )
        .await;
    let reference: ResponseInputOutputItem =
        serde_json::from_value(json!({"type": "item_reference", "id": "fc_1"}))
            .expect("an item reference");
    stores
        .store_turn(
            "resp_2",
            &ResponsesRequest {
                model: "deepseek-flash".to_string(),
                input: ResponseInput::Items(vec![
                    reference,
                    ResponseInputOutputItem::FunctionCallOutput {
                        id: None,
                        call_id: Some("call_1".to_string()),
                        caller: None,
                        name: None,
                        namespace: None,
                        output: StringOrContentParts::String("42".to_string()),
                        status: None,
                    },
                ]),
                ..Default::default()
            },
            json!([{
                "type": "message", "id": "msg_2", "role": "assistant",
                "content": [{"type": "output_text", "text": "42 it is.", "annotations": []}]
            }]),
        )
        .await;
    let turn_3 = ResponsesRequest {
        model: "deepseek-flash".to_string(),
        input: ResponseInput::Text("Thanks.".to_string()),
        previous_response_id: Some("resp_2".to_string()),
        ..Default::default()
    };

    let loaded = load_history(stores.history(), &turn_3, None)
        .await
        .expect("the chain loads");

    let ResponseInput::Items(items) = &loaded.input else {
        panic!("the loaded input is an item list");
    };
    assert_eq!(
        shape(items),
        [
            "function_call:call_1",
            "function_call_output:call_1",
            "message:assistant",
            "message:user"
        ]
    );
    let chat =
        conversions::responses_to_chat(&loaded).expect("the pair converts under the contract");
    assert!(chat.messages.iter().any(|message| matches!(
        message,
        ChatMessage::Tool { tool_call_id, .. } if tool_call_id == "call_1"
    )));
}

#[tokio::test]
async fn build_next_request_closes_the_current_generation_before_later_calls() {
    use std::collections::HashSet;

    use openai_protocol::responses::ResponseOutputItem;
    use smg_mcp::{McpConfig, McpOrchestrator, McpServerBinding, McpToolSession};

    let loaded = one_message_request();
    let mut state = ToolLoopState::default();
    state.keep_turn_thought(Some("stale"), || Some("reasoning_content"));
    state.finish_turn(Vec::new());
    state.record_call(
        loaded.tools.as_deref(),
        "call_1".to_string(),
        "search".to_string(),
        "{}".to_string(),
        "r1".to_string(),
        ResponseOutputItem::McpCall {
            id: "mcp_1".to_string(),
            status: "completed".to_string(),
            approval_request_id: None,
            arguments: "{}".to_string(),
            error: None,
            name: "search".to_string(),
            output: "r1".to_string(),
            server_label: "wiki".to_string(),
        },
    );
    assert_eq!(
        shape(&state.calls_to_carry),
        ["function_call:call_1+output"]
    );

    let next = build_next_request(&mut state, loaded);
    state.record_call(
        next.tools.as_deref(),
        "call_2".to_string(),
        "search".to_string(),
        "{}".to_string(),
        "r2".to_string(),
        ResponseOutputItem::McpCall {
            id: "mcp_2".to_string(),
            status: "completed".to_string(),
            approval_request_id: None,
            arguments: "{}".to_string(),
            error: None,
            name: "search".to_string(),
            output: "r2".to_string(),
            server_label: "wiki".to_string(),
        },
    );

    let orchestrator = McpOrchestrator::new(McpConfig::default())
        .await
        .expect("mcp orchestrator");
    let session = McpToolSession::new(
        &orchestrator,
        vec![McpServerBinding {
            label: "wiki".to_string(),
            server_key: "wiki".to_string(),
            allowed_tools: None,
            list_error: None,
            pool_key: None,
        }],
        "req_1",
    );
    let mut final_output = vec![ResponseOutputItem::new_function_tool_call(
        "fc_c".to_string(),
        "call_c".to_string(),
        "user_tool".to_string(),
        "{}".to_string(),
        None,
        "completed".to_string(),
    )];
    state.finalize_output(&session, &mut final_output, &HashSet::new());

    let ids: Vec<&str> = final_output
        .iter()
        .map(|item| match item {
            ResponseOutputItem::McpListTools { .. } => "list",
            ResponseOutputItem::McpCall { id, .. } => id.as_str(),
            ResponseOutputItem::FunctionToolCall { call_id, .. } => call_id.as_str(),
            other => panic!("unexpected output item: {other:?}"),
        })
        .collect();
    assert_eq!(ids, ["list", "mcp_1", "call_c", "mcp_2"]);
}
