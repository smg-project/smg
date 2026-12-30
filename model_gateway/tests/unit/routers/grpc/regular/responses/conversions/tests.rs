use llm_tokenizer::{TiktokenModel, TiktokenTokenizer};
use openai_protocol::{
    chat::ChatCompletionMessage,
    common::{StreamOptions, StringOrArray},
    profile::ProviderProfile,
    responses::ReasoningEffort,
};

use super::*;
use crate::{
    observability::logging::test_support::traced_lines_assert,
    routers::grpc::{
        common::responses::utils::{
            assert_responses_api_usage, namespace_test_request, responses_api_test_usage,
        },
        utils::process_chat_messages,
    },
};

mod invalid_tool_index;
mod logprobs;

fn profile_of(req: &ResponsesRequest) -> ResponsesProfile {
    ResponsesProfile {
        provider: ProviderProfile::for_model(&req.model),
        prompt_effort: None,
    }
}

fn responses_to_chat(req: &ResponsesRequest) -> Result<ChatCompletionRequest, ConversionError> {
    super::responses_to_chat(req, profile_of(req))
}

fn identity_indices(req: &ResponsesRequest) -> Vec<Option<usize>> {
    match &req.input {
        ResponseInput::Items(items) => (0..items.len()).map(Some).collect(),
        ResponseInput::Text(_) => Vec::new(),
    }
}

fn responses_to_chat_with_tools(
    req: &ResponsesRequest,
    mcp_chat_tools: Option<&[Tool]>,
) -> Result<ChatCompletionRequest, ConversionError> {
    let indices = identity_indices(req);
    responses_to_chat_with_tools_mapped(req, mcp_chat_tools, &indices, profile_of(req))
        .map(|(request, _)| request)
}

fn responses_to_chat_in_tool_loop(
    req: &ResponsesRequest,
    mcp_chat_tools: &[Tool],
    folded: &mut FoldedInput,
) -> Result<ChatCompletionRequest, ConversionError> {
    let indices = identity_indices(req);
    responses_to_chat_in_tool_loop_mapped(req, mcp_chat_tools, folded, &indices, profile_of(req))
        .map(|(request, _)| request)
}

#[test]
fn chat_to_responses_serializes_responses_api_usage() {
    let chat_response = ChatCompletionResponse::builder("chatcmpl_test", "test-model")
        .choices(vec![ChatChoice {
            index: 0,
            message: ChatCompletionMessage {
                role: "assistant".to_string(),
                content: Some("done".to_string()),
                refusal: None,
                annotations: Vec::new(),
                tool_calls: None,
                reasoning_content: None,
            },
            logprobs: None,
            finish_reason: Some("stop".to_string()),
            matched_stop: None,
            hidden_states: None,
        }])
        .usage(responses_api_test_usage())
        .build();

    let response = chat_to_responses(
        &chat_response,
        &ResponsesRequest::default(),
        None,
        Some("resp_test".to_string()),
    )
    .expect("chat response should convert");
    let wire = serde_json::to_value(response).expect("response should serialize");
    assert_responses_api_usage(&wire);
}

#[test]
fn chat_to_responses_carries_the_always_present_fields() {
    let chat_response = ChatCompletionResponse::builder("chatcmpl_plain", "test-model")
        .choices(vec![ChatChoice {
            index: 0,
            message: ChatCompletionMessage {
                role: "assistant".to_string(),
                content: Some("done".to_string()),
                refusal: None,
                annotations: Vec::new(),
                tool_calls: None,
                reasoning_content: None,
            },
            logprobs: None,
            finish_reason: Some("stop".to_string()),
            matched_stop: None,
            hidden_states: None,
        }])
        .usage(Usage::from_counts(5, 3))
        .build();

    let response = chat_to_responses(
        &chat_response,
        &ResponsesRequest::default(),
        None,
        Some("resp_plain".to_string()),
    )
    .expect("chat response should convert");
    let wire = serde_json::to_value(response).expect("response should serialize");
    let body = wire.as_object().expect("object");

    for key in [
        "error",
        "instructions",
        "incomplete_details",
        "previous_response_id",
        "user",
        "safety_identifier",
        "prompt_cache_key",
        "prompt_cache_retention",
        "max_tool_calls",
    ] {
        assert_eq!(
            body.get(key),
            Some(&serde_json::Value::Null),
            "{key} must be present and null"
        );
    }
    assert_eq!(body["top_p"], serde_json::json!(1.0));
    assert_eq!(body["truncation"], "disabled");
    assert_eq!(body["service_tier"], "default");
    assert_eq!(body["top_logprobs"], 0);
    assert_eq!(body["background"], false);
    assert_eq!(body["frequency_penalty"], serde_json::json!(0.0));
    assert_eq!(body["presence_penalty"], serde_json::json!(0.0));
    assert_eq!(
        body["reasoning"],
        serde_json::json!({"effort": null, "summary": null})
    );
    assert_eq!(
        body["text"],
        serde_json::json!({"format": {"type": "text"}, "verbosity": "medium"})
    );
    assert!(
        body["completed_at"].is_i64(),
        "completed responses are stamped"
    );
    assert_eq!(
        body["usage"]["input_tokens_details"],
        serde_json::json!({"cached_tokens": 0})
    );
    assert_eq!(
        body["usage"]["output_tokens_details"],
        serde_json::json!({"reasoning_tokens": 0})
    );
}

#[test]
fn a_reasoning_turn_leads_the_output_and_carries_its_encrypted_copy_only_when_asked() {
    let chat: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
        "id":"chat_test","object":"chat.completion","created":0,"model":"test-model",
        "choices":[{"index":0,"message":{"role":"assistant","content":"done",
            "reasoning_content":"because"},"finish_reason":"stop"}]
    }))
    .unwrap();

    let plain = serde_json::to_value(
        chat_to_responses(&chat, &ResponsesRequest::default(), None, None).unwrap(),
    )
    .unwrap();
    assert_eq!(plain["output"][0]["type"], "reasoning");
    assert!(
        plain["output"][0]["id"]
            .as_str()
            .is_some_and(|id| id.starts_with("rs_")),
        "{plain}"
    );
    assert_eq!(plain["output"][0]["content"][0]["text"], "because");
    assert!(
        plain["output"][0]["encrypted_content"].is_null(),
        "the encrypted copy comes only when asked for"
    );
    assert_eq!(plain["output"][1]["type"], "message");
    assert_eq!(plain["output"][1]["content"][0]["text"], "done");

    let asking = ResponsesRequest {
        include: Some(vec![IncludeField::ReasoningEncryptedContent]),
        ..Default::default()
    };
    let encrypted = serde_json::to_value(
        chat_to_responses(&chat, &asking, asking.tools.as_deref(), None).unwrap(),
    )
    .unwrap();
    assert_eq!(encrypted["output"][0]["content"][0]["text"], "because");
    assert!(
        encrypted["output"][0]["encrypted_content"].is_string(),
        "the request asked for the encrypted copy"
    );
}

fn items_request(model: &str, input: serde_json::Value) -> ResponsesRequest {
    serde_json::from_value(serde_json::json!({"model": model, "input": input}))
        .expect("a responses request")
}

fn refused_under_deepseek(input: serde_json::Value) -> String {
    responses_to_chat(&items_request("deepseek-flash", input))
        .expect_err("a tool result without its call is a malformed history")
        .to_string()
}

fn issued_call_ids(chat: &ChatCompletionRequest, index: usize) -> Vec<&str> {
    match &chat.messages[index] {
        ChatMessage::Assistant {
            tool_calls: Some(calls),
            ..
        } => calls.iter().map(|call| call.id.as_str()).collect(),
        other => panic!("expected an assistant turn with calls, got {other:?}"),
    }
}

fn answered_call_id(chat: &ChatCompletionRequest, index: usize) -> &str {
    match &chat.messages[index] {
        ChatMessage::Tool { tool_call_id, .. } => tool_call_id,
        other => panic!("expected a tool message, got {other:?}"),
    }
}

#[test]
fn a_tool_result_under_an_unknown_call_id_does_not_convert_under_the_deepseek_contract() {
    let with_call = |call_id: &str| {
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Add 17 and 25."},
            {"type": "function_call", "call_id": "call_1", "name": "add_integers",
             "arguments": "{\"a\":17,\"b\":25}"},
            {"type": "function_call_output", "call_id": call_id, "output": "42"}
        ])
    };
    assert_eq!(
        refused_under_deepseek(with_call("call_doesnotexist")),
        "No tool call found for function call output with call_id 'call_doesnotexist'"
    );
    assert!(responses_to_chat(&items_request("deepseek-flash", with_call("call_1"))).is_ok());
    assert!(responses_to_chat(&items_request(
        "local-model",
        with_call("call_doesnotexist")
    ))
    .is_ok());
}

/// DeepSeek refuses a function output without a pending call; the loader drops a stored result
/// whose call the reload lost, so an orphan result here is the client's.
#[test]
fn an_orphan_tool_result_does_not_convert_under_the_deepseek_contract() {
    let after_user = serde_json::json!([
        {"type": "message", "role": "user", "content": "Add 17 and 25."},
        {"type": "function_call_output", "call_id": "call_a", "output": "42"}
    ]);
    let alone = serde_json::json!([
        {"type": "function_call_output", "call_id": "call_a", "output": "42"}
    ]);
    for input in [after_user, alone] {
        assert_eq!(
            refused_under_deepseek(input.clone()),
            "No tool call found for function call output with call_id 'call_a'"
        );
        assert!(responses_to_chat(&items_request("local-model", input)).is_ok());
    }
}

#[test]
fn a_tool_result_ahead_of_its_call_does_not_convert_under_the_deepseek_contract() {
    let before_its_call = serde_json::json!([
        {"type": "function_call_output", "call_id": "call_a", "output": "42"},
        {"type": "function_call", "call_id": "call_a", "name": "add_integers",
         "arguments": "{\"a\":17,\"b\":25}"}
    ]);
    let before_a_later_call = serde_json::json!([
        {"type": "function_call_output", "call_id": "call_a", "output": "42"},
        {"type": "function_call", "call_id": "call_m", "name": "lookup", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_m", "output": "ok"}
    ]);
    for input in [before_its_call, before_a_later_call] {
        assert_eq!(
            refused_under_deepseek(input),
            "No tool call found for function call output with call_id 'call_a'"
        );
    }
}

#[test]
fn a_matching_call_and_result_convert_under_the_deepseek_contract() {
    let chat = responses_to_chat(&items_request(
        "deepseek-flash",
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Add 17 and 25."},
            {"type": "function_call", "call_id": "call_a", "name": "add_integers",
             "arguments": "{\"a\":17,\"b\":25}"},
            {"type": "function_call_output", "call_id": "call_a", "output": "42"}
        ]),
    ))
    .expect("a paired result converts");
    assert_eq!(chat.messages.len(), 3);
    assert_eq!(issued_call_ids(&chat, 1), ["call_a"]);
    assert_eq!(answered_call_id(&chat, 2), "call_a");
}

#[test]
fn a_custom_tool_output_with_media_converts_with_its_text_parts_alone() {
    for model in ["acme/gpt-oss-test", "local-model"] {
        let chat = responses_to_chat(&items_request(
            model,
            serde_json::json!([
                {"type": "message", "role": "user", "content": "Read the page."},
                {"type": "custom_tool_call", "call_id": "call_a", "name": "reader",
                 "input": "page 1"},
                {"type": "custom_tool_call_output", "call_id": "call_a", "output": [
                    {"type": "input_text", "text": "first"},
                    {"type": "input_image", "image_url": "https://example.com/page.png"},
                    {"type": "input_file", "file_id": "file_1"},
                    {"type": "input_text", "text": "second"}
                ]}
            ]),
        ))
        .expect("a custom tool output with media converts");
        assert_eq!(answered_call_id(&chat, 2), "call_a", "{model}");
        match &chat.messages[2] {
            ChatMessage::Tool { content, .. } => assert_eq!(
                serde_json::to_value(content).expect("a tool message's content"),
                serde_json::json!("first\nsecond"),
                "{model}"
            ),
            other => panic!("expected a tool message, got {other:?}"),
        }
    }
}

#[test]
fn a_result_for_one_of_two_calls_converts_under_the_deepseek_contract() {
    let two_calls = |call_id: &str| {
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Add 17 and 25, then 3 and 4."},
            {"type": "function_call", "call_id": "call_a", "name": "add_integers",
             "arguments": "{\"a\":17,\"b\":25}"},
            {"type": "function_call", "call_id": "call_b", "name": "add_integers",
             "arguments": "{\"a\":3,\"b\":4}"},
            {"type": "function_call_output", "call_id": call_id, "output": "7"}
        ])
    };
    let chat = responses_to_chat(&items_request("deepseek-flash", two_calls("call_b")))
        .expect("a result for one of the turn's calls converts");
    assert_eq!(chat.messages.len(), 3);
    assert_eq!(issued_call_ids(&chat, 1), ["call_a", "call_b"]);
    assert_eq!(answered_call_id(&chat, 2), "call_b");
    assert_eq!(
        refused_under_deepseek(two_calls("call_c")),
        "No tool call found for function call output with call_id 'call_c'"
    );
}

#[test]
fn a_streamed_mixed_client_and_mcp_turn_replays_as_one_assistant_generation() {
    let history = |result_call_id: &str| {
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Check weather and search."},
            {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "wiki", "tools": []},
            {"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "user_tool",
             "arguments": "{\"city\":\"Paris\"}"},
            {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
             "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"},
            {"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
             "arguments": "{\"q\":\"second\"}", "output": "res_b", "status": "completed"},
            {"type": "function_call_output", "call_id": result_call_id, "output": "sunny"}
        ])
    };
    for model in ["deepseek-flash", "gpt-4o"] {
        let req = items_request(model, history("call_c"));
        for chat in [
            responses_to_chat(&req).expect("mixed streamed replay converts"),
            responses_to_chat_in_tool_loop(&req, &[], &mut FoldedInput::default())
                .expect("mixed streamed replay converts in tool loop"),
        ] {
            assert_eq!(chat.messages.len(), 5, "{model}: {:?}", chat.messages);
            assert_eq!(issued_call_ids(&chat, 1), ["call_c", "mcp_a", "mcp_b"]);
            assert_eq!(answered_call_id(&chat, 2), "call_c");
            assert_eq!(answered_call_id(&chat, 3), "mcp_a");
            assert_eq!(answered_call_id(&chat, 4), "mcp_b");
        }
        for bad_call_id in ["call_unknown", "mcp_a", "mcp_b"] {
            let bad_req = items_request(model, history(bad_call_id));
            let expected =
                format!("No tool call found for function call output with call_id '{bad_call_id}'");
            for err in [
                responses_to_chat(&bad_req)
                    .expect_err("unknown or duplicate result id after mixed turn must be rejected")
                    .to_string(),
                responses_to_chat_in_tool_loop(&bad_req, &[], &mut FoldedInput::default())
                    .expect_err(
                        "unknown or duplicate result id after mixed turn must be rejected in tool loop",
                    )
                    .to_string(),
            ] {
                assert_eq!(err, expected, "{model} ({bad_call_id})");
            }
        }
    }
}

#[test]
fn assistant_text_between_client_call_and_mcp_calls_keeps_turn_open() {
    let text_after_client_call = |assistant_msg: serde_json::Value, result_call_id: &str| {
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Check weather and search."},
            {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "wiki", "tools": []},
            {"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "user_tool",
             "arguments": "{\"city\":\"Paris\"}"},
            assistant_msg,
            {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
             "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"},
            {"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
             "arguments": "{\"q\":\"second\"}", "output": "res_b", "status": "completed"},
            {"type": "function_call_output", "call_id": result_call_id, "output": "sunny"}
        ])
    };
    let structured_assistant_msg = serde_json::json!({
        "type": "message", "id": "msg_1", "role": "assistant",
        "content": [{"type": "output_text", "text": "Checking.", "annotations": []}]
    });
    let simple_assistant_msg = serde_json::json!({
        "role": "assistant", "content": "Checking."
    });
    let user_closes_open_client_call = serde_json::json!([
        {"type": "message", "role": "user", "content": "Check weather."},
        {"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "user_tool",
         "arguments": "{\"city\":\"Paris\"}"},
        {"type": "message", "role": "user", "content": "Search instead."},
        {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"},
        {"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"second\"}", "output": "res_b", "status": "completed"}
    ]);
    let developer_closes_open_client_call = |with_stale_output: bool| {
        let mut items = vec![
            serde_json::json!({"type": "message", "role": "user", "content": "Check weather."}),
            serde_json::json!({"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "user_tool",
             "arguments": "{\"city\":\"Paris\"}"}),
            serde_json::json!({"type": "message", "id": "msg_dev", "role": "developer",
             "content": [{"type": "input_text", "text": "Answer in French."}]}),
            serde_json::json!({"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
             "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"}),
            serde_json::json!({"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
             "arguments": "{\"q\":\"second\"}", "output": "res_b", "status": "completed"}),
        ];
        if with_stale_output {
            items.push(serde_json::json!(
                {"type": "function_call_output", "call_id": "call_c", "output": "sunny"}
            ));
        }
        serde_json::Value::Array(items)
    };
    let simple_developer_closes_open_client_call = serde_json::json!([
        {"type": "message", "role": "user", "content": "Check weather."},
        {"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "user_tool",
         "arguments": "{\"city\":\"Paris\"}"},
        {"role": "developer", "content": "Answer in French."},
        {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"},
        {"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"second\"}", "output": "res_b", "status": "completed"},
        {"type": "function_call_output", "call_id": "call_c", "output": "sunny"}
    ]);
    let assistant_after_deferred_mcp = serde_json::json!([
        {"type": "message", "role": "user", "content": "Check weather."},
        {"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "user_tool",
         "arguments": "{}"},
        {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
         "arguments": "{}", "output": "r1", "status": "completed"},
        {"type": "message", "id": "msg_2", "role": "assistant",
         "content": [{"type": "output_text", "text": "Later.", "annotations": []}]},
        {"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
         "arguments": "{}", "output": "r2", "status": "completed"},
        {"type": "mcp_call", "id": "mcp_d", "name": "search", "server_label": "wiki",
         "arguments": "{}", "output": "r3", "status": "completed"}
    ]);
    for model in ["deepseek-flash", "gpt-4o"] {
        for (assistant_msg, expect_structured) in [
            (structured_assistant_msg.clone(), true),
            (simple_assistant_msg.clone(), false),
        ] {
            let req = items_request(
                model,
                text_after_client_call(assistant_msg.clone(), "call_c"),
            );
            assert!(matches!(
                &req.input,
                ResponseInput::Items(items)
                    if expect_structured
                        && matches!(&items[3], ResponseInputOutputItem::Message { role, .. } if role == "assistant")
                        || !expect_structured
                            && matches!(&items[3], ResponseInputOutputItem::SimpleInputMessage { role, .. } if role == "assistant")
            ));
            for chat in [
                responses_to_chat(&req).expect("[C, msg, A, B, out(C)] converts"),
                responses_to_chat_in_tool_loop(&req, &[], &mut FoldedInput::default())
                    .expect("[C, msg, A, B, out(C)] converts in tool loop"),
            ] {
                assert_eq!(chat.messages.len(), 5, "{model}: {:?}", chat.messages);
                assert!(matches!(
                    &chat.messages[1],
                    ChatMessage::Assistant {
                        content: Some(MessageContent::Text(text)),
                        ..
                    } if text == "Checking."
                ));
                assert_eq!(issued_call_ids(&chat, 1), ["call_c", "mcp_a", "mcp_b"]);
                assert_eq!(answered_call_id(&chat, 2), "call_c");
                assert_eq!(answered_call_id(&chat, 3), "mcp_a");
                assert_eq!(answered_call_id(&chat, 4), "mcp_b");
            }
            for dup_call_id in ["mcp_a", "mcp_b"] {
                let dup_req = items_request(
                    model,
                    text_after_client_call(assistant_msg.clone(), dup_call_id),
                );
                let expected = format!(
                    "No tool call found for function call output with call_id '{dup_call_id}'"
                );
                for err in [
                    responses_to_chat(&dup_req)
                        .expect_err("duplicate MCP output after [C, msg, A, B] must be rejected")
                        .to_string(),
                    responses_to_chat_in_tool_loop(&dup_req, &[], &mut FoldedInput::default())
                        .expect_err(
                            "duplicate MCP output after [C, msg, A, B] must be rejected in tool loop",
                        )
                        .to_string(),
                ] {
                    assert_eq!(err, expected, "{model} ({dup_call_id})");
                }
            }
        }

        let after_user =
            responses_to_chat(&items_request(model, user_closes_open_client_call.clone()))
                .expect("user message closes open client call");
        assert_eq!(
            after_user.messages.len(),
            7,
            "{model}: {:?}",
            after_user.messages
        );
        assert_eq!(issued_call_ids(&after_user, 1), ["call_c"]);
        assert_eq!(issued_call_ids(&after_user, 3), ["mcp_a"]);
        assert_eq!(answered_call_id(&after_user, 4), "mcp_a");
        assert_eq!(issued_call_ids(&after_user, 5), ["mcp_b"]);
        assert_eq!(answered_call_id(&after_user, 6), "mcp_b");

        let structured_dev_req = items_request(model, developer_closes_open_client_call(false));
        assert!(matches!(
            &structured_dev_req.input,
            ResponseInput::Items(items)
                if matches!(&items[2], ResponseInputOutputItem::Message { role, .. } if role == "developer")
        ));
        let after_developer = responses_to_chat(&structured_dev_req)
            .expect("developer message closes open client call");
        assert_eq!(
            after_developer.messages.len(),
            6,
            "{model}: {:?}",
            after_developer.messages
        );
        assert_eq!(issued_call_ids(&after_developer, 2), ["call_c", "mcp_a"]);
        assert_eq!(answered_call_id(&after_developer, 3), "mcp_a");
        assert_eq!(issued_call_ids(&after_developer, 4), ["mcp_b"]);
        assert_eq!(answered_call_id(&after_developer, 5), "mcp_b");

        let structured_dev_with_output =
            items_request(model, developer_closes_open_client_call(true));
        let simple_dev_with_output =
            items_request(model, simple_developer_closes_open_client_call.clone());
        assert!(matches!(
            &structured_dev_with_output.input,
            ResponseInput::Items(items)
                if matches!(&items[2], ResponseInputOutputItem::Message { role, .. } if role == "developer")
        ));
        assert!(matches!(
            &simple_dev_with_output.input,
            ResponseInput::Items(items)
                if matches!(&items[2], ResponseInputOutputItem::SimpleInputMessage { role, .. } if role == "developer")
        ));
        for dev_with_stale_output in [structured_dev_with_output, simple_dev_with_output] {
            let err = responses_to_chat(&dev_with_stale_output)
                .expect_err("client output after developer-split MCP turn must be rejected")
                .to_string();
            assert_eq!(
                err, "No tool call found for function call output with call_id 'call_c'",
                "{model}"
            );
        }

        let after_deferred =
            responses_to_chat(&items_request(model, assistant_after_deferred_mcp.clone()))
                .expect("assistant message after deferred MCP flushes and closes turn");
        assert_eq!(
            after_deferred.messages.len(),
            7,
            "{model}: {:?}",
            after_deferred.messages
        );
        assert_eq!(issued_call_ids(&after_deferred, 1), ["call_c", "mcp_a"]);
        assert_eq!(answered_call_id(&after_deferred, 2), "mcp_a");
        assert!(matches!(
            &after_deferred.messages[3],
            ChatMessage::Assistant {
                content: Some(MessageContent::Text(text)),
                ..
            } if text == "Later."
        ));
        assert_eq!(issued_call_ids(&after_deferred, 3), ["mcp_b"]);
        assert_eq!(answered_call_id(&after_deferred, 4), "mcp_b");
        assert_eq!(issued_call_ids(&after_deferred, 5), ["mcp_d"]);
        assert_eq!(answered_call_id(&after_deferred, 6), "mcp_d");
    }
}

#[test]
fn reasoning_between_client_call_and_mcp_calls_keeps_turn_open() {
    let reasoning_after_client_call = |result_call_id: &str| {
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Check weather and search."},
            {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "wiki", "tools": []},
            {"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "user_tool",
             "arguments": "{\"city\":\"Paris\"}"},
            {"type": "reasoning", "id": "rs_1", "summary": [],
             "content": [{"type": "reasoning_text", "text": "Thinking."}]},
            {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
             "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"},
            {"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
             "arguments": "{\"q\":\"second\"}", "output": "res_b", "status": "completed"},
            {"type": "function_call_output", "call_id": result_call_id, "output": "sunny"}
        ])
    };
    for model in ["deepseek-flash", "gpt-4o"] {
        let req = items_request(model, reasoning_after_client_call("call_c"));
        for chat in [
            responses_to_chat(&req).expect("[C, reasoning, A, B, out(C)] converts"),
            responses_to_chat_in_tool_loop(&req, &[], &mut FoldedInput::default())
                .expect("[C, reasoning, A, B, out(C)] converts in tool loop"),
        ] {
            assert_eq!(chat.messages.len(), 5, "{model}: {:?}", chat.messages);
            assert!(matches!(
                &chat.messages[1],
                ChatMessage::Assistant {
                    reasoning: AssistantReasoning {
                        text: Some(text),
                    },
                    ..
                } if text == "Thinking."
            ));
            assert_eq!(issued_call_ids(&chat, 1), ["call_c", "mcp_a", "mcp_b"]);
            assert_eq!(answered_call_id(&chat, 2), "call_c");
            assert_eq!(answered_call_id(&chat, 3), "mcp_a");
            assert_eq!(answered_call_id(&chat, 4), "mcp_b");
        }
        let dup_req = items_request(model, reasoning_after_client_call("mcp_a"));
        for err in [
            responses_to_chat(&dup_req)
                .expect_err("duplicate MCP output after [C, reasoning, A, B] must be rejected")
                .to_string(),
            responses_to_chat_in_tool_loop(&dup_req, &[], &mut FoldedInput::default())
                .expect_err(
                    "duplicate MCP output after [C, reasoning, A, B] must be rejected in tool loop",
                )
                .to_string(),
        ] {
            assert_eq!(
                err, "No tool call found for function call output with call_id 'mcp_a'",
                "{model}"
            );
        }
    }
}

#[test]
fn multi_iteration_mcp_calls_and_preceding_handoffs_stay_separate_turns() {
    let pure_mcp_loop = serde_json::json!([
        {"type": "message", "role": "user", "content": "Search then fetch."},
        {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "wiki", "tools": []},
        {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"},
        {"type": "mcp_call", "id": "mcp_b", "name": "fetch", "server_label": "wiki",
         "arguments": "{\"id\":\"1\"}", "output": "res_b", "status": "completed"},
        {"type": "message", "id": "msg_1", "role": "assistant",
         "content": [{"type": "output_text", "text": "Done.", "annotations": []}]}
    ]);
    let iter1_mcp_iter2_client = |output_call_id: Option<&str>| {
        let mut items = vec![
            serde_json::json!({"type": "message", "role": "user", "content": "Search then ask."}),
            serde_json::json!({"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "wiki", "tools": []}),
            serde_json::json!({"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
             "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"}),
            serde_json::json!({"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "user_tool",
             "arguments": "{\"city\":\"Paris\"}"}),
        ];
        if let Some(call_id) = output_call_id {
            items.push(serde_json::json!(
                {"type": "function_call_output", "call_id": call_id, "output": "sunny"}
            ));
        }
        serde_json::Value::Array(items)
    };
    let non_streamed_abc = serde_json::json!([
        {"type": "message", "role": "user", "content": "Check weather and search."},
        {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "wiki", "tools": []},
        {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"},
        {"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"second\"}", "output": "res_b", "status": "completed"},
        {"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "user_tool",
         "arguments": "{\"city\":\"Paris\"}"},
        {"type": "function_call_output", "call_id": "call_c", "output": "sunny"}
    ]);

    for model in ["deepseek-flash", "gpt-4o"] {
        let pure = responses_to_chat(&items_request(model, pure_mcp_loop.clone()))
            .expect("multi-iteration pure MCP loop converts");
        assert_eq!(pure.messages.len(), 6, "{model}: {:?}", pure.messages);
        assert_eq!(issued_call_ids(&pure, 1), ["mcp_a"]);
        assert_eq!(answered_call_id(&pure, 2), "mcp_a");
        assert_eq!(issued_call_ids(&pure, 3), ["mcp_b"]);
        assert_eq!(answered_call_id(&pure, 4), "mcp_b");
        assert!(matches!(
            &pure.messages[5],
            ChatMessage::Assistant {
                content: Some(MessageContent::Text(text)),
                tool_calls: None,
                ..
            } if text == "Done."
        ));

        let handoff_open = responses_to_chat(&items_request(model, iter1_mcp_iter2_client(None)))
            .expect("iter-1 MCP + iter-2 client handoff converts");
        assert_eq!(
            handoff_open.messages.len(),
            4,
            "{model}: {:?}",
            handoff_open.messages
        );
        assert_eq!(issued_call_ids(&handoff_open, 1), ["mcp_a"]);
        assert_eq!(answered_call_id(&handoff_open, 2), "mcp_a");
        assert_eq!(issued_call_ids(&handoff_open, 3), ["call_c"]);

        let handoff_answered = responses_to_chat(&items_request(
            model,
            iter1_mcp_iter2_client(Some("call_c")),
        ))
        .expect("answered iter-1 MCP + iter-2 client handoff converts");
        assert_eq!(
            handoff_answered.messages.len(),
            5,
            "{model}: {:?}",
            handoff_answered.messages
        );
        assert_eq!(issued_call_ids(&handoff_answered, 1), ["mcp_a"]);
        assert_eq!(answered_call_id(&handoff_answered, 2), "mcp_a");
        assert_eq!(issued_call_ids(&handoff_answered, 3), ["call_c"]);
        assert_eq!(answered_call_id(&handoff_answered, 4), "call_c");

        let duplicate_mcp = responses_to_chat(&items_request(
            model,
            iter1_mcp_iter2_client(Some("mcp_a")),
        ))
        .expect_err(
            "explicit output for already-completed MCP call before client call must be rejected",
        )
        .to_string();
        assert_eq!(
            duplicate_mcp, "No tool call found for function call output with call_id 'mcp_a'",
            "{model}"
        );

        let req = items_request(model, non_streamed_abc.clone());
        for chat in [
            responses_to_chat(&req).expect("non-streamed mixed replay converts"),
            responses_to_chat_in_tool_loop(&req, &[], &mut FoldedInput::default())
                .expect("non-streamed mixed replay converts in tool loop"),
        ] {
            assert_eq!(chat.messages.len(), 7, "{model}: {:?}", chat.messages);
            assert_eq!(issued_call_ids(&chat, 1), ["mcp_a"]);
            assert_eq!(answered_call_id(&chat, 2), "mcp_a");
            assert_eq!(issued_call_ids(&chat, 3), ["mcp_b"]);
            assert_eq!(answered_call_id(&chat, 4), "mcp_b");
            assert_eq!(issued_call_ids(&chat, 5), ["call_c"]);
            assert_eq!(answered_call_id(&chat, 6), "call_c");
        }
    }
}

#[test]
fn mcp_calls_after_an_open_client_call_join_only_that_generation() {
    let split_then_mixed = serde_json::json!([
        {"type": "message", "role": "user", "content": "Search, then ask and search again."},
        {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "wiki", "tools": []},
        {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"},
        {"type": "function_call", "id": "fc_c", "call_id": "call_c", "name": "user_tool",
         "arguments": "{\"city\":\"Paris\"}"},
        {"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"second\"}", "output": "res_b", "status": "completed"},
        {"type": "function_call_output", "call_id": "call_c", "output": "sunny"}
    ]);
    let custom_then_mcp = serde_json::json!([
        {"type": "message", "role": "user", "content": "Run custom and search."},
        {"type": "custom_tool_call", "id": "ct_c", "call_id": "call_c", "name": "editor",
         "input": "patch"},
        {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"first\"}", "output": "res_a", "status": "completed"},
        {"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
         "arguments": "{\"q\":\"second\"}", "output": "res_b", "status": "completed"},
        {"type": "custom_tool_call_output", "call_id": "call_c", "output": "applied"}
    ]);
    for model in ["deepseek-flash", "gpt-4o"] {
        let chat = responses_to_chat(&items_request(model, split_then_mixed.clone()))
            .expect("[A, C, B, out(C)] converts");
        assert_eq!(chat.messages.len(), 6, "{model}: {:?}", chat.messages);
        assert_eq!(issued_call_ids(&chat, 1), ["mcp_a"]);
        assert_eq!(answered_call_id(&chat, 2), "mcp_a");
        assert_eq!(issued_call_ids(&chat, 3), ["call_c", "mcp_b"]);
        assert_eq!(answered_call_id(&chat, 4), "call_c");
        assert_eq!(answered_call_id(&chat, 5), "mcp_b");

        let custom = responses_to_chat(&items_request(model, custom_then_mcp.clone()))
            .expect("custom + MCP mixed turn converts");
        assert_eq!(custom.messages.len(), 5, "{model}: {:?}", custom.messages);
        assert_eq!(issued_call_ids(&custom, 1), ["call_c", "mcp_a", "mcp_b"]);
        assert_eq!(answered_call_id(&custom, 2), "call_c");
        assert_eq!(answered_call_id(&custom, 3), "mcp_a");
        assert_eq!(answered_call_id(&custom, 4), "mcp_b");
    }
}

fn describe_turn_messages(messages: &[ChatMessage]) -> Vec<String> {
    messages[1..]
        .iter()
        .map(|message| match message {
            ChatMessage::Assistant { tool_calls, .. } => {
                let ids: Vec<_> = tool_calls.iter().flatten().map(|call| &*call.id).collect();
                format!("calls {}", ids.join(","))
            }
            ChatMessage::Tool { tool_call_id, .. } => tool_call_id.clone(),
            _ => "other".to_string(),
        })
        .collect()
}

fn tool_id_and_text(messages: &[ChatMessage]) -> Vec<(&str, &str)> {
    messages
        .iter()
        .filter_map(|message| match message {
            ChatMessage::Tool {
                tool_call_id,
                content: MessageContent::Text(text),
            } => Some((tool_call_id.as_str(), text.as_str())),
            _ => None,
        })
        .collect()
}

#[test]
fn hosted_results_follow_the_client_outputs_of_their_turn_and_no_later_call() {
    let call = |id: &str| serde_json::json!({"type": "function_call", "call_id": id, "name": "user_tool", "arguments": "{}"});
    let output =
        |id: &str| serde_json::json!({"type": "function_call_output", "call_id": id, "output": id});
    let mcp = |id: &str| serde_json::json!({"type": "mcp_call", "id": id, "name": "search", "server_label": "wiki", "arguments": "{}", "output": id, "status": "completed"});
    let listed = serde_json::json!({"type": "mcp_list_tools", "id": "mcpl_2", "server_label": "wiki", "tools": []});
    let text = serde_json::json!({"type": "message", "id": "msg_2", "role": "assistant", "content": [{"type": "output_text", "text": "Next.", "annotations": []}]});
    let without_call_id =
        serde_json::json!({"type": "function_call_output", "name": "user_tool", "output": "stray"});
    let mixed = [
        serde_json::json!({"type": "message", "role": "user", "content": "Hi"}),
        call("c1"),
        call("c2"),
        mcp("a"),
    ];
    let answered = ["calls c1,c2,a", "c1", "c2", "a"];
    for (rest, later) in [
        (vec![output("c1"), listed.clone(), output("c2")], vec![]),
        (
            vec![output("c1"), output("c2"), listed, mcp("b"), mcp("d")],
            vec!["calls b", "b", "calls d", "d"],
        ),
        (
            vec![output("c1"), output("c2"), text, mcp("b"), mcp("d")],
            vec!["calls b", "b", "calls d", "d"],
        ),
        (
            vec![output("c1"), output("c2"), call("c3"), mcp("b")],
            vec!["calls c3,b", "b"],
        ),
        (
            vec![output("c1"), output("c2"), without_call_id],
            vec!["other"],
        ),
    ] {
        let input: Vec<_> = mixed.iter().cloned().chain(rest).collect();
        let chat = responses_to_chat(&items_request("gpt-4o", serde_json::json!(input)))
            .expect("the history converts");
        assert_eq!(
            describe_turn_messages(&chat.messages),
            [answered.to_vec(), later].concat()
        );
    }

    // On a template that prints no call ids, each result stands behind its own call.
    let idless = "{% for m in messages %}{% if m.tool_calls %}\
        {% for c in m.tool_calls %}<call>{{ c.function.name }}</call>{% endfor %}\
        {% elif m.role == 'tool' %}<tool_output>{{ m.content }}</tool_output>\
        {% else %}<{{ m.role }}>{{ m.content }}{% endif %}{% endfor %}";
    let mut idless_tok = TiktokenTokenizer::new(TiktokenModel::Cl100kBase).unwrap();
    idless_tok.set_chat_template(idless.to_string()).unwrap();
    let full_chat = responses_to_chat(&items_request(
        "gpt-4o",
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Hi"},
            {"type": "function_call", "call_id": "c1", "name": "first", "arguments": "{}"},
            {"type": "function_call", "call_id": "c2", "name": "second", "arguments": "{}"},
            mcp("a"),
            output("c1"),
            output("c2")
        ]),
    ))
    .expect("full mixed turn converts");
    assert_eq!(
        process_chat_messages(&full_chat, &idless_tok, None)
            .unwrap()
            .text,
        "<user>Hi<call>first</call><call>second</call><call>search</call>\
         <tool_output>c1</tool_output><tool_output>c2</tool_output><tool_output>a</tool_output>"
    );

    // Interleaved hosted/client turns and turns with repeated call ids keep flush-before-outputs
    // order (only trailing-hosted distinct-id turns defer behind client outputs).
    let user = serde_json::json!({"type": "message", "role": "user", "content": "Hi"});
    let interleaved = responses_to_chat(&items_request(
        "gpt-4o",
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Hi"},
            {"type": "function_call", "call_id": "a", "name": "first", "arguments": "{}"},
            mcp("m"),
            {"type": "function_call", "call_id": "b", "name": "second", "arguments": "{}"},
            output("a"),
            output("b")
        ]),
    ))
    .expect("interleaved mixed turn converts");
    assert_eq!(
        describe_turn_messages(&interleaved.messages),
        ["calls a,m,b", "m", "a", "b"]
    );
    let two_between = responses_to_chat(&items_request(
        "gpt-4o",
        serde_json::json!([
            user.clone(),
            call("a"),
            mcp("m1"),
            mcp("m2"),
            call("b"),
            output("a"),
            output("b")
        ]),
    ))
    .expect("two hosted calls between client calls convert");
    assert_eq!(
        describe_turn_messages(&two_between.messages),
        ["calls a,m1,m2,b", "m1", "m2", "a", "b"]
    );
    let out_of_order = responses_to_chat(&items_request(
        "gpt-4o",
        serde_json::json!([
            user.clone(),
            call("a"),
            mcp("m"),
            call("b"),
            output("b"),
            output("a")
        ]),
    ))
    .expect("interleaved turn with out-of-order client outputs converts");
    assert_eq!(
        describe_turn_messages(&out_of_order.messages),
        ["calls a,m,b", "m", "b", "a"]
    );
    let partial_first = responses_to_chat(&items_request(
        "deepseek-v3.2",
        serde_json::json!([user.clone(), call("a"), mcp("m"), call("b"), output("a")]),
    ))
    .expect("partial reply answering first client call converts");
    assert_eq!(
        describe_turn_messages(&partial_first.messages),
        ["calls a,m,b", "m", "a"]
    );
    let repeated_client_with_mcp = responses_to_chat(&items_request(
        "deepseek-v3.2",
        serde_json::json!([
            user.clone(),
            call("x"),
            call("x"),
            mcp("m"),
            {"type": "function_call_output", "call_id": "x", "output": "r1"},
            {"type": "function_call_output", "call_id": "x", "output": "r2"}
        ]),
    ))
    .expect("repeated client call id with trailing mcp converts");
    assert_eq!(
        tool_id_and_text(&repeated_client_with_mcp.messages),
        [("m", "m"), ("x", "r1"), ("x", "r2")]
    );
    let hosted_first = responses_to_chat(&items_request(
        "gpt-4o",
        serde_json::json!([user.clone(), mcp("m"), call("a"), output("a")]),
    ))
    .expect("hosted call ahead of client call converts");
    assert_eq!(
        describe_turn_messages(&hosted_first.messages),
        ["calls m", "m", "calls a", "a"]
    );

    // One-call template (#14932): text/user-image replay splits, client output image stays 400.
    let one_call = "{% for m in messages %}{% if m.tool_calls %}\
        {% if m.tool_calls | length != 1 %}{{ raise_exception('single tool-calls at once') }}{% endif %}\
        <call>{{ m.tool_calls[0].function.name }}{% else %}<{{ m.role }}>{{ m.content }}{% endif %}\
        {% endfor %}";
    let mut tokenizer = TiktokenTokenizer::new(TiktokenModel::Cl100kBase).unwrap();
    tokenizer.set_chat_template(one_call.to_string()).unwrap();
    let render_one_call = |input: serde_json::Value| {
        let chat = responses_to_chat(&items_request("llama-3.1", input)).expect("converts");
        process_chat_messages(&chat, &tokenizer, Some("<image>")).map(|processed| processed.text)
    };
    let user_img = serde_json::json!({
        "type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "Hi"},
            {"type": "input_image", "image_url": "https://a/i.png"}
        ]
    });
    assert_eq!(
        render_one_call(serde_json::json!([
            user_img,
            call("c1"),
            mcp("a"),
            mcp("b"),
            output("c1")
        ]))
        .unwrap(),
        "<user><image>\nHi<call>user_tool<tool>c1<call>search<tool>a<call>search<tool>b"
    );
    let img_output = serde_json::json!({
        "type": "function_call_output", "call_id": "c1",
        "output": [{"type": "input_image", "image_url": "https://a/i.png"}]
    });
    let refusal = render_one_call(serde_json::json!([
        user_img,
        call("c1"),
        mcp("a"),
        mcp("b"),
        img_output
    ]))
    .unwrap_err()
    .to_string();
    assert!(refusal.contains("single tool-calls at once"), "{refusal}");
}

#[test]
fn shared_hosted_and_client_id_refuses_a_duplicate_output_and_keeps_every_call() {
    let dup_output = serde_json::json!([
        {"type": "message", "role": "user", "content": "Hi"},
        {"type": "function_call", "call_id": "dup", "name": "price", "arguments": "{}"},
        {"type": "mcp_call", "id": "dup", "name": "mcp_search", "server_label": "wiki",
         "arguments": "{}", "output": "from_mcp", "status": "completed"},
        {"type": "function_call", "call_id": "c2", "name": "weather", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "dup", "output": "from_client"}
    ]);
    for model in ["gpt-4o", "deepseek-flash"] {
        let err = responses_to_chat(&items_request(model, dup_output.clone()))
            .expect_err("colliding client/hosted call id with duplicate result must be refused")
            .to_string();
        assert_eq!(
            err, "No tool call found for function call output with call_id 'dup'",
            "{model}"
        );
    }
    let generic_dup = responses_to_chat(&items_request("deepseek-v3.2", dup_output))
        .expect("generic profile keeps colliding turn unsplit");
    assert_eq!(
        describe_turn_messages(&generic_dup.messages),
        ["calls dup,dup,c2", "dup", "dup"]
    );
    assert_eq!(
        tool_id_and_text(&generic_dup.messages),
        [("dup", "from_mcp"), ("dup", "from_client")]
    );

    let shared_ooo = responses_to_chat(&items_request(
        "deepseek-v3.2",
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Hi"},
            {"type": "function_call", "call_id": "x", "name": "price", "arguments": "{}"},
            {"type": "mcp_call", "id": "x", "name": "mcp_search", "server_label": "wiki",
             "arguments": "{}", "output": "from_mcp", "status": "completed"},
            {"type": "function_call", "call_id": "b", "name": "weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "b", "output": "from_b"},
            {"type": "function_call_output", "call_id": "x", "output": "from_client"}
        ]),
    ))
    .expect("out-of-order shared id turn converts");
    assert_eq!(
        tool_id_and_text(&shared_ooo.messages),
        [("x", "from_mcp"), ("b", "from_b"), ("x", "from_client")]
    );

    let single_result = serde_json::json!([
        {"type": "message", "role": "user", "content": "Hi"},
        {"type": "function_call", "call_id": "a", "name": "first", "arguments": "{}"},
        {"type": "function_call", "call_id": "b", "name": "second", "arguments": "{}"},
        {"type": "mcp_call", "id": "dup", "name": "mcp_search", "server_label": "wiki",
         "arguments": "{}", "output": "from_mcp", "status": "completed"},
        {"type": "function_call", "call_id": "dup", "name": "price", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "a", "output": "from_a"}
    ]);
    for model in ["gpt-4o", "deepseek-flash", "deepseek-v3.2"] {
        let chat = responses_to_chat(&items_request(model, single_result.clone()))
            .expect("shared id with single result stays unsplit without dropping calls");
        let names: Vec<&str> = match &chat.messages[1] {
            ChatMessage::Assistant {
                tool_calls: Some(calls),
                ..
            } => calls
                .iter()
                .map(|call| call.function.name.as_str())
                .collect(),
            _ => Vec::new(),
        };
        assert_eq!(names, ["first", "second", "mcp_search", "price"], "{model}");
        assert_eq!(
            tool_id_and_text(&chat.messages),
            [("dup", "from_mcp"), ("a", "from_a")],
            "{model}"
        );
    }
}

#[test]
fn large_alternating_and_trailing_mixed_turns_fold_in_linear_time() {
    let build_alt = |pairs: usize| {
        let mut items =
            vec![serde_json::json!({"type": "message", "role": "user", "content": "Hi"})];
        for i in 0..pairs {
            items.push(serde_json::json!({
                "type": "function_call", "call_id": format!("c{i}"), "name": "f", "arguments": "{}"
            }));
            items.push(serde_json::json!({
                "type": "mcp_call", "id": format!("m{i}"), "name": "s", "server_label": "srv",
                "arguments": "{}", "output": format!("mo{i}"), "status": "completed"
            }));
        }
        for i in 0..pairs {
            items.push(serde_json::json!({
                "type": "function_call_output", "call_id": format!("c{i}"), "output": format!("co{i}")
            }));
        }
        items_request("deepseek-v3.2", serde_json::Value::Array(items))
    };
    let build_trailing = |pairs: usize| {
        let mut items =
            vec![serde_json::json!({"type": "message", "role": "user", "content": "Hi"})];
        for i in 0..pairs {
            items.push(serde_json::json!({
                "type": "function_call", "call_id": format!("c{i}"), "name": "f", "arguments": "{}"
            }));
        }
        for i in 0..pairs {
            items.push(serde_json::json!({
                "type": "mcp_call", "id": format!("m{i}"), "name": "s", "server_label": "srv",
                "arguments": "{}", "output": format!("mo{i}"), "status": "completed"
            }));
        }
        for i in 0..pairs {
            items.push(serde_json::json!({
                "type": "function_call_output", "call_id": format!("c{i}"), "output": format!("co{i}")
            }));
        }
        items_request("deepseek-v3.2", serde_json::Value::Array(items))
    };

    let small_alt = build_alt(400);
    let large_alt = build_alt(8_000);
    drop(responses_to_chat(&small_alt).expect("warmup"));

    let t0 = std::time::Instant::now();
    drop(responses_to_chat(&small_alt).expect("small alt"));
    let small_dt = t0.elapsed().max(std::time::Duration::from_micros(1));

    let t1 = std::time::Instant::now();
    let alt_chat = responses_to_chat(&large_alt).expect("large alt");
    let large_dt = t1.elapsed();
    let alt_results = tool_id_and_text(&alt_chat.messages);
    assert_eq!(alt_results.len(), 16_000);
    assert_eq!(alt_results[0], ("m0", "mo0"));
    assert_eq!(alt_results[7_999], ("m7999", "mo7999"));
    assert_eq!(alt_results[8_000], ("c0", "co0"));
    assert_eq!(alt_results[15_999], ("c7999", "co7999"));
    assert!(
        large_dt <= small_dt * 60,
        "alternating mixed turn must scale linearly: small(400)={small_dt:?} large(8000)={large_dt:?}"
    );

    let trailing_chat = responses_to_chat(&build_trailing(4_000)).expect("large trailing");
    let trailing_results = tool_id_and_text(&trailing_chat.messages);
    assert_eq!(trailing_results.len(), 8_000);
    assert_eq!(trailing_results[0], ("c0", "co0"));
    assert_eq!(trailing_results[3_999], ("c3999", "co3999"));
    assert_eq!(trailing_results[4_000], ("m0", "mo0"));
    assert_eq!(trailing_results[7_999], ("m3999", "mo3999"));
}

#[test]
fn repeated_call_ids_keep_supplied_order() {
    let repeated = responses_to_chat(&items_request(
        "glm-5.3",
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Hi"},
            {"type": "function_call", "call_id": "x", "name": "price", "arguments": "{}"},
            {"type": "function_call", "call_id": "y", "name": "weather", "arguments": "{}"},
            {"type": "function_call", "call_id": "x", "name": "stock", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "x", "output": "r1"},
            {"type": "function_call_output", "call_id": "y", "output": "r2"},
            {"type": "function_call_output", "call_id": "x", "output": "r3"}
        ]),
    ))
    .expect("repeated call ids convert");
    assert_eq!(
        tool_id_and_text(&repeated.messages),
        [("x", "r1"), ("y", "r2"), ("x", "r3")]
    );
}

#[test]
fn unknown_result_id_keeps_supplied_order() {
    let unknown = responses_to_chat(&items_request(
        "kimi-k3",
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Hi"},
            {"type": "function_call", "call_id": "a", "name": "price", "arguments": "{}"},
            {"type": "function_call", "call_id": "b", "name": "weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "stale", "output": "r_stale"},
            {"type": "function_call_output", "call_id": "b", "output": "r_b"}
        ]),
    ))
    .expect("unknown result id under kimi converts unchanged");
    assert_eq!(
        tool_id_and_text(&unknown.messages),
        [("stale", "r_stale"), ("b", "r_b")]
    );
}

#[test]
fn empty_reasoning_items_after_completed_tool_run_stay_linear() {
    let build = |empty_reasoning_count: usize| {
        let mut items =
            vec![serde_json::json!({"type": "message", "role": "user", "content": "Hi"})];
        for index in 0..200 {
            items.push(serde_json::json!({
                "type": "function_call", "call_id": format!("c{index}"), "name": "f", "arguments": "{}"
            }));
        }
        for index in 0..200 {
            items.push(serde_json::json!({
                "type": "function_call_output", "call_id": format!("c{index}"), "output": "ok"
            }));
        }
        for index in 0..empty_reasoning_count {
            items.push(serde_json::json!({
                "type": "reasoning", "id": format!("rs_{index}"), "summary": [], "content": []
            }));
        }
        items_request("deepseek-v3.2", serde_json::Value::Array(items))
    };
    let baseline_req = build(0);
    let padded_req = build(200);
    let baseline_chat = responses_to_chat(&baseline_req).expect("baseline converts");
    let padded_chat = responses_to_chat(&padded_req).expect("padded converts");
    assert_eq!(baseline_chat.messages.len(), padded_chat.messages.len());

    #[cfg(all(
        feature = "jemalloc-stats",
        not(target_env = "msvc"),
        not(target_env = "musl")
    ))]
    {
        use crate::routers::grpc::testing::bytes_allocated_during;
        let baseline_bytes = bytes_allocated_during(|| {
            drop(responses_to_chat(&baseline_req).expect("baseline"));
        });
        let padded_bytes = bytes_allocated_during(|| {
            drop(responses_to_chat(&padded_req).expect("padded"));
        });
        assert!(
            padded_bytes <= baseline_bytes + 4096,
            "empty reasoning items must not re-allocate per run: baseline={baseline_bytes} padded={padded_bytes}"
        );
    }
}

#[test]
fn pending_mcp_results_flush_at_turn_boundaries_and_single_calls_stay_unchanged() {
    for model in ["deepseek-flash", "gpt-4o"] {
        let single_client = responses_to_chat(&items_request(
            model,
            serde_json::json!([
                {"type": "message", "role": "user", "content": "Hi"},
                {"type": "function_call", "call_id": "call_a", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_a", "output": "ok"}
            ]),
        ))
        .expect("single client call converts");
        assert_eq!(single_client.messages.len(), 3, "{model}");
        assert_eq!(issued_call_ids(&single_client, 1), ["call_a"]);
        assert_eq!(answered_call_id(&single_client, 2), "call_a");

        let single_mcp = responses_to_chat(&items_request(
            model,
            serde_json::json!([
                {"type": "message", "role": "user", "content": "Hi"},
                {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "wiki", "tools": []},
                {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
                 "arguments": "{}", "output": "found", "status": "completed"},
                {"type": "message", "id": "msg_a", "role": "assistant",
                 "content": [{"type": "output_text", "text": "Done.", "annotations": []}]}
            ]),
        ))
        .expect("single mcp call converts");
        assert_eq!(single_mcp.messages.len(), 4, "{model}");
        assert_eq!(issued_call_ids(&single_mcp, 1), ["mcp_a"]);
        assert_eq!(answered_call_id(&single_mcp, 2), "mcp_a");
        assert!(matches!(
            &single_mcp.messages[3],
            ChatMessage::Assistant {
                content: Some(MessageContent::Text(text)),
                tool_calls: None,
                ..
            } if text == "Done."
        ));

        let with_reasoning_boundary = responses_to_chat(&items_request(
            model,
            serde_json::json!([
                {"type": "message", "role": "user", "content": "Hi"},
                {"type": "function_call", "call_id": "call_c", "name": "user_tool", "arguments": "{}"},
                {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
                 "arguments": "{}", "output": "r1", "status": "completed"},
                {"type": "reasoning", "id": "rs_2", "summary": [],
                 "content": [{"type": "reasoning_text", "text": "Next step."}]},
                {"type": "mcp_call", "id": "mcp_b", "name": "search", "server_label": "wiki",
                 "arguments": "{}", "output": "r2", "status": "completed"},
                {"type": "mcp_call", "id": "mcp_d", "name": "search", "server_label": "wiki",
                 "arguments": "{}", "output": "r3", "status": "completed"}
            ]),
        ))
        .expect("reasoning flushes pending MCP result and closes client call");
        assert_eq!(with_reasoning_boundary.messages.len(), 7, "{model}");
        assert_eq!(
            issued_call_ids(&with_reasoning_boundary, 1),
            ["call_c", "mcp_a"]
        );
        assert_eq!(answered_call_id(&with_reasoning_boundary, 2), "mcp_a");
        assert_eq!(issued_call_ids(&with_reasoning_boundary, 3), ["mcp_b"]);
        assert_eq!(answered_call_id(&with_reasoning_boundary, 4), "mcp_b");
        assert_eq!(issued_call_ids(&with_reasoning_boundary, 5), ["mcp_d"]);
        assert_eq!(answered_call_id(&with_reasoning_boundary, 6), "mcp_d");
    }

    let turn_0 = items_request(
        "deepseek-flash",
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Hi"},
            {"type": "function_call", "call_id": "call_c", "name": "user_tool", "arguments": "{}"},
            {"type": "mcp_call", "id": "mcp_a", "name": "search", "server_label": "wiki",
             "arguments": "{}", "output": "r1", "status": "completed"}
        ]),
    );
    let mut turn_1 = turn_0.clone();
    if let ResponseInput::Items(items) = &mut turn_1.input {
        items.push(ResponseInputOutputItem::FunctionToolCall {
            id: Some("call_m1".to_string()),
            call_id: "call_m1".to_string(),
            caller: None,
            name: "search".to_string(),
            namespace: None,
            arguments: "{}".to_string(),
            output: Some("r2".to_string()),
            status: Some("completed".to_string()),
        });
    }
    let mut folded = FoldedInput::default();
    let idx_0 = identity_indices(&turn_0);
    let (sent_0, indices_0) = responses_to_chat_in_tool_loop_mapped(
        &turn_0,
        &[],
        &mut folded,
        &idx_0,
        profile_of(&turn_0),
    )
    .expect("turn 0 converts");
    assert_eq!(indices_0, vec![Some(0), Some(1), Some(2)]);
    folded.take_back(Arc::new(sent_0), Arc::new(indices_0));
    let incremental =
        responses_to_chat_in_tool_loop(&turn_1, &[], &mut folded).expect("turn 1 converts");
    let whole = responses_to_chat_with_tools(&turn_1, Some(&[])).expect("whole turn 1 converts");
    assert_eq!(
        serde_json::to_value(&whole).expect("whole serializes"),
        serde_json::to_value(&incremental).expect("incremental serializes"),
    );
}

#[test]
fn duplicate_tool_results_for_an_answered_call_do_not_convert_under_contract_profiles() {
    let duplicate_function_output = serde_json::json!([
        {"type": "message", "role": "user", "content": "Add 17 and 25, then 3 and 4."},
        {"type": "function_call", "call_id": "call_a", "name": "add_integers",
         "arguments": "{\"a\":17,\"b\":25}"},
        {"type": "function_call", "call_id": "call_b", "name": "add_integers",
         "arguments": "{\"a\":3,\"b\":4}"},
        {"type": "function_call_output", "call_id": "call_a", "output": "42"},
        {"type": "function_call_output", "call_id": "call_a", "output": "42"}
    ]);
    let duplicate_completed_mcp = serde_json::json!([
        {"type": "message", "role": "user", "content": "Look it up."},
        {"type": "mcp_call", "id": "call_a", "server_label": "docs",
         "name": "lookup", "arguments": "{}", "output": "ok", "status": "completed"},
        {"type": "function_call_output", "call_id": "call_a", "output": "ok"}
    ]);
    let mixed_function_and_completed_mcp = serde_json::json!([
        {"type": "message", "role": "user", "content": "Look it up and add."},
        {"type": "function_call", "call_id": "call_c", "name": "add_integers",
         "arguments": "{\"a\":1,\"b\":2}"},
        {"type": "mcp_call", "id": "call_a", "server_label": "docs",
         "name": "lookup", "arguments": "{}", "output": "ok", "status": "completed"},
        {"type": "function_call_output", "call_id": "call_a", "output": "ok"}
    ]);
    let in_order = serde_json::json!([
        {"type": "message", "role": "user", "content": "Add both."},
        {"type": "function_call", "call_id": "call_a", "name": "add_integers",
         "arguments": "{\"a\":17,\"b\":25}"},
        {"type": "function_call", "call_id": "call_b", "name": "add_integers",
         "arguments": "{\"a\":3,\"b\":4}"},
        {"type": "function_call_output", "call_id": "call_a", "output": "42"},
        {"type": "function_call_output", "call_id": "call_b", "output": "7"}
    ]);
    let out_of_order = serde_json::json!([
        {"type": "message", "role": "user", "content": "Add both."},
        {"type": "function_call", "call_id": "call_a", "name": "add_integers",
         "arguments": "{\"a\":17,\"b\":25}"},
        {"type": "function_call", "call_id": "call_b", "name": "add_integers",
         "arguments": "{\"a\":3,\"b\":4}"},
        {"type": "function_call_output", "call_id": "call_b", "output": "7"},
        {"type": "function_call_output", "call_id": "call_a", "output": "42"}
    ]);

    for model in ["deepseek-flash", "gpt-4o"] {
        for input in [
            &duplicate_function_output,
            &duplicate_completed_mcp,
            &mixed_function_and_completed_mcp,
        ] {
            let err = responses_to_chat(&items_request(model, input.clone()))
                .expect_err("duplicate result for an already-answered call must fail");
            assert_eq!(
                err.to_string(),
                "No tool call found for function call output with call_id 'call_a'",
                "{model}"
            );
        }
        assert!(
            responses_to_chat(&items_request(model, in_order.clone())).is_ok(),
            "{model}: in-order pairing"
        );
        assert!(
            responses_to_chat(&items_request(model, out_of_order.clone())).is_ok(),
            "{model}: out-of-order pairing"
        );
    }

    assert!(responses_to_chat(&items_request("local-model", duplicate_function_output)).is_ok());
}

#[test]
fn test_text_input_conversion() {
    let req = ResponsesRequest {
        input: ResponseInput::Text("Hello, world!".to_string()),
        instructions: Some("You are a helpful assistant.".to_string()),
        model: "gpt-4".to_string(),
        temperature: Some(0.7),
        ..Default::default()
    };

    let chat_req = responses_to_chat(&req).unwrap();
    assert_eq!(chat_req.messages.len(), 2); // system + user
    assert_eq!(chat_req.model, "gpt-4");
    assert_eq!(chat_req.temperature, Some(0.7));
}

#[test]
fn a_responses_request_s_stop_sequences_reach_the_chat_request_in_both_forms() {
    let as_string = ResponsesRequest {
        input: ResponseInput::Text("Count from 1 to 10.".to_string()),
        model: "local-model".to_string(),
        stop: Some(StringOrArray::String(",".to_string())),
        ..Default::default()
    };
    let chat = responses_to_chat(&as_string).unwrap();
    assert_eq!(
        chat.stop,
        Some(StringOrArray::String(",".to_string())),
        "a stop string is the chat request's stop"
    );

    let as_list = ResponsesRequest {
        stop: Some(StringOrArray::Array(vec![
            ",".to_string(),
            "10".to_string(),
        ])),
        ..as_string
    };
    let chat = responses_to_chat(&as_list).unwrap();
    assert_eq!(
        chat.stop,
        Some(StringOrArray::Array(vec![
            ",".to_string(),
            "10".to_string()
        ])),
        "a stop list is the chat request's stop"
    );
}

#[test]
fn test_reasoning_effort_flows_through() {
    use openai_protocol::responses::ResponseReasoningParam;

    let req = ResponsesRequest {
        input: ResponseInput::Text("hi".to_string()),
        reasoning: Some(ResponseReasoningParam {
            effort: Some(ReasoningEffort::High),
            summary: None,
            mode: None,
            context: None,
            generate_summary: None,
        }),
        ..Default::default()
    };

    let chat_req = responses_to_chat(&req).unwrap();
    assert_eq!(chat_req.reasoning_effort.as_deref(), Some("high"));
}

#[test]
fn test_reasoning_effort_outer_tiers_flow_through() {
    use openai_protocol::responses::ResponseReasoningParam;

    for effort in [
        ReasoningEffort::None,
        ReasoningEffort::Xhigh,
        ReasoningEffort::Max,
    ] {
        let req = ResponsesRequest {
            input: ResponseInput::Text("hi".to_string()),
            reasoning: Some(ResponseReasoningParam {
                effort: Some(effort),
                summary: None,
                mode: None,
                context: None,
                generate_summary: None,
            }),
            ..Default::default()
        };

        let chat_req = responses_to_chat(&req).unwrap();
        assert_eq!(chat_req.reasoning_effort.as_deref(), Some(effort.as_str()));
    }
}

#[test]
fn test_reasoning_effort_absent_when_reasoning_none() {
    let req = ResponsesRequest {
        input: ResponseInput::Text("hi".to_string()),
        ..Default::default()
    };

    let chat_req = responses_to_chat(&req).unwrap();
    assert_eq!(chat_req.reasoning_effort, None);
}

#[test]
fn a_responses_request_s_sampling_knobs_reach_the_chat_request_only_when_set() {
    let unset = ResponsesRequest {
        input: ResponseInput::Text("What is 2+2?".to_string()),
        model: "local-model".to_string(),
        ..Default::default()
    };
    let chat = responses_to_chat(&unset).unwrap();
    assert_eq!(chat.frequency_penalty, None, "no frequency_penalty was set");
    assert_eq!(chat.presence_penalty, None, "no presence_penalty was set");
    assert_eq!(
        chat.top_k, None,
        "the serde default -1 is not a top_k the client set"
    );
    assert_eq!(
        chat.min_p, None,
        "the serde default 0 is not a min_p the client set"
    );
    assert_eq!(
        chat.repetition_penalty, None,
        "the serde default 1 is not a repetition_penalty the client set"
    );

    let set = ResponsesRequest {
        frequency_penalty: Some(0.5),
        presence_penalty: Some(0.3),
        top_k: 40,
        min_p: 0.05,
        repetition_penalty: 1.1,
        ..unset
    };
    let chat = responses_to_chat(&set).unwrap();
    assert_eq!(
        chat.frequency_penalty,
        Some(0.5),
        "frequency_penalty crosses as set"
    );
    assert_eq!(
        chat.presence_penalty,
        Some(0.3),
        "presence_penalty crosses as set"
    );
    assert_eq!(chat.top_k, Some(40), "top_k crosses as set");
    assert_eq!(chat.min_p, Some(0.05), "min_p crosses as set");
    assert_eq!(
        chat.repetition_penalty,
        Some(1.1),
        "repetition_penalty crosses as set"
    );
}

#[test]
fn the_logprobs_include_entry_asks_the_chat_request_for_logprobs() {
    use IncludeField::{MessageOutputTextLogprobs, ReasoningEncryptedContent};

    let scores = Some(vec![MessageOutputTextLogprobs]);
    let both = Some(vec![ReasoningEncryptedContent, MessageOutputTextLogprobs]);
    let reasoning = Some(vec![ReasoningEncryptedContent]);
    for (include, stream, count, expected, alternatives) in [
        (scores.clone(), None, None, true, None),
        (scores.clone(), None, Some(0), true, None),
        (both, Some(false), Some(2), true, Some(2)),
        (scores.clone(), Some(true), Some(0), false, None),
        (scores, Some(true), Some(2), false, None),
        (reasoning, None, Some(2), false, None),
        (None, None, Some(2), false, None),
    ] {
        let request = ResponsesRequest {
            include,
            stream,
            top_logprobs: count,
            ..items_request(
                "local-model",
                serde_json::json!([{"role": "user", "content": "What is 2+2?"}]),
            )
        };
        for converted in [
            responses_to_chat(&request),
            responses_to_chat_in_tool_loop(&request, &[], &mut FoldedInput::default()),
        ] {
            let chat = converted.expect("a chat request");
            assert_eq!(chat.logprobs, expected, "{:?}, {stream:?}", request.include);
            assert_eq!(chat.top_logprobs, alternatives);
        }
    }
}

#[tracing_test::traced_test]
#[test]
fn the_output_text_carries_the_list_of_token_entries_only_when_requested() {
    use serde_json::{json, Value};

    let entries = json!([{
        "token": "Hi", "logprob": -0.25, "bytes": [72, 105],
        "top_logprobs": [{"token": "Hey", "logprob": -1.5, "bytes": [72, 101, 121]}]
    }]);
    let lossy = |tokens: &[&str]| {
        Value::Array(
            tokens
                .iter()
                .map(|token| json!({"token": token, "logprob": -0.5, "top_logprobs": []}))
                .collect(),
        )
    };
    let ambiguous = lossy(&["�", "��", "�", "�"]);
    let literal = lossy(&["��", "��", "�"]);
    let trailing_control = lossy(&["Hi", ""]);
    let mut unknown_candidate = entries.clone();
    unknown_candidate[0]["top_logprobs"][0]["bytes"] = Value::Null;
    let split_bytes = json!([
        {"token": "�", "bytes": [0xc3], "logprob": -1.0, "top_logprobs": []},
        {"token": "�", "bytes": [0xa9], "logprob": -2.0, "top_logprobs": []}
    ]);
    let scores = Some("message.output_text.logprobs");
    let reasoning = Some("reasoning.encrypted_content");
    let mut withheld = 0;
    for (include, stream, text, rows, expected) in [
        (scores, false, "Hi", &entries, Some(&entries)),
        (scores, false, "é", &split_bytes, Some(&split_bytes)),
        (scores, false, "Hi", &json!([]), None),
        (scores, false, "Hi", &Value::Null, None),
        (scores, false, "Hi", &trailing_control, None),
        (scores, false, "Hi", &lossy(&["Hi"]), None),
        (scores, false, "Hi", &unknown_candidate, None),
        (scores, false, "Ho", &entries, None),
        (scores, false, "你好", &ambiguous, None),
        (scores, false, "�中�", &literal, None),
        (scores, true, "Hi", &entries, None),
        (reasoning, false, "Hi", &entries, None),
        (None, false, "Hi", &entries, None),
    ] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "test-model", "input": "Say hi", "include": include.map(|field| [field]),
            "top_logprobs": 1, "stream": stream
        }))
        .expect("a Responses request");
        let choice = serde_json::from_value(json!({
            "index": 0, "message": {"role": "assistant", "content": text},
            "logprobs": (!rows.is_null()).then(|| json!({"content": rows})), "finish_reason": "stop"
        }))
        .expect("a scored chat choice");
        let output = scored_output(choice, &request);
        let part = &output[0]["content"][0];
        assert_eq!(part["text"], text);
        assert_eq!(part.get("logprobs"), expected, "{output}");
        withheld += usize::from(include == scores && !stream && expected.is_none());
        traced_lines_assert(|lines| {
            log_count(
                lines,
                &[
                    "DEBUG",
                    "Withheld requested output text logprobs",
                    "request_id=\"chat_test\"",
                ],
                withheld,
            )
        });
    }
}

fn log_count(lines: &[&str], fields: &[&str], expected: usize) -> Result<(), String> {
    let count = lines
        .iter()
        .filter(|line| fields.iter().all(|&field| line.contains(field)))
        .count();
    if count == expected {
        Ok(())
    } else {
        Err(format!(
            "expected {expected} lines with {fields:?}, got {count}"
        ))
    }
}

fn scored_output(choice: ChatChoice, request: &ResponsesRequest) -> serde_json::Value {
    let chat = ChatCompletionResponse::builder("chat_test", &request.model)
        .created(0)
        .choices(vec![choice])
        .build();
    let response =
        chat_to_responses(&chat, request, request.tools.as_deref(), None).expect("a response");
    serde_json::to_value(response.output).expect("output items")
}

#[test]
fn test_items_input_conversion() {
    let req = ResponsesRequest {
        input: ResponseInput::Items(vec![
            ResponseInputOutputItem::Message {
                id: "msg_1".to_string(),
                role: "user".to_string(),
                content: vec![ResponseContentPart::InputText {
                    text: "Hello!".to_string(),
                }],
                status: None,
                phase: None,
            },
            ResponseInputOutputItem::Message {
                id: "msg_2".to_string(),
                role: "assistant".to_string(),
                content: vec![ResponseContentPart::OutputText {
                    text: "Hi there!".to_string(),
                    annotations: vec![],
                    logprobs: None,
                }],
                status: None,
                phase: None,
            },
        ]),
        ..Default::default()
    };

    let chat_req = responses_to_chat(&req).unwrap();
    assert_eq!(chat_req.messages.len(), 2); // user + assistant
}

#[test]
fn test_function_call_history_uses_call_id_for_chat_tool_messages() {
    let req = ResponsesRequest {
        input: ResponseInput::Items(vec![ResponseInputOutputItem::FunctionToolCall {
            id: Some("fc_item_id".to_string()),
            call_id: "call_tool_id".to_string(),
            caller: None,
            name: "lookup".to_string(),
            namespace: Some("weather".to_string()),
            arguments: "{\"q\":\"rust\"}".to_string(),
            output: Some("done".to_string()),
            status: Some("completed".to_string()),
        }]),
        ..Default::default()
    };

    let chat_req = responses_to_chat(&req).unwrap();
    assert_eq!(chat_req.messages.len(), 2);

    match &chat_req.messages[0] {
        ChatMessage::Assistant {
            tool_calls: Some(tool_calls),
            ..
        } => {
            assert_eq!(tool_calls[0].id, "call_tool_id");
            assert_eq!(tool_calls[0].function.name, "weather.lookup");
        }
        other => panic!("expected assistant tool call, got {other:?}"),
    }

    match &chat_req.messages[1] {
        ChatMessage::Tool { tool_call_id, .. } => {
            assert_eq!(tool_call_id, "call_tool_id");
        }
        other => panic!("expected tool message, got {other:?}"),
    }
}

#[test]
fn stored_hosted_tool_calls_replay_as_a_call_and_its_result() {
    let req: ResponsesRequest = serde_json::from_value(serde_json::json!({
        "model": "m",
        "input": [
            {"role": "user", "content": "search it"},
            {"type": "mcp_list_tools", "id": "mcpl_1", "server_label": "wiki", "tools": []},
            {"type": "mcp_call", "id": "mcp_1", "name": "search", "server_label": "wiki",
             "arguments": "{\"q\":\"rust\"}", "output": "found", "status": "completed"},
            {"type": "message", "id": "msg_a", "role": "assistant",
             "content": [{"type": "output_text", "text": "Found it.", "annotations": []}]}
        ]
    }))
    .unwrap();

    let chat_req = responses_to_chat(&req).unwrap();

    assert_eq!(chat_req.messages.len(), 4, "{:?}", chat_req.messages);
    match &chat_req.messages[1] {
        ChatMessage::Assistant {
            tool_calls: Some(tool_calls),
            ..
        } => {
            assert_eq!(tool_calls[0].id, "mcp_1");
            assert_eq!(tool_calls[0].function.name, "search");
            assert_eq!(
                tool_calls[0].function.arguments.as_deref(),
                Some("{\"q\":\"rust\"}")
            );
        }
        other => panic!("expected the assistant's call, got {other:?}"),
    }
    match &chat_req.messages[2] {
        ChatMessage::Tool {
            tool_call_id,
            content,
        } => {
            assert_eq!(tool_call_id, "mcp_1");
            assert!(matches!(content, MessageContent::Text(text) if text == "found"));
        }
        other => panic!("expected the call's result, got {other:?}"),
    }
}

#[test]
fn a_failed_stored_hosted_tool_call_replays_its_error_as_the_result() {
    for (error, expected) in [
        (
            serde_json::json!({"type": "mcp_tool_execution_error", "content": "wiki is down"}),
            "The tool call failed: wiki is down",
        ),
        (
            serde_json::json!({"type": "http_error", "code": 503, "message": "unavailable"}),
            "The tool call failed (HTTP 503): unavailable",
        ),
        (
            serde_json::json!("legacy text"),
            "The tool call failed: legacy text",
        ),
    ] {
        let req: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "search it"},
                {"type": "mcp_call", "id": "mcp_1", "name": "search", "server_label": "wiki",
                 "arguments": "{}", "output": "", "status": "failed", "error": error}
            ]
        }))
        .unwrap();
        let chat_req = responses_to_chat(&req).unwrap();
        assert_eq!(chat_req.messages.len(), 3, "{:?}", chat_req.messages);
        match &chat_req.messages[2] {
            ChatMessage::Tool {
                tool_call_id,
                content,
            } => {
                assert_eq!(tool_call_id, "mcp_1");
                assert!(
                    matches!(content, MessageContent::Text(text) if text == expected),
                    "{content:?}"
                );
            }
            other => panic!("expected the failure as the result, got {other:?}"),
        }
    }
    let req: ResponsesRequest = serde_json::from_value(serde_json::json!({
        "model": "m",
        "input": [
            {"role": "user", "content": "search it"},
            {"type": "mcp_call", "id": "mcp_1", "name": "search", "server_label": "wiki",
             "arguments": "{}", "status": "failed"}
        ]
    }))
    .unwrap();
    let chat_req = responses_to_chat(&req).unwrap();
    assert!(
        matches!(&chat_req.messages[2], ChatMessage::Tool { content: MessageContent::Text(text), .. } if text == "The tool call failed."),
        "{:?}",
        chat_req.messages
    );
}

#[test]
fn a_json_schema_text_format_keeps_its_description() {
    let req: ResponsesRequest = serde_json::from_value(serde_json::json!({
        "model": "m",
        "input": "Name a city.",
        "text": {"format": {
            "type": "json_schema", "name": "city",
            "description": "A city and its country.",
            "schema": {"type": "object"}, "strict": true
        }}
    }))
    .unwrap();
    let chat_req = responses_to_chat(&req).unwrap();
    let Some(ResponseFormat::JsonSchema { json_schema }) = &chat_req.response_format else {
        panic!(
            "expected a json_schema format, got {:?}",
            chat_req.response_format
        );
    };
    assert_eq!(
        json_schema.description.as_deref(),
        Some("A city and its country.")
    );
    assert_eq!(json_schema.name, "city");
}

#[test]
fn test_empty_input_error() {
    let req = ResponsesRequest {
        input: ResponseInput::Text(String::new()),
        ..Default::default()
    };

    let result = responses_to_chat(&req);
    assert!(result.is_ok());
}

#[test]
fn test_stream_options_include_obfuscation_roundtrip() {
    let req = ResponsesRequest {
        input: ResponseInput::Text("hi".to_string()),
        stream: Some(true),
        stream_options: Some(StreamOptions {
            include_usage: None,
            include_obfuscation: Some(false),
            ..StreamOptions::default()
        }),
        ..Default::default()
    };

    let chat_req = responses_to_chat(&req).unwrap();
    assert!(chat_req.stream);
    let opts = chat_req
        .stream_options
        .expect("stream_options populated when streaming");
    assert_eq!(opts.include_obfuscation, Some(false));
    assert_eq!(opts.include_usage, Some(true));
}

#[test]
fn test_stream_options_caller_include_usage_preserved() {
    let req = ResponsesRequest {
        input: ResponseInput::Text("hi".to_string()),
        stream: Some(true),
        stream_options: Some(StreamOptions {
            include_usage: Some(false),
            include_obfuscation: Some(true),
            ..StreamOptions::default()
        }),
        ..Default::default()
    };

    let opts = responses_to_chat(&req).unwrap().stream_options.unwrap();
    assert_eq!(opts.include_usage, Some(false));
    assert_eq!(opts.include_obfuscation, Some(true));
}

#[test]
fn test_stream_options_unknown_fields_survive_grpc_chat_builder() {
    let mut extra = serde_json::Map::new();
    extra.insert(
        "step_usage_chunks".to_string(),
        serde_json::Value::String("all".to_string()),
    );

    let req = ResponsesRequest {
        input: ResponseInput::Text("hi".to_string()),
        stream: Some(true),
        stream_options: Some(StreamOptions {
            include_usage: Some(true),
            other: extra,
            ..StreamOptions::default()
        }),
        ..Default::default()
    };

    let opts = responses_to_chat(&req).unwrap().stream_options.unwrap();
    assert_eq!(
        opts.other.get("step_usage_chunks").and_then(|v| v.as_str()),
        Some("all")
    );
}

#[test]
fn test_stream_options_non_streaming_dropped() {
    let req = ResponsesRequest {
        input: ResponseInput::Text("hi".to_string()),
        stream: Some(false),
        stream_options: Some(StreamOptions {
            include_usage: Some(true),
            include_obfuscation: Some(false),
            ..StreamOptions::default()
        }),
        ..Default::default()
    };

    let chat_req = responses_to_chat(&req).unwrap();
    assert!(!chat_req.stream);
    assert!(chat_req.stream_options.is_none());
}

#[test]
fn test_image_generation_call_input_rejected() {
    let req = ResponsesRequest {
        input: ResponseInput::Items(vec![ResponseInputOutputItem::ImageGenerationCall {
            id: Some("ig_test".to_string()),
            action: None,
            background: None,
            error: None,
            output_format: None,
            quality: None,
            result: Some("base64data".to_string()),
            revised_prompt: Some("a cat".to_string()),
            size: None,
            status: None,
            svg_usage: None,
        }]),
        ..Default::default()
    };

    let result = responses_to_chat(&req);
    assert_eq!(result.unwrap_err(), ConversionError::UnsupportedItem);
}

#[test]
fn a_part_the_chat_pipeline_has_no_form_for_is_refused_not_dropped() {
    let message = |parts: serde_json::Value| serde_json::json!([{"type": "message", "role": "user", "content": parts}]);
    let file = responses_to_chat(&items_request(
        "local-model",
        message(serde_json::json!([
            {"type": "input_text", "text": "Summarize the attached document."},
            {"type": "input_file", "file_data": "JVBERi0xLjQK", "filename": "a.pdf"}
        ])),
    ))
    .expect_err("a file part has no chat form");
    assert_eq!(file.code(), "unsupported_content_part");
    assert!(file.to_string().contains("\"input_file\""), "{file}");

    let by_id = responses_to_chat(&items_request(
        "local-model",
        message(serde_json::json!([
            {"type": "input_image", "file_id": "file_123", "detail": "auto"}
        ])),
    ))
    .expect_err("an image named by a file_id alone has no chat form");
    assert_eq!(by_id.code(), "unsupported_content_part");
    assert!(by_id.to_string().contains("\"input_image\""), "{by_id}");

    let simple = responses_to_chat(&items_request(
        "local-model",
        serde_json::json!([{"role": "user", "content": [
            {"type": "input_file", "file_id": "file_123"}
        ]}]),
    ))
    .expect_err("a simple input message is read the same way");
    assert_eq!(simple.code(), "unsupported_content_part");

    let chat = responses_to_chat(&items_request(
        "local-model",
        message(serde_json::json!([
            {"type": "input_text", "text": "What is in the picture?"},
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}
        ])),
    ))
    .expect("an image with a URL converts");
    match &chat.messages[0] {
        ChatMessage::User {
            content: MessageContent::Parts(parts),
            ..
        } => {
            assert!(
                matches!(&parts[0], ContentPart::Text { text } if text == "What is in the picture?")
            );
            assert!(matches!(
                &parts[1],
                ContentPart::ImageUrl { image_url } if *image_url.url == "data:image/png;base64,iVBORw0KGgo="
            ));
        }
        other => panic!("the user turn carries parts: {other:?}"),
    }
    assert_eq!(
        ConversionError::UnsupportedItem.code(),
        "convert_request_failed"
    );
    assert_eq!(ConversionError::NoMessages.code(), "convert_request_failed");
}

#[test]
fn a_media_part_in_a_developer_item_is_refused_not_folded_away() {
    let developer = |parts: serde_json::Value| serde_json::json!([{"type": "message", "role": "developer", "content": parts}]);
    let image = responses_to_chat(&items_request(
        "local-model",
        developer(serde_json::json!([
            {"type": "input_text", "text": "Describe what you see."},
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}
        ])),
    ))
    .expect_err("a developer item's image has no place in the fold");
    assert_eq!(image.code(), "unsupported_content_part");
    assert!(image.to_string().contains("\"input_image\""), "{image}");
    assert!(image.to_string().contains("developer message"), "{image}");

    let simple = responses_to_chat(&items_request(
        "local-model",
        serde_json::json!([{"role": "developer", "content": [
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}
        ]}]),
    ))
    .expect_err("a simple developer message is read the same way");
    assert_eq!(simple.code(), "unsupported_content_part");

    let chat = responses_to_chat(&items_request(
        "local-model",
        serde_json::json!([
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Answer in French."}]},
            {"role": "developer", "content": "Keep it short."},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]}
        ]),
    ))
    .expect("text-only developer items fold");
    assert_eq!(chat.messages.len(), 2, "{:?}", chat.messages);
    match &chat.messages[0] {
        ChatMessage::System {
            content: MessageContent::Text(text),
            ..
        } => assert_eq!(
            text,
            "Developer instructions:\nAnswer in French.\n\nDeveloper instructions:\nKeep it short."
        ),
        other => panic!("the developer turns fold into the leading system message: {other:?}"),
    }
}

#[test]
fn a_function_output_keeps_its_image_in_the_tool_message() {
    let input = |output: serde_json::Value| {
        serde_json::json!([
            {"type": "message", "role": "user", "content": "Read the badge."},
            {"type": "function_call", "call_id": "call_1", "name": "fetch_badge", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": output}
        ])
    };
    let chat = responses_to_chat(&items_request(
        "local-model",
        input(serde_json::json!([
            {"type": "input_text", "text": "Badge image:"},
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "low"}
        ])),
    ))
    .expect("the chat route takes an image in a tool message");
    match chat.messages.last() {
        Some(ChatMessage::Tool {
            content: MessageContent::Parts(parts),
            tool_call_id,
        }) => {
            assert_eq!(tool_call_id, "call_1");
            assert!(
                matches!(
                    &parts[..],
                    [ContentPart::Text { text }, ContentPart::ImageUrl { image_url }]
                        if text == "Badge image:"
                            && *image_url.url == "data:image/png;base64,iVBORw0KGgo="
                            && image_url.detail.as_deref() == Some("low")
                ),
                "{parts:?}"
            );
        }
        other => panic!("the function output is a tool message with its parts: {other:?}"),
    }

    let text = responses_to_chat(&items_request(
        "local-model",
        input(serde_json::json!([
            {"type": "input_text", "text": "first"},
            {"type": "input_text", "text": "second"}
        ])),
    ))
    .expect("text parts join");
    assert!(
        matches!(
            text.messages.last(),
            Some(ChatMessage::Tool { content: MessageContent::Text(text), .. }) if text == "firstsecond"
        ),
        "{:?}",
        text.messages.last()
    );

    let refused = responses_to_chat(&items_request(
        "local-model",
        input(serde_json::json!([
            {"type": "input_file", "file_data": "JVBERi0xLjQK", "filename": "a.pdf"}
        ])),
    ))
    .expect_err("the chat pipeline carries no file part");
    assert_eq!(refused.code(), "unsupported_content_part");
    assert!(refused.to_string().contains("\"input_file\""), "{refused}");

    for output in [
        serde_json::json!([{"type": "refusal", "refusal": "No."}]),
        serde_json::json!([
            {"type": "refusal", "refusal": "No."},
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}
        ]),
    ] {
        let refused = responses_to_chat(&items_request("local-model", input(output)))
            .expect_err("a refusal is the model's, not a tool's");
        assert_eq!(refused.code(), "unsupported_content_part");
        assert!(refused.to_string().contains("\"refusal\""), "{refused}");
    }
}

#[test]
fn namespace_chat_response_roundtrips_identity() {
    let request: ResponsesRequest = namespace_test_request();
    let chat: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
        "id":"chat_test","object":"chat.completion","created":0,"model":"test-model",
        "choices":[{"index":0,"message":{"role":"assistant","tool_calls":[
            {"id":"call_weather","type":"function","function":{"name":"weather.lookup","arguments":"{}"}}
        ]},"finish_reason":"tool_calls"}]
    })).unwrap();
    let response = chat_to_responses(&chat, &request, request.tools.as_deref(), None).unwrap();
    let wire = serde_json::to_value(&response.output[0]).unwrap();
    assert_eq!(wire["name"], "lookup");
    assert_eq!(wire["namespace"], "weather");
    let mut replay = request;
    replay.input = ResponseInput::Items(vec![serde_json::from_value(wire).unwrap()]);
    let converted = responses_to_chat(&replay).unwrap();
    let wire = serde_json::to_value(converted).unwrap();
    assert_eq!(
        wire["messages"][0]["tool_calls"][0]["function"]["name"],
        "weather.lookup"
    );
    assert_eq!(wire["tools"][0]["function"]["name"], "weather.lookup");
}
#[test]
fn generated_tool_calls_complete_the_response_without_executing_tools() {
    let request = ResponsesRequest::default();
    let chat: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
        "id":"chat_test","object":"chat.completion","created":0,"model":"test-model",
        "choices":[{"index":0,"message":{"role":"assistant","tool_calls":[
            {"id":"call_weather","type":"function","function":{"name":"weather","arguments":"{}"}},
            {"id":"call_time","type":"function","function":{"name":"time","arguments":"{}"}}
        ]},"finish_reason":"tool_calls"}]
    }))
    .unwrap();
    let wire = serde_json::to_value(
        chat_to_responses(&chat, &request, request.tools.as_deref(), None).unwrap(),
    )
    .unwrap();
    assert_eq!(wire["status"], "completed");
    assert_eq!(wire["output"].as_array().unwrap().len(), 2);
    for (item, call_id) in wire["output"]
        .as_array()
        .unwrap()
        .iter()
        .zip(["call_weather", "call_time"])
    {
        assert_eq!(item["status"], "completed");
        assert_eq!(item["call_id"], call_id);
        assert_eq!(item["arguments"], "{}");
    }
}

#[test]
fn a_generated_call_the_parser_did_not_read_whole_leaves_the_response_incomplete() {
    let request = ResponsesRequest::default();
    let chat: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
        "id":"chat_test","object":"chat.completion","created":0,"model":"test-model",
        "choices":[{"index":0,"message":{"role":"assistant","tool_calls":[
            {"id":"call_add","type":"function","function":{"name":"add_integers","arguments":""}}
        ]},"finish_reason":"tool_calls"}]
    }))
    .unwrap();
    let wire = serde_json::to_value(
        chat_to_responses(&chat, &request, request.tools.as_deref(), None).unwrap(),
    )
    .unwrap();
    assert_eq!(wire["status"], "incomplete", "{wire}");
    assert_eq!(
        wire["incomplete_details"],
        serde_json::Value::Null,
        "{wire}"
    );
    assert_eq!(wire["output"][0]["type"], "function_call", "{wire}");
    assert_eq!(wire["output"][0]["status"], "incomplete", "{wire}");
    assert_eq!(wire["output"][0]["arguments"], "", "{wire}");
}

#[test]
fn failed_generation_does_not_complete_partial_messages_or_tool_calls() {
    for finish_reason in ["failed", "error"] {
        let chat: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
            "id":"chat_test","object":"chat.completion","created":0,"model":"test-model",
            "choices":[{"index":0,"message":{"role":"assistant","content":"Partial reply","tool_calls":[
                {"id":"call_weather","type":"function","function":{
                    "name":"weather","arguments":"{\"city\":"
                }}
            ]},"finish_reason":finish_reason}]
        }))
        .unwrap();
        let response = chat_to_responses(&chat, &ResponsesRequest::default(), None, None).unwrap();
        let wire = serde_json::to_value(response).unwrap();
        assert_eq!(wire["status"], "failed", "{finish_reason}");
        assert_eq!(wire["output"].as_array().unwrap().len(), 2);
        assert_eq!(wire["output"][0]["type"], "message");
        assert_eq!(
            wire["output"][0]["status"], "in_progress",
            "{finish_reason}"
        );
        assert_eq!(wire["output"][0]["content"][0]["text"], "Partial reply");
        let item = &wire["output"][1];
        assert_eq!(item["status"], "in_progress", "{finish_reason}");
        assert_eq!(item["call_id"], "call_weather");
        assert_eq!(item["arguments"], "{\"city\":");
    }
}

#[test]
fn a_generation_that_fails_while_it_reasons_leaves_the_reasoning_in_progress() {
    let call = serde_json::json!([{"id":"call_weather","type":"function","function":{
        "name":"weather","arguments":"{}"}}]);
    for (finish_reason, content, tool_calls, status) in [
        ("failed", None, None, "in_progress"),
        ("error", None, None, "in_progress"),
        ("failed", Some("Partial reply"), None, "completed"),
        ("error", None, Some(call), "completed"),
        ("stop", None, None, "completed"),
        ("length", None, None, "completed"),
    ] {
        let chat: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
            "id":"chat_test","object":"chat.completion","created":0,"model":"test-model",
            "choices":[{"index":0,"message":{"role":"assistant","reasoning_content":"think",
                "content":content,"tool_calls":tool_calls},"finish_reason":finish_reason}]
        }))
        .unwrap();
        let response = chat_to_responses(&chat, &ResponsesRequest::default(), None, None).unwrap();
        let wire = serde_json::to_value(response).unwrap();
        let reasoning = &wire["output"][0];
        assert_eq!(reasoning["type"], "reasoning", "{wire}");
        assert_eq!(reasoning["status"], status, "{finish_reason}: {wire}");
    }
}

#[test]
fn length_truncated_tool_call_preserves_earlier_completed_calls() {
    let chat: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
        "id":"chat_test","object":"chat.completion","created":0,"model":"test-model",
        "choices":[{"index":0,"message":{"role":"assistant","tool_calls":[
            {"id":"call_weather","type":"function","function":{"name":"weather","arguments":"{}"}},
            {"id":"call_time","type":"function","function":{"name":"time","arguments":"{\"tz\":"}}
        ]},"finish_reason":"length"}]
    }))
    .unwrap();
    let response = chat_to_responses(&chat, &ResponsesRequest::default(), None, None).unwrap();
    let wire = serde_json::to_value(response).unwrap();
    assert_eq!(wire["status"], "incomplete");
    assert_eq!(wire["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(wire["output"].as_array().unwrap().len(), 2);
    assert_eq!(wire["output"][0]["status"], "completed");
    assert_eq!(wire["output"][0]["arguments"], "{}");
    assert_eq!(wire["output"][1]["status"], "incomplete");
    assert_eq!(wire["output"][1]["call_id"], "call_time");
    assert_eq!(wire["output"][1]["arguments"], "{\"tz\":");
}

#[test]
fn length_finish_preserves_a_fully_parsed_tool_call() {
    let chat: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
        "id":"chat_test","object":"chat.completion","created":0,"model":"test-model",
        "choices":[{"index":0,"message":{"role":"assistant","tool_calls":[
            {"id":"call_weather","type":"function","function":{"name":"weather","arguments":"{}"}}
        ]},"finish_reason":"length"}]
    }))
    .unwrap();
    let wire = serde_json::to_value(
        chat_to_responses(&chat, &ResponsesRequest::default(), None, None).unwrap(),
    )
    .unwrap();
    assert_eq!(wire["status"], "incomplete");
    assert_eq!(wire["output"][0]["status"], "completed");
    assert_eq!(wire["output"][0]["arguments"], "{}");
}

#[test]
fn a_cut_call_under_a_finish_other_than_length_leaves_the_response_incomplete() {
    for finish_reason in [
        serde_json::json!("abort"),
        serde_json::json!("stop"),
        serde_json::json!(null),
    ] {
        let chat: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
            "id":"chat_test","object":"chat.completion","created":0,"model":"test-model",
            "choices":[{"index":0,"message":{"role":"assistant","tool_calls":[
                {"id":"call_time","type":"function","function":{"name":"time","arguments":"{\"tz\":"}}
            ]},"finish_reason":finish_reason}]
        }))
        .unwrap();
        let wire = serde_json::to_value(
            chat_to_responses(&chat, &ResponsesRequest::default(), None, None).unwrap(),
        )
        .unwrap();
        assert_eq!(wire["status"], "incomplete", "{finish_reason}");
        assert!(wire["incomplete_details"].is_null(), "{finish_reason}");
        assert_eq!(wire["output"][0]["status"], "incomplete", "{finish_reason}");
        assert_eq!(
            wire["output"][0]["arguments"], "{\"tz\":",
            "{finish_reason}"
        );
    }
}

#[test]
fn a_cut_custom_tool_call_leaves_the_response_incomplete_too() {
    let request: ResponsesRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model", "input": "hi",
        "tools": [{"type": "custom", "name": "emit_command"}]
    }))
    .unwrap();
    for finish_reason in [
        serde_json::json!("abort"),
        serde_json::json!("stop"),
        serde_json::json!(null),
    ] {
        let chat: ChatCompletionResponse = serde_json::from_value(serde_json::json!({
            "id":"chat_test","object":"chat.completion","created":0,"model":"test-model",
            "choices":[{"index":0,"message":{"role":"assistant","tool_calls":[
                {"id":"call_c","type":"function","function":{"name":"emit_command","arguments":"{\"input\": \"pw"}}
            ]},"finish_reason":finish_reason}]
        }))
        .unwrap();
        let wire = serde_json::to_value(
            chat_to_responses(&chat, &request, request.tools.as_deref(), None).unwrap(),
        )
        .unwrap();
        assert_eq!(wire["status"], "incomplete", "{finish_reason}");
        assert!(wire["incomplete_details"].is_null(), "{finish_reason}");
        assert_eq!(
            wire["output"][0]["type"], "custom_tool_call",
            "{finish_reason}"
        );
        assert_eq!(wire["output"][0]["call_id"], "call_c", "{finish_reason}");
        let id = wire["output"][0]["id"].as_str().unwrap_or_default();
        assert!(id.starts_with("ctc_"), "{finish_reason}: {wire}");
    }
}

#[test]
fn the_tool_loop_offers_the_mcp_tools_in_one_list_with_the_request_s_function_tools() {
    use openai_protocol::responses::{ResponsesToolChoice, ToolChoiceOptions};
    let mcp: Tool = serde_json::from_value(serde_json::json!({
        "type": "function",
        "function": {"name": "mcp_echo", "parameters": {"type": "object", "properties": {}}}
    }))
    .unwrap();
    let names = |chat: &ChatCompletionRequest| {
        chat.tools.as_deref().map(|tools| {
            tools
                .iter()
                .map(|tool| tool.function.name.clone())
                .collect::<Vec<_>>()
        })
    };

    let request = namespace_test_request();
    let chat = responses_to_chat_with_tools(&request, Some(std::slice::from_ref(&mcp))).unwrap();
    assert_eq!(
        names(&chat).unwrap(),
        ["weather.lookup", "travel.lookup", "mcp_echo"]
    );

    let mut forbidden = namespace_test_request();
    forbidden.tool_choice = Some(ResponsesToolChoice::Options(ToolChoiceOptions::None));
    let chat = responses_to_chat_with_tools(&forbidden, Some(std::slice::from_ref(&mcp))).unwrap();
    assert_eq!(names(&chat).unwrap(), ["mcp_echo"]);

    let bare: ResponsesRequest =
        serde_json::from_value(serde_json::json!({"model": "test-model", "input": "hi"})).unwrap();
    assert_eq!(
        names(&responses_to_chat_with_tools(&bare, Some(&[])).unwrap()),
        Some(Vec::new())
    );
    assert_eq!(names(&responses_to_chat(&bare).unwrap()), None);
}

#[test]
fn input_parts_become_text_or_an_ordered_list() {
    let text = |text: &str| ResponseContentPart::InputText {
        text: text.to_string(),
    };
    let image = ResponseContentPart::InputImage {
        image_url: Some("https://example.com/a.png".to_string()),
        file_id: None,
        detail: None,
    };
    assert_eq!(
        response_parts_to_message_content(&[]).unwrap(),
        MessageContent::Text(String::new())
    );
    assert_eq!(
        response_parts_to_message_content(&[text("one")]).unwrap(),
        MessageContent::Text("one".to_string())
    );
    let lone_image = response_parts_to_message_content(std::slice::from_ref(&image)).unwrap();
    assert!(
        matches!(&lone_image, MessageContent::Parts(parts) if parts.len() == 1 && matches!(parts[0], ContentPart::ImageUrl { .. })),
        "a lone part of another kind stays a one-part list, got {lone_image:?}"
    );
    let several = response_parts_to_message_content(&[text("first"), image, text("last")]).unwrap();
    let MessageContent::Parts(parts) = several else {
        panic!("several parts stay a list, got {several:?}");
    };
    assert_eq!(parts.len(), 3);
    assert!(matches!(&parts[0], ContentPart::Text { text } if text == "first"));
    assert!(matches!(&parts[1], ContentPart::ImageUrl { .. }));
    assert!(matches!(&parts[2], ContentPart::Text { text } if text == "last"));
}

#[test]
fn a_merge_keeps_what_both_sides_hold_in_their_order() {
    let text = |text: &str| MessageContent::Text(text.to_string());
    let parts = |texts: &[&str]| {
        MessageContent::Parts(
            texts
                .iter()
                .map(|text| ContentPart::Text {
                    text: (*text).to_string(),
                })
                .collect(),
        )
    };
    let read = |content: MessageContent| -> Vec<String> {
        match content {
            MessageContent::Text(text) => vec![format!("one text: {text}")],
            MessageContent::Parts(parts) => parts
                .into_iter()
                .map(|part| match part {
                    ContentPart::Text { text } => text,
                    _ => "a part of another kind".to_string(),
                })
                .collect(),
        }
    };

    assert_eq!(
        read(merge_message_content(text("a"), text("b"))),
        ["one text: a\nb"]
    );
    assert_eq!(
        read(merge_message_content(text("a"), parts(&["b", "c"]))),
        ["a", "b", "c"]
    );
    assert_eq!(
        read(merge_message_content(parts(&["a", "b"]), text("c"))),
        ["a", "b", "c"]
    );
    assert_eq!(
        read(merge_message_content(
            parts(&["a", "b"]),
            parts(&["c", "d"])
        )),
        ["a", "b", "c", "d"]
    );
}

#[test]
fn a_merge_leaves_the_parts_it_holds_where_they_stand() {
    fn held_at(content: &MessageContent) -> *const ContentPart {
        match content {
            MessageContent::Parts(parts) => parts.as_ptr(),
            MessageContent::Text(_) => std::ptr::null(),
        }
    }
    let part = |text: &str| ContentPart::Text {
        text: text.to_string(),
    };

    let merges = 32_768_usize;
    let mut held = Vec::with_capacity(merges + 1);
    held.push(part("a"));
    let mut content = MessageContent::Parts(held);
    let mut moves = 0_usize;
    for _ in 0..merges {
        let before = held_at(&content);
        content = merge_message_content(content, MessageContent::Parts(vec![part("b")]));
        moves += usize::from(held_at(&content) != before);
    }
    assert!(
        matches!(&content, MessageContent::Parts(parts) if parts.len() == merges + 1),
        "every merge added its part"
    );
    assert_eq!(
        moves, 0,
        "merges that moved the parts held so far, of 32768 merges onto a content with room for them"
    );
}

#[test]
fn responses_to_chat_converts_plaintext_agent_message_and_rejects_encrypted() {
    let req: ResponsesRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "input": [{
            "type": "agent_message",
            "id": "am_1",
            "author": "/root",
            "recipient": "/root/worker",
            "content": [{"type": "input_text", "text": "Reply OK"}]
        }]
    }))
    .unwrap();

    let chat = responses_to_chat(&req).expect("plaintext agent_message converts");
    assert_eq!(chat.messages.len(), 1);
    match &chat.messages[0] {
        ChatMessage::User {
            content: MessageContent::Text(text),
            ..
        } => {
            assert!(text.contains("Sender: /root"), "{text}");
            assert!(text.contains("Recipient: /root/worker"), "{text}");
            assert!(text.ends_with("Reply OK"), "{text}");
        }
        other => panic!("expected user text message, got {other:?}"),
    }

    let encrypted: ResponsesRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "input": [{
            "type": "agent_message",
            "author": "/root",
            "recipient": "/root/worker",
            "content": [{"type": "encrypted_content", "encrypted_content": "opaque"}]
        }]
    }))
    .unwrap();
    let err = responses_to_chat(&encrypted).expect_err("encrypted agent_message must fail");
    assert_eq!(err.code(), "unsupported_content_part");
}

#[test]
fn glm54_responses_conversion_refuses_effort_none_and_maps_other_levels() {
    for model in ["zai-org/GLM-5.4", "org/GLM_LOOP"] {
        let none_req: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": model,
            "input": "hi",
            "reasoning": {"effort": "none"}
        }))
        .unwrap();
        let err = responses_to_chat(&none_req).expect_err("GLM-5.4 must reject effort none");
        assert_eq!(err.code(), "reasoning_effort_not_allowed", "{model}");
        assert!(
            err.to_string().contains("invalid reasoning.effort"),
            "{model}: {err}"
        );

        for (effort, expected) in [("minimal", "low"), ("medium", "high"), ("xhigh", "max")] {
            let req: ResponsesRequest = serde_json::from_value(serde_json::json!({
                "model": model,
                "input": "hi",
                "reasoning": {"effort": effort}
            }))
            .unwrap();
            let chat = responses_to_chat(&req).expect("mapped GLM-5.4 effort converts");
            assert_eq!(
                chat.reasoning_effort.as_deref(),
                Some(expected),
                "{model} {effort}"
            );
        }
    }
}

fn tool_loop_requests(images: bool, part_bytes: usize, turns: usize) -> Vec<ResponsesRequest> {
    tool_loop_requests_with(false, images, part_bytes, turns)
}

fn tool_loop_requests_with(
    system: bool,
    images: bool,
    part_bytes: usize,
    turns: usize,
) -> Vec<ResponsesRequest> {
    let text = format!("data:image/jpeg;base64,{}", "A".repeat(part_bytes));
    let part = if images {
        serde_json::json!({"type": "input_image", "image_url": text})
    } else {
        serde_json::json!({"type": "input_text", "text": text})
    };
    let mut content =
        vec![serde_json::json!({"type": "input_text", "text": "What do these four show?"})];
    content.extend(vec![part; 4]);
    let mut input = Vec::new();
    if system {
        input.push(serde_json::json!({"type": "message", "role": "developer",
            "content": [{"type": "input_text", "text": "Use the lookup tool."}]}));
    }
    input.push(serde_json::json!({"type": "message", "role": "user", "content": content}));
    let mut requests = Vec::new();
    for turn in 0..turns {
        let mut request = items_request("test-model", serde_json::Value::Array(input.clone()));
        if system {
            request.instructions = Some("Answer in one line.".to_string());
        }
        requests.push(request);
        input.push(
            serde_json::json!({"type": "function_call", "call_id": format!("call_{turn}"),
            "name": "lookup", "arguments": "{}"}),
        );
        input.push(serde_json::json!({"type": "function_call_output",
            "call_id": format!("call_{turn}"), "output": "done"}));
    }
    requests
}

#[test]
fn a_tool_loop_turn_folds_the_new_items_alone() {
    const IMAGE_TEXT: usize = 4 << 20;
    let requests = tool_loop_requests(true, IMAGE_TEXT, 5);

    let mut folded = FoldedInput::default();
    for request in &requests {
        let whole = responses_to_chat_with_tools(request, Some(&[])).expect("the whole road");
        let kept =
            responses_to_chat_in_tool_loop(request, &[], &mut folded).expect("the kept road");
        assert_eq!(
            serde_json::to_value(&whole).expect("a chat request"),
            serde_json::to_value(&kept).expect("a chat request"),
        );
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_tool_loop_turn_behind_the_first_copies_no_image_text_again() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    const IMAGE_TEXT: usize = 4 << 20;
    let requests = tool_loop_requests(true, IMAGE_TEXT, 5);

    for turns in [1_usize, 5] {
        let whole = bytes_allocated_during(|| {
            for request in requests.iter().take(turns) {
                drop(responses_to_chat_with_tools(request, Some(&[])).expect("the whole road"));
            }
        });
        let mut folded = FoldedInput::default();
        let kept = bytes_allocated_during(|| {
            for request in requests.iter().take(turns) {
                drop(
                    responses_to_chat_in_tool_loop(request, &[], &mut folded)
                        .expect("the kept road"),
                );
            }
        });
        if turns > 1 {
            // Four image texts a turn behind the first on the whole road.
            assert!(
                whole >= kept + (turns as u64 - 1) * 4 * IMAGE_TEXT as u64,
                "whole {whole}, kept {kept}"
            );
        }
    }
}

#[test]
fn a_tool_loop_without_an_image_keeps_no_list() {
    let requests = tool_loop_requests(false, 1 << 20, 5);

    let mut folded = FoldedInput::default();
    for request in &requests {
        let whole = responses_to_chat_with_tools(request, Some(&[])).expect("the conversion");
        let in_loop =
            responses_to_chat_in_tool_loop(request, &[], &mut folded).expect("the loop's turn");
        assert_eq!(
            serde_json::to_value(&whole).expect("a chat request"),
            serde_json::to_value(&in_loop).expect("a chat request"),
        );
        assert!(folded.messages.is_empty(), "the loop keeps a message");
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_tool_loop_without_an_image_allocates_as_whole_conversions_do() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let requests = tool_loop_requests(false, 1 << 20, 5);

    let whole = bytes_allocated_during(|| {
        for request in &requests {
            drop(responses_to_chat_with_tools(request, Some(&[])).expect("the conversion"));
        }
    });
    let mut folded = FoldedInput::default();
    let in_loop = bytes_allocated_during(|| {
        for request in &requests {
            drop(
                responses_to_chat_in_tool_loop(request, &[], &mut folded).expect("the loop's turn"),
            );
        }
    });
    assert_eq!(
        whole, in_loop,
        "five turns without an image allocate what five whole conversions allocate"
    );
}

#[test]
fn a_tool_loop_turn_with_instructions_folds_as_the_whole_conversion() {
    let requests = tool_loop_requests_with(true, true, 1 << 10, 4);

    let mut folded = FoldedInput::default();
    for request in &requests {
        let whole = serde_json::to_value(
            responses_to_chat_with_tools(request, Some(&[])).expect("the whole road"),
        )
        .expect("a chat request");
        let kept = serde_json::to_value(
            responses_to_chat_in_tool_loop(request, &[], &mut folded).expect("the kept road"),
        )
        .expect("a chat request");
        assert_eq!(whole["messages"][0]["role"], "system", "{whole}");
        assert_eq!(whole, kept);
    }
    assert!(!folded.messages.is_empty(), "the loop kept no list");
}

#[tokio::test]
async fn a_gpt_oss_responses_request_hands_its_template_the_effort_in_three_tiers() {
    use crate::routers::grpc::regular::stages::testing::effort_prompt_of;

    for (effort, tier) in [
        (ReasoningEffort::None, "low"),
        (ReasoningEffort::Minimal, "low"),
        (ReasoningEffort::Low, "low"),
        (ReasoningEffort::Medium, "medium"),
        (ReasoningEffort::High, "high"),
        (ReasoningEffort::Xhigh, "high"),
        (ReasoningEffort::Max, "high"),
    ] {
        let request: ResponsesRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": "weather?", "reasoning": {"effort": effort.as_str()}
        }))
        .expect("a responses request");
        let chat = responses_to_chat(&request).expect("the request converts");
        assert_eq!(effort_prompt_of(chat, "gpt_oss").await, tier, "{effort:?}");
    }
}

/// A tool loop over a message with no image whose requests come back behind
/// each turn folds the items the last turn appended alone: a turn behind the
/// first copies none of the four texts again, by the allocator's own count of
/// the calling thread, and each request equals the whole conversion.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_text_tool_loop_whose_requests_come_back_folds_the_new_items_alone() {
    use std::sync::Arc;

    use crate::routers::grpc::testing::bytes_allocated_during;

    const TEXT: usize = 1 << 20;
    let requests = tool_loop_requests(false, TEXT, 5);

    let mut folded = FoldedInput::default();
    for (turn, request) in requests.iter().enumerate() {
        let whole = responses_to_chat_with_tools(request, Some(&[])).expect("the whole road");
        let item_indices = identity_indices(request);
        let mut sent = None;
        let bytes = bytes_allocated_during(|| {
            sent = Some(
                responses_to_chat_in_tool_loop_mapped(
                    request,
                    &[],
                    &mut folded,
                    &item_indices,
                    profile_of(request),
                )
                .expect("the loop's turn"),
            );
        });
        let (sent, indices) = sent.expect("a request");
        let sent = Arc::new(sent);
        let indices = Arc::new(indices);
        assert_eq!(
            serde_json::to_value(&whole).expect("a chat request"),
            serde_json::to_value(&*sent).expect("a chat request"),
        );
        if turn > 0 {
            assert!(bytes < TEXT as u64, "turn {turn} allocates {bytes} bytes");
        }
        folded.take_back(sent, indices);
    }
}
