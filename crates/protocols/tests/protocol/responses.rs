//! Protocol-surface roundtrip tests for the OpenAI Responses API types.

use openai_protocol::{
    common::{
        to_value_exact, ContextManagementType, Detail, GenerationRequest, PromptCacheRetention,
        ToolChoice as ChatToolChoice, ToolChoiceValue as ChatToolChoiceValue, ToolReference,
    },
    responses::*,
    validated::Normalizable,
};
use serde_json::json;
use validator::Validate;

#[test]
fn function_result_only_continuation_validates_with_stored_response() {
    for stream in [false, true] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "test-model",
            "previous_response_id": "resp_previous",
            "stream": stream,
            "input": [{
                "type": "function_call_output", "call_id": "call_weather",
                "output": "{\"temperature_f\":72}"
            }]
        }))
        .unwrap();
        request.validate().unwrap();
    }
}

#[test]
fn function_result_only_continuation_validates_with_conversation() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "conversation": "conv_weather",
        "input": [{"type": "function_call_output", "call_id": "call_weather", "output": "sunny"}]
    }))
    .unwrap();
    request.validate().unwrap();
}

#[test]
fn stateless_function_history_validates_without_new_user_message() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "store": false,
        "input": [
            {"role": "user", "content": "What is the weather?"},
            {"type": "reasoning", "id": "rs_weather", "summary": []},
            {"type": "function_call", "call_id": "call_weather", "name": "weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_weather", "output": "sunny"}
        ]
    }))
    .unwrap();
    request.validate().unwrap();
}

#[test]
fn tool_continuation_keeps_other_input_and_cross_field_validation() {
    for input in [
        json!(""),
        json!([]),
        json!([{"role": "user", "content": ""}]),
    ] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "test-model", "previous_response_id": "resp_previous", "input": input
        }))
        .unwrap();
        assert!(request.validate().is_err());
    }
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "previous_response_id": "resp_previous", "conversation": "conv_weather",
        "input": [{"type": "function_call_output", "call_id": "call_weather", "output": "sunny"}]
    }))
    .unwrap();
    assert!(request.validate().is_err());
    assert!(serde_json::from_value::<ResponsesRequest>(json!({
        "model": "test-model", "previous_response_id": "resp_previous",
        "input": [{"type": "function_call_output", "call_id": "call_weather"}]
    }))
    .is_err());
}

#[test]
fn stateless_function_replay_preserves_namespace_and_content_part_output() {
    let call = json!({
        "type":"function_call", "call_id":"call_test", "name":"lookup",
        "namespace":"weather", "arguments":"{}", "status":"completed"
    });
    let input: ResponseInputOutputItem = serde_json::from_value(call.clone()).unwrap();
    let output: ResponseOutputItem = serde_json::from_value(call.clone()).unwrap();
    assert_eq!(serde_json::to_value(input).unwrap(), call);
    assert_eq!(serde_json::to_value(output).unwrap(), call);
    for result in [
        json!("sunny"),
        json!([{"type":"input_text", "text":"sunny"}]),
        json!(""),
        json!([]),
    ] {
        let value = json!({"type":"function_call_output", "call_id":"call_test", "output":result});
        let item: ResponseInputOutputItem = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(item).unwrap(), value);
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model":"test-model", "input":[{"role":"user", "content":"weather"}, call.clone(), value], "store":false
        }))
        .unwrap();
        request.validate().unwrap();
    }
}

#[test]
fn text_only_function_output_projection_preserves_order_and_rejects_media() {
    let output: StringOrContentParts = serde_json::from_value(json!([
        {"type":"input_text", "text":"first"}, {"type":"input_text", "text":"second"}
    ]))
    .unwrap();
    assert_eq!(output.to_text_only().unwrap(), "firstsecond");
    let value = json!([{"type":"input_image", "image_url":"data:image/png;base64,AA=="}]);
    let output: StringOrContentParts = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(&output).unwrap(), value);
    assert!(output
        .to_text_only()
        .unwrap_err()
        .contains("\"input_image\""));
}

#[test]
fn namespaced_function_choice_preserves_identity_and_validates_membership() {
    let tools = json!([
        {"type":"namespace", "name":"weather", "description":"Weather tools", "tools":[
            {"type":"function", "name":"lookup", "description":"Look up weather", "parameters":{"type":"object"}}
        ]},
        {"type":"function", "name":"lookup", "description":"Top-level lookup", "parameters":{"type":"object"}}
    ]);
    for selection in [
        json!({"type":"function", "name":"lookup", "namespace":"weather"}),
        json!({"type":"function", "function":{"name":"lookup"}, "namespace":"weather"}),
    ] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model":"test-model", "input":"weather", "tools":tools,
            "tool_choice":selection, "store":false
        }))
        .unwrap();
        request.validate().unwrap();
        let choice = request.tool_choice.as_ref().unwrap();
        assert_eq!(
            serde_json::to_value(choice).unwrap(),
            json!({
                "type":"function", "name":"lookup", "namespace":"weather"
            })
        );
        match choice.to_chat_tool_choice() {
            ChatToolChoice::Function { function, .. } => {
                assert_eq!(function.name, "weather.lookup");
            }
            other => panic!("expected Function, got {other:?}"),
        }
    }
    for (namespace, name) in [("missing", "lookup"), ("weather", "missing")] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model":"test-model", "input":"weather", "tools":tools,
            "tool_choice":{"type":"function", "name":name, "namespace":namespace}
        }))
        .unwrap();
        assert!(request.validate().is_err());
    }
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model":"test-model", "input":"weather", "tools":[tools[0].clone()],
        "tool_choice":{"type":"function", "name":"lookup"}
    }))
    .unwrap();
    assert!(
        request.validate().is_err(),
        "a namespace member must not match an unqualified selection"
    );
}

#[test]
fn web_search_external_access_round_trips_explicit_false() {
    for enabled in [true, false] {
        let value = json!({"type":"web_search", "external_web_access":enabled});
        let tool: ResponseTool = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(tool).unwrap(), value);
    }
    let tool: ResponseTool = serde_json::from_value(json!({"type":"web_search"})).unwrap();
    assert_eq!(
        serde_json::to_value(tool).unwrap(),
        json!({"type":"web_search"})
    );
    assert!(serde_json::from_value::<ResponseTool>(
        json!({"type":"web_search", "external_web_access":"false"})
    )
    .is_err());
}

#[test]
fn summary_text_content_round_trips_spec_shape() {
    // Spec: `summary: array of SummaryTextContent { text, type: "summary_text" }`.
    let item: ResponseOutputItem = serde_json::from_value(json!({
        "type": "reasoning",
        "id": "r_1",
        "summary": [{"text": "step 1", "type": "summary_text"}],
        "content": [],
        "status": "completed",
    }))
    .expect("spec-shape reasoning should deserialize");

    match &item {
        ResponseOutputItem::Reasoning { summary, .. } => {
            assert_eq!(summary.len(), 1);
            match &summary[0] {
                SummaryTextContent::SummaryText { text } => {
                    assert_eq!(text, "step 1");
                }
            }
        }
        _ => panic!("expected Reasoning variant"),
    }

    let v = serde_json::to_value(&item).expect("serialize");
    assert_eq!(
        v["summary"],
        json!([{"text": "step 1", "type": "summary_text"}])
    );
}

#[test]
fn reasoning_items_preserve_empty_summary_arrays() {
    let output_payload = json!({
        "type": "reasoning",
        "id": "r_empty",
        "summary": [],
        "content": [],
        "status": "completed",
    });
    let output_item: ResponseOutputItem = serde_json::from_value(output_payload.clone())
        .expect("output reasoning item with empty summary should deserialize");
    let serialized = serde_json::to_value(&output_item).expect("serialize output reasoning");
    assert_eq!(serialized, output_payload);

    let input_payload = json!({
        "type": "reasoning",
        "id": "r_input_empty",
        "summary": []
    });
    let input_item: ResponseInputOutputItem = serde_json::from_value(input_payload.clone())
        .expect("input reasoning item with empty summary should deserialize");
    let serialized = serde_json::to_value(&input_item).expect("serialize input reasoning");
    assert_eq!(serialized, input_payload);
}

/// A Response's `conversation` is the public API's object, `{"id": ...}`: a
/// Response carrying it parses and writes it back, and one carrying the bare
/// id the crate wrote before still parses and writes the object.
#[test]
fn a_response_reads_its_conversation_as_an_object_or_a_bare_id() {
    for conversation in [json!({"id": "conv_1"}), json!("conv_1")] {
        let response: ResponsesResponse = serde_json::from_value(json!({
            "id": "resp_conv",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "error": null,
            "incomplete_details": null,
            "instructions": null,
            "max_output_tokens": null,
            "model": "gpt-5.4",
            "output": [],
            "parallel_tool_calls": true,
            "previous_response_id": null,
            "reasoning": null,
            "store": true,
            "temperature": 1.0,
            "text": {"format": {"type": "text"}},
            "tool_choice": "auto",
            "tools": [],
            "top_p": 1.0,
            "truncation": "disabled",
            "usage": null,
            "user": null,
            "metadata": {},
            "conversation": conversation
        }))
        .unwrap_or_else(|e| panic!("conversation {conversation}: {e}"));
        assert_eq!(response.conversation.as_deref(), Some("conv_1"));
        let written = serde_json::to_value(&response).expect("serialize the response");
        assert_eq!(written["conversation"], json!({"id": "conv_1"}));
    }
}

/// The public API writes a reasoning item as `{id, type, summary,
/// encrypted_content}`, often with no `content`, which it does not require:
/// such an item parses with no content, alone and in a Response's output, and
/// is written back with an empty `content`, as the gateway writes its own.
#[test]
fn a_reasoning_output_item_without_content_parses() {
    let hosted = json!({
        "type": "reasoning",
        "id": "rs_hosted",
        "summary": [{"type": "summary_text", "text": "Weighing the options."}],
        "encrypted_content": "gAAAAB-opaque"
    });
    let item: ResponseOutputItem =
        serde_json::from_value(hosted.clone()).expect("a reasoning item without content parses");
    let written = serde_json::to_value(&item).expect("serialize the reasoning item");
    assert_eq!(written["content"], json!([]), "{written}");
    assert_eq!(written["summary"], hosted["summary"], "{written}");
    assert_eq!(written["encrypted_content"], hosted["encrypted_content"]);

    let response: ResponsesResponse = serde_json::from_value(json!({
        "id": "resp_reasoning",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "error": null,
        "incomplete_details": null,
        "instructions": null,
        "max_output_tokens": null,
        "model": "gpt-5.4",
        "output": [hosted],
        "parallel_tool_calls": true,
        "previous_response_id": null,
        "reasoning": null,
        "store": true,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": null,
        "user": null,
        "metadata": {}
    }))
    .expect("a Response carrying a reasoning item without content parses");
    assert_eq!(response.output.len(), 1);
}

#[test]
fn legacy_vec_string_summary_fails_to_deserialize() {
    let legacy = r#"{"type":"reasoning","id":"r_x","summary":["text"]}"#;
    let result: Result<ResponseInputOutputItem, _> = serde_json::from_str(legacy);
    assert!(
        result.is_err(),
        "legacy Vec<String> summary must no longer deserialize"
    );
}

/// The public API's reasoning config takes `mode`, `context` and the
/// deprecated `generate_summary` beside `effort` and `summary`: a request
/// carrying them writes them back for the upstream as sent, a mode the spec
/// does not list included, since its `mode` is an open string.
#[test]
fn a_responses_reasoning_config_keeps_its_mode_context_and_generate_summary() {
    for mode in ["pro", "a-mode-the-spec-does-not-list"] {
        let reasoning = json!({
            "effort": "high",
            "summary": "auto",
            "mode": mode,
            "context": "all_turns",
            "generate_summary": "concise"
        });
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5.6", "input": "think it through", "reasoning": reasoning.clone()
        }))
        .unwrap_or_else(|e| panic!("mode {mode}: {e}"));
        let written = serde_json::to_value(&request).expect("serialize the request");
        assert_eq!(written["reasoning"], reasoning, "mode {mode}");
    }
}

#[test]
fn test_responses_request_omitted_top_p_deserializes_to_none() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": "hello"
    }))
    .expect("request should deserialize");

    assert_eq!(request.top_p, None);

    let serialized = serde_json::to_value(&request).expect("request should serialize");
    assert!(serialized.get("top_p").is_none());
}

#[test]
fn test_responses_request_null_top_p_deserializes_to_none() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": "hello",
        "top_p": null
    }))
    .expect("request should deserialize");

    assert_eq!(request.top_p, None);

    let serialized = serde_json::to_value(&request).expect("request should serialize");
    assert!(serialized.get("top_p").is_none());
}

#[test]
fn test_responses_request_explicit_top_p_preserved() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": "hello",
        "top_p": 0.9
    }))
    .expect("request should deserialize");

    assert_eq!(request.top_p, Some(0.9));
}

/// The public API's function tool takes `async`, `defer_loading`,
/// `output_schema` and `allowed_callers` beside the function object's own
/// keys: a request declaring them parses and writes them back for the upstream
/// as sent, the chat template's copy leaves them out, and a key outside the
/// spec is still refused. A custom tool takes `async` and `allowed_callers`
/// too.
#[test]
fn a_function_tool_keeps_the_public_apis_tool_keys() {
    let tool = json!({
        "type": "function",
        "name": "lookup",
        "parameters": {"type": "object", "properties": {}},
        "strict": true,
        "async": true,
        "defer_loading": true,
        "output_schema": {"type": "object"},
        "allowed_callers": ["direct", "programmatic"]
    });
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.6", "input": "hi", "tools": [tool.clone()]
    }))
    .expect("a function tool with the spec's tool keys parses");
    assert_eq!(serde_json::to_value(&request).unwrap()["tools"][0], tool);
    let Some(ResponseTool::Function(function_tool)) =
        request.tools.as_deref().and_then(<[_]>::first)
    else {
        panic!("a function tool: {:?}", request.tools);
    };
    assert!(function_tool.chat_function().extra.is_empty());

    let refused = serde_json::from_value::<ResponsesRequest>(json!({
        "model": "gpt-5.6", "input": "hi",
        "tools": [{"type": "function", "name": "lookup", "parameters": null, "not_a_tool_key": 1}]
    }));
    assert!(refused.is_err(), "a key outside the spec is refused");

    let custom =
        json!({"type": "custom", "name": "shell", "async": false, "allowed_callers": ["direct"]});
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.6", "input": "hi", "tools": [custom.clone()]
    }))
    .expect("a custom tool with async and allowed_callers parses");
    assert_eq!(serde_json::to_value(&request).unwrap()["tools"][0], custom);
}

#[test]
fn test_require_approval_string_round_trip() {
    let tool: McpTool = serde_json::from_value(json!({
        "server_label": "deepwiki",
        "require_approval": "never"
    }))
    .expect("mcp tool should deserialize");

    assert_eq!(
        tool.require_approval,
        Some(RequireApproval::Mode(RequireApprovalMode::Never))
    );

    let serialized = serde_json::to_value(&tool).expect("mcp tool should serialize");
    assert_eq!(serialized["require_approval"], json!("never"));
}

#[test]
fn test_require_approval_object_round_trip() {
    let tool: McpTool = serde_json::from_value(json!({
        "server_label": "deepwiki",
        "require_approval": {
            "always": null,
            "never": {
                "tool_names": ["ask_question", "read_wiki_structure"],
                "read_only": null
            }
        }
    }))
    .expect("mcp tool should deserialize");

    assert_eq!(
        tool.require_approval,
        Some(RequireApproval::Rules(RequireApprovalRules {
            always: None,
            never: Some(RequireApprovalFilter {
                tool_names: Some(vec![
                    "ask_question".to_string(),
                    "read_wiki_structure".to_string()
                ]),
                read_only: None,
            }),
        }))
    );

    let serialized = serde_json::to_value(&tool).expect("mcp tool should serialize");
    assert_eq!(
        serialized["require_approval"],
        json!({
            "never": {
                "tool_names": ["ask_question", "read_wiki_structure"]
            }
        })
    );
}

#[test]
fn test_include_field_web_search_call_variants_round_trip() {
    let fields: Vec<IncludeField> = serde_json::from_value(json!([
        "web_search_call.action.sources",
        "web_search_call.results",
    ]))
    .expect("include fields should deserialize");

    assert_eq!(
        fields,
        vec![
            IncludeField::WebSearchCallActionSources,
            IncludeField::WebSearchCallResults,
        ]
    );

    let serialized = serde_json::to_value(&fields).expect("include fields should serialize");
    assert_eq!(
        serialized,
        json!(["web_search_call.action.sources", "web_search_call.results"])
    );
}

#[test]
fn test_file_search_tool_round_trip() {
    // Spec fixture (openai-responses-api-spec.md §tools): `file_search` with
    // vector_store_ids, compound filter, and ranking_options incl. hybrid_search,
    // ranker enum, and score_threshold.
    let payload = json!({
        "type": "file_search",
        "vector_store_ids": ["vs_1234567890"],
        "max_num_results": 20,
        "filters": {
            "type": "and",
            "filters": [
                {"type": "eq", "key": "region", "value": "us-east-1"},
                {"type": "in", "key": "tag", "value": ["alpha", "beta"]}
            ]
        },
        "ranking_options": {
            "ranker": "default-2024-11-15",
            "score_threshold": 0.5,
            "hybrid_search": {"embedding_weight": 0.7, "text_weight": 0.3}
        }
    });

    let tool: ResponseTool =
        serde_json::from_value(payload.clone()).expect("file_search tool should deserialize");
    assert!(matches!(tool, ResponseTool::FileSearch(_)));

    let serialized = serde_json::to_value(&tool).expect("file_search tool should serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_file_search_tool_round_trip_hybrid_weights_omitted() {
    // Spec (openai-responses-api-spec.md §tools): `embedding_weight` and
    // `text_weight` are optional. When omitted they must deserialize to
    // `None` and be absent again on re-serialization (absent→None→absent).
    let payload = json!({
        "type": "file_search",
        "vector_store_ids": ["vs_1234567890"],
        "ranking_options": {
            "hybrid_search": {}
        }
    });

    let tool: ResponseTool = serde_json::from_value(payload.clone())
        .expect("file_search tool with empty hybrid_search should deserialize");
    match &tool {
        ResponseTool::FileSearch(fs) => {
            let ranking = fs
                .ranking_options
                .as_ref()
                .expect("ranking_options should be present");
            let hybrid = ranking
                .hybrid_search
                .as_ref()
                .expect("hybrid_search should be present");
            assert!(hybrid.embedding_weight.is_none());
            assert!(hybrid.text_weight.is_none());
        }
        other => panic!("expected FileSearch variant, got {other:?}"),
    }

    let serialized = serde_json::to_value(&tool).expect("file_search tool should serialize");
    assert_eq!(serialized, payload);
}

/// The preview web search tool as the public API declares it: the dated
/// `web_search_preview_2025_03_11` type reads as the preview tool and is
/// written under the canonical `web_search_preview`, and the tool's
/// `search_content_types` is kept.
#[test]
fn the_web_search_preview_tool_takes_its_dated_type_and_content_types() {
    for tool_type in ["web_search_preview", "web_search_preview_2025_03_11"] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-4o",
            "input": "news today",
            "tools": [{
                "type": tool_type,
                "search_context_size": "low",
                "search_content_types": ["text", "image"]
            }]
        }))
        .unwrap_or_else(|e| panic!("{tool_type}: {e}"));
        let written = serde_json::to_value(&request).expect("serialize the request");
        assert_eq!(
            written["tools"][0],
            json!({
                "type": "web_search_preview",
                "search_context_size": "low",
                "search_content_types": ["text", "image"]
            }),
            "{tool_type}"
        );
    }
}

// ------------------------------------------------------------------
// T3: non-preview web_search tool + WebSearchCall.results
// ------------------------------------------------------------------

/// Spec fixture (openai-responses-api-spec.md §tools line 439):
/// `{ type: "web_search" | "web_search_2025_08_26", filters? { allowed_domains? },
/// return_token_budget?: "default"|"unlimited", search_context_size?: "low"|"medium"|"high",
/// user_location? }`. Covers the canonical tag, the versioned alias, and full-field nested shape.
#[test]
fn test_web_search_tool_round_trip() {
    let payload = json!({
        "type": "web_search",
        "filters": {"allowed_domains": ["example.com", "rust-lang.org"]},
        "return_token_budget": "default",
        "search_context_size": "high",
        "user_location": {
            "type": "approximate",
            "city": "San Francisco",
            "country": "US",
            "region": "California",
            "timezone": "America/Los_Angeles"
        }
    });
    let tool: ResponseTool =
        serde_json::from_value(payload.clone()).expect("web_search tool should deserialize");
    assert!(matches!(tool, ResponseTool::WebSearch(_)));
    assert_eq!(
        serde_json::to_value(&tool).expect("web_search tool should serialize"),
        payload
    );

    // Versioned alias deserializes into the same variant (canonical serialization re-tested above).
    let alias: ResponseTool = serde_json::from_value(json!({"type": "web_search_2025_08_26"}))
        .expect("web_search_2025_08_26 alias should deserialize");
    assert!(matches!(alias, ResponseTool::WebSearch(_)));
}

#[test]
fn test_web_search_response_tool_echo_accepts_return_token_budget() {
    let payload = json!({
        "id": "resp_web_echo",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "error": null,
        "incomplete_details": null,
        "instructions": null,
        "max_output_tokens": null,
        "model": "gpt-5.4",
        "output": [],
        "parallel_tool_calls": true,
        "previous_response_id": null,
        "reasoning": null,
        "store": true,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [{
            "type": "web_search",
            "return_token_budget": "default",
            "search_context_size": "low",
            "user_location": {
                "type": "approximate",
                "city": null,
                "country": null,
                "region": null,
                "timezone": null
            }
        }],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": null,
        "user": null,
        "metadata": {}
    });

    let response: ResponsesResponse = serde_json::from_value(payload.clone())
        .expect("upstream web_search echo with return_token_budget should deserialize");
    let serialized = serde_json::to_value(&response).expect("serialize response");
    assert_eq!(
        serialized["tools"][0]["return_token_budget"],
        json!("default")
    );
}

/// A web search call as the public API writes it: a `find_in_page` action,
/// an `open_page` action without a URL or with a null one, and the
/// `incomplete` status parse and are written back as the public API writes
/// them. The `find` action this crate wrote before still reads, and is
/// written as `find_in_page`.
#[test]
fn a_web_search_call_reads_the_public_apis_actions_and_statuses() {
    let find = json!({"type": "find_in_page", "url": "https://example.com", "pattern": "price"});
    let opened = json!({"type": "open_page", "url": "https://example.com"});
    for (status, action, written_action) in [
        ("completed", find.clone(), find.clone()),
        (
            "completed",
            json!({"type": "find", "url": "https://example.com", "pattern": "price"}),
            find.clone(),
        ),
        ("completed", opened.clone(), opened.clone()),
        (
            "incomplete",
            json!({"type": "open_page"}),
            json!({"type": "open_page"}),
        ),
        (
            "completed",
            json!({"type": "open_page", "url": null}),
            json!({"type": "open_page"}),
        ),
    ] {
        let raw =
            json!({"type": "web_search_call", "id": "ws_1", "status": status, "action": action});
        let item: ResponseOutputItem =
            serde_json::from_value(raw.clone()).unwrap_or_else(|e| panic!("{raw}: {e}"));
        let written = serde_json::to_value(&item).expect("serialize the web search call");
        assert_eq!(written["action"], written_action, "{raw}");
        assert_eq!(written["status"], status, "{raw}");
    }
}

/// Acceptance: `web_search_call` output item carries an optional typed
/// `results` field populated when callers request `web_search_call.results`
/// via the top-level `include[]` array. When absent, the default wire shape
/// `{id, action, status, type}` must stay spec-byte-identical.
#[test]
fn test_web_search_call_results_round_trip() {
    let with_results = json!({
        "type": "web_search_call",
        "id": "ws_abc",
        "status": "completed",
        "action": {"type": "search", "query": "rust", "queries": ["rust"]},
        "results": [
            {"url": "https://tokio.rs", "title": "Tokio", "snippet": "rt", "score": 0.5},
            {"url": "https://async.rs"}
        ]
    });
    let item: ResponseOutputItem = serde_json::from_value(with_results.clone())
        .expect("web_search_call with results should deserialize");
    let ResponseOutputItem::WebSearchCall { results, .. } = &item else {
        panic!("expected WebSearchCall");
    };
    let results = results.as_ref().expect("results present");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].score, Some(0.5));
    assert!(results[1].title.is_none());
    assert_eq!(
        serde_json::to_value(&item).expect("web_search_call should serialize"),
        with_results
    );

    // Absent results: deserializes to None and re-serializes without the key.
    let no_results = json!({
        "type": "web_search_call",
        "id": "ws_no",
        "status": "completed",
        "action": {"type": "search"}
    });
    let bare: ResponseOutputItem = serde_json::from_value(no_results.clone())
        .expect("web_search_call without results should deserialize");
    let ResponseOutputItem::WebSearchCall { results, .. } = &bare else {
        panic!("expected WebSearchCall");
    };
    assert!(results.is_none());
    let serialized = serde_json::to_value(&bare).expect("web_search_call should serialize");
    assert_eq!(serialized, no_results);
    assert!(serialized.get("results").is_none());
}

// ------------------------------------------------------------------
// P2: new top-level ResponsesRequest fields
// ------------------------------------------------------------------

/// Acceptance: the six new top-level fields deserialize and re-serialize
/// without loss (`prompt`, `prompt_cache_key`, `prompt_cache_retention`,
/// `safety_identifier`, `stream_options`, `context_management`).
#[test]
fn test_responses_request_new_top_level_fields_round_trip() {
    let payload = json!({
        "model": "gpt-5.4",
        "input": "hello",
        "prompt": {
            "id": "pmpt_abc",
            "variables": {
                "name": "ada",
                "picture": {
                    "type": "input_image",
                    "image_url": "https://example.com/pic.png",
                    "detail": "high"
                }
            },
            "version": "1"
        },
        "prompt_cache_key": "pck-123",
        "prompt_cache_retention": "24h",
        "safety_identifier": "sid-123",
        "stream_options": { "include_obfuscation": false },
        "context_management": [{
            "type": "compaction",
            "compact_threshold": 4096
        }]
    });

    let request: ResponsesRequest =
        serde_json::from_value(payload.clone()).expect("request should deserialize");

    assert!(request.prompt.is_some());
    assert_eq!(
        request.prompt.as_ref().map(|p| p.id.as_str()),
        Some("pmpt_abc")
    );
    assert_eq!(
        request.prompt.as_ref().and_then(|p| p.version.as_deref()),
        Some("1")
    );
    assert_eq!(request.prompt_cache_key.as_deref(), Some("pck-123"));
    assert_eq!(
        request.prompt_cache_retention,
        Some(PromptCacheRetention::Duration24h)
    );
    assert_eq!(request.safety_identifier.as_deref(), Some("sid-123"));
    assert_eq!(
        request
            .stream_options
            .as_ref()
            .and_then(|s| s.include_obfuscation),
        Some(false)
    );
    let ctx = request
        .context_management
        .as_ref()
        .expect("context_management must round-trip");
    assert_eq!(ctx.len(), 1);
    assert_eq!(ctx[0].r#type, ContextManagementType::Compaction);
    assert_eq!(ctx[0].compact_threshold, Some(4096));

    // Re-serialize and confirm the wire form matches the inputs.
    let reserialized = serde_json::to_value(&request).expect("should serialize");
    assert_eq!(reserialized["prompt"]["id"], "pmpt_abc");
    assert_eq!(reserialized["prompt_cache_key"], "pck-123");
    assert_eq!(reserialized["prompt_cache_retention"], "24h");
    assert_eq!(reserialized["safety_identifier"], "sid-123");
    assert_eq!(reserialized["stream_options"]["include_obfuscation"], false);
    assert_eq!(reserialized["context_management"][0]["type"], "compaction");
    assert_eq!(
        reserialized["context_management"][0]["compact_threshold"],
        4096
    );
}

/// `prompt_cache_retention` reads the public API's `in_memory`, and the
/// hyphenated `in-memory` this crate wrote before, and writes `in_memory`.
#[test]
fn test_prompt_cache_retention_in_memory_round_trip() {
    for spelling in ["in_memory", "in-memory"] {
        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": "gpt-5.4",
            "input": "hello",
            "prompt_cache_retention": spelling
        }))
        .expect(spelling);

        assert_eq!(
            request.prompt_cache_retention,
            Some(PromptCacheRetention::InMemory),
            "{spelling}"
        );

        let reserialized = serde_json::to_value(&request).expect("should serialize");
        assert_eq!(
            reserialized["prompt_cache_retention"], "in_memory",
            "{spelling}"
        );
    }
}

/// Absent fields must stay absent on the wire (no `"prompt": null` etc.),
/// matching every other `Option<_>` field on `ResponsesRequest`.
#[test]
fn test_responses_request_new_fields_omitted_when_absent() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": "hello"
    }))
    .expect("should deserialize");

    assert!(request.prompt.is_none());
    assert!(request.prompt_cache_key.is_none());
    assert!(request.prompt_cache_retention.is_none());
    assert!(request.safety_identifier.is_none());
    assert!(request.stream_options.is_none());
    assert!(request.context_management.is_none());

    let serialized = serde_json::to_value(&request).expect("should serialize");
    for key in [
        "prompt",
        "prompt_cache_key",
        "prompt_cache_retention",
        "safety_identifier",
        "stream_options",
        "context_management",
    ] {
        assert!(
            serialized.get(key).is_none(),
            "field {key} should be skipped when absent"
        );
    }
}

// ---- P1: rich content parts + typed annotations ----

#[test]
fn content_part_input_image_roundtrip() {
    // `original` is the spec-new detail level; exercising it here
    // also covers the rest of the variant shape.
    let raw = json!({
        "type": "input_image",
        "detail": "original",
        "image_url": "https://example.com/cat.png"
    });
    let part: ResponseContentPart =
        serde_json::from_value(raw.clone()).expect("input_image should deserialize");
    match &part {
        ResponseContentPart::InputImage {
            detail,
            file_id,
            image_url,
        } => {
            assert!(matches!(detail, Some(Detail::Original)));
            assert!(file_id.is_none());
            assert_eq!(image_url.as_deref(), Some("https://example.com/cat.png"));
        }
        other => panic!("expected InputImage, got {other:?}"),
    }
    let roundtripped = serde_json::to_value(&part).unwrap();
    assert_eq!(roundtripped, raw);
}

#[test]
fn content_part_input_file_roundtrip() {
    let raw = json!({
        "type": "input_file",
        "detail": "low",
        "file_data": "BASE64DATA",
        "filename": "report.pdf"
    });
    let part: ResponseContentPart =
        serde_json::from_value(raw.clone()).expect("input_file should deserialize");
    match &part {
        ResponseContentPart::InputFile {
            detail,
            file_data,
            file_id,
            file_url,
            filename,
        } => {
            assert!(matches!(detail, Some(FileDetail::Low)));
            assert_eq!(file_data.as_deref(), Some("BASE64DATA"));
            assert!(file_id.is_none());
            assert!(file_url.is_none());
            assert_eq!(filename.as_deref(), Some("report.pdf"));
        }
        other => panic!("expected InputFile, got {other:?}"),
    }
    let roundtripped = serde_json::to_value(&part).unwrap();
    assert_eq!(roundtripped, raw);
}

/// `auto` is the public API's default file detail (`FileInputDetail`): an
/// input file part carrying it parses and writes it back, and so does a
/// request whose message holds such a part.
#[test]
fn an_input_file_with_detail_auto_round_trips() {
    let raw = json!({"type": "input_file", "detail": "auto", "file_id": "file_1"});
    let part: ResponseContentPart =
        serde_json::from_value(raw.clone()).expect("an input_file with detail auto parses");
    assert!(
        matches!(
            &part,
            ResponseContentPart::InputFile {
                detail: Some(FileDetail::Auto),
                ..
            }
        ),
        "{part:?}"
    );
    assert_eq!(serde_json::to_value(&part).unwrap(), raw);

    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [{"type": "message", "role": "user", "content": [raw.clone()]}]
    }))
    .expect("a request with an auto-detail file part parses");
    let written = serde_json::to_value(&request).unwrap();
    assert_eq!(written["input"][0]["content"][0], raw);
}

/// A prompt's file variable keeps its detail level when the request is
/// written back for an upstream, as an input file part does.
#[test]
fn a_prompt_file_variable_keeps_its_detail() {
    let variable = json!({"type": "input_file", "file_id": "file_1", "detail": "high"});
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": "summarize the document",
        "prompt": {"id": "pmpt_1", "variables": {"doc": variable.clone()}}
    }))
    .expect("a request with a file prompt variable parses");
    let written = serde_json::to_value(&request).unwrap();
    assert_eq!(written["prompt"]["variables"]["doc"], variable);
}

#[test]
fn content_part_refusal_roundtrip() {
    let raw = json!({ "type": "refusal", "refusal": "I cannot help with that." });
    let part: ResponseContentPart =
        serde_json::from_value(raw.clone()).expect("refusal should deserialize");
    match &part {
        ResponseContentPart::Refusal { refusal } => {
            assert_eq!(refusal, "I cannot help with that.");
        }
        other => panic!("expected Refusal, got {other:?}"),
    }
    let roundtripped = serde_json::to_value(&part).unwrap();
    assert_eq!(roundtripped, raw);
}

#[test]
fn content_part_output_text_with_typed_annotations() {
    let raw = json!({
        "type": "output_text",
        "text": "See [1] and [2].",
        "annotations": [
            {
                "type": "file_citation",
                "file_id": "file-abc",
                "filename": "source.pdf",
                "index": 5
            },
            {
                "type": "url_citation",
                "url": "https://example.com",
                "title": "Example",
                "start_index": 0,
                "end_index": 18
            },
            {
                "type": "container_file_citation",
                "container_id": "cntr-1",
                "file_id": "file-xyz",
                "filename": "out.txt",
                "start_index": 0,
                "end_index": 4
            },
            {
                "type": "file_path",
                "file_id": "file-gen",
                "index": 7
            }
        ]
    });
    let part: ResponseContentPart =
        serde_json::from_value(raw.clone()).expect("output_text should deserialize");
    match &part {
        ResponseContentPart::OutputText {
            text,
            annotations,
            logprobs,
        } => {
            assert_eq!(text, "See [1] and [2].");
            assert_eq!(annotations.len(), 4);
            assert!(logprobs.is_none());
            assert!(matches!(&annotations[0], Annotation::FileCitation { .. }));
            assert!(matches!(&annotations[1], Annotation::UrlCitation { .. }));
            assert!(matches!(
                &annotations[2],
                Annotation::ContainerFileCitation { .. }
            ));
            assert!(matches!(&annotations[3], Annotation::FilePath { .. }));
        }
        other => panic!("expected OutputText, got {other:?}"),
    }
    let roundtripped = serde_json::to_value(&part).unwrap();
    assert_eq!(roundtripped, raw);
}

#[test]
fn content_part_output_text_preserves_empty_annotations() {
    let raw = json!({
        "type": "output_text",
        "text": "No citations here.",
        "annotations": []
    });

    let part: ResponseContentPart =
        serde_json::from_value(raw.clone()).expect("output_text should deserialize");
    match &part {
        ResponseContentPart::OutputText { annotations, .. } => {
            assert!(annotations.is_empty());
        }
        other => panic!("expected OutputText, got {other:?}"),
    }

    let roundtripped = serde_json::to_value(&part).expect("output_text should serialize");
    assert_eq!(roundtripped, raw);
    assert_eq!(roundtripped["annotations"], json!([]));
}

#[test]
fn function_call_items_accept_missing_optional_id() {
    let input_payload = json!({
        "type": "function_call",
        "call_id": "call_123",
        "name": "lookup",
        "arguments": "{\"q\":\"rust\"}"
    });
    let input_item: ResponseInputOutputItem = serde_json::from_value(input_payload.clone())
        .expect("function_call input item without id should deserialize");
    match &input_item {
        ResponseInputOutputItem::FunctionToolCall { id, .. } => assert!(id.is_none()),
        other => panic!("expected FunctionToolCall, got {other:?}"),
    }
    assert_eq!(
        serde_json::to_value(&input_item).expect("serialize input function_call"),
        input_payload
    );

    let output_payload = json!({
        "type": "function_call",
        "call_id": "call_123",
        "name": "lookup",
        "arguments": "{\"q\":\"rust\"}",
        "status": "completed"
    });
    let output_item: ResponseOutputItem = serde_json::from_value(output_payload.clone())
        .expect("function_call output item without id should deserialize");
    match &output_item {
        ResponseOutputItem::FunctionToolCall { id, output, .. } => {
            assert!(id.is_none());
            assert!(output.is_none());
        }
        other => panic!("expected FunctionToolCall, got {other:?}"),
    }
    assert_eq!(
        serde_json::to_value(&output_item).expect("serialize output function_call"),
        output_payload
    );

    let function_output_payload = json!({
        "type": "function_call_output",
        "call_id": "call_123",
        "output": "done"
    });
    let function_output_item: ResponseInputOutputItem =
        serde_json::from_value(function_output_payload.clone())
            .expect("function_call_output input item without id should deserialize");
    match &function_output_item {
        ResponseInputOutputItem::FunctionCallOutput { id, .. } => assert!(id.is_none()),
        other => panic!("expected FunctionCallOutput, got {other:?}"),
    }
    assert_eq!(
        serde_json::to_value(&function_output_item).expect("serialize input function_call_output"),
        function_output_payload
    );
}

#[test]
fn content_part_unknown_type_fails_fast() {
    // Previously `#[serde(other)] Unknown` silently swallowed unknown
    // types; P1 removes that arm so spec-invalid payloads fail cleanly.
    let raw = json!({ "type": "totally_made_up", "text": "x" });
    let err = serde_json::from_value::<ResponseContentPart>(raw)
        .expect_err("unknown content-part type must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("totally_made_up") || msg.contains("unknown variant"),
        "error should mention the unknown variant, got: {msg}"
    );
}

// ------------------------------------------------------------------
// P5: ResponseInputOutputItem fail-fast on unknown `type` discriminator
//
// `ResponseInputOutputItem` is `#[serde(tag = "type")]` with a single
// `#[serde(untagged)] SimpleInputMessage` fallback. Before P5, that
// fallback accepted any `{role, content, type: "<anything>"}` payload
// because `type` was `Option<String>`. The spec (EasyInputMessage.type)
// constrains `type` to absent or `"message"`, so P5 replaces the loose
// `Option<String>` with `Option<SimpleInputMessageTypeTag>` — unknown
// discriminators must now return a deserialize error (→ 400).
// ------------------------------------------------------------------

#[test]
fn input_item_unknown_type_fails_fast() {
    // Spec-invalid discriminator must NOT silently fall into
    // SimpleInputMessage. Previously `type: "totally_made_up"` deserialized
    // cleanly because `r#type` was `Option<String>`.
    let raw = json!({
        "type": "totally_made_up",
        "role": "user",
        "content": "hello"
    });
    let err = serde_json::from_value::<ResponseInputOutputItem>(raw)
        .expect_err("unknown input-item type must fail");
    let msg = err.to_string();
    assert!(
        !msg.is_empty(),
        "deserialize error must carry a message, got empty: {msg}"
    );
}

#[test]
fn simple_input_message_without_type_still_deserializes() {
    // Per spec, `EasyInputMessage.type` is optional. Omitting it must
    // continue to route to the untagged SimpleInputMessage variant.
    let raw = json!({
        "role": "user",
        "content": "hello"
    });
    let item: ResponseInputOutputItem =
        serde_json::from_value(raw).expect("missing type must still deserialize");
    match item {
        ResponseInputOutputItem::SimpleInputMessage {
            role,
            content,
            r#type,
            ..
        } => {
            assert_eq!(role, "user");
            assert!(matches!(content, StringOrContentParts::String(ref s) if s == "hello"));
            assert!(r#type.is_none(), "absent type must deserialize as None");
        }
        other => panic!("expected SimpleInputMessage, got {other:?}"),
    }
}

#[test]
fn simple_input_message_with_type_message_deserializes() {
    // Per spec, `type: "message"` is the only non-null value permitted on
    // EasyInputMessage. Round-trip it intact.
    let raw = json!({
        "type": "message",
        "role": "user",
        "content": "hi"
    });
    let item: ResponseInputOutputItem =
        serde_json::from_value(raw.clone()).expect("`type: message` must deserialize");
    match &item {
        ResponseInputOutputItem::SimpleInputMessage { r#type, .. } => {
            assert_eq!(*r#type, Some(SimpleInputMessageTypeTag::Message));
        }
        other => panic!("expected SimpleInputMessage, got {other:?}"),
    }
    // Serializes back to the same wire bytes (canonical shape).
    let roundtripped = serde_json::to_value(&item).expect("serialize");
    assert_eq!(roundtripped, raw);
}

// ------------------------------------------------------------------
// P7: ResponsesToolChoice round-trip tests (all 8 spec variants)
// ------------------------------------------------------------------

/// Options: `"none"` | `"auto"` | `"required"` deserialize as bare strings
/// and re-serialize identically.
#[test]
fn responses_tool_choice_options_round_trip() {
    for (payload, expected) in [
        (json!("none"), ToolChoiceOptions::None),
        (json!("auto"), ToolChoiceOptions::Auto),
        (json!("required"), ToolChoiceOptions::Required),
    ] {
        let choice: ResponsesToolChoice =
            serde_json::from_value(payload.clone()).expect("options string should deserialize");
        match &choice {
            ResponsesToolChoice::Options(opt) => assert_eq!(opt, &expected),
            other => panic!("expected Options, got {other:?}"),
        }
        let reserialized = serde_json::to_value(&choice).expect("serialize");
        assert_eq!(reserialized, payload);
    }
}

/// Types: `{"type": "<built-in>"}` for every hosted tool the spec enumerates.
#[test]
fn responses_tool_choice_types_round_trip() {
    for (payload, expected) in [
        (
            json!({"type": "file_search"}),
            BuiltInToolChoiceType::FileSearch,
        ),
        (
            json!({"type": "web_search"}),
            BuiltInToolChoiceType::WebSearch,
        ),
        (
            json!({"type": "web_search_preview"}),
            BuiltInToolChoiceType::WebSearchPreview,
        ),
        (
            json!({"type": "web_search_preview_2025_03_11"}),
            BuiltInToolChoiceType::WebSearchPreview20250311,
        ),
        (
            json!({"type": "image_generation"}),
            BuiltInToolChoiceType::ImageGeneration,
        ),
        (json!({"type": "computer"}), BuiltInToolChoiceType::Computer),
        (
            json!({"type": "computer_use_preview"}),
            BuiltInToolChoiceType::ComputerUsePreview,
        ),
        (
            json!({"type": "computer_use"}),
            BuiltInToolChoiceType::ComputerUse,
        ),
        (
            json!({"type": "code_interpreter"}),
            BuiltInToolChoiceType::CodeInterpreter,
        ),
    ] {
        let choice: ResponsesToolChoice =
            serde_json::from_value(payload.clone()).expect("types object should deserialize");
        match &choice {
            ResponsesToolChoice::Types { tool_type } => assert_eq!(tool_type, &expected),
            other => panic!("expected Types, got {other:?}"),
        }
        let reserialized = serde_json::to_value(&choice).expect("serialize");
        assert_eq!(reserialized, payload);
    }
}

/// Function: `{"type": "function", "name": "..."}` — spec-canonical flat
/// shape round-trips unchanged.
#[test]
fn responses_tool_choice_function_round_trip() {
    let payload = json!({"type": "function", "name": "get_weather"});
    let choice: ResponsesToolChoice =
        serde_json::from_value(payload.clone()).expect("function flat shape should deserialize");
    match &choice {
        ResponsesToolChoice::Function(payload) => assert_eq!(payload.name, "get_weather"),
        other => panic!("expected Function, got {other:?}"),
    }
    assert_eq!(choice.function_name(), Some("get_weather"));
    let reserialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(reserialized, payload);
}

/// Backward compat: the Chat-style nested `{"function": {"name": ...}}`
/// wire shape was accepted on the Responses endpoint before the P7
/// split and existing smg clients + e2e tests rely on it. We accept it
/// on deserialize (Postel: liberal on input) but always emit the
/// canonical flat shape on serialize (conservative on output).
#[test]
fn responses_tool_choice_function_accepts_legacy_nested() {
    let legacy_nested = json!({
        "type": "function",
        "function": {"name": "search_web"}
    });
    let choice: ResponsesToolChoice = serde_json::from_value(legacy_nested)
        .expect("legacy nested function shape must deserialize for backward compat");

    // Internal state is normalized to the flat `name` field regardless of
    // which wire shape we read.
    match &choice {
        ResponsesToolChoice::Function(payload) => {
            assert_eq!(payload.name, "search_web");
            assert_eq!(payload.tool_type, FunctionToolChoiceTag::Function);
        }
        other => panic!("expected Function, got {other:?}"),
    }
    assert_eq!(choice.function_name(), Some("search_web"));

    // Serialize MUST emit the canonical flat shape, not the nested legacy
    // shape that came in on the wire.
    let reserialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(
        reserialized,
        json!({"type": "function", "name": "search_web"}),
        "Responses `Function` must serialize as canonical flat even when \
         deserialized from the legacy nested shape"
    );
    assert!(
        reserialized.get("function").is_none(),
        "canonical flat serialize must not emit a nested `function` object"
    );
}

/// Payloads without either `name` or `function.name` must fail —
/// we accept both wire shapes, but at least one of them must carry the
/// function name. (The exact error string comes from serde's untagged
/// enum routing which swallows inner errors, so we assert only that
/// deserialization fails.)
#[test]
fn responses_tool_choice_function_rejects_missing_name() {
    let payload = json!({"type": "function"});
    assert!(
        serde_json::from_value::<ResponsesToolChoice>(payload).is_err(),
        "function without `name` or `function.name` must be rejected",
    );
}

/// AllowedTools: `{"type": "allowed_tools", "mode", "tools"}` with Function
/// references; validates ToolReference interop.
#[test]
fn responses_tool_choice_allowed_tools_round_trip() {
    let payload = json!({
        "type": "allowed_tools",
        "mode": "auto",
        "tools": [{"type": "function", "name": "get_weather"}]
    });
    let choice: ResponsesToolChoice =
        serde_json::from_value(payload.clone()).expect("allowed_tools should deserialize");
    match &choice {
        ResponsesToolChoice::AllowedTools { mode, tools, .. } => {
            assert_eq!(mode, "auto");
            assert_eq!(tools.len(), 1);
            match &tools[0] {
                ToolReference::Function { name } => assert_eq!(name, "get_weather"),
                other => panic!("expected Function reference, got {other:?}"),
            }
        }
        other => panic!("expected AllowedTools, got {other:?}"),
    }
    let reserialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(reserialized, payload);
}

/// Mcp: `{"type": "mcp", "server_label", "name"?}` with and without the
/// optional `name`.
#[test]
fn responses_tool_choice_mcp_round_trip() {
    // With `name`
    let payload_with_name = json!({
        "type": "mcp",
        "server_label": "my_server",
        "name": "search"
    });
    let choice: ResponsesToolChoice = serde_json::from_value(payload_with_name.clone())
        .expect("mcp with name should deserialize");
    match &choice {
        ResponsesToolChoice::Mcp {
            server_label, name, ..
        } => {
            assert_eq!(server_label, "my_server");
            assert_eq!(name.as_deref(), Some("search"));
        }
        other => panic!("expected Mcp, got {other:?}"),
    }
    let reserialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(reserialized, payload_with_name);

    // Without `name`
    let payload_no_name = json!({
        "type": "mcp",
        "server_label": "my_server"
    });
    let choice: ResponsesToolChoice = serde_json::from_value(payload_no_name.clone())
        .expect("mcp without name should deserialize");
    match &choice {
        ResponsesToolChoice::Mcp {
            server_label, name, ..
        } => {
            assert_eq!(server_label, "my_server");
            assert!(name.is_none());
        }
        other => panic!("expected Mcp, got {other:?}"),
    }
    let reserialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(reserialized, payload_no_name);
}

/// Custom: `{"type": "custom", "name": "..."}` — user-registered tool by name.
#[test]
fn responses_tool_choice_custom_round_trip() {
    let payload = json!({"type": "custom", "name": "my_custom_tool"});
    let choice: ResponsesToolChoice =
        serde_json::from_value(payload.clone()).expect("custom should deserialize");
    match &choice {
        ResponsesToolChoice::Custom { name, .. } => assert_eq!(name, "my_custom_tool"),
        other => panic!("expected Custom, got {other:?}"),
    }
    let reserialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(reserialized, payload);
}

/// ApplyPatch: `{"type": "apply_patch"}`.
#[test]
fn responses_tool_choice_apply_patch_round_trip() {
    let payload = json!({"type": "apply_patch"});
    let choice: ResponsesToolChoice =
        serde_json::from_value(payload.clone()).expect("apply_patch should deserialize");
    assert!(matches!(choice, ResponsesToolChoice::ApplyPatch { .. }));
    let reserialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(reserialized, payload);
}

/// Shell: `{"type": "shell"}`.
#[test]
fn responses_tool_choice_shell_round_trip() {
    let payload = json!({"type": "shell"});
    let choice: ResponsesToolChoice =
        serde_json::from_value(payload.clone()).expect("shell should deserialize");
    assert!(matches!(choice, ResponsesToolChoice::Shell { .. }));
    let reserialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(reserialized, payload);
}

/// Projection onto Chat Completions' ToolChoice enum.
/// - Options map to the same Value variants.
/// - Function flattens to Chat's nested `{function: {name}}` wire form.
/// - AllowedTools preserves mode and tool list.
/// - Hosted / custom / apply_patch / shell / mcp have no Chat equivalent
///   and fall back to `auto`.
#[test]
fn responses_tool_choice_to_chat_projection() {
    assert!(matches!(
        ResponsesToolChoice::Options(ToolChoiceOptions::None).to_chat_tool_choice(),
        ChatToolChoice::Value(ChatToolChoiceValue::None)
    ));
    assert!(matches!(
        ResponsesToolChoice::Options(ToolChoiceOptions::Auto).to_chat_tool_choice(),
        ChatToolChoice::Value(ChatToolChoiceValue::Auto)
    ));
    assert!(matches!(
        ResponsesToolChoice::Options(ToolChoiceOptions::Required).to_chat_tool_choice(),
        ChatToolChoice::Value(ChatToolChoiceValue::Required)
    ));

    let fn_choice = ResponsesToolChoice::Function(ResponsesFunctionToolChoice {
        tool_type: FunctionToolChoiceTag::Function,
        name: "get_weather".to_string(),
        namespace: None,
    });
    match fn_choice.to_chat_tool_choice() {
        ChatToolChoice::Function {
            tool_type,
            function,
        } => {
            assert_eq!(tool_type, "function");
            assert_eq!(function.name, "get_weather");
        }
        other => panic!("expected Function, got {other:?}"),
    }

    let allowed = ResponsesToolChoice::AllowedTools {
        tool_type: AllowedToolsToolChoiceTag::AllowedTools,
        mode: "auto".to_string(),
        tools: vec![ToolReference::Function {
            name: "get_weather".to_string(),
        }],
    };
    match allowed.to_chat_tool_choice() {
        ChatToolChoice::AllowedTools {
            tool_type,
            mode,
            tools,
        } => {
            assert_eq!(tool_type, "allowed_tools");
            assert_eq!(mode, "auto");
            assert_eq!(tools.len(), 1);
        }
        other => panic!("expected AllowedTools, got {other:?}"),
    }

    // Responses-only variants collapse onto Chat's `auto` — there is no
    // spec-valid Chat projection for hosted / mcp / apply_patch / shell.
    for variant in [
        ResponsesToolChoice::Types {
            tool_type: BuiltInToolChoiceType::FileSearch,
        },
        ResponsesToolChoice::Mcp {
            tool_type: McpToolChoiceTag::Mcp,
            server_label: "s".into(),
            name: None,
        },
        ResponsesToolChoice::ApplyPatch {
            tool_type: ApplyPatchToolChoiceTag::ApplyPatch,
        },
        ResponsesToolChoice::Shell {
            tool_type: ShellToolChoiceTag::Shell,
        },
    ] {
        assert!(matches!(
            variant.to_chat_tool_choice(),
            ChatToolChoice::Value(ChatToolChoiceValue::Auto)
        ));
    }

    // The regular router downgrades custom tools to function tools, so the
    // chat projection pins the choice by name to keep the forcing semantics.
    assert!(matches!(
        ResponsesToolChoice::Custom {
            tool_type: CustomToolChoiceTag::Custom,
            name: "c".into(),
        }
        .to_chat_tool_choice(),
        ChatToolChoice::Function { function, .. } if function.name == "c"
    ));
}

/// The Default impl is `Options(Auto)`.
#[test]
fn responses_tool_choice_default_is_auto() {
    assert!(matches!(
        ResponsesToolChoice::default(),
        ResponsesToolChoice::Options(ToolChoiceOptions::Auto)
    ));
}

// ------------------------------------------------------------------
// T4: image_generation tool + image_generation_call item round-trips
// ------------------------------------------------------------------

/// `ResponseTool::ImageGeneration` — bare `{type}` and full spec payload
/// round-trip with every optional field preserved byte-for-byte.
#[test]
fn image_generation_tool_round_trips_spec_shape() {
    // Minimal spec shape: just the discriminator, no config.
    let minimal = json!({"type": "image_generation"});
    let tool: ResponseTool =
        serde_json::from_value(minimal.clone()).expect("minimal image_generation deserialize");
    match &tool {
        ResponseTool::ImageGeneration(cfg) => {
            assert!(cfg.action.is_none());
            assert!(cfg.background.is_none());
            assert!(cfg.input_fidelity.is_none());
            assert!(cfg.input_image_mask.is_none());
            assert!(cfg.model.is_none());
            assert!(cfg.moderation.is_none());
            assert!(cfg.output_compression.is_none());
            assert!(cfg.output_format.is_none());
            assert!(cfg.partial_images.is_none());
            assert!(cfg.quality.is_none());
            assert!(cfg.size.is_none());
        }
        other => panic!("expected ImageGeneration, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&tool).expect("serialize"), minimal);

    // Full spec shape: every optional field populated.
    let full = json!({
        "type": "image_generation",
        "action": "edit",
        "background": "transparent",
        "input_fidelity": "high",
        "input_image_mask": {
            "file_id": "file_abc",
            "image_url": "https://example.com/mask.png"
        },
        "model": "gpt-image-1",
        "moderation": "low",
        "output_compression": 80,
        "output_format": "png",
        "partial_images": 2,
        "quality": "high",
        "size": "1024x1024"
    });
    let tool: ResponseTool =
        serde_json::from_value(full.clone()).expect("full image_generation deserialize");
    match &tool {
        ResponseTool::ImageGeneration(cfg) => {
            assert_eq!(cfg.action.as_deref(), Some("edit"));
            assert_eq!(cfg.background.as_deref(), Some("transparent"));
            assert_eq!(cfg.input_fidelity.as_deref(), Some("high"));
            let mask = cfg.input_image_mask.as_ref().expect("mask present");
            assert_eq!(mask.file_id.as_deref(), Some("file_abc"));
            assert_eq!(
                mask.image_url.as_deref(),
                Some("https://example.com/mask.png")
            );
            assert_eq!(cfg.model.as_deref(), Some("gpt-image-1"));
            assert_eq!(cfg.moderation.as_deref(), Some("low"));
            assert_eq!(cfg.output_compression, Some(80));
            assert_eq!(cfg.output_format.as_deref(), Some("png"));
            assert_eq!(cfg.partial_images, Some(2));
            assert_eq!(cfg.quality.as_deref(), Some("high"));
            assert_eq!(cfg.size.as_deref(), Some("1024x1024"));
        }
        other => panic!("expected ImageGeneration, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&tool).expect("serialize"), full);
}

/// `ResponseOutputItem::ImageGenerationCall` — `{id, result, status, type}`
/// round-trips with every spec-listed status variant. Absent
/// `revised_prompt` deserializes to `None` and is omitted on serialize, so
/// the default wire shape stays byte-identical to the spec example.
#[test]
fn image_generation_call_output_item_round_trips_spec_shape() {
    for (status_json, expected) in [
        ("in_progress", ImageGenerationCallStatus::InProgress),
        ("completed", ImageGenerationCallStatus::Completed),
        ("generating", ImageGenerationCallStatus::Generating),
        ("failed", ImageGenerationCallStatus::Failed),
    ] {
        let payload = json!({
            "type": "image_generation_call",
            "id": "ig_1",
            "result": "aGVsbG8=",
            "status": status_json,
        });
        let item: ResponseOutputItem = serde_json::from_value(payload.clone())
            .expect("image_generation_call output item deserialize");
        match &item {
            ResponseOutputItem::ImageGenerationCall {
                id,
                result,
                revised_prompt,
                status,
                ..
            } => {
                assert_eq!(id, "ig_1");
                assert_eq!(result, "aGVsbG8=");
                assert!(revised_prompt.is_none());
                assert_eq!(*status, expected);
            }
            other => panic!("expected ImageGenerationCall, got {other:?}"),
        }
        assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
    }
}

/// `ResponseOutputItem::ImageGenerationCall` preserves `revised_prompt`
/// through a full (de)serialization cycle. OpenAI populates this when
/// the mainline model rewrites the user prompt before dispatching the
/// image-generation call; dropping it here would silently lose prompt
/// provenance during storage/replay.
#[test]
fn image_generation_call_output_item_round_trips_with_revised_prompt() {
    let payload = json!({
        "type": "image_generation_call",
        "id": "ig_1",
        "result": "aGVsbG8=",
        "revised_prompt": "A red fox sitting on a rock at sunset.",
        "status": "completed",
    });
    let item: ResponseOutputItem = serde_json::from_value(payload.clone())
        .expect("image_generation_call output item deserialize");
    match &item {
        ResponseOutputItem::ImageGenerationCall {
            id,
            result,
            revised_prompt,
            status,
            ..
        } => {
            assert_eq!(id, "ig_1");
            assert_eq!(result, "aGVsbG8=");
            assert_eq!(
                revised_prompt.as_deref(),
                Some("A red fox sitting on a rock at sunset.")
            );
            assert_eq!(*status, ImageGenerationCallStatus::Completed);
        }
        other => panic!("expected ImageGenerationCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// `ResponseInputOutputItem::ImageGenerationCall` mirrors the output-item
/// shape so clients can replay a prior-turn image generation through the
/// `input` array for stateless round-trips.
#[test]
fn image_generation_call_input_item_round_trips_spec_shape() {
    let payload = json!({
        "type": "image_generation_call",
        "id": "ig_2",
        "result": "d29ybGQ=",
        "status": "completed",
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("image_generation_call input item deserialize");
    match &item {
        ResponseInputOutputItem::ImageGenerationCall {
            id,
            result,
            revised_prompt,
            status,
            ..
        } => {
            assert_eq!(id.as_deref(), Some("ig_2"));
            assert_eq!(result.as_deref(), Some("d29ybGQ="));
            assert!(revised_prompt.is_none());
            assert_eq!(*status, Some(ImageGenerationCallStatus::Completed));
        }
        other => panic!("expected ImageGenerationCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// `ResponseInputOutputItem::ImageGenerationCall` accepts the documented
/// multi-turn id-only reference form: clients resubmitting
/// `{ "type": "image_generation_call", "id": ... }` to continue an
/// image-edit conversation must deserialize and round-trip without
/// forcing the full `result` / `status` payload. (See OpenAI
/// Responses API image-generation tool guide.)
#[test]
fn image_generation_call_input_item_accepts_id_only_reference() {
    let payload = json!({
        "type": "image_generation_call",
        "id": "ig_3",
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("id-only image_generation_call input item deserialize");
    match &item {
        ResponseInputOutputItem::ImageGenerationCall {
            id,
            result,
            revised_prompt,
            status,
            ..
        } => {
            assert_eq!(id.as_deref(), Some("ig_3"));
            assert!(result.is_none());
            assert!(revised_prompt.is_none());
            assert!(status.is_none());
        }
        other => panic!("expected ImageGenerationCall, got {other:?}"),
    }
    // Serialized form must stay minimal — no `"result": null` or
    // `"status": null` leaks through `skip_serializing_if`.
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// `ResponseInputOutputItem::ImageGenerationCall` preserves
/// `revised_prompt` on replay — the stateless client path must carry the
/// rewritten prompt forward to match what the output variant emitted on
/// the originating turn.
#[test]
fn image_generation_call_input_item_round_trips_with_revised_prompt() {
    let payload = json!({
        "type": "image_generation_call",
        "id": "ig_2",
        "result": "d29ybGQ=",
        "revised_prompt": "A cozy cabin in a snowy pine forest at dusk.",
        "status": "completed",
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("image_generation_call input item deserialize");
    match &item {
        ResponseInputOutputItem::ImageGenerationCall {
            id,
            result,
            revised_prompt,
            status,
            ..
        } => {
            assert_eq!(id.as_deref(), Some("ig_2"));
            assert_eq!(result.as_deref(), Some("d29ybGQ="));
            assert_eq!(
                revised_prompt.as_deref(),
                Some("A cozy cabin in a snowy pine forest at dusk.")
            );
            assert_eq!(*status, Some(ImageGenerationCallStatus::Completed));
        }
        other => panic!("expected ImageGenerationCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// Real OpenAI production responses carry additional metadata on
/// `image_generation_call` output items (`action`, `background`,
/// `output_format`, `quality`, `size`) that the OpenAI Rust SDK v2.8.1 omits.
/// This roundtrip pins the full OpenAI-shaped output item and verifies every
/// metadata field is preserved through (de)serialization — silently dropping
/// any of these would break cloud-passthrough fidelity and integration
/// test assertions.
#[test]
fn image_generation_call_output_item_round_trips_with_full_metadata() {
    let payload = json!({
        "type": "image_generation_call",
        "id": "ig_prod_1",
        "action": "generate",
        "background": "opaque",
        "output_format": "png",
        "quality": "high",
        "result": "aGVsbG8=",
        "revised_prompt": "A red fox sitting on a mossy rock at golden hour.",
        "size": "1024x1024",
        "status": "completed",
    });
    let item: ResponseOutputItem = serde_json::from_value(payload.clone())
        .expect("full-metadata image_generation_call output item deserialize");
    match &item {
        ResponseOutputItem::ImageGenerationCall {
            id,
            action,
            background,
            output_format,
            quality,
            result,
            revised_prompt,
            size,
            status,
        } => {
            assert_eq!(id, "ig_prod_1");
            assert_eq!(action.as_deref(), Some("generate"));
            assert_eq!(background.as_deref(), Some("opaque"));
            assert_eq!(output_format.as_deref(), Some("png"));
            assert_eq!(quality.as_deref(), Some("high"));
            assert_eq!(result, "aGVsbG8=");
            assert_eq!(
                revised_prompt.as_deref(),
                Some("A red fox sitting on a mossy rock at golden hour.")
            );
            assert_eq!(size.as_deref(), Some("1024x1024"));
            assert_eq!(*status, ImageGenerationCallStatus::Completed);
        }
        other => panic!("expected ImageGenerationCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// A minimal `image_generation_call` output item (only `id`, `result`,
/// `status`) must round-trip without introducing `null` entries for the
/// absent metadata fields — `skip_serializing_if = "Option::is_none"` keeps
/// the wire shape spec-minimal. Guards against an accidental
/// `Option::default()` that would materialize `"action": null` etc. on emit.
#[test]
fn image_generation_call_output_item_round_trips_minimal_without_metadata() {
    let payload = json!({
        "type": "image_generation_call",
        "id": "ig_min_1",
        "result": "aGVsbG8=",
        "status": "completed",
    });
    let item: ResponseOutputItem = serde_json::from_value(payload.clone())
        .expect("minimal image_generation_call output item deserialize");
    match &item {
        ResponseOutputItem::ImageGenerationCall {
            id,
            action,
            background,
            output_format,
            quality,
            result,
            revised_prompt,
            size,
            status,
        } => {
            assert_eq!(id, "ig_min_1");
            assert!(action.is_none());
            assert!(background.is_none());
            assert!(output_format.is_none());
            assert!(quality.is_none());
            assert_eq!(result, "aGVsbG8=");
            assert!(revised_prompt.is_none());
            assert!(size.is_none());
            assert_eq!(*status, ImageGenerationCallStatus::Completed);
        }
        other => panic!("expected ImageGenerationCall, got {other:?}"),
    }
    // Must be byte-for-byte equal — no `"action": null`, `"size": null` etc.
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// Symmetry with the output-side variant — the input-side
/// `ImageGenerationCall` also carries the five metadata fields so a client
/// resubmitting a prior-turn image generation item gets byte-identical
/// round-tripping. Without this, stateless multi-turn replay strips metadata
/// that the output item emitted.
#[test]
fn image_generation_call_input_item_round_trips_with_full_metadata() {
    let payload = json!({
        "type": "image_generation_call",
        "id": "ig_prod_2",
        "action": "edit",
        "background": "transparent",
        "output_format": "webp",
        "quality": "medium",
        "result": "d29ybGQ=",
        "revised_prompt": "A winter cabin with snow falling softly outside.",
        "size": "1024x1536",
        "status": "completed",
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("full-metadata image_generation_call input item deserialize");
    match &item {
        ResponseInputOutputItem::ImageGenerationCall {
            id,
            action,
            background,
            output_format,
            quality,
            result,
            revised_prompt,
            size,
            status,
            ..
        } => {
            assert_eq!(id.as_deref(), Some("ig_prod_2"));
            assert_eq!(action.as_deref(), Some("edit"));
            assert_eq!(background.as_deref(), Some("transparent"));
            assert_eq!(output_format.as_deref(), Some("webp"));
            assert_eq!(quality.as_deref(), Some("medium"));
            assert_eq!(result.as_deref(), Some("d29ybGQ="));
            assert_eq!(
                revised_prompt.as_deref(),
                Some("A winter cabin with snow falling softly outside.")
            );
            assert_eq!(size.as_deref(), Some("1024x1536"));
            assert_eq!(*status, Some(ImageGenerationCallStatus::Completed));
        }
        other => panic!("expected ImageGenerationCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// Minimal id-only input-side image_generation_call must keep serializing
/// without any `null` metadata fields — the documented multi-turn reference
/// form stays byte-identical after the metadata-field additions.
#[test]
fn image_generation_call_input_item_round_trips_minimal_without_metadata() {
    let payload = json!({
        "type": "image_generation_call",
        "id": "ig_min_2",
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("minimal image_generation_call input item deserialize");
    match &item {
        ResponseInputOutputItem::ImageGenerationCall {
            id,
            action,
            background,
            output_format,
            quality,
            result,
            revised_prompt,
            size,
            status,
            ..
        } => {
            assert_eq!(id.as_deref(), Some("ig_min_2"));
            assert!(action.is_none());
            assert!(background.is_none());
            assert!(output_format.is_none());
            assert!(quality.is_none());
            assert!(result.is_none());
            assert!(revised_prompt.is_none());
            assert!(size.is_none());
            assert!(status.is_none());
        }
        other => panic!("expected ImageGenerationCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn compaction_output_item_round_trips_spec_shape() {
    let payload = json!({
        "type": "compaction",
        "id": "cmp_abc123",
        "encrypted_content": "opaque-base64-blob",
    });
    let item: ResponseOutputItem =
        serde_json::from_value(payload.clone()).expect("compaction output item deserialize");
    match &item {
        ResponseOutputItem::Compaction {
            id,
            encrypted_content,
        } => {
            assert_eq!(id, "cmp_abc123");
            assert_eq!(encrypted_content, "opaque-base64-blob");
        }
        other => panic!("expected Compaction, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn compaction_input_item_round_trips_spec_shape() {
    let payload = json!({
        "type": "compaction",
        "id": "cmp_abc123",
        "encrypted_content": "opaque-base64-blob",
    });
    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("compaction input item deserialize");
    match &item {
        ResponseInputOutputItem::Compaction {
            encrypted_content,
            id,
        } => {
            assert_eq!(encrypted_content, "opaque-base64-blob");
            assert_eq!(id.as_deref(), Some("cmp_abc123"));
        }
        other => panic!("expected Compaction, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn compaction_input_item_accepts_missing_id() {
    let payload = json!({
        "type": "compaction",
        "encrypted_content": "opaque-base64-blob",
    });
    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("id-less compaction input item deserialize");
    match &item {
        ResponseInputOutputItem::Compaction {
            encrypted_content,
            id,
        } => {
            assert_eq!(encrypted_content, "opaque-base64-blob");
            assert!(id.is_none());
        }
        other => panic!("expected Compaction, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn computer_tool_round_trips_spec_shape() {
    let payload = json!({ "type": "computer" });
    let tool: ResponseTool = serde_json::from_value(payload.clone()).expect("deserialize");
    assert!(matches!(tool, ResponseTool::Computer));
    assert_eq!(serde_json::to_value(&tool).expect("serialize"), payload);
}

#[test]
fn computer_use_preview_tool_round_trips_spec_shape() {
    let payload = json!({
        "type": "computer_use_preview",
        "display_height": 1080,
        "display_width": 1920,
        "environment": "browser",
    });
    let tool: ResponseTool = serde_json::from_value(payload.clone()).expect("deserialize");
    match &tool {
        ResponseTool::ComputerUsePreview(cup) => {
            assert_eq!(cup.display_height, 1080);
            assert_eq!(cup.display_width, 1920);
            assert_eq!(cup.environment, ComputerEnvironment::Browser);
        }
        other => panic!("expected ComputerUsePreview, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&tool).expect("serialize"), payload);
}

#[test]
fn computer_action_variants_round_trip() {
    let fixtures = [
        json!({"type": "click", "button": "left", "x": 10, "y": 20}),
        json!({"type": "double_click", "x": 100, "y": 200}),
        json!({
            "type": "drag",
            "path": [{"x": 0, "y": 0}, {"x": 10, "y": 10}],
        }),
        json!({"type": "keypress", "keys": ["ctrl", "c"]}),
        json!({"type": "move", "x": 50, "y": 60}),
        json!({"type": "screenshot"}),
        json!({
            "type": "scroll",
            "scroll_x": 0,
            "scroll_y": -120,
            "x": 100,
            "y": 200,
        }),
        json!({"type": "type", "text": "hello"}),
        json!({"type": "wait"}),
    ];
    for payload in fixtures {
        let action: ComputerAction =
            serde_json::from_value(payload.clone()).expect("action deserialize");
        assert_eq!(
            serde_json::to_value(&action).expect("action serialize"),
            payload,
        );
    }
}

#[test]
fn test_custom_tool_text_format_round_trip() {
    // Spec (openai-responses-api-spec.md §tools, L471-474):
    // `Custom { name, type: "custom", defer_loading?, description?, format? }`
    // with `format: CustomToolInputFormat = Text { type: "text" }`.
    let payload = json!({
        "type": "custom",
        "name": "run_sql",
        "description": "Run a SELECT against the analytics warehouse",
        "defer_loading": false,
        "format": {"type": "text"}
    });

    let tool: ResponseTool = serde_json::from_value(payload.clone())
        .expect("custom tool with text format should deserialize");
    match &tool {
        ResponseTool::Custom(c) => {
            assert_eq!(c.name, "run_sql");
            assert_eq!(c.defer_loading, Some(false));
            assert!(matches!(c.format, Some(CustomToolInputFormat::Text)));
        }
        other => panic!("expected ResponseTool::Custom, got {other:?}"),
    }

    let serialized = serde_json::to_value(&tool).expect("custom tool should serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_custom_tool_grammar_format_round_trip() {
    // Spec (openai-responses-api-spec.md §tools, L472-474):
    // `Grammar { definition, syntax: "lark" | "regex", type: "grammar" }`.
    for syntax in ["lark", "regex"] {
        let payload = json!({
            "type": "custom",
            "name": "parse_expr",
            "format": {
                "type": "grammar",
                "definition": "start: NUMBER",
                "syntax": syntax
            }
        });

        let tool: ResponseTool = serde_json::from_value(payload.clone())
            .expect("custom tool with grammar format should deserialize");
        match &tool {
            ResponseTool::Custom(c) => match &c.format {
                Some(CustomToolInputFormat::Grammar(g)) => {
                    assert_eq!(g.definition, "start: NUMBER");
                    let expected = if syntax == "lark" {
                        CustomToolGrammarSyntax::Lark
                    } else {
                        CustomToolGrammarSyntax::Regex
                    };
                    assert_eq!(g.syntax, expected);
                }
                other => panic!("expected Grammar format, got {other:?}"),
            },
            other => panic!("expected ResponseTool::Custom, got {other:?}"),
        }

        let serialized = serde_json::to_value(&tool).expect("custom tool should serialize");
        assert_eq!(serialized, payload);
    }
}

/// A function tool keeps rejecting keys outside its schema (alone and inside
/// a namespace), as before the function object learned to carry them for the
/// chat API.
#[test]
fn test_function_tool_rejects_unknown_fields() {
    let function =
        json!({"type": "function", "name": "f", "parameters": {}, "response": {"type": "dict"}});
    let namespace =
        json!({"type": "namespace", "name": "ns", "description": "d", "tools": [function]});
    for tool in [function, namespace] {
        let error = serde_json::from_value::<ResponseTool>(tool)
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown field `response`"), "{error}");
    }
}

#[test]
fn test_namespace_tool_with_function_round_trip() {
    // Spec (openai-responses-api-spec.md §tools L475):
    // `Namespace { description, name, tools: array of Function | Custom,
    // type: "namespace" }`. Inner elements reuse the top-level Function
    // shape but are restricted by the spec to Function or Custom.
    let payload = json!({
        "type": "namespace",
        "name": "sql",
        "description": "Tools for interacting with the warehouse",
        "tools": [
            {
                "type": "function",
                "name": "select",
                "description": "Run a read-only SELECT",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"}
                    },
                    "required": ["query"]
                },
                "strict": true
            }
        ]
    });

    let tool: ResponseTool = serde_json::from_value(payload.clone())
        .expect("namespace tool with function element should deserialize");
    match &tool {
        ResponseTool::Namespace(def) => {
            assert_eq!(def.name, "sql");
            assert_eq!(def.description, "Tools for interacting with the warehouse");
            assert_eq!(def.tools.len(), 1);
            match &def.tools[0] {
                NamespaceTool::Function(ft) => {
                    assert_eq!(ft.function.name, "select");
                    assert_eq!(ft.function.strict, Some(true));
                }
                other @ NamespaceTool::Custom(_) => {
                    panic!("expected NamespaceTool::Function, got {other:?}")
                }
            }
        }
        other => panic!("expected ResponseTool::Namespace, got {other:?}"),
    }

    let serialized = serde_json::to_value(&tool).expect("namespace tool should serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_namespace_tool_with_custom_text_format_round_trip() {
    // Spec (openai-responses-api-spec.md §tools L471-475): namespace elements
    // may be Custom tools. `Custom { name, type: "custom", defer_loading?,
    // description?, format? }` with `format: Text { type: "text" }`.
    let payload = json!({
        "type": "namespace",
        "name": "shell",
        "description": "User-owned shell helpers",
        "tools": [
            {
                "type": "custom",
                "name": "raw_cmd",
                "description": "Emit a free-form shell command",
                "format": {"type": "text"}
            }
        ]
    });

    let tool: ResponseTool = serde_json::from_value(payload.clone())
        .expect("namespace tool with custom/text element should deserialize");
    match &tool {
        ResponseTool::Namespace(def) => {
            assert_eq!(def.tools.len(), 1);
            match &def.tools[0] {
                NamespaceTool::Custom(c) => {
                    assert_eq!(c.name, "raw_cmd");
                    assert!(matches!(c.format, Some(CustomToolInputFormat::Text)));
                }
                other @ NamespaceTool::Function(_) => {
                    panic!("expected NamespaceTool::Custom, got {other:?}")
                }
            }
        }
        other => panic!("expected ResponseTool::Namespace, got {other:?}"),
    }

    let serialized = serde_json::to_value(&tool).expect("namespace tool should serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_namespace_tool_with_custom_grammar_format_round_trip() {
    // Spec (openai-responses-api-spec.md §tools L472-475): namespace elements
    // may be Custom tools whose `format: Grammar { definition, syntax: "lark"
    // | "regex", type: "grammar" }` constrains free-form input at decode time.
    for syntax in ["lark", "regex"] {
        let payload = json!({
            "type": "namespace",
            "name": "parse",
            "description": "Grammar-constrained parsers",
            "tools": [
                {
                    "type": "custom",
                    "name": "expr_parser",
                    "format": {
                        "type": "grammar",
                        "definition": "start: NUMBER",
                        "syntax": syntax
                    }
                }
            ]
        });

        let tool: ResponseTool = serde_json::from_value(payload.clone())
            .expect("namespace tool with custom/grammar element should deserialize");
        match &tool {
            ResponseTool::Namespace(def) => match &def.tools[0] {
                NamespaceTool::Custom(c) => match &c.format {
                    Some(CustomToolInputFormat::Grammar(g)) => {
                        assert_eq!(g.definition, "start: NUMBER");
                        let expected = if syntax == "lark" {
                            CustomToolGrammarSyntax::Lark
                        } else {
                            CustomToolGrammarSyntax::Regex
                        };
                        assert_eq!(g.syntax, expected);
                    }
                    other => panic!("expected Grammar format, got {other:?}"),
                },
                other @ NamespaceTool::Function(_) => {
                    panic!("expected NamespaceTool::Custom, got {other:?}")
                }
            },
            other => panic!("expected ResponseTool::Namespace, got {other:?}"),
        }

        let serialized = serde_json::to_value(&tool).expect("namespace tool should serialize");
        assert_eq!(serialized, payload);
    }
}

#[test]
fn test_namespace_tool_mixed_elements_round_trip() {
    // Spec (openai-responses-api-spec.md §tools L475): a single namespace may
    // mix Function and Custom elements in any order.
    let payload = json!({
        "type": "namespace",
        "name": "fs",
        "description": "Filesystem helpers",
        "tools": [
            {
                "type": "function",
                "name": "read_file",
                "description": "Read a file by path",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"]
                },
                "strict": true
            },
            {
                "type": "custom",
                "name": "write_file",
                "description": "Write a file by free-form payload"
            }
        ]
    });

    let tool: ResponseTool = serde_json::from_value(payload.clone())
        .expect("namespace tool with mixed elements should deserialize");
    match &tool {
        ResponseTool::Namespace(def) => {
            assert_eq!(def.tools.len(), 2);
            assert!(
                matches!(&def.tools[0], NamespaceTool::Function(ft) if ft.function.name == "read_file")
            );
            assert!(matches!(&def.tools[1], NamespaceTool::Custom(c) if c.name == "write_file"));
        }
        other => panic!("expected ResponseTool::Namespace, got {other:?}"),
    }

    let serialized = serde_json::to_value(&tool).expect("namespace tool should serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_namespace_tool_rejects_nested_namespace_element() {
    // Spec (openai-responses-api-spec.md §tools L475): a Namespace's `tools`
    // may contain only Function or Custom — nested Namespace elements are
    // forbidden. The dedicated NamespaceTool enum (without a Namespace arm)
    // is what enforces this at the protocol layer.
    let payload = json!({
        "type": "namespace",
        "name": "outer",
        "description": "outer namespace",
        "tools": [
            {
                "type": "namespace",
                "name": "inner",
                "description": "inner namespace",
                "tools": []
            }
        ]
    });

    assert!(
        serde_json::from_value::<ResponseTool>(payload).is_err(),
        "nested namespace elements must be rejected"
    );
}

#[test]
fn test_namespace_tool_rejects_hosted_tool_element() {
    // Spec (openai-responses-api-spec.md §tools L475): hosted / built-in tool
    // types (e.g. `file_search`, `web_search_preview`, `code_interpreter`)
    // may appear as top-level ResponseTool entries but MUST NOT appear as
    // namespace elements.
    let payload = json!({
        "type": "namespace",
        "name": "ns",
        "description": "namespace",
        "tools": [
            { "type": "file_search", "vector_store_ids": ["vs_123"] }
        ]
    });

    assert!(
        serde_json::from_value::<ResponseTool>(payload).is_err(),
        "hosted/built-in tools must be rejected inside namespace.tools"
    );
}

#[test]
fn computer_call_input_item_round_trips_spec_shape() {
    let payload = json!({
        "type": "computer_call",
        "id": "cc_1",
        "call_id": "call_1",
        "action": {"type": "screenshot"},
        "status": "completed",
        "pending_safety_checks": [],
    });
    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("deserialize");
    assert!(matches!(item, ResponseInputOutputItem::ComputerCall { .. }));
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn computer_call_output_input_item_round_trips_spec_shape() {
    let payload = json!({
        "type": "computer_call_output",
        "call_id": "call_1",
        "output": {"type": "computer_screenshot", "file_id": "file_1"},
    });
    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("deserialize");
    assert!(matches!(
        item,
        ResponseInputOutputItem::ComputerCallOutput { .. }
    ));
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// A replayed `computer_call_output` may carry `acknowledged_safety_checks:
/// null`, which the public API's input item allows: it parses as none
/// acknowledged and is written back without the key, as an item without it
/// is.
#[test]
fn a_computer_call_output_with_null_safety_checks_parses() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "computer-use-preview",
        "input": [{
            "type": "computer_call_output",
            "call_id": "call_1",
            "output": {"type": "computer_screenshot", "file_id": "file_1"},
            "acknowledged_safety_checks": null
        }]
    }))
    .expect("a computer_call_output with null safety checks parses");
    let written = serde_json::to_value(&request).expect("serialize the request");
    assert_eq!(
        written["input"][0],
        json!({
            "type": "computer_call_output",
            "call_id": "call_1",
            "output": {"type": "computer_screenshot", "file_id": "file_1"}
        })
    );
}

/// A populated `acknowledged_safety_checks` reaches its value through the
/// null-tolerant reader: the item round-trips unchanged.
#[test]
fn a_computer_call_output_keeps_its_acknowledged_safety_checks() {
    let payload = json!({
        "type": "computer_call_output",
        "call_id": "call_1",
        "output": {"type": "computer_screenshot", "file_id": "file_1"},
        "acknowledged_safety_checks": [
            {"id": "sc_1", "code": "malicious_instructions", "message": "m"}
        ]
    });
    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("deserialize");
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn computer_call_output_item_round_trips_spec_shape() {
    let payload = json!({
        "type": "computer_call",
        "id": "cc_1",
        "call_id": "call_1",
        "action": {"type": "click", "button": "left", "x": 10, "y": 20},
        "status": "in_progress",
        "pending_safety_checks": [],
    });
    let item: ResponseOutputItem = serde_json::from_value(payload.clone()).expect("deserialize");
    assert!(matches!(item, ResponseOutputItem::ComputerCall { .. }));
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn computer_call_output_output_item_round_trips_spec_shape() {
    let payload = json!({
        "type": "computer_call_output",
        "call_id": "call_1",
        "output": {"type": "computer_screenshot", "image_url": "https://example/s.png"},
    });
    let item: ResponseOutputItem = serde_json::from_value(payload.clone()).expect("deserialize");
    assert!(matches!(
        item,
        ResponseOutputItem::ComputerCallOutput { .. }
    ));
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn computer_safety_check_accepts_optional_code_and_message() {
    // Per SDK v2.8.1 (types/responses/response_computer_tool_call.py::PendingSafetyCheck),
    // both `code` and `message` are `Optional[str] = None`. Payloads that omit
    // either field must deserialize, and the serialization round-trip must
    // preserve the missing fields (not invent empty strings).
    let payload = json!({
        "type": "computer_call",
        "id": "cc_1",
        "call_id": "call_1",
        "action": {"type": "screenshot"},
        "status": "in_progress",
        "pending_safety_checks": [
            {"id": "psc_only_id"},
            {"id": "psc_with_code", "code": "malicious_instructions"},
            {"id": "psc_with_message", "message": "details"},
            {"id": "psc_full", "code": "c", "message": "m"},
        ],
    });
    let item: ResponseOutputItem = serde_json::from_value(payload.clone()).expect("deserialize");
    match &item {
        ResponseOutputItem::ComputerCall {
            pending_safety_checks,
            ..
        } => {
            assert_eq!(pending_safety_checks.len(), 4);
            assert!(pending_safety_checks[0].code.is_none());
            assert!(pending_safety_checks[0].message.is_none());
            assert_eq!(
                pending_safety_checks[1].code.as_deref(),
                Some("malicious_instructions")
            );
            assert!(pending_safety_checks[1].message.is_none());
            assert!(pending_safety_checks[2].code.is_none());
            assert_eq!(pending_safety_checks[2].message.as_deref(), Some("details"));
            assert_eq!(pending_safety_checks[3].code.as_deref(), Some("c"));
            assert_eq!(pending_safety_checks[3].message.as_deref(), Some("m"));
        }
        other => panic!("expected ComputerCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn test_custom_tool_call_input_item_round_trip() {
    // Spec (openai-responses-api-spec.md L272-273):
    // `CustomToolCall object { call_id, input, name, type, id, namespace }`
    // `type: "custom_tool_call"`.
    let payload = json!({
        "type": "custom_tool_call",
        "call_id": "call_abc123",
        "input": "SELECT count(*) FROM events",
        "name": "run_sql",
        "id": "ctc_01",
        "namespace": "analytics"
    });

    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("custom_tool_call should deserialize");
    match &item {
        ResponseInputOutputItem::CustomToolCall {
            call_id,
            input,
            name,
            id,
            namespace,
            ..
        } => {
            assert_eq!(call_id, "call_abc123");
            assert_eq!(input, "SELECT count(*) FROM events");
            assert_eq!(name, "run_sql");
            assert_eq!(id.as_deref(), Some("ctc_01"));
            assert_eq!(namespace.as_deref(), Some("analytics"));
        }
        other => panic!("expected CustomToolCall, got {other:?}"),
    }

    let serialized = serde_json::to_value(&item).expect("serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_custom_tool_call_output_string_round_trip() {
    // Spec (openai-responses-api-spec.md L268-270):
    // `CustomToolCallOutput object { call_id, output, type, id }` where
    // `output: string or array of ResponseInputText | ResponseInputImage |
    // ResponseInputFile`. No `status` field per spec.
    let payload = json!({
        "type": "custom_tool_call_output",
        "call_id": "call_abc123",
        "output": "42",
        "id": "ctco_01"
    });

    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("custom_tool_call_output should deserialize");
    match &item {
        ResponseInputOutputItem::CustomToolCallOutput {
            call_id,
            output,
            id,
            ..
        } => {
            assert_eq!(call_id, "call_abc123");
            assert_eq!(id.as_deref(), Some("ctco_01"));
            match output {
                CustomToolCallOutputContent::Text(s) => assert_eq!(s, "42"),
                CustomToolCallOutputContent::Parts(_) => panic!("expected Text output"),
            }
        }
        other => panic!("expected CustomToolCallOutput, got {other:?}"),
    }

    let serialized = serde_json::to_value(&item).expect("serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_custom_tool_call_output_array_round_trip() {
    // Spec (openai-responses-api-spec.md L269): array of
    // ResponseInputText | ResponseInputImage | ResponseInputFile.
    let payload = json!({
        "type": "custom_tool_call_output",
        "call_id": "call_abc123",
        "output": [
            {"type": "input_text", "text": "rows returned:"},
            {"type": "input_file", "filename": "result.csv", "file_id": "file_xyz"}
        ]
    });

    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("array-form custom_tool_call_output should deserialize");
    match &item {
        ResponseInputOutputItem::CustomToolCallOutput { output, .. } => match output {
            CustomToolCallOutputContent::Parts(parts) => {
                assert_eq!(parts.len(), 2);
                assert!(matches!(
                    parts[0],
                    CustomToolInputContentPart::InputText { .. }
                ));
                assert!(matches!(
                    parts[1],
                    CustomToolInputContentPart::InputFile { .. }
                ));
            }
            CustomToolCallOutputContent::Text(_) => panic!("expected Parts output"),
        },
        other => panic!("expected CustomToolCallOutput, got {other:?}"),
    }

    let serialized = serde_json::to_value(&item).expect("serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_custom_tool_call_output_parts_reject_output_text() {
    // Spec (openai-responses-api-spec.md L269): the `output` array only
    // accepts input-typed parts. Assistant-facing shapes such as
    // `output_text` and `refusal` must be rejected at the type boundary
    // rather than silently coerced.
    let payload_output_text = json!({
        "type": "custom_tool_call_output",
        "call_id": "call_abc123",
        "output": [
            {"type": "output_text", "text": "not allowed here", "annotations": []}
        ]
    });
    let err = serde_json::from_value::<ResponseInputOutputItem>(payload_output_text)
        .expect_err("output_text must not be accepted inside custom_tool_call_output parts");
    let msg = err.to_string();
    assert!(
        msg.contains("output_text") || msg.contains("did not match any variant"),
        "expected untagged-variant rejection carrying `output_text`, got: {msg}"
    );

    let payload_refusal = json!({
        "type": "custom_tool_call_output",
        "call_id": "call_abc123",
        "output": [
            {"type": "refusal", "refusal": "nope"}
        ]
    });
    assert!(
        serde_json::from_value::<ResponseInputOutputItem>(payload_refusal).is_err(),
        "refusal must not be accepted inside custom_tool_call_output parts"
    );

    // Sanity: an input-typed part still deserializes cleanly.
    let payload_ok = json!({
        "type": "custom_tool_call_output",
        "call_id": "call_abc123",
        "output": [
            {"type": "input_text", "text": "ok"}
        ]
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload_ok)
        .expect("input_text part must still deserialize after the tightening");
    match &item {
        ResponseInputOutputItem::CustomToolCallOutput { output, .. } => match output {
            CustomToolCallOutputContent::Parts(parts) => {
                assert_eq!(parts.len(), 1);
                assert!(matches!(
                    parts[0],
                    CustomToolInputContentPart::InputText { .. }
                ));
            }
            CustomToolCallOutputContent::Text(_) => panic!("expected Parts output"),
        },
        other => panic!("expected CustomToolCallOutput, got {other:?}"),
    }
}

#[test]
fn test_custom_tool_call_output_validation_rejects_empty_text_and_parts() {
    use validator::Validate;

    // Pair the tool output with a message to exercise content validation
    // within a mixed-item request.
    let user_msg = json!({"role": "user", "content": "hi"});

    // Empty string output — validate_input_item's
    // `CustomToolCallOutputContent::Text(s) if s.is_empty()` branch.
    let empty_text: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [
            user_msg,
            {
                "type": "custom_tool_call_output",
                "call_id": "call_abc123",
                "output": ""
            }
        ]
    }))
    .expect("request should deserialize");
    assert!(
        empty_text.validate().is_err(),
        "empty CustomToolCallOutput text must be rejected"
    );

    // Empty parts array output — validate_input_item's
    // `CustomToolCallOutputContent::Parts(parts) if parts.is_empty()` branch.
    let empty_parts: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [
            user_msg,
            {
                "type": "custom_tool_call_output",
                "call_id": "call_abc123",
                "output": []
            }
        ]
    }))
    .expect("request should deserialize");
    assert!(
        empty_parts.validate().is_err(),
        "empty CustomToolCallOutput parts array must be rejected"
    );

    // Sanity: a non-empty string output passes the same validator.
    let ok_text: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [
            user_msg,
            {
                "type": "custom_tool_call_output",
                "call_id": "call_abc123",
                "output": "42"
            }
        ]
    }))
    .expect("request should deserialize");
    assert!(
        ok_text.validate().is_ok(),
        "non-empty CustomToolCallOutput must validate",
    );
}

// ---------------------------------------------------------------------------
// T6 — containerized `shell` tool + call/output items
// ---------------------------------------------------------------------------

#[test]
fn shell_tool_no_environment_round_trip() {
    // Spec (openai-responses-api-spec.md §tools, L463-464):
    // `Shell { type: "shell", environment? }`. Environment is optional.
    let payload = json!({
        "type": "shell",
    });
    let tool: ResponseTool =
        serde_json::from_value(payload.clone()).expect("shell tool w/o env should deserialize");
    match &tool {
        ResponseTool::Shell(s) => assert!(s.environment.is_none()),
        other => panic!("expected ResponseTool::Shell, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&tool).expect("serialize"), payload);
}

#[test]
fn shell_tool_container_auto_environment_round_trip() {
    // Spec (openai-responses-api-spec.md §tools, L465-468):
    // `ContainerAuto { type: "container_auto", file_ids?, memory_limit?,
    //  network_policy? }`.
    let payload = json!({
        "type": "shell",
        "environment": {
            "type": "container_auto",
            "file_ids": ["file_001", "file_002"],
            "memory_limit": "4g",
            "network_policy": {
                "type": "allowlist",
                "allowed_domains": ["api.github.com", "pypi.org"],
                "domain_secrets": [
                    {"domain": "api.github.com", "name": "GH_TOKEN", "value": "sk-abc"}
                ]
            }
        }
    });

    let tool: ResponseTool = serde_json::from_value(payload.clone())
        .expect("shell tool w/ container_auto env should deserialize");
    match &tool {
        ResponseTool::Shell(s) => match &s.environment {
            Some(ShellEnvironment::ContainerAuto(auto)) => {
                assert_eq!(
                    auto.file_ids.as_deref(),
                    Some(&["file_001".into(), "file_002".into()][..])
                );
                assert_eq!(auto.memory_limit.as_deref(), Some("4g"));
                match auto
                    .network_policy
                    .as_ref()
                    .expect("network_policy present")
                {
                    ContainerNetworkPolicy::Allowlist(a) => {
                        assert_eq!(a.allowed_domains, vec!["api.github.com", "pypi.org"]);
                        let secrets = a.domain_secrets.as_ref().expect("domain_secrets present");
                        assert_eq!(secrets.len(), 1);
                        assert_eq!(secrets[0].domain, "api.github.com");
                        assert_eq!(secrets[0].name, "GH_TOKEN");
                        assert_eq!(secrets[0].value, "sk-abc");
                    }
                    ContainerNetworkPolicy::Disabled => {
                        panic!("expected Allowlist policy, got Disabled")
                    }
                }
            }
            other => panic!("expected ContainerAuto, got {other:?}"),
        },
        other => panic!("expected ResponseTool::Shell, got {other:?}"),
    }

    assert_eq!(serde_json::to_value(&tool).expect("serialize"), payload);
}

#[test]
fn shell_tool_container_auto_disabled_network_policy_round_trip() {
    // Spec (openai-responses-api-spec.md §tools, L448):
    // `ContainerNetworkPolicyDisabled { type: "disabled" }` carries no fields.
    let payload = json!({
        "type": "shell",
        "environment": {
            "type": "container_auto",
            "network_policy": {"type": "disabled"}
        }
    });
    let tool: ResponseTool = serde_json::from_value(payload.clone())
        .expect("shell tool w/ disabled network policy should deserialize");
    match &tool {
        ResponseTool::Shell(s) => match &s.environment {
            Some(ShellEnvironment::ContainerAuto(auto)) => {
                assert!(matches!(
                    auto.network_policy.as_ref().expect("policy present"),
                    ContainerNetworkPolicy::Disabled
                ));
            }
            other => panic!("expected ContainerAuto env, got {other:?}"),
        },
        other => panic!("expected ResponseTool::Shell, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&tool).expect("serialize"), payload);
}

#[test]
fn shell_tool_local_environment_round_trip() {
    // Spec (openai-responses-api-spec.md §tools, L469):
    // `LocalEnvironment { type: "local" }`.
    let payload = json!({
        "type": "shell",
        "environment": {
            "type": "local"
        }
    });

    let tool: ResponseTool = serde_json::from_value(payload.clone())
        .expect("shell tool w/ local env should deserialize");
    match &tool {
        ResponseTool::Shell(s) => match &s.environment {
            Some(ShellEnvironment::Local(_)) => {}
            other => panic!("expected Local env, got {other:?}"),
        },
        other => panic!("expected ResponseTool::Shell, got {other:?}"),
    }

    assert_eq!(serde_json::to_value(&tool).expect("serialize"), payload);
}

#[test]
fn shell_tool_container_reference_environment_round_trip() {
    // Spec (openai-responses-api-spec.md §tools, L470):
    // `ContainerReference { container_id, type: "container_reference" }`.
    let payload = json!({
        "type": "shell",
        "environment": {
            "type": "container_reference",
            "container_id": "container_abc123"
        }
    });

    let tool: ResponseTool = serde_json::from_value(payload.clone())
        .expect("shell tool w/ container_reference env should deserialize");
    match &tool {
        ResponseTool::Shell(s) => match &s.environment {
            Some(ShellEnvironment::ContainerReference(r)) => {
                assert_eq!(r.container_id, "container_abc123");
            }
            other => panic!("expected ContainerReference env, got {other:?}"),
        },
        other => panic!("expected ResponseTool::Shell, got {other:?}"),
    }

    assert_eq!(serde_json::to_value(&tool).expect("serialize"), payload);
}

#[test]
fn shell_call_input_item_round_trips_spec_shape() {
    // Spec (openai-responses-api-spec.md §ShellCall, L228-231):
    // `{ action, call_id, type, id, environment, status }` with
    // `action: { commands: array of string, max_output_length?, timeout_ms? }`
    // and `environment: optional LocalEnvironment | ContainerReference`
    // (no `container_auto` on the call form per L512-513).
    let payload = json!({
        "type": "shell_call",
        "id": "sc_01",
        "call_id": "call_shell_1",
        "action": {
            "commands": ["bash", "-lc", "echo hi"],
            "max_output_length": 65536,
            "timeout_ms": 10000
        },
        "environment": {
            "type": "container_reference",
            "container_id": "container_abc"
        },
        "status": "in_progress"
    });

    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("shell_call should deserialize");
    match &item {
        ResponseInputOutputItem::ShellCall {
            action,
            call_id,
            id,
            environment,
            status,
            created_by,
            ..
        } => {
            assert_eq!(call_id, "call_shell_1");
            assert_eq!(id.as_deref(), Some("sc_01"));
            assert_eq!(action.commands, vec!["bash", "-lc", "echo hi"]);
            assert_eq!(action.max_output_length, Some(65536));
            assert_eq!(action.timeout_ms, Some(10000));
            assert!(matches!(
                environment.as_ref().expect("env present"),
                ShellCallEnvironment::ContainerReference(_)
            ));
            assert_eq!(*status, Some(ShellCallStatus::InProgress));
            assert!(created_by.is_none());
        }
        other => panic!("expected ShellCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn item_reference_input_item_round_trips_with_type() {
    // Spec (openai-responses-api-spec.md L275-276):
    // `ItemReference { id, type }` where `type` is `optional "item_reference"`.
    // The tagged form carries the discriminator explicitly.
    let payload = json!({
        "type": "item_reference",
        "id": "msg_abc123",
    });
    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("tagged item_reference should deserialize");
    match &item {
        ResponseInputOutputItem::ItemReference { id, r#type } => {
            assert_eq!(id, "msg_abc123");
            assert_eq!(*r#type, Some(ItemReferenceTypeTag::ItemReference));
        }
        other => panic!("expected ItemReference, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_minimal_shape_round_trips() {
    // Spec: `id`, `environment`, `status` are all acceptable as absent on
    // the input side; `action` and `call_id` are the only required fields
    // per the audit's Desired shape (§T6 L528).
    let payload = json!({
        "type": "shell_call",
        "call_id": "call_shell_2",
        "action": {"commands": ["ls"]}
    });

    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("minimal shell_call should deserialize");
    match &item {
        ResponseInputOutputItem::ShellCall {
            action,
            call_id,
            id,
            environment,
            status,
            created_by,
            ..
        } => {
            assert_eq!(call_id, "call_shell_2");
            assert!(id.is_none());
            assert!(environment.is_none());
            assert!(status.is_none());
            assert_eq!(action.commands, vec!["ls"]);
            assert!(action.max_output_length.is_none());
            assert!(action.timeout_ms.is_none());
            assert!(created_by.is_none());
        }
        other => panic!("expected ShellCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn item_reference_input_item_accepts_missing_type() {
    // Spec L276: `type: optional "item_reference"` — the discriminator can
    // be omitted on the wire. Bare `{id}` must still land in the
    // `ItemReference` variant and not in any other catch-all shape.
    let payload = json!({
        "id": "msg_abc123",
    });
    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("id-only item_reference should deserialize");
    match &item {
        ResponseInputOutputItem::ItemReference { id, r#type } => {
            assert_eq!(id, "msg_abc123");
            assert!(r#type.is_none());
        }
        other => panic!("expected ItemReference, got {other:?}"),
    }
    // `r#type: None` is `skip_serializing_if = Option::is_none`, so the
    // serialized shape round-trips exactly to the id-only payload.
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_output_input_item_round_trips_spec_shape() {
    // Spec (openai-responses-api-spec.md §ShellCallOutput, L233-238):
    // `{ call_id, output, type, id, max_output_length, status }` with
    // `output: array of { outcome, stderr, stdout }` where
    // `outcome: Timeout { type: "timeout" } | Exit { exit_code, type: "exit" }`.
    let payload = json!({
        "type": "shell_call_output",
        "id": "sco_01",
        "call_id": "call_shell_1",
        "output": [
            {
                "outcome": {"type": "exit", "exit_code": 0},
                "stderr": "",
                "stdout": "hi\n",
                "created_by": "system"
            },
            {
                "outcome": {"type": "timeout"},
                "stderr": "killed\n",
                "stdout": ""
            }
        ],
        "max_output_length": 65536,
        "status": "completed"
    });

    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("shell_call_output should deserialize");
    match &item {
        ResponseInputOutputItem::ShellCallOutput {
            call_id,
            output,
            id,
            max_output_length,
            status,
            created_by,
            ..
        } => {
            assert_eq!(call_id, "call_shell_1");
            assert_eq!(id.as_deref(), Some("sco_01"));
            assert_eq!(*max_output_length, Some(65536));
            assert_eq!(*status, Some(ShellCallStatus::Completed));
            assert_eq!(output.len(), 2);
            match &output[0].outcome {
                ShellOutcome::Exit(e) => assert_eq!(e.exit_code, 0),
                ShellOutcome::Timeout => panic!("expected Exit outcome, got Timeout"),
            }
            assert_eq!(output[0].stdout, "hi\n");
            assert_eq!(output[0].stderr, "");
            assert_eq!(output[0].created_by.as_deref(), Some("system"));
            assert!(matches!(output[1].outcome, ShellOutcome::Timeout));
            assert_eq!(output[1].stderr, "killed\n");
            assert!(output[1].created_by.is_none());
            assert!(created_by.is_none());
        }
        other => panic!("expected ShellCallOutput, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_output_item_round_trips_on_response_side() {
    // Spec (openai-responses-api-spec.md §returns `output: array of
    // ResponseOutputItem`, L512-514): ShellCall / ShellCallOutput are
    // listed as legal output items. Mirrors the input-side variant
    // byte-for-byte.
    let payload = json!({
        "type": "shell_call",
        "id": "sc_10",
        "call_id": "call_shell_10",
        "action": {"commands": ["echo", "ok"]},
        "environment": {"type": "local"},
        "status": "completed"
    });

    let item: ResponseOutputItem = serde_json::from_value(payload.clone())
        .expect("response-side shell_call should deserialize");
    match &item {
        ResponseOutputItem::ShellCall {
            id,
            call_id,
            environment,
            status,
            ..
        } => {
            assert_eq!(id, "sc_10");
            assert_eq!(call_id, "call_shell_10");
            match environment.as_ref().expect("env present") {
                ResponseShellCallEnvironment::Local(_) => {}
                ResponseShellCallEnvironment::ContainerReference(_) => {
                    panic!("expected Local env, got ContainerReference")
                }
            }
            assert_eq!(*status, ShellCallStatus::Completed);
        }
        other => panic!("expected ResponseOutputItem::ShellCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

// ============================================================================
// T5: local_shell tool + local_shell_call / local_shell_call_output round-trips
// ============================================================================

/// `ResponseTool::LocalShell` is a unit tool whose on-wire shape is just
/// `{ "type": "local_shell" }`. Spec (openai-responses-api-spec.md §tools
/// L462): `LocalShell { type: "local_shell" }`.
#[test]
fn local_shell_tool_round_trips_spec_shape() {
    let payload = json!({ "type": "local_shell" });
    let tool: ResponseTool =
        serde_json::from_value(payload.clone()).expect("local_shell tool should deserialize");
    assert!(matches!(tool, ResponseTool::LocalShell));
    assert_eq!(serde_json::to_value(&tool).expect("serialize"), payload);
}

/// `ResponseInputOutputItem::LocalShellCall` carries the minimum spec shape:
/// `{ id, action: { command, env, type: "exec" }, call_id, status, type }`.
/// Spec (openai-responses-api-spec.md §LocalShellCall L219-222).
#[test]
fn local_shell_call_input_item_round_trips_spec_shape() {
    let payload = json!({
        "type": "local_shell_call",
        "id": "ls_1",
        "call_id": "call_ls_1",
        "action": {
            "type": "exec",
            "command": ["/bin/echo", "hello"],
            "env": {}
        },
        "status": "in_progress"
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("local_shell_call input item should deserialize");
    match &item {
        ResponseInputOutputItem::LocalShellCall {
            id,
            call_id,
            action,
            status,
        } => {
            assert_eq!(id.as_deref(), Some("ls_1"));
            assert_eq!(call_id.as_deref(), Some("call_ls_1"));
            assert_eq!(*status, LocalShellCallStatus::InProgress);
            match action {
                LocalShellExec::Exec {
                    command,
                    env,
                    timeout_ms,
                    user,
                    working_directory,
                } => {
                    assert_eq!(command, &vec!["/bin/echo".to_string(), "hello".to_string()]);
                    assert!(env.is_empty());
                    assert!(timeout_ms.is_none());
                    assert!(user.is_none());
                    assert!(working_directory.is_none());
                }
            }
        }
        other => panic!("expected LocalShellCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_container_reference_on_response_side_round_trip() {
    // Spec (openai-responses-api-spec.md §returns L512-513): the
    // response-side shell_call environment covers both `local` and
    // `container_reference`. The sibling
    // `shell_call_output_item_round_trips_on_response_side` test only
    // exercises the `Local` arm; this fixture closes coverage for
    // [`ResponseShellCallEnvironment::ContainerReference`] so a broken
    // container_reference arm can't slip through the suite even though
    // the input- and response-side enums are intentionally distinct.
    let payload = json!({
        "type": "shell_call",
        "id": "sc_20",
        "call_id": "call_shell_20",
        "action": {"commands": ["echo", "ok"]},
        "environment": {
            "type": "container_reference",
            "container_id": "container_xyz"
        },
        "status": "completed"
    });

    let item: ResponseOutputItem = serde_json::from_value(payload.clone())
        .expect("response-side shell_call w/ container_reference should deserialize");
    match &item {
        ResponseOutputItem::ShellCall {
            id,
            call_id,
            environment,
            status,
            ..
        } => {
            assert_eq!(id, "sc_20");
            assert_eq!(call_id, "call_shell_20");
            match environment.as_ref().expect("env present") {
                ResponseShellCallEnvironment::ContainerReference(r) => {
                    assert_eq!(r.container_id, "container_xyz");
                }
                ResponseShellCallEnvironment::Local(_) => {
                    panic!("expected ContainerReference env, got Local")
                }
            }
            assert_eq!(*status, ShellCallStatus::Completed);
        }
        other => panic!("expected ResponseOutputItem::ShellCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// All optional `LocalShellExec::Exec` fields (`timeout_ms`, `user`,
/// `working_directory`) plus populated `env` round-trip through a full
/// (de)serialize cycle.
#[test]
fn local_shell_call_input_item_round_trips_with_all_optionals() {
    let payload = json!({
        "type": "local_shell_call",
        "id": "ls_2",
        "call_id": "call_ls_2",
        "action": {
            "type": "exec",
            "command": ["python", "-c", "print('hi')"],
            "env": { "PYTHONUNBUFFERED": "1", "LANG": "C.UTF-8" },
            "timeout_ms": 5000,
            "user": "root",
            "working_directory": "/tmp"
        },
        "status": "completed"
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("local_shell_call with optionals should deserialize");
    match &item {
        ResponseInputOutputItem::LocalShellCall { action, status, .. } => {
            assert_eq!(*status, LocalShellCallStatus::Completed);
            match action {
                LocalShellExec::Exec {
                    command,
                    env,
                    timeout_ms,
                    user,
                    working_directory,
                } => {
                    assert_eq!(command.len(), 3);
                    assert_eq!(env.get("LANG").map(String::as_str), Some("C.UTF-8"));
                    assert_eq!(env.get("PYTHONUNBUFFERED").map(String::as_str), Some("1"));
                    assert_eq!(*timeout_ms, Some(5000));
                    assert_eq!(user.as_deref(), Some("root"));
                    assert_eq!(working_directory.as_deref(), Some("/tmp"));
                }
            }
        }
        other => panic!("expected LocalShellCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_output_response_side_round_trip() {
    // Mirror of shell_call_output_input_item_round_trips_spec_shape but
    // deserialized into [`ResponseOutputItem`] to prove the output union
    // accepts the same wire shape. The response-side variant requires `id`,
    // `max_output_length`, and `status` per spec L233.
    let payload = json!({
        "type": "shell_call_output",
        "id": "sco_10",
        "call_id": "call_shell_10",
        "output": [
            {
                "outcome": {"type": "exit", "exit_code": 2},
                "stderr": "boom",
                "stdout": ""
            }
        ],
        "max_output_length": 65536,
        "status": "incomplete"
    });

    let item: ResponseOutputItem = serde_json::from_value(payload.clone())
        .expect("response-side shell_call_output should deserialize");
    match &item {
        ResponseOutputItem::ShellCallOutput {
            id,
            call_id,
            output,
            status,
            max_output_length,
            created_by,
        } => {
            assert_eq!(id, "sco_10");
            assert_eq!(call_id, "call_shell_10");
            assert_eq!(*status, ShellCallStatus::Incomplete);
            assert_eq!(*max_output_length, Some(65536));
            assert_eq!(output.len(), 1);
            match &output[0].outcome {
                ShellOutcome::Exit(e) => assert_eq!(e.exit_code, 2),
                ShellOutcome::Timeout => panic!("expected Exit outcome, got Timeout"),
            }
            assert!(created_by.is_none());
        }
        other => panic!("expected ResponseOutputItem::ShellCallOutput, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_with_created_by_round_trip() {
    // OpenAI SDK v2.8.1 `ResponseFunctionShellToolCall` carries an optional
    // `created_by: Optional[str]` provenance tag (see
    // `response_function_shell_tool_call.py`). Items returned by the
    // platform populate it; client-authored calls omit it. This fixture
    // locks both the deserialize-with-value and serialize-preserves-value
    // paths on the input side.
    let payload = json!({
        "type": "shell_call",
        "id": "sc_cb",
        "call_id": "call_shell_cb",
        "action": {"commands": ["ls"]},
        "status": "completed",
        "created_by": "user_abc"
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("shell_call w/ created_by should deserialize");
    match &item {
        ResponseInputOutputItem::ShellCall { created_by, .. } => {
            assert_eq!(created_by.as_deref(), Some("user_abc"));
        }
        other => panic!("expected ShellCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_output_with_created_by_round_trip() {
    // OpenAI SDK v2.8.1 `ResponseFunctionShellToolCallOutput` carries an
    // optional `created_by: Optional[str]` (see
    // `response_function_shell_tool_call_output.py`). Mirror of the
    // `shell_call_with_created_by_round_trip` fixture for the
    // `shell_call_output` variant — different SDK type, same
    // `Optional[str]` contract.
    let payload = json!({
        "type": "shell_call_output",
        "id": "sco_cb",
        "call_id": "call_shell_cb",
        "output": [],
        "status": "completed",
        "created_by": "platform"
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("shell_call_output w/ created_by should deserialize");
    match &item {
        ResponseInputOutputItem::ShellCallOutput { created_by, .. } => {
            assert_eq!(created_by.as_deref(), Some("platform"));
        }
        other => panic!("expected ShellCallOutput, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_output_without_max_output_length_round_trips_on_response_side() {
    // OpenAI SDK v2.8.1 `ResponseFunctionShellToolCallOutput.max_output_length`
    // is typed `Optional[int]`, so the platform may emit `shell_call_output`
    // items where the originating `shell_call.action.max_output_length` was
    // not set. This fixture proves the response-side union deserializes the
    // SDK-optional shape without requiring `max_output_length` to be
    // present on the wire.
    let payload = json!({
        "type": "shell_call_output",
        "id": "sco_no_max",
        "call_id": "call_shell_no_max",
        "output": [],
        "status": "completed"
    });
    let item: ResponseOutputItem = serde_json::from_value(payload.clone())
        .expect("response-side shell_call_output w/o max_output_length should deserialize");
    match &item {
        ResponseOutputItem::ShellCallOutput {
            max_output_length,
            created_by,
            ..
        } => {
            assert!(max_output_length.is_none());
            assert!(created_by.is_none());
        }
        other => panic!("expected ResponseOutputItem::ShellCallOutput, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_environment_rejects_container_auto() {
    // Spec (openai-responses-api-spec.md §returns, L512-513): the call-side
    // environment union only carries `local` / `container_reference` —
    // `container_auto` is request-only. A payload that tries to sneak it
    // onto a call form must fail to deserialize rather than silently
    // succeed, preserving the response-form restriction.
    let payload = json!({
        "type": "shell_call",
        "call_id": "call_shell_3",
        "action": {"commands": ["ls"]},
        "environment": {
            "type": "container_auto",
            "file_ids": []
        }
    });
    // Rejection must happen — the exact message varies depending on which
    // internal serde branch fires first (outer `type`-tagged arm vs. the
    // untagged SimpleInputMessage fallback), but no variant of
    // [`ResponseInputOutputItem`] accepts `container_auto` on a
    // `shell_call.environment` payload, so deserialization must fail.
    assert!(
        serde_json::from_value::<ResponseInputOutputItem>(payload).is_err(),
        "container_auto must be rejected on shell_call.environment"
    );
}

#[test]
fn shell_call_environment_rejects_container_auto_on_response_side() {
    // Mirror of `shell_call_environment_rejects_container_auto` targeting
    // the response-side union. [`ResponseShellCallEnvironment`] is a
    // separate enum from the input-side [`ShellCallEnvironment`], so the
    // input-side rejection test doesn't prove the response-side variant
    // also refuses `container_auto`. Spec §returns L512-513 constrains
    // the response-side shell_call environment to `local` /
    // `container_reference` only.
    let payload = json!({
        "type": "shell_call",
        "id": "sc_bad",
        "call_id": "call_shell_bad",
        "action": {"commands": ["ls"]},
        "environment": {
            "type": "container_auto",
            "file_ids": []
        },
        "status": "completed"
    });
    assert!(
        serde_json::from_value::<ResponseOutputItem>(payload).is_err(),
        "container_auto must be rejected on response-side shell_call.environment"
    );
}

#[test]
fn shell_call_environment_local_round_trips_on_input_side() {
    // Spec (openai-responses-api-spec.md §ShellCall L228-230): the
    // input-side `shell_call.environment.local` arm accepts the tool-side
    // `LocalEnvironment { type: "local" }` shape verbatim, round-tripping
    // losslessly through [`ResponseInputOutputItem`].
    let payload = json!({
        "type": "shell_call",
        "call_id": "call_shell_local",
        "action": {"commands": ["ls"]},
        "environment": {
            "type": "local"
        }
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("input-side shell_call with local env should deserialize");
    match &item {
        ResponseInputOutputItem::ShellCall { environment, .. } => {
            match environment.as_ref().expect("env present") {
                ShellCallEnvironment::Local(_) => {}
                ShellCallEnvironment::ContainerReference(_) => {
                    panic!("expected Local env, got ContainerReference")
                }
            }
        }
        other => panic!("expected ShellCall, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_output_validation_accepts_empty_output_for_replay() {
    // Spec (openai-responses-api-spec.md §ShellCallOutput L233-238):
    // `output: array of ResponseFunctionShellCallOutputContent`. The array
    // is legitimately empty on replay-only fixtures where the platform
    // surfaced an outcome without per-chunk stdout/stderr — request-level
    // validation (`validate_input_item`) keeps empty arrays valid. This
    // regression fixture locks that relaxed shape in so it cannot be
    // accidentally tightened, matching the pattern used for apply_patch
    // replay acceptance elsewhere in this file.
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [
            {"role": "user", "content": "hi"},
            {
                "type": "shell_call_output",
                "call_id": "call_shell_empty",
                "output": []
            }
        ]
    }))
    .expect("request with empty shell_call_output.output should deserialize");
    assert!(
        Validate::validate(&request).is_ok(),
        "empty shell_call_output.output must remain valid for lossless replay"
    );
}

#[test]
fn item_reference_input_item_rejects_unknown_type_tag() {
    // Spec L276 constrains `type` to exactly `"item_reference"` when
    // present. A payload carrying a different `type` must not silently land
    // in the `ItemReference` variant — the untagged catch-all is pinned to
    // [`ItemReferenceTypeTag::ItemReference`] for this reason (P5 fail-fast).
    let payload = json!({
        "type": "totally_made_up",
        "id": "msg_abc123",
    });
    let result: Result<ResponseInputOutputItem, _> = serde_json::from_value(payload);
    assert!(
        result.is_err(),
        "item_reference must reject unknown `type` discriminator, got: {result:?}"
    );
}

// ============================================================================
// T7 — apply_patch tool + call/output items
// ============================================================================

#[test]
fn test_apply_patch_tool_round_trip() {
    // Spec (openai-responses-api-spec.md §tools L478):
    // `ApplyPatch { type: "apply_patch" }`. Unit variant with no payload.
    let payload = json!({"type": "apply_patch"});

    let tool: ResponseTool =
        serde_json::from_value(payload.clone()).expect("apply_patch tool should deserialize");
    assert!(matches!(tool, ResponseTool::ApplyPatch(_)));

    let serialized = serde_json::to_value(&tool).expect("apply_patch tool should serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_apply_patch_operation_create_file_round_trip() {
    // Spec (openai-responses-api-spec.md §ApplyPatchCall L242):
    // `CreateFile { diff, path, type: "create_file" }`.
    let payload = json!({
        "type": "create_file",
        "diff": "+ hello world\n",
        "path": "src/greeting.rs",
    });

    let op: ApplyPatchOperation =
        serde_json::from_value(payload.clone()).expect("create_file should deserialize");
    match &op {
        ApplyPatchOperation::CreateFile { diff, path } => {
            assert_eq!(diff, "+ hello world\n");
            assert_eq!(path, "src/greeting.rs");
        }
        other => panic!("expected CreateFile, got {other:?}"),
    }

    let serialized = serde_json::to_value(&op).expect("serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_apply_patch_operation_delete_file_round_trip() {
    // Spec (openai-responses-api-spec.md §ApplyPatchCall L243):
    // `DeleteFile { path, type: "delete_file" }`. No `diff` — whole file is
    // removed, so the payload must deserialize cleanly without one and
    // serialize back without a spurious diff field.
    let payload = json!({
        "type": "delete_file",
        "path": "src/obsolete.rs",
    });

    let op: ApplyPatchOperation =
        serde_json::from_value(payload.clone()).expect("delete_file should deserialize");
    match &op {
        ApplyPatchOperation::DeleteFile { path } => {
            assert_eq!(path, "src/obsolete.rs");
        }
        other => panic!("expected DeleteFile, got {other:?}"),
    }

    let serialized = serde_json::to_value(&op).expect("serialize");
    assert_eq!(serialized, payload);
    // Ensure no stray `diff` key is emitted for delete_file operations.
    assert!(
        serialized.get("diff").is_none(),
        "delete_file must not emit a diff field"
    );
}

#[test]
fn simple_input_message_with_id_does_not_match_item_reference() {
    // Regression: `ItemReference` is declared after `SimpleInputMessage` in
    // the untagged fallback chain, so a `{id, role, content}` payload — the
    // id-carrying shape of [`ResponseInputOutputItem::SimpleInputMessage`] —
    // lands in `SimpleInputMessage` first and does NOT silently drop
    // `role` / `content` by matching the bare-`id` `ItemReference` arm
    // behind it.
    let payload = json!({
        "id": "msg_abc123",
        "role": "user",
        "content": "hello",
    });
    let item: ResponseInputOutputItem =
        serde_json::from_value(payload).expect("message-shaped payload with id must deserialize");
    match &item {
        ResponseInputOutputItem::SimpleInputMessage { role, content, .. } => {
            assert_eq!(role, "user");
            assert!(matches!(content, StringOrContentParts::String(s) if s == "hello"));
        }
        other => panic!("expected SimpleInputMessage, got {other:?}"),
    }
}

#[test]
fn test_apply_patch_operation_update_file_round_trip() {
    // Spec (openai-responses-api-spec.md §ApplyPatchCall L244):
    // `UpdateFile { diff, path, type: "update_file" }`.
    let payload = json!({
        "type": "update_file",
        "diff": "@@ -1,1 +1,1 @@\n-old\n+new\n",
        "path": "src/main.rs",
    });

    let op: ApplyPatchOperation =
        serde_json::from_value(payload.clone()).expect("update_file should deserialize");
    match &op {
        ApplyPatchOperation::UpdateFile { diff, path } => {
            assert_eq!(diff, "@@ -1,1 +1,1 @@\n-old\n+new\n");
            assert_eq!(path, "src/main.rs");
        }
        other => panic!("expected UpdateFile, got {other:?}"),
    }

    let serialized = serde_json::to_value(&op).expect("serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_apply_patch_call_input_item_round_trip() {
    // Spec (openai-responses-api-spec.md §ApplyPatchCall L240-L246):
    // `{ call_id, operation, status, type, id }` with
    // `status: "in_progress" | "completed"` and `type: "apply_patch_call"`.
    let payload = json!({
        "type": "apply_patch_call",
        "call_id": "call_patch_001",
        "operation": {
            "type": "update_file",
            "diff": "@@ -1 +1 @@\n-a\n+b\n",
            "path": "src/lib.rs",
        },
        "status": "completed",
        "id": "apc_01",
    });

    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("apply_patch_call should deserialize");
    match &item {
        ResponseInputOutputItem::ApplyPatchCall {
            call_id,
            operation,
            status,
            id,
            ..
        } => {
            assert_eq!(call_id, "call_patch_001");
            assert_eq!(*status, ApplyPatchCallStatus::Completed);
            assert_eq!(id.as_deref(), Some("apc_01"));
            match operation {
                ApplyPatchOperation::UpdateFile { diff, path } => {
                    assert_eq!(diff, "@@ -1 +1 @@\n-a\n+b\n");
                    assert_eq!(path, "src/lib.rs");
                }
                other => panic!("expected UpdateFile operation, got {other:?}"),
            }
        }
        other => panic!("expected ApplyPatchCall, got {other:?}"),
    }

    let serialized = serde_json::to_value(&item).expect("serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_apply_patch_call_input_item_in_progress_status_and_omitted_id() {
    // Spec (L245): status `"in_progress"` is also legal. `id` is
    // `Option<String>` on the input side, so a newly-minted client-side call
    // may omit it; `skip_serializing_if` keeps it off the wire.
    let payload = json!({
        "type": "apply_patch_call",
        "call_id": "call_patch_002",
        "operation": {"type": "delete_file", "path": "old.rs"},
        "status": "in_progress",
    });

    let item: ResponseInputOutputItem =
        serde_json::from_value(payload.clone()).expect("apply_patch_call should deserialize");
    match &item {
        ResponseInputOutputItem::ApplyPatchCall {
            call_id,
            operation,
            status,
            id,
            ..
        } => {
            assert_eq!(call_id, "call_patch_002");
            assert_eq!(*status, ApplyPatchCallStatus::InProgress);
            assert!(id.is_none(), "id should be absent when omitted on the wire");
            assert!(matches!(operation, ApplyPatchOperation::DeleteFile { .. }));
        }
        other => panic!("expected ApplyPatchCall, got {other:?}"),
    }

    let serialized = serde_json::to_value(&item).expect("serialize");
    assert_eq!(serialized, payload);
    assert!(
        serialized.get("id").is_none(),
        "omitted id must not be serialized back as null",
    );
}

#[test]
fn test_apply_patch_call_output_input_item_completed_round_trip() {
    // Spec (openai-responses-api-spec.md §ApplyPatchCallOutput L248-L251):
    // `{ call_id, status, type, id, output }` with
    // `status: "completed" | "failed"` and `output: optional string`.
    let payload = json!({
        "type": "apply_patch_call_output",
        "call_id": "call_patch_001",
        "status": "completed",
        "id": "apco_01",
        "output": "1 file updated",
    });

    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("apply_patch_call_output should deserialize");
    match &item {
        ResponseInputOutputItem::ApplyPatchCallOutput {
            call_id,
            status,
            id,
            output,
            ..
        } => {
            assert_eq!(call_id, "call_patch_001");
            assert_eq!(*status, ApplyPatchCallOutputStatus::Completed);
            assert_eq!(id.as_deref(), Some("apco_01"));
            assert_eq!(output.as_deref(), Some("1 file updated"));
        }
        other => panic!("expected ApplyPatchCallOutput, got {other:?}"),
    }

    let serialized = serde_json::to_value(&item).expect("serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_apply_patch_call_output_input_item_failed_without_output() {
    // Spec (L251): `output` is optional — a `failed` output with no log text
    // must round-trip without emitting an explicit `null`.
    let payload = json!({
        "type": "apply_patch_call_output",
        "call_id": "call_patch_003",
        "status": "failed",
    });

    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("apply_patch_call_output without output should deserialize");
    match &item {
        ResponseInputOutputItem::ApplyPatchCallOutput {
            call_id,
            status,
            id,
            output,
            ..
        } => {
            assert_eq!(call_id, "call_patch_003");
            assert_eq!(*status, ApplyPatchCallOutputStatus::Failed);
            assert!(id.is_none());
            assert!(output.is_none());
        }
        other => panic!("expected ApplyPatchCallOutput, got {other:?}"),
    }

    let serialized = serde_json::to_value(&item).expect("serialize");
    assert_eq!(serialized, payload);
    assert!(serialized.get("id").is_none());
    assert!(serialized.get("output").is_none());
}

#[test]
fn test_apply_patch_call_output_item_round_trip() {
    // Spec: output-side mirror of the input variant. `id` is always populated
    // by the server on emit, so it appears unconditionally on the wire.
    let payload = json!({
        "type": "apply_patch_call",
        "id": "apc_out_01",
        "call_id": "call_patch_004",
        "operation": {
            "type": "create_file",
            "diff": "+new line\n",
            "path": "src/new.rs",
        },
        "status": "completed",
    });

    let item: ResponseOutputItem = serde_json::from_value(payload.clone())
        .expect("apply_patch_call output item should deserialize");
    match &item {
        ResponseOutputItem::ApplyPatchCall {
            id,
            call_id,
            operation,
            status,
        } => {
            assert_eq!(id, "apc_out_01");
            assert_eq!(call_id, "call_patch_004");
            assert_eq!(*status, ApplyPatchCallStatus::Completed);
            assert!(matches!(operation, ApplyPatchOperation::CreateFile { .. }));
        }
        other => panic!("expected ResponseOutputItem::ApplyPatchCall, got {other:?}"),
    }

    let serialized = serde_json::to_value(&item).expect("serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_apply_patch_call_output_response_item_round_trip() {
    // Spec: output-side mirror of `ApplyPatchCallOutput`. `id` is required on
    // the output wire.
    let payload = json!({
        "type": "apply_patch_call_output",
        "id": "apco_out_01",
        "call_id": "call_patch_005",
        "status": "failed",
        "output": "merge conflict at src/lib.rs:42",
    });

    let item: ResponseOutputItem = serde_json::from_value(payload.clone())
        .expect("apply_patch_call_output output item should deserialize");
    match &item {
        ResponseOutputItem::ApplyPatchCallOutput {
            id,
            call_id,
            status,
            output,
        } => {
            assert_eq!(id, "apco_out_01");
            assert_eq!(call_id, "call_patch_005");
            assert_eq!(*status, ApplyPatchCallOutputStatus::Failed);
            assert_eq!(output.as_deref(), Some("merge conflict at src/lib.rs:42"));
        }
        other => panic!("expected ResponseOutputItem::ApplyPatchCallOutput, got {other:?}"),
    }

    let serialized = serde_json::to_value(&item).expect("serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_apply_patch_operation_rejects_unknown_fields() {
    // P5 fail-fast contract: extra fields on an operation variant must be
    // rejected rather than silently dropped. `deny_unknown_fields` on the
    // `ApplyPatchOperation` enum enforces this per-variant.
    //
    // Regression for CodeRabbit feedback on PR #1339: a `delete_file`
    // operation carrying a stray `diff` key would otherwise deserialize
    // successfully and lose the foreign field, masking client bugs that
    // send the wrong operation shape.
    let stray_diff_on_delete = json!({
        "type": "delete_file",
        "path": "src/obsolete.rs",
        "diff": "should not be accepted",
    });
    assert!(
        serde_json::from_value::<ApplyPatchOperation>(stray_diff_on_delete).is_err(),
        "delete_file must reject a stray `diff` field per deny_unknown_fields"
    );

    // A stray foreign key on a variant that does carry `diff` / `path` must
    // also be rejected — deny_unknown_fields is not relaxed for the
    // create_file / update_file shapes.
    let foreign_key_on_create = json!({
        "type": "create_file",
        "diff": "+ hi\n",
        "path": "src/new.rs",
        "not_a_field": "nope",
    });
    assert!(
        serde_json::from_value::<ApplyPatchOperation>(foreign_key_on_create).is_err(),
        "create_file must reject foreign keys per deny_unknown_fields"
    );

    let foreign_key_on_update = json!({
        "type": "update_file",
        "diff": "@@ -1 +1 @@\n-a\n+b\n",
        "path": "src/main.rs",
        "mode": "force",
    });
    assert!(
        serde_json::from_value::<ApplyPatchOperation>(foreign_key_on_update).is_err(),
        "update_file must reject foreign keys per deny_unknown_fields"
    );

    // Sanity: the spec-canonical shapes still deserialize cleanly after
    // the tightening.
    for payload in [
        json!({"type": "create_file", "diff": "+ hi\n", "path": "src/new.rs"}),
        json!({"type": "delete_file", "path": "src/old.rs"}),
        json!({"type": "update_file", "diff": "@@ -1 +1 @@\n-a\n+b\n", "path": "src/main.rs"}),
    ] {
        assert!(
            serde_json::from_value::<ApplyPatchOperation>(payload.clone()).is_ok(),
            "spec-canonical shape must still deserialize: {payload}"
        );
    }
}

#[test]
fn test_apply_patch_tool_choice_round_trip() {
    // Spec (openai-responses-api-spec.md §tool_choice L424):
    // `ToolChoiceApplyPatch { type: "apply_patch" }`. Pairs with the
    // `ResponseTool::ApplyPatch` declaration so callers can force usage.
    let payload = json!({"type": "apply_patch"});
    let choice: ResponsesToolChoice = serde_json::from_value(payload.clone())
        .expect("apply_patch tool_choice should deserialize");
    match &choice {
        ResponsesToolChoice::ApplyPatch { tool_type } => {
            assert_eq!(*tool_type, ApplyPatchToolChoiceTag::ApplyPatch);
        }
        other => panic!("expected ResponsesToolChoice::ApplyPatch, got {other:?}"),
    }

    let serialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_apply_patch_request_validate_accepts_relaxed_shapes() {
    // Regression for CodeRabbit feedback on PR #1339: the `validate_input_item`
    // arms for `ApplyPatchCall` and `ApplyPatchCallOutput` intentionally do
    // no content checking — the spec permits empty/absent `output` on the
    // call-output side (L251), and the `ApplyPatchOperation` enum
    // structurally enforces the `diff` / `path` shape so an empty `diff`
    // string on `create_file` / `update_file` is spec-legal. This test
    // locks those relaxed branches in so they cannot regress back to a
    // stricter non-empty check.
    //
    // Pair each apply_patch item with a message to exercise these relaxed
    // shapes within a mixed-item request.
    use validator::Validate;

    let user_msg = json!({"role": "user", "content": "hi"});

    // (a) apply_patch_call_output with `output: ""` — empty-string log
    // must validate cleanly because the output-empty path was intentionally
    // omitted (cf. the `custom_tool_call_output_empty` check we did NOT
    // mirror here).
    let empty_output: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [
            user_msg.clone(),
            {
                "type": "apply_patch_call_output",
                "call_id": "call_patch_1",
                "status": "completed",
                "output": "",
            }
        ]
    }))
    .expect("request should deserialize");
    assert!(
        empty_output.validate().is_ok(),
        "empty ApplyPatchCallOutput.output string must pass validation"
    );

    // (b) apply_patch_call_output with `output` omitted entirely — spec
    // L251 marks `output` as optional, so a no-log `failed` output must
    // validate without raising.
    let omitted_output: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [
            user_msg.clone(),
            {
                "type": "apply_patch_call_output",
                "call_id": "call_patch_2",
                "status": "failed",
            }
        ]
    }))
    .expect("request should deserialize");
    assert!(
        omitted_output.validate().is_ok(),
        "omitted ApplyPatchCallOutput.output must pass validation"
    );

    // (c) apply_patch_call UpdateFile with `diff: ""` — an empty-diff
    // update is structurally legal (the `ApplyPatchOperation` enum only
    // enforces presence of the fields, not their contents) and the
    // validator intentionally does not content-check the operation.
    let empty_update_diff: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [
            user_msg,
            {
                "type": "apply_patch_call",
                "call_id": "call_patch_3",
                "operation": {
                    "type": "update_file",
                    "diff": "",
                    "path": "src/main.rs"
                },
                "status": "completed"
            }
        ]
    }))
    .expect("request should deserialize");
    assert!(
        empty_update_diff.validate().is_ok(),
        "empty ApplyPatchCall.operation.diff on update_file must pass validation"
    );
}

/// `ResponseInputOutputItem::LocalShellCallOutput` carries a string
/// `output` + optional `status`. Spec
/// (openai-responses-api-spec.md §LocalShellCallOutput L224-226):
/// `{ id, output, type, status }`.
#[test]
fn local_shell_call_output_input_item_round_trips_spec_shape() {
    // With status present.
    let payload_with_status = json!({
        "type": "local_shell_call_output",
        "id": "lso_1",
        "output": "{\"exit_code\":0,\"stdout\":\"hello\\n\",\"stderr\":\"\"}",
        "status": "completed"
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload_with_status.clone())
        .expect("local_shell_call_output should deserialize");
    match &item {
        ResponseInputOutputItem::LocalShellCallOutput { id, output, status } => {
            assert_eq!(id, "lso_1");
            assert!(output.contains("exit_code"));
            assert_eq!(*status, Some(LocalShellCallStatus::Completed));
        }
        other => panic!("expected LocalShellCallOutput, got {other:?}"),
    }
    assert_eq!(
        serde_json::to_value(&item).expect("serialize"),
        payload_with_status,
    );

    // Without status — SDK v2.8.1 types the field as Optional.
    let payload_no_status = json!({
        "type": "local_shell_call_output",
        "id": "lso_2",
        "output": "raw log"
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload_no_status.clone())
        .expect("local_shell_call_output without status should deserialize");
    match &item {
        ResponseInputOutputItem::LocalShellCallOutput { id, output, status } => {
            assert_eq!(id, "lso_2");
            assert_eq!(output, "raw log");
            assert!(status.is_none());
        }
        other => panic!("expected LocalShellCallOutput, got {other:?}"),
    }
    // No `"status": null` should leak via skip_serializing_if.
    assert_eq!(
        serde_json::to_value(&item).expect("serialize"),
        payload_no_status,
    );
}

/// Output-side mirror: `ResponseOutputItem::LocalShellCall` +
/// `LocalShellCallOutput` round-trip the same on-wire shape the input-side
/// variants carry. Spec (openai-responses-api-spec.md L507-516) lists both
/// under `output: array of ResponseOutputItem`.
#[test]
fn local_shell_output_item_variants_round_trip_spec_shape() {
    let call_payload = json!({
        "type": "local_shell_call",
        "id": "ls_out_1",
        "call_id": "call_ls_out_1",
        "action": {
            "type": "exec",
            "command": ["ls", "-la"],
            "env": {}
        },
        "status": "incomplete"
    });
    let call_item: ResponseOutputItem = serde_json::from_value(call_payload.clone())
        .expect("local_shell_call output item should deserialize");
    match &call_item {
        ResponseOutputItem::LocalShellCall {
            id,
            call_id,
            action,
            status,
        } => {
            assert_eq!(id, "ls_out_1");
            assert_eq!(call_id, "call_ls_out_1");
            assert_eq!(*status, LocalShellCallStatus::Incomplete);
            match action {
                LocalShellExec::Exec { command, .. } => {
                    assert_eq!(command, &vec!["ls".to_string(), "-la".to_string()]);
                }
            }
        }
        other => panic!("expected ResponseOutputItem::LocalShellCall, got {other:?}"),
    }
    assert_eq!(
        serde_json::to_value(&call_item).expect("serialize"),
        call_payload,
    );

    let output_payload = json!({
        "type": "local_shell_call_output",
        "id": "lso_out_1",
        "output": "{\"exit_code\":0}",
        "status": "completed"
    });
    let output_item: ResponseOutputItem = serde_json::from_value(output_payload.clone())
        .expect("local_shell_call_output output item should deserialize");
    match &output_item {
        ResponseOutputItem::LocalShellCallOutput { id, output, status } => {
            assert_eq!(id, "lso_out_1");
            assert!(output.contains("exit_code"));
            assert_eq!(*status, Some(LocalShellCallStatus::Completed));
        }
        other => panic!("expected ResponseOutputItem::LocalShellCallOutput, got {other:?}"),
    }
    assert_eq!(
        serde_json::to_value(&output_item).expect("serialize"),
        output_payload,
    );
}

// ---------------------------------------------------------------------------
// T11: hosted-MCP protocol-surface coverage
//
// Spec refs:
//   .claude/_audit/openai-responses-api-spec.md L441-445 (McpTool: allowed_tools
//   union, connector_id, defer_loading), L253-255 (McpListTools), L264-266
//   (McpCall). SDK reference: openai==2.8.1 `types/responses/tool.py::Mcp`
//   (connector_id literal set, allowed_tools union) and
//   `types/responses/response_input_item.py::{McpCall, McpListTools}`.
// ---------------------------------------------------------------------------

/// Backward compat: pre-T11 `allowed_tools: ["foo","bar"]` wire shape still
/// deserializes via the untagged `McpAllowedTools::List` variant. Verifies the
/// Postel-style union migration is wire-compatible with existing callers.
#[test]
fn test_mcp_tool_allowed_tools_list_backward_compat() {
    let tool: McpTool = serde_json::from_value(json!({
        "server_label": "deepwiki",
        "allowed_tools": ["ask_question", "read_wiki_structure"]
    }))
    .expect("legacy list form should deserialize into McpAllowedTools::List");

    match &tool.allowed_tools {
        Some(McpAllowedTools::List(names)) => {
            assert_eq!(
                names,
                &vec![
                    "ask_question".to_string(),
                    "read_wiki_structure".to_string()
                ]
            );
        }
        other => panic!("expected McpAllowedTools::List, got {other:?}"),
    }

    let serialized = serde_json::to_value(&tool).expect("serialize");
    assert_eq!(
        serialized["allowed_tools"],
        json!(["ask_question", "read_wiki_structure"])
    );
}

/// `allowed_tools` object filter with only `read_only` set round-trips into
/// `McpAllowedTools::Filter`.
#[test]
fn test_mcp_tool_allowed_tools_filter_read_only_round_trip() {
    let payload = json!({
        "server_label": "deepwiki",
        "allowed_tools": { "read_only": true }
    });
    let tool: McpTool = serde_json::from_value(payload.clone())
        .expect("filter form with read_only should deserialize");

    match &tool.allowed_tools {
        Some(McpAllowedTools::Filter(filter)) => {
            assert_eq!(filter.read_only, Some(true));
            assert_eq!(filter.tool_names, None);
        }
        other => panic!("expected McpAllowedTools::Filter, got {other:?}"),
    }

    let serialized = serde_json::to_value(&tool).expect("serialize");
    assert_eq!(serialized["allowed_tools"], json!({ "read_only": true }));
}

/// Typoed keys on the `McpToolFilter` branch fail fast rather than silently
/// collapsing to an empty filter (which would broaden tool exposure downstream).
///
/// `McpAllowedTools` is `#[serde(untagged)]`, so a typoed object fails the
/// `Filter` arm (via `deny_unknown_fields`) and the `List` arm (wrong type),
/// surfacing serde's generic "did not match any variant" rejection. The
/// important guarantee is that the payload is rejected rather than silently
/// deserialized into an empty filter.
#[test]
fn test_mcp_tool_allowed_tools_filter_rejects_unknown_fields() {
    let err = serde_json::from_value::<McpTool>(json!({
        "server_label": "deepwiki",
        "allowed_tools": { "tool_namse": ["x"] }, // typo
    }))
    .expect_err("typoed filter key must not deserialize");
    // Regression guard: under the pre-T11 `Option<Vec<String>>` wire shape the
    // same payload was also rejected (wrong type). The union migration MUST
    // preserve that rejection — empty filters would broaden MCP tool exposure.
    let msg = err.to_string();
    assert!(
        !msg.is_empty(),
        "serde should surface some rejection message, got empty string",
    );
}

/// `allowed_tools` object filter with only `tool_names` set round-trips into
/// `McpAllowedTools::Filter`.
#[test]
fn test_mcp_tool_allowed_tools_filter_tool_names_round_trip() {
    let payload = json!({
        "server_label": "deepwiki",
        "allowed_tools": { "tool_names": ["a", "b"] }
    });
    let tool: McpTool = serde_json::from_value(payload.clone())
        .expect("filter form with tool_names should deserialize");

    match &tool.allowed_tools {
        Some(McpAllowedTools::Filter(filter)) => {
            assert_eq!(filter.read_only, None);
            assert_eq!(
                filter.tool_names.as_deref(),
                Some(["a".to_string(), "b".to_string()].as_slice())
            );
        }
        other => panic!("expected McpAllowedTools::Filter, got {other:?}"),
    }

    let serialized = serde_json::to_value(&tool).expect("serialize");
    assert_eq!(
        serialized["allowed_tools"],
        json!({ "tool_names": ["a", "b"] })
    );
}

/// `connector_id` deserializes into the [`McpConnectorId`] enum; all eight spec
/// literal variants map correctly and round-trip back to the same wire string.
#[test]
fn test_mcp_tool_connector_id_round_trip() {
    // Map wire value -> enum variant for every connector in SDK 2.8.1
    // `types/responses/tool.py::Mcp.connector_id`.
    let cases: &[(&str, McpConnectorId)] = &[
        ("connector_dropbox", McpConnectorId::Dropbox),
        ("connector_gmail", McpConnectorId::Gmail),
        ("connector_googlecalendar", McpConnectorId::GoogleCalendar),
        ("connector_googledrive", McpConnectorId::GoogleDrive),
        ("connector_microsoftteams", McpConnectorId::MicrosoftTeams),
        ("connector_outlookcalendar", McpConnectorId::OutlookCalendar),
        ("connector_outlookemail", McpConnectorId::OutlookEmail),
        ("connector_sharepoint", McpConnectorId::SharePoint),
    ];

    for (wire, expected) in cases {
        let tool: McpTool = serde_json::from_value(json!({
            "server_label": "ctr",
            "connector_id": wire,
        }))
        .unwrap_or_else(|e| panic!("connector_id={wire} should deserialize: {e}"));
        assert_eq!(tool.connector_id, Some(*expected), "connector_id={wire}");

        let serialized = serde_json::to_value(&tool).expect("serialize");
        assert_eq!(serialized["connector_id"], json!(wire));
    }
}

/// `defer_loading` optional bool round-trips; unknown `connector_id` values are
/// rejected by the enum parser (no silent `Unknown` catch-all).
#[test]
fn test_mcp_tool_defer_loading_round_trip_and_unknown_connector_rejected() {
    let tool: McpTool = serde_json::from_value(json!({
        "server_label": "deepwiki",
        "defer_loading": true,
    }))
    .expect("defer_loading should deserialize");
    assert_eq!(tool.defer_loading, Some(true));
    let serialized = serde_json::to_value(&tool).expect("serialize");
    assert_eq!(serialized["defer_loading"], json!(true));

    // Unknown connector_id must fail-fast (no Unknown silent fallback).
    let err = serde_json::from_value::<McpTool>(json!({
        "server_label": "deepwiki",
        "connector_id": "connector_totally_made_up",
    }))
    .unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("connector_"),
        "expected connector enum error, got: {msg}"
    );
}

/// Legacy McpTool payloads (no `connector_id`, `defer_loading`, or
/// `allowed_tools`) still deserialize cleanly with all new fields as `None`.
#[test]
fn test_mcp_tool_legacy_payload_still_deserializes() {
    let tool: McpTool = serde_json::from_value(json!({
        "server_label": "deepwiki",
        "server_url": "https://mcp.deepwiki.example",
    }))
    .expect("legacy payload should deserialize");
    assert_eq!(tool.allowed_tools, None);
    assert_eq!(tool.connector_id, None);
    assert_eq!(tool.defer_loading, None);

    // Serialization should not emit the absent optional fields.
    let serialized = serde_json::to_value(&tool).expect("serialize");
    assert!(serialized.get("allowed_tools").is_none());
    assert!(serialized.get("connector_id").is_none());
    assert!(serialized.get("defer_loading").is_none());
}

/// Spec contract (openai-responses-api-spec.md L445): `server_url` XOR
/// `connector_id` is required. A payload that sets both MUST be rejected by
/// validation so downstream target resolution is unambiguous.
#[test]
fn test_validate_tools_mcp_server_url_and_connector_id_conflict() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": "hi",
        "tools": [{
            "type": "mcp",
            "server_label": "deepwiki",
            "server_url": "https://mcp.deepwiki.example",
            "connector_id": "connector_dropbox",
        }],
    }))
    .expect("deserialize");
    let err = request
        .validate()
        .expect_err("server_url + connector_id must fail validation");
    assert!(
        format!("{err:?}").contains("mcp_tool_conflicting_targets"),
        "expected mcp_tool_conflicting_targets, got: {err:?}"
    );
}

/// Input-item `mcp_call` minimal payload (required-only) round-trips cleanly.
/// Required fields per SDK 2.8.1 `response_input_item.py::McpCall`: `id`,
/// `arguments`, `name`, `server_label`, `type`.
#[test]
fn test_mcp_call_input_item_minimal_round_trip() {
    let payload = json!({
        "type": "mcp_call",
        "id": "mcp_call_1",
        "arguments": "{\"query\":\"hello\"}",
        "name": "ask_question",
        "server_label": "deepwiki",
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("mcp_call minimal input item should deserialize");

    match &item {
        ResponseInputOutputItem::McpCall {
            id,
            arguments,
            name,
            server_label,
            approval_request_id,
            error,
            output,
            status,
        } => {
            assert_eq!(id, "mcp_call_1");
            assert_eq!(arguments, "{\"query\":\"hello\"}");
            assert_eq!(name, "ask_question");
            assert_eq!(server_label, "deepwiki");
            assert_eq!(approval_request_id, &None);
            assert_eq!(error, &None);
            assert_eq!(output, &None);
            assert_eq!(status, &None);
        }
        other => panic!("expected McpCall, got {other:?}"),
    }

    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// Input-item `mcp_call` full payload including all optional fields round-trips
/// byte-for-byte.
#[test]
fn test_mcp_call_input_item_full_round_trip() {
    let payload = json!({
        "type": "mcp_call",
        "id": "mcp_call_2",
        "arguments": "{\"query\":\"hello\"}",
        "name": "ask_question",
        "server_label": "deepwiki",
        "approval_request_id": "apr_1",
        "error": null,
        "output": "{\"answer\":\"42\"}",
        "status": "completed",
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("mcp_call full input item should deserialize");

    match &item {
        ResponseInputOutputItem::McpCall {
            approval_request_id,
            output,
            status,
            ..
        } => {
            assert_eq!(approval_request_id.as_deref(), Some("apr_1"));
            assert_eq!(output.as_deref(), Some("{\"answer\":\"42\"}"));
            assert_eq!(status.as_deref(), Some("completed"));
        }
        other => panic!("expected McpCall, got {other:?}"),
    }

    // The `error: null` field skips serializing, so compare against the
    // absent-error shape on re-serialization.
    let expected_serialized = json!({
        "type": "mcp_call",
        "id": "mcp_call_2",
        "arguments": "{\"query\":\"hello\"}",
        "name": "ask_question",
        "server_label": "deepwiki",
        "approval_request_id": "apr_1",
        "output": "{\"answer\":\"42\"}",
        "status": "completed",
    });
    assert_eq!(
        serde_json::to_value(&item).expect("serialize"),
        expected_serialized
    );
}

/// Structured `mcp_call.error` variants round-trip byte-for-byte on both the
/// input and output item shapes.
#[test]
fn test_mcp_call_structured_error_round_trips() {
    let errors = [
        json!({"type": "mcp_protocol_error", "code": -32601, "message": "method not found"}),
        json!({"type": "mcp_tool_execution_error", "content": "rate limited"}),
        json!({"type": "mcp_tool_execution_error", "content": [{"type": "text", "text": "boom"}]}),
        json!({"type": "http_error", "code": 502, "message": "bad gateway"}),
    ];
    for error in errors {
        let input_payload = json!({
            "type": "mcp_call",
            "id": "mcp_call_3",
            "arguments": "{}",
            "name": "ask_question",
            "server_label": "deepwiki",
            "error": error,
        });
        let item: ResponseInputOutputItem = serde_json::from_value(input_payload.clone())
            .unwrap_or_else(|e| panic!("structured error should deserialize: {e}"));
        assert_eq!(
            serde_json::to_value(&item).expect("serialize"),
            input_payload
        );

        let output_payload = json!({
            "type": "mcp_call",
            "id": "mcp_call_3",
            "status": "failed",
            "arguments": "{}",
            "name": "ask_question",
            "output": "",
            "server_label": "deepwiki",
            "error": error,
        });
        let item: ResponseOutputItem = serde_json::from_value(output_payload.clone())
            .unwrap_or_else(|e| panic!("structured error should deserialize: {e}"));
        assert_eq!(
            serde_json::to_value(&item).expect("serialize"),
            output_payload
        );
    }
}

/// Legacy plain-string `mcp_call.error` (pre-union wire shape, still present in
/// stored history) coerces to the tool-execution variant so replay serializes
/// the object form OpenAI now requires.
#[test]
fn test_mcp_call_legacy_string_error_coerces_to_structured() {
    let item: ResponseInputOutputItem = serde_json::from_value(json!({
        "type": "mcp_call",
        "id": "mcp_call_4",
        "arguments": "{}",
        "name": "brave_web_search",
        "server_label": "brave",
        "status": "failed",
        "error": "Tool call failed: rate limited",
    }))
    .expect("legacy string error should still deserialize");

    match &item {
        ResponseInputOutputItem::McpCall { error, .. } => {
            assert_eq!(
                error,
                &Some(McpToolCallError::execution(
                    "Tool call failed: rate limited"
                ))
            );
        }
        other => panic!("expected McpCall, got {other:?}"),
    }
    assert_eq!(
        serde_json::to_value(&item).expect("serialize")["error"],
        json!({"type": "mcp_tool_execution_error", "content": "Tool call failed: rate limited"})
    );

    let item: ResponseOutputItem = serde_json::from_value(json!({
        "type": "mcp_call",
        "id": "mcp_call_4",
        "status": "failed",
        "arguments": "{}",
        "name": "brave_web_search",
        "output": "",
        "server_label": "brave",
        "error": "Tool call failed: rate limited",
    }))
    .expect("legacy string error should still deserialize");
    assert_eq!(
        serde_json::to_value(&item).expect("serialize")["error"],
        json!({"type": "mcp_tool_execution_error", "content": "Tool call failed: rate limited"})
    );
}

/// Input-item `mcp_list_tools` round-trips with a non-empty `tools` array; the
/// optional `error` field is omitted on serialize when absent.
#[test]
fn test_mcp_list_tools_input_item_round_trip() {
    let payload = json!({
        "type": "mcp_list_tools",
        "id": "mcplist_1",
        "server_label": "deepwiki",
        "tools": [
            {
                "name": "ask_question",
                "description": "Ask the wiki a question",
                "input_schema": {"type": "object", "properties": {}},
            },
            {
                "name": "read_wiki_structure",
                "input_schema": {"type": "object"},
            }
        ],
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("mcp_list_tools input item should deserialize");

    match &item {
        ResponseInputOutputItem::McpListTools {
            id,
            server_label,
            tools,
            error,
        } => {
            assert_eq!(id, "mcplist_1");
            assert_eq!(server_label, "deepwiki");
            assert_eq!(tools.len(), 2);
            assert_eq!(tools[0].name, "ask_question");
            assert_eq!(
                tools[0].description.as_deref(),
                Some("Ask the wiki a question")
            );
            assert_eq!(tools[1].name, "read_wiki_structure");
            assert_eq!(tools[1].description, None);
            assert_eq!(error, &None);
        }
        other => panic!("expected McpListTools, got {other:?}"),
    }

    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

/// Symmetry check: `ResponseOutputItem::McpListTools` carries the same
/// optional `error` field as its input-side counterpart so a failing list-tools
/// item can round-trip emit → replay losslessly.
#[test]
fn test_mcp_list_tools_output_item_error_round_trip() {
    let payload = json!({
        "type": "mcp_list_tools",
        "id": "mcplist_out_1",
        "server_label": "deepwiki",
        "tools": [],
        "error": "server unreachable",
    });
    let item: ResponseOutputItem = serde_json::from_value(payload.clone())
        .expect("mcp_list_tools output item with error should deserialize");
    match &item {
        ResponseOutputItem::McpListTools { tools, error, .. } => {
            assert!(tools.is_empty());
            assert_eq!(error.as_deref(), Some("server unreachable"));
        }
        other => panic!("expected ResponseOutputItem::McpListTools, got {other:?}"),
    }
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);

    // error absent: field is omitted rather than emitted as null.
    let payload_no_error = json!({
        "type": "mcp_list_tools",
        "id": "mcplist_out_2",
        "server_label": "deepwiki",
        "tools": [],
    });
    let item_no_error: ResponseOutputItem = serde_json::from_value(payload_no_error.clone())
        .expect("mcp_list_tools output item without error should deserialize");
    match &item_no_error {
        ResponseOutputItem::McpListTools { error, .. } => assert_eq!(error, &None),
        other => panic!("expected ResponseOutputItem::McpListTools, got {other:?}"),
    }
    assert_eq!(
        serde_json::to_value(&item_no_error).expect("serialize"),
        payload_no_error
    );
}

/// Input-item `mcp_list_tools` with a populated `error` field round-trips.
#[test]
fn test_mcp_list_tools_input_item_with_error_round_trip() {
    let payload = json!({
        "type": "mcp_list_tools",
        "id": "mcplist_2",
        "server_label": "deepwiki",
        "tools": [],
        "error": "server unreachable",
    });
    let item: ResponseInputOutputItem = serde_json::from_value(payload.clone())
        .expect("mcp_list_tools with error should deserialize");

    match &item {
        ResponseInputOutputItem::McpListTools { tools, error, .. } => {
            assert!(tools.is_empty());
            assert_eq!(error.as_deref(), Some("server unreachable"));
        }
        other => panic!("expected McpListTools, got {other:?}"),
    }

    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

// ============================================================================
// Request shapes the public API rejects with 400 (smg-lab #134)
// ============================================================================

fn plain_request(body: serde_json::Value) -> Result<ResponsesRequest, serde_json::Error> {
    serde_json::from_value(body)
}

/// The validator's verdict in its debug form (codes and messages): the tests
/// assert the expected code is in it, which an accepted request (`Ok(())`)
/// never satisfies.
fn validation_code(request: &ResponsesRequest) -> String {
    format!("{:?}", request.validate())
}

#[test]
fn unknown_top_level_parameter_is_rejected_at_the_body_parser() {
    let err = plain_request(json!({"model": "m", "input": "hi", "frobnicate": true}))
        .expect_err("an unknown top-level parameter must not deserialize");
    assert!(err.to_string().contains("frobnicate"), "{err}");
}

#[test]
fn background_and_the_sampling_extensions_stay_accepted() {
    let request = plain_request(json!({
        "model": "m", "input": "hi", "background": true, "stop": ["END"],
        "top_k": 40, "min_p": 0.05, "repetition_penalty": 1.1,
        "frequency_penalty": 0.5, "presence_penalty": 0.3
    }))
    .expect("declared parameters deserialize");
    assert_eq!(request.background, Some(true));
    assert!(request.validate().is_ok());
}

/// `background: true` with `store: false` is accepted as the public API
/// accepts it (the response is kept for its polling window), like every other
/// pairing of the two parameters.
#[test]
fn background_without_storage_is_accepted() {
    for body in [
        json!({"model": "m", "input": "hi", "background": true, "store": false, "max_output_tokens": 64}),
        json!({"model": "m", "input": "hi", "background": true, "store": true}),
        json!({"model": "m", "input": "hi", "background": true}),
        json!({"model": "m", "input": "hi", "background": false, "store": false}),
        json!({"model": "m", "input": "hi", "store": false}),
    ] {
        let request = plain_request(body.clone()).unwrap();
        assert!(request.validate().is_ok(), "{body} must be accepted");
    }
}

/// `top_p` above 1, more than four `stop` sequences and a `stop` sequence
/// longer than its bound (an extension of the Responses request) name the
/// bound crossed, as on Chat Completions.
#[test]
fn bounds_crossed_are_named_as_the_public_api_names_them() {
    for (field, value, code) in [
        ("top_p", json!(1.5), "decimal_above_max_value"),
        ("top_p", json!(0.0), "decimal_below_min_value"),
        (
            "stop",
            json!(["a", "b", "c", "d", "e"]),
            "array_above_max_length",
        ),
        ("stop", json!(["s".repeat(1025)]), "stop_sequence_too_long"),
    ] {
        let mut body = json!({"model": "m", "input": "hi"});
        body[field] = value;
        let request = plain_request(body).unwrap();
        let errors = request.validate().unwrap_err();
        assert_eq!(errors.field_errors()[field][0].code, code, "{field}");
    }
    for (field, value) in [
        ("top_p", json!(1.0)),
        ("stop", json!(["a", "b", "c", "d"])),
        ("stop", json!(["s".repeat(1024)])),
    ] {
        let mut body = json!({"model": "m", "input": "hi"});
        body[field] = value;
        assert!(
            plain_request(body).unwrap().validate().is_ok(),
            "{field} within its bound"
        );
    }
}

#[test]
fn unknown_input_message_role_is_rejected() {
    let request = plain_request(json!({
        "model": "m",
        "input": [{"type": "message", "role": "robot", "content": "hi"}]
    }))
    .unwrap();
    let code = validation_code(&request);
    assert!(
        code.contains("invalid_value") && code.contains("robot"),
        "{code}"
    );

    for role in ["assistant", "system", "developer", "user"] {
        let request = plain_request(json!({
            "model": "m",
            "input": [{"type": "message", "role": role, "content": "hi"}]
        }))
        .unwrap();
        assert!(request.validate().is_ok(), "{role} is an input role");
    }
}

/// `max_output_tokens` takes any count from 1, as `max_tokens` does on the
/// chat endpoint; the vendors' Responses contracts accept the small values
/// their conformance cases send (8 for a one-word answer).
#[test]
fn max_output_tokens_below_one_is_rejected_and_small_values_pass() {
    // The range rule's own code; the public API's `integer_below_min_value`
    // is what the body extractor makes of a `range` error with a `min`.
    let request =
        plain_request(json!({"model": "m", "input": "hi", "max_output_tokens": 0})).unwrap();
    assert!(validation_code(&request).contains("range"));
    for value in [1, 8, 16] {
        let request =
            plain_request(json!({"model": "m", "input": "hi", "max_output_tokens": value}))
                .unwrap();
        assert!(request.validate().is_ok(), "max_output_tokens {value}");
    }
}

#[test]
fn metadata_limits_are_enforced() {
    let too_many: serde_json::Map<String, serde_json::Value> =
        (0..17).map(|i| (format!("k{i}"), json!("v"))).collect();
    let request =
        plain_request(json!({"model": "m", "input": "hi", "metadata": too_many})).unwrap();
    assert!(validation_code(&request).contains("object_above_max_properties"));

    let request =
        plain_request(json!({"model": "m", "input": "hi", "metadata": {"k": "v".repeat(600)}}))
            .unwrap();
    assert!(validation_code(&request).contains("string_above_max_length"));

    let request =
        plain_request(json!({"model": "m", "input": "hi", "metadata": {"k": "v".repeat(512)}}))
            .unwrap();
    assert!(
        request.validate().is_ok(),
        "512 characters is the maximum, not over it"
    );
}

/// A Response reads as the public API writes one: its `metadata` may be
/// `null`, which reads as the empty map, and `incomplete_details.reason` may be
/// any of the four reasons the public API lists.
#[test]
fn a_response_with_null_metadata_or_any_listed_incomplete_reason_parses() {
    let mut response = json!({
        "id": "resp_incomplete",
        "object": "response",
        "created_at": 1,
        "status": "incomplete",
        "error": null,
        "incomplete_details": null,
        "instructions": null,
        "max_output_tokens": null,
        "model": "gpt-5.6",
        "output": [],
        "parallel_tool_calls": true,
        "previous_response_id": null,
        "reasoning": null,
        "store": true,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": null,
        "user": null,
        "metadata": null
    });
    for reason in [
        "max_output_tokens",
        "max_messages",
        "content_filter",
        "steered",
    ] {
        response["incomplete_details"] = json!({"reason": reason});
        let parsed: ResponsesResponse = serde_json::from_value(response.clone())
            .unwrap_or_else(|e| panic!("a Response incomplete for {reason}: {e}"));
        assert!(parsed.metadata.is_empty());
        let written = serde_json::to_value(&parsed).unwrap();
        assert_eq!(written["incomplete_details"], json!({"reason": reason}));
        assert_eq!(written["metadata"], json!({}));
    }

    // A populated map still reads as sent.
    response["metadata"] = json!({"k": "v"});
    let parsed: ResponsesResponse = serde_json::from_value(response).unwrap();
    assert_eq!(parsed.metadata.get("k"), Some(&json!("v")));
}

#[test]
fn function_tool_parameters_must_be_an_object() {
    let request = plain_request(json!({
        "model": "m", "input": "hi",
        "tools": [{"type": "function", "name": "f", "parameters": "not-an-object"}]
    }))
    .unwrap();
    let code = validation_code(&request);
    assert!(
        code.contains("invalid_type") && code.contains("tools[0].parameters"),
        "{code}"
    );
}

/// The public API's function-tool keys are checked for shape as the custom
/// tool's typed fields are: `async` and `defer_loading` a boolean,
/// `allowed_callers` an array of strings, `output_schema` an object, each also
/// `null`, on a function tool alone or in a namespace.
#[test]
fn function_tool_keys_must_have_the_spec_shapes() {
    use serde_json::Value;
    let tool = |key: &str, value: &Value| {
        let mut tool = json!({"type": "function", "name": "f", "parameters": {}});
        tool[key] = value.clone();
        tool
    };
    for (key, value, expected) in [
        (
            "async",
            json!("yes"),
            "expected a boolean, but got a string",
        ),
        (
            "defer_loading",
            json!(1),
            "expected a boolean, but got a number",
        ),
        (
            "allowed_callers",
            json!("direct"),
            "expected an array of strings, but got a string",
        ),
        (
            "allowed_callers",
            json!(["direct", 1]),
            "expected an array of strings, but got a number",
        ),
        (
            "output_schema",
            json!("object"),
            "expected an object, but got a string",
        ),
    ] {
        let request = plain_request(json!({
            "model": "m", "input": "hi", "tools": [tool(key, &value)]
        }))
        .unwrap();
        let code = validation_code(&request);
        assert!(
            code.contains("invalid_type")
                && code.contains(&format!("tools[0].{key}"))
                && code.contains(expected),
            "{key}={value}: {code}"
        );

        let namespaced = plain_request(json!({
            "model": "m", "input": "hi",
            "tools": [{"type": "namespace", "name": "ns", "description": "d",
                       "tools": [tool(key, &value)]}]
        }))
        .unwrap();
        let code = validation_code(&namespaced);
        assert!(
            code.contains(&format!("tools[0].tools[0].{key}")),
            "{key}={value}: {code}"
        );
    }
    for (key, value) in [
        ("async", json!(false)),
        ("defer_loading", Value::Null),
        ("allowed_callers", json!(["programmatic"])),
        ("allowed_callers", Value::Null),
        ("output_schema", json!({"type": "object"})),
        ("output_schema", Value::Null),
    ] {
        let request = plain_request(json!({
            "model": "m", "input": "hi", "tools": [tool(key, &value)]
        }))
        .unwrap();
        assert!(request.validate().is_ok(), "{key}={value}");
    }
}

fn function_tool(name: &str) -> serde_json::Value {
    json!({"type": "function", "name": name, "parameters": {"type": "object"}})
}

/// The refusal of the tool named nothing at `field`, read in the validator's
/// verdict.
fn names_the_unnamed_tool(code: &str, field: &str) -> bool {
    code.contains("empty_string")
        && code.contains(&format!(
            "Invalid '{field}': empty string. Expected a string with minimum length 1"
        ))
}

/// A function declared with an empty name is refused with its place in
/// `tools`: no client can dispatch a call that names nothing. The place counts
/// every tool, a built-in one ahead of the function too. A named function
/// passes.
#[test]
fn a_function_tool_has_a_name() {
    for ahead in [function_tool("f"), json!({"type": "web_search_preview"})] {
        let request = plain_request(json!({
            "model": "m", "input": "hi", "tools": [ahead, function_tool("")]
        }))
        .unwrap();
        let code = validation_code(&request);
        assert!(names_the_unnamed_tool(&code, "tools[1].name"), "{code}");
    }

    let request = plain_request(json!({
        "model": "m", "input": "hi", "tools": [function_tool("f")]
    }))
    .unwrap();
    assert!(request.validate().is_ok(), "a named function passes");
}

/// A custom tool, a namespace and a namespace's members are called by name as
/// a function is: an empty name is refused at its place, a member's inside its
/// namespace, the two places told apart. Named ones pass.
#[test]
fn a_custom_tool_a_namespace_and_its_members_have_names() {
    let custom = |name: &str| json!({"type": "custom", "name": name});
    let namespace = |name: &str, tools: serde_json::Value| json!({"type": "namespace", "name": name, "description": "d", "tools": tools});
    for (tools, field) in [
        (json!([function_tool("f"), custom("")]), "tools[1].name"),
        (
            json!([namespace("", json!([function_tool("f")]))]),
            "tools[0].name",
        ),
        (
            json!([
                function_tool("f"),
                namespace("ns", json!([function_tool("")]))
            ]),
            "tools[1].tools[0].name",
        ),
        (
            json!([namespace("ns", json!([function_tool("g"), custom("")]))]),
            "tools[0].tools[1].name",
        ),
    ] {
        let request = plain_request(json!({"model": "m", "input": "hi", "tools": tools})).unwrap();
        let code = validation_code(&request);
        assert!(names_the_unnamed_tool(&code, field), "{field}: {code}");
    }

    let named = plain_request(json!({
        "model": "m", "input": "hi",
        "tools": [custom("c"), namespace("ns", json!([function_tool("g"), custom("h")]))]
    }))
    .unwrap();
    assert!(named.validate().is_ok(), "named tools pass");
}

/// A namespace's function member is handed to the model as a function of its
/// own, so its `parameters` are held to the rule a top-level function's are: a
/// JSON Schema object, refused at the member's place inside its namespace. The
/// name's rule stands ahead, as it does for a top-level function. A member
/// with an object, with `null` or with no `parameters` passes, and so does a
/// custom member, which has none.
#[test]
fn a_namespace_members_parameters_must_be_an_object() {
    let namespace = |name: &str, tools: serde_json::Value| json!({"type": "namespace", "name": name, "description": "d", "tools": tools});
    let member = |name: &str, parameters: serde_json::Value| json!({"type": "function", "name": name, "parameters": parameters});
    for (parameters, got) in [
        (json!("not-an-object"), "a string"),
        (json!([1]), "an array"),
        (json!(7), "a number"),
        (json!(true), "a boolean"),
    ] {
        let request = plain_request(json!({
            "model": "m", "input": "hi",
            "tools": [
                function_tool("f"),
                namespace("ns", json!([function_tool("g"), member("h", parameters.clone())]))
            ]
        }))
        .unwrap();
        let code = validation_code(&request);
        assert!(
            code.contains("invalid_type")
                && code.contains(&format!(
                    "Invalid type for 'tools[1].tools[1].parameters': expected an object, but got {got} instead."
                )),
            "{parameters}: {code}"
        );
    }

    // The first member of a second namespace: the namespace's place, then the member's.
    let request = plain_request(json!({
        "model": "m", "input": "hi",
        "tools": [
            namespace("a", json!([function_tool("g")])),
            namespace("b", json!([member("h", json!("x")), function_tool("i")]))
        ]
    }))
    .unwrap();
    let code = validation_code(&request);
    assert!(code.contains("'tools[1].tools[0].parameters'"), "{code}");

    // An unnamed member with such parameters is refused for its name.
    let request = plain_request(json!({
        "model": "m", "input": "hi",
        "tools": [namespace("ns", json!([member("", json!("x"))]))]
    }))
    .unwrap();
    let code = validation_code(&request);
    assert!(
        names_the_unnamed_tool(&code, "tools[0].tools[0].name") && !code.contains("invalid_type"),
        "{code}"
    );

    let accepted = plain_request(json!({
        "model": "m", "input": "hi",
        "tools": [namespace("ns", json!([
            member("object", json!({"type": "object"})),
            member("null", serde_json::Value::Null),
            {"type": "function", "name": "absent"},
            {"type": "custom", "name": "custom"}
        ]))]
    }))
    .unwrap();
    assert!(
        accepted.validate().is_ok(),
        "{}",
        validation_code(&accepted)
    );
}

/// An unnamed top-level function with invalid parameters or invalid tool keys
/// is refused for its empty name first, matching a namespace member.
#[test]
fn a_top_level_function_tools_empty_name_is_refused_before_its_parameters_or_tool_keys() {
    for tool in [
        json!({"type": "function", "name": "", "parameters": "not-an-object"}),
        json!({"type": "function", "name": "", "parameters": {"type": "object"}, "async": "yes"}),
    ] {
        let request = plain_request(json!({
            "model": "m", "input": "hi", "tools": [tool.clone()]
        }))
        .unwrap();
        let errors = request.validate().unwrap_err();
        let error = &errors.field_errors()["tools"][0];
        assert_eq!(error.code, "empty_string", "{tool}");
        assert_eq!(
            error.message.as_deref(),
            Some(
                "Invalid 'tools[0].name': empty string. Expected a string with minimum length 1, \
                 but got an empty string instead."
            ),
            "{tool}"
        );
    }
}

/// An unnamed namespace function member with invalid tool keys is refused for
/// its empty name first, matching its precedence over invalid parameters.
#[test]
fn a_namespace_members_empty_name_is_refused_before_its_tool_keys() {
    let request = plain_request(json!({
        "model": "m",
        "input": "hi",
        "tools": [{
            "type": "namespace",
            "name": "ns",
            "description": "d",
            "tools": [{
                "type": "function",
                "name": "",
                "parameters": {"type": "object"},
                "async": "yes"
            }]
        }]
    }))
    .unwrap();
    let errors = request.validate().unwrap_err();
    let error = &errors.field_errors()["tools"][0];
    assert_eq!(error.code, "empty_string");
    assert_eq!(
        error.message.as_deref(),
        Some(
            "Invalid 'tools[0].tools[0].name': empty string. Expected a string with minimum \
             length 1, but got an empty string instead."
        )
    );
}

/// One of OpenAI's own models: the public API's structured-output rules apply.
const OPENAI_MODEL: &str = "gpt-4.1";
/// A self-hosted model: those rules are the engine's business, not the gateway's.
const SELF_HOSTED_MODEL: &str = "Qwen/Qwen2.5-14B-Instruct";

#[test]
fn strict_function_schema_needs_additional_properties_false_for_openai_models() {
    let loose = json!({"type": "object", "properties": {"x": {"type": "string"}}});
    let request = plain_request(json!({
        "model": OPENAI_MODEL, "input": "hi",
        "tools": [{"type": "function", "name": "f", "strict": true, "parameters": loose}]
    }))
    .unwrap();
    assert!(validation_code(&request).contains("invalid_function_parameters"));

    let pinned = json!({
        "type": "object",
        "properties": {"x": {"type": "string"}, "inner": {"type": "object", "properties": {}, "additionalProperties": false}},
        "additionalProperties": false
    });
    let request = plain_request(json!({
        "model": OPENAI_MODEL, "input": "hi",
        "tools": [{"type": "function", "name": "f", "strict": true, "parameters": pinned}]
    }))
    .unwrap();
    assert!(request.validate().is_ok());

    // Not strict: the pin is not required.
    let request = plain_request(json!({
        "model": OPENAI_MODEL, "input": "hi",
        "tools": [{"type": "function", "name": "f", "parameters": {"type": "object", "properties": {}}}]
    }))
    .unwrap();
    assert!(request.validate().is_ok());
}

#[test]
fn strict_function_schema_passes_through_for_self_hosted_models() {
    let loose = json!({"type": "object", "properties": {"x": {"type": "string"}}});
    let request = plain_request(json!({
        "model": SELF_HOSTED_MODEL, "input": "hi",
        "tools": [{"type": "function", "name": "f", "strict": true, "parameters": loose}]
    }))
    .unwrap();
    assert!(
        request.validate().is_ok(),
        "the engine's grammar compiler decides a self-hosted model's strict schema"
    );
}

/// A strict function that is a namespace's member is held to the pin a
/// top-level strict function is held to, for OpenAI's own models: the refusal
/// names the member whose schema lacks it. A pinned member and a member that
/// is not strict pass, and a self-hosted model's strict member is passed
/// through as its top-level function is.
#[test]
fn strict_namespace_member_schema_needs_additional_properties_false_for_openai_models() {
    let loose = json!({"type": "object", "properties": {"x": {"type": "string"}}});
    let pinned = json!({
        "type": "object", "properties": {"x": {"type": "string"}}, "additionalProperties": false
    });
    let namespace = |tools: serde_json::Value| json!({"type": "namespace", "name": "ns", "description": "d", "tools": tools});
    let strict = |name: &str, parameters: &serde_json::Value| json!({"type": "function", "name": name, "strict": true, "parameters": parameters});

    let request = plain_request(json!({
        "model": OPENAI_MODEL, "input": "hi",
        "tools": [namespace(json!([
            strict("f", &pinned),
            {"type": "custom", "name": "c"},
            strict("g", &loose)
        ]))]
    }))
    .unwrap();
    let code = validation_code(&request);
    assert!(
        code.contains("invalid_function_parameters")
            && code.contains(
                "Invalid schema for function 'g': In context=(), 'additionalProperties' is required to be supplied and to be false."
            ),
        "{code}"
    );

    let request = plain_request(json!({
        "model": OPENAI_MODEL, "input": "hi",
        "tools": [namespace(json!([strict("f", &pinned)]))]
    }))
    .unwrap();
    assert!(request.validate().is_ok(), "a pinned member passes");

    // Not strict: the pin is not required.
    let request = plain_request(json!({
        "model": OPENAI_MODEL, "input": "hi",
        "tools": [namespace(json!([{"type": "function", "name": "f", "parameters": loose}]))]
    }))
    .unwrap();
    assert!(
        request.validate().is_ok(),
        "a member that is not strict passes"
    );

    let request = plain_request(json!({
        "model": SELF_HOSTED_MODEL, "input": "hi",
        "tools": [namespace(json!([strict("g", &loose)]))]
    }))
    .unwrap();
    assert!(
        request.validate().is_ok(),
        "the engine's grammar compiler decides a self-hosted model's strict schema"
    );
}

/// Inline (`additional_tools`) and discovered (`tool_search_output`) strict
/// function and namespace-member schemas are held to the same
/// `additionalProperties: false` rule as top-level `tools` for OpenAI's own
/// models, and pass through for self-hosted models.
#[test]
fn inline_and_discovered_strict_schemas_need_additional_properties_false_for_openai_models() {
    let loose = json!({"type": "object", "properties": {"x": {"type": "string"}}});
    let open = json!({
        "type": "object", "properties": {"x": {"type": "string"}}, "additionalProperties": true
    });
    let pinned = json!({
        "type": "object", "properties": {"x": {"type": "string"}}, "additionalProperties": false
    });
    let strict = |name: &str, parameters: &serde_json::Value| json!({"type": "function", "name": name, "strict": true, "parameters": parameters});
    let namespace = |tools: serde_json::Value| json!({"type": "namespace", "name": "ns", "description": "d", "tools": tools});

    for (item, expected_fn) in [
        (
            json!({
                "type": "additional_tools",
                "role": "developer",
                "tools": [strict("f", &loose)]
            }),
            "f",
        ),
        (
            json!({
                "type": "additional_tools",
                "role": "developer",
                "tools": [namespace(json!([strict("g", &loose)]))]
            }),
            "g",
        ),
        (
            json!({
                "type": "tool_search_output",
                "call_id": "ts_1",
                "execution": "client",
                "tools": [strict("h", &loose)]
            }),
            "h",
        ),
        (
            json!({
                "type": "tool_search_output",
                "call_id": "ts_1",
                "execution": "client",
                "tools": [namespace(json!([strict("i", &loose)]))]
            }),
            "i",
        ),
        (
            json!({
                "type": "additional_tools",
                "role": "developer",
                "tools": [strict("j", &open)]
            }),
            "j",
        ),
    ] {
        let request = plain_request(json!({
            "model": OPENAI_MODEL,
            "input": [item.clone()]
        }))
        .unwrap();
        let Err(errors) = request.validate() else {
            panic!("{item} is accepted");
        };
        let error = &errors.field_errors()["__all__"][0];
        assert_eq!(error.code, "invalid_function_parameters", "{item}");
        assert!(!error.params.contains_key("field"), "{item}");
        assert_eq!(
            error.message.as_deref(),
            Some(
                format!(
                    "Invalid schema for function '{expected_fn}': In context=(), \
                     'additionalProperties' is required to be supplied and to be false."
                )
                .as_str()
            ),
            "{item}"
        );
    }

    let pinned_tools = plain_request(json!({
        "model": OPENAI_MODEL,
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    strict("f", &pinned),
                    namespace(json!([strict("g", &pinned)]))
                ]
            },
            {
                "type": "tool_search_output",
                "call_id": "ts_1",
                "execution": "client",
                "tools": [
                    strict("h", &pinned),
                    namespace(json!([strict("i", &pinned)]))
                ]
            }
        ]
    }))
    .unwrap();
    assert!(
        pinned_tools.validate().is_ok(),
        "pinned inline and discovered strict schemas pass"
    );

    let self_hosted = plain_request(json!({
        "model": SELF_HOSTED_MODEL,
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [
                    strict("f", &loose),
                    namespace(json!([strict("g", &loose)]))
                ]
            },
            {
                "type": "tool_search_output",
                "call_id": "ts_1",
                "execution": "client",
                "tools": [
                    strict("h", &loose),
                    namespace(json!([strict("i", &loose)]))
                ]
            }
        ]
    }))
    .unwrap();
    assert!(
        self_hosted.validate().is_ok(),
        "the engine's grammar compiler decides a self-hosted model's inline and discovered strict schemas"
    );
}

#[test]
fn strict_json_schema_text_format_needs_additional_properties_false_for_openai_models() {
    let body = |model: &str| {
        json!({
            "model": model, "input": "Tokyo facts.",
            "text": {"format": {"type": "json_schema", "name": "bad", "strict": true,
                     "schema": {"type": "object", "properties": {"x": {"type": "string"}}}}}
        })
    };
    let request = plain_request(body(OPENAI_MODEL)).unwrap();
    assert!(validation_code(&request).contains("invalid_json_schema"));

    let request = plain_request(body(SELF_HOSTED_MODEL)).unwrap();
    assert!(request.validate().is_ok(), "passed through to the engine");
}

#[test]
fn json_object_format_needs_the_word_json_in_the_prompt_for_openai_models() {
    let request = plain_request(json!({
        "model": OPENAI_MODEL, "input": "Tell me about Tokyo.",
        "text": {"format": {"type": "json_object"}}
    }))
    .unwrap();
    assert!(validation_code(&request).contains("json_object_requires_json_in_input"));

    let request = plain_request(json!({
        "model": OPENAI_MODEL, "input": "Tell me about Tokyo as JSON.",
        "text": {"format": {"type": "json_object"}}
    }))
    .unwrap();
    assert!(request.validate().is_ok());

    let request = plain_request(json!({
        "model": OPENAI_MODEL, "input": "Tell me about Tokyo.", "instructions": "Answer in json.",
        "text": {"format": {"type": "json_object"}}
    }))
    .unwrap();
    assert!(request.validate().is_ok(), "the instructions count too");

    let request = plain_request(json!({
        "model": SELF_HOSTED_MODEL, "input": "Tell me about Tokyo.",
        "text": {"format": {"type": "json_object"}}
    }))
    .unwrap();
    assert!(
        request.validate().is_ok(),
        "a self-hosted model's json_object request is passed through"
    );
}

#[test]
fn local_shell_tool_is_rejected() {
    let request = plain_request(json!({
        "model": "m", "input": "list files", "tools": [{"type": "local_shell"}]
    }))
    .unwrap();
    assert!(validation_code(&request).contains("tool_not_supported"));
}

/// An MCP tool with an empty `server_label` is refused with
/// `missing_required_parameter` naming its place in `tools` or in inline
/// `additional_tools`, rather than falling through to `invalid_server_label`.
#[test]
fn an_mcp_tool_requires_a_non_empty_server_label() {
    let empty_mcp = json!({
        "type": "mcp",
        "server_label": "",
        "server_url": "https://mcp.deepwiki.example"
    });

    let top_level = plain_request(json!({
        "model": "m",
        "input": "hi",
        "tools": [function_tool("f"), empty_mcp.clone()]
    }))
    .unwrap();
    let errors = top_level.validate().unwrap_err();
    let error = &errors.field_errors()["tools"][0];
    assert_eq!(error.code, "missing_required_parameter");
    assert_eq!(
        error.message.as_deref(),
        Some("Missing required parameter: 'tools[1].server_label'.")
    );

    let inline = plain_request(json!({
        "model": "m",
        "input": [{
            "type": "additional_tools",
            "role": "developer",
            "tools": [empty_mcp]
        }]
    }))
    .unwrap();
    let errors = inline.validate().unwrap_err();
    let error = &errors.field_errors()["input"][0];
    assert_eq!(error.code, "missing_required_parameter");
    assert_eq!(
        error.message.as_deref(),
        Some("Missing required parameter: 'input[0].tools[0].server_label'.")
    );

    let valid = plain_request(json!({
        "model": "m",
        "input": "hi",
        "tools": [{
            "type": "mcp",
            "server_label": "deepwiki",
            "server_url": "https://mcp.deepwiki.example"
        }]
    }))
    .unwrap();
    assert!(valid.validate().is_ok());
}

#[test]
fn top_logprobs_without_include_is_accepted() {
    let request = plain_request(json!({"model": "m", "input": "hi", "top_logprobs": 5})).unwrap();
    assert!(request.validate().is_ok());
}

/// The Response object echoes `tool_choice` as the request sent it, as the
/// public API does: the object forms stay objects (`{"type": "function",
/// "name": ...}`, not a string containing that JSON), the bare strings stay
/// bare strings (`"required"`, not `"\"required\""`), and a request without a
/// `tool_choice` echoes `"auto"`.
#[test]
fn responses_response_echoes_tool_choice_as_sent() {
    let echo = |request: serde_json::Value| {
        let request: ResponsesRequest =
            serde_json::from_value(request).expect("request should deserialize");
        let wire = serde_json::to_value(
            ResponsesResponse::builder("resp_tc", "m")
                .copy_from_request(&request)
                .build(),
        )
        .expect("serialize response");
        wire["tool_choice"].clone()
    };
    let tools = json!([{
        "type": "function",
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {}}
    }]);

    for choice in [
        json!({"type": "function", "name": "get_weather"}),
        json!({
            "type": "allowed_tools",
            "mode": "required",
            "tools": [{"type": "function", "name": "get_weather"}]
        }),
        json!({"type": "web_search"}),
        json!("required"),
        json!("none"),
    ] {
        let echoed = echo(json!({
            "model": "m",
            "input": "hi",
            "tools": tools,
            "tool_choice": choice
        }));
        assert_eq!(
            echoed, choice,
            "tool_choice {choice} must be echoed as sent"
        );
    }

    // No tool_choice on the request: the public API's default, with and
    // without tools (normalisation fills `"auto"` when tools are present).
    assert_eq!(
        echo(json!({"model": "m", "input": "hi", "tools": tools})),
        json!("auto")
    );
    assert_eq!(echo(json!({"model": "m", "input": "hi"})), json!("auto"));
}

#[test]
fn function_tool_round_trips_a_missing_schema_as_null() {
    // The Responses API reference lists a function tool's `parameters` as
    // required and nullable: a re-serialized body keeps the key and writes
    // `null` for a schema the client did not give (absent or `null`), and the
    // client's own `{}` as given.
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model":"test-model", "input":"hi", "store":false,
        "tools":[
            {"type":"function", "name":"absent"},
            {"type":"function", "name":"nulled", "description":"no schema", "parameters":null, "strict":false},
            {"type":"function", "name":"empty", "parameters":{}}
        ]
    }))
    .unwrap();
    assert_eq!(
        to_value_exact(&request).unwrap()["tools"],
        json!([
            {"type":"function", "name":"absent", "parameters":null},
            {"type":"function", "name":"nulled", "description":"no schema", "parameters":null, "strict":false},
            {"type":"function", "name":"empty", "parameters":{}}
        ])
    );
    let tool: ResponseTool =
        serde_json::from_value(json!({"type":"function", "name":"absent", "parameters":null}))
            .unwrap();
    assert_eq!(
        serde_json::to_value(tool).unwrap(),
        json!({"type":"function", "name":"absent", "parameters":null})
    );
}

#[test]
fn codex_additional_tools_and_agent_message_round_trip_and_validate() {
    let body = json!({
        "model": "test-model",
        "stream": true,
        "tool_choice": "auto",
        "parallel_tool_calls": false,
        "store": false,
        "input": [
            {
                "type": "additional_tools",
                "id": "at_123",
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
                                "description": "Run a shell command",
                                "parameters": {"type": "object", "properties": {}},
                                "strict": false
                            },
                            {
                                "type": "custom",
                                "name": "apply_patch",
                                "description": "Apply a patch",
                                "format": {"type": "text"}
                            }
                        ]
                    },
                    {
                        "type": "namespace",
                        "name": "clock",
                        "description": "Tools in the clock namespace.",
                        "defer_loading": true,
                        "tools": [
                            {
                                "type": "function",
                                "name": "now",
                                "description": "Current time",
                                "parameters": {"type": "object", "properties": {}}
                            }
                        ]
                    },
                    {
                        "type": "namespace",
                        "name": "collaboration",
                        "description": "Tools in the collaboration namespace.",
                        "tools": [
                            {
                                "type": "function",
                                "name": "send_message",
                                "description": "Message another agent",
                                "parameters": {"type": "object", "properties": {}}
                            }
                        ]
                    },
                    {
                        "type": "tool_search",
                        "execution": "client",
                        "description": "Load deferred tools",
                        "parameters": {"type": "object", "properties": {}}
                    },
                    {
                        "type": "web_search",
                        "external_web_access": true,
                        "indexed_web_access": false,
                        "search_content_types": ["text", "image"]
                    }
                ]
            },
            {
                "type": "message",
                "id": "msg_1",
                "role": "developer",
                "content": [{"type": "input_text", "text": "Base instructions"}]
            },
            {
                "type": "agent_message",
                "id": "am_1",
                "author": "/root",
                "recipient": "/root/worker_1",
                "content": [{"type": "input_text", "text": "Reply with OK-SUBAGENT."}]
            }
        ]
    });

    let request: ResponsesRequest =
        serde_json::from_value(body.clone()).expect("Codex subagent request should parse");
    request
        .validate()
        .expect("Codex subagent request should validate");
    assert_eq!(
        request.extract_text_for_routing(),
        "Base instructions Reply with OK-SUBAGENT."
    );

    let wire = to_value_exact(&request).expect("serialize request");
    assert_eq!(wire["input"], body["input"]);
}

#[test]
fn additional_tools_normalizes_tool_choice_and_reports_input_item_error_path() {
    let input = json!([
        {
            "type": "additional_tools",
            "role": "developer",
            "tools": [
                {
                    "type": "namespace",
                    "name": "functions",
                    "description": "",
                    "tools": [{
                        "type": "function",
                        "name": "exec_command",
                        "parameters": {"type": "object"}
                    }]
                },
                {
                    "type": "namespace",
                    "name": "collaboration",
                    "description": "Collab",
                    "tools": [{
                        "type": "function",
                        "name": "spawn_agent",
                        "parameters": {"type": "object"}
                    }]
                }
            ]
        },
        {"role": "user", "content": "hi"}
    ]);

    // Empty top-level `tools: []` with inline `additional_tools` defaults to
    // `"auto"`, while an explicit `"none"` is preserved.
    let mut implicit_choice: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model",
        "tools": [],
        "input": input
    }))
    .unwrap();
    implicit_choice.normalize();
    assert!(matches!(
        implicit_choice.tool_choice,
        Some(ResponsesToolChoice::Options(ToolChoiceOptions::Auto))
    ));
    implicit_choice.validate().unwrap();

    let mut explicit_none: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model",
        "tools": [],
        "tool_choice": "none",
        "input": input
    }))
    .unwrap();
    explicit_none.normalize();
    assert!(matches!(
        explicit_none.tool_choice,
        Some(ResponsesToolChoice::Options(ToolChoiceOptions::None))
    ));

    for choice in [
        json!("required"),
        json!({"type": "function", "name": "exec_command"}),
        json!({"type": "function", "name": "spawn_agent", "namespace": "collaboration"}),
        json!({"type": "function", "name": "exec_command", "namespace": "functions"}),
        json!({"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "exec_command"}]}),
    ] {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": "test-model",
            "input": input,
            "tool_choice": choice
        }))
        .unwrap();
        req.validate()
            .unwrap_or_else(|e| panic!("choice {choice} should validate: {e}"));
    }

    // Validation errors inside inline additional_tools point at `input[i].tools[j]`.
    let bad_inline_tool: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model",
        "input": [
            {"role": "developer", "content": "instructions"},
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [{
                    "type": "function",
                    "name": "bad_schema",
                    "parameters": "not-an-object"
                }]
            }
        ]
    }))
    .unwrap();
    let err = bad_inline_tool.validate().unwrap_err().to_string();
    assert!(
        err.contains("input[1].tools[0].parameters"),
        "expected input-scoped error path, got: {err}"
    );
}

#[test]
fn empty_agent_message_is_rejected_at_validation() {
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model",
        "input": [{"type":"agent_message","author":"/root","recipient":"/root/worker","content":[]}]
    }))
    .unwrap();
    assert!(req
        .validate()
        .unwrap_err()
        .to_string()
        .contains("Agent message content cannot be empty"));
}

#[test]
fn agent_message_rejects_unknown_content_part() {
    let err = serde_json::from_value::<ResponsesRequest>(json!({
        "model": "test-model",
        "input": [{
            "type": "agent_message",
            "author": "/root",
            "recipient": "/root/worker",
            "content": [{"type": "mystery_part", "payload": "x"}]
        }]
    }))
    .expect_err("unknown agent_message content part must fail deserialization");
    let msg = err.to_string();
    assert!(
        msg.contains("content[0].type") && msg.contains("mystery_part"),
        "expected part-scoped refusal, got: {msg}"
    );
}

#[test]
fn reasoning_input_accepts_null_content_and_optional_id() {
    // Matches cross-model continuation history (reasoning with explicit
    // `content: null`, omitted `content`, empty `[]`, and non-empty content)
    // and Codex tool-output follow-ups where `reasoning.id` is omitted or null.
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model",
        "input": [
            {
                "type": "reasoning",
                "id": "rs_omitted_content",
                "summary": [{"type": "summary_text", "text": "s0"}]
            },
            {
                "type": "reasoning",
                "id": "rs_empty_content",
                "summary": [],
                "content": []
            },
            {
                "type": "reasoning",
                "id": "rs_null_content",
                "summary": [{"type": "summary_text", "text": "s1"}],
                "content": null,
                "encrypted_content": "gAAAAB-opaque"
            },
            {
                "type": "reasoning",
                "id": "rs_with_content",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": "step 1"}]
            },
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "no id"}]
            },
            {
                "type": "reasoning",
                "id": null,
                "summary": [],
                "content": null
            }
        ]
    }))
    .expect("reasoning items with null content and optional id should deserialize");

    req.validate().expect("reasoning items should validate");

    let wire = serde_json::to_value(&req).unwrap();
    let items = wire["input"].as_array().unwrap();
    assert_eq!(items[0]["id"], "rs_omitted_content");
    assert!(items[0].get("content").is_none());
    assert_eq!(items[1]["id"], "rs_empty_content");
    assert!(items[1].get("content").is_none());
    assert_eq!(items[2]["id"], "rs_null_content");
    assert!(items[2].get("content").is_none());
    assert_eq!(items[2]["summary"][0]["text"], "s1");
    assert_eq!(items[2]["encrypted_content"], "gAAAAB-opaque");
    assert_eq!(items[3]["content"][0]["text"], "step 1");
    assert!(items[4].get("id").is_none());
    assert!(items[5].get("id").is_none());
    assert!(items[5].get("content").is_none());
}

#[test]
fn function_call_output_accepts_optional_call_id_name_namespace_and_caller() {
    // Real Codex payload: function_call_output without call_id, identified by
    // namespace + name, alongside programmatic-tool-calling caller metadata.
    let payload = json!({
        "model": "test-model",
        "input": [
            {
                "type": "function_call_output",
                "name": "codex_apps_open_page",
                "namespace": "agent",
                "output": "{\"page_id\":null}"
            },
            {
                "type": "function_call",
                "call_id": "call_ptc",
                "caller": {"type": "program", "caller_id": "prog_1"},
                "name": "query_db",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_ptc",
                "caller": {"type": "direct"},
                "output": "[]"
            }
        ]
    });

    let req: ResponsesRequest = serde_json::from_value(payload.clone())
        .expect("call_id-less and caller-tagged items should deserialize");
    req.validate().expect("items should validate");

    let wire = serde_json::to_value(&req).unwrap();
    assert_eq!(wire["input"], payload["input"]);
}

#[test]
fn responses_schema_passthrough_for_ptc_tool_search_web_search_and_optional_ids() {
    let payload = json!({
        "model": "test-model",
        "prompt_cache_options": {"retention": "24h"},
        "tools": [
            {"type": "programmatic_tool_calling"},
            {"type": "apply_patch", "allowed_callers": ["direct", "programmatic"]},
            {"type": "shell", "allowed_callers": ["programmatic"]},
            {"type": "mcp", "server_label": "docs", "server_url": "https://example.com/mcp", "allowed_callers": ["direct"], "tunnel_id": "tun_1"}
        ],
        "tool_choice": {"type": "programmatic_tool_calling"},
        "input": [
            {"type": "tool_search_call", "call_id": "ts_1", "arguments": {"query": "weather"}, "execution": "client"},
            {"type": "tool_search_output", "call_id": "ts_1", "execution": "client", "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]},
            {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "rust"}, "results": [{"url": "https://rust-lang.org/", "title": "Rust"}]},
            {"type": "program", "id": "prg_1", "call_id": "call_p1", "code": "return 1;", "fingerprint": "fp_1"},
            {"type": "program_output", "id": "prgo_1", "call_id": "call_p1", "result": "1", "status": "completed"},
            {"type": "local_shell_call", "action": {"type": "exec", "command": ["ls"], "env": {}}, "status": "completed"},
            {"type": "image_generation_call", "status": "failed", "error": {"code": "moderation_blocked"}}
        ]
    });

    let req: ResponsesRequest = serde_json::from_value(payload.clone())
        .expect("PTC, tool_search, web_search_call, and optional-id items should deserialize");
    req.validate().expect("request should validate");

    let wire = serde_json::to_value(&req).unwrap();
    assert_eq!(
        wire["prompt_cache_options"],
        payload["prompt_cache_options"]
    );
    assert_eq!(wire["tools"], payload["tools"]);
    assert_eq!(wire["tool_choice"], payload["tool_choice"]);
    assert_eq!(wire["input"], payload["input"]);
}
