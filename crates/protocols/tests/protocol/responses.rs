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

#[test]
fn content_part_input_image_roundtrip() {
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

#[test]
fn input_item_unknown_type_fails_fast() {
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
    let roundtripped = serde_json::to_value(&item).expect("serialize");
    assert_eq!(roundtripped, raw);
}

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

#[test]
fn responses_tool_choice_function_accepts_legacy_nested() {
    let legacy_nested = json!({
        "type": "function",
        "function": {"name": "search_web"}
    });
    let choice: ResponsesToolChoice = serde_json::from_value(legacy_nested)
        .expect("legacy nested function shape must deserialize for backward compat");

    match &choice {
        ResponsesToolChoice::Function(payload) => {
            assert_eq!(payload.name, "search_web");
            assert_eq!(payload.tool_type, FunctionToolChoiceTag::Function);
        }
        other => panic!("expected Function, got {other:?}"),
    }
    assert_eq!(choice.function_name(), Some("search_web"));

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

#[test]
fn responses_tool_choice_function_rejects_missing_name() {
    let payload = json!({"type": "function"});
    assert!(
        serde_json::from_value::<ResponsesToolChoice>(payload).is_err(),
        "function without `name` or `function.name` must be rejected",
    );
}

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

#[test]
fn responses_tool_choice_mcp_round_trip() {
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

#[test]
fn responses_tool_choice_apply_patch_round_trip() {
    let payload = json!({"type": "apply_patch"});
    let choice: ResponsesToolChoice =
        serde_json::from_value(payload.clone()).expect("apply_patch should deserialize");
    assert!(matches!(choice, ResponsesToolChoice::ApplyPatch { .. }));
    let reserialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(reserialized, payload);
}

#[test]
fn responses_tool_choice_shell_round_trip() {
    let payload = json!({"type": "shell"});
    let choice: ResponsesToolChoice =
        serde_json::from_value(payload.clone()).expect("shell should deserialize");
    assert!(matches!(choice, ResponsesToolChoice::Shell { .. }));
    let reserialized = serde_json::to_value(&choice).expect("serialize");
    assert_eq!(reserialized, payload);
}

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

    assert!(matches!(
        ResponsesToolChoice::Custom {
            tool_type: CustomToolChoiceTag::Custom,
            name: "c".into(),
        }
        .to_chat_tool_choice(),
        ChatToolChoice::Function { function, .. } if function.name == "c"
    ));
}

#[test]
fn responses_tool_choice_default_is_auto() {
    assert!(matches!(
        ResponsesToolChoice::default(),
        ResponsesToolChoice::Options(ToolChoiceOptions::Auto)
    ));
}

#[test]
fn image_generation_tool_round_trips_spec_shape() {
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
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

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
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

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

    let user_msg = json!({"role": "user", "content": "hi"});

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

#[test]
fn shell_tool_no_environment_round_trip() {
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
    assert_eq!(serde_json::to_value(&item).expect("serialize"), payload);
}

#[test]
fn shell_call_output_input_item_round_trips_spec_shape() {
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

#[test]
fn local_shell_tool_round_trips_spec_shape() {
    let payload = json!({ "type": "local_shell" });
    let tool: ResponseTool =
        serde_json::from_value(payload.clone()).expect("local_shell tool should deserialize");
    assert!(matches!(tool, ResponseTool::LocalShell));
    assert_eq!(serde_json::to_value(&tool).expect("serialize"), payload);
}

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
    let payload = json!({
        "type": "shell_call",
        "call_id": "call_shell_3",
        "action": {"commands": ["ls"]},
        "environment": {
            "type": "container_auto",
            "file_ids": []
        }
    });
    assert!(
        serde_json::from_value::<ResponseInputOutputItem>(payload).is_err(),
        "container_auto must be rejected on shell_call.environment"
    );
}

#[test]
fn shell_call_environment_rejects_container_auto_on_response_side() {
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

#[test]
fn test_apply_patch_tool_round_trip() {
    let payload = json!({"type": "apply_patch"});

    let tool: ResponseTool =
        serde_json::from_value(payload.clone()).expect("apply_patch tool should deserialize");
    assert!(matches!(tool, ResponseTool::ApplyPatch(_)));

    let serialized = serde_json::to_value(&tool).expect("apply_patch tool should serialize");
    assert_eq!(serialized, payload);
}

#[test]
fn test_apply_patch_operation_create_file_round_trip() {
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
    assert!(
        serialized.get("diff").is_none(),
        "delete_file must not emit a diff field"
    );
}

#[test]
fn simple_input_message_with_id_does_not_match_item_reference() {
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
    let stray_diff_on_delete = json!({
        "type": "delete_file",
        "path": "src/obsolete.rs",
        "diff": "should not be accepted",
    });
    assert!(
        serde_json::from_value::<ApplyPatchOperation>(stray_diff_on_delete).is_err(),
        "delete_file must reject a stray `diff` field per deny_unknown_fields"
    );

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
    use validator::Validate;

    let user_msg = json!({"role": "user", "content": "hi"});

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

#[test]
fn local_shell_call_output_input_item_round_trips_spec_shape() {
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
    assert_eq!(
        serde_json::to_value(&item).expect("serialize"),
        payload_no_status,
    );
}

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

#[test]
fn test_mcp_tool_allowed_tools_filter_rejects_unknown_fields() {
    let err = serde_json::from_value::<McpTool>(json!({
        "server_label": "deepwiki",
        "allowed_tools": { "tool_namse": ["x"] }, // typo
    }))
    .expect_err("typoed filter key must not deserialize");
    let msg = err.to_string();
    assert!(
        !msg.is_empty(),
        "serde should surface some rejection message, got empty string",
    );
}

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

#[test]
fn test_mcp_tool_connector_id_round_trip() {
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

    let serialized = serde_json::to_value(&tool).expect("serialize");
    assert!(serialized.get("allowed_tools").is_none());
    assert!(serialized.get("connector_id").is_none());
    assert!(serialized.get("defer_loading").is_none());
}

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

fn plain_request(body: serde_json::Value) -> Result<ResponsesRequest, serde_json::Error> {
    serde_json::from_value(body)
}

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

#[test]
fn max_output_tokens_below_one_is_rejected_and_small_values_pass() {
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

fn names_the_unnamed_tool(code: &str, field: &str) -> bool {
    code.contains("empty_string")
        && code.contains(&format!(
            "Invalid '{field}': empty string. Expected a string with minimum length 1"
        ))
}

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

    assert_eq!(
        echo(json!({"model": "m", "input": "hi", "tools": tools})),
        json!("auto")
    );
    assert_eq!(echo(json!({"model": "m", "input": "hi"})), json!("auto"));
}

#[test]
fn function_tool_round_trips_a_missing_schema_as_null() {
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
    let routing = request.extract_text_for_routing();
    let prefix = routing
        .strip_suffix(" Base instructions Reply with OK-SUBAGENT.")
        .expect("the developer and agent messages follow the inline tools");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(prefix).expect("serialized additional tools"),
        body["input"][0]["tools"]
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

#[test]
fn responses_normalize_and_vendor_rules_parity_across_tool_and_text_shapes() {
    let mut plain: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": "Hello!"
    }))
    .unwrap();
    plain.normalize();
    assert!(plain.tool_choice.is_none());
    assert_eq!(plain.parallel_tool_calls, None);
    assert_eq!(plain.store, Some(true));
    assert!(plain.validate().is_ok());

    let mut empty_tools: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": "Hello!",
        "tools": []
    }))
    .unwrap();
    empty_tools.normalize();
    assert!(matches!(
        empty_tools.tool_choice,
        Some(ResponsesToolChoice::Options(ToolChoiceOptions::None))
    ));
    assert_eq!(empty_tools.parallel_tool_calls, Some(true));
    assert!(empty_tools.validate().is_ok());

    let mut invalid_discovered: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [
            {"type": "tool_search_output", "call_id": "ts_1", "tools": [{"not_a_tool": true}]}
        ]
    }))
    .unwrap();
    invalid_discovered.normalize();
    assert!(invalid_discovered.tool_choice.is_none());
    assert_eq!(invalid_discovered.parallel_tool_calls, None);

    let mut valid_discovered: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [
            {"type": "tool_search_output", "call_id": "ts_1", "tools": [
                {"type": "function", "name": "f", "strict": true, "parameters": {"type": "object"}}
            ]}
        ]
    }))
    .unwrap();
    valid_discovered.normalize();
    assert!(matches!(
        valid_discovered.tool_choice,
        Some(ResponsesToolChoice::Options(ToolChoiceOptions::Auto))
    ));
    assert_eq!(valid_discovered.parallel_tool_calls, Some(true));
    assert_eq!(
        valid_discovered.validate().unwrap_err().field_errors()["__all__"][0].code,
        "invalid_function_parameters"
    );

    let mut inline_tools: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": [
            {"type": "additional_tools", "tools": [
                {"type": "function", "name": "f", "strict": true, "parameters": {"type": "object"}}
            ]}
        ]
    }))
    .unwrap();
    inline_tools.normalize();
    assert!(matches!(
        inline_tools.tool_choice,
        Some(ResponsesToolChoice::Options(ToolChoiceOptions::Auto))
    ));
    assert_eq!(
        inline_tools.validate().unwrap_err().field_errors()["__all__"][0].code,
        "invalid_function_parameters"
    );

    let non_openai_strict: ResponsesRequest = serde_json::from_value(json!({
        "model": "qwen3",
        "input": "Hello!",
        "tools": [
            {"type": "function", "name": "f", "strict": true, "parameters": {"type": "object"}}
        ],
        "text": {"format": {"type": "json_object"}}
    }))
    .unwrap();
    assert!(non_openai_strict.validate().is_ok());

    let openai_json_object: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": "Hello!",
        "text": {"format": {"type": "json_object"}}
    }))
    .unwrap();
    assert_eq!(
        openai_json_object.validate().unwrap_err().field_errors()["__all__"][0].code,
        "json_object_requires_json_in_input"
    );

    let openai_strict_schema: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": "Hello!",
        "text": {"format": {"type": "json_schema", "name": "out", "strict": true, "schema": {"type": "object"}}}
    }))
    .unwrap();
    assert_eq!(
        openai_strict_schema.validate().unwrap_err().field_errors()["__all__"][0].code,
        "invalid_json_schema"
    );
}

#[test]
fn responses_request_custom_deserialize_decodes_all_43_fields_and_preserves_defaults_and_errors() {
    let full = r#"{
        "include": ["reasoning.encrypted_content"],
        "background": true,
        "instructions": "be concise",
        "max_output_tokens": 128,
        "max_tool_calls": 4,
        "metadata": {"k": "v"},
        "conversation": "conv_123",
        "parallel_tool_calls": false,
        "previous_response_id": null,
        "reasoning": {"effort": "medium"},
        "service_tier": "auto",
        "store": true,
        "stream": false,
        "temperature": 0.6,
        "tool_choice": "auto",
        "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}],
        "top_logprobs": 2,
        "top_p": 0.9,
        "truncation": "auto",
        "text": {"format": {"type": "text"}},
        "user": "u1",
        "request_id": "req_1",
        "priority": 5,
        "frequency_penalty": 0.1,
        "presence_penalty": -0.1,
        "stop": ["END"],
        "prompt": {"id": "pmpt_1"},
        "prompt_cache_key": "pck_1",
        "prompt_cache_retention": "24h",
        "safety_identifier": "sid_1",
        "stream_options": {"include_obfuscation": true},
        "context_management": [{"type": "compaction"}],
        "prompt_cache_options": {"mode": "fast"},
        "background_options": {"completion_window": "1h"},
        "moderation": {"model": "omni"},
        "image": {"context_compression": true},
        "access_programs": {"cyber": false},
        "client_metadata": {"trace": "abc"},
        "top_k": 40,
        "min_p": 0.05,
        "repetition_penalty": 1.1,
        "input": "hello all fields",
        "model": "gpt-test"
    }"#;
    let req: ResponsesRequest = serde_json::from_str(full).expect("all 43 fields parse");
    assert_eq!(req.model, "gpt-test");
    assert!(matches!(&req.input, ResponseInput::Text(t) if t == "hello all fields"));
    assert_eq!(req.include.as_ref().map(Vec::len), Some(1));
    assert_eq!(req.background, Some(true));
    assert_eq!(req.instructions.as_deref(), Some("be concise"));
    assert_eq!(req.max_output_tokens, Some(128));
    assert_eq!(req.max_tool_calls, Some(4));
    assert_eq!(
        req.metadata.as_ref().and_then(|m| m.get("k")),
        Some(&json!("v"))
    );
    assert_eq!(
        req.conversation.as_ref().map(|c| c.as_id()),
        Some("conv_123")
    );
    assert_eq!(req.parallel_tool_calls, Some(false));
    assert!(req.previous_response_id.is_none());
    assert!(req.reasoning.is_some());
    assert!(req.service_tier.is_some());
    assert_eq!(req.store, Some(true));
    assert_eq!(req.stream, Some(false));
    assert_eq!(req.temperature, Some(0.6));
    assert!(req.tool_choice.is_some());
    assert_eq!(req.tools.as_ref().map(Vec::len), Some(1));
    assert_eq!(req.top_logprobs, Some(2));
    assert_eq!(req.top_p, Some(0.9));
    assert!(req.truncation.is_some());
    assert!(req.text.is_some());
    assert_eq!(req.user.as_deref(), Some("u1"));
    assert_eq!(req.request_id.as_deref(), Some("req_1"));
    assert_eq!(req.priority, 5);
    assert_eq!(req.frequency_penalty, Some(0.1));
    assert_eq!(req.presence_penalty, Some(-0.1));
    assert!(req.stop.is_some());
    assert!(req.prompt.is_some());
    assert_eq!(req.prompt_cache_key.as_deref(), Some("pck_1"));
    assert_eq!(
        req.prompt_cache_retention,
        Some(PromptCacheRetention::Duration24h)
    );
    assert_eq!(req.safety_identifier.as_deref(), Some("sid_1"));
    assert!(req.stream_options.is_some());
    assert_eq!(req.context_management.as_ref().map(Vec::len), Some(1));
    assert_eq!(req.prompt_cache_options, Some(json!({"mode": "fast"})));
    assert_eq!(
        req.background_options,
        Some(json!({"completion_window": "1h"}))
    );
    assert_eq!(req.moderation, Some(json!({"model": "omni"})));
    assert_eq!(req.image, Some(json!({"context_compression": true})));
    assert_eq!(req.access_programs, Some(json!({"cyber": false})));
    assert_eq!(
        req.client_metadata.as_ref().and_then(|m| m.get("trace")),
        Some(&json!("abc"))
    );
    assert_eq!(req.top_k, 40);
    assert_eq!(req.min_p, 0.05);
    assert_eq!(req.repetition_penalty, 1.1);
    assert!(req.validate().is_ok());

    let min: ResponsesRequest =
        serde_json::from_str(r#"{"model":"m","input":"hi"}"#).expect("minimal");
    assert_eq!(min.temperature, Some(1.0));
    assert_eq!(min.priority, 0);
    assert_eq!(min.top_k, -1);
    assert_eq!(min.min_p, 0.0);
    assert_eq!(min.repetition_penalty, 1.0);

    let null_temp: ResponsesRequest =
        serde_json::from_str(r#"{"model":"m","input":"hi","temperature":null}"#)
            .expect("explicit null temperature");
    assert_eq!(null_temp.temperature, None);

    let opt_first: ResponsesRequest =
        serde_json::from_str(r#"{"stream":true,"instructions":"sys","input":"hi","model":"m"}"#)
            .expect("optional before required");
    assert_eq!(opt_first.model, "m");
    assert_eq!(opt_first.stream, Some(true));
    assert_eq!(opt_first.instructions.as_deref(), Some("sys"));

    for bad in [
        r"{}",
        r#"{"model":"m"}"#,
        r#"{"input":"hi"}"#,
        r#"{"model":"m","input":"hi","unknown_key":1}"#,
        r#"{"model":"a","model":"b","input":"hi"}"#,
        r#"{"model":"m","input":"hi","instructions":null,"instructions":"x"}"#,
        r#"{"model":"m","input":"hi","priority":null}"#,
        r#"{"model":"m","input":"hi","top_k":null}"#,
        r#"{"model":"m","input":"hi","min_p":null}"#,
        r#"{"model":"m","input":"hi","repetition_penalty":null}"#,
    ] {
        assert!(
            serde_json::from_str::<ResponsesRequest>(bad).is_err(),
            "{bad}"
        );
    }

    #[cfg(feature = "axum")]
    {
        use axum::{
            body::{to_bytes, Body},
            extract::FromRequest,
            http::{Request, StatusCode},
        };
        use openai_protocol::validated::ValidatedJson;

        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime");
        for (body, expected_param, expected_code) in [
            (
                r#"{"model":"m","input":"hi","bogus":1}"#,
                "bogus",
                "unknown_parameter",
            ),
            (
                r#"{"model":"m","input":"hi","priority":"high"}"#,
                "priority",
                "invalid_type",
            ),
            (r"{}", "input", "missing_required_parameter"),
        ] {
            let req = Request::builder()
                .method("POST")
                .header("content-type", "application/json")
                .body(Body::from(body))
                .expect("request");
            let Err(resp) = rt.block_on(ValidatedJson::<ResponsesRequest>::from_request(req, &()))
            else {
                panic!("expected refusal for {body}");
            };
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let bytes = rt
                .block_on(to_bytes(resp.into_body(), usize::MAX))
                .expect("body");
            let env: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
            assert_eq!(env["error"]["param"], expected_param, "{env}");
            assert_eq!(env["error"]["code"], expected_code, "{env}");
        }
    }
}

#[test]
fn responses_response_direct_serialize_wire_order_and_nulls() {
    use std::collections::HashMap;

    use openai_protocol::responses::{
        IncompleteDetails, IncompleteReason, InputTokensDetails, OutputTokensDetails,
        ReasoningInfo, ResponseStatus, ResponseUsage, ResponsesResponse, ResponsesUsage,
        ServiceTier, TextConfig, TextFormat, Verbosity,
    };

    let minimal: ResponsesResponse =
        serde_json::from_str(r#"{"id":"resp_min","created_at":1,"status":"queued","model":"m"}"#)
            .unwrap();
    let wire = serde_json::to_string(&minimal).unwrap();
    let expected = concat!(
        r#"{"id":"resp_min","object":"response","created_at":1,"completed_at":null,"#,
        r#""background":null,"status":"queued","error":null,"incomplete_details":null,"#,
        r#""instructions":null,"max_output_tokens":null,"max_tool_calls":null,"model":"m","#,
        r#""output":[],"parallel_tool_calls":true,"previous_response_id":null,"#,
        r#""prompt_cache_key":null,"prompt_cache_retention":null,"reasoning":null,"#,
        r#""service_tier":null,"store":true,"temperature":null,"text":null,"#,
        r#""tool_choice":"auto","tools":[],"top_logprobs":null,"top_p":null,"#,
        r#""truncation":null,"usage":null,"user":null,"safety_identifier":null,"#,
        r#""frequency_penalty":null,"presence_penalty":null,"metadata":{}}"#
    );
    assert_eq!(wire, expected);
    assert_eq!(serde_json::to_vec(&minimal).unwrap(), expected.as_bytes());
    let val = serde_json::to_value(&minimal).unwrap();
    assert_eq!(serde_json::to_string(&val).unwrap(), expected);
    assert_eq!(
        serde_json::to_string_pretty(&minimal).unwrap(),
        serde_json::to_string_pretty(&val).unwrap()
    );

    let mut full = minimal.clone();
    full.completed_at = Some(2);
    full.background = Some(true);
    full.conversation = Some("conv_1".to_string());
    full.status = ResponseStatus::Incomplete;
    full.error = Some(json!({"code": "err"}));
    full.incomplete_details = Some(IncompleteDetails {
        reason: IncompleteReason::MaxOutputTokens,
    });
    full.instructions = Some("inst".to_string());
    full.max_output_tokens = Some(100);
    full.max_tool_calls = Some(4);
    full.parallel_tool_calls = false;
    full.previous_response_id = Some("prev".to_string());
    full.prompt_cache_key = Some("ck".to_string());
    full.prompt_cache_retention = Some(PromptCacheRetention::InMemory);
    full.reasoning = Some(ReasoningInfo {
        effort: Some("high".to_string()),
        summary: Some("auto".to_string()),
        mode: Some("m".to_string()),
        context: Some("c".to_string()),
        generate_summary: Some("g".to_string()),
    });
    full.service_tier = Some(ServiceTier::Priority);
    full.store = false;
    full.temperature = Some(0.5);
    full.text = Some(TextConfig {
        format: Some(TextFormat::JsonSchema {
            name: "s".to_string(),
            schema: json!({"type": "object"}),
            description: Some("d".to_string()),
            strict: Some(true),
        }),
        verbosity: Some(Verbosity::High),
    });
    full.tool_choice =
        serde_json::from_str(r#"{"type":"function","name":"f","namespace":"ns"}"#).unwrap();
    full.top_logprobs = Some(3);
    full.top_p = Some(0.75);
    full.truncation = Some("auto".to_string());
    full.usage = Some(ResponsesUsage::Modern(ResponseUsage {
        input_tokens: 10,
        output_tokens: 5,
        total_tokens: 15,
        input_tokens_details: InputTokensDetails { cached_tokens: 2 },
        output_tokens_details: OutputTokensDetails {
            reasoning_tokens: 1,
        },
    }));
    full.user = Some("u".to_string());
    full.safety_identifier = Some("sid".to_string());
    full.frequency_penalty = Some(0.25);
    full.presence_penalty = Some(-0.25);
    full.metadata = HashMap::from([("k".to_string(), json!("v"))]);

    let full_val = serde_json::to_value(&full).unwrap();
    let full_keys: Vec<&str> = full_val
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(full_keys.len(), 34);
    assert_eq!(full_keys[5], "conversation");
    assert_eq!(full_val["conversation"], json!({"id": "conv_1"}));
    assert_eq!(
        serde_json::to_string(&full).unwrap(),
        serde_json::to_string(&full_val).unwrap()
    );
    assert_eq!(
        serde_json::to_string_pretty(&full).unwrap(),
        serde_json::to_string_pretty(&full_val).unwrap()
    );
    let roundtrip: ResponsesResponse =
        serde_json::from_str(&serde_json::to_string(&full).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_string(&roundtrip).unwrap(),
        serde_json::to_string(&full).unwrap()
    );
}

#[test]
fn response_output_item_and_tool_direct_serialize_all_variants_and_bitmasks() {
    use openai_protocol::{
        common::Function,
        responses::{
            FunctionTool, ReasoningInfo, ResponseContentPart, ResponseOutputItem, ResponseTool,
            SummaryTextContent, TextConfig, TextFormat, Verbosity,
        },
    };

    let output_items: &[&str] = &[
        r#"{"type":"message","id":"m1","role":"assistant","content":[{"type":"output_text","text":"hi","annotations":[]}],"status":"completed"}"#,
        r#"{"type":"message","id":"m2","role":"assistant","content":[{"type":"output_text","text":"hi","annotations":[{"type":"url_citation","url":"https://e","title":"E","start_index":0,"end_index":2}],"logprobs":{"content":[{"token":"a","logprob":-0.5,"bytes":[97],"top_logprobs":[]}],"refusal":null}}],"status":"completed","phase":"commentary"}"#,
        r#"{"type":"reasoning","id":"r1","summary":[],"content":[]}"#,
        r#"{"type":"reasoning","id":"r2","summary":[{"type":"summary_text","text":"s"}],"content":[{"type":"reasoning_text","text":"c"}],"encrypted_content":"e","status":"completed"}"#,
        r#"{"type":"function_call","call_id":"c1","name":"f","arguments":"{}","status":"completed"}"#,
        r#"{"type":"function_call","id":"i1","call_id":"c1","name":"f","namespace":"ns","arguments":"{}","output":"o","status":"completed"}"#,
        r#"{"type":"custom_tool_call","call_id":"c","input":"i","name":"n"}"#,
        r#"{"type":"custom_tool_call","call_id":"c","input":"i","name":"n","id":"id","namespace":"ns"}"#,
        r#"{"type":"mcp_list_tools","id":"ml","server_label":"s","tools":[]}"#,
        r#"{"type":"mcp_list_tools","id":"ml","server_label":"s","tools":[{"name":"t","input_schema":{}}],"error":"e"}"#,
        r#"{"type":"mcp_call","id":"mc","status":"completed","arguments":"{}","name":"n","output":"o","server_label":"s"}"#,
        r#"{"type":"mcp_call","id":"mc","status":"failed","approval_request_id":"a","arguments":"{}","error":{"type":"mcp_protocol_error","code":1,"message":"m"},"name":"n","output":"","server_label":"s"}"#,
        r#"{"type":"mcp_approval_request","id":"ma","server_label":"s","name":"n","arguments":"{}"}"#,
        r#"{"type":"web_search_call","id":"w","status":"completed","action":{"type":"search","query":"q"}}"#,
        r#"{"type":"web_search_call","id":"w","status":"completed","action":{"type":"open_page","url":"https://e"},"results":[{"url":"https://e"}]}"#,
        r#"{"type":"code_interpreter_call","id":"ci","status":"completed","container_id":"c"}"#,
        r#"{"type":"code_interpreter_call","id":"ci","status":"completed","container_id":"c","code":"1","outputs":[{"type":"logs","logs":"1"}]}"#,
        r#"{"type":"file_search_call","id":"fs","status":"completed","queries":["q"]}"#,
        r#"{"type":"file_search_call","id":"fs","status":"completed","queries":["q"],"results":[{"file_id":"f","filename":"a"}]}"#,
        r#"{"type":"image_generation_call","id":"ig","result":"AA","status":"completed"}"#,
        r#"{"type":"image_generation_call","id":"ig","action":"generate","background":"opaque","output_format":"png","quality":"high","result":"AA","revised_prompt":"p","size":"1024x1024","status":"completed"}"#,
        r#"{"type":"compaction","id":"cm","encrypted_content":"ec"}"#,
        r#"{"type":"computer_call","id":"cc","call_id":"c","status":"completed","pending_safety_checks":[]}"#,
        r#"{"type":"computer_call","id":"cc","call_id":"c","action":{"type":"screenshot"},"actions":[{"type":"wait"}],"status":"completed","pending_safety_checks":[{"id":"s","code":"c","message":"m"}]}"#,
        r#"{"type":"computer_call_output","call_id":"c","output":{"type":"computer_screenshot","image_url":"https://e"}}"#,
        r#"{"type":"computer_call_output","id":"co","call_id":"c","output":{"type":"computer_screenshot","file_id":"f"},"acknowledged_safety_checks":[{"id":"s","code":"c","message":"m"}],"status":"completed"}"#,
        r#"{"type":"shell_call","id":"sc","call_id":"c","action":{"commands":["ls"]},"status":"completed"}"#,
        r#"{"type":"shell_call","id":"sc","call_id":"c","action":{"commands":["ls"]},"environment":{"type":"local"},"status":"completed","created_by":"p"}"#,
        r#"{"type":"shell_call_output","id":"so","call_id":"c","output":[],"status":"completed"}"#,
        r#"{"type":"shell_call_output","id":"so","call_id":"c","output":[{"outcome":{"type":"exit","exit_code":0},"stderr":"","stdout":"o"}],"max_output_length":64,"status":"completed","created_by":"p"}"#,
        r#"{"type":"apply_patch_call","id":"ap","call_id":"c","operation":{"type":"delete_file","path":"a"},"status":"completed"}"#,
        r#"{"type":"apply_patch_call_output","id":"ao","call_id":"c","status":"completed"}"#,
        r#"{"type":"apply_patch_call_output","id":"ao","call_id":"c","status":"failed","output":"err"}"#,
        r#"{"type":"local_shell_call","id":"ls","call_id":"c","action":{"type":"exec","command":["ls"],"env":{}},"status":"completed"}"#,
        r#"{"type":"local_shell_call_output","id":"lo","output":"ok"}"#,
        r#"{"type":"local_shell_call_output","id":"lo","output":"ok","status":"completed"}"#,
    ];
    for &raw in output_items {
        let item: ResponseOutputItem = serde_json::from_str(raw).unwrap();
        let compact = serde_json::to_string(&item).unwrap();
        assert_eq!(compact, raw);
        let val = serde_json::to_value(&item).unwrap();
        assert_eq!(serde_json::to_string(&val).unwrap(), raw);
        assert_eq!(
            serde_json::to_string_pretty(&item).unwrap(),
            serde_json::to_string_pretty(&val).unwrap()
        );
    }

    for mask in 0u8..16 {
        let mut extra = serde_json::Map::new();
        if (mask & 8) != 0 {
            extra.insert("defer_loading".to_string(), json!(true));
        }
        let tool = ResponseTool::Function(FunctionTool {
            function: Function {
                name: format!("fn_{mask}"),
                description: ((mask & 1) != 0).then(|| "desc".to_string()),
                parameters: ((mask & 2) != 0).then(|| json!({"type": "object"})),
                strict: ((mask & 4) != 0).then_some(true),
                extra,
            },
        });
        let compact = serde_json::to_string(&tool).unwrap();
        let val = serde_json::to_value(&tool).unwrap();
        assert_eq!(val["type"], "function");
        assert!(val.as_object().unwrap().contains_key("parameters"));
        assert_eq!(serde_json::to_string(&val).unwrap(), compact);
        let rt: ResponseTool = serde_json::from_str(&compact).unwrap();
        assert_eq!(serde_json::to_string(&rt).unwrap(), compact);
    }

    let cold_tools: &[&str] = &[
        r#"{"type":"web_search_preview","search_context_size":"high"}"#,
        r#"{"type":"web_search","search_context_size":"medium"}"#,
        r#"{"type":"code_interpreter","container":{"type":"auto"}}"#,
        r#"{"type":"mcp","server_url":"https://e","server_label":"s"}"#,
        r#"{"type":"file_search","vector_store_ids":["v"]}"#,
        r#"{"type":"image_generation","quality":"high"}"#,
        r#"{"type":"computer"}"#,
        r#"{"type":"computer_use_preview","display_height":720,"display_width":1280,"environment":"browser"}"#,
        r#"{"type":"custom","name":"c"}"#,
        r#"{"type":"namespace","description":"d","name":"n","tools":[{"type":"function","name":"f","parameters":null}]}"#,
        r#"{"type":"shell"}"#,
        r#"{"type":"apply_patch","allowed_callers":["direct"]}"#,
        r#"{"type":"local_shell"}"#,
        r#"{"type":"tool_search","execution":"server"}"#,
        r#"{"type":"programmatic_tool_calling"}"#,
    ];
    for &raw in cold_tools {
        let tool: ResponseTool = serde_json::from_str(raw).unwrap();
        let compact = serde_json::to_string(&tool).unwrap();
        assert_eq!(compact, raw);
        let val = serde_json::to_value(&tool).unwrap();
        assert_eq!(serde_json::to_string(&val).unwrap(), raw);
    }

    for &raw in &[
        r#"{"type":"input_text","text":"t"}"#,
        r#"{"type":"input_image","detail":"high","file_id":"f","image_url":"u"}"#,
        r#"{"type":"input_file","detail":"low","file_data":"d","file_id":"f","file_url":"u","filename":"n"}"#,
        r#"{"type":"refusal","refusal":"no"}"#,
    ] {
        let part: ResponseContentPart = serde_json::from_str(raw).unwrap();
        assert_eq!(serde_json::to_string(&part).unwrap(), raw);
    }
    assert_eq!(
        serde_json::to_string(&SummaryTextContent::SummaryText {
            text: "sum".to_string()
        })
        .unwrap(),
        r#"{"type":"summary_text","text":"sum"}"#
    );

    for mask in 0u8..32 {
        let ri = ReasoningInfo {
            effort: ((mask & 1) != 0).then(|| "high".to_string()),
            summary: ((mask & 2) != 0).then(|| "auto".to_string()),
            mode: ((mask & 4) != 0).then(|| "m".to_string()),
            context: ((mask & 8) != 0).then(|| "c".to_string()),
            generate_summary: ((mask & 16) != 0).then(|| "g".to_string()),
        };
        let val = serde_json::to_value(&ri).unwrap();
        assert!(val.as_object().unwrap().contains_key("effort"));
        assert!(val.as_object().unwrap().contains_key("summary"));
        assert_eq!(
            serde_json::to_string(&ri).unwrap(),
            serde_json::to_string(&val).unwrap()
        );
    }

    for fmt in [
        None,
        Some(TextFormat::Text),
        Some(TextFormat::JsonObject),
        Some(TextFormat::JsonSchema {
            name: "n".to_string(),
            schema: json!({"type": "object"}),
            description: Some("d".to_string()),
            strict: Some(false),
        }),
    ] {
        for verbosity in [None, Some(Verbosity::Medium)] {
            let cfg = TextConfig {
                format: fmt.clone(),
                verbosity,
            };
            let val = serde_json::to_value(&cfg).unwrap();
            assert_eq!(
                serde_json::to_string(&cfg).unwrap(),
                serde_json::to_string(&val).unwrap()
            );
        }
    }
}

#[test]
fn responses_direct_serialize_preserves_serde_data_model_events() {
    use std::fmt;

    use openai_protocol::{
        common::{Detail, Function},
        responses::{
            FunctionTool, InputTokensDetails, MessagePhase, OutputTokensDetails, ReasoningInfo,
            ResponseContentPart, ResponseOutputItem, ResponseTool, ResponseUsage,
            ResponsesResponse, SummaryTextContent, TextConfig, TextFormat, Verbosity,
        },
    };
    use serde::{ser, Serialize, Serializer};

    #[derive(Debug)]
    struct RecErr(String);
    impl fmt::Display for RecErr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }
    impl std::error::Error for RecErr {}
    impl ser::Error for RecErr {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct Rec(Vec<String>);
    struct RecSeq<'a>(&'a mut Vec<String>, bool);
    struct RecMap<'a>(&'a mut Vec<String>, bool);
    struct RecStruct<'a>(&'a mut Vec<String>, bool);

    impl ser::SerializeSeq for RecSeq<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut RecRef(self.0, self.1))
        }
        fn end(self) -> Result<(), RecErr> {
            self.0.push("end_seq".into());
            Ok(())
        }
    }
    impl ser::SerializeTuple for RecSeq<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut RecRef(self.0, self.1))
        }
        fn end(self) -> Result<(), RecErr> {
            self.0.push("end_tuple".into());
            Ok(())
        }
    }
    impl ser::SerializeTupleStruct for RecSeq<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut RecRef(self.0, self.1))
        }
        fn end(self) -> Result<(), RecErr> {
            self.0.push("end_tuple_struct".into());
            Ok(())
        }
    }
    impl ser::SerializeTupleVariant for RecSeq<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            v.serialize(&mut RecRef(self.0, self.1))
        }
        fn end(self) -> Result<(), RecErr> {
            self.0.push("end_tuple_var".into());
            Ok(())
        }
    }
    impl ser::SerializeMap for RecMap<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, k: &T) -> Result<(), RecErr> {
            self.0.push("mk:".into());
            k.serialize(&mut RecRef(self.0, self.1))
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), RecErr> {
            self.0.push("mv:".into());
            v.serialize(&mut RecRef(self.0, self.1))
        }
        fn end(self) -> Result<(), RecErr> {
            self.0.push("end_map".into());
            Ok(())
        }
    }
    impl ser::SerializeStruct for RecStruct<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            self.0.push(format!("f({key})="));
            v.serialize(&mut RecRef(self.0, self.1))
        }
        fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
            self.0.push(format!("skip({key})"));
            Ok(())
        }
        fn end(self) -> Result<(), RecErr> {
            self.0.push("end_struct".into());
            Ok(())
        }
    }
    impl ser::SerializeStructVariant for RecStruct<'_> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            key: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            self.0.push(format!("f({key})="));
            v.serialize(&mut RecRef(self.0, self.1))
        }
        fn skip_field(&mut self, key: &'static str) -> Result<(), RecErr> {
            self.0.push(format!("skip({key})"));
            Ok(())
        }
        fn end(self) -> Result<(), RecErr> {
            self.0.push("end_struct_var".into());
            Ok(())
        }
    }

    struct RecRef<'a>(&'a mut Vec<String>, bool);
    impl<'a> Serializer for &'a mut RecRef<'_> {
        type Ok = ();
        type Error = RecErr;
        type SerializeSeq = RecSeq<'a>;
        type SerializeTuple = RecSeq<'a>;
        type SerializeTupleStruct = RecSeq<'a>;
        type SerializeTupleVariant = RecSeq<'a>;
        type SerializeMap = RecMap<'a>;
        type SerializeStruct = RecStruct<'a>;
        type SerializeStructVariant = RecStruct<'a>;

        fn serialize_bool(self, v: bool) -> Result<(), RecErr> {
            self.0.push(format!("bool({v})"));
            Ok(())
        }
        fn serialize_i8(self, v: i8) -> Result<(), RecErr> {
            self.0.push(format!("i8({v})"));
            Ok(())
        }
        fn serialize_i16(self, v: i16) -> Result<(), RecErr> {
            self.0.push(format!("i16({v})"));
            Ok(())
        }
        fn serialize_i32(self, v: i32) -> Result<(), RecErr> {
            self.0.push(format!("i32({v})"));
            Ok(())
        }
        fn serialize_i64(self, v: i64) -> Result<(), RecErr> {
            self.0.push(format!("i64({v})"));
            Ok(())
        }
        fn serialize_u8(self, v: u8) -> Result<(), RecErr> {
            self.0.push(format!("u8({v})"));
            Ok(())
        }
        fn serialize_u16(self, v: u16) -> Result<(), RecErr> {
            self.0.push(format!("u16({v})"));
            Ok(())
        }
        fn serialize_u32(self, v: u32) -> Result<(), RecErr> {
            self.0.push(format!("u32({v})"));
            Ok(())
        }
        fn serialize_u64(self, v: u64) -> Result<(), RecErr> {
            self.0.push(format!("u64({v})"));
            Ok(())
        }
        fn serialize_f32(self, v: f32) -> Result<(), RecErr> {
            self.0.push(format!("f32({v})"));
            Ok(())
        }
        fn serialize_f64(self, v: f64) -> Result<(), RecErr> {
            self.0.push(format!("f64({v})"));
            Ok(())
        }
        fn serialize_char(self, v: char) -> Result<(), RecErr> {
            self.0.push(format!("char({v})"));
            Ok(())
        }
        fn serialize_str(self, v: &str) -> Result<(), RecErr> {
            self.0.push(format!("str({v:?})"));
            Ok(())
        }
        fn serialize_bytes(self, v: &[u8]) -> Result<(), RecErr> {
            self.0.push(format!("bytes({})", v.len()));
            Ok(())
        }
        fn serialize_none(self) -> Result<(), RecErr> {
            self.0.push("None".into());
            Ok(())
        }
        fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), RecErr> {
            self.0.push("Some(".into());
            v.serialize(&mut RecRef(self.0, self.1))?;
            self.0.push(")".into());
            Ok(())
        }
        fn serialize_unit(self) -> Result<(), RecErr> {
            self.0.push("unit".into());
            Ok(())
        }
        fn serialize_unit_struct(self, n: &'static str) -> Result<(), RecErr> {
            self.0.push(format!("unit_struct({n})"));
            Ok(())
        }
        fn serialize_unit_variant(
            self,
            n: &'static str,
            i: u32,
            v: &'static str,
        ) -> Result<(), RecErr> {
            self.0.push(format!("unit_var({n}::{v}#{i})"));
            Ok(())
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            n: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            self.0.push(format!("nt({n})"));
            v.serialize(&mut RecRef(self.0, self.1))
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            n: &'static str,
            i: u32,
            var: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            self.0.push(format!("nt_var({n}::{var}#{i})"));
            v.serialize(&mut RecRef(self.0, self.1))
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<RecSeq<'a>, RecErr> {
            self.0.push(format!("seq({len:?})"));
            Ok(RecSeq(self.0, self.1))
        }
        fn serialize_tuple(self, len: usize) -> Result<RecSeq<'a>, RecErr> {
            self.0.push(format!("tuple({len})"));
            Ok(RecSeq(self.0, self.1))
        }
        fn serialize_tuple_struct(self, n: &'static str, len: usize) -> Result<RecSeq<'a>, RecErr> {
            self.0.push(format!("tuple_struct({n},{len})"));
            Ok(RecSeq(self.0, self.1))
        }
        fn serialize_tuple_variant(
            self,
            n: &'static str,
            i: u32,
            v: &'static str,
            len: usize,
        ) -> Result<RecSeq<'a>, RecErr> {
            self.0.push(format!("tuple_var({n}::{v}#{i},{len})"));
            Ok(RecSeq(self.0, self.1))
        }
        fn serialize_map(self, len: Option<usize>) -> Result<RecMap<'a>, RecErr> {
            self.0.push(format!("map({len:?})"));
            Ok(RecMap(self.0, self.1))
        }
        fn serialize_struct(self, n: &'static str, len: usize) -> Result<RecStruct<'a>, RecErr> {
            self.0.push(format!("struct({n},{len})"));
            Ok(RecStruct(self.0, self.1))
        }
        fn serialize_struct_variant(
            self,
            n: &'static str,
            i: u32,
            v: &'static str,
            len: usize,
        ) -> Result<RecStruct<'a>, RecErr> {
            self.0.push(format!("struct_var({n}::{v}#{i},{len})"));
            Ok(RecStruct(self.0, self.1))
        }
        fn is_human_readable(&self) -> bool {
            self.1
        }
    }

    fn events<T: Serialize>(v: &T) -> String {
        let mut hr = Rec(Vec::new());
        v.serialize(&mut RecRef(&mut hr.0, true)).unwrap();
        let mut bin = Rec(Vec::new());
        v.serialize(&mut RecRef(&mut bin.0, false)).unwrap();
        let hr_str = hr.0.join(" | ");
        assert_eq!(hr_str, bin.0.join(" | "), "hr vs bin Serde events diverged");
        hr_str
    }

    assert_eq!(
        events(&ReasoningInfo {
            effort: Some("high".into()),
            summary: Some("auto".into()),
            mode: Some("m".into()),
            context: Some("c".into()),
            generate_summary: Some("g".into()),
        }),
        r#"struct(ReasoningInfo,5) | f(effort)= | Some( | str("high") | ) | f(summary)= | Some( | str("auto") | ) | f(mode)= | Some( | str("m") | ) | f(context)= | Some( | str("c") | ) | f(generate_summary)= | Some( | str("g") | ) | end_struct"#
    );
    assert_eq!(
        events(&ReasoningInfo::default()),
        "struct(ReasoningInfo,2) | f(effort)= | None | f(summary)= | None | skip(mode) | skip(context) | skip(generate_summary) | end_struct"
    );
    assert_eq!(
        events(&TextConfig {
            format: Some(TextFormat::JsonSchema {
                name: "s".into(),
                schema: json!({}),
                description: Some("d".into()),
                strict: Some(true),
            }),
            verbosity: Some(Verbosity::High),
        }),
        r#"struct(TextConfig,2) | f(format)= | Some( | struct(TextFormat,5) | f(type)= | str("json_schema") | f(name)= | str("s") | f(schema)= | map(Some(0)) | end_map | f(description)= | Some( | str("d") | ) | f(strict)= | Some( | bool(true) | ) | end_struct | ) | f(verbosity)= | Some( | unit_var(Verbosity::high#2) | ) | end_struct"#
    );
    assert_eq!(
        events(&TextConfig::default()),
        "struct(TextConfig,0) | skip(format) | skip(verbosity) | end_struct"
    );
    assert_eq!(
        events(&TextFormat::Text),
        r#"struct(TextFormat,1) | f(type)= | str("text") | end_struct"#
    );
    assert_eq!(
        events(&ResponseUsage {
            input_tokens: 10,
            output_tokens: 5,
            total_tokens: 15,
            input_tokens_details: InputTokensDetails { cached_tokens: 2 },
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: 1,
            },
        }),
        "struct(ResponseUsage,5) | f(input_tokens)= | u32(10) | f(output_tokens)= | u32(5) | f(total_tokens)= | u32(15) | f(input_tokens_details)= | struct(InputTokensDetails,1) | f(cached_tokens)= | u32(2) | end_struct | f(output_tokens_details)= | struct(OutputTokensDetails,1) | f(reasoning_tokens)= | u32(1) | end_struct | end_struct"
    );
    assert_eq!(
        events(&SummaryTextContent::SummaryText { text: "s".into() }),
        r#"struct(SummaryTextContent,2) | f(type)= | str("summary_text") | f(text)= | str("s") | end_struct"#
    );
    let part_out: ResponseContentPart = serde_json::from_str(
        r#"{"type":"output_text","text":"hi","annotations":[],"logprobs":{"content":[],"refusal":null}}"#,
    )
    .unwrap();
    assert_eq!(
        events(&part_out),
        r#"struct(ResponseContentPart,4) | f(type)= | str("output_text") | f(text)= | str("hi") | f(annotations)= | seq(Some(0)) | end_seq | f(logprobs)= | Some( | struct(ChatLogProbs,2) | f(content)= | Some( | seq(Some(0)) | end_seq | ) | f(refusal)= | None | end_struct | ) | end_struct"#
    );
    assert_eq!(
        events(&ResponseContentPart::InputImage {
            detail: Some(Detail::High),
            file_id: Some("f".into()),
            image_url: None,
        }),
        r#"struct(ResponseContentPart,3) | f(type)= | str("input_image") | f(detail)= | Some( | unit_var(Detail::high#1) | ) | f(file_id)= | Some( | str("f") | ) | skip(image_url) | end_struct"#
    );
    assert_eq!(
        events(&ResponseOutputItem::Message {
            id: "m1".into(),
            role: "assistant".into(),
            content: vec![],
            status: "completed".into(),
            phase: Some(MessagePhase::Commentary),
        }),
        r#"struct(ResponseOutputItem,6) | f(type)= | str("message") | f(id)= | str("m1") | f(role)= | str("assistant") | f(content)= | seq(Some(0)) | end_seq | f(status)= | str("completed") | f(phase)= | Some( | unit_var(MessagePhase::commentary#0) | ) | end_struct"#
    );
    assert_eq!(
        events(&ResponseOutputItem::FunctionToolCall {
            id: Some("i1".into()),
            call_id: "c1".into(),
            name: "f".into(),
            namespace: Some("ns".into()),
            arguments: "{}".into(),
            output: Some("o".into()),
            status: "completed".into(),
        }),
        r#"struct(ResponseOutputItem,8) | f(type)= | str("function_call") | f(id)= | Some( | str("i1") | ) | f(call_id)= | str("c1") | f(name)= | str("f") | f(namespace)= | Some( | str("ns") | ) | f(arguments)= | str("{}") | f(output)= | Some( | str("o") | ) | f(status)= | str("completed") | end_struct"#
    );
    let comp_empty: ResponseOutputItem = serde_json::from_str(
        r#"{"type":"computer_call_output","call_id":"c","output":{"type":"computer_screenshot","image_url":"https://e"}}"#,
    )
    .unwrap();
    assert_eq!(
        events(&comp_empty),
        r#"struct(ResponseOutputItem,3) | f(type)= | str("computer_call_output") | skip(id) | f(call_id)= | str("c") | f(output)= | struct(ComputerCallOutputContent,2) | f(type)= | str("computer_screenshot") | skip(file_id) | f(image_url)= | Some( | str("https://e") | ) | end_struct | skip(acknowledged_safety_checks) | skip(status) | end_struct"#
    );
    assert_eq!(
        events(&ResponseTool::Function(FunctionTool {
            function: Function {
                name: "f".into(),
                description: Some("d".into()),
                parameters: Some(json!({})),
                strict: Some(true),
                extra: serde_json::Map::new(),
            },
        })),
        r#"map(Some(5)) | mk: | str("type") | mv: | str("function") | mk: | str("name") | mv: | str("f") | mk: | str("description") | mv: | str("d") | mk: | str("parameters") | mv: | Some( | map(Some(0)) | end_map | ) | mk: | str("strict") | mv: | bool(true) | end_map"#
    );
    assert_eq!(
        events(&ResponseTool::Computer),
        r#"struct(ResponseTool,1) | f(type)= | str("computer") | end_struct"#
    );
    let resp_min: ResponsesResponse =
        serde_json::from_str(r#"{"id":"r1","created_at":1,"status":"completed","model":"m"}"#)
            .unwrap();
    assert!(events(&resp_min).contains("f(background)= | None | skip(conversation) | f(status)= | unit_var(ResponseStatus::completed#2)"));
    let mut resp_conv = resp_min;
    resp_conv.conversation = Some("conv_1".into());
    assert!(events(&resp_conv).contains(
        r#"f(background)= | None | f(conversation)= | struct(ResponseConversation,1) | f(id)= | str("conv_1") | end_struct | f(status)="#
    ));

    let msg_single: ResponseOutputItem = serde_json::from_str(
        r#"{"type":"message","id":"m1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hi","annotations":[]}]}"#,
    )
    .unwrap();
    assert_eq!(
        events(&msg_single),
        r#"struct(ResponseOutputItem,5) | f(type)= | str("message") | f(id)= | str("m1") | f(role)= | str("assistant") | f(content)= | seq(Some(1)) | struct(ResponseContentPart,3) | f(type)= | str("output_text") | f(text)= | str("hi") | f(annotations)= | seq(Some(0)) | end_seq | skip(logprobs) | end_struct | end_seq | f(status)= | str("completed") | skip(phase) | end_struct"#
    );
    let msg_multi: ResponseOutputItem = serde_json::from_str(
        r#"{"type":"message","id":"m2","role":"assistant","status":"completed","phase":"final_answer","content":[{"type":"output_text","text":"a","annotations":[]},{"type":"output_text","text":"b","annotations":[]}]}"#,
    )
    .unwrap();
    assert_eq!(
        events(&msg_multi),
        r#"struct(ResponseOutputItem,6) | f(type)= | str("message") | f(id)= | str("m2") | f(role)= | str("assistant") | f(content)= | seq(Some(2)) | struct(ResponseContentPart,3) | f(type)= | str("output_text") | f(text)= | str("a") | f(annotations)= | seq(Some(0)) | end_seq | skip(logprobs) | end_struct | struct(ResponseContentPart,3) | f(type)= | str("output_text") | f(text)= | str("b") | f(annotations)= | seq(Some(0)) | end_seq | skip(logprobs) | end_struct | end_seq | f(status)= | str("completed") | f(phase)= | Some( | unit_var(MessagePhase::final_answer#1) | ) | end_struct"#
    );
    let msg_slow: ResponseOutputItem = serde_json::from_str(
        r#"{"type":"message","id":"m3","role":"assistant","status":"completed","content":[{"type":"refusal","refusal":"no"}]}"#,
    )
    .unwrap();
    assert_eq!(
        events(&msg_slow),
        r#"struct(ResponseOutputItem,5) | f(type)= | str("message") | f(id)= | str("m3") | f(role)= | str("assistant") | f(content)= | seq(Some(1)) | struct(ResponseContentPart,2) | f(type)= | str("refusal") | f(refusal)= | str("no") | end_struct | end_seq | f(status)= | str("completed") | skip(phase) | end_struct"#
    );
    let reason_single: ResponseOutputItem = serde_json::from_str(
        r#"{"type":"reasoning","id":"r1","summary":[{"type":"summary_text","text":"think"}],"status":"completed"}"#,
    )
    .unwrap();
    assert_eq!(
        events(&reason_single),
        r#"struct(ResponseOutputItem,5) | f(type)= | str("reasoning") | f(id)= | str("r1") | f(summary)= | seq(Some(1)) | struct(SummaryTextContent,2) | f(type)= | str("summary_text") | f(text)= | str("think") | end_struct | end_seq | f(content)= | seq(Some(0)) | end_seq | skip(encrypted_content) | f(status)= | Some( | str("completed") | ) | end_struct"#
    );
    let reason_multi: ResponseOutputItem = serde_json::from_str(
        r#"{"type":"reasoning","id":"r2","summary":[{"type":"summary_text","text":"s1"},{"type":"summary_text","text":"s2"}],"encrypted_content":"enc"}"#,
    )
    .unwrap();
    assert_eq!(
        events(&reason_multi),
        r#"struct(ResponseOutputItem,5) | f(type)= | str("reasoning") | f(id)= | str("r2") | f(summary)= | seq(Some(2)) | struct(SummaryTextContent,2) | f(type)= | str("summary_text") | f(text)= | str("s1") | end_struct | struct(SummaryTextContent,2) | f(type)= | str("summary_text") | f(text)= | str("s2") | end_struct | end_seq | f(content)= | seq(Some(0)) | end_seq | f(encrypted_content)= | Some( | str("enc") | ) | skip(status) | end_struct"#
    );
    let reason_slow: ResponseOutputItem = serde_json::from_str(
        r#"{"type":"reasoning","id":"r3","summary":[],"content":[{"type":"reasoning_text","text":"raw"}]}"#,
    )
    .unwrap();
    assert_eq!(
        events(&reason_slow),
        r#"struct(ResponseOutputItem,4) | f(type)= | str("reasoning") | f(id)= | str("r3") | f(summary)= | seq(Some(0)) | end_seq | f(content)= | seq(Some(1)) | struct(ResponseReasoningContent,2) | f(type)= | str("reasoning_text") | f(text)= | str("raw") | end_struct | end_seq | skip(encrypted_content) | skip(status) | end_struct"#
    );
    assert_eq!(
        events(&TextFormat::JsonObject),
        r#"struct(TextFormat,1) | f(type)= | str("json_object") | end_struct"#
    );
    let incomplete = IncompleteDetails {
        reason: IncompleteReason::MaxOutputTokens,
    };
    assert_eq!(
        events(&incomplete),
        "struct(IncompleteDetails,1) | f(reason)= | unit_var(IncompleteReason::max_output_tokens#0) | end_struct"
    );
    let fn_tool_extra: ResponseTool = serde_json::from_str(
        r#"{"type":"function","name":"lookup","parameters":null,"defer_loading":true}"#,
    )
    .unwrap();
    assert_eq!(
        events(&fn_tool_extra),
        r#"map(Some(4)) | mk: | str("type") | mv: | str("function") | mk: | str("name") | mv: | str("lookup") | mk: | str("parameters") | mv: | None | mk: | str("defer_loading") | mv: | bool(true) | end_map"#
    );
    let msg_empty: ResponseOutputItem = serde_json::from_str(
        r#"{"type":"message","id":"m0","role":"assistant","status":"completed","content":[]}"#,
    )
    .unwrap();
    assert_eq!(
        events(&msg_empty),
        r#"struct(ResponseOutputItem,5) | f(type)= | str("message") | f(id)= | str("m0") | f(role)= | str("assistant") | f(content)= | seq(Some(0)) | end_seq | f(status)= | str("completed") | skip(phase) | end_struct"#
    );
    let msg_mixed: ResponseOutputItem = serde_json::from_str(
        r#"{"type":"message","id":"m4","role":"assistant","status":"completed","content":[{"type":"output_text","text":"a","annotations":[]},{"type":"refusal","refusal":"no"}]}"#,
    )
    .unwrap();
    assert_eq!(
        events(&msg_mixed),
        r#"struct(ResponseOutputItem,5) | f(type)= | str("message") | f(id)= | str("m4") | f(role)= | str("assistant") | f(content)= | seq(Some(2)) | struct(ResponseContentPart,3) | f(type)= | str("output_text") | f(text)= | str("a") | f(annotations)= | seq(Some(0)) | end_seq | skip(logprobs) | end_struct | struct(ResponseContentPart,2) | f(type)= | str("refusal") | f(refusal)= | str("no") | end_struct | end_seq | f(status)= | str("completed") | skip(phase) | end_struct"#
    );

    thread_local! {
        static ZST_LOG: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    struct ZstRec<const HR: bool>;
    struct ZstStruct<const HR: bool>;
    impl<const HR: bool> ser::SerializeStruct for ZstStruct<HR> {
        type Ok = ();
        type Error = RecErr;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            k: &'static str,
            v: &T,
        ) -> Result<(), RecErr> {
            ZST_LOG.with_borrow_mut(|log| {
                log.push(format!("f({k})="));
                v.serialize(&mut RecRef(log, HR))
            })
        }
        fn skip_field(&mut self, k: &'static str) -> Result<(), RecErr> {
            ZST_LOG.with_borrow_mut(|log| log.push(format!("skip({k})")));
            Ok(())
        }
        fn end(self) -> Result<(), RecErr> {
            ZST_LOG.with_borrow_mut(|log| log.push("end_struct".into()));
            Ok(())
        }
    }
    impl<const HR: bool> Serializer for ZstRec<HR> {
        type Ok = ();
        type Error = RecErr;
        type SerializeSeq = ser::Impossible<(), RecErr>;
        type SerializeTuple = ser::Impossible<(), RecErr>;
        type SerializeTupleStruct = ser::Impossible<(), RecErr>;
        type SerializeTupleVariant = ser::Impossible<(), RecErr>;
        type SerializeMap = ser::Impossible<(), RecErr>;
        type SerializeStruct = ZstStruct<HR>;
        type SerializeStructVariant = ser::Impossible<(), RecErr>;
        fn serialize_bool(self, _: bool) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_i8(self, _: i8) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_i16(self, _: i16) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_i32(self, _: i32) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_i64(self, _: i64) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_u8(self, _: u8) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_u16(self, _: u16) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_u32(self, _: u32) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_u64(self, _: u64) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_f32(self, _: f32) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_f64(self, _: f64) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_char(self, _: char) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_str(self, _: &str) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_bytes(self, _: &[u8]) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_none(self) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_unit(self) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_unit_struct(self, _: &'static str) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_unit_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
        ) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: &T,
        ) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: &T,
        ) -> Result<(), RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_tuple_struct(
            self,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleStruct, RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_tuple_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeTupleVariant, RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn serialize_struct(self, n: &'static str, len: usize) -> Result<ZstStruct<HR>, RecErr> {
            ZST_LOG.with_borrow_mut(|log| log.push(format!("struct({n},{len})")));
            Ok(ZstStruct)
        }
        fn serialize_struct_variant(
            self,
            _: &'static str,
            _: u32,
            _: &'static str,
            _: usize,
        ) -> Result<Self::SerializeStructVariant, RecErr> {
            Err(RecErr("unexpected non-struct".into()))
        }
        fn is_human_readable(&self) -> bool {
            HR
        }
    }
    assert_eq!(size_of::<ZstRec<true>>(), 0);
    let zst_events = |r: &ResponsesResponse| -> String {
        ZST_LOG.with_borrow_mut(Vec::clear);
        r.serialize(ZstRec::<true>).unwrap();
        let hr = ZST_LOG.with_borrow(|log| log.join(" | "));
        ZST_LOG.with_borrow_mut(Vec::clear);
        r.serialize(ZstRec::<false>).unwrap();
        let bin = ZST_LOG.with_borrow(|log| log.join(" | "));
        assert_eq!(hr, bin, "zst hr vs bin Serde events diverged");
        hr
    };

    let response_cases = [
        r#"{"id":"r0","created_at":1,"status":"queued","model":"m"}"#,
        r#"{"id":"r1","created_at":1,"status":"in_progress","model":"m","tool_choice":"none"}"#,
        r#"{"id":"r2","created_at":1,"completed_at":2,"background":true,"conversation":{"id":"conv_9"},"status":"completed","error":{"code":"server_error","message":"boom"},"incomplete_details":{"reason":"max_output_tokens"},"instructions":"Be concise","max_output_tokens":512,"max_tool_calls":3,"model":"m","output":[{"type":"message","id":"m1","role":"assistant","status":"completed","phase":"final_answer","content":[{"type":"output_text","text":"one","annotations":[]}]},{"type":"message","id":"m2","role":"assistant","status":"completed","content":[{"type":"output_text","text":"a","annotations":[]},{"type":"output_text","text":"b","annotations":[]}]},{"type":"reasoning","id":"rs1","summary":[{"type":"summary_text","text":"s1"}],"encrypted_content":"enc","status":"completed"},{"type":"reasoning","id":"rs2","summary":[{"type":"summary_text","text":"x"},{"type":"summary_text","text":"y"}]},{"type":"function_call","id":"fc1","call_id":"c1","name":"lookup","namespace":"ns","arguments":"{}","output":"ok","status":"completed"}],"parallel_tool_calls":false,"previous_response_id":"r_prev","prompt_cache_key":"pk","prompt_cache_retention":"24h","reasoning":{"effort":"high","summary":"auto","mode":"m","context":"c","generate_summary":"g"},"service_tier":"default","store":false,"temperature":0.5,"text":{"format":{"type":"json_schema","name":"out","description":"d","strict":true,"schema":{"a":{"b":{"c":{"d":{"e":[1,true,null,"z"]}}}}}},"verbosity":"high"},"tool_choice":"required","tools":[{"type":"function","name":"f1","description":"desc","parameters":{"type":"object","properties":{"x":{"type":"integer"}}},"strict":true},{"type":"function","name":"f2","parameters":null}],"top_logprobs":2,"top_p":0.75,"truncation":"auto","usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15,"input_tokens_details":{"cached_tokens":3},"output_tokens_details":{"reasoning_tokens":2}},"user":"u1","safety_identifier":"sid","frequency_penalty":0.25,"presence_penalty":0.125,"metadata":{"k1":"v1","k2":42}}"#,
        r#"{"id":"r3","created_at":1,"status":"incomplete","model":"m","text":{"format":{"type":"text"}},"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"prompt_tokens_details":{"cached_tokens":2},"completion_tokens_details":{"reasoning_tokens":1}}}"#,
        r#"{"id":"r4","created_at":1,"status":"failed","model":"m","text":{"format":{"type":"json_object"}},"reasoning":{}}"#,
        r#"{"id":"r5","created_at":1,"status":"cancelled","model":"m","text":{"format":{"type":"json_schema","name":"bare","schema":{}}}}"#,
        r#"{"id":"r6","created_at":1,"status":"completed","model":"m","tool_choice":{"type":"function","name":"f1"},"tools":[{"type":"function","name":"f1","parameters":null,"defer_loading":true},{"type":"computer"}]}"#,
        r#"{"id":"r7","created_at":1,"status":"completed","model":"m","output":[{"type":"message","id":"m1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hi","annotations":[{"type":"url_citation","url":"https://e","title":"E","start_index":0,"end_index":2}]}]},{"type":"reasoning","id":"rs3","summary":[],"content":[{"type":"reasoning_text","text":"raw"}]},{"type":"computer_call_output","call_id":"c1","output":{"type":"computer_screenshot","image_url":"https://e"}}]}"#,
    ];
    for raw in response_cases {
        let resp: ResponsesResponse = serde_json::from_str(raw).unwrap();
        assert_eq!(
            events(&resp),
            zst_events(&resp),
            "staged vs zst Serde events diverged for {raw}"
        );
        let s = serde_json::to_string(&resp).unwrap();
        assert_eq!(s.as_bytes(), serde_json::to_vec(&resp).unwrap().as_slice());
        let val = serde_json::to_value(&resp).unwrap();
        assert_eq!(serde_json::from_str::<serde_json::Value>(&s).unwrap(), val);
        let mut pretty = Vec::new();
        serde_json::to_writer_pretty(&mut pretty, &resp).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&pretty).unwrap(),
            val
        );
    }
}

#[test]
fn response_input_deserialize_covers_strings_items_size_hint_cap_and_error_paths() {
    use serde::{
        de::{
            value::Error as DeValueError, DeserializeSeed, Deserializer, Error as DeError,
            SeqAccess, Visitor,
        },
        Deserialize,
    };

    let borrowed: ResponseInput =
        serde_json::from_str(r#""plain text""#).expect("borrowed string deserializes");
    assert!(matches!(borrowed, ResponseInput::Text(ref s) if s == "plain text"));

    let escaped: ResponseInput =
        serde_json::from_str(r#""line1\n\"line2\"""#).expect("escaped string deserializes");
    assert!(matches!(escaped, ResponseInput::Text(ref s) if s == "line1\n\"line2\""));

    let owned: ResponseInput =
        serde_json::from_value(json!("owned text")).expect("owned Value string deserializes");
    assert!(matches!(owned, ResponseInput::Text(ref s) if s == "owned text"));

    let empty: ResponseInput = serde_json::from_str("[]").expect("empty array deserializes");
    match empty {
        ResponseInput::Items(items) => {
            assert!(items.is_empty());
            assert_eq!(items.capacity(), 0);
        }
        ResponseInput::Text(_) => panic!("expected empty items"),
    }

    let multi: ResponseInput = serde_json::from_str(
        r#"[
            {"role":"user","content":"hi"},
            {"type":"item_reference","id":"item_1"},
            {"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},
            {"type":"function_call_output","call_id":"c1","output":"ok"}
        ]"#,
    )
    .expect("multi-item array deserializes");
    assert!(matches!(multi, ResponseInput::Items(ref items) if items.len() == 4));

    for bad in ["null", "true", "42", "-7", "1.5", "{}"] {
        let err = serde_json::from_str::<ResponseInput>(bad)
            .expect_err("non-string non-array input must fail")
            .to_string();
        assert!(
            err.contains("expected a string or an array of input items"),
            "unexpected error for {bad}: {err}"
        );
    }

    for malformed in [
        r#"[{"role":"user","content":1e400}]"#,
        r#"[{"role":"user","content":"\udc00"}]"#,
        r#"[{"role":"user","content":"ok"}, 1e400]"#,
    ] {
        assert!(
            serde_json::from_str::<ResponseInput>(malformed).is_err(),
            "malformed JSON must fail: {malformed}"
        );
    }

    #[cfg(feature = "axum")]
    {
        use axum::{
            body::{to_bytes, Body},
            extract::FromRequest,
            http::{Request, StatusCode},
        };
        use openai_protocol::validated::ValidatedJson;

        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("runtime builds");
        let req = Request::builder()
            .method("POST")
            .header("content-type", "application/json")
            .body(Body::from(
                r#"{"model":"m","input":[{"role":"user","content":"ok"},{"type":"message","role":"user","content":[{"type":"unknown_part","text":"x"}]}]}"#,
            ))
            .expect("request builds");
        let resp = rt
            .block_on(ValidatedJson::<ResponsesRequest>::from_request(req, &()))
            .err()
            .expect("invalid second item must return 400");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = rt
            .block_on(to_bytes(resp.into_body(), usize::MAX))
            .expect("body reads");
        let err_json: serde_json::Value = serde_json::from_slice(&body).expect("error JSON parses");
        assert_eq!(
            err_json["error"]["param"].as_str(),
            Some("input[1].content[0].type")
        );
    }

    struct HugeHintSeq {
        remaining: usize,
        hint: usize,
    }

    impl<'de> SeqAccess<'de> for HugeHintSeq {
        type Error = DeValueError;

        fn next_element_seed<T: DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, Self::Error> {
            if self.remaining == 0 {
                return Ok(None);
            }
            self.remaining -= 1;
            let item = json!({"role": "user", "content": "hi"});
            seed.deserialize(item).map(Some).map_err(DeError::custom)
        }

        fn size_hint(&self) -> Option<usize> {
            Some(self.hint)
        }
    }

    struct HugeHintSeqDe(HugeHintSeq);

    impl<'de> Deserializer<'de> for HugeHintSeqDe {
        type Error = DeValueError;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            visitor.visit_seq(self.0)
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map struct enum identifier ignored_any
        }
    }

    let cap_limit = 4096 / size_of::<ResponseInputOutputItem>();
    for (count, hint) in [(0, usize::MAX), (1, usize::MAX), (1, 1_000_000)] {
        let parsed = ResponseInput::deserialize(HugeHintSeqDe(HugeHintSeq {
            remaining: count,
            hint,
        }))
        .expect("huge size_hint sequence deserializes safely");
        match parsed {
            ResponseInput::Items(items) => {
                assert_eq!(items.len(), count);
                if count == 0 {
                    assert_eq!(items.capacity(), 0);
                } else {
                    assert!(
                        items.capacity() <= cap_limit,
                        "capacity {} exceeded 4096 B cap ({cap_limit} items)",
                        items.capacity()
                    );
                }
            }
            ResponseInput::Text(_) => panic!("expected items"),
        }
    }
}

#[test]
fn responses_input_item_validation_preserves_role_content_and_additional_tools_errors() {
    for role in ["user", "assistant", "system", "developer"] {
        validate_input_message_role(role).expect("valid role accepted");
    }
    for bad in ["", "USER", "tool", "root", "user "] {
        let err = validate_input_message_role(bad).unwrap_err();
        assert_eq!(err.code, "invalid_value");
        assert_eq!(
            err.message.as_deref(),
            Some(
                format!(
                    "Invalid value: '{bad}'. Supported values are: 'assistant', 'system', 'developer', and 'user'."
                )
                .as_str()
            )
        );
    }

    let bad_role_empty: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": [{"type": "message", "role": "bad", "content": ""}]
    }))
    .unwrap();
    let errs = bad_role_empty.validate().unwrap_err();
    assert_eq!(errs.field_errors()["input"][0].code, "invalid_value");

    let empty_content: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": [
            {"type": "message", "role": "user", "content": "ok"},
            {"type": "message", "role": "developer", "content": []}
        ]
    }))
    .unwrap();
    let errs = empty_content.validate().unwrap_err();
    assert_eq!(
        errs.field_errors()["input"][0].code,
        "message_content_empty"
    );
    assert_eq!(
        errs.field_errors()["input"][0].message.as_deref(),
        Some("Message content parts cannot be empty")
    );

    let typed_empty_msg: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": [
            {"type": "message", "id": "msg_1", "role": "user", "content": []}
        ]
    }))
    .unwrap();
    let errs = typed_empty_msg.validate().unwrap_err();
    assert_eq!(
        errs.field_errors()["input"][0].code,
        "message_content_empty"
    );
    assert_eq!(
        errs.field_errors()["input"][0].message.as_deref(),
        Some("Message content cannot be empty")
    );

    let ok_tool: ResponseTool = serde_json::from_value(json!({
        "type": "function",
        "name": "f",
        "parameters": {"type": "object"}
    }))
    .unwrap();
    let bad_tool: ResponseTool = serde_json::from_value(json!({
        "type": "function",
        "name": "f",
        "parameters": 123
    }))
    .unwrap();
    let msg_item: ResponseInputOutputItem =
        serde_json::from_value(json!({"type": "message", "role": "user", "content": "ok"}))
            .unwrap();

    let mut req: ResponsesRequest = serde_json::from_str(r#"{"model":"m","input":"x"}"#).unwrap();
    req.input = ResponseInput::Items(vec![
        msg_item.clone(),
        ResponseInputOutputItem::AdditionalTools {
            id: None,
            role: Some("user".to_string()),
            tools: vec![ok_tool.clone()],
        },
    ]);
    req.validate()
        .expect("valid AdditionalTools item validates");

    req.input = ResponseInput::Items(vec![
        msg_item.clone(),
        ResponseInputOutputItem::AdditionalTools {
            id: None,
            role: Some("user".to_string()),
            tools: vec![bad_tool.clone()],
        },
    ]);
    let errs = req.validate().unwrap_err();
    assert_eq!(
        errs.field_errors()["input"][0].message.as_deref(),
        Some("Invalid type for 'input[1].tools[0].parameters': expected an object, but got a number instead.")
    );

    req.input = ResponseInput::Items(vec![
        msg_item,
        ResponseInputOutputItem::AdditionalTools {
            id: None,
            role: Some("user".to_string()),
            tools: vec![ok_tool],
        },
        ResponseInputOutputItem::AdditionalTools {
            id: None,
            role: Some("user".to_string()),
            tools: vec![bad_tool],
        },
    ]);
    let errs = req.validate().unwrap_err();
    assert_eq!(
        errs.field_errors()["input"][0].message.as_deref(),
        Some("Invalid type for 'input[2].tools[0].parameters': expected an object, but got a number instead.")
    );
}

#[test]
fn responses_request_in_place_visitor_preserves_defaults_cross_loop_duplicates_and_seq_form() {
    // Minimal wire defaults (matching temperature: Some(1.0) vs Default::default() None).
    let minimal: ResponsesRequest = serde_json::from_str(r#"{"model":"m","input":"hi"}"#).unwrap();
    assert_eq!(minimal.model, "m");
    assert!(matches!(minimal.input, ResponseInput::Text(ref t) if t == "hi"));
    assert_eq!(minimal.temperature, Some(1.0));
    assert_eq!(minimal.top_k, -1);
    assert_eq!(minimal.min_p, 0.0);
    assert_eq!(minimal.repetition_penalty, 1.0);
    assert_eq!(minimal.priority, 0);
    assert_eq!(ResponsesRequest::default().temperature, None);

    // Explicit null overrides wire default temperature, and escaped hot keys parse via visit_str.
    let explicit_null: ResponsesRequest =
        serde_json::from_str(r#"{"\u006dodel":"m","\u0069nput":"hi","temperature":null}"#).unwrap();
    assert_eq!(explicit_null.temperature, None);
    let from_val: ResponsesRequest =
        serde_json::from_value(json!({"input": "hi", "model": "m", "temperature": 0.25})).unwrap();
    assert_eq!(from_val.temperature, Some(0.25));

    // Cross-loop duplicate refusals across fast visit_map -> finish_responses_request_with_optional_fields handoff.
    for (body, expected_field) in [
        (
            r#"{"model":"m","temperature":0.5,"model":"m2","input":"hi"}"#,
            "model",
        ),
        (
            r#"{"input":"a","temperature":0.5,"input":"b","model":"m"}"#,
            "input",
        ),
        (
            r#"{"temperature":0.5,"model":"m","temperature":0.6,"input":"hi"}"#,
            "temperature",
        ),
        (r#"{"model":"m","model":"m2","input":"hi"}"#, "model"),
        (r#"{"input":"a","input":"b","model":"m"}"#, "input"),
    ] {
        let err = serde_json::from_str::<ResponsesRequest>(body)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(&format!("duplicate field `{expected_field}`")),
            "{body}: got {err}"
        );
    }

    // Missing required fields both before and after optional fields, and unknown field denial.
    for (body, needle) in [
        (r#"{"model":"m"}"#, "missing field `input`"),
        (r#"{"input":"hi"}"#, "missing field `model`"),
        (
            r#"{"model":"m","temperature":0.5}"#,
            "missing field `input`",
        ),
        (
            r#"{"input":"hi","temperature":0.5}"#,
            "missing field `model`",
        ),
        (
            r#"{"model":"m","input":"hi","bogus":1}"#,
            "unknown field `bogus`",
        ),
        (
            r#"{"bogus":1,"model":"m","input":"hi"}"#,
            "unknown field `bogus`",
        ),
    ] {
        let err = serde_json::from_str::<ResponsesRequest>(body)
            .unwrap_err()
            .to_string();
        assert!(err.contains(needle), "{body}: expected {needle}, got {err}");
    }

    // Sequence form writes directly in place with default tail fields omitted.
    let seq_arr = json!([
        null, null, "hello", null, null, null, null, "m", null, null, null, null, null, null, null,
        0.5, null, null, null, null, null, null, null, null, 0, null, null, null, null, null, null,
        null, null, null
    ]);
    let from_seq: ResponsesRequest = serde_json::from_value(seq_arr).unwrap();
    assert_eq!(from_seq.model, "m");
    assert!(matches!(from_seq.input, ResponseInput::Text(ref t) if t == "hello"));
    assert_eq!(from_seq.temperature, Some(0.5));
    assert_eq!(from_seq.top_k, -1);
    assert_eq!(from_seq.repetition_penalty, 1.0);
}
