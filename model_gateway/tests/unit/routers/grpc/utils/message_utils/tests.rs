use llm_tokenizer::traits::{RendererCapabilities, ToolCallArgumentsPolicies};
use messages::{InputMessage, Role, TextBlock};

use super::*;

#[test]
fn omit_thinking_text_keeps_the_blocks_and_drops_their_text() {
    let mut content = vec![
        messages::ContentBlock::Thinking {
            thinking: "plan".to_string(),
            signature: "sig".to_string(),
        },
        messages::ContentBlock::Text {
            text: "Hello".to_string(),
            citations: None,
        },
        messages::ContentBlock::Thinking {
            thinking: "more".to_string(),
            signature: String::new(),
        },
    ];
    omit_thinking_text(&mut content);
    assert_eq!(
        serde_json::to_value(&content).unwrap(),
        json!([
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Hello"},
            {"type": "thinking", "thinking": "", "signature": ""},
        ])
    );
}

#[test]
fn test_simple_user_message() {
    let messages = vec![InputMessage {
        role: Role::User,
        content: InputContent::String("Hello".to_string()),
    }];

    let result = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0]["role"], "user");
    assert_eq!(result[0]["content"], "Hello");
}

#[test]
fn test_assistant_with_text() {
    let messages = vec![InputMessage {
        role: Role::Assistant,
        content: InputContent::Blocks(vec![InputContentBlock::Text(TextBlock {
            text: "Hi there".to_string(),
            cache_control: None,
            citations: None,
        })]),
    }];

    let result = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0]["role"], "assistant");
    assert_eq!(result[0]["content"], "Hi there");
}

#[test]
fn an_image_in_an_assistant_turn_is_refused_naming_the_block() {
    let messages: Vec<InputMessage> = serde_json::from_value(json!([{
        "role": "assistant",
        "content": [{
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "AAAA"
            }
        }]
    }]))
    .unwrap();

    let error = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::OpenAI,
        None,
        MediaPartOrder::Authored,
    )
    .unwrap_err();

    assert!(error.is_refusal(), "{error:?}");
    assert_eq!(
        error.to_string(),
        "messages.0.content.0: image blocks are supported in user messages only"
    );
}

#[test]
fn an_image_in_a_system_turn_is_refused_naming_the_block() {
    let messages: Vec<InputMessage> = serde_json::from_value(json!([{
        "role": "system",
        "content": [{
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "AAAA"
            }
        }]
    }]))
    .unwrap();

    let error = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::OpenAI,
        None,
        MediaPartOrder::Authored,
    )
    .unwrap_err();

    assert!(error.is_refusal(), "{error:?}");
    assert_eq!(
        error.to_string(),
        "messages.0.content.0: image blocks are supported in user messages only"
    );
}

#[test]
fn a_document_in_a_system_turn_is_refused_naming_the_block() {
    let content = serde_json::from_value(json!([{
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": "the notes"}
    }]))
    .unwrap();
    let error = convert_system_message(0, &content).unwrap_err();
    assert!(error.is_refusal(), "{error:?}");
    assert_eq!(
        error.to_string(),
        "messages.0.content.0: document blocks are supported in user messages only"
    );
}

#[test]
fn a_document_in_an_assistant_turn_is_refused_naming_the_block() {
    let messages: Vec<InputMessage> = serde_json::from_value(json!([{
        "role": "assistant",
        "content": [{
            "type": "document",
            "source": {
                "type": "text",
                "media_type": "text/plain",
                "data": "the notes"
            }
        }]
    }]))
    .unwrap();

    let error = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::OpenAI,
        None,
        MediaPartOrder::Authored,
    )
    .unwrap_err();

    assert!(error.is_refusal(), "{error:?}");
    assert_eq!(
        error.to_string(),
        "messages.0.content.0: document blocks are supported in user messages only"
    );
}

#[test]
fn test_assistant_with_tool_use() {
    let messages = vec![InputMessage {
        role: Role::Assistant,
        content: InputContent::Blocks(vec![
            InputContentBlock::Text(TextBlock {
                text: "Let me check.".to_string(),
                cache_control: None,
                citations: None,
            }),
            InputContentBlock::ToolUse(messages::ToolUseBlock {
                id: "tu_1".to_string(),
                name: "calculator".to_string(),
                input: json!({"expr": "2+2"}),
                cache_control: None,
            }),
        ]),
    }];

    let result = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0]["role"], "assistant");
    assert_eq!(result[0]["content"], "Let me check.");
    let tool_calls = result[0]["tool_calls"].as_array().unwrap();
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0]["function"]["name"], "calculator");
}

#[test]
fn a_tool_use_input_reaches_a_renderer_that_reads_objects_as_its_object() {
    let tool_use = |id: &str, input: Value| {
        InputContentBlock::ToolUse(messages::ToolUseBlock {
            id: id.to_string(),
            name: "lookup".to_string(),
            input,
            cache_control: None,
        })
    };
    let messages = vec![InputMessage {
        role: Role::Assistant,
        content: InputContent::Blocks(vec![
            tool_use(
                "tu_1",
                json!({"query": "rain", "days": 3, "limits": {"ratio": 0.1, "big": 1.797_693_134_862_315_7e308, "tiny": 5e-324}, "tags": ["a", "b"]}),
            ),
            tool_use("tu_2", json!("not an object")),
            tool_use("tu_3", json!({})),
        ]),
    }];
    let convert = |as_objects| {
        process_message_content_format_keyed(
            &messages,
            ChatTemplateContentFormat::String,
            None,
            MediaPartOrder::MediaFirst,
            &CallTurns::default,
            as_objects,
            &mut Vec::new(),
        )
        .unwrap()
    };
    let mut by_object = convert(true);
    let calls = by_object[0]["tool_calls"].as_array().unwrap();
    assert!(calls[0]["function"]["arguments"].is_object());
    assert!(calls[1]["function"]["arguments"].is_string());
    let mut by_text = convert(false);
    chat_utils::process_tool_call_arguments(&mut by_text, ToolCallArgumentsPolicy::StrictJson);
    chat_utils::process_tool_call_arguments(&mut by_object, ToolCallArgumentsPolicy::StrictJson);
    assert_eq!(
        serde_json::to_string(&by_object).unwrap(),
        serde_json::to_string(&by_text).unwrap()
    );
}

#[test]
fn an_assistant_turn_without_text_is_the_engines_empty_content_in_the_templates_format() {
    let messages = vec![InputMessage {
        role: Role::Assistant,
        content: InputContent::Blocks(vec![InputContentBlock::ToolUse(messages::ToolUseBlock {
            id: "tu_1".to_string(),
            name: "calc".to_string(),
            input: json!({"x": 1}),
            cache_control: None,
        })]),
    }];

    for (format, empty) in [
        (ChatTemplateContentFormat::String, json!("")),
        (ChatTemplateContentFormat::OpenAI, json!([])),
    ] {
        let result =
            process_message_content_format(&messages, format, None, MediaPartOrder::MediaFirst)
                .unwrap();
        assert_eq!(result[0]["content"], empty, "{format:?}");
        assert_eq!(
            result[0]["tool_calls"][0]["function"]["name"],
            json!("calc")
        );
    }
}

#[test]
fn a_tool_use_only_assistant_turn_renders_through_a_content_testing_template() {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(
            "{%- for message in messages -%}\
                 {%- if message.role == 'assistant' and '</think>' in message.content -%}\
                 {%- set content = message.content.split('</think>')[-1].lstrip() -%}\
                 {%- else -%}{%- set content = message.content -%}{%- endif -%}\
                 <|{{ message.role }}|>{{ content }}\
                 {%- if message.tool_calls -%}{%- for call in message.tool_calls -%}\
                 <call:{{ call.function.name }}>{%- endfor -%}{%- endif -%}\
                 <|end|>{%- endfor -%}\
                 {%- if add_generation_prompt -%}<|assistant|>{%- endif -%}"
                .to_string(),
        )
        .unwrap();
    assert_eq!(
        tokenizer.chat_template_content_format(),
        ChatTemplateContentFormat::String
    );
    let request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m", "max_tokens": 8,
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "18 celsius"}
            ]}
        ]
    }))
    .unwrap();
    let rendered = process_messages(
        &request,
        &tokenizer,
        None,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .unwrap()
    .0
    .text;
    assert_eq!(
        rendered,
        "<|user|>What is the weather in Paris?<|end|><|assistant|><call:get_weather><|end|>\
             <|tool|>18 celsius<|end|><|assistant|>"
    );
}

#[test]
fn test_user_media_order_follows_contract() {
    let messages = vec![InputMessage {
        role: Role::User,
        content: InputContent::Blocks(vec![
            InputContentBlock::Text(TextBlock {
                text: "question".to_string(),
                cache_control: None,
                citations: None,
            }),
            InputContentBlock::Image(messages::ImageBlock {
                source: messages::ImageSource::Base64 {
                    media_type: "image/png".to_string(),
                    data: "AAAA".to_string().into(),
                },
                cache_control: None,
            }),
        ]),
    }];

    for order in [MediaPartOrder::MediaFirst, MediaPartOrder::Authored] {
        let parts = process_message_content_format(
            &messages,
            ChatTemplateContentFormat::OpenAI,
            None,
            order,
        )
        .unwrap();
        let arr = parts[0]["content"].as_array().unwrap();
        assert_eq!(arr[0]["text"], "question", "{order:?}");
        assert_eq!(arr[1], json!({"type": "image"}), "{order:?}");
    }

    let mut tokens = PlaceholderTokens::default();
    tokens.insert(Modality::Image, "<image>".to_string());
    let string = |order| {
        process_message_content_format(
            &messages,
            ChatTemplateContentFormat::String,
            Some(&tokens),
            order,
        )
        .unwrap()[0]["content"]
            .clone()
    };
    assert_eq!(string(MediaPartOrder::MediaFirst), "<image>\nquestion");
    assert_eq!(string(MediaPartOrder::Authored), "question\n<image>");
}

#[test]
fn a_string_template_takes_the_gateways_image_anchor_as_a_control_and_a_typed_one_as_text() {
    let tokenizer = chat_utils::tekken_with_string_template();
    let mut tokens = PlaceholderTokens::default();
    tokens.insert(Modality::Image, "[IMG]".to_string());
    let image = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}});
    for system in [None, Some("Answer in one word.")] {
        // The turn with the tool result renders as two messages, so the image turn stands one place
        // further in the prompt than in the request.
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 1,
            "system": system,
            "messages": [
                {"role": "user", "content": "What does [IMG] mean?"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "a", "name": "look_up", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "An image."},
                    {"type": "text", "text": "Is that so?"}
                ]},
                {"role": "assistant", "content": "It is."},
                {"role": "user", "content": [{"type": "text", "text": "And this [IMG]?"}, image]}
            ]
        }))
        .unwrap();
        for (order, prompt, control) in [
            (
                MediaPartOrder::MediaFirst,
                "[INST][IMG]\nAnd this [IMG]?[/INST]",
                [3, 10],
            ),
            (
                MediaPartOrder::Authored,
                "[INST]And this [IMG]?\n[IMG][/INST]",
                [10, 4],
            ),
        ] {
            let (processed, encoding) = process_messages(
                &request,
                &tokenizer,
                None,
                Some(&tokens),
                order,
                ProviderProfile::Generic,
            )
            .unwrap();
            assert!(processed.text.ends_with(prompt), "{}", processed.text);
            let ids = chat_utils::prompt_ids(&tokenizer, &processed.text, encoding);
            assert_eq!(ids.iter().filter(|&&id| id == 10).count(), 1, "{prompt}");
            assert!(ids.windows(2).any(|pair| pair == control), "{ids:?}");
        }
    }
}

#[test]
fn blocks_without_media_render_the_same_under_either_order() {
    let messages = vec![InputMessage {
        role: Role::User,
        content: InputContent::Blocks(vec![
            InputContentBlock::Text(TextBlock {
                text: "question".to_string(),
                cache_control: None,
                citations: None,
            }),
            InputContentBlock::Document(messages::DocumentBlock {
                source: messages::DocumentSource::Text {
                    data: "the notes".to_string(),
                },
                cache_control: None,
                title: Some("notes".to_string()),
                context: None,
                citations: None,
            }),
        ]),
    }];
    for format in [
        ChatTemplateContentFormat::String,
        ChatTemplateContentFormat::OpenAI,
    ] {
        let media_first =
            process_message_content_format(&messages, format, None, MediaPartOrder::MediaFirst)
                .unwrap();
        let authored =
            process_message_content_format(&messages, format, None, MediaPartOrder::Authored)
                .unwrap();
        assert_eq!(media_first, authored, "{format:?}");
    }
}

#[test]
fn a_parts_template_renders_the_blocks_where_the_request_put_them() {
    let tokenizer = jinja(
        r"{%- for m in messages -%}<|turn|>{{ m.role }}<|body|>
{%- if m.content is string -%}{{ m.content }}{%- else -%}{%- for part in m.content -%}
{%- if part.type == 'image' -%}<|image|>{%- elif part.type == 'text' -%}{{ part.text }}{%- endif -%}
{%- endfor -%}{%- endif -%}<|end|>{%- endfor -%}
{%- if add_generation_prompt -%}<|turn|>assistant<|body|>{%- endif -%}",
    );
    assert_eq!(
        tokenizer.chat_template_content_format(),
        ChatTemplateContentFormat::OpenAI
    );
    let image = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}});
    let text = |text: &str| json!({"type": "text", "text": text});
    let render = |blocks: Vec<Value>| {
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": blocks}]
        }))
        .unwrap();
        process_messages(
            &request,
            &tokenizer,
            None,
            None,
            MediaPartOrder::MediaFirst,
            ProviderProfile::for_model(&request.model),
        )
        .unwrap()
        .0
        .text
    };
    let turn = |body: &str| format!("<|turn|>user<|body|>{body}<|end|><|turn|>assistant<|body|>");
    assert_eq!(
        render(vec![text("What is in this picture?"), image.clone()]),
        turn("What is in this picture?<|image|>")
    );
    assert_eq!(
        render(vec![image.clone(), text("What is in this picture?")]),
        turn("<|image|>What is in this picture?")
    );
    assert_eq!(
        render(vec![
            text("Figure 1: "),
            image.clone(),
            text(" Figure 2: "),
            image.clone(),
            text(" Which?")
        ]),
        turn("Figure 1: <|image|> Figure 2: <|image|> Which?")
    );
    assert_eq!(
        render(vec![
            image.clone(),
            image,
            text("Which picture is brighter?")
        ]),
        turn("<|image|><|image|>Which picture is brighter?")
    );
    assert_eq!(
        render(vec![text("No picture here.")]),
        turn("No picture here.")
    );
}

#[test]
fn test_user_with_tool_result_splits() {
    let messages = vec![InputMessage {
        role: Role::User,
        content: InputContent::Blocks(vec![InputContentBlock::ToolResult(
            messages::ToolResultBlock {
                tool_use_id: "tu_1".to_string(),
                content: Some(ToolResultContent::String("4".to_string())),
                is_error: None,
                cache_control: None,
            },
        )]),
    }];

    let result = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0]["role"], "tool");
    assert_eq!(result[0]["tool_call_id"], "tu_1");
    assert_eq!(result[0]["content"], "4");
}

#[test]
fn test_assistant_with_thinking() {
    let messages = vec![InputMessage {
        role: Role::Assistant,
        content: InputContent::Blocks(vec![
            InputContentBlock::Thinking(messages::ThinkingBlock {
                thinking: "Let me reason...".to_string(),
                signature: "sig123".to_string(),
            }),
            InputContentBlock::Text(TextBlock {
                text: "The answer is 42.".to_string(),
                cache_control: None,
                citations: None,
            }),
        ]),
    }];

    let result = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0]["role"], "assistant");
    assert_eq!(result[0]["content"], "The answer is 42.");
    assert_eq!(result[0]["reasoning_content"], "Let me reason...");

    let messages = vec![InputMessage {
        role: Role::Assistant,
        content: InputContent::Blocks(vec![
            InputContentBlock::Thinking(messages::ThinkingBlock {
                thinking: "First thought.".to_string(),
                signature: "sig1".to_string(),
            }),
            InputContentBlock::Thinking(messages::ThinkingBlock {
                thinking: "Second thought.".to_string(),
                signature: "sig2".to_string(),
            }),
            InputContentBlock::Text(TextBlock {
                text: "Combined answer.".to_string(),
                cache_control: None,
                citations: None,
            }),
        ]),
    }];

    let result = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(
        result[0]["reasoning_content"],
        "First thought.\nSecond thought."
    );
}

#[test]
fn tool_schemas_render_in_the_clients_order() {
    use llm_tokenizer::chat_template::ChatTemplateProcessor;

    // More keys than a hash map would keep in order by chance.
    let names = [
        "zeta", "alpha", "mu", "beta", "omega", "delta", "kappa", "gamma",
    ];
    let properties: serde_json::Map<String, Value> = names
        .iter()
        .map(|name| (name.to_string(), json!({"type": "string"})))
        .collect();
    let body = json!({
        "model": "m",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"name": "lookup", "input_schema": {
            "type": "object",
            "properties": properties,
            "required": ["mu", "alpha"],
            "additionalProperties": false
        }}]
    });
    let template = "{% for tool in tools %}{{ tool | tojson }}{% endfor %}";
    let processor = ChatTemplateProcessor::new(template.to_string()).unwrap();
    let render = || {
        let request: CreateMessageRequest = serde_json::from_value(body.clone()).unwrap();
        let tools: Vec<Value> = request
            .chat_tools()
            .iter()
            .map(|tool| serde_json::to_value(tool).unwrap())
            .collect();
        let params = ChatTemplateParams {
            tools: Some(&tools),
            ..Default::default()
        };
        processor.apply_chat_template(&[], params).unwrap()
    };

    let prompt = render();
    assert_eq!(prompt, render());
    let tool: Value = serde_json::from_str(&prompt).unwrap();
    let parameters = tool["function"]["parameters"].as_object().unwrap();
    let keys: Vec<&str> = parameters["properties"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(keys, names);
    let keys: Vec<&str> = parameters.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        ["type", "properties", "required", "additionalProperties"]
    );
}

#[test]
fn test_tool_result_images_join_user_content_in_block_order() {
    let messages = vec![InputMessage {
        role: Role::User,
        content: InputContent::Blocks(vec![
            InputContentBlock::ToolResult(messages::ToolResultBlock {
                tool_use_id: "tu_1".to_string(),
                content: Some(ToolResultContent::Blocks(vec![
                    messages::ToolResultContentBlock::Text(TextBlock {
                        text: "screenshot taken".to_string(),
                        cache_control: None,
                        citations: None,
                    }),
                    messages::ToolResultContentBlock::Image(messages::ImageBlock {
                        source: messages::ImageSource::Base64 {
                            media_type: "image/png".to_string(),
                            data: "AAAA".to_string().into(),
                        },
                        cache_control: None,
                    }),
                ])),
                is_error: None,
                cache_control: None,
            }),
            InputContentBlock::Text(TextBlock {
                text: "what do you see".to_string(),
                cache_control: None,
                citations: None,
            }),
        ]),
    }];

    let result = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::OpenAI,
        None,
        MediaPartOrder::Authored,
    )
    .unwrap();

    assert_eq!(
        result,
        [
            json!({"role": "user", "content": [{"type": "image"}]}),
            json!({"role": "tool", "tool_call_id": "tu_1", "content": "screenshot taken"}),
            json!({"role": "user", "content": [{"type": "text", "text": "what do you see"}]}),
        ]
    );
}

#[test]
fn text_behind_tool_results_renders_behind_them() {
    let messages: Vec<InputMessage> = serde_json::from_value(json!([{
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "18 celsius"},
            {"type": "tool_result", "tool_use_id": "tu_2", "content": "21 celsius"},
            {"type": "text", "text": "Which city is warmer?"}
        ]
    }]))
    .unwrap();
    let result = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(
        result,
        [
            json!({"role": "tool", "tool_call_id": "tu_1", "content": "18 celsius"}),
            json!({"role": "tool", "tool_call_id": "tu_2", "content": "21 celsius"}),
            json!({"role": "user", "content": "Which city is warmer?"}),
        ]
    );
}

#[test]
fn text_ahead_of_tool_results_stays_ahead_of_them() {
    let messages: Vec<InputMessage> = serde_json::from_value(json!([{
        "role": "user",
        "content": [
            {"type": "text", "text": "Here are the readings."},
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "18 celsius"},
            {"type": "tool_result", "tool_use_id": "tu_2", "content": "21 celsius"}
        ]
    }]))
    .unwrap();
    let result = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(
        result,
        [
            json!({"role": "user", "content": "Here are the readings."}),
            json!({"role": "tool", "tool_call_id": "tu_1", "content": "18 celsius"}),
            json!({"role": "tool", "tool_call_id": "tu_2", "content": "21 celsius"}),
        ]
    );
}

#[test]
fn test_tool_result_image_blocks_skips_text_only_results() {
    let text_only = messages::ToolResultBlock {
        tool_use_id: "tu_1".to_string(),
        content: Some(ToolResultContent::String("4".to_string())),
        is_error: None,
        cache_control: None,
    };
    assert_eq!(tool_result_image_blocks(&text_only).count(), 0);

    let empty = messages::ToolResultBlock {
        tool_use_id: "tu_2".to_string(),
        content: None,
        is_error: None,
        cache_control: None,
    };
    assert_eq!(tool_result_image_blocks(&empty).count(), 0);
}

fn document(
    source: messages::DocumentSource,
    title: Option<&str>,
    context: Option<&str>,
) -> Vec<InputMessage> {
    vec![InputMessage {
        role: Role::User,
        content: InputContent::Blocks(vec![
            InputContentBlock::Document(messages::DocumentBlock {
                source,
                cache_control: None,
                title: title.map(str::to_owned),
                context: context.map(str::to_owned),
                citations: Some(messages::CitationsConfig {
                    enabled: Some(true),
                }),
            }),
            InputContentBlock::Text(TextBlock {
                text: "What is the powerhouse of the cell?".to_string(),
                cache_control: None,
                citations: None,
            }),
        ]),
    }]
}

#[test]
fn text_document_renders_as_prompt_text_in_authored_order() {
    let messages = document(
        messages::DocumentSource::Text {
            data: "The mitochondria is the powerhouse of the cell.".to_string(),
        },
        Some("Biology notes"),
        Some("From a textbook"),
    );
    let expected = "<document>\n<source>Biology notes</source>\n<document_context>From a textbook</document_context>\n<document_content>\nThe mitochondria is the powerhouse of the cell.\n</document_content>\n</document>";

    let parts = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::OpenAI,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    let arr = parts[0]["content"].as_array().unwrap();
    assert_eq!(arr[0], json!({"type": "text", "text": expected}));
    assert_eq!(arr[1]["text"], "What is the powerhouse of the cell?");

    let flat = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(
        flat[0]["content"],
        json!(format!("{expected}\nWhat is the powerhouse of the cell?"))
    );
}

#[test]
fn a_content_document_given_as_a_string_renders_its_text() {
    let messages = document(
        messages::DocumentSource::Content {
            content: messages::DocumentContent::String("The whole text.".to_string()),
        },
        None,
        None,
    );
    let parts = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::OpenAI,
        None,
        MediaPartOrder::Authored,
    )
    .unwrap();
    assert_eq!(
        parts[0]["content"][0]["text"],
        "<document>\n<document_content>\nThe whole text.\n</document_content>\n</document>"
    );
}

#[test]
fn content_document_joins_its_text_blocks() {
    let text = |t: &str| {
        InputContentBlock::Text(TextBlock {
            text: t.to_string(),
            cache_control: None,
            citations: None,
        })
    };
    let messages = document(
        messages::DocumentSource::Content {
            content: messages::DocumentContent::Blocks(vec![
                text("First paragraph."),
                text("Second paragraph."),
            ]),
        },
        None,
        None,
    );
    let parts = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::OpenAI,
        None,
        MediaPartOrder::Authored,
    )
    .unwrap();
    assert_eq!(
        parts[0]["content"][0]["text"],
        "<document>\n<document_content>\nFirst paragraph.\nSecond paragraph.\n</document_content>\n</document>"
    );

    let messages = document(
        messages::DocumentSource::Content {
            content: messages::DocumentContent::Blocks(vec![InputContentBlock::Image(
                messages::ImageBlock {
                    source: messages::ImageSource::Base64 {
                        media_type: "image/png".to_string(),
                        data: "AAAA".to_string().into(),
                    },
                    cache_control: None,
                },
            )]),
        },
        None,
        None,
    );
    let err = process_message_content_format(
        &messages,
        ChatTemplateContentFormat::OpenAI,
        None,
        MediaPartOrder::Authored,
    )
    .unwrap_err();
    assert!(err.is_refusal(), "{err:?}");
    let err = err.to_string();
    assert!(
        err.starts_with(
            "messages.0.content.0: a document content source may hold text blocks only"
        ),
        "{err}"
    );
}

#[test]
fn pdf_and_url_documents_are_refused_naming_the_block() {
    for (source, needle) in [
        (
            messages::DocumentSource::Base64 {
                media_type: "application/pdf".to_string(),
                data: "JVBERi0=".to_string(),
            },
            "messages.0.content.0: document source type 'base64' (application/pdf) is not supported",
        ),
        (
            messages::DocumentSource::Url {
                url: "https://example.com/paper.pdf".to_string(),
            },
            "messages.0.content.0: document source type 'url' is not supported",
        ),
    ] {
        let err = process_message_content_format(
            &document(source, None, None),
            ChatTemplateContentFormat::OpenAI,
            None,
            MediaPartOrder::Authored,
        )
        .unwrap_err();
        assert!(err.is_refusal(), "{err:?}");
        assert!(err.to_string().starts_with(needle), "{err}");
    }
}

#[test]
fn a_file_image_or_document_is_refused_naming_the_block() {
    let file_image = || messages::ImageBlock {
        source: messages::ImageSource::File {
            file_id: "file_1".to_string(),
        },
        cache_control: None,
    };
    let user = |blocks: Vec<InputContentBlock>| {
        vec![InputMessage {
            role: Role::User,
            content: InputContent::Blocks(blocks),
        }]
    };
    let text = InputContentBlock::Text(TextBlock {
        text: "Describe it.".to_string(),
        cache_control: None,
        citations: None,
    });
    let cases = [
        (
            user(vec![text, InputContentBlock::Image(file_image())]),
            "messages.0.content.1: image source type 'file' is not supported",
        ),
        (
            user(vec![InputContentBlock::ToolResult(
                messages::ToolResultBlock {
                    tool_use_id: "toolu_1".to_string(),
                    content: Some(ToolResultContent::Blocks(vec![
                        messages::ToolResultContentBlock::Image(file_image()),
                    ])),
                    is_error: None,
                    cache_control: None,
                },
            )]),
            "messages.0.content.0: image source type 'file' is not supported",
        ),
        (
            document(
                messages::DocumentSource::File {
                    file_id: "file_2".to_string(),
                },
                None,
                None,
            ),
            "messages.0.content.0: document source type 'file' is not supported",
        ),
    ];
    for (messages, needle) in cases {
        let err = process_message_content_format(
            &messages,
            ChatTemplateContentFormat::OpenAI,
            None,
            MediaPartOrder::Authored,
        )
        .unwrap_err();
        assert!(err.is_refusal(), "{err:?}");
        assert!(err.to_string().starts_with(needle), "{err}");
    }
}

#[tokio::test]
async fn count_input_tokens_reports_the_rendered_prompt_length() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(
        llm_tokenizer::mock::MockTokenizer::new().with_deferred_chat_ids(vec![7, 8, 9, 10, 11]),
    );
    let request: CountMessageTokensRequest = serde_json::from_value(json!({
        "model": "m",
        "system": "You are terse.",
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "tools": [{
            "name": "get_weather",
            "description": "Weather for a city",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
        }],
        "tool_choice": {"type": "tool", "name": "get_weather"},
        "messages": [{"role": "user", "content": "Weather in Paris?"}]
    }))
    .unwrap();
    let chat_tools = request.chat_tools();
    let tools = template_tools(&chat_tools, request.tool_choice.as_ref());
    assert_eq!(tools.len(), 1, "a forced tool renders alone");

    let counted = count_input_tokens(
        MessagesPrompt::from(&request),
        tokenizer,
        &tools,
        None,
        MediaPartOrder::MediaFirst,
        &CallTurns::default,
        &|| false,
    )
    .await
    .unwrap();
    assert_eq!(counted, 5);
}

#[test]
fn tool_choice_none_renders_the_tools_as_auto_does() {
    let request = |tool_choice: Value| -> CountMessageTokensRequest {
        serde_json::from_value(json!({
            "model": "m",
            "tools": [{
                "name": "get_weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "tool_choice": tool_choice,
            "messages": [{"role": "user", "content": "Weather in Paris?"}]
        }))
        .unwrap()
    };
    let none = request(json!({"type": "none"}));
    let none_tools = none.chat_tools();
    let under_none = template_tools(&none_tools, none.tool_choice.as_ref());
    assert!(
        matches!(under_none, Cow::Borrowed(_)),
        "none narrows nothing: the tools are the request's own"
    );
    assert_eq!(under_none.len(), 1, "the tool stays declared under none");
    let auto = request(json!({"type": "auto"}));
    let auto_tools = auto.chat_tools();
    assert_eq!(
        template_tools(&auto_tools, auto.tool_choice.as_ref()).len(),
        1
    );
}

#[test]
fn a_deepseek_prompt_lists_no_tool_under_none() {
    let request = |model: &str, tool_choice: Value| -> CountMessageTokensRequest {
        serde_json::from_value(json!({
            "model": model,
            "tools": [{
                "name": "get_weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "tool_choice": tool_choice,
            "messages": [{"role": "user", "content": "Weather in Paris?"}]
        }))
        .unwrap()
    };
    let listed = |request: &CountMessageTokensRequest| -> (usize, usize) {
        let chat_tools = request.chat_tools();
        let narrowed = template_tools(&chat_tools, request.tool_choice.as_ref());
        let provider = ProviderProfile::for_model(&request.model);
        let choice = request.tool_choice.as_ref().map(ChatToolChoice::from);
        let listed = listed_tools(&narrowed, choice.as_ref(), provider).len();
        (narrowed.len(), listed)
    };

    for model in ["deepseek-v4-pro", "deepseek-v4.1-flash"] {
        assert_eq!(
            listed(&request(model, json!({"type": "none"}))),
            (1, 0),
            "{model}: the prompt lists no tool, the constraint keeps it"
        );
        assert_eq!(listed(&request(model, json!({"type": "auto"}))), (1, 1));
    }
    for model in ["deepseek-ai/DeepSeek-V3.2", "m"] {
        assert_eq!(
            listed(&request(model, json!({"type": "none"}))),
            (1, 1),
            "{model}"
        );
    }
}

#[test]
fn the_messages_path_tells_the_template_the_tool_choice() {
    let tok = llm_tokenizer::MockTokenizer::new().with_json_chat_template();
    let rendered = |tool_choice: Option<Value>| -> Value {
        let mut body = json!({
            "model": "m",
            "max_tokens": 16,
            "tools": [{
                "name": "get_weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
            }],
            "messages": [{"role": "user", "content": "Weather in Paris?"}]
        });
        if let Some(tool_choice) = tool_choice {
            body["tool_choice"] = tool_choice;
        }
        let request: CreateMessageRequest = serde_json::from_value(body).unwrap();
        let chat_tools = request.chat_tools();
        let tools = template_tools(&chat_tools, request.tool_choice.as_ref());
        let tools_for_template = if tools.is_empty() {
            None
        } else {
            Some(&*tools)
        };
        let (processed, _) =
            process_messages_with_encoding(&request, &tok, tools_for_template).unwrap();
        serde_json::from_str(&processed.text).unwrap()
    };
    let any = rendered(Some(json!({"type": "any"})));
    assert_eq!(any["template_kwargs"]["tool_choice"], json!("required"));
    assert_eq!(any["tools"].as_array().map(Vec::len), Some(1));
    let named = rendered(Some(json!({"type": "tool", "name": "get_weather"})));
    assert_eq!(
        named["template_kwargs"]["tool_choice"],
        json!({"type": "function", "function": {"name": "get_weather"}})
    );
    let none = rendered(Some(json!({"type": "none"})));
    assert_eq!(none["template_kwargs"]["tool_choice"], json!("none"));
    assert_eq!(
        none["tools"].as_array().map(Vec::len),
        Some(1),
        "the tool stays declared under none, the template told the choice: {none}"
    );
    let unset = rendered(None);
    assert!(
        unset.get("template_kwargs").is_none(),
        "no choice, no kwargs: {unset}"
    );
}

fn k3_stand_in_dir() -> tempfile::TempDir {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let model: String = (0u32..256)
        .map(|b| format!("{} {b}\n", STANDARD.encode([b as u8])))
        .collect();
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("tiktoken.model"), model).expect("tiktoken.model");
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"added_tokens_decoder": {
                "300": {"content": "<|open|>", "special": false},
                "301": {"content": "<|close|>", "special": false},
                "302": {"content": "<|sep|>", "special": false},
                "303": {"content": "<|end_of_msg|>", "special": true}
            }}"#,
    )
    .expect("tokenizer_config.json");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["KimiK3ForConditionalGeneration"]}"#,
    )
    .expect("config.json");
    dir
}

#[test]
fn k3_declares_the_tool_and_forbids_the_call_on_the_messages_path() {
    let dir = k3_stand_in_dir();
    let tok = llm_tokenizer::create_tokenizer(dir.path().to_str().expect("utf-8 path"))
        .expect("tokenizer");
    let request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 64,
        "tools": [{
            "name": "get_weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
        }],
        "tool_choice": {"type": "none"},
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}]
    }))
    .expect("the request");
    let chat_tools = request.chat_tools();
    let tools = template_tools(&chat_tools, request.tool_choice.as_ref());
    let (processed, _) = process_messages(
        &request,
        tok.as_ref(),
        Some(&*tools),
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .expect("render");
    let text = &processed.text;
    let declaration = text
        .find("Here are the available tools, described in JSONSchema.")
        .unwrap_or_else(|| panic!("no tool declaration in {text:?}"));
    assert!(text.contains(r#""name":"get_weather""#), "{text:?}");
    let user = text
        .find("What is the weather in Paris?")
        .unwrap_or_else(|| panic!("no user turn in {text:?}"));
    let forbids = text
        .find("You MUST NOT call any tools in the next message.")
        .unwrap_or_else(|| panic!("no tool_choice=none message in {text:?}"));
    assert!(
        declaration < user && user < forbids,
        "declaration at {declaration}, user turn at {user}, instruction at {forbids}"
    );
}

#[test]
fn an_image_block_with_no_placeholder_is_refused_not_dropped() {
    let messages: Vec<InputMessage> = serde_json::from_value(json!([{
        "role": "user",
        "content": [
            {"type": "text", "text": "question"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
        ]
    }]))
    .unwrap();
    let render = |placeholders: Option<&PlaceholderTokens>| {
        process_message_content_format(
            &messages,
            ChatTemplateContentFormat::String,
            placeholders,
            MediaPartOrder::MediaFirst,
        )
    };

    let refused = render(Some(&PlaceholderTokens::worker_only())).unwrap_err();
    assert!(refused.is_refusal(), "{refused:?}");
    assert_eq!(
        refused.to_string(),
        "missing image placeholder for string-format chat template"
    );
    assert_eq!(render(None).unwrap()[0]["content"], "question");
}

#[tokio::test]
async fn count_input_tokens_counts_the_image_placeholder_the_template_writes() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(
        llm_tokenizer::mock::MockTokenizer::new()
            .with_content_format(ChatTemplateContentFormat::String),
    );
    let request: CountMessageTokensRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Hello world"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
        ]}]
    }))
    .unwrap();
    let mut placeholders = PlaceholderTokens::default();
    placeholders.insert(Modality::Image, "token".to_string());

    let without = count_input_tokens(
        MessagesPrompt::from(&request),
        Arc::clone(&tokenizer),
        &[],
        None,
        MediaPartOrder::MediaFirst,
        &CallTurns::default,
        &|| false,
    )
    .await
    .unwrap();
    let with = count_input_tokens(
        MessagesPrompt::from(&request),
        tokenizer,
        &[],
        Some(&placeholders),
        MediaPartOrder::MediaFirst,
        &CallTurns::default,
        &|| false,
    )
    .await
    .unwrap();
    assert_eq!(without, 2, "the text alone: Hello, world");
    assert_eq!(with, 3, "the placeholder counts once");
}

#[tokio::test]
async fn count_input_tokens_tells_an_encode_failure_from_a_render_failure() {
    struct EncodeFails(llm_tokenizer::mock::MockTokenizer);
    impl llm_tokenizer::traits::Encoder for EncodeFails {
        fn encode(&self, _: &str, _: bool) -> anyhow::Result<llm_tokenizer::traits::Encoding> {
            Err(anyhow::anyhow!("the tokenizer files are unreadable"))
        }
        fn encode_batch(
            &self,
            _: &[&str],
            _: bool,
        ) -> anyhow::Result<Vec<llm_tokenizer::traits::Encoding>> {
            Err(anyhow::anyhow!("the tokenizer files are unreadable"))
        }
    }
    impl llm_tokenizer::traits::Decoder for EncodeFails {
        fn decode(&self, ids: &[u32], s: bool) -> anyhow::Result<String> {
            self.0.decode(ids, s)
        }
    }
    impl Tokenizer for EncodeFails {
        fn vocab_size(&self) -> usize {
            self.0.vocab_size()
        }
        fn get_special_tokens(&self) -> &llm_tokenizer::traits::SpecialTokens {
            self.0.get_special_tokens()
        }
        fn token_to_id(&self, t: &str) -> Option<u32> {
            self.0.token_to_id(t)
        }
        fn id_to_token(&self, id: u32) -> Option<String> {
            self.0.id_to_token(id)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
        fn apply_chat_template(
            &self,
            messages: &[Value],
            params: ChatTemplateParams,
        ) -> anyhow::Result<String> {
            self.0.apply_chat_template(messages, params)
        }
    }
    let request: CountMessageTokensRequest = serde_json::from_value(json!({
        "model": "m", "messages": [{"role": "user", "content": "Hello world"}]
    }))
    .unwrap();

    let failure = count_input_tokens(
        MessagesPrompt::from(&request),
        Arc::new(EncodeFails(llm_tokenizer::mock::MockTokenizer::new())),
        &[],
        None,
        MediaPartOrder::MediaFirst,
        &CallTurns::default,
        &|| false,
    )
    .await
    .unwrap_err();
    assert!(matches!(failure, CountError::Encode(_)), "{failure:?}");
}

fn ending_with(assistant: Value) -> CreateMessageRequest {
    serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "Hello"}, assistant]
    }))
    .unwrap()
}

fn render(request: &CreateMessageRequest, tokenizer: &dyn Tokenizer) -> String {
    process_messages(
        request,
        tokenizer,
        None,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .unwrap()
    .0
    .text
}

#[test]
fn trailing_assistant_text_is_continued_inside_its_turn() {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(
            r"
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}{{- '<|turn|>assistant<|to|>user<|body|>' + m.content + '<|end|>' -}}
{%- else -%}{{- '<|turn|>' + m.role + '<|body|>' + m.content + '<|end|>' -}}{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|turn|>assistant' -}}{%- endif -%}"
                .to_string(),
        )
        .unwrap();
    let request = ending_with(json!({"role": "assistant", "content": [
        {"type": "text", "text": "Sure"}
    ]}));
    assert_eq!(
        render(&request, &tokenizer),
        "<|turn|>user<|body|>Hello<|end|><|turn|>assistant<|to|>user<|body|>Sure"
    );
}

#[test]
fn trailing_assistant_text_follows_the_generation_prompt_elsewhere() {
    let tokenizer = llm_tokenizer::MockTokenizer::new();
    let request = ending_with(json!({"role": "assistant", "content": "Sure"}));
    assert_eq!(render(&request, &tokenizer), "user: Hello\nassistant: Sure");
}

#[test]
fn trailing_tool_use_still_opens_a_new_turn() {
    let tokenizer = llm_tokenizer::MockTokenizer::new();
    let request = ending_with(json!({"role": "assistant", "content": [
        {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}
    ]}));
    assert_eq!(
        render(&request, &tokenizer),
        "user: Hello\nassistant: \nassistant: "
    );
}

fn coding_agent_request() -> CreateMessageRequest {
    serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 2048,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "system": "You are a coding assistant.",
        "messages": [
            {"role": "user", "content": "Fix the failing test."},
            {"role": "system", "content": "# Environment\nworking directory: /work"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Run the suite first.", "signature": "sig"},
                {"type": "tool_use", "id": "toolu_01", "name": "Bash",
                 "input": {"command": "pytest -q"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01", "content": "1 failed, 14 passed"}
            ]},
            {"role": "system", "content": [
                {"type": "text", "text": "<total_tokens>14994851 tokens left</total_tokens>",
                 "cache_control": {"type": "ephemeral"}}
            ]}
        ]
    }))
    .expect("the request")
}

#[test]
fn system_messages_after_the_first_are_user_turns_for_a_leading_system_only_renderer() {
    let request = coding_agent_request();
    let in_place = llm_tokenizer::MockTokenizer::new();
    assert_eq!(
        render(&request, &in_place),
        "system: You are a coding assistant.\n\
             user: Fix the failing test.\n\
             system: # Environment\nworking directory: /work\n\
             assistant: \n\
             tool: 1 failed, 14 passed\n\
             system: <total_tokens>14994851 tokens left</total_tokens>\n\
             assistant: "
    );
    let leading_system_only =
        llm_tokenizer::MockTokenizer::new().with_renderer_capabilities(RendererCapabilities {
            leading_system_only: true,
            ..RendererCapabilities::default()
        });
    assert_eq!(
        render(&request, &leading_system_only),
        "system: You are a coding assistant.\n\
             user: Fix the failing test.\n\
             user: # Environment\nworking directory: /work\n\
             assistant: \n\
             tool: 1 failed, 14 passed\n\
             user: <total_tokens>14994851 tokens left</total_tokens>\n\
             assistant: "
    );
}

#[test]
fn a_leading_system_message_stays_the_system_prompt_for_every_renderer() {
    let request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 8,
        "messages": [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Note"}
        ]
    }))
    .expect("the request");
    let leading_system_only =
        llm_tokenizer::MockTokenizer::new().with_renderer_capabilities(RendererCapabilities {
            leading_system_only: true,
            ..RendererCapabilities::default()
        });
    assert_eq!(
        render(&request, &leading_system_only),
        "system: Be terse.\nuser: Hi\nuser: Note\nassistant: "
    );
}

#[test]
fn a_top_level_system_and_a_leading_system_message_are_both_the_system_prompt() {
    let request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 8,
        "system": "Be terse.",
        "messages": [
            {"role": "system", "content": "# Environment"},
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Note"}
        ]
    }))
    .expect("the request");
    let leading_system_only =
        llm_tokenizer::MockTokenizer::new().with_renderer_capabilities(RendererCapabilities {
            leading_system_only: true,
            ..RendererCapabilities::default()
        });
    assert_eq!(
        render(&request, &leading_system_only),
        "system: Be terse.\nsystem: # Environment\nuser: Hi\nuser: Note\nassistant: "
    );
    assert_eq!(
        render(&request, &llm_tokenizer::MockTokenizer::new()),
        "system: Be terse.\nsystem: # Environment\nuser: Hi\nsystem: Note\nassistant: "
    );
}

fn deepseek_v4_stand_in_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null, "decoder": null,
                "model": {"type": "BPE", "vocab": {"hello": 0}, "merges": []}}"#,
    )
    .expect("tokenizer.json");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4"}"#,
    )
    .expect("config.json");
    dir
}

#[test]
fn the_deepseek_v4_renderer_gets_the_coding_agents_notes_as_user_turns() {
    let dir = deepseek_v4_stand_in_dir();
    let tok = llm_tokenizer::create_tokenizer(dir.path().to_str().expect("utf-8 path"))
        .expect("tokenizer");
    assert!(tok.renderer_capabilities().leading_system_only);
    let text = render(&coding_agent_request(), tok.as_ref());
    assert!(
        text.ends_with(
            "<tool_result>1 failed, 14 passed</tool_result>\n\n\
                 <total_tokens>14994851 tokens left</total_tokens><｜Assistant｜><think>"
        ),
        "{text:?}"
    );
    assert!(
        text.contains(
            "<｜User｜>Fix the failing test.\n\n# Environment\nworking directory: /work<｜Assistant｜>"
        ),
        "{text:?}"
    );
}

#[test]
fn the_deepseek_v32_renderer_takes_text_behind_a_tool_result() {
    let dir = deepseek_v4_stand_in_dir();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["DeepseekV32ForCausalLM"]}"#,
    )
    .expect("config.json");
    let tok = llm_tokenizer::create_tokenizer(dir.path().to_str().expect("utf-8 path"))
        .expect("tokenizer");
    let request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m", "max_tokens": 8,
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "18 celsius"},
                {"type": "text", "text": "And in Lyon?"}
            ]}
        ]
    }))
    .unwrap();
    let text = render(&request, tok.as_ref());
    let result = text.find("18 celsius").expect("the tool result");
    let question = text.find("And in Lyon?").expect("the text");
    assert!(result < question, "{text:?}");
}

const REASONING_TEXT_CALLS: &str = r"
{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\n' -}}
{%- if m.role == 'assistant' -%}
{%- if m.reasoning_content -%}{{- '<think>' + m.reasoning_content + '</think>' -}}{%- endif -%}
{{- m.content or '' -}}
{%- for tc in m.tool_calls or [] -%}{{- '<tool_call>' + tc.function.name + '</tool_call>' -}}{%- endfor -%}
{%- else -%}{{- m.content -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

fn jinja(template: &str) -> llm_tokenizer::TiktokenTokenizer {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer.set_chat_template(template.to_string()).unwrap();
    tokenizer
}

#[test]
fn qwen4_messages_preserves_explicit_between_tools_and_disabled_toggles() {
    use crate::routers::grpc::utils::messages_reasoning_starts_in_prefill;
    let tokenizer = jinja(chat_utils::QWEN4_TEMPLATE);
    for (body, expected) in [
        (
            json!({
                "model": "qwen4", "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "output_config": {"effort": "minimal"}
            }),
            Some("effort=low:<think>"),
        ),
        (
            json!({
                "model": "qwen4", "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "output_config": {"effort": "none"}
            }),
            Some("effort=off:<think></think>"),
        ),
        (
            json!({
                "model": "qwen4", "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "output_config": {"effort": "medium"}
            }),
            Some("effort=high:<think>"),
        ),
        (
            json!({
                "model": "qwen4", "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled", "budget_tokens": 1024},
                "output_config": {"effort": "max"}
            }),
            Some("effort=xhigh:<think>"),
        ),
        (
            json!({
                "model": "qwen4", "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "between_tools"},
                "output_config": {"effort": "high"}
            }),
            None,
        ),
        (
            json!({
                "model": "qwen4", "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled"},
                "output_config": {"effort": "high"}
            }),
            None,
        ),
    ] {
        let req: CreateMessageRequest = serde_json::from_value(body).unwrap();
        let res = process_messages(
            &req,
            &tokenizer,
            None,
            None,
            MediaPartOrder::MediaFirst,
            ProviderProfile::Generic,
        );
        match expected {
            Some(want) => {
                assert_eq!(res.unwrap().0.text, want);
                assert_eq!(
                    messages_reasoning_starts_in_prefill(&req, true, false, &tokenizer),
                    !want.ends_with("</think>"),
                    "{want}"
                );
            }
            None => assert!(res.is_err(), "{res:?}"),
        }
    }
}

#[test]
fn several_tool_uses_reach_a_template_that_refuses_them_as_one_message_a_call() {
    let tokenizer = jinja(chat_utils::ONE_CALL_TEMPLATE);
    let mut media = PlaceholderTokens::default();
    media.insert(Modality::Image, "<image>".to_string());
    let image = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}});
    let render =
        |tok: &llm_tokenizer::TiktokenTokenizer, messages: Value, tools: Option<&[ChatTool]>| {
            let request: CreateMessageRequest = serde_json::from_value(json!({
                "model": "m",
                "max_tokens": 1,
                "messages": messages,
            }))
            .unwrap();
            process_messages(
                &request,
                tok,
                tools,
                Some(&media),
                MediaPartOrder::MediaFirst,
                ProviderProfile::Generic,
            )
            .map(|(processed, _)| processed.text)
        };
    let two_calls = json!({"role": "assistant", "content": [
        {"type": "tool_use", "id": "a", "name": "f", "input": {}},
        {"type": "tool_use", "id": "b", "name": "g", "input": {}}
    ]});
    assert_eq!(
        render(
            &tokenizer,
            json!([
                {"role": "user", "content": "hi"},
                two_calls,
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "of f"},
                    {"type": "tool_result", "tool_use_id": "b", "content": "of g"}
                ]}
            ]),
            None,
        )
        .unwrap(),
        "<user>hi<call>f<tool>of f<call>g<tool>of g"
    );
    // An image in a result behind a multi-call turn puts a user message ahead of its tools, so the
    // turn stays whole (400) instead of detaching results from their calls.
    let refusal = render(
        &tokenizer,
        json!([
            {"role": "user", "content": "hi"},
            two_calls,
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "b", "content": [image, {"type": "text", "text": "of g"}]},
                {"type": "tool_result", "tool_use_id": "a", "content": "of f"}
            ]}
        ]),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(refusal.contains("single tool-calls at once"), "{refusal}");
    // Splitting follows the request's own declared tools (absent, empty, or nonempty).
    let tools_only = jinja(
        "{% for m in messages %}{% if m.tool_calls %}\
         {% if tools and m.tool_calls | length != 1 %}{{ raise_exception('single tool-calls at once') }}{% endif %}\
         <call>{% for c in m.tool_calls %}{{ c.function.name }}{% endfor %}\
         {% else %}<{{ m.role }}>{{ m.content }}{% endif %}{% endfor %}",
    );
    let declared: Vec<ChatTool> = serde_json::from_value(json!([
        {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    ]))
    .unwrap();
    let history = json!([
        {"role": "user", "content": "hi"},
        two_calls,
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "b", "content": "of g"},
            {"type": "tool_result", "tool_use_id": "a", "content": "of f"}
        ]}
    ]);
    assert_eq!(
        render(&tools_only, history.clone(), None).unwrap(),
        "<user>hi<call>fg<tool>of g<tool>of f"
    );
    assert_eq!(
        render(&tools_only, history.clone(), Some(&[])).unwrap(),
        "<user>hi<call>fg<tool>of g<tool>of f"
    );
    assert_eq!(
        render(&tools_only, history, Some(&declared)).unwrap(),
        "<user>hi<call>f<tool>of f<call>g<tool>of g"
    );
    // An intervening assistant message detaches the turn's results as well, so it stays whole.
    let detached = render(
        &tokenizer,
        json!([
            {"role": "user", "content": "hi"},
            two_calls,
            {"role": "assistant", "content": "Let me check that."},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "b", "content": [image, {"type": "text", "text": "of g"}]},
                {"type": "tool_result", "tool_use_id": "a", "content": "of f"}
            ]}
        ]),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(detached.contains("single tool-calls at once"), "{detached}");
    // Consecutive assistant messages whose earlier call's result sits inside the multi-call run
    // keep the turn whole (400) instead of moving the earlier result behind the turn's last call.
    let earlier_in_run = render(
        &tokenizer,
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "x", "name": "e", "input": {}}]},
            two_calls,
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "x", "content": "of e"},
                {"type": "tool_result", "tool_use_id": "a", "content": "of f"},
                {"type": "tool_result", "tool_use_id": "b", "content": "of g"}
            ]}
        ]),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        earlier_in_run.contains("single tool-calls at once"),
        "{earlier_in_run}"
    );
    // An image in an earlier single-call result does not block a later text-only multi-call turn.
    assert_eq!(
        render(
            &tokenizer,
            json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "x", "name": "e", "input": {}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "x", "content": [image]}
                ]},
                two_calls,
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "b", "content": "of g"},
                    {"type": "tool_result", "tool_use_id": "a", "content": "of f"}
                ]}
            ]),
            None,
        )
        .unwrap(),
        "<user>hi<call>e<user><image><tool><call>f<tool>of f<call>g<tool>of g"
    );
}

#[test]
fn trailing_text_with_tool_use_is_a_closed_turn() {
    let request = ending_with(json!({"role": "assistant", "content": [
        {"type": "text", "text": "Sure"},
        {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}
    ]}));
    assert_eq!(
        render(&request, &jinja(REASONING_TEXT_CALLS)),
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n\
             Sure<tool_call>f</tool_call><|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn trailing_thinking_and_text_is_continued_with_its_reasoning() {
    let request = ending_with(json!({"role": "assistant", "content": [
        {"type": "thinking", "thinking": "plan", "signature": "s"},
        {"type": "text", "text": "Sure"}
    ]}));
    assert_eq!(
        render(&request, &jinja(REASONING_TEXT_CALLS)),
        "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>plan</think>Sure"
    );
}

#[test]
fn mixed_trailing_assistant_keeps_its_fields_elsewhere() {
    let tokenizer = llm_tokenizer::MockTokenizer::new().with_json_chat_template();
    let thinking = json!({"type": "thinking", "thinking": "plan", "signature": "s"});
    let text = json!({"type": "text", "text": "Sure"});
    let tool_use = json!({"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}});
    let cases = [
        (
            json!([thinking, text]),
            json!({"role": "assistant", "content": "Sure", "reasoning_content": "plan"}),
        ),
        (
            json!([text, tool_use]),
            json!({"role": "assistant", "content": "Sure", "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "f", "arguments": {}}}
            ]}),
        ),
    ];
    for (content, kept) in cases {
        let request = ending_with(json!({"role": "assistant", "content": content}));
        let rendered = render(&request, &tokenizer);
        let rendered: Value = serde_json::from_str(&rendered)
            .unwrap_or_else(|_| panic!("text appended after the prompt: {rendered}"));
        assert_eq!(rendered["add_generation_prompt"], json!(true));
        assert_eq!(rendered["messages"][1], kept);
    }
}

#[test]
fn output_config_effort_is_rendered_as_the_reasoning_effort() {
    let request = |output_config: Value| -> CreateMessageRequest {
        serde_json::from_value(json!({
            "model": "m", "max_tokens": 8, "output_config": output_config,
            "messages": [{"role": "user", "content": "Hello"}]
        }))
        .unwrap()
    };
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(
            "{%- for m in messages -%}{{ m.role }}: {{ m.content }} {% endfor -%}\
                 effort={{ reasoning_effort | default('unset') }}"
                .to_string(),
        )
        .unwrap();
    let rendered = |output_config| {
        let request = request(output_config);
        process_messages(
            &request,
            &tokenizer,
            None,
            None,
            MediaPartOrder::MediaFirst,
            ProviderProfile::for_model(&request.model),
        )
        .unwrap()
        .0
        .text
    };
    assert_eq!(
        rendered(json!({"effort": "high"})),
        "user: Hello effort=high"
    );
    assert_eq!(rendered(json!({"effort": 64})), "user: Hello effort=64");
    assert_eq!(
        rendered(json!({"effort": null})),
        "user: Hello effort=unset"
    );
    assert_eq!(rendered(json!({})), "user: Hello effort=unset");
}

#[test]
fn output_config_effort_arms_the_reasoning_parser_as_rendered() {
    use crate::routers::grpc::utils::{
        chat_reasoning_starts_in_rendered_prefill, messages_reasoning_starts_in_prefill,
    };
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(
            "{# think_begin_token #}{%- for m in messages -%}{{ m.role }}: {{ m.content }}\n{% endfor -%}\
                 {%- if reasoning_effort is defined and reasoning_effort == 'no_think' -%}assistant: <think></think>\
                 {%- else -%}assistant: <think>{%- endif -%}"
                .to_string(),
        )
        .unwrap();
    for (effort, prompt_end, armed) in [
        (json!("no_think"), "<think></think>", false),
        (json!("high"), "<think>", true),
        (Value::Null, "<think>", true),
    ] {
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m", "max_tokens": 8, "output_config": {"effort": effort},
            "messages": [{"role": "user", "content": "Hello"}]
        }))
        .unwrap();
        let rendered = process_messages(
            &request,
            &tokenizer,
            None,
            None,
            MediaPartOrder::MediaFirst,
            ProviderProfile::for_model(&request.model),
        )
        .unwrap()
        .0
        .text;
        assert_eq!(rendered, format!("user: Hello\nassistant: {prompt_end}"));
        assert_eq!(
            messages_reasoning_starts_in_prefill(&request, true, false, &tokenizer),
            armed,
            "{effort}"
        );
        let chat: openai_protocol::chat::ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m", "reasoning_effort": effort,
            "messages": [{"role": "user", "content": "Hello"}]
        }))
        .unwrap();
        assert_eq!(
            chat_reasoning_starts_in_rendered_prefill(&chat, true, false, &tokenizer),
            armed,
            "chat {effort}"
        );
    }

    tokenizer
        .set_chat_template(
            "{%- for m in messages -%}{{ m.role }}: {{ m.content }} {% endfor -%}\
                 thinking={{ enable_thinking | default('unset') }}"
                .to_string(),
        )
        .unwrap();
    let rendered = |effort: &str| {
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "m", "max_tokens": 8, "output_config": {"effort": effort},
            "messages": [{"role": "user", "content": "Hello"}]
        }))
        .unwrap();
        process_messages(
            &request,
            &tokenizer,
            None,
            None,
            MediaPartOrder::MediaFirst,
            ProviderProfile::for_model(&request.model),
        )
        .unwrap()
        .0
        .text
    };
    assert_eq!(rendered("none"), "user: Hello thinking=False");
    assert_eq!(rendered("high"), "user: Hello thinking=unset");
}

#[test]
fn a_server_tool_block_is_refused_naming_the_block() {
    let convert = |messages: &[InputMessage]| {
        let err = process_message_content_format(
            messages,
            ChatTemplateContentFormat::String,
            None,
            MediaPartOrder::MediaFirst,
        )
        .unwrap_err();
        assert!(err.is_refusal(), "{err:?}");
        err.to_string()
    };
    let assistant: Vec<InputMessage> = serde_json::from_value(json!([
        {"role": "user", "content": "run it"},
        {"role": "assistant", "content": [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "bash_code_execution", "input": {"command": "ls"}},
            {"type": "bash_code_execution_tool_result", "tool_use_id": "srvtoolu_1",
             "content": {"type": "bash_code_execution_result", "stdout": "ok", "stderr": "", "return_code": 0, "content": []}},
            {"type": "text", "text": "done"}
        ]}
    ]))
    .unwrap();
    let err = convert(&assistant);
    assert!(
        err.starts_with(
            "messages.1.content.1: block type 'bash_code_execution_tool_result' is not supported on an engine route"
        ),
        "{err}"
    );
    let user: Vec<InputMessage> = serde_json::from_value(json!([
        {"role": "user", "content": [
            {"type": "text", "text": "run it"},
            {"type": "container_upload", "file_id": "file_1"}
        ]}
    ]))
    .unwrap();
    let err = convert(&user);
    assert!(
        err.starts_with(
            "messages.0.content.1: block type 'container_upload' is not supported on an engine route"
        ),
        "{err}"
    );
    let system: Vec<InputMessage> = serde_json::from_value(json!([
        {"role": "user", "content": "run it"},
        {"role": "system", "content": [
            {"type": "text", "text": "the environment:"},
            {"type": "container_upload", "file_id": "file_1"}
        ]}
    ]))
    .unwrap();
    let err = convert(&system);
    assert!(
        err.starts_with(
            "messages.1.content.1: block type 'container_upload' is not supported on an engine route"
        ),
        "{err}"
    );
}

#[test]
fn a_replayed_mcp_exchange_is_refused_naming_the_block() {
    let convert = |messages: &[InputMessage]| {
        let err = process_message_content_format(
            messages,
            ChatTemplateContentFormat::String,
            None,
            MediaPartOrder::MediaFirst,
        )
        .unwrap_err();
        assert!(err.is_refusal(), "{err:?}");
        err.to_string()
    };
    let assistant: Vec<InputMessage> = serde_json::from_value(json!([
        {"role": "user", "content": "look it up"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Looking."},
            {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "lookup", "server_name": "s", "input": {"q": "x"}},
            {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": [{"type": "text", "text": "42"}]},
            {"type": "text", "text": "it is 42"}
        ]}
    ]))
    .unwrap();
    let err = convert(&assistant);
    assert!(
        err.starts_with(
            "messages.1.content.1: block type 'mcp_tool_use' is not supported on an engine route"
        ),
        "{err}"
    );
    let user: Vec<InputMessage> = serde_json::from_value(json!([
        {"role": "user", "content": [
            {"type": "text", "text": "the result:"},
            {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": [{"type": "text", "text": "42"}]}
        ]}
    ]))
    .unwrap();
    let err = convert(&user);
    assert!(
        err.starts_with(
            "messages.0.content.1: block type 'mcp_tool_result' is not supported on an engine route"
        ),
        "{err}"
    );
}

/// No tool_use anywhere: pairing cannot disguise the missing role check
/// as an unanswered call. Text keeps the turn nonempty so structural
/// validation cannot mask the misplaced result.
fn assistant_tool_result_request() -> Value {
    json!({
        "model":"sample-deployment", "max_tokens":32,
        "messages":[
            {"role":"user", "content":"Check the result."},
            {"role":"assistant", "content":[
                {"type":"text", "text":"Checking."},
                {"type":"tool_result", "tool_use_id":"toolu_example", "content":"retained result"}
            ]},
            {"role":"user", "content":"Continue."}
        ]
    })
}

fn messages_http_request(body: Value) -> http::Request<axum::body::Body> {
    http::Request::builder()
        .method("POST")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap()
}

async fn assert_misplaced_tool_result_refusal(error: PromptError) {
    use crate::middleware::messages_errors::into_messages_envelope;

    assert!(error.is_refusal(), "{error:?}");
    assert_eq!(
        error.to_string(),
        "messages.1.content.1: tool_result blocks are supported in user messages only"
    );
    // The stage/count error mapping and Messages middleware used by the
    // HTTP endpoints must produce an input error rather than a 500.
    let response = into_messages_envelope(error.answer(), "req-role-regression".to_string()).await;
    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("messages.1.content.1"));
}

#[tokio::test]
async fn assistant_tool_result_is_refused_by_create_after_http_extraction() {
    use axum::extract::FromRequest;
    use openai_protocol::validated::ValidatedJson;
    let ValidatedJson(request) = ValidatedJson::<CreateMessageRequest>::from_request(
        messages_http_request(assistant_tool_result_request()),
        &(),
    )
    .await
    .unwrap();
    messages::validate_with_betas(&request, messages::MessagesBetas::default()).unwrap();
    let tokenizer = llm_tokenizer::mock::MockTokenizer::new();
    let Err(error) = process_messages(
        &request,
        &tokenizer,
        None,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::Generic,
    ) else {
        panic!("an assistant tool_result must not disappear from the prompt");
    };
    assert_misplaced_tool_result_refusal(error).await;
}

#[tokio::test]
async fn assistant_tool_result_is_refused_by_count_after_http_extraction() {
    use axum::extract::FromRequest;
    use openai_protocol::validated::ValidatedJson;
    let ValidatedJson(request) = ValidatedJson::<CountMessageTokensRequest>::from_request(
        messages_http_request(assistant_tool_result_request()),
        &(),
    )
    .await
    .unwrap();
    let tokenizer = llm_tokenizer::mock::MockTokenizer::new().with_deferred_chat_ids(vec![7, 8, 9]);
    let error = count_input_tokens(
        MessagesPrompt::from(&request),
        Arc::new(tokenizer),
        &[],
        None,
        MediaPartOrder::MediaFirst,
        &CallTurns::default,
        &|| false,
    )
    .await
    .unwrap_err();
    let CountError::Render(error) = error else {
        panic!("expected the request's render refusal, got {error:?}");
    };
    assert_misplaced_tool_result_refusal(error).await;
}

#[test]
fn a_user_tool_result_and_its_assistant_call_keep_their_text_and_id() {
    use validator::Validate;
    let body = json!({
        "model":"sample-deployment", "max_tokens":32,
        "tools":[{"name":"lookup", "input_schema":{"type":"object", "properties":{}}}],
        "messages":[
            {"role":"user", "content":"Check the result."},
            {"role":"assistant", "content":[
                {"type":"text", "text":"Checking."},
                {"type":"tool_use", "id":"toolu_example", "name":"lookup", "input":{}}
            ]},
            {"role":"user", "content":[
                {"type":"tool_result", "tool_use_id":"toolu_example", "content":"retained result"},
                {"type":"text", "text":"Continue."}
            ]}
        ]
    });
    let create: CreateMessageRequest = serde_json::from_value(body.clone()).unwrap();
    let count: CountMessageTokensRequest = serde_json::from_value(body).unwrap();
    create.validate().unwrap();
    count.validate().unwrap();
    messages::validate_with_betas(&create, messages::MessagesBetas::default()).unwrap();
    for content_format in [
        ChatTemplateContentFormat::String,
        ChatTemplateContentFormat::OpenAI,
    ] {
        let converted = process_message_content_format(
            &create.messages,
            content_format,
            None,
            MediaPartOrder::Authored,
        )
        .unwrap();
        assert_eq!(converted.len(), 4);
        assert_eq!(converted[1]["content"], "Checking.");
        assert_eq!(
            converted[1]["tool_calls"][0],
            json!({
                "id":"toolu_example", "type":"function",
                "function":{"name":"lookup", "arguments":"{}"}
            })
        );
        assert_eq!(
            converted[2],
            json!({
                "role":"tool", "tool_call_id":"toolu_example", "content":"retained result"
            })
        );
    }
}

#[tokio::test]
async fn system_tool_result_is_refused_by_create_after_http_extraction() {
    use axum::extract::FromRequest;
    use openai_protocol::validated::ValidatedJson;
    let mut body = assistant_tool_result_request();
    body["messages"][1]["role"] = json!("system");
    let ValidatedJson(request) =
        ValidatedJson::<CreateMessageRequest>::from_request(messages_http_request(body), &())
            .await
            .unwrap();
    messages::validate_with_betas(&request, messages::MessagesBetas::default()).unwrap();
    let tokenizer = llm_tokenizer::mock::MockTokenizer::new();
    let Err(error) = process_messages(
        &request,
        &tokenizer,
        None,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::Generic,
    ) else {
        panic!("a system tool_result must not disappear from the prompt");
    };
    assert_misplaced_tool_result_refusal(error).await;
}

#[tokio::test]
async fn system_tool_result_is_refused_by_count_after_http_extraction() {
    use axum::extract::FromRequest;
    use openai_protocol::validated::ValidatedJson;
    let mut body = assistant_tool_result_request();
    body["messages"][1]["role"] = json!("system");
    let ValidatedJson(request) =
        ValidatedJson::<CountMessageTokensRequest>::from_request(messages_http_request(body), &())
            .await
            .unwrap();
    let tokenizer = llm_tokenizer::mock::MockTokenizer::new().with_deferred_chat_ids(vec![7, 8, 9]);
    let error = count_input_tokens(
        MessagesPrompt::from(&request),
        Arc::new(tokenizer),
        &[],
        None,
        MediaPartOrder::MediaFirst,
        &CallTurns::default,
        &|| false,
    )
    .await
    .unwrap_err();
    let CountError::Render(error) = error else {
        panic!("expected the request's render refusal, got {error:?}");
    };
    assert_misplaced_tool_result_refusal(error).await;
}

#[test]
fn messages_api_stays_on_strict_json_for_glm_checkpoints() {
    let fixture_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../crates/tokenizer/tests/fixtures/glm53");
    let template = std::fs::read_to_string(fixture_dir.join("chat_template.jinja")).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}).to_string(),
    )
    .unwrap();
    let load = |templates: Value| {
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            json!({"chat_template": templates}).to_string(),
        )
        .unwrap();
        llm_tokenizer::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap()
    };
    let tok = load(json!(template));
    assert_eq!(
        tok.renderer_capabilities().tool_call_arguments_policies,
        ToolCallArgumentsPolicies::uniform(ToolCallArgumentsPolicy::GlmObjectFallback)
    );
    let mixed = load(json!([
        {"name": "default", "template": template},
        {"name": "tool_use", "template": "{% for m in messages %}{% for c in m.tool_calls or [] %}{{ 'args=' + c.function.arguments }}{% endfor %}{% endfor %}"},
    ]));
    assert!(mixed.renderer_capabilities().raw_tool_call_arguments);

    for input in [json!("not-json"), json!([1, 2])] {
        let request: CreateMessageRequest = serde_json::from_value(json!({
            "model": "arbitrary-alias",
            "max_tokens": 8,
            "messages": [
                {"role": "user", "content": "Check weather"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "weather_lookup", "input": input}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "sunny"}
                ]}
            ]
        }))
        .unwrap();
        for tokenizer in [&tok, &mixed] {
            let rendered = render(&request, tokenizer);
            assert!(
                rendered.contains("<tool_call>weather_lookup</tool_call>"),
                "messages path should render non-object input as empty object, got:\n{rendered}"
            );
            assert!(
                !rendered.contains("<arg_key>arguments</arg_key>"),
                "unexpected argument wrapper on the Messages path, got {rendered}"
            );
        }
    }
}

fn v41_messages_stub(
    encoder: Option<&str>,
) -> (
    tempfile::TempDir,
    llm_tokenizer::huggingface::HuggingFaceTokenizer,
) {
    let dir = tempfile::TempDir::new().unwrap();
    if let Some(source) = encoder {
        std::fs::create_dir(dir.path().join("encoding")).unwrap();
        std::fs::write(dir.path().join("encoding").join("encoding.py"), source).unwrap();
    }
    let vocabulary: serde_json::Map<String, Value> = (b' '..=b'~')
        .enumerate()
        .map(|(id, byte)| (char::from(byte).to_string(), json!(id)))
        .collect();
    let definition = json!({
        "version":"1.0", "added_tokens":[], "normalizer":null,
        "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
        "model":{"type":"BPE", "vocab":vocabulary, "merges":[]}
    });
    let path = dir.path().join("tokenizer.json");
    std::fs::write(&path, definition.to_string()).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41"}"#,
    )
    .unwrap();
    let tokenizer =
        llm_tokenizer::huggingface::HuggingFaceTokenizer::from_file(path.to_str().unwrap())
            .unwrap();
    (dir, tokenizer)
}

fn thinking_messages_request(controls: Value) -> CreateMessageRequest {
    use validator::Validate;
    let mut body = json!({
        "model":"sample-deployment", "max_tokens":2048,
        "messages":[{"role":"user","content":"hello"}]
    });
    body.as_object_mut()
        .unwrap()
        .extend(controls.as_object().unwrap().clone());
    let request: CreateMessageRequest = serde_json::from_value(body).unwrap();
    request.validate().unwrap();
    messages::validate_with_betas(&request, messages::MessagesBetas::default()).unwrap();
    request
}

async fn render_and_count_thinking_messages(
    request: &CreateMessageRequest,
    tokenizer: Arc<dyn Tokenizer>,
) -> ProcessedMessages {
    let (mut created, create_encoding) = process_messages(
        request,
        tokenizer.as_ref(),
        None,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .unwrap();
    let count: CountMessageTokensRequest =
        serde_json::from_value(serde_json::to_value(request).unwrap()).unwrap();
    let calls = || reading::call_turns_of_model(&request.model);
    let descriptions = || reading::needs_tool_descriptions_of_model(&request.model);
    let (mut counted, count_encoding, _) = process_messages_prompt(
        MessagesPrompt::from(&count),
        tokenizer.as_ref(),
        None,
        None,
        MediaPartOrder::MediaFirst,
        &calls,
        &descriptions,
    )
    .unwrap();
    assert_eq!(created.text, counted.text);
    let created_ids = chat_utils::encode_prompt_blocking(
        Arc::clone(&tokenizer),
        &mut created.text,
        create_encoding,
    )
    .await
    .unwrap();
    let counted_ids = chat_utils::encode_prompt_blocking(
        Arc::clone(&tokenizer),
        &mut counted.text,
        count_encoding,
    )
    .await
    .unwrap();
    assert!(!created_ids.token_ids().is_empty());
    assert_eq!(created_ids.token_ids(), counted_ids.token_ids());
    let total = count_input_tokens(
        MessagesPrompt::from(&count),
        tokenizer,
        &[],
        None,
        MediaPartOrder::MediaFirst,
        &calls,
        &descriptions,
    )
    .await
    .unwrap();
    assert_eq!(total as usize, created_ids.token_ids().len());
    created
}

async fn assert_messages_v41_explicit_thinking(
    thinking: Value,
    effort: &str,
    enabled: bool,
    cached: bool,
) {
    use crate::routers::grpc::utils::messages_reasoning_starts_in_prefill;
    let (_dir, tokenizer) = v41_messages_stub(None);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    let tokenizer: Arc<dyn Tokenizer> = if cached {
        Arc::new(llm_tokenizer::CachedTokenizer::new(
            tokenizer,
            llm_tokenizer::CacheConfig::default(),
        ))
    } else {
        tokenizer
    };
    let request = thinking_messages_request(json!({
        "thinking":thinking, "output_config":{"effort":effort}
    }));
    let rendered = render_and_count_thinking_messages(&request, Arc::clone(&tokenizer)).await;
    assert!(
        rendered.text.ends_with(if enabled {
            "<｜Assistant｜><think>"
        } else {
            "<｜Assistant｜></think>"
        }),
        "{thinking} + {effort}: {:?}",
        rendered.text
    );
    assert_eq!(
        messages_reasoning_starts_in_prefill(
            &request,
            rendered.generation_prompt,
            rendered.continued_final_message,
            tokenizer.as_ref(),
        ),
        enabled,
        "{thinking} + {effort}"
    );
}

#[tokio::test]
async fn messages_disabled_overrides_v41_high_effort() {
    assert_messages_v41_explicit_thinking(json!({"type":"disabled"}), "high", false, false).await;
}

#[tokio::test]
async fn messages_enabled_overrides_v41_none_effort() {
    assert_messages_v41_explicit_thinking(
        json!({"type":"enabled","budget_tokens":1024}),
        "none",
        true,
        false,
    )
    .await;
}

#[tokio::test]
async fn messages_cached_v41_preserves_explicit_thinking_priority() {
    assert_messages_v41_explicit_thinking(json!({"type":"disabled"}), "high", false, true).await;
    assert_messages_v41_explicit_thinking(
        json!({"type":"enabled","budget_tokens":1024}),
        "none",
        true,
        true,
    )
    .await;
}

#[tokio::test]
async fn messages_v41_defaults_effort_only_and_continuation_keep_their_modes() {
    use crate::routers::grpc::utils::messages_reasoning_starts_in_prefill;
    let (_dir, tokenizer) = v41_messages_stub(None);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    for (controls, enabled) in [
        (json!({}), true),
        (json!({"output_config":{"effort":"high"}}), true),
        (json!({"output_config":{"effort":"none"}}), false),
        (json!({"thinking":{"type":"disabled"}}), false),
        (
            json!({"thinking":{"type":"enabled","budget_tokens":1024}}),
            true,
        ),
    ] {
        let mut request = thinking_messages_request(controls);
        let rendered = render_and_count_thinking_messages(&request, Arc::clone(&tokenizer)).await;
        assert_eq!(rendered.text.ends_with("<｜Assistant｜><think>"), enabled);
        assert_eq!(
            messages_reasoning_starts_in_prefill(
                &request,
                rendered.generation_prompt,
                rendered.continued_final_message,
                tokenizer.as_ref(),
            ),
            enabled
        );
        request.messages.push(
            serde_json::from_value(json!({
                "role":"assistant", "content":"partial answer"
            }))
            .unwrap(),
        );
        let continued = render_and_count_thinking_messages(&request, Arc::clone(&tokenizer)).await;
        assert!(continued.continued_final_message);
        assert!(continued.text.ends_with("partial answer"));
        assert!(!messages_reasoning_starts_in_prefill(
            &request,
            continued.generation_prompt,
            continued.continued_final_message,
            tokenizer.as_ref(),
        ));
    }
}

#[tokio::test]
async fn messages_v41_explicit_thinking_outranks_effort_on_every_release() {
    use crate::routers::grpc::utils::{
        messages_reasoning_starts_in_prefill, messages_user_thinking_for,
    };
    let original =
        r#"REASONING_EFFORT_MAPPINGS = {"low": 25, "high": 50, "xhigh": 75, "max": 100}"#;
    let disabled = json!({"type":"disabled"});
    let enabled = json!({"type":"enabled","budget_tokens":1024});
    let cases = [
        (
            json!({"thinking":disabled,"output_config":{"effort":"high"}}),
            false,
        ),
        (
            json!({"thinking":enabled,"output_config":{"effort":"none"}}),
            true,
        ),
        (json!({"output_config":{"effort":"high"}}), true),
        (json!({"output_config":{"effort":"none"}}), false),
        (json!({"thinking":disabled}), false),
        (json!({"thinking":enabled}), true),
        (json!({}), true),
    ];
    for (encoder, high_budget) in [(Some(original), 50), (None, 75)] {
        let (_dir, tokenizer) = v41_messages_stub(encoder);
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
        for model in [
            "deepseek-ai/DeepSeek-V4.1-Flash",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        ] {
            for (controls, thinks) in &cases {
                let mut body = controls.clone();
                body["model"] = json!(model);
                let request = thinking_messages_request(body);
                let rendered =
                    render_and_count_thinking_messages(&request, Arc::clone(&tokenizer)).await;
                let opening = if *thinks { "<think>" } else { "</think>" };
                assert!(
                    rendered
                        .text
                        .ends_with(&format!("<｜Assistant｜>{opening}")),
                    "{model} {controls}: {:?}",
                    rendered.text
                );
                assert_eq!(
                    rendered
                        .text
                        .contains(&format!("Reasoning Effort: {high_budget} ")),
                    *thinks,
                    "{model} {controls}: {:?}",
                    rendered.text
                );
                assert_eq!(
                    messages_reasoning_starts_in_prefill(
                        &request,
                        rendered.generation_prompt,
                        rendered.continued_final_message,
                        tokenizer.as_ref(),
                    ),
                    *thinks,
                    "{model} {controls}"
                );
                assert_eq!(
                    messages_user_thinking_for(
                        &request,
                        ProviderProfile::for_model(model),
                        tokenizer.as_ref(),
                    ) == Some(false),
                    !*thinks,
                    "{model} {controls}"
                );
            }
        }
    }
}

/// A final assistant turn left closed (no text to continue) ends the V4.1
/// prompt after its end token: no `<think>` is open, whatever the mode.
#[tokio::test]
async fn messages_v41_closed_final_assistant_turn_does_not_arm() {
    use crate::routers::grpc::utils::messages_reasoning_starts_in_prefill;
    let (_dir, tokenizer) = v41_messages_stub(None);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    let enabled = json!({"type":"enabled","budget_tokens":1024});
    for controls in [
        json!({"thinking":enabled,"output_config":{"effort":"none"}}),
        json!({"thinking":enabled}),
        json!({}),
    ] {
        let mut request = thinking_messages_request(controls.clone());
        request
            .messages
            .push(serde_json::from_value(json!({"role":"assistant", "content":[]})).unwrap());
        let rendered = render_and_count_thinking_messages(&request, Arc::clone(&tokenizer)).await;
        assert!(
            rendered
                .text
                .ends_with("<think></think><｜end▁of▁sentence｜>"),
            "{controls}: {:?}",
            rendered.text
        );
        assert!(!rendered.continued_final_message);
        assert!(!rendered.generation_prompt, "{controls}");
        assert!(
            !messages_reasoning_starts_in_prefill(
                &request,
                rendered.generation_prompt,
                rendered.continued_final_message,
                tokenizer.as_ref(),
            ),
            "{controls}"
        );
    }
}

#[test]
fn messages_thinking_repair_keeps_chat_v41_native_effort_precedence() {
    let (_dir, tokenizer) = v41_messages_stub(None);
    for (thinking, effort, enabled) in [("disabled", "high", true), ("enabled", "none", false)] {
        let request = serde_json::from_value(json!({
            "model":"sample-deployment", "messages":[{"role":"user","content":"hello"}],
            "thinking":{"type":thinking}, "reasoning_effort":effort
        }))
        .unwrap();
        let rendered = chat_utils::process_chat_messages(&request, &tokenizer, None).unwrap();
        assert_eq!(rendered.text.ends_with("<｜Assistant｜><think>"), enabled);
    }
}

#[test]
fn messages_thinking_repair_keeps_other_native_renderers_unchanged() {
    use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
    let dir = tempfile::TempDir::new().unwrap();
    let vocabulary: String = (0..=255u8)
        .map(|byte| format!("{} {byte}\n", BASE64.encode([byte])))
        .collect();
    std::fs::write(dir.path().join("tiktoken.model"), vocabulary).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["KimiK3ForConditionalGeneration"]}"#,
    )
    .unwrap();
    let tokenizer = llm_tokenizer::TiktokenTokenizer::from_dir(dir.path()).unwrap();
    let request = thinking_messages_request(json!({
        "thinking":{"type":"enabled","budget_tokens":1024},
        "output_config":{"effort":"none"}
    }));
    let rendered = process_messages(
        &request,
        &tokenizer,
        None,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::Generic,
    )
    .unwrap()
    .0;
    assert!(
        rendered.text.ends_with("<|open|>response<|sep|>"),
        "{:?}",
        rendered.text
    );
}
