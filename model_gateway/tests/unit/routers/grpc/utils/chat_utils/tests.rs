use std::{future::Future, sync::mpsc};

use llm_tokenizer::{
    chat_template::{ChatTemplateContentFormat, ThinkingKeyName},
    traits::{RendererCapabilities, ToolCallArgumentsPolicies},
};
use openai_protocol::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent},
    common::{
        AudioUrl, ContentPart, ImageUrl, InputAudio, JsonSchemaFormat, ResponseFormat,
        ToolChoiceValue, VideoUrl,
    },
    profile::ProviderProfile,
};
use serde_json::json;

use super::*;
use crate::observability::logging::test_support::{every_line, TestSubscriber};

/// The door as these tests ask it: under the profile the request's own model name selects.
fn validate_chat_template_content_parts(
    request: &ChatCompletionRequest,
    media: MediaListing,
) -> Result<(), String> {
    let provider = ProviderProfile::for_model(&request.model);
    super::validate_chat_template_content_parts(request, provider, media)
}

/// The error frame is `data: {"error":{"message":..,"type":..}}` with
/// the message escaped as JSON, whatever it carries.
#[tokio::test]
async fn an_sse_error_frame_carries_the_escaped_message_and_its_type() {
    let (tx, mut rx) = sse::sse_channel();
    send_error_sse(&tx, "a \"quoted\"\nline \u{1F600}", "stream_error").await;
    send_error_sse(&tx, format!("built {}", 42), "internal_error").await;
    drop(tx);
    let mut frames = Vec::new();
    while let Some(Ok(bytes)) = rx.recv().await {
        frames.push(String::from_utf8(bytes.to_vec()).unwrap());
    }
    assert_eq!(
        frames,
        [
            "data: {\"error\":{\"message\":\"a \\\"quoted\\\"\\nline \u{1F600}\",\
                 \"type\":\"stream_error\"}}\n\n",
            "data: {\"error\":{\"message\":\"built 42\",\"type\":\"internal_error\"}}\n\n",
        ]
    );
}

fn placeholders(entries: &[(Modality, &str)]) -> PlaceholderTokens {
    let mut tokens = PlaceholderTokens::default();
    for (modality, token) in entries {
        tokens.insert(*modality, (*token).to_string());
    }
    tokens
}

#[test]
fn unknown_chat_content_parts_are_rejected_in_every_role() {
    for role in ["system", "user", "assistant", "tool", "developer"] {
        let message: ChatMessage = serde_json::from_value(json!({
            "role": role,
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "vendor_media", "payload": {"id": "media_1"}}
            ]
        }))
        .unwrap();
        let error = validate_chat_content_parts(&[message]).unwrap_err();
        assert!(error.contains("vendor_media"), "{role}: {error}");
        assert!(error.contains("gRPC"), "{role}: {error}");
    }
}

#[test]
fn process_chat_messages_rejects_unknown_content_parts() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe this attachment"},
            {"type": "vendor_media", "payload": "media_1"}
        ]}]
    }))
    .unwrap();
    let tokenizer = llm_tokenizer::MockTokenizer::new();
    let error = process_chat_messages(&request, &tokenizer, None).unwrap_err();
    assert!(error.contains("vendor_media"));
}

/// A refusal part is the assistant's: on any other role it is refused before
/// the engine wire, as the unknown parts are, so no pipeline drops it.
#[test]
fn a_refusal_part_outside_an_assistant_turn_is_refused() {
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "user", "content": [{"type": "refusal", "refusal": "I cannot."}]}
    ]))
    .unwrap();
    let error = validate_chat_content_parts(&messages).unwrap_err();
    assert!(error.contains("refusal"), "{error}");
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "refusal", "refusal": "I cannot."}]}
    ]))
    .unwrap();
    assert!(validate_chat_content_parts(&messages).is_ok());
}

/// An image part in a system message is accepted, as a user message's is,
/// and reaches the request's media plan, where the road lists its media as
/// the prompt holds them: the model's template decides whether the prompt
/// has a place for it.
#[test]
fn an_image_part_in_a_system_message_is_accepted_and_reaches_the_media_plan() {
    use crate::routers::grpc::multimodal::media_plan_chat;
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "system", "content": [
                {"type": "text", "text": "You see the attached image."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}}
            ]},
            {"role": "user", "content": "Describe it."}
        ]
    }))
    .unwrap();
    assert_eq!(
        validate_chat_template_content_parts(&request, MediaListing::AsRendered),
        Ok(())
    );
    assert_eq!(
        media_plan_chat(&request.messages, &request.other).count(Modality::Image),
        1
    );
}

/// A media part in an assistant message is refused at the door on every
/// road, in the door's own sentence: the plan lists no media of an assistant
/// message, so the part would reach no prompt, and a request is not served
/// with a part left out. The sentence names the roles the road takes media
/// in.
#[test]
fn a_media_part_in_an_assistant_message_is_refused_on_every_road() {
    for part in [
        json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}}),
        json!({"type": "audio_url", "audio_url": {"url": "https://example.com/audio.wav"}}),
        json!({"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}),
        json!({"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}),
    ] {
        let kind = part["type"].as_str().unwrap().to_owned();
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "describe"},
                {"role": "assistant", "content": [{"type": "text", "text": "it shows"}, part]},
                {"role": "user", "content": "go on"}
            ]
        }))
        .unwrap();
        for (media, roles) in [
            (
                MediaListing::AsRendered,
                "user, tool, system, developer and root",
            ),
            (MediaListing::RequestOrder, "user and tool"),
        ] {
            assert_eq!(
                validate_chat_template_content_parts(&request, media),
                Err(format!(
                    "Unsupported chat content part type {kind:?} in an assistant message for \
                     gRPC backends: media parts are taken in {roles} messages"
                ))
            );
        }
    }
}

/// Where the road lists media in request order, a media part in a system,
/// developer or root message is refused in the sentence that names user and
/// tool messages, and the same request is taken where the road lists them as
/// the prompt holds them; a media part in a tool message is taken on both
/// roads, as one in a user message is.
#[test]
fn a_road_that_lists_media_in_request_order_keeps_them_to_user_and_tool_messages() {
    let request = |role: &str| -> ChatCompletionRequest {
        let mut message = json!({"role": role, "content": [
            {"type": "text", "text": "you see"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}}
        ]});
        if role == "tool" {
            message["tool_call_id"] = json!("call_1");
        }
        serde_json::from_value(json!({
            "model": "m",
            "messages": [message, {"role": "user", "content": "describe"}]
        }))
        .unwrap()
    };
    for (role, phrase) in [
        ("system", "a system"),
        ("developer", "a developer"),
        ("root", "a root"),
    ] {
        assert_eq!(
            validate_chat_template_content_parts(&request(role), MediaListing::AsRendered),
            Ok(()),
            "{role}"
        );
        assert_eq!(
            validate_chat_template_content_parts(&request(role), MediaListing::RequestOrder),
            Err(format!(
                "Unsupported chat content part type \"image_url\" in {phrase} message for gRPC \
                 backends: media parts are taken in user and tool messages"
            ))
        );
    }
    for role in ["tool", "user"] {
        for media in [MediaListing::AsRendered, MediaListing::RequestOrder] {
            assert_eq!(
                validate_chat_template_content_parts(&request(role), media),
                Ok(()),
                "{role}, {media:?}"
            );
        }
    }
}

#[test]
fn known_chat_content_parts_are_accepted() {
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
            {"type": "audio_url", "audio_url": {"url": "https://example.com/audio.wav"}},
            {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
            {"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}}
        ]},
        {"role": "assistant", "content": null},
        {"role": "assistant", "content": [{"type": "refusal", "refusal": "I cannot."}]},
        {"role": "function", "name": "lookup", "content": "result"},
        {"role": "function", "name": "lookup", "content": null}
    ]))
    .unwrap();
    assert!(validate_chat_content_parts(&messages).is_ok());
}

/// A function result with `content: null` (the deprecated role's shape for a
/// call that returned nothing) reaches the template as empty content in the
/// template's own format, as a tool-call-only assistant turn does.
#[test]
fn a_function_result_without_content_reaches_the_template_as_empty_content() {
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "user", "content": "hi"},
        {"role": "function", "name": "lookup", "content": null},
        {"role": "function", "name": "lookup", "content": "found"}
    ]))
    .unwrap();
    let as_string =
        process_content_format(&messages, ChatTemplateContentFormat::String, None).unwrap();
    assert_eq!(as_string[1]["content"], json!(""));
    assert_eq!(as_string[2]["content"], json!("found"));
    let as_parts =
        process_content_format(&messages, ChatTemplateContentFormat::OpenAI, None).unwrap();
    assert_eq!(as_parts[1]["content"], json!([]));
    assert_eq!(as_parts[2]["content"], json!("found"));
}

/// A replayed assistant refusal part is the turn's text to the template, in
/// the string format and in the parts format, as the engines' own servers
/// hand it over; the text parts beside it keep their order.
#[test]
fn a_refusal_part_reaches_the_template_as_the_turns_text() {
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Sorry."},
            {"type": "refusal", "refusal": "I cannot help with that."}
        ]},
        {"role": "user", "content": "ok"}
    ]))
    .unwrap();
    let tokens = placeholders(&[(Modality::Image, "<|image|>")]);
    let as_string =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();
    assert_eq!(
        as_string[1]["content"],
        json!("Sorry.\nI cannot help with that.")
    );
    let as_parts =
        process_content_format(&messages, ChatTemplateContentFormat::OpenAI, Some(&tokens))
            .unwrap();
    assert_eq!(
        as_parts[1]["content"],
        json!([
            {"type": "text", "text": "Sorry."},
            {"type": "text", "text": "I cannot help with that."}
        ])
    );
}

/// A replayed turn's refusal, audio reference and deprecated function call stay
/// out of the template's messages, as the engines' own chat utils leave them
/// out: the template gets the same turn as it would without them.
#[test]
fn a_replayed_refusal_audio_and_function_call_stay_out_of_the_template() {
    let with: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": "Let me look.",
         "refusal": "I can't share that.",
         "audio": {"id": "audio_abc123"},
         "function_call": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}},
        {"role": "assistant", "content": null, "refusal": "I can't help with that."},
        {"role": "function", "name": "get_weather", "content": "18C"}
    ]))
    .unwrap();
    let without: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": "Let me look."},
        {"role": "assistant", "content": null},
        {"role": "function", "name": "get_weather", "content": "18C"}
    ]))
    .unwrap();
    for format in [
        ChatTemplateContentFormat::String,
        ChatTemplateContentFormat::OpenAI,
    ] {
        assert_eq!(
            process_content_format(&with, format, None).unwrap(),
            process_content_format(&without, format, None).unwrap(),
            "{format:?}"
        );
    }
}

#[test]
fn test_transform_messages_string_format() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Hello".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "https://example.com/image.jpg".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
            ContentPart::Text {
                text: "World".to_string(),
            },
        ]),
        name: None,
    }];

    let tokens = placeholders(&[(Modality::Image, "<|image|>")]);
    let result =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();

    assert_eq!(result.len(), 1);
    let transformed_message = &result[0];

    // Media is hoisted and uses the modality-specific placeholder.
    assert_eq!(
        transformed_message["content"].as_str().unwrap(),
        "<|image|>\nHello\nWorld"
    );
    assert_eq!(transformed_message["role"].as_str().unwrap(), "user");
}

#[test]
fn test_transform_messages_string_format_without_placeholders_omits_media() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Describe this".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "https://example.com/image.png".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];

    let result =
        process_content_format(&messages, ChatTemplateContentFormat::String, None).unwrap();

    assert_eq!(result[0]["content"], "Describe this");
}

#[test]
fn test_transform_messages_string_format_with_video_placeholder() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Watch this".to_string(),
            },
            ContentPart::VideoUrl {
                video_url: VideoUrl {
                    url: "https://example.com/video.mp4".to_string().into(),
                    detail: None,
                    fps: None,
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];

    let tokens = placeholders(&[(Modality::Video, "<|video|>")]);
    let result =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();

    // Media placeholder is emitted before the text (vLLM front placement).
    assert_eq!(
        result[0]["content"].as_str().unwrap(),
        "<|video|>\nWatch this"
    );
}

#[test]
fn test_transform_messages_string_format_uses_per_modality_placeholders() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Describe and transcribe".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "image".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
            ContentPart::AudioUrl {
                audio_url: AudioUrl {
                    url: "audio".to_string().into(),
                },
            },
        ]),
        name: None,
    }];
    let tokens = placeholders(&[(Modality::Image, "<image>"), (Modality::Audio, "<audio>")]);

    let result =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();

    assert_eq!(
        result[0]["content"],
        "<image>\n<audio>\nDescribe and transcribe"
    );

    let openai =
        process_content_format(&messages, ChatTemplateContentFormat::OpenAI, Some(&tokens))
            .unwrap();
    assert_eq!(
        openai[0]["content"],
        json!([
            {"type": "text", "text": "Describe and transcribe"},
            {"type": "image"},
            {"type": "audio"}
        ])
    );
}

#[test]
fn test_transform_messages_input_audio_uses_audio_placeholder() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Transcribe this".to_string(),
            },
            ContentPart::InputAudio {
                input_audio: InputAudio {
                    data: "UklGRg==".to_string().into(),
                    format: "wav".to_string(),
                },
            },
        ]),
        name: None,
    }];
    let tokens = placeholders(&[(Modality::Audio, "<audio>")]);

    let string =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();
    assert_eq!(string[0]["content"], "<audio>\nTranscribe this");

    let openai =
        process_content_format(&messages, ChatTemplateContentFormat::OpenAI, Some(&tokens))
            .unwrap();
    assert_eq!(
        openai[0]["content"],
        json!([
            {"type": "text", "text": "Transcribe this"},
            {"type": "audio"}
        ])
    );
}

#[test]
fn test_transform_messages_string_format_rejects_missing_modality_placeholder() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![ContentPart::AudioUrl {
            audio_url: AudioUrl {
                url: "audio".to_string().into(),
            },
        }]),
        name: None,
    }];
    let tokens = placeholders(&[(Modality::Image, "<image>")]);

    let error = process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
        .unwrap_err();

    // The request's own: media for a template with no placeholder for it.
    assert!(
        matches!(&error, PromptError::Refused(cause) if cause.contains("missing audio placeholder")),
        "{error:?}"
    );
}

#[test]
fn test_transform_messages_openai_format() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Describe this image:".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "https://example.com/image.jpg".to_string().into(),
                    detail: Some("high".to_string()),
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];

    let result =
        process_content_format(&messages, ChatTemplateContentFormat::OpenAI, None).unwrap();

    assert_eq!(result.len(), 1);
    let transformed_message = &result[0];

    // Media URLs replaced with simple type placeholders; the parts stay
    // where the request put them (the template writes the anchor there).
    let content_array = transformed_message["content"].as_array().unwrap();
    assert_eq!(content_array.len(), 2);
    assert_eq!(content_array[0]["type"], "text");
    assert_eq!(content_array[0]["text"], "Describe this image:");
    assert_eq!(content_array[1], json!({"type": "image"}));
}

#[test]
fn test_transform_messages_simple_string_content() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Text("Simple text message".to_string()),
        name: None,
    }];

    let tokens = placeholders(&[(Modality::Image, "<|image|>")]);
    let result =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();

    assert_eq!(result.len(), 1);
    let transformed_message = &result[0];

    // Simple string content should remain unchanged
    assert_eq!(
        transformed_message["content"].as_str().unwrap(),
        "Simple text message"
    );
}

#[test]
fn test_transform_messages_multiple_messages() {
    let messages = vec![
        ChatMessage::System {
            ext: Default::default(),
            content: MessageContent::Text("System prompt".to_string()),
            name: None,
        },
        ChatMessage::User {
            ext: Default::default(),
            content: MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "User message".to_string(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "https://example.com/image.jpg".to_string().into(),
                        detail: None,
                        max_long_side_pixel: None,
                    },
                },
            ]),
            name: None,
        },
    ];

    let tokens = placeholders(&[(Modality::Image, "<|image|>")]);
    let result =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();

    assert_eq!(result.len(), 2);

    // System message should remain unchanged
    assert_eq!(result[0]["role"].as_str().unwrap(), "system");
    assert_eq!(result[0]["content"].as_str().unwrap(), "System prompt");

    // User message retains the media anchor.
    assert_eq!(result[1]["role"].as_str().unwrap(), "user");
    assert_eq!(
        result[1]["content"].as_str().unwrap(),
        "<|image|>\nUser message"
    );
}

#[test]
fn test_transform_messages_empty_text_parts() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![ContentPart::ImageUrl {
            image_url: ImageUrl {
                url: "https://example.com/image.jpg".to_string().into(),
                detail: None,
                max_long_side_pixel: None,
            },
        }]),
        name: None,
    }];

    let tokens = placeholders(&[(Modality::Image, "<|image|>")]);
    let result =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();

    assert_eq!(result.len(), 1);
    let transformed_message = &result[0];

    assert_eq!(transformed_message["content"], "<|image|>");
}

#[test]
fn test_transform_messages_mixed_content_types() {
    let messages = vec![
        ChatMessage::User {
            ext: Default::default(),
            content: MessageContent::Text("Plain text".to_string()),
            name: None,
        },
        ChatMessage::User {
            ext: Default::default(),
            content: MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "With image".to_string(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "https://example.com/image.jpg".to_string().into(),
                        detail: Some("low".to_string()),
                        max_long_side_pixel: None,
                    },
                },
            ]),
            name: None,
        },
    ];

    let tokens = placeholders(&[(Modality::Image, "<|image|>")]);
    let result_string =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();

    assert_eq!(result_string.len(), 2);
    assert_eq!(result_string[0]["content"].as_str().unwrap(), "Plain text");
    assert_eq!(
        result_string[1]["content"].as_str().unwrap(),
        "<|image|>\nWith image"
    );

    let result_openai =
        process_content_format(&messages, ChatTemplateContentFormat::OpenAI, None).unwrap();

    assert_eq!(result_openai.len(), 2);
    assert_eq!(result_openai[0]["content"].as_str().unwrap(), "Plain text");

    let content_array = result_openai[1]["content"].as_array().unwrap();
    assert_eq!(content_array.len(), 2);
    // The request's order: the text, then the image.
    assert_eq!(content_array[0]["type"], "text");
    assert_eq!(content_array[1], json!({"type": "image"}));
}

#[test]
fn parts_reach_a_parts_template_in_the_requests_order_whatever_the_media_order() {
    // A template that takes parts places them itself: a text part before
    // the image stays before it, under the media-first default too (the
    // engine's own server hands such a template the parts as given).
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Question: ...\nAnswer with only the option letter.".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "data:image/jpeg;base64,XXX".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];

    let result =
        process_content_format(&messages, ChatTemplateContentFormat::OpenAI, None).unwrap();
    let arr = result[0]["content"].as_array().unwrap();
    assert_eq!(arr[0]["type"], "text");
    assert_eq!(arr[1], json!({"type": "image"}));
}

#[test]
fn test_media_hoisted_before_text_string() {
    // String-format template: placeholder prepended, matching vLLM exactly.
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Question?".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "data:image/jpeg;base64,XXX".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];

    let tokens = placeholders(&[(Modality::Image, "<|image_pad|>")]);
    let result =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();
    assert_eq!(
        result[0]["content"].as_str().unwrap(),
        "<|image_pad|>\nQuestion?"
    );
}

#[test]
fn test_media_first_stable_and_multi() {
    // String template: every media part first, each group in its own
    // order, joined by newlines as the engine's own server joins them;
    // parts template: the request's order, text and media interleaved.
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "a".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "i1".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
            ContentPart::Text {
                text: "b".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "i2".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];

    let tokens = placeholders(&[(Modality::Image, "<image>")]);
    let result =
        process_content_format(&messages, ChatTemplateContentFormat::String, Some(&tokens))
            .unwrap();
    assert_eq!(result[0]["content"], "<image>\n<image>\na\nb");

    let result =
        process_content_format(&messages, ChatTemplateContentFormat::OpenAI, None).unwrap();
    assert_eq!(
        result[0]["content"],
        json!([
            {"type": "text", "text": "a"},
            {"type": "image"},
            {"type": "text", "text": "b"},
            {"type": "image"}
        ])
    );
}

/// A chat template that walks a message's parts (the shape of the
/// vision families' templates: one anchor written where each image part
/// sits, the text where it sits).
const PARTS_TEMPLATE: &str = r"
{%- for m in messages -%}
<|turn|>{{ m.role }}<|body|>
{%- if m.content is string -%}{{ m.content }}
{%- else -%}{%- for part in m.content -%}
{%- if part.type == 'image' -%}<|image|>{%- elif part.type == 'text' -%}{{ part.text }}{%- endif -%}
{%- endfor -%}{%- endif -%}<|end|>
{%- endfor -%}
{%- if add_generation_prompt -%}<|turn|>assistant<|body|>{%- endif -%}";

/// A user message of `parts` (`"<img>"` for an image, any other string
/// for a text part) rendered through `PARTS_TEMPLATE` under the
/// media-first default, as the pipeline renders a chat request.
fn render_parts(parts: &[&str]) -> String {
    let content: Vec<Value> = parts
        .iter()
        .map(|part| match *part {
            "<img>" => {
                json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}})
            }
            text => json!({"type": "text", "text": text}),
        })
        .collect();
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": content}]
    }))
    .unwrap();
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(PARTS_TEMPLATE.to_string())
        .unwrap();
    assert_eq!(
        tokenizer.chat_template_content_format(),
        ChatTemplateContentFormat::OpenAI
    );
    process_with_derived_profile(&request, &tokenizer, None, MediaPartOrder::MediaFirst)
        .unwrap()
        .0
        .text
}

/// The rendered prompt follows the request's content-part order on a
/// template that walks the parts: text then image, image then text,
/// images interleaved with text, images then text, and text alone; each
/// equal, byte for byte, to what the template itself renders for the
/// parts in that order.
#[test]
fn a_parts_template_renders_the_parts_where_the_request_put_them() {
    let turn = |body: &str| format!("<|turn|>user<|body|>{body}<|end|><|turn|>assistant<|body|>");
    assert_eq!(
        render_parts(&["What is in this picture?", "<img>"]),
        turn("What is in this picture?<|image|>")
    );
    assert_eq!(
        render_parts(&["<img>", "What is in this picture?"]),
        turn("<|image|>What is in this picture?")
    );
    assert_eq!(
        render_parts(&[
            "Figure 1: ",
            "<img>",
            " Figure 2: ",
            "<img>",
            " Which figure shows a cat?"
        ]),
        turn("Figure 1: <|image|> Figure 2: <|image|> Which figure shows a cat?")
    );
    assert_eq!(
        render_parts(&["<img>", "<img>", "Which picture is brighter?"]),
        turn("<|image|><|image|>Which picture is brighter?")
    );
    assert_eq!(
        render_parts(&["No picture here.", " Just text."]),
        turn("No picture here. Just text.")
    );
}

#[test]
fn test_tml_preserves_authored_multipart_order_openai() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "question".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "image".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];

    let expected = json!([
        {"type": "text", "text": "question"},
        {"type": "image"}
    ]);
    let result = process_content_format_with_order(
        &messages,
        ChatTemplateContentFormat::OpenAI,
        None,
        MediaPartOrder::Authored,
    )
    .unwrap();
    assert_eq!(result[0]["content"], expected);
}

/// Long media text stays out of the template value, which the content
/// transform writes without it: the value is the one a short URL gives, and
/// building it allocates less than the text is long.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn the_template_value_leaves_long_media_text_out() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let url = format!("data:image/jpeg;base64,{}", "A".repeat(1 << 20));
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "question".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: url.into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];
    let mut result = Vec::new();
    let allocated = bytes_allocated_during(|| {
        result = process_content_format_with_order(
            &messages,
            ChatTemplateContentFormat::OpenAI,
            None,
            MediaPartOrder::Authored,
        )
        .unwrap();
    });
    assert_eq!(
        result[0]["content"],
        json!([{"type": "text", "text": "question"}, {"type": "image"}])
    );
    assert!(allocated < 1 << 20, "{allocated} bytes allocated");
}

/// Text beside longer media text is copied once, into the template value:
/// the media text stays out of the value and the text is not copied twice.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn text_beside_longer_media_text_is_copied_once() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let text = "A".repeat(768 << 10);
    let url = format!("data:image/png;base64,{}", "A".repeat(1 << 20));
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text { text: text.clone() },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: url.into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];
    let mut result = Vec::new();
    let allocated = bytes_allocated_during(|| {
        result = process_content_format_with_order(
            &messages,
            ChatTemplateContentFormat::OpenAI,
            None,
            MediaPartOrder::Authored,
        )
        .unwrap();
    });
    assert_eq!(
        result[0]["content"],
        json!([{"type": "text", "text": text}, {"type": "image"}])
    );
    assert!(
        allocated < text.len() as u64 * 5 / 4,
        "{allocated} bytes allocated for {} bytes of text",
        text.len()
    );
}

/// A message whose long media text stays out of the template value has the
/// value it serializes to with the text of each media part emptied, for
/// every role that takes a parts list and every kind of part.
#[test]
fn the_value_without_media_text_is_the_message_with_its_media_text_emptied() {
    let long = Arc::new(format!(
        "data:image/png;base64,{}",
        "A".repeat(MEDIA_TEXT_LEFT_OUT)
    ));
    let parts = |emptied: bool| {
        let media = || {
            if emptied {
                Arc::default()
            } else {
                long.clone()
            }
        };
        vec![
            ContentPart::Text {
                text: "question".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: media(),
                    detail: Some("high".to_string()),
                    max_long_side_pixel: Some(512),
                },
            },
            ContentPart::AudioUrl {
                audio_url: AudioUrl { url: media() },
            },
            ContentPart::InputAudio {
                input_audio: InputAudio {
                    data: media(),
                    format: "wav".to_string(),
                },
            },
            ContentPart::VideoUrl {
                video_url: VideoUrl {
                    url: media(),
                    detail: None,
                    fps: Some(2.0),
                    max_long_side_pixel: None,
                },
            },
            ContentPart::Refusal {
                refusal: "no".to_string(),
            },
            ContentPart::Unknown(serde_json::Map::from_iter([
                ("type".to_string(), json!("custom")),
                ("weight".to_string(), json!(1)),
            ])),
        ]
    };
    let roles = |emptied: bool| {
        let content = || MessageContent::Parts(parts(emptied));
        vec![
            ChatMessage::System {
                content: content(),
                name: Some("system".to_string()),
                ext: Default::default(),
            },
            ChatMessage::User {
                content: content(),
                name: Some("user".to_string()),
                ext: Default::default(),
            },
            ChatMessage::Tool {
                content: content(),
                tool_call_id: "call_1".to_string(),
            },
            ChatMessage::Developer {
                content: content(),
                name: None,
                ext: Default::default(),
            },
            ChatMessage::Root {
                content: content(),
                name: None,
                current_date: Some("2026-01-01".to_string()),
                current_location: Some("here".to_string()),
            },
        ]
    };
    for (message, emptied) in roles(false).iter().zip(roles(true)) {
        let value = without_media_text(message)
            .expect("long media text is left out")
            .expect("a value");
        assert_eq!(value, serde_json::to_value(&emptied).unwrap());
    }
}

/// The OpenAI format writes each media part's placeholder where the part
/// sits and leaves every other part in the message's value: a text part
/// reaches the template uncopied, so the transform allocates the
/// placeholders and not the text.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn the_openai_transform_leaves_a_text_part_uncopied() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let text = "A".repeat(1 << 20);
    let mut content = json!([
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        {"type": "refusal", "refusal": "no"},
    ]);
    let allocated = bytes_allocated_during(|| {
        transform_content_field(
            &mut content,
            ChatTemplateContentFormat::OpenAI,
            None,
            MediaPartOrder::Authored,
            0,
            &mut Vec::new(),
        )
        .unwrap();
    });
    assert_eq!(
        content,
        json!([
            {"type": "text", "text": text},
            {"type": "image"},
            {"type": "text", "text": "no"},
        ])
    );
    assert!(
        allocated < text.len() as u64 / 16,
        "{allocated} bytes allocated for a text part of {} bytes",
        text.len()
    );
}

/// The string format with placeholders gives long media text the value short
/// media text gives, in either media order; without placeholders a media-only
/// message keeps its URL, long or not.
#[test]
fn long_media_text_changes_no_string_format_value() {
    let message = |url: &str, text: Option<&str>| {
        let mut parts = Vec::new();
        if let Some(text) = text {
            parts.push(ContentPart::Text {
                text: text.to_string(),
            });
        }
        parts.push(ContentPart::ImageUrl {
            image_url: ImageUrl {
                url: url.to_string().into(),
                detail: None,
                max_long_side_pixel: None,
            },
        });
        vec![ChatMessage::User {
            ext: Default::default(),
            content: MessageContent::Parts(parts),
            name: None,
        }]
    };
    let long = format!("data:image/jpeg;base64,{}", "A".repeat(MEDIA_TEXT_LEFT_OUT));
    let tokens = placeholders(&[(Modality::Image, "<|image|>")]);
    for order in [MediaPartOrder::MediaFirst, MediaPartOrder::Authored] {
        let value = |url: &str| {
            process_content_format_with_order(
                &message(url, Some("question")),
                ChatTemplateContentFormat::String,
                Some(&tokens),
                order,
            )
            .unwrap()
        };
        assert_eq!(value(&long), value("data:image/jpeg;base64,AAAA"));
    }
    let kept = process_content_format_with_order(
        &message(&long, None),
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::Authored,
    )
    .unwrap();
    assert!(kept[0].to_string().contains(&long));
}

// --- an assistant turn without content on the render path ----------------

/// A template of the string format that tests and splits every assistant
/// message's content (a reasoning model's template strips the thought it
/// wrote before its answer this way) and prints the content after the role.
const CONTENT_TESTING_STRING_TEMPLATE: &str = "{%- for message in messages -%}\
{%- if message.role == 'assistant' and '</think>' in message.content -%}\
{%- set content = message.content.split('</think>')[-1].lstrip() -%}\
{%- else -%}{%- set content = message.content -%}{%- endif -%}\
<|{{ message.role }}|>{{ content }}\
{%- if message.tool_calls -%}{%- for call in message.tool_calls -%}<call:{{ call.function.name }}>{%- endfor -%}{%- endif -%}\
<|end|>{%- endfor -%}\
{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}";

/// A template of the OpenAI format: it walks a message's content parts, and
/// tests an assistant message's content as the string template does.
const CONTENT_TESTING_PARTS_TEMPLATE: &str = "{%- for message in messages -%}\
{%- if message.role == 'assistant' and '</think>' in message.content -%}\
{%- set content = message.content.split('</think>')[-1].lstrip() -%}\
{%- else -%}{%- set content = message.content -%}{%- endif -%}\
<|{{ message.role }}|>\
{%- if content is string -%}{{ content }}\
{%- else -%}{%- for part in content -%}{%- if part.type == 'text' -%}{{ part.text }}{%- endif -%}{%- endfor -%}{%- endif -%}\
{%- if message.tool_calls -%}{%- for call in message.tool_calls -%}<call:{{ call.function.name }}>{%- endfor -%}{%- endif -%}\
<|end|>{%- endfor -%}\
{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}";

/// A chat request whose history holds a tool-call-only assistant turn (the
/// OpenAI shape: `content` null beside `tool_calls`) and its tool result.
fn request_with_a_tool_call_only_turn() -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "18 celsius"}
        ]
    }))
    .unwrap()
}

/// `request` rendered through `template`, whose detected content format
/// must be `format`.
fn render_through(
    template: &str,
    format: ChatTemplateContentFormat,
    request: &ChatCompletionRequest,
) -> Result<String, String> {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer.set_chat_template(template.to_string()).unwrap();
    assert_eq!(tokenizer.chat_template_content_format(), format);
    process_with_derived_profile(request, &tokenizer, None, MediaPartOrder::MediaFirst)
        .map(|(processed, _)| processed.text)
}

const TOOL_CALL_ONLY_TURN_RENDERED: &str = "<|user|>What is the weather in Paris?<|end|>\
<|assistant|><call:get_weather><|end|><|tool|>18 celsius<|end|><|assistant|>";

/// A tool-call-only assistant turn in the history renders through a
/// string-format template that tests, splits and prints `message.content`:
/// the turn's content reaches the template as the empty string the engine's
/// chat utils hand it, so the check is false and nothing is printed for it
/// (not the text `None`, and not a render failure).
#[test]
fn a_tool_call_only_assistant_turn_renders_through_a_content_testing_string_template() {
    let text = render_through(
        CONTENT_TESTING_STRING_TEMPLATE,
        ChatTemplateContentFormat::String,
        &request_with_a_tool_call_only_turn(),
    )
    .unwrap();
    assert_eq!(text, TOOL_CALL_ONLY_TURN_RENDERED);
}

/// The same turn through a template that takes content parts: the content
/// reaches it as the empty parts list the engine's chat utils hand such a
/// template, so the check is false and the parts loop writes nothing.
#[test]
fn a_tool_call_only_assistant_turn_renders_through_a_content_testing_parts_template() {
    let text = render_through(
        CONTENT_TESTING_PARTS_TEMPLATE,
        ChatTemplateContentFormat::OpenAI,
        &request_with_a_tool_call_only_turn(),
    )
    .unwrap();
    assert_eq!(text, TOOL_CALL_ONLY_TURN_RENDERED);
}

/// `skip_serializing_none` drops an assistant message's absent content; the
/// render path restores it as the empty content the engine's chat utils
/// hand a template: `""` under the string format, `[]` under the OpenAI
/// format, with or without tool calls and reasoning content beside it. A
/// message with content is left as it is.
#[test]
fn an_absent_assistant_content_is_the_engines_empty_content_in_the_templates_format() {
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "assistant", "content": null},
        {
            "role": "assistant",
            "content": null,
            "reasoning_content": "a thought",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "f", "arguments": "{}"}
            }]
        },
        {"role": "assistant", "content": "hello"},
        {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}
    ]))
    .unwrap();
    // Text parts under the string format are joined into the text, as the
    // engine joins them; a parts template keeps them.
    for (format, empty, parts) in [
        (ChatTemplateContentFormat::String, json!(""), json!("hello")),
        (
            ChatTemplateContentFormat::OpenAI,
            json!([]),
            json!([{"type": "text", "text": "hello"}]),
        ),
    ] {
        let result =
            process_content_format_with_order(&messages, format, None, MediaPartOrder::MediaFirst)
                .unwrap();
        assert_eq!(result[0]["content"], empty, "{format:?}");
        assert_eq!(result[1]["content"], empty, "{format:?}");
        assert_eq!(
            result[1]["reasoning_content"],
            json!("a thought"),
            "{format:?}"
        );
        assert_eq!(
            result[1]["tool_calls"][0]["function"]["name"],
            json!("f"),
            "{format:?}"
        );
        assert_eq!(result[2]["content"], json!("hello"), "{format:?}");
        assert_eq!(result[3]["content"], parts, "{format:?}");
    }
}

#[test]
fn a_content_array_without_media_renders_the_same_under_either_order() {
    // The order places media relative to text; with no media part there is
    // nothing to place, so the resolver asks no registry for it (an empty
    // plan returns before the lookups) and both orders must keep rendering
    // alike: the text parts in their own order, joined as the engine joins
    // them, under the string format; the parts as given under the other.
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "first".to_string(),
            },
            ContentPart::Text {
                text: "second".to_string(),
            },
        ]),
        name: None,
    }];
    for format in [
        ChatTemplateContentFormat::String,
        ChatTemplateContentFormat::OpenAI,
    ] {
        let media_first =
            process_content_format_with_order(&messages, format, None, MediaPartOrder::MediaFirst)
                .unwrap();
        let authored =
            process_content_format_with_order(&messages, format, None, MediaPartOrder::Authored)
                .unwrap();
        assert_eq!(media_first, authored, "{format:?}");
    }
    let rendered = process_content_format_with_order(
        &messages,
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(rendered[0]["content"], "first\nsecond");
}

#[test]
fn test_tml_preserves_authored_multipart_order_string() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "question".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "image".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];
    let tokens = placeholders(&[(Modality::Image, "<image>")]);

    let result = process_content_format_with_order(
        &messages,
        ChatTemplateContentFormat::String,
        Some(&tokens),
        MediaPartOrder::Authored,
    )
    .unwrap();

    assert_eq!(result[0]["content"], "question\n<image>");
}

/// A named `tool_choice` renders every tool (the engine's own server
/// renders them all and forces the call with its grammar), while the
/// constraint still targets the named tool; an `allowed_tools` subset
/// still narrows the rendered list.
#[test]
fn a_named_tool_choice_renders_every_tool() {
    let request = |tool_choice: Value| -> ChatCompletionRequest {
        serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "q"}],
                "tools": [
                    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}},
                    {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}
                ],
                "tool_choice": tool_choice,
            }))
            .expect("chat request")
    };
    let names = |request: &ChatCompletionRequest| -> Vec<String> {
        request
            .tools
            .as_deref()
            .into_iter()
            .flatten()
            .map(|tool| tool.function.name.clone())
            .collect()
    };

    let named = request(json!({"type": "function", "function": {"name": "get_weather"}}));
    assert_eq!(
        names(&request_as_rendered(&named)),
        ["get_weather", "get_time"]
    );
    assert_eq!(
        named
            .callable_tools()
            .iter()
            .map(|tool| tool.function.name.as_str())
            .collect::<Vec<_>>(),
        ["get_weather"]
    );

    let allowed = request(json!({
        "type": "allowed_tools", "mode": "auto",
        "tools": [{"type": "function", "name": "get_time"}]
    }));
    assert_eq!(names(&request_as_rendered(&allowed)), ["get_time"]);

    let auto = request(json!("auto"));
    assert_eq!(
        names(&request_as_rendered(&auto)),
        ["get_weather", "get_time"]
    );
}

/// A DeepSeek V4 or V4.1 prompt lists only the tools the choice lets the
/// model call, as DeepSeek's API renders it (`ProviderProfile::prompt_tools`):
/// a named choice renders its tool alone and `none` renders no tool, while
/// `auto` and `required` render every tool and the constraint still reads the
/// named tool. DeepSeek V3.2, outside the DeepSeek profile, and any other
/// model render every tool as before.
#[test]
fn a_deepseek_prompt_lists_only_the_tools_the_choice_lets_the_model_call() {
    let request = |model: &str, tool_choice: Value| -> ChatCompletionRequest {
        serde_json::from_value(json!({
                "model": model,
                "messages": [{"role": "user", "content": "q"}],
                "tools": [
                    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}},
                    {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}
                ],
                "tool_choice": tool_choice,
            }))
            .expect("chat request")
    };
    let names = |request: &ChatCompletionRequest| -> Vec<String> {
        request
            .tools
            .as_deref()
            .into_iter()
            .flatten()
            .map(|tool| tool.function.name.clone())
            .collect()
    };
    let named = || json!({"type": "function", "function": {"name": "get_time"}});

    for model in [
        "deepseek-v4-pro",
        "deepseek-v4.1-flash",
        "deepseek-ai/DeepSeek-V4-Flash",
    ] {
        assert_eq!(
            names(&request_as_rendered(&request(model, named()))),
            ["get_time"],
            "{model}"
        );
        assert!(
            names(&request_as_rendered(&request(model, json!("none")))).is_empty(),
            "{model}"
        );
        for choice in [json!("auto"), json!("required")] {
            assert_eq!(
                names(&request_as_rendered(&request(model, choice.clone()))),
                ["get_weather", "get_time"],
                "{model} {choice}"
            );
        }
        let callable: Vec<String> = request(model, named())
            .callable_tools()
            .iter()
            .map(|tool| tool.function.name.clone())
            .collect();
        assert_eq!(callable, ["get_time"], "{model}");
    }
    for model in ["deepseek-ai/DeepSeek-V3.2", "m"] {
        for choice in [named(), json!("none")] {
            assert_eq!(
                names(&request_as_rendered(&request(model, choice.clone()))),
                ["get_weather", "get_time"],
                "{model} {choice}"
            );
        }
    }
}

/// Through the DeepSeek V4 encoder, a DeepSeek prompt under `none` is the
/// prompt of the same request without tools, and under a named choice the
/// prompt of the request that declares that tool alone: the pairs DeepSeek's
/// API counts the same prompt tokens for.
#[test]
fn a_deepseek_v4_prompt_under_none_or_a_named_choice_drops_the_other_tools() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null, "decoder": null,
                "model": {"type": "BPE", "vocab": {"hello": 0}, "merges": []}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4"}"#,
    )
    .unwrap();
    let tokenizer = llm_tokenizer::HuggingFaceTokenizer::from_file(
        dir.path().join("tokenizer.json").to_str().unwrap(),
    )
    .unwrap();
    let weather = json!({"type": "function", "function": {"name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}});
    let time = json!({"type": "function", "function": {"name": "get_time",
        "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}}}});
    let render = |tools: Option<Value>, tool_choice: Option<Value>| -> String {
        let mut body = json!({
            "model": "deepseek-v4-pro",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
        });
        if let Some(tools) = tools {
            body["tools"] = tools;
        }
        if let Some(tool_choice) = tool_choice {
            body["tool_choice"] = tool_choice;
        }
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        process_chat_messages(&request_as_rendered(&request), &tokenizer, None)
            .unwrap_or_else(|e| panic!("{request:?}: {e}"))
            .text
    };
    let both = json!([weather, time]);

    let under_auto = render(Some(both.clone()), Some(json!("auto")));
    assert!(
        under_auto.contains("get_weather") && under_auto.contains("get_time"),
        "{under_auto:?}"
    );
    assert_eq!(
        render(Some(both.clone()), Some(json!("none"))),
        render(None, None)
    );
    assert_eq!(
        render(
            Some(both),
            Some(json!({"type": "function", "function": {"name": "get_time"}}))
        ),
        render(Some(json!([time])), Some(json!("auto")))
    );
}

fn tool_choice_none_request() -> ChatCompletionRequest {
    serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "q"}],
            "tools": [
                {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}
            ],
            "tool_choice": "none",
        }))
        .expect("chat request")
}

/// `tool_choice: none` renders the tools as `auto` renders them: the request
/// renders as sent (borrowed, nothing narrowed), so the prompt is the one the
/// engine's own server renders for it and the one the session's other turns
/// rendered; the choice itself reaches the template as a kwarg.
#[test]
fn tool_choice_none_renders_the_tools_as_auto_does() {
    let request = tool_choice_none_request();
    let rendered = request_as_rendered(&request);
    assert!(matches!(rendered, std::borrow::Cow::Borrowed(_)));
    assert_eq!(
        rendered.tools.as_deref().map(<[_]>::len),
        Some(1),
        "the tool declaration stays for the template to write"
    );
    let mut auto = request.clone();
    auto.tool_choice = Some(ToolChoice::Value(ToolChoiceValue::Auto));
    let under_auto = request_as_rendered(&auto);
    assert_eq!(
        serde_json::to_value(&under_auto.tools).expect("tools"),
        serde_json::to_value(&rendered.tools).expect("tools"),
        "the same tools render under none and under auto"
    );
    assert_eq!(kwargs_for(&request)[TOOL_CHOICE_KEY], json!("none"));
}

/// `build_chat_template_kwargs` with the profile the request's model
/// derives, as the preparation stage carries it.
fn kwargs_for(request: &ChatCompletionRequest) -> HashMap<String, Value> {
    build_chat_template_kwargs(
        request,
        ProviderProfile::for_model(&request.model),
        None,
        |_| true,
        &|| false,
    )
}

/// `kwargs_for` under a template that reads the `thinking_mode` switch.
fn kwargs_for_switch(request: &ChatCompletionRequest) -> HashMap<String, Value> {
    build_chat_template_kwargs(
        request,
        ProviderProfile::for_model(&request.model),
        Some(ThinkingKeyName::ThinkingMode),
        |_| true,
        &|| false,
    )
}

fn effort_request(reasoning_effort: Option<&str>) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: "inkling-chat".to_string(),
        messages: vec![ChatMessage::User {
            ext: Default::default(),
            content: MessageContent::Text("hello".to_string()),
            name: None,
        }],
        reasoning_effort: reasoning_effort.map(str::to_string),
        ..Default::default()
    }
}

#[test]
fn reasoning_effort_is_forwarded_verbatim() {
    // Where the template takes the effort as written (every table but the one
    // that knows three tiers alone), the chat template owns level->value
    // mapping, defaulting, and validation; the router forwards the string and
    // omits it when absent so the template applies its own default.
    for effort in ["none", "minimal", "high", "xhigh", "max", "deep"] {
        let kwargs = kwargs_for(&effort_request(Some(effort)));
        assert_eq!(kwargs.get(REASONING_EFFORT_KEY), Some(&json!(effort)));
    }

    let kwargs = kwargs_for(&effort_request(None));
    assert!(!kwargs.contains_key(REASONING_EFFORT_KEY));
}

/// A template that takes the effort in three tiers alone is handed an outer
/// word clamped inward and a word outside the tiers as `medium`; the table is
/// asked for such a word alone, so `low`, `medium` and `high` ask nothing and
/// reach the template as they stand.
#[test]
fn a_template_of_three_tiers_is_asked_for_an_outer_word_alone() {
    let effort_kwarg = |effort: &str, clamps_effort: &dyn Fn() -> bool| {
        let request = effort_request(Some(effort));
        build_chat_template_kwargs(
            &request,
            ProviderProfile::for_model(&request.model),
            None,
            |_| true,
            clamps_effort,
        )
        .remove(REASONING_EFFORT_KEY)
    };
    for (effort, handed) in [
        ("none", "low"),
        ("minimal", "low"),
        ("xhigh", "high"),
        ("max", "high"),
        ("deep", "medium"),
    ] {
        assert_eq!(
            effort_kwarg(effort, &|| true),
            Some(json!(handed)),
            "{effort}"
        );
    }
    for effort in ["low", "medium", "high"] {
        let asked = std::cell::Cell::new(false);
        let handed = effort_kwarg(effort, &|| {
            asked.set(true);
            true
        });
        assert_eq!(handed, Some(json!(effort)));
        assert!(!asked.get(), "{effort} asked the table");
    }
}

/// The request-level `reasoning_effort` is written over a
/// `chat_template_kwargs` entry, as the engine's own server renders it;
/// the other entries pass through, and the entry stands when the request
/// carries no field.
#[test]
fn top_level_effort_overrides_a_chat_template_kwargs_entry() {
    let mut request = effort_request(Some("high"));
    request.chat_template_kwargs = Some(HashMap::from([
        (REASONING_EFFORT_KEY.to_string(), json!("low")),
        ("custom".to_string(), json!(true)),
    ]));
    let kwargs = kwargs_for(&request);
    assert_eq!(kwargs.get(REASONING_EFFORT_KEY), Some(&json!("high")));
    assert_eq!(kwargs.get("custom"), Some(&Value::Bool(true)));

    let mut request = effort_request(None);
    request.chat_template_kwargs = Some(HashMap::from([(
        REASONING_EFFORT_KEY.to_string(),
        json!("low"),
    )]));
    let kwargs = kwargs_for(&request);
    assert_eq!(kwargs.get(REASONING_EFFORT_KEY), Some(&json!("low")));
}

/// A control the template never reads is not handed to it: a `response_format`
/// (its schema copied node by node into the kwarg) or a `tool_choice` the
/// template has no name for could not reach the prompt. The client's own
/// entries and the effort pass as before, and a request whose controls are
/// all unread renders with no kwargs at all.
#[test]
fn a_control_the_template_never_reads_is_not_handed_to_it() {
    let mut request = effort_request(None);
    request.tool_choice = Some(ToolChoice::Value(ToolChoiceValue::Auto));
    request.response_format = Some(ResponseFormat::JsonSchema {
        json_schema: Box::new(JsonSchemaFormat {
            name: "answer".to_string(),
            schema: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            strict: Some(true),
            description: None,
        }),
    });
    let read_all = build_chat_template_kwargs(
        &request,
        ProviderProfile::for_model(&request.model),
        None,
        |_| true,
        &|| false,
    );
    assert_eq!(read_all[TOOL_CHOICE_KEY], json!("auto"));
    assert_eq!(
        read_all[RESPONSE_FORMAT_KEY],
        serde_json::to_value(request.response_format.as_ref().unwrap()).unwrap()
    );

    let unread = build_chat_template_kwargs(
        &request,
        ProviderProfile::for_model(&request.model),
        None,
        |_| false,
        &|| false,
    );
    assert!(unread.is_empty(), "{unread:?}");
    assert_eq!(
        unread.capacity(),
        0,
        "no map for controls the template never reads"
    );
    let only_format = build_chat_template_kwargs(
        &request,
        ProviderProfile::for_model(&request.model),
        None,
        |name| name == RESPONSE_FORMAT_KEY,
        &|| false,
    );
    assert!(!only_format.contains_key(TOOL_CHOICE_KEY));
    assert_eq!(
        only_format[RESPONSE_FORMAT_KEY],
        read_all[RESPONSE_FORMAT_KEY]
    );

    request.reasoning_effort = Some("high".to_string());
    request.chat_template_kwargs = Some(HashMap::from([("custom".to_string(), json!(true))]));
    let unread = build_chat_template_kwargs(
        &request,
        ProviderProfile::for_model(&request.model),
        None,
        |_| false,
        &|| false,
    );
    assert_eq!(unread.get(REASONING_EFFORT_KEY), Some(&json!("high")));
    assert_eq!(unread.get("custom"), Some(&json!(true)));
    assert!(!unread.contains_key(TOOL_CHOICE_KEY));
    assert!(!unread.contains_key(RESPONSE_FORMAT_KEY));
}

fn thinking_request(thinking: Value, reasoning_effort: Option<&str>) -> ChatCompletionRequest {
    let mut request = effort_request(reasoning_effort);
    request.thinking = Some(serde_json::from_value(thinking).expect("thinking param"));
    request
}

#[test]
fn thinking_effort_overrides_top_level_effort_in_kwargs() {
    // KVV test_reasoning_effort_ignored_when_effort_present: effort=low beats max.
    let request = thinking_request(json!({"type": "enabled", "effort": "low"}), Some("max"));
    let kwargs = kwargs_for(&request);
    assert_eq!(kwargs.get(REASONING_EFFORT_KEY), Some(&json!("low")));

    // Absent `thinking.effort`, the top-level field still applies.
    let request = thinking_request(json!({"type": "enabled"}), Some("max"));
    let kwargs = kwargs_for(&request);
    assert_eq!(kwargs.get(REASONING_EFFORT_KEY), Some(&json!("max")));

    // The request-level effort outranks an explicit chat_template_kwargs entry too.
    let mut request = thinking_request(json!({"effort": "low"}), Some("max"));
    request.chat_template_kwargs = Some(HashMap::from([(
        REASONING_EFFORT_KEY.to_string(),
        json!("high"),
    )]));
    let kwargs = kwargs_for(&request);
    assert_eq!(kwargs.get(REASONING_EFFORT_KEY), Some(&json!("low")));
}

#[test]
fn thinking_disabled_projects_params_thinking_false() {
    let request = thinking_request(json!({"type": "disabled"}), Some("high"));
    assert_eq!(resolved_template_thinking(&request), Some(false));
    // `adaptive` and an omitted `type` leave the template default in charge.
    for thinking in [json!({"type": "adaptive"}), json!({"keep": "all"})] {
        assert_eq!(
            resolved_template_thinking(&thinking_request(thinking, None)),
            None
        );
    }
    assert_eq!(resolved_template_thinking(&effort_request(None)), None);
    assert_eq!(
        resolved_template_thinking(&effort_request(Some("none"))),
        Some(false)
    );
}

/// Under the MiniMax profile `none` switches thinking off, as
/// `thinking.type: disabled` does, and renders no effort; `minimal` renders
/// as the contract's `low`, thinking on; a level the contract names (`low`
/// to `max`) renders as sent; a value outside the contract renders nothing
/// and leaves the template's default; no effort renders while thinking is
/// off. An explicit `thinking.type` wins over the effort.
#[test]
fn minimax_effort_none_switches_thinking_off_and_renders_no_effort() {
    let minimax = |thinking: Option<Value>, reasoning_effort: Option<&str>| {
        let mut request = effort_request(reasoning_effort);
        request.model = "MiniMax-M3".to_string();
        request.thinking = thinking.map(|value| serde_json::from_value(value).unwrap());
        request
    };
    let effort_kwarg =
        |request: &ChatCompletionRequest| kwargs_for(request).get(REASONING_EFFORT_KEY).cloned();
    let request = minimax(None, Some("none"));
    assert_eq!(resolved_template_thinking(&request), Some(false), "none");
    assert_eq!(effort_kwarg(&request), None, "none: no effort tag");
    let request = minimax(Some(json!({"type": "enabled"})), Some("none"));
    assert_eq!(
        resolved_template_thinking(&request),
        Some(true),
        "none: thinking.enabled wins"
    );
    assert_eq!(effort_kwarg(&request), None, "none: not a level");
    let request = minimax(None, Some("minimal"));
    assert_eq!(
        resolved_template_thinking(&request),
        None,
        "minimal: thinking on"
    );
    assert_eq!(
        effort_kwarg(&request),
        Some(json!("low")),
        "minimal renders as low"
    );
    let request = minimax(Some(json!({"type": "disabled"})), Some("minimal"));
    assert_eq!(resolved_template_thinking(&request), Some(false));
    assert_eq!(
        effort_kwarg(&request),
        None,
        "minimal: no effort while thinking is off"
    );
    for effort in ["low", "medium", "high", "xhigh", "max"] {
        let request = minimax(None, Some(effort));
        assert_eq!(resolved_template_thinking(&request), None, "{effort}");
        assert_eq!(effort_kwarg(&request), Some(json!(effort)), "{effort}");
        let request = minimax(Some(json!({"type": "disabled"})), Some(effort));
        assert_eq!(
            resolved_template_thinking(&request),
            Some(false),
            "{effort}: thinking.disabled wins"
        );
        assert_eq!(
            effort_kwarg(&request),
            None,
            "{effort}: no effort while thinking is off"
        );
    }
    let request = minimax(None, Some("ultra_super_max_xyz"));
    assert_eq!(resolved_template_thinking(&request), None);
    assert_eq!(effort_kwarg(&request), None);
    assert_eq!(
        resolved_template_thinking(&minimax(Some(json!({"type": "disabled"})), None)),
        Some(false)
    );

    // The request-level effort owns the key: an explicit entry the profile
    // renders nothing for goes too; one stands when the request carries no
    // field.
    let mut request = minimax(None, Some("none"));
    request.chat_template_kwargs = Some(HashMap::from([
        (REASONING_EFFORT_KEY.to_string(), json!("high")),
        ("custom".to_string(), json!(true)),
    ]));
    let kwargs = kwargs_for(&request);
    assert!(!kwargs.contains_key(REASONING_EFFORT_KEY));
    assert_eq!(kwargs.get("custom"), Some(&Value::Bool(true)));
    let mut request = minimax(None, None);
    request.chat_template_kwargs = Some(HashMap::from([(
        REASONING_EFFORT_KEY.to_string(),
        json!("high"),
    )]));
    assert_eq!(
        kwargs_for(&request).get(REASONING_EFFORT_KEY),
        Some(&json!("high"))
    );

    // The template's own switch sent as a kwarg counts where the template
    // reads that key, ranking above the typed toggle and the effort as the
    // template renders it: no effort tag beside its disabled branch, the
    // level beside its enabled one. A template without the switch (the key
    // undetected) keeps the effort: the kwarg is inert there.
    let mut request = minimax(None, Some("high"));
    request.chat_template_kwargs = Some(HashMap::from([(
        "thinking_mode".to_string(),
        json!("disabled"),
    )]));
    let kwargs = kwargs_for_switch(&request);
    assert!(!kwargs.contains_key(REASONING_EFFORT_KEY));
    assert_eq!(kwargs.get("thinking_mode"), Some(&json!("disabled")));
    assert_eq!(
        kwargs_for(&request).get(REASONING_EFFORT_KEY),
        Some(&json!("high")),
        "a template without the switch keeps the effort"
    );
    let mut request = minimax(Some(json!({"type": "disabled"})), Some("minimal"));
    request.chat_template_kwargs = Some(HashMap::from([(
        "thinking_mode".to_string(),
        json!("enabled"),
    )]));
    assert_eq!(
        kwargs_for_switch(&request).get(REASONING_EFFORT_KEY),
        Some(&json!("low"))
    );
}

#[test]
fn thinking_enabled_beats_reasoning_effort_none() {
    let request = thinking_request(json!({"type": "enabled"}), Some("none"));
    assert_eq!(resolved_template_thinking(&request), Some(true));
    // A `none` inside `thinking.effort` is the switch too when no type is given.
    let request = thinking_request(json!({"effort": "none"}), Some("high"));
    assert_eq!(resolved_template_thinking(&request), Some(false));
}

pub(crate) const QWEN4_TEMPLATE: &str = "\
{%- set enable_thinking = enable_thinking | default(none) -%}\
{%- set reasoning_effort = reasoning_effort | default(none) -%}\
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\
{{- raise_exception('bad effort ' ~ reasoning_effort) -}}\
{%- endif -%}\
{%- if enable_thinking is none -%}\
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\
{%- elif enable_thinking -%}\
{%- if reasoning_effort == 'off' -%}{{- raise_exception('conflict') -}}{%- endif -%}\
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\
{%- else -%}\
{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}{{- raise_exception('conflict') -}}{%- endif -%}\
{%- set effort = 'off' -%}\
{%- endif -%}effort={{ effort }}:<think>{% if effort == 'off' %}</think>{% endif %}";

#[test]
fn qwen4_chat_translates_bare_efforts_and_keeps_explicit_thinking_toggle() {
    use crate::routers::grpc::utils::chat_reasoning_starts_in_rendered_prefill;
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(QWEN4_TEMPLATE.to_string())
        .unwrap();

    for (body, expected) in [
        (
            json!({"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "minimal"}),
            Some("effort=low:<think>"),
        ),
        (
            json!({"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"}),
            Some("effort=off:<think></think>"),
        ),
        (
            json!({"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}, "reasoning_effort": "none"}),
            Some("effort=off:<think></think>"),
        ),
        (
            json!({"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}, "reasoning_effort": "high"}),
            None,
        ),
        (
            json!({"model": "qwen4", "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
            None,
        ),
    ] {
        let req: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let res = process_chat_messages(&req, &tokenizer, None);
        match expected {
            Some(want) => {
                assert_eq!(res.unwrap().text, want);
                assert_eq!(
                    chat_reasoning_starts_in_rendered_prefill(&req, true, false, &tokenizer),
                    !want.ends_with("</think>"),
                    "{want}"
                );
            }
            None => assert!(res.is_err(), "{res:?}"),
        }
    }
}

#[test]
fn tool_and_output_controls_are_forwarded_to_renderer() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "kimi-k3",
        "messages": [{"role": "user", "content": "hello"}],
        "tool_choice": "required",
        "response_format": {"type": "json_object"}
    }))
    .unwrap();
    let kwargs = kwargs_for(&request);
    assert_eq!(kwargs.get(TOOL_CHOICE_KEY), Some(&json!("required")));
    assert_eq!(
        kwargs.get(RESPONSE_FORMAT_KEY),
        Some(&json!({"type": "json_object"}))
    );

    // Absent both, neither key is forwarded.
    let bare: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "kimi-k3",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    let kwargs = kwargs_for(&bare);
    assert!(!kwargs.contains_key(TOOL_CHOICE_KEY));
    assert!(!kwargs.contains_key(RESPONSE_FORMAT_KEY));
}

/// End-to-end: run a real MMBench-shaped `[text, image]` message through the
/// full SMG pipeline (`process_content_format` + the actual model chat
/// template) and assert the rendered prompt places the image BEFORE the
/// question. Proves the fix end-to-end without needing the GPU worker.
/// Ignored by default (needs the real template); run with:
///   QWEN35_CHAT_TEMPLATE=/path/chat_template.jinja cargo test -p smg \
///     render_image_before_question -- --ignored --nocapture
#[test]
#[ignore = "needs real chat_template.jinja via QWEN35_CHAT_TEMPLATE"]
fn test_render_image_before_question_real_template() {
    use llm_tokenizer::chat_template::{
        detect_chat_template_content_format, ChatTemplateParams, ChatTemplateProcessor,
    };

    let Ok(path) = std::env::var("QWEN35_CHAT_TEMPLATE") else {
        return; // skip when not provided
    };
    let template = std::fs::read_to_string(&path).expect("read template");
    let format = detect_chat_template_content_format(&template);

    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Question: Which description is correct?\n\
                           Answer with only the option letter (A/B/C/D)."
                    .to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "data:image/jpeg;base64,XXX".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                },
            },
        ]),
        name: None,
    }];

    let tokens = placeholders(&[(Modality::Image, "<|image_pad|>")]);
    let transformed = process_content_format(&messages, format, Some(&tokens)).unwrap();

    let mut kwargs = HashMap::new();
    kwargs.insert("enable_thinking".to_string(), json!(false));
    let params = ChatTemplateParams {
        add_generation_prompt: true,
        template_kwargs: Some(&kwargs),
        ..Default::default()
    };
    let rendered = ChatTemplateProcessor::new(template)
        .unwrap()
        .apply_chat_template(&transformed, params)
        .unwrap();

    let vstart = rendered
        .find("<|vision_start|>")
        .expect("rendered prompt has <|vision_start|>");
    let qpos = rendered
        .find("Question:")
        .expect("rendered prompt has the question");
    assert!(
            vstart < qpos,
            "image must precede the question (vstart={vstart}, qpos={qpos}).\n--- rendered ---\n{rendered}"
        );
}

#[test]
fn test_generate_tool_call_id_kimi_k3_opaque_format() {
    // K3: `{name}_{history + index}` — no `functions.` prefix, `_` (not K2's
    // `:`) as the separator, and a history offset that keeps ids unique
    // across turns.
    assert_eq!(
        CallIdFamily::of("moonshotai/Kimi-K3")
            .unwrap()
            .id("get_weather", 0, 0),
        "get_weather_0"
    );
    assert_eq!(
        CallIdFamily::of("kimi_k3").unwrap().id("get_weather", 1, 5),
        "get_weather_6"
    );
}

#[test]
fn test_generate_tool_call_id_kimi_k3_continues_across_turns() {
    // A first turn emitting three parallel calls yields 0,1,2; the next
    // turn's three calls continue at 3,4,5 instead of colliding with them.
    // K3 matches tool results back to calls by opaque id equality, so a
    // repeated id would be ambiguous to any caller correlating by id.
    let first: Vec<String> = (0..3)
        .map(|i| CallIdFamily::of("Kimi-K3").unwrap().id("get_weather", i, 0))
        .collect();
    let second: Vec<String> = (0..3)
        .map(|i| CallIdFamily::of("Kimi-K3").unwrap().id("get_weather", i, 3))
        .collect();

    assert_eq!(first, ["get_weather_0", "get_weather_1", "get_weather_2"]);
    assert_eq!(second, ["get_weather_3", "get_weather_4", "get_weather_5"]);
    assert!(
        first.iter().all(|id| !second.contains(id)),
        "ids must not repeat across turns: {first:?} vs {second:?}"
    );
}

#[test]
fn test_generate_tool_call_id_kimi_k2_unchanged() {
    // K2 keeps the globally unique `functions.{name}:{history + index}` form.
    assert_eq!(
        CallIdFamily::of("moonshotai/Kimi-K2-Instruct")
            .unwrap()
            .id("get_weather", 0, 0),
        "functions.get_weather:0"
    );
    assert_eq!(
        CallIdFamily::of("Kimi-K2").unwrap().id("get_weather", 1, 2),
        "functions.get_weather:3"
    );
}

#[test]
fn non_kimi_models_do_not_use_numbered_call_ids() {
    assert!(CallIdFamily::of("gpt-4o").is_none());
}

// --- render -> encode contract -------------------------------------------

fn prefill_request() -> ChatCompletionRequest {
    serde_json::from_value(json!({
        "model": "m",
        "continue_final_message": true,
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Sure"}
        ]
    }))
    .unwrap()
}

fn block_on<F: Future>(future: F) -> F::Output {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(future)
}

#[test]
fn flat_renderer_joins_the_prefill_and_reports_from_text() {
    let tokenizer = llm_tokenizer::MockTokenizer::new();
    let (processed, encoding) = process_with_derived_profile(
        &prefill_request(),
        &tokenizer,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(processed.text, "user: Hello\nassistant: Sure");
    assert!(matches!(encoding, PromptEncoding::FromText));

    // The tokenize step encodes the text exactly as before.
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    let ids = block_on(encode_prompt_blocking(
        tokenizer.clone(),
        &mut processed.text.clone(),
        encoding,
    ))
    .unwrap();
    assert_eq!(
        ids.token_ids(),
        tokenizer
            .encode(&processed.text, false)
            .unwrap()
            .token_ids()
    );
}

// --- renderer-capability gates on the render path ------------------------

fn json_renderer() -> llm_tokenizer::MockTokenizer {
    llm_tokenizer::MockTokenizer::new()
        .with_renderer_capabilities(RendererCapabilities {
            native_assistant_continuation: true,
            json_requires_separate_reasoning: true,
            json_requires_empty_assistant_prefix: true,
            ..Default::default()
        })
        .with_json_chat_template()
}

#[test]
fn json_reasoning_separation_follows_the_renderer_contract() {
    for format in [
        json!({"type":"json_object"}),
        json!({"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object"}}}),
    ] {
        let mut request: ChatCompletionRequest = serde_json::from_value(json!({
            "model":"m", "messages":[{"role":"user","content":"Hi"}],
            "response_format":format, "separate_reasoning":false
        }))
        .unwrap();
        let render = |request: &ChatCompletionRequest, tokenizer: &dyn Tokenizer| {
            process_with_derived_profile(request, tokenizer, None, MediaPartOrder::MediaFirst)
        };
        assert!(render(&request, &json_renderer())
            .unwrap_err()
            .contains("separate_reasoning=true"));
        assert!(render(&request, &llm_tokenizer::MockTokenizer::new()).is_ok());
        request.separate_reasoning = true;
        assert!(render(&request, &json_renderer()).is_ok());
    }
}

#[test]
fn json_continuation_checks_the_effective_flag_and_actual_response_format() {
    for top_level in [false, true] {
        for prefix in ["", "{\"answer\":"] {
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "model":"m", "messages":[{"role":"assistant","content":prefix}],
                "response_format":{"type":"json_object"},
                "continue_final_message":top_level,
                "chat_template_kwargs":{
                    "continue_final_message":true,
                    "response_format":{"type":"text"}
                }
            }))
            .unwrap();
            let result = process_with_derived_profile(
                &request,
                &json_renderer(),
                None,
                MediaPartOrder::MediaFirst,
            );
            if prefix.is_empty() {
                assert!(result.is_ok());
            } else {
                assert!(result.unwrap_err().contains("nonempty assistant"));
            }
        }
    }
}

#[test]
fn json_contract_does_not_restrict_text_responses_or_closed_history() {
    for format in [Value::Null, json!({"type":"text"})] {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model":"m", "messages":[{"role":"assistant","content":"Partial"}],
            "response_format":format, "continue_final_message":true,
            "separate_reasoning":false
        }))
        .unwrap();
        assert!(process_with_derived_profile(
            &request,
            &json_renderer(),
            None,
            MediaPartOrder::MediaFirst,
        )
        .is_ok());
    }
    let mut request = prefill_request();
    request.continue_final_message = false;
    request.response_format = Some(ResponseFormat::JsonObject);
    assert!(process_with_derived_profile(
        &request,
        &json_renderer(),
        None,
        MediaPartOrder::MediaFirst,
    )
    .is_ok());
}

/// Render `request` through a mock that declares `capabilities` and
/// hands back the message list it received as JSON, so both gates are
/// observable without a checkpoint: which messages reach the template,
/// whether a generation prompt was requested, and whether tool-call
/// `arguments` arrive as written.
fn render_with(capabilities: RendererCapabilities, request: &ChatCompletionRequest) -> Value {
    let tokenizer = llm_tokenizer::MockTokenizer::new()
        .with_renderer_capabilities(capabilities)
        .with_json_chat_template();
    let (processed, _) =
        process_with_derived_profile(request, &tokenizer, None, MediaPartOrder::MediaFirst)
            .unwrap();
    // The default `apply_chat_template_with_encoding` appends the
    // assistant prefix after the rendered text, so a prefill that was
    // popped shows up as a suffix on the JSON document.
    let split = processed.text.rfind('}').unwrap() + 1;
    let (rendered, suffix) = processed.text.split_at(split);
    let mut value: Value = serde_json::from_str(rendered).unwrap();
    value["assistant_prefix"] = json!(suffix);
    value
}

const NATIVE_CONTINUATION: RendererCapabilities = RendererCapabilities {
    media_handling: llm_tokenizer::traits::MediaHandling::Preprocess,
    enable_thinking_alias: false,
    thinking_mode_words: false,
    native_assistant_continuation: true,
    raw_tool_call_arguments: false,
    tool_call_arguments_policies: ToolCallArgumentsPolicies::uniform(
        ToolCallArgumentsPolicy::StrictJson,
    ),
    leading_system_only: false,
    json_requires_separate_reasoning: false,
    json_requires_empty_assistant_prefix: false,
};
const RAW_ARGUMENTS: RendererCapabilities = RendererCapabilities {
    media_handling: llm_tokenizer::traits::MediaHandling::Preprocess,
    enable_thinking_alias: false,
    thinking_mode_words: false,
    native_assistant_continuation: false,
    raw_tool_call_arguments: true,
    tool_call_arguments_policies: ToolCallArgumentsPolicies::uniform(
        ToolCallArgumentsPolicy::StrictJson,
    ),
    leading_system_only: false,
    json_requires_separate_reasoning: false,
    json_requires_empty_assistant_prefix: false,
};

/// Without the capability the trailing assistant message is popped and its
/// content is appended after a generation prompt; with it the message
/// stays in the list and no generation prompt is requested (the renderer
/// continues the turn itself).
#[test]
fn native_continuation_keeps_the_trailing_assistant_message_instead_of_prefixing_it() {
    let request = prefill_request();

    let default = render_with(Default::default(), &request);
    assert_eq!(default["messages"].as_array().unwrap().len(), 1);
    assert_eq!(default["messages"][0]["role"], "user");
    assert_eq!(default["add_generation_prompt"], json!(true));
    assert_eq!(default["assistant_prefix"], json!("Sure"));

    let native = render_with(NATIVE_CONTINUATION, &request);
    assert_eq!(native["messages"].as_array().unwrap().len(), 2);
    assert_eq!(native["messages"][1]["role"], "assistant");
    assert_eq!(native["messages"][1]["content"], "Sure");
    assert_eq!(native["add_generation_prompt"], json!(false));
    assert_eq!(native["assistant_prefix"], json!(""));
}

/// `add_generation_prompt: false` renders the conversation without a
/// generation header; absent, the header is rendered as before. A continued
/// final message keeps its own rule: no header natively, the emulation's
/// header and prefix otherwise, whatever the field says.
#[test]
fn add_generation_prompt_false_renders_the_conversation_without_a_header() {
    let request = |fields: Value| -> ChatCompletionRequest {
        let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "Hello"}]});
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    };
    let closed = render_with(
        Default::default(),
        &request(json!({"add_generation_prompt": false})),
    );
    assert_eq!(closed["add_generation_prompt"], json!(false));
    assert_eq!(closed["messages"].as_array().unwrap().len(), 1);
    let open = render_with(Default::default(), &request(json!({})));
    assert_eq!(open["add_generation_prompt"], json!(true));

    let pair = request(json!({
        "continue_final_message": true,
        "add_generation_prompt": false,
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Sure"}
        ]
    }));
    let emulated = render_with(Default::default(), &pair);
    assert_eq!(emulated["add_generation_prompt"], json!(true));
    assert_eq!(emulated["assistant_prefix"], json!("Sure"));
    let native = render_with(NATIVE_CONTINUATION, &pair);
    assert_eq!(native["add_generation_prompt"], json!(false));
    assert_eq!(native["messages"].as_array().unwrap().len(), 2);
}

/// Through a Jinja template: without the header the prompt ends at the last
/// turn's end marker; with it (the field absent) the assistant header follows.
/// The rendered prompt reports which, for the reasoning decisions. A
/// `chat_template_kwargs` entry of that name does not override the request's
/// field (the render context keeps the field's value), so the header stays
/// and is reported as such.
#[test]
fn jinja_template_renders_no_header_when_add_generation_prompt_is_false() {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(HEADER_TEMPLATE.to_string())
        .unwrap();
    let render = |add_generation_prompt: Value| {
        let mut body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "Hello."}],
            "add_generation_prompt": add_generation_prompt
        });
        if let Some(kwargs) = add_generation_prompt.get("chat_template_kwargs") {
            body["chat_template_kwargs"] = kwargs.clone();
            body["add_generation_prompt"] = Value::Null;
        }
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        process_with_derived_profile(&request, &tokenizer, None, MediaPartOrder::MediaFirst)
            .unwrap()
            .0
    };
    let closed = render(json!(false));
    assert_eq!(closed.text, "<|turn|>user<|body|>Hello.<|end|>");
    assert!(!closed.generation_prompt);
    let open = render(Value::Null);
    assert_eq!(
        open.text,
        "<|turn|>user<|body|>Hello.<|end|><|turn|>assistant"
    );
    assert!(open.generation_prompt);
    let by_kwargs = render(json!({"chat_template_kwargs": {"add_generation_prompt": false}}));
    assert_eq!(
        by_kwargs.text,
        "<|turn|>user<|body|>Hello.<|end|><|turn|>assistant"
    );
    assert!(by_kwargs.generation_prompt);
}

/// The rendered prompt reports whether it carries the generation header, as
/// the reasoning decisions read it: the header the request asked for, none
/// under `add_generation_prompt: false`, none for a natively continued
/// message, and the emulation's header (the message's text after it)
/// otherwise.
#[test]
fn the_rendered_prompt_reports_its_generation_header() {
    let processed = |capabilities: RendererCapabilities, body: Value| -> ProcessedMessages {
        let tokenizer = llm_tokenizer::MockTokenizer::new()
            .with_renderer_capabilities(capabilities)
            .with_json_chat_template();
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        process_with_derived_profile(&request, &tokenizer, None, MediaPartOrder::MediaFirst)
            .unwrap()
            .0
    };
    let hello = json!({"model": "m", "messages": [{"role": "user", "content": "Hello"}]});
    assert!(processed(Default::default(), hello.clone()).generation_prompt);
    let mut closed = hello;
    closed["add_generation_prompt"] = json!(false);
    assert!(!processed(Default::default(), closed).generation_prompt);
    let pair = json!({
        "model": "m",
        "continue_final_message": true,
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Sure"}
        ]
    });
    let native = processed(NATIVE_CONTINUATION, pair.clone());
    assert!(native.continued_final_message);
    assert!(!native.generation_prompt);
    let emulated = processed(Default::default(), pair);
    assert!(!emulated.continued_final_message);
    assert!(emulated.generation_prompt);
}

/// A text-rendered prompt reaches the tokenizer with each rendered marker
/// already rewritten to its anchor; without placeholders it is left alone.
/// The mock's JSON template writes no marker, so the one here is typed.
#[test]
fn rendered_markers_are_anchored_before_tokenizing() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "https://a/v.mp4"}},
            {"type": "text", "text": "What happens in <video>?"}
        ]}]
    }))
    .unwrap();
    let tokenizer = llm_tokenizer::MockTokenizer::new()
        .with_content_format(ChatTemplateContentFormat::OpenAI)
        .with_json_chat_template();
    let mut placeholders = PlaceholderTokens::default();
    placeholders.insert(Modality::Video, "<SPECIAL_30>".to_string());
    placeholders.add_rendered_marker("<video>".to_string(), "<SPECIAL_30>".to_string());
    let render = |placeholders| {
        process_with_derived_profile(
            &request,
            &tokenizer,
            placeholders,
            MediaPartOrder::MediaFirst,
        )
        .unwrap()
        .0
        .text
    };
    let anchored = render(Some(&placeholders));
    assert!(anchored.contains("<SPECIAL_30>") && !anchored.contains("<video>"));
    assert!(render(None).contains("<video>"));
}

/// A tekken vocabulary whose template takes one string per message. `[IMG]` is the control 10.
pub(crate) fn tekken_with_string_template() -> llm_tokenizer::TiktokenTokenizer {
    use base64::{engine::general_purpose::STANDARD, Engine as _};

    const PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let vocab: Vec<Value> = (0u8..=255)
        .map(|byte| json!({"rank": byte, "token_bytes": STANDARD.encode([byte])}))
        .collect();
    let controls = [
        (0, "<unk>"),
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (10, "[IMG]"),
    ]
    .map(|(rank, text)| json!({"rank": rank, "token_str": text, "is_control": true}));
    let file = json!({
        "config": {
            "pattern": PATTERN,
            "num_vocab_tokens": vocab.len(),
            "default_vocab_size": 267,
            "default_num_special_tokens": 11,
            "version": "v13",
        },
        "vocab": vocab,
        "special_tokens": controls,
    });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tekken.json");
    std::fs::write(&path, file.to_string()).unwrap();
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}\
         [INST]{{ m['content'] }}[/INST]{% else %}{{ m['content'] }}{% endif %}{% endfor %}",
    )
    .unwrap();
    llm_tokenizer::TiktokenTokenizer::from_tekken_file(&path).unwrap()
}

/// The ids the tokenize step sends for a rendered prompt.
pub(crate) fn prompt_ids(
    tokenizer: &dyn Tokenizer,
    text: &str,
    encoding: PromptEncoding,
) -> Vec<u32> {
    match encoding {
        PromptEncoding::FromText => tokenizer.encode(text, false).unwrap().token_ids().to_vec(),
        PromptEncoding::Deferred(job) => job.run().unwrap().into_token_ids(),
    }
}

#[tokio::test]
async fn a_string_template_takes_the_gateways_media_anchor_as_a_control_and_a_typed_one_as_text() {
    const INST: u32 = 3;
    const INST_END: u32 = 4;
    const IMG: u32 = 10;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tekken_with_string_template());
    assert_eq!(
        tokenizer.chat_template_content_format(),
        ChatTemplateContentFormat::String
    );
    let placeholders = placeholders(&[(Modality::Image, "[IMG]")]);
    let image = json!({"type": "image_url", "image_url": {"url": "https://a/i.png"}});
    let typed = json!({"type": "text", "text": "what is [IMG]?"});
    for (order, parts, controls, prompt) in [
        (
            MediaPartOrder::MediaFirst,
            json!([typed, image]),
            vec![[INST, IMG]],
            "[INST][IMG]\nwhat is [IMG]?[/INST]",
        ),
        (
            MediaPartOrder::Authored,
            json!([image, typed, image]),
            vec![[INST, IMG], [IMG, INST_END]],
            "[INST][IMG]\nwhat is [IMG]?\n[IMG][/INST]",
        ),
        (
            MediaPartOrder::MediaFirst,
            json!([typed]),
            vec![],
            "[INST]what is [IMG]?[/INST]",
        ),
    ] {
        let request: Arc<ChatCompletionRequest> = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "No [IMG] here."},
                {"role": "user", "content": parts}
            ]
        }))
        .map(Arc::new)
        .unwrap();
        let of_bindings =
            process_with_derived_profile(&request, &*tokenizer, Some(&placeholders), order)
                .unwrap();
        let (processed, encoding, _) = render_chat_blocking(
            &request,
            &mut request_as_rendered(&request),
            &tokenizer,
            Some(&placeholders),
            order,
            ProviderProfile::Generic,
            None,
            &CallTurns::default,
            &|| false,
            &|| false,
            || (CallTurns::default, || false, || false),
        )
        .await
        .unwrap();
        for (route, (processed, encoding)) in
            [("bindings", of_bindings), ("chat", (processed, encoding))]
        {
            assert!(processed.text.ends_with(prompt), "{}", processed.text);
            let ids = prompt_ids(&*tokenizer, &processed.text, encoding);
            let images = ids.iter().filter(|&&id| id == IMG).count();
            assert_eq!(images, controls.len(), "{route}: {prompt}");
            for control in &controls {
                assert!(
                    ids.windows(2).any(|pair| pair == control),
                    "{route}: no {control:?} in {ids:?}"
                );
            }
        }
    }
}

/// A template that refuses a turn of several calls, as Llama 3.1's does.
pub(crate) const ONE_CALL_TEMPLATE: &str = "{% for m in messages %}{% if m.tool_calls %}\
     {% if m.tool_calls | length != 1 %}{{ raise_exception('single tool-calls at once') }}{% endif %}\
     <call>{{ m.tool_calls[0].function.name }}{% else %}<{{ m.role }}>{{ m.content }}{% endif %}\
     {% endfor %}";

#[test]
fn a_turn_of_several_calls_reaches_a_template_that_refuses_it_as_one_message_a_call() {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(ONE_CALL_TEMPLATE.to_string())
        .unwrap();
    let media = placeholders(&[(Modality::Image, "<image>")]);
    let render = |messages: Value, continued: bool| {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m", "messages": messages, "continue_final_message": continued,
            "add_generation_prompt": !continued,
        }))
        .unwrap();
        let order = MediaPartOrder::MediaFirst;
        process_with_derived_profile(&request, &tokenizer, Some(&media), order)
            .map(|(processed, _)| processed.text)
    };
    let call = |id: &str, name: &str| json!({"id": id, "type": "function", "function": {"name": name, "arguments": "{}"}});
    let turn = |text: Option<&str>| json!({"role": "assistant", "content": text, "tool_calls": [call("a", "f"), call("b", "g")]});
    let result =
        |id: &str, content: Value| json!({"role": "tool", "tool_call_id": id, "content": content});
    let image = json!({"type": "image_url", "image_url": {"url": "https://a/i.png"}});
    let user = json!({"role": "user", "content": [{"type": "text", "text": "hi"}, image]});
    let (of_f, of_g) = (result("a", json!("of f")), result("b", json!("of g")));

    let served = "<user><image>\nhi<call>f<tool>of f<call>g<tool>of g";
    assert_eq!(
        render(json!([user, turn(None), of_g, of_f]), false).unwrap(),
        served
    );
    let answer = json!({"role": "assistant", "content": "The answer is"});
    let continued = render(json!([user, turn(None), of_f, of_g, answer]), true).unwrap();
    assert!(continued.starts_with(served), "{continued}");
    assert!(continued.ends_with("The answer is"), "{continued}");

    // The text of a turn of several calls that is itself continued stays last.
    let continued = render(json!([user, turn(Some("The answer is"))]), true).unwrap();
    assert!(continued.ends_with("The answer is"), "{continued}");
    // An image in a result of the multi-call turn stays whole; an image in an earlier single-call
    // result does not block splitting a later text-only multi-call turn.
    let refused = render(
        json!([user, turn(None), result("a", json!([image])), of_g]),
        false,
    );
    let refusal = refused.unwrap_err();
    assert!(refusal.contains("single tool-calls at once"), "{refusal}");
    // An intervening assistant message detaches a multi-call turn's results, so it stays whole.
    let detached = render(
        json!([
            user,
            turn(None),
            {"role": "assistant", "content": "Let me check."},
            result("b", json!([image])),
            of_f
        ]),
        false,
    )
    .unwrap_err();
    assert!(detached.contains("single tool-calls at once"), "{detached}");
    // A second result for the same call outside the adjacent tool run also stays whole.
    let repeated = render(
        json!([
            user,
            turn(None),
            result("a", json!("first")),
            {"role": "user", "content": "more"},
            result("a", json!("second"))
        ]),
        false,
    )
    .unwrap_err();
    assert!(repeated.contains("single tool-calls at once"), "{repeated}");
    // A later turn that reissues the same call id does not block splitting the earlier turn.
    let reused = json!({"role": "assistant", "content": null, "tool_calls": [call("a", "e")]});
    assert_eq!(
        render(
            json!([
                user,
                turn(None),
                of_f,
                of_g,
                reused,
                result("a", json!("reissued"))
            ]),
            false,
        )
        .unwrap(),
        "<user><image>\nhi<call>f<tool>of f<call>g<tool>of g<call>e<tool>reissued"
    );
    // Missing or repeated results inside the adjacent run still split cleanly.
    assert_eq!(
        render(json!([user, turn(None), of_f]), false).unwrap(),
        "<user><image>\nhi<call>f<tool>of f<call>g"
    );
    assert_eq!(
        render(
            json!([
                user,
                turn(None),
                result("a", json!("first")),
                result("a", json!("second")),
                of_g
            ]),
            false,
        )
        .unwrap(),
        "<user><image>\nhi<call>f<tool>first<tool>second<call>g<tool>of g"
    );
    let one_call = json!({"role": "assistant", "content": null, "tool_calls": [call("x", "e")]});
    // A result of an earlier turn or an unknown id inside the run keeps the turn whole (400).
    let second_turn = json!({"role": "assistant", "content": null, "tool_calls": [call("c", "h"), call("d", "k")]});
    for foreign in [
        json!([
            user,
            one_call,
            turn(None),
            result("x", json!("of e")),
            of_f,
            of_g
        ]),
        json!([user, turn(None), result("z", json!("unknown")), of_f, of_g]),
        json!([
            user,
            turn(None),
            of_g,
            {"role": "user", "content": "next"},
            reused,
            second_turn,
            result("a", json!("of e")),
            result("c", json!("of h")),
            result("d", json!("of k"))
        ]),
    ] {
        let err = render(foreign, false).unwrap_err();
        assert!(err.contains("single tool-calls at once"), "{err}");
    }
    assert_eq!(
        render(
            json!([
                user,
                one_call,
                result("x", json!([image])),
                turn(None),
                of_g,
                of_f
            ]),
            false,
        )
        .unwrap(),
        "<user><image>\nhi<call>e<tool><image><call>f<tool>of f<call>g<tool>of g"
    );

    // Splitting follows the request's own declared tools.
    let tools_only = "{% for m in messages %}{% if m.tool_calls %}\
         {% if tools and m.tool_calls | length != 1 %}{{ raise_exception('single tool-calls at once') }}{% endif %}\
         <call>{% for c in m.tool_calls %}{{ c.function.name }}{% endfor %}\
         {% else %}<{{ m.role }}>{{ m.content }}{% endif %}{% endfor %}";
    tokenizer.set_chat_template(tools_only.to_string()).unwrap();
    let plain_user = json!({"role": "user", "content": "hi"});
    let with_tools = |tools: Option<Value>| {
        let mut body = json!({"model": "m", "messages": [plain_user, turn(None), of_g, of_f]});
        if let Some(tools) = tools {
            body["tools"] = tools;
        }
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        process_with_derived_profile(&request, &tokenizer, None, MediaPartOrder::MediaFirst)
            .map(|(processed, _)| processed.text)
    };
    assert_eq!(
        with_tools(None).unwrap(),
        "<user>hi<call>fg<tool>of g<tool>of f"
    );
    assert_eq!(
        with_tools(Some(json!([]))).unwrap(),
        "<user>hi<call>fg<tool>of g<tool>of f"
    );
    let declared =
        json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]);
    assert_eq!(
        with_tools(Some(declared)).unwrap(),
        "<user>hi<call>f<tool>of f<call>g<tool>of g"
    );
}

/// An assistant turn that opens with a header the generation prompt
/// lacks: the continued text must follow the header.
const HEADER_TEMPLATE: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}{{- '<|turn|>assistant<|to|>user<|body|>' + m.content + '<|end|>' -}}
{%- else -%}{{- '<|turn|>' + m.role + '<|body|>' + m.content + '<|end|>' -}}{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|turn|>assistant' -}}{%- endif -%}";

/// A Jinja template continues the trailing assistant message inside the
/// turn it renders for it, as transformers does.
#[test]
fn jinja_template_continues_inside_the_assistant_turn() {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(HEADER_TEMPLATE.to_string())
        .unwrap();
    let (processed, _) = process_with_derived_profile(
        &prefill_request(),
        &tokenizer,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(
        processed.text,
        "<|turn|>user<|body|>Hello<|end|><|turn|>assistant<|to|>user<|body|>Sure"
    );
    assert!(processed.continued_final_message);
}

/// Under the OpenAI content format the popped assistant message keeps its
/// parts, so the prefill is their text.
#[test]
fn parts_valued_prefill_reaches_the_render_call_under_openai_content_format() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "continue_final_message": true,
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Sure"},
                {"type": "text", "text": "!"}
            ]}
        ]
    }))
    .unwrap();
    let tokenizer = llm_tokenizer::MockTokenizer::new()
        .with_content_format(ChatTemplateContentFormat::OpenAI)
        .with_json_chat_template();
    let (processed, _) =
        process_with_derived_profile(&request, &tokenizer, None, MediaPartOrder::MediaFirst)
            .unwrap();
    let (rendered, prefix) = processed
        .text
        .split_at(processed.text.rfind('}').unwrap() + 1);
    let rendered: Value = serde_json::from_str(rendered).unwrap();
    assert_eq!(rendered["messages"].as_array().unwrap().len(), 1);
    assert_eq!(rendered["add_generation_prompt"], json!(true));
    assert_eq!(prefix, "Sure!");
}

/// A tool definition carries whatever the client wrote beyond name,
/// description, parameters and strict (the `response` schema of a BFCL
/// tool); the template renders the tool object as given, so the typed
/// request hands it on whole and in the client's order.
#[test]
fn tool_fields_beyond_the_schema_reach_the_template_in_order() {
    let function = json!({
        "name": "authenticate",
        "description": "Authenticate a user.",
        "parameters": {"type": "object", "properties": {"user": {"type": "string"}}},
        "response": {"type": "dict", "properties": {"ok": {"type": "boolean"}}}
    });
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "Log me in"}],
        "tools": [{"type": "function", "function": function.clone()}]
    }))
    .unwrap();

    let rendered = render_with(Default::default(), &request);
    assert_eq!(
        rendered["tools"][0]["function"].to_string(),
        function.to_string()
    );
}

/// Without the capability a tool call's `arguments` string is parsed into
/// an object before rendering (what Transformers templates expect); with
/// it the string reaches the renderer as written, so a native renderer can
/// apply the reference's own tolerance.
#[test]
fn raw_tool_call_arguments_reach_the_renderer_as_written() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{\"city\": \"Hangzhou\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
        ]
    }))
    .unwrap();

    let parsed = render_with(Default::default(), &request);
    assert_eq!(
        parsed["messages"][1]["tool_calls"][0]["function"]["arguments"],
        json!({"city": "Hangzhou"})
    );

    let raw = render_with(RAW_ARGUMENTS, &request);
    assert_eq!(
        raw["messages"][1]["tool_calls"][0]["function"]["arguments"],
        json!("{\"city\": \"Hangzhou\"}")
    );
}

/// A Jinja template that writes a history call's arguments by string
/// concatenation (the DeepSeek V3 line's own templates do) tells the
/// gateway through its renderer capabilities, and the arguments reach it
/// as the request sent them, spelling and all; a template that serializes
/// the object gets the object, as before.
#[test]
fn a_template_that_writes_the_arguments_as_text_gets_them_as_the_request_sent_them() {
    let concatenating = "{% for m in messages %}{% if m.tool_calls %}{% for t in m.tool_calls %}\
                             {{ '<call>' + t.function.name + ':' + t.function.arguments + '</call>' }}\
                             {% endfor %}{% else %}{{ m.content }}{% endif %}{% endfor %}";
    let serializing = "{% for m in messages %}{% if m.tool_calls %}{% for t in m.tool_calls %}\
                           <call>{{ t.function.name }}:{{ t.function.arguments | tojson }}</call>\
                           {% endfor %}{% else %}{{ m.content }}{% endif %}{% endfor %}";
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "Weather in Rome?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Rome\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "24"},
            {"role": "user", "content": "And Paris?"}
        ]
    }))
    .unwrap();

    let rendered = |template: &str| {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                    "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
                    "post_processor": null, "decoder": null,
                    "model": {"type": "BPE", "vocab": {"hello": 0}, "merges": []}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            json!({"chat_template": template}).to_string(),
        )
        .unwrap();
        let tok = llm_tokenizer::create_tokenizer(dir.path().to_str().unwrap()).unwrap();
        let raw = tok.renderer_capabilities().raw_tool_call_arguments;
        (
            raw,
            process_chat_messages(&request, tok.as_ref(), None)
                .unwrap()
                .text,
        )
    };

    let (raw, text) = rendered(concatenating);
    assert!(raw);
    assert_eq!(
        text,
        "Weather in Rome?<call>get_weather:{\"city\":\"Rome\"}</call>24And Paris?"
    );
    let (raw, text) = rendered(serializing);
    assert!(!raw);
    assert_eq!(
        text,
        "Weather in Rome?<call>get_weather:{\"city\": \"Rome\"}</call>24And Paris?"
    );
}

/// Tool-call `arguments` reach the template as the object the engines hand
/// theirs: a JSON text is parsed in its key order; an empty text (a call cut
/// before it wrote any argument may carry one back in history) is a call
/// without arguments; a text that is not JSON, or not an object, is an empty
/// object as well instead of a refusal that would fail every later turn of
/// the conversation; absent arguments are an empty object; an object stays.
#[test]
fn arguments_text_in_history_reaches_the_template_as_the_engines_hand_it() {
    let rendered = |arguments: Value| {
        let mut messages = vec![json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_0",
                "type": "function",
                "function": {"name": "apply_patch", "arguments": arguments}
            }]
        })];
        process_tool_call_arguments(&mut messages, ToolCallArgumentsPolicy::StrictJson);
        messages[0]["tool_calls"][0]["function"]["arguments"].take()
    };
    let parsed = rendered(json!("{\"patch\": \"x\", \"at\": 1}"));
    assert_eq!(parsed.to_string(), "{\"patch\":\"x\",\"at\":1}");
    for empty in ["", "  \n"] {
        assert_eq!(rendered(json!(empty)), json!({}), "{empty:?}");
    }
    for not_an_object in ["{", "{\"patch\": \"x\"", "[]", "42", "\"x\""] {
        assert_eq!(
            rendered(json!(not_an_object)),
            json!({}),
            "{not_an_object:?}"
        );
    }
    assert_eq!(rendered(Value::Null), json!({}));
    assert_eq!(rendered(json!({"patch": "y"})), json!({"patch": "y"}));
}

/// A history tool call whose `arguments` is the JSON object itself (a client
/// replaying the parsed call) is accepted and renders exactly as the same
/// call with the arguments as text, the shape the API documents: a template
/// gets the object either way, in the request's key order, and a renderer
/// that reads the text itself gets the object's JSON text.
#[test]
fn tool_call_arguments_sent_as_an_object_render_like_the_text() {
    let request = |arguments: Value| -> ChatCompletionRequest {
        serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": arguments}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "{\"temperature\": 18}"}
            ]
        }))
        .expect("a history tool call's arguments may be text or an object")
    };
    let as_object = request(json!({"unit": "celsius", "city": "Paris"}));
    let as_text = request(json!("{\"unit\": \"celsius\", \"city\": \"Paris\"}"));
    let arguments =
        |rendered: Value| rendered["messages"][1]["tool_calls"][0]["function"]["arguments"].clone();

    let object = arguments(render_with(Default::default(), &as_object));
    assert_eq!(
        object.to_string(),
        "{\"unit\":\"celsius\",\"city\":\"Paris\"}"
    );
    assert_eq!(object, arguments(render_with(Default::default(), &as_text)));
    assert_eq!(
        arguments(render_with(RAW_ARGUMENTS, &as_object)),
        json!("{\"unit\":\"celsius\",\"city\":\"Paris\"}")
    );
}

/// A malformed `arguments` text in history: a renderer that parses
/// `arguments` itself (K3) gets it as written and applies its own tolerance;
/// a template gets the empty object the engines hand theirs.
#[test]
fn malformed_tool_call_arguments_render_as_the_engines_render_them() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "北京天气"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"location\":\"北京\""}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "晴"}
        ]
    }))
    .unwrap();

    let template = render_with(Default::default(), &request);
    assert_eq!(
        template["messages"][1]["tool_calls"][0]["function"]["arguments"],
        json!({})
    );

    let raw = render_with(RAW_ARGUMENTS, &request);
    assert_eq!(
        raw["messages"][1]["tool_calls"][0]["function"]["arguments"],
        json!("{\"location\":\"北京\"")
    );
}

#[test]
fn deferred_renderer_gets_the_prefill_and_its_job_runs_in_the_tokenize_step() {
    let tokenizer = llm_tokenizer::MockTokenizer::new()
        .with_deferred_chat_ids(vec![7, 8, 9])
        .with_unbilled_prompt_tokens(3);
    let (processed, encoding) = process_with_derived_profile(
        &prefill_request(),
        &tokenizer,
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(
        processed.text, "user: Hello\nassistant: Sure",
        "the prefill is passed into the render call"
    );
    assert!(matches!(encoding, PromptEncoding::Deferred(_)));
    assert_eq!(
        processed.unbilled_prompt_tokens, 3,
        "the renderer's unbilled count rides along"
    );
    let (flat, _) = process_with_derived_profile(
        &prefill_request(),
        &llm_tokenizer::MockTokenizer::new(),
        None,
        MediaPartOrder::MediaFirst,
    )
    .unwrap();
    assert_eq!(flat.unbilled_prompt_tokens, 0);

    let tokenizer: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    let ids = block_on(encode_prompt_blocking(
        tokenizer,
        &mut processed.text.clone(),
        encoding,
    ))
    .unwrap();
    assert_eq!(ids.token_ids(), &[7, 8, 9]);
}

#[test]
fn a_long_decode_takes_the_offload_path_and_a_short_one_runs_inline() {
    use std::thread;

    use crate::routers::grpc::testing::thread_recording_tokenizer;

    // `block_on` polls on this thread, so an offloaded decode runs somewhere else.
    let (tokenizer, ran_on) = thread_recording_tokenizer();
    let hello = tokenizer.token_to_id("Hello").expect("mock vocab");
    let decode = |ids: Vec<u32>| {
        block_on(decode_ids_blocking(tokenizer.clone(), vec![ids], false))
            .unwrap()
            .remove(0)
    };

    let long = vec![hello; ENCODE_OFFLOAD_MIN_BYTES / size_of::<u32>()];
    let expected = tokenizer.decode(&long, false).unwrap();
    ran_on.lock().unwrap().clear();
    assert_eq!(decode(long), expected);
    let offloaded = ran_on.lock().unwrap().pop().expect("the decode ran");
    assert_ne!(
        offloaded,
        thread::current().id(),
        "a prompt of ids the size of a long text decodes off the worker thread"
    );

    assert_eq!(decode(vec![hello]), "Hello");
    let inline = ran_on.lock().unwrap().pop().expect("the decode ran");
    assert_eq!(
        inline,
        thread::current().id(),
        "a short prompt of ids decodes inline"
    );
}

#[test]
fn deferred_encode_takes_the_offload_path_for_large_prompts() {
    use std::{
        sync::Mutex,
        thread::{self, ThreadId},
    };
    // The job records the thread it ran on. `block_on` polls on this
    // thread, so an offloaded job runs somewhere else.
    let ran_on: Arc<Mutex<Option<ThreadId>>> = Arc::new(Mutex::new(None));
    let probe = {
        let ran_on = ran_on.clone();
        move || *ran_on.lock().unwrap() = Some(thread::current().id())
    };
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(
        llm_tokenizer::MockTokenizer::new()
            .with_deferred_chat_ids(vec![1, 2])
            .with_deferred_chat_probe(probe),
    );
    let render = |content: &str| {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [{"role": "user", "content": content}]
        }))
        .unwrap();
        process_with_derived_profile(&request, &*tokenizer, None, MediaPartOrder::MediaFirst)
            .unwrap()
    };
    let encode = |text: &str, encoding: PromptEncoding| {
        block_on(encode_prompt_blocking(
            tokenizer.clone(),
            &mut text.to_owned(),
            encoding,
        ))
        .unwrap()
    };

    let (processed, encoding) = render(&"x".repeat(ENCODE_OFFLOAD_MIN_BYTES * 4));
    assert!(processed.text.len() >= ENCODE_OFFLOAD_MIN_BYTES);
    assert_eq!(encode(&processed.text, encoding).token_ids(), &[1, 2]);
    let offloaded = ran_on.lock().unwrap().take().expect("the job ran");
    assert_ne!(
        offloaded,
        thread::current().id(),
        "a large deferred encode is offloaded"
    );

    let (processed, encoding) = render("hi");
    assert!(processed.text.len() < ENCODE_OFFLOAD_MIN_BYTES);
    encode(&processed.text, encoding);
    let inline = ran_on.lock().unwrap().take().expect("the job ran");
    assert_eq!(
        inline,
        thread::current().id(),
        "a small deferred encode runs inline"
    );
}

#[test]
fn a_conversation_of_a_few_kilobytes_is_encoded_on_the_request_thread() {
    use std::{
        sync::Mutex,
        thread::{self, ThreadId},
    };
    // The job records the thread it ran on; `block_on` polls on this thread.
    let ran_on: Arc<Mutex<Option<ThreadId>>> = Arc::new(Mutex::new(None));
    let probe = {
        let ran_on = ran_on.clone();
        move || *ran_on.lock().unwrap() = Some(thread::current().id())
    };
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(
        llm_tokenizer::MockTokenizer::new()
            .with_deferred_chat_ids(vec![1, 2])
            .with_deferred_chat_probe(probe),
    );
    // A system prompt and two rounds of a conversation, about five kilobytes
    // rendered: the shape of an ordinary multi-turn request, well above the
    // old 512-byte threshold and below the one that protects the runtime.
    let paragraph = |seed: usize| {
        (0..350)
            .map(|i| format!("w{}", (seed * 7 + i * 13) % 97))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "system", "content": paragraph(1)},
            {"role": "user", "content": paragraph(2)},
            {"role": "assistant", "content": paragraph(3)},
            {"role": "user", "content": paragraph(4)}
        ]
    }))
    .unwrap();
    let (processed, encoding) =
        process_with_derived_profile(&request, &*tokenizer, None, MediaPartOrder::MediaFirst)
            .unwrap();
    assert!(
        processed.text.len() > 4 * 1024 && processed.text.len() < ENCODE_OFFLOAD_MIN_BYTES,
        "the rendered conversation is a few kilobytes ({} bytes), under the threshold",
        processed.text.len()
    );
    block_on(encode_prompt_blocking(
        tokenizer.clone(),
        &mut processed.text.clone(),
        encoding,
    ))
    .unwrap();
    let ran = ran_on.lock().unwrap().take().expect("the job ran");
    assert_eq!(
        ran,
        thread::current().id(),
        "a conversation of a few kilobytes is encoded on the thread that holds the request, \
         not handed to the blocking pool"
    );
}

#[test]
fn a_batch_encodes_in_place_up_to_the_bound_and_the_rest_on_the_pool() {
    use std::thread;

    use crate::routers::grpc::testing::thread_recording_tokenizer;

    // `block_on` polls on this thread, so an encode in place runs here and an
    // offloaded one somewhere else.
    let (tokenizer, ran_on) = thread_recording_tokenizer();
    let here = thread::current().id();
    let batch = |mut texts: Vec<String>| {
        block_on(encode_texts_blocking(tokenizer.clone(), &mut texts, false)).unwrap();
        std::mem::take(&mut *ran_on.lock().unwrap())
    };

    // Sixty-four prompts of twelve kibibytes, the shape of a completion batch:
    // each alone is under the bound, the batch is forty times over it.
    let long = "word ".repeat(12 * 1024 / 5);
    assert!(long.len() < ENCODE_OFFLOAD_MIN_BYTES && 2 * long.len() > ENCODE_OFFLOAD_MIN_BYTES);
    let threads = batch(vec![long; 64]);
    assert_eq!(threads.len(), 64, "every prompt of the batch is encoded");
    assert_eq!(
        threads.iter().filter(|t| **t == here).count(),
        1,
        "one prompt of the batch fits the bound in place; the other sixty-three go to the pool"
    );

    // Sixty-four short prompts, under the bound in total, all stay in place.
    let threads = batch(vec!["hello there".to_string(); 64]);
    assert_eq!(threads.len(), 64);
    assert!(
        threads.iter().all(|t| *t == here),
        "a batch under the bound in total is encoded on the thread that holds the request"
    );
}

/// An input under the break-even size never takes the pool: once a call's
/// share is spent it yields the worker and starts the next share, whether the
/// call awaits its inputs one by one (a tokenize call of many short texts)
/// or joins them, where the join runs about one share per poll pass.
#[test]
fn short_inputs_after_a_spent_share_stay_in_place_and_yield_instead() {
    use std::{
        pin::Pin,
        task::{Context, Poll},
        thread,
    };

    use crate::routers::grpc::testing::thread_recording_tokenizer;

    /// The polls a future took to complete: one per yield of the call.
    struct Polls<F>(Pin<Box<F>>, usize);
    impl<F: Future> Future for Polls<F> {
        type Output = (F::Output, usize);
        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            self.1 += 1;
            match self.0.as_mut().poll(cx) {
                Poll::Ready(output) => Poll::Ready((output, self.1)),
                Poll::Pending => Poll::Pending,
            }
        }
    }

    let (tokenizer, ran_on) = thread_recording_tokenizer();
    let here = thread::current().id();
    let spends_the_share = "word ".repeat((ENCODE_OFFLOAD_MIN_BYTES - 512) / 5);
    let short = "word ".repeat(20); // 100 bytes, under the break-even size
    let mut texts = vec![short; 2_000]; // 200 KB in all: twelve shares and a bit

    // One by one, as the tokenize loop awaits them.
    let mut budget = InPlaceBudget::default();
    block_on(async {
        encode_blocking_in_batch(tokenizer.clone(), &spends_the_share, false, &mut budget)
            .await
            .unwrap();
        for text in &texts {
            encode_blocking_in_batch(tokenizer.clone(), text, false, &mut budget)
                .await
                .unwrap();
        }
    });
    let threads = std::mem::take(&mut *ran_on.lock().unwrap());
    assert_eq!(threads.len(), 2_001);
    assert!(
        threads.iter().all(|t| *t == here),
        "a short input is never sent to the pool, spent share or not"
    );

    // As one call's batch, placed in one pass.
    let ((), polls) = block_on(Polls(
        Box::pin(async {
            encode_texts_blocking(tokenizer.clone(), &mut texts, false)
                .await
                .unwrap();
        }),
        0,
    ));
    let threads = std::mem::take(&mut *ran_on.lock().unwrap());
    assert_eq!(
        threads.len(),
        2_000,
        "each input of the batch is encoded exactly once"
    );
    assert!(threads.iter().all(|t| *t == here));
    assert!(
        (12..=16).contains(&polls),
        "the batch runs about one share of short inputs per pass and yields between passes: {polls} passes"
    );
}

/// A batch lends each text it places on the pool to its job and takes it
/// back: the calling thread allocates no copy of a text, and every text comes
/// back whole.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_batch_lends_its_pooled_texts_and_takes_them_back() {
    use crate::routers::grpc::testing::{bytes_allocated_during, thread_recording_tokenizer};

    let (tokenizer, ran_on) = thread_recording_tokenizer();
    // Sixteen prompts of a quarter mebibyte, each over the bound: all go to
    // the pool.
    let sent = vec!["word ".repeat(256 * 1024 / 5); 16];
    let mut texts = sent.clone();
    let allocated = bytes_allocated_during(|| {
        block_on(encode_texts_blocking(tokenizer.clone(), &mut texts, false)).unwrap();
    });
    assert_eq!(ran_on.lock().unwrap().len(), 16, "every text is encoded");
    assert_eq!(texts, sent, "every text comes back whole");
    let total: usize = sent.iter().map(String::len).sum();
    assert!(
        allocated < total as u64 / 16,
        "{allocated} bytes allocated for a batch of {total} bytes of text"
    );
}

#[test]
fn public_entry_point_keeps_the_flat_text_for_a_deferred_renderer() {
    let tokenizer = llm_tokenizer::MockTokenizer::new().with_deferred_chat_ids(vec![7]);
    let processed = process_chat_messages(&prefill_request(), &tokenizer, None).unwrap();
    assert_eq!(processed.text, "user: Hello\nassistant: Sure");
}

/// A model nobody serves is a 404; a served model whose tokenizer is
/// still loading is a 503 with a `Retry-After`, marked as reported so it
/// logs once; a served model without a tokenizer when the gateway does
/// not load tokenizers itself is a 500.
#[test]
fn a_missing_tokenizer_is_a_404_a_503_while_it_loads_or_a_500_without_autoload() {
    assert_eq!(
        missing_tokenizer_response("stage", "nonexistent-model", false, true, None).status(),
        http::StatusCode::NOT_FOUND
    );
    let not_ready = missing_tokenizer_response("stage", "served-model", true, true, None);
    assert_eq!(not_ready.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&not_ready),
        TOKENIZER_NOT_READY_CODE
    );
    assert_eq!(
        not_ready
            .headers()
            .get(RETRY_AFTER)
            .and_then(|value| value.to_str().ok()),
        Some("1")
    );
    assert!(not_ready.extensions().get::<ReportedRefusal>().is_some());
    assert_eq!(
        missing_tokenizer_response("stage", "served-model", true, false, None).status(),
        http::StatusCode::INTERNAL_SERVER_ERROR
    );
}

/// A served model whose tokenizer load was skipped or failed for good is
/// a 503 of its own code without a `Retry-After`, marked as reported,
/// whether or not the gateway loads tokenizers itself; the message names
/// the reason class, never the path or the error.
#[tokio::test]
async fn a_served_model_whose_tokenizer_load_failed_is_a_503_without_retry_after() {
    let failed = TokenizerLoadFailure::Failed(
        "Workflow failed at step load_tokenizer: File not found: /models/secret".to_string(),
    );
    for (failure, autoload, reason) in [
        (&TokenizerLoadFailure::NoSource, true, "no tokenizer source"),
        (
            &TokenizerLoadFailure::Removed,
            true,
            "the tokenizer was removed",
        ),
        (&failed, true, "the load failed"),
        (&failed, false, "the load failed"),
    ] {
        let response =
            missing_tokenizer_response("stage", "served-model", true, autoload, Some(failure));
        assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            error::extract_error_code_from_response(&response),
            TOKENIZER_LOAD_FAILED_CODE
        );
        assert!(response.headers().get(RETRY_AFTER).is_none());
        assert!(response.extensions().get::<ReportedRefusal>().is_some());
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let message = String::from_utf8_lossy(&body);
        assert!(message.contains("served-model"), "{message}");
        assert!(message.contains(reason), "{message}");
        assert!(!message.contains("/models/secret"), "{message}");
    }
}

/// One table for both completion paths: the API's words and the engines'
/// own signals pass, as a word or as a JSON `type`; anything else is
/// "stop"; a local stop beats all.
#[test]
fn the_completion_finish_reason_is_one_table() {
    for (local_stop, engine, expected) in [
        (false, "", "stop"),
        (false, "stop", "stop"),
        (false, "length", "length"),
        (false, "content_filter", "content_filter"),
        (false, r#"{"type":"stop"}"#, "stop"),
        (false, r#"{"type":"length","length":7}"#, "length"),
        (false, r#"{"type":"content_filter"}"#, "content_filter"),
        (false, r#"{"type":"abort"}"#, "abort"),
        (false, "abort", "abort"),
        (false, "error", "error"),
        (false, "failed", "failed"),
        (false, "repetition", "repetition"),
        (false, r#"{"type":"timeout"}"#, "stop"),
        (false, "whatever", "stop"),
        (true, "length", "stop"),
    ] {
        assert_eq!(
            completion_finish_reason(local_stop, engine),
            expected,
            "local_stop={local_stop} engine={engine:?}"
        );
    }
}

/// `resolve_template_thinking` with the profile the request's model derives,
/// as the preparation stage carries it.
fn resolved_template_thinking(request: &ChatCompletionRequest) -> Option<bool> {
    resolve_template_thinking(request, ProviderProfile::for_model(&request.model))
}

/// The render reads the profile the stage carries, not one derived again
/// from the model: a profile that hands the template an effort differently
/// from the default one decides the kwarg whatever the model id says, and a
/// typed toggle wins under either.
#[test]
fn the_render_reads_the_carried_profile_not_the_model() {
    let effort_kwarg = |request: &ChatCompletionRequest, provider: ProviderProfile| {
        build_chat_template_kwargs(request, provider, None, |_| true, &|| false)
            .get(REASONING_EFFORT_KEY)
            .cloned()
    };
    // `none` renders as sent under the default profile and renders no effort
    // under MiniMax's; it switches thinking off under both.
    let request = effort_request(Some("none"));
    assert_eq!(
        effort_kwarg(&request, ProviderProfile::Generic),
        Some(json!("none"))
    );
    assert_eq!(effort_kwarg(&request, ProviderProfile::Minimax), None);
    assert_eq!(
        resolve_template_thinking(&request, ProviderProfile::Generic),
        Some(false)
    );
    assert_eq!(
        resolve_template_thinking(&request, ProviderProfile::Minimax),
        Some(false)
    );

    // A MiniMax model id with the default profile carried: the carried
    // profile decides, not the id.
    let mut named = effort_request(Some("none"));
    named.model = "MiniMax-M3".to_string();
    assert_eq!(
        ProviderProfile::for_model(&named.model),
        ProviderProfile::Minimax
    );
    assert_eq!(
        effort_kwarg(&named, ProviderProfile::Generic),
        Some(json!("none"))
    );
    assert_eq!(effort_kwarg(&named, ProviderProfile::Minimax), None);

    // A typed toggle wins over either profile's reading of the effort, and
    // under MiniMax no effort renders while thinking is off.
    let toggled = thinking_request(json!({"type": "disabled"}), Some("high"));
    assert_eq!(
        resolve_template_thinking(&toggled, ProviderProfile::Generic),
        Some(false)
    );
    assert_eq!(
        resolve_template_thinking(&toggled, ProviderProfile::Minimax),
        Some(false)
    );
    assert_eq!(
        effort_kwarg(&toggled, ProviderProfile::Generic),
        Some(json!("high"))
    );
    assert_eq!(effort_kwarg(&toggled, ProviderProfile::Minimax), None);
}

/// `process_chat_messages_with_placeholders` with the profile the request's
/// model derives, as the preparation stage carries it.
fn process_with_derived_profile(
    request: &ChatCompletionRequest,
    tokenizer: &dyn Tokenizer,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
) -> Result<(ProcessedMessages, PromptEncoding), String> {
    process_chat_messages_with_placeholders(
        request,
        tokenizer,
        placeholder_tokens,
        media_order,
        ProviderProfile::for_model(&request.model),
    )
    .map_err(String::from)
}

/// A tool declared without a parameter schema reaches the template with
/// `"parameters": null`, whether the request left the field out or wrote
/// `null`, as the engine's own server hands its declarations to the same
/// template; a client's own `{}` stays `{}`. The prepared tool set keeps the
/// two shapes apart as well: the second request reads the kept value.
#[test]
fn a_tool_declared_without_a_schema_reaches_the_template_with_a_null_schema() {
    let tokenizer = llm_tokenizer::MockTokenizer::new()
        .with_chat_template("{% for tool in tools %}{{ tool | tojson }};{% endfor %}")
        .expect("chat template");
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {"type": "function", "function": {"name": "absent"}},
            {"type": "function", "function": {"name": "nulled", "parameters": null}},
            {"type": "function", "function": {"name": "empty", "parameters": {}}},
        ]
    }))
    .expect("chat request");
    for pass in ["first", "second"] {
        let processed = process_chat_messages(&request, &tokenizer, None).expect(pass);
        assert_eq!(
            processed.text,
            "{\"type\": \"function\", \"function\": {\"name\": \"absent\", \"parameters\": null}};\
             {\"type\": \"function\", \"function\": {\"name\": \"nulled\", \"parameters\": null}};\
             {\"type\": \"function\", \"function\": {\"name\": \"empty\", \"parameters\": {}}};",
            "{pass} render"
        );
    }
}

/// A tokenizer that records, for every encode, the thread it ran on and the
/// address of the text it was handed: the caller's own buffer, or a copy.
struct RecordsEncodes {
    inner: llm_tokenizer::MockTokenizer,
    seen: parking_lot::Mutex<Vec<(std::thread::ThreadId, usize)>>,
    ends: EncodeEnds,
}

/// How a [`RecordsEncodes`] ends an encode it has recorded.
#[derive(Clone, Copy)]
enum EncodeEnds {
    Encoded,
    Failed,
    Panicked,
}

impl RecordsEncodes {
    fn new() -> Self {
        Self::ending(EncodeEnds::Encoded)
    }

    fn ending(ends: EncodeEnds) -> Self {
        Self {
            inner: llm_tokenizer::MockTokenizer::new(),
            seen: parking_lot::Mutex::new(Vec::new()),
            ends,
        }
    }
}

impl llm_tokenizer::traits::Encoder for RecordsEncodes {
    fn encode(&self, input: &str, add_special_tokens: bool) -> anyhow::Result<Encoding> {
        self.seen
            .lock()
            .push((std::thread::current().id(), input.as_ptr() as usize));
        match self.ends {
            EncodeEnds::Encoded => self.inner.encode(input, add_special_tokens),
            EncodeEnds::Failed => Err(anyhow::anyhow!("the encode failed")),
            EncodeEnds::Panicked => panic!("the encode panicked"),
        }
    }

    fn encode_batch(
        &self,
        inputs: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<Encoding>> {
        self.inner.encode_batch(inputs, add_special_tokens)
    }
}

impl llm_tokenizer::traits::Decoder for RecordsEncodes {
    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
        self.inner.decode(token_ids, skip_special_tokens)
    }
}

impl Tokenizer for RecordsEncodes {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn get_special_tokens(&self) -> &llm_tokenizer::traits::SpecialTokens {
        self.inner.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn a_prompt_below_the_offload_threshold_is_encoded_from_the_callers_own_text() {
    let recorder = Arc::new(RecordsEncodes::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&recorder) as Arc<dyn Tokenizer>;
    let mut short = "a".repeat(ENCODE_OFFLOAD_MIN_BYTES - 1);
    let mut long = "a".repeat(ENCODE_OFFLOAD_MIN_BYTES);
    block_on(encode_prompt_blocking(
        Arc::clone(&tokenizer),
        &mut short,
        PromptEncoding::FromText,
    ))
    .unwrap();
    block_on(encode_prompt_blocking(
        tokenizer,
        &mut long,
        PromptEncoding::FromText,
    ))
    .unwrap();
    let seen = recorder.seen.lock();
    let here = std::thread::current().id();
    assert_eq!(
        seen[0],
        (here, short.as_ptr() as usize),
        "a prompt below the threshold encodes in place, from the caller's own text, not a copy"
    );
    assert_ne!(
        seen[1].0, here,
        "a prompt at the threshold encodes on the blocking pool"
    );
    assert_eq!(
        seen[1].1,
        long.as_ptr() as usize,
        "the blocking task reads the caller's own text, lent for the encode, not a copy"
    );
    assert_eq!(
        long.len(),
        ENCODE_OFFLOAD_MIN_BYTES,
        "the lent text is the caller's again once the encode returns"
    );
}

/// A prompt the encode sends to the blocking pool is lent to it, not copied:
/// for the call the calling thread allocates a small part of the prompt's
/// length, where a copy for the task allocated all of it.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_prompt_lent_to_the_blocking_pool_is_not_copied() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let tokenizer: Arc<dyn Tokenizer> = Arc::new(RecordsEncodes::new());
    let mut prompt = "a".repeat(64 * ENCODE_OFFLOAD_MIN_BYTES);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let allocated = bytes_allocated_during(|| {
        runtime
            .block_on(encode_prompt_blocking(
                tokenizer,
                &mut prompt,
                PromptEncoding::FromText,
            ))
            .unwrap();
    });
    assert_eq!(prompt.len(), 64 * ENCODE_OFFLOAD_MIN_BYTES);
    assert!(
        allocated < prompt.len() as u64 / 16,
        "{allocated} bytes allocated on the calling thread for a prompt of {} bytes",
        prompt.len()
    );
}

#[tokio::test]
async fn a_pool_jobs_panic_text_is_logged_at_debug_only() {
    let logs = every_line();
    let quoting = "begin <= end (4 <= 2) when slicing `my private prompt`";
    let failed = tokio::task::spawn_blocking(move || std::panic::panic_any(quoting))
        .await
        .expect_err("the panic");

    assert_eq!(panicked_on_pool(&failed), POOL_JOB_PANICKED);
    assert!(logs.contain("A job on the blocking pool panicked"));
    logs.assert_only_debug_quotes("my private prompt");
}

/// A failed encode hands the lent text back beside its error; an encode that
/// panics takes the text with its task: the call answers the one fixed text
/// of a job that panicked, nothing of the panic's own, and leaves the text
/// empty.
#[test]
fn a_failed_encode_hands_the_lent_text_back_and_a_panicked_one_does_not() {
    let encode = |ends| {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(RecordsEncodes::ending(ends));
        let mut text = "a".repeat(ENCODE_OFFLOAD_MIN_BYTES);
        let error = block_on(encode_prompt_blocking(
            tokenizer,
            &mut text,
            PromptEncoding::FromText,
        ))
        .err()
        .map(|error| error.to_string());
        (error, text.len())
    };
    assert_eq!(
        encode(EncodeEnds::Failed),
        (
            Some("the encode failed".to_string()),
            ENCODE_OFFLOAD_MIN_BYTES
        )
    );
    assert_eq!(
        encode(EncodeEnds::Panicked),
        (
            Some("tokenizer task failed: the job panicked".to_string()),
            0
        )
    );
}

/// A pool call dropped while its job runs keeps the job's permit until the
/// blocking work ends: a pass ended by one input's error, or dropped by a
/// client gone, still counts its running jobs against the bound. The bound is
/// read after the drop and judged only once the job has been let go, so a
/// regression fails the test instead of hanging the runtime's shutdown on the
/// parked job.
#[test]
fn a_dropped_pool_call_holds_its_permit_until_the_blocking_work_ends() {
    static PERMITS: Semaphore = Semaphore::const_new(1);
    let (started, running) = mpsc::channel::<()>();
    let (release, released) = mpsc::channel::<()>();
    block_on(async {
        {
            let mut call = std::pin::pin!(pool_on(&PERMITS, move || {
                started.send(()).ok();
                released.recv_timeout(Duration::from_secs(10)).ok();
                anyhow::Ok(())
            }));
            // One poll takes the permit and hands the job to the blocking pool.
            assert!(futures::poll!(call.as_mut()).is_pending());
            assert!(
                running.recv_timeout(Duration::from_secs(10)).is_ok(),
                "the job started"
            );
            assert_eq!(PERMITS.available_permits(), 0);
        }
        // The future is gone while the job still runs: read the bound, then let the job end.
        let available_after_the_drop = PERMITS.available_permits();
        release.send(()).ok();
        for _ in 0..10_000 {
            if PERMITS.available_permits() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(PERMITS.available_permits(), 1, "the permit never returned");
        assert_eq!(
            available_after_the_drop, 0,
            "the permit returned before the work ended"
        );
    });
}

/// A pool call dropped while its job still waits for a thread of the
/// blocking pool takes the job off the pool: its work never runs, and its
/// permit comes back once the pool reaches the job.
#[test]
fn a_pool_call_dropped_while_its_job_waits_for_a_pool_thread_runs_nothing() {
    static PERMITS: Semaphore = Semaphore::const_new(1);
    let (runs, ran) = mpsc::channel::<()>();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        // The one thread of the pool is held, so the job waits behind it.
        let (holds, held) = mpsc::channel();
        let (go, goes) = mpsc::channel::<()>();
        let holder = tokio::task::spawn_blocking(move || {
            holds.send(()).ok();
            goes.recv_timeout(Duration::from_secs(10)).ok();
        });
        let mut is_held = false;
        for _ in 0..10_000 {
            is_held = held.try_recv().is_ok();
            if is_held {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(is_held, "the thread of the pool is held");
        {
            let mut call = std::pin::pin!(pool_on(&PERMITS, move || {
                runs.send(()).ok();
                anyhow::Ok(())
            }));
            // One poll takes the permit and hands the job to the pool, where
            // it waits for the held thread; the call is dropped there.
            assert!(futures::poll!(call.as_mut()).is_pending());
            assert_eq!(PERMITS.available_permits(), 0);
        }
        // The call is gone. The pool runs its jobs in the order they came:
        // once a later job has ended, the pool has reached the dropped one.
        go.send(()).ok();
        holder.await.unwrap();
        tokio::task::spawn_blocking(|| ()).await.unwrap();
        let permit = tokio::time::timeout(Duration::from_secs(10), PERMITS.acquire()).await;
        assert!(
            permit.is_ok(),
            "the permit of the dropped call never came back"
        );
    });
    assert!(
        ran.try_recv().is_err(),
        "the work ran for a call that had left"
    );
}

/// A chat request rendered through `template`, as the preparation stage
/// renders it: the prompt's text, or why there is none.
fn rendered(template: Option<&str>, request: Value) -> Result<String, PromptError> {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    if let Some(template) = template {
        tokenizer.set_chat_template(template.to_string()).unwrap();
    }
    let request: ChatCompletionRequest = serde_json::from_value(request).unwrap();
    process_chat_messages_with_placeholders(
        &request,
        &tokenizer,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .map(|(processed, _)| processed.text)
}

/// The status and the code of the answer to `error`.
fn answered(error: PromptError) -> (http::StatusCode, String) {
    let answer = error.answer();
    let code = error::extract_error_code_from_response(&answer).to_string();
    (answer.status(), code)
}

/// One user turn, with `kwargs` as the request's `chat_template_kwargs`.
fn one_turn_with(kwargs: Value) -> Value {
    json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": kwargs
    })
}

/// A request that continues a final assistant message whose reasoning the
/// fallback after a generation prompt would lose.
fn continuing_a_message_with_reasoning() -> Value {
    json!({
        "model": "m",
        "continue_final_message": true,
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Partial", "reasoning_content": "still thinking"}
        ]
    })
}

/// A failure that is the template's own whatever the request holds is the
/// one cause of a failed render answered in the server's class: a 500
/// `chat_template_render_failed` under the render failure's text, for a
/// template that asks for another template and for one that names a filter
/// the engine does not have. A continued message whose reasoning would be
/// lost is answered the same: the template failed before the render could
/// continue anything.
#[test]
fn a_templates_own_failure_is_answered_in_the_servers_class() {
    let includes_another = "{% include 'tools.jinja' %}";
    for (template, request) in [
        (includes_another, one_turn_with(json!({}))),
        ("{{ messages | no_such_filter }}", one_turn_with(json!({}))),
        (includes_another, continuing_a_message_with_reasoning()),
    ] {
        let error = rendered(Some(template), request).unwrap_err();
        assert!(error.is_template_failure(), "{template}: {error:?}");
        assert!(!error.is_refusal(), "{template}: {error:?}");
        assert!(
            error
                .to_string()
                .starts_with("Failed to apply chat template: Failed to render template: "),
            "{template}: {error}"
        );
        assert_eq!(
            answered(error),
            (
                http::StatusCode::INTERNAL_SERVER_ERROR,
                "chat_template_render_failed".to_string()
            ),
            "{template}"
        );
    }
}

/// A render the request can break stays the 400 `process_messages_failed` it
/// was, and is no refusal: a `chat_template_kwargs` entry under the name of
/// a function the template calls (its own `raise_exception` among them), of
/// a kind the template does not expect, or naming a template the model does
/// not have, and a conversation for which the template does not declare the
/// macro it calls. Each template is sound without the entry, or for another
/// conversation. A template that breaks on every conversation (it iterates
/// over a number) fails with the same kind of error, which the render cannot
/// tell from a request's value: it stays a 400 too, though the template is at
/// fault. So do a model with no template, a continuation the render refuses
/// because the message's reasoning would be lost, and a bare message of the
/// gateway's own checks. The template's own refusal is the request's 400.
#[test]
fn a_render_the_request_can_break_stays_a_400() {
    let still_a_400 = (
        http::StatusCode::BAD_REQUEST,
        "process_messages_failed".to_string(),
    );
    let calls_namespace = "{% set ns = namespace(found=false) %}{{ ns.found }}";
    let refuses = "{{ raise_exception('the roles must alternate') }}";
    let writes_a_date = "{{ 'Today Date: ' + date_string }}";
    let includes_fragments = "{% include fragments %}";
    let greets_hello = "{% if messages[0].content == 'hello' %}{% macro greet() %}hi there\
                        {% endmacro %}{% endif %}{{ greet() }}";

    for (template, kwargs, kind) in [
        (
            calls_namespace,
            json!({"namespace": 0}),
            "invalid operation",
        ),
        (refuses, json!({"raise_exception": 0}), "invalid operation"),
        (
            writes_a_date,
            json!({"date_string": 20_261_120}),
            "invalid operation",
        ),
        (
            "{% for part in 42 %}{{ part }}{% endfor %}",
            json!({}),
            "invalid operation",
        ),
        (
            includes_fragments,
            json!({"fragments": ["missing.jinja"]}),
            "template not found",
        ),
        (greets_hello, json!({}), "unknown function"),
    ] {
        let error = rendered(Some(template), one_turn_with(kwargs.clone())).unwrap_err();
        assert!(
            matches!(error, PromptError::Failed(_)),
            "{template} {kwargs}: {error:?}"
        );
        assert!(
            error.to_string().starts_with(&format!(
                "Failed to apply chat template: Failed to render template: {kind}: "
            )),
            "{template} {kwargs}: {error}"
        );
        assert_eq!(answered(error), still_a_400, "{template} {kwargs}");
    }
    assert_eq!(
        rendered(Some(calls_namespace), one_turn_with(json!({}))).unwrap(),
        "False"
    );
    assert_eq!(
        rendered(
            Some(includes_fragments),
            one_turn_with(json!({"fragments": []}))
        )
        .unwrap(),
        ""
    );
    assert_eq!(
        rendered(
            Some(greets_hello),
            json!({"model": "m", "messages": [{"role": "user", "content": "hello"}]})
        )
        .unwrap(),
        "hi there"
    );
    assert_eq!(
        rendered(
            Some(writes_a_date),
            one_turn_with(json!({"date_string": "20 Nov 2026"}))
        )
        .unwrap(),
        "Today Date: 20 Nov 2026"
    );

    let refused = rendered(Some(refuses), one_turn_with(json!({}))).unwrap_err();
    assert!(refused.is_refusal(), "{refused:?}");
    assert_eq!(answered(refused), still_a_400);

    let no_template = rendered(None, one_turn_with(json!({}))).unwrap_err();
    assert!(
        matches!(no_template, PromptError::Failed(_)),
        "{no_template:?}"
    );
    assert_eq!(answered(no_template), still_a_400);

    let continued = rendered(
        Some(
            "{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}\n{% endif %}\
             {% endfor %}",
        ),
        continuing_a_message_with_reasoning(),
    )
    .unwrap_err();
    assert!(matches!(continued, PromptError::Failed(_)), "{continued:?}");
    assert!(
        continued
            .to_string()
            .ends_with("its reasoning_content would be lost"),
        "{continued}"
    );
    assert_eq!(answered(continued), still_a_400);

    let bare = PromptError::from("a check of the gateway's own".to_string());
    assert_eq!(answered(bare), still_a_400);
}

/// A replayed refusal, audio reference or deprecated function call stays out
/// of the template when it is the turn's only such field, as it does beside
/// the others: the template gets the turn it would get without it.
#[test]
fn each_replayed_field_alone_stays_out_of_the_template() {
    let without: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": "Let me look."}
    ]))
    .unwrap();
    for (key, value) in [
        ("refusal", json!("I can't share that.")),
        ("audio", json!({"id": "audio_abc123"})),
        (
            "function_call",
            json!({"name": "get_weather", "arguments": "{}"}),
        ),
    ] {
        let mut turn = json!({"role": "assistant", "content": "Let me look."});
        turn[key] = value;
        let with: Vec<ChatMessage> = serde_json::from_value(json!([
            {"role": "user", "content": "What is the weather in Paris?"},
            turn
        ]))
        .unwrap();
        let replayed = serde_json::to_value(&with[1]).unwrap();
        assert!(replayed.get(key).is_some(), "{key} is replayed: {replayed}");
        for format in [
            ChatTemplateContentFormat::String,
            ChatTemplateContentFormat::OpenAI,
        ] {
            assert_eq!(
                process_content_format(&with, format, None).unwrap(),
                process_content_format(&without, format, None).unwrap(),
                "{key} {format:?}"
            );
        }
    }
}

#[test]
fn empty_tool_calls_list_is_omitted_from_the_template_turn() {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "Hi."},
            {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "user", "content": "Still there?"}
        ]
    }))
    .unwrap();
    assert_eq!(
        serde_json::to_value(&request.messages[1]).unwrap()["tool_calls"],
        json!([])
    );

    let template = "{%- for m in messages -%}<{{ m.role }}>\
        {%- if 'tool_calls' in m -%}\
        {%- if m.tool_calls -%}[{% for c in m.tool_calls %}{{ c.function.name }}{% endfor %}]\
        {%- elif m.content -%}{{ m.content }}\
        {%- else -%}[]\n{%- endif -%}\
        {%- else -%}{{ m.content }}{%- endif -%}</{{ m.role }}>{%- endfor -%}\
        {%- if add_generation_prompt -%}<assistant>{%- endif -%}";
    let mut tok =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tok.set_chat_template(template.to_string()).unwrap();
    assert_eq!(
        process_chat_messages(&request, &tok, None).unwrap().text,
        "<user>Hi.</user><assistant></assistant><user>Still there?</user><assistant>"
    );

    let tojson_template = "{%- for m in messages -%}{{ m | tojson }}{%- endfor -%}";
    tok.set_chat_template(tojson_template.to_string()).unwrap();
    let with_empty_and_reasoning: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "Hi."},
            {"role": "assistant", "content": null, "tool_calls": [], "reasoning_content": "thought"}
        ]
    }))
    .unwrap();
    let without_calls_and_reasoning: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "Hi."},
            {"role": "assistant", "content": null, "reasoning_content": "thought"}
        ]
    }))
    .unwrap();
    assert_eq!(
        process_chat_messages(&with_empty_and_reasoning, &tok, None)
            .unwrap()
            .text,
        process_chat_messages(&without_calls_and_reasoning, &tok, None)
            .unwrap()
            .text
    );

    let openai_template = "{%- for m in messages -%}<{{ m.role }}>\
        {%- if 'tool_calls' in m -%}[]{%- else -%}\
        {%- for p in m.content -%}{{ p.text }}{%- endfor -%}{%- endif -%}</{{ m.role }}>{%- endfor -%}";
    tok.set_chat_template(openai_template.to_string()).unwrap();
    assert_eq!(
        process_chat_messages(&request, &tok, None).unwrap().text,
        "<user>Hi.</user><assistant></assistant><user>Still there?</user>"
    );

    tok.set_chat_template(template.to_string()).unwrap();
    let mixed: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "Hi."},
            {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "user", "content": "Ping?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}
            ]}
        ]
    }))
    .unwrap();
    assert_eq!(
        process_chat_messages(&mixed, &tok, None).unwrap().text,
        "<user>Hi.</user><assistant></assistant><user>Ping?</user><assistant>[ping]</assistant><assistant>"
    );
}

/// A list of content parts is written in the template's format in every role
/// that takes one: under the string format each such turn reaches the
/// template as one text.
#[test]
fn content_parts_of_every_role_reach_a_string_template_as_one_text() {
    let parts = json!([
        {"type": "text", "text": "first"},
        {"type": "text", "text": "second"}
    ]);
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "system", "content": parts.clone()},
        {"role": "root", "content": parts.clone()},
        {"role": "developer", "content": parts.clone()},
        {"role": "user", "content": parts.clone()},
        {"role": "assistant", "content": parts.clone()},
        {"role": "tool", "tool_call_id": "call_1", "content": parts}
    ]))
    .unwrap();
    let turns = process_content_format(&messages, ChatTemplateContentFormat::String, None).unwrap();
    assert_eq!(turns.len(), 6);
    for turn in &turns {
        let text = turn["content"]
            .as_str()
            .unwrap_or_else(|| panic!("no text: {turn}"));
        assert!(text.contains("first") && text.contains("second"), "{turn}");
    }
}

/// A tool result of text parts alone reaches a renderer of the openai content
/// format as its parts: a template's render joins them (the tokenizer crate),
/// and a native renderer reads them by its own rule; under the string format
/// the parts are one text, joined by a newline.
#[test]
fn a_tool_result_of_text_parts_reaches_the_renderer_as_its_parts() {
    let parts = json!([
        {"type": "text", "text": "Sunny, "},
        {"type": "text", "text": "21 C"}
    ]);
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role": "user", "content": parts.clone()},
        {"role": "tool", "tool_call_id": "call_1", "content": parts},
        {"role": "tool", "tool_call_id": "call_2", "content": [
            {"type": "text", "text": "you see"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}}
        ]}
    ]))
    .unwrap();
    let turns = process_content_format(&messages, ChatTemplateContentFormat::OpenAI, None).unwrap();
    assert_eq!(turns[1]["content"][1]["text"], json!("21 C"));
    assert!(turns[0]["content"].is_array(), "{}", turns[0]);
    assert!(turns[2]["content"].is_array(), "{}", turns[2]);
    let turns =
        process_content_format(&messages[..2], ChatTemplateContentFormat::String, None).unwrap();
    assert_eq!(turns[1]["content"], json!("Sunny, \n21 C"));
}

/// A root message reaches the template with its date and its location beside
/// its content, under both content formats; a root that carries neither
/// gains no key.
#[test]
fn a_root_message_reaches_the_template_with_its_date_and_location() {
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        {
            "role": "root",
            "content": "Answer in French.",
            "current_date": "2026-03-14",
            "current_location": "Lyon, France"
        },
        {"role": "root", "content": "Be brief."},
        {"role": "user", "content": "Bonjour"}
    ]))
    .unwrap();
    for format in [
        ChatTemplateContentFormat::String,
        ChatTemplateContentFormat::OpenAI,
    ] {
        let turns = process_content_format(&messages, format, None).unwrap();
        assert_eq!(turns[0]["current_date"], json!("2026-03-14"), "{format:?}");
        assert_eq!(
            turns[0]["current_location"],
            json!("Lyon, France"),
            "{format:?}"
        );
        for key in ["current_date", "current_location"] {
            assert!(turns[1].get(key).is_none(), "{format:?}: {}", turns[1]);
        }
    }
}

/// The thought of an assistant turn with calls is handed to the template under
/// the key the model's table names for it, and only where the turn hands no
/// content: the empty text a turn without content is handed, or an empty
/// text of its own. A content the template's own test takes for one (a text
/// of blanks alone, a text) keeps the thought under the key every template
/// is handed, since such a template refuses a content beside its key. The
/// message's own fields are read first: a turn without calls, a turn without
/// a thought and a turn with a content never ask for the key, and a walk asks
/// once, however many such turns it holds.
#[test]
fn a_thought_beside_calls_takes_the_tables_key_only_where_the_turn_hands_no_content() {
    let turn = |content: Value, thought: Option<&str>, calls: bool| {
        let mut message = json!({"role": "assistant"});
        if !content.is_null() {
            message["content"] = content;
        }
        if let Some(thought) = thought {
            message["reasoning_content"] = json!(thought);
        }
        if calls {
            message["tool_calls"] = json!([{
                "id": "call_1", "type": "function",
                "function": {"name": "lookup", "arguments": "{\"q\":\"a\"}"}
            }]);
        }
        serde_json::from_value::<ChatMessage>(message).expect("an assistant message")
    };
    let asked = std::cell::Cell::new(0_usize);
    let handed = |message: ChatMessage, named: Option<&'static str>| {
        let key = || {
            asked.set(asked.get() + 1);
            CallTurns {
                thought_key: named,
                ..CallTurns::default()
            }
        };
        process_content_format_keyed(
            &[message],
            ChatTemplateContentFormat::String,
            None,
            MediaPartOrder::MediaFirst,
            &key,
            None,
            &mut Vec::new(),
            false,
        )
        .expect("the message as a template value")
        .0
        .remove(0)
    };
    let thought = "I will look it up.";

    // No content, and an empty text: the thought moves under the key.
    for content in [Value::Null, json!("")] {
        let value = handed(turn(content, Some(thought), true), Some("thinking"));
        assert_eq!(value["thinking"], thought);
        assert!(value.get("reasoning_content").is_none(), "{value}");
        assert_eq!(value["content"], "");
    }
    assert_eq!(asked.get(), 2);

    // A content by the template's own test: the thought stays where it was,
    // and the content is read before the key is asked.
    for content in [json!("  "), json!("Let me check.")] {
        let value = handed(turn(content, Some(thought), true), Some("thinking"));
        assert_eq!(value["reasoning_content"], thought);
        assert!(value.get("thinking").is_none(), "{value}");
    }
    assert_eq!(asked.get(), 2);

    // A table that names no key: the message every other model is handed.
    let value = handed(turn(Value::Null, Some(thought), true), None);
    assert_eq!(value["reasoning_content"], thought);
    assert!(value.get("thinking").is_none(), "{value}");
    assert_eq!(asked.get(), 3);

    // A turn without calls and a turn without a thought ask for no key.
    let value = handed(
        turn(json!("Paris."), Some("Easy."), false),
        Some("thinking"),
    );
    assert_eq!(value["reasoning_content"], "Easy.");
    let value = handed(turn(Value::Null, None, true), Some("thinking"));
    assert!(value.get("thinking").is_none(), "{value}");
    assert_eq!(asked.get(), 3);

    // Two such turns in one walk: the table is asked once for both.
    let asked = std::cell::Cell::new(0_usize);
    let key = || {
        asked.set(asked.get() + 1);
        CallTurns {
            thought_key: Some("thinking"),
            ..CallTurns::default()
        }
    };
    let (values, _) = process_content_format_keyed(
        &[
            turn(Value::Null, Some(thought), true),
            turn(Value::Null, Some(thought), true),
        ],
        ChatTemplateContentFormat::String,
        None,
        MediaPartOrder::MediaFirst,
        &key,
        None,
        &mut Vec::new(),
        false,
    )
    .expect("the messages as template values");
    assert!(
        values.iter().all(|value| value["thinking"] == thought),
        "{values:?}"
    );
    assert_eq!(asked.get(), 1);
}

/// A turn of several calls is handed as one message a call where the model's
/// table says its template writes the first call of a message and no other:
/// the first message keeps the thought and the content, each later one holds
/// its call and the empty content, and each tool message right behind the
/// turn follows the message of the call it names. A result that names no call
/// of the turn follows them all, and a call with no result stands alone. A
/// table that does not say so keeps the turn as one message. The walk asks
/// once, and only where a turn holds several calls.
#[test]
fn a_turn_of_several_calls_is_handed_one_call_a_message_where_the_table_says_so() {
    let call = |id: &str, name: &str| json!({"id": id, "type": "function", "function": {"name": name, "arguments": "{}"}});
    let result = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": id});
    let messages =
        |turns: Value| serde_json::from_value::<Vec<ChatMessage>>(turns).expect("chat messages");
    let asked = std::cell::Cell::new(0_usize);
    let handed = |messages: &[ChatMessage], format, one_call_a_message| {
        let table = || {
            asked.set(asked.get() + 1);
            CallTurns {
                thought_key: Some("thinking"),
                one_call_a_message,
            }
        };
        process_content_format_keyed(
            messages,
            format,
            None,
            MediaPartOrder::MediaFirst,
            &table,
            None,
            &mut Vec::new(),
            false,
        )
        .expect("the messages as template values")
        .0
    };
    // A message in short: its role, its thought, the ids of its calls, the id a result names.
    let read = |values: &[Value]| -> Vec<String> {
        values
            .iter()
            .map(|value| {
                let mut short = value["role"].as_str().unwrap_or_default().to_string();
                if let Some(thought) = value["thinking"].as_str() {
                    short.push_str(&format!(" thinking={thought}"));
                }
                for call in value["tool_calls"].as_array().into_iter().flatten() {
                    short.push_str(&format!(
                        " call={}",
                        call["id"].as_str().unwrap_or_default()
                    ));
                }
                if let Some(id) = value["tool_call_id"].as_str() {
                    short.push_str(&format!(" result={id}"));
                }
                short
            })
            .collect()
    };
    let text = ChatTemplateContentFormat::String;

    // Three calls and a thought; the results stand out of order, one names no
    // call of the turn, and one stands behind a later message.
    let history = messages(json!([
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "reasoning_content": "THOUGHT",
         "tool_calls": [call("a", "lookup"), call("b", "fetch"), call("c", "lookup")]},
        result("b"),
        result("x"),
        result("a"),
        {"role": "user", "content": "Go on"},
        result("c"),
    ]));
    let split = handed(&history, text, true);
    assert_eq!(
        read(&split),
        [
            "user",
            "assistant thinking=THOUGHT call=a",
            "tool result=a",
            "assistant call=b",
            "tool result=b",
            "assistant call=c",
            "tool result=x",
            "user",
            "tool result=c",
        ]
    );
    assert_eq!(
        split[3],
        json!({"role": "assistant", "content": "", "tool_calls": [call("b", "fetch")]})
    );
    assert_eq!(asked.get(), 1);

    // A table that does not say so: the turn stays one message, where it stood.
    assert_eq!(
        read(&handed(&history, text, false)),
        [
            "user",
            "assistant thinking=THOUGHT call=a call=b call=c",
            "tool result=b",
            "tool result=x",
            "tool result=a",
            "user",
            "tool result=c",
        ]
    );
    assert_eq!(asked.get(), 2);

    // A turn of one call asks nothing. A content stays on the first message,
    // calls with no result yet stand alone, and a later message holds the
    // empty content of the template's format.
    let pending = messages(json!([
        {"role": "assistant", "content": "One.", "tool_calls": [call("a", "lookup")]},
        result("a"),
        {"role": "assistant", "content": "Two.",
         "tool_calls": [call("b", "lookup"), call("c", "fetch")]},
    ]));
    assert_eq!(
        read(&handed(&pending[..2], text, true)),
        ["assistant call=a", "tool result=a"]
    );
    assert_eq!(asked.get(), 2);
    for (format, empty) in [
        (text, json!("")),
        (ChatTemplateContentFormat::OpenAI, json!([])),
    ] {
        let split = handed(&pending, format, true);
        assert_eq!(
            read(&split),
            [
                "assistant call=a",
                "tool result=a",
                "assistant call=b",
                "assistant call=c"
            ],
            "{format:?}"
        );
        assert_eq!(split[2]["content"], "Two.", "{format:?}");
        assert_eq!(split[3]["content"], empty, "{format:?}");
    }
    assert_eq!(asked.get(), 4);
}

/// A long turn of calls is split in one walk of its results: a call finds the
/// results that name its id without a walk of every result of the turn, so
/// the task that prepares the request is not held by the square of the turn:
/// the split reads each result once, counted. Results that name one id follow
/// its first call in their order, and a later call of that id stands alone.
#[test]
fn a_long_turn_of_calls_is_split_in_one_walk_of_its_results() {
    const CALLS: usize = 2_000;
    let call = |id: &str| json!({"id": id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}});
    let result =
        |id: &str, content: &str| json!({"role": "tool", "tool_call_id": id, "content": content});
    let split = |turns: Vec<Value>| {
        let messages =
            serde_json::from_value::<Vec<ChatMessage>>(Value::Array(turns)).expect("chat messages");
        let table = || CallTurns {
            thought_key: None,
            one_call_a_message: true,
        };
        process_content_format_keyed(
            &messages,
            ChatTemplateContentFormat::String,
            None,
            MediaPartOrder::MediaFirst,
            &table,
            None,
            &mut Vec::new(),
            false,
        )
        .expect("the messages as template values")
        .0
    };

    // One id named by two calls and by two results.
    let handed = split(vec![
        json!({"role": "assistant", "tool_calls": [call("a"), call("b"), call("a")]}),
        result("a", "first"),
        result("b", "second"),
        result("a", "third"),
    ]);
    let read: Vec<String> = handed
        .iter()
        .map(|value| match value["tool_calls"][0]["id"].as_str() {
            Some(id) => format!("call {id}"),
            None => format!("result {}", value["content"].as_str().unwrap_or_default()),
        })
        .collect();
    assert_eq!(
        read,
        [
            "call a",
            "result first",
            "result third",
            "call b",
            "result second",
            "call a",
        ]
    );

    // Many calls with their results in the reverse order: every result is read
    // once, where a walk of every result for every call reads the square.
    let id = |at: usize| format!("call_{at:05}");
    let calls: Vec<Value> = (0..CALLS).map(|at| call(&id(at))).collect();
    let mut turns = vec![json!({"role": "assistant", "tool_calls": calls})];
    turns.extend((0..CALLS).rev().map(|at| result(&id(at), "done")));
    let before = results_read();
    let handed = split(turns);
    assert_eq!(results_read() - before, CALLS as u64);
    assert_eq!(handed.len(), 2 * CALLS);
    for (at, pair) in handed.chunks(2).enumerate() {
        assert_eq!(pair[0]["tool_calls"][0]["id"], id(at));
        assert_eq!(pair[1]["tool_call_id"], id(at));
    }
}

#[test]
fn one_call_a_message_mapped_carries_index_map_and_anchors_across_splits_and_reordered_results() {
    let call = |id: &str| {
        json!({
            "id": id,
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"}
        })
    };
    let values = vec![
        json!({"role": "user", "content": "hi"}),
        json!({"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]}),
        json!({"role": "tool", "tool_call_id": "x", "content": "unmatched"}),
        json!({"role": "tool", "tool_call_id": "b", "content": "res_b"}),
        json!({"role": "tool", "tool_call_id": "a", "content": "res_a"}),
        json!({"role": "user", "content": "next"}),
    ];
    let orig_map = [Some(0), Some(1), Some(3), Some(4), Some(5), Some(6)];
    // One in the turn that is split, one in the result of `a`, which moves ahead of two others,
    // and one in the last turn.
    let mut anchors = [1, 4, 5].map(|message| ControlSpan {
        message,
        range: 0..3,
    });
    let (split, mapped) = one_call_a_message_mapped(
        values,
        ChatTemplateContentFormat::String,
        Some(&orig_map),
        &mut anchors,
    );
    assert_eq!(split[2]["content"], "res_a");
    assert_eq!(anchors.map(|anchor| anchor.message), [1, 2, 6]);
    let mapped = mapped.expect("split index map");
    assert_eq!(split.len(), mapped.len());
    assert_eq!(
        mapped,
        vec![
            Some(0),
            Some(1),
            Some(5),
            Some(1),
            Some(4),
            Some(3),
            Some(6)
        ]
    );
}

/// The arguments of an assistant turn's tool calls are parsed wherever the
/// turn's fields stand, and nothing else is touched: a turn of another role
/// that carries calls, a turn whose calls are no list and a value that is no
/// object stay as they were.
#[test]
fn tool_call_arguments_are_parsed_in_any_field_order_and_of_an_assistant_alone() {
    let call = json!({
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{\"city\":\"Paris\"}"}
    });
    let mut calls_first = serde_json::Map::new();
    calls_first.insert("tool_calls".to_string(), json!([call.clone()]));
    calls_first.insert("content".to_string(), json!("Let me look."));
    calls_first.insert("role".to_string(), json!("assistant"));
    let untouched = vec![
        json!({"role": "user", "content": "hi", "tool_calls": [call.clone()]}),
        json!({"role": "assistant", "content": "hi", "tool_calls": null}),
        json!({"role": 7, "tool_calls": [call.clone()]}),
        json!("a bare text"),
        json!(null),
    ];
    let mut messages = vec![
        Value::Object(calls_first),
        json!({"role": "assistant", "tool_calls": [call]}),
    ];
    messages.extend(untouched.iter().cloned());
    process_tool_call_arguments(&mut messages, ToolCallArgumentsPolicy::StrictJson);
    for turn in &messages[..2] {
        assert_eq!(
            turn["tool_calls"][0]["function"]["arguments"],
            json!({"city": "Paris"}),
            "{turn}"
        );
    }
    assert_eq!(&messages[2..], untouched.as_slice());
}

/// A chat request, to a model whose tool messages take tool references, that
/// declares `tools` and holds one tool message for each of `contents`.
fn tool_reference_request(tools: Vec<Value>, contents: Vec<Value>) -> ChatCompletionRequest {
    let mut messages = vec![json!({"role": "user", "content": "Find a tool"})];
    messages.extend(
        contents.into_iter().map(
            |content| json!({"role": "tool", "tool_call_id": "call_search", "content": content}),
        ),
    );
    serde_json::from_value(json!({
        "model": "glm-5.3-flash",
        "messages": messages,
        "tools": tools
    }))
    .unwrap()
}

fn function_tool(name: &str) -> Value {
    json!({"type": "function", "function": {"name": name}})
}

fn tool_reference(name: &str) -> Value {
    json!({"type": "tool_reference", "name": name})
}

/// A request reads its tool declarations for its tool references a fixed
/// number of times over, whatever the count of the references and of the
/// tool messages that hold them. Every reference names the last declared
/// tool, the order in which a scan reads the most.
#[test]
fn tool_references_read_the_declarations_a_fixed_number_of_times_over() {
    for count in [1_024usize, 4_096, 16_384] {
        let names: Vec<String> = (0..count).map(|index| format!("tool_{index:05}")).collect();
        let last = tool_reference(&names[count - 1]);
        let shapes = [
            (
                "one tool message",
                vec![Value::Array(vec![last.clone(); count])],
            ),
            ("a tool message a reference", vec![json!([last]); count]),
        ];
        for (shape, contents) in shapes {
            let tools = names.iter().map(|name| function_tool(name)).collect();
            let request = tool_reference_request(tools, contents);
            let before = declarations_read();
            assert_eq!(
                validate_chat_template_content_parts(&request, MediaListing::AsRendered),
                Ok(()),
                "{shape}, {count} references"
            );
            let read = declarations_read() - before;
            let bound = (SCANNED_TOOL_REFERENCES as u64 + 1) * count as u64;
            assert!(
                read <= bound,
                "{shape}: {count} references over {count} tools read {read} declarations, \
                 above {bound}"
            );
        }
    }
}

/// The first references of a request scan its declarations and the ones
/// behind them read the names gathered once: a reference to the first
/// declared tool reads one declaration while it scans, the first reference
/// behind the scanned ones reads every declaration once, and no reference
/// behind that one reads any. A request with no reference reads none.
#[test]
fn the_scanned_tool_references_end_at_their_count() {
    const TOOLS: usize = 100;
    let names: Vec<String> = (0..TOOLS).map(|index| format!("tool_{index:03}")).collect();
    let scanned = SCANNED_TOOL_REFERENCES;
    for (references, read) in [
        (0, 0),
        (1, 1),
        (scanned, scanned),
        (scanned + 1, scanned + TOOLS),
        (scanned + 1_000, scanned + TOOLS),
    ] {
        let content = if references == 0 {
            json!("no reference")
        } else {
            Value::Array(vec![tool_reference(&names[0]); references])
        };
        let tools = names.iter().map(|name| function_tool(name)).collect();
        let request = tool_reference_request(tools, vec![content]);
        let before = declarations_read();
        assert_eq!(
            validate_chat_template_content_parts(&request, MediaListing::AsRendered),
            Ok(()),
            "{references} references"
        );
        assert_eq!(
            declarations_read() - before,
            read as u64,
            "{references} references"
        );
    }
}

/// A part of a tool message that holds tool references is judged alike while
/// the references scan the declarations and once the names are gathered: a
/// declared function is accepted; a name no function tool declares, a missing
/// name and a name that is no string are refused in one sentence, and a part
/// that is no reference in another.
#[test]
fn a_tool_reference_is_judged_alike_scanned_and_gathered() {
    const UNDECLARED: &str = "tool_reference.name must name a function available to the template";
    const MIXED: &str = "tool_reference content must contain only tool references";
    let tools = vec![
        function_tool("search"),
        function_tool("weather"),
        json!({"type": "custom", "function": {"name": "shell"}}),
    ];
    let rows = [
        (tool_reference("weather"), Ok(())),
        (tool_reference("undeclared"), Err(UNDECLARED)),
        (tool_reference("shell"), Err(UNDECLARED)),
        (json!({"type": "tool_reference"}), Err(UNDECLARED)),
        (
            json!({"type": "tool_reference", "name": 42}),
            Err(UNDECLARED),
        ),
        (json!({"type": "text", "text": "extra"}), Err(MIXED)),
    ];
    for ahead in [1, SCANNED_TOOL_REFERENCES] {
        for (last, verdict) in &rows {
            let mut content = vec![tool_reference("search"); ahead];
            content.push(last.clone());
            let request = tool_reference_request(tools.clone(), vec![Value::Array(content)]);
            assert_eq!(
                validate_chat_template_content_parts(&request, MediaListing::AsRendered),
                verdict.map_err(str::to_owned),
                "{ahead} references ahead of {last}"
            );
        }
    }
}

#[test]
fn resolved_chat_tool_references_follow_worker_card_aliases() {
    const OPAQUE_PROD: &str = "chat-utils-card/prod";
    const SHADOWED_PROD: &str = "chat-utils-shadowed/prod";
    ProviderProfile::register_model_aliases([(SHADOWED_PROD, "chat-utils-shadowed/glm-5.4")]);
    let tools = vec![function_tool("search"), function_tool("weather")];
    let content = vec![Value::Array(vec![tool_reference("weather")])];

    let mut glm54_card = tool_reference_request(tools.clone(), content.clone());
    glm54_card.model = "glm-5.4".to_string();
    let provider = ProviderProfile::for_resolved_model("glm-5.4", Some(OPAQUE_PROD));
    assert_eq!(provider, ProviderProfile::Zai);
    provider
        .prepare_resolved_chat(&mut glm54_card, "glm-5.4", Some(OPAQUE_PROD))
        .expect("resolved glm-5.4");
    glm54_card.model = OPAQUE_PROD.to_string();
    assert_eq!(
        super::validate_chat_template_content_parts(
            &glm54_card,
            provider,
            MediaListing::AsRendered
        ),
        Ok(())
    );

    let mut glm52_card = tool_reference_request(tools, content);
    glm52_card.model = "glm-5.2".to_string();
    let provider = ProviderProfile::for_resolved_model("glm-5.2", Some(SHADOWED_PROD));
    assert_eq!(provider, ProviderProfile::Zai);
    provider
        .prepare_resolved_chat(&mut glm52_card, "glm-5.2", Some(SHADOWED_PROD))
        .expect("resolved glm-5.2");
    glm52_card.model = SHADOWED_PROD.to_string();
    assert!(super::validate_chat_template_content_parts(
        &glm52_card,
        provider,
        MediaListing::AsRendered
    )
    .is_err());
}

/// A tokenizer with a chat template that records the thread of every render
/// and the span it ran in.
struct RecordsRenders {
    inner: llm_tokenizer::MockTokenizer,
    seen: parking_lot::Mutex<Vec<std::thread::ThreadId>>,
    /// The name of the span each render ran in.
    spans: parking_lot::Mutex<Vec<Option<&'static str>>>,
    /// The [`encode_permits`] free during each render.
    free: parking_lot::Mutex<Vec<usize>>,
    /// Whether a render panics once its thread is recorded.
    panics: bool,
    /// Where a render parks once it is recorded, in a case that parks it.
    parks: Option<ParksRender>,
}

/// The two ends a parked render holds: it tells the first that it began and
/// waits on the second, ten seconds at most.
struct ParksRender {
    began: mpsc::Sender<()>,
    goes: parking_lot::Mutex<mpsc::Receiver<()>>,
}

impl RecordsRenders {
    fn new() -> Self {
        Self::with_template(
            "{% for message in messages %}<{{ message.role }}>{{ message.content }}{% endfor %}",
        )
    }

    fn with_template(template: &str) -> Self {
        Self {
            inner: llm_tokenizer::MockTokenizer::new()
                .with_chat_template(template)
                .unwrap(),
            seen: parking_lot::Mutex::new(Vec::new()),
            spans: parking_lot::Mutex::new(Vec::new()),
            free: parking_lot::Mutex::new(Vec::new()),
            panics: false,
            parks: None,
        }
    }

    fn panicking() -> Self {
        Self {
            panics: true,
            ..Self::new()
        }
    }

    /// A recorder whose render parks, with the two ends its case keeps: the
    /// first hears that the render began, the second lets it go.
    fn parking() -> (Self, mpsc::Receiver<()>, mpsc::Sender<()>) {
        let (began, begins) = mpsc::channel();
        let (go, goes) = mpsc::channel();
        let parks = ParksRender {
            began,
            goes: parking_lot::Mutex::new(goes),
        };
        (
            Self {
                parks: Some(parks),
                ..Self::new()
            },
            begins,
            go,
        )
    }
}

impl llm_tokenizer::traits::Encoder for RecordsRenders {
    fn encode(&self, input: &str, add_special_tokens: bool) -> anyhow::Result<Encoding> {
        self.inner.encode(input, add_special_tokens)
    }

    fn encode_batch(
        &self,
        inputs: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<Encoding>> {
        self.inner.encode_batch(inputs, add_special_tokens)
    }
}

impl llm_tokenizer::traits::Decoder for RecordsRenders {
    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
        self.inner.decode(token_ids, skip_special_tokens)
    }
}

impl Tokenizer for RecordsRenders {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn get_special_tokens(&self) -> &llm_tokenizer::traits::SpecialTokens {
        self.inner.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn apply_chat_template(
        &self,
        messages: &[Value],
        params: ChatTemplateParams<'_>,
    ) -> anyhow::Result<String> {
        self.seen.lock().push(std::thread::current().id());
        self.free.lock().push(encode_permits().available_permits());
        self.spans.lock().push(
            tracing::Span::current()
                .metadata()
                .map(tracing::Metadata::name),
        );
        assert!(!self.panics, "the render panics");
        if let Some(parks) = &self.parks {
            parks.began.send(()).ok();
            parks.goes.lock().recv_timeout(Duration::from_secs(10)).ok();
        }
        self.inner.apply_chat_template(messages, params)
    }
}

/// A chat of one user message of `text`; with a tool choice, two declared
/// tools beside it.
fn chat_of_text(text: String, tool_choice: Option<Value>) -> Arc<ChatCompletionRequest> {
    let mut body = json!({"model": "m", "messages": [{"role": "user", "content": text}]});
    if let Some(tool_choice) = tool_choice {
        let tool = |name: &str| {
            json!({"type": "function", "function": {
                "name": name, "parameters": {"type": "object", "properties": {}}
            }})
        };
        body["tools"] = json!([tool("get_time"), tool("get_date")]);
        body["tool_choice"] = tool_choice;
    }
    Arc::new(serde_json::from_value(body).unwrap())
}

/// Under [`RENDER_OFFLOAD_MIN_BYTES`] of message text the prompt is rendered
/// on the thread that runs the request; from that much text on, on the
/// blocking pool. Both render the prompt the render in place gives.
#[test]
fn a_render_takes_the_blocking_pool_from_the_bound_on_and_answers_the_same() {
    let _alone = PERMIT_CASES.lock();
    let recorder = Arc::new(RecordsRenders::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&recorder) as Arc<dyn Tokenizer>;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let here = std::thread::current().id();
    let provider = ProviderProfile::for_model("m");
    for (bytes, pooled) in [
        (RENDER_OFFLOAD_MIN_BYTES - 1, false),
        (RENDER_OFFLOAD_MIN_BYTES, true),
    ] {
        let request = chat_of_text("a".repeat(bytes), None);
        assert_eq!(message_text_bytes(&request.messages), bytes);
        let mut rendered = request_as_rendered(&request);
        let (through, _, _) = runtime
            .block_on(render_chat_blocking(
                &request,
                &mut rendered,
                &tokenizer,
                None,
                MediaPartOrder::MediaFirst,
                provider,
                None,
                &CallTurns::default,
                &|| false,
                &|| false,
                || (CallTurns::default, || false, || false),
            ))
            .unwrap();
        let (in_place, _, _) = process_chat_messages_with_kept_calls(
            &request,
            &*tokenizer,
            None,
            MediaPartOrder::MediaFirst,
            provider,
            &CallTurns::default,
            &|| false,
            &|| false,
        )
        .unwrap();
        assert!(
            through.text == in_place.text,
            "the prompt of {bytes} bytes of text differs from the render in place"
        );
        assert_eq!(through.text.len(), bytes + "<user>".len());
        let seen = std::mem::take(&mut *recorder.seen.lock());
        assert_eq!(seen.len(), 2, "{bytes} bytes of text");
        assert_eq!(seen[0] != here, pooled, "{bytes} bytes of text");
        assert_eq!(seen[1], here);
    }
}

/// A request whose tool choice narrows its tools is rendered from a copy:
/// the pool renders that copy and hands it back, so the stage reads the
/// narrowed tools after the render as before it. The template prints every
/// tool it is handed, so the prompt tells which of the two the pool rendered.
#[test]
fn a_narrowed_request_is_lent_to_the_pool_and_handed_back() {
    let _alone = PERMIT_CASES.lock();
    let recorder = Arc::new(RecordsRenders::with_template(
        "{% for tool in tools %}[{{ tool.function.name }}]{% endfor %}\
         {% for message in messages %}<{{ message.role }}>{{ message.content }}{% endfor %}",
    ));
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&recorder) as Arc<dyn Tokenizer>;
    let request = chat_of_text(
        "a".repeat(RENDER_OFFLOAD_MIN_BYTES),
        Some(json!({
            "type": "allowed_tools", "mode": "auto",
            "tools": [{"type": "function", "name": "get_time"}]
        })),
    );
    let mut rendered = request_as_rendered(&request);
    assert!(matches!(rendered, std::borrow::Cow::Owned(_)));
    let provider = ProviderProfile::for_model("m");
    let (through, _, _) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(render_chat_blocking(
            &request,
            &mut rendered,
            &tokenizer,
            None,
            MediaPartOrder::MediaFirst,
            provider,
            None,
            &CallTurns::default,
            &|| false,
            &|| false,
            || (CallTurns::default, || false, || false),
        ))
        .unwrap();
    assert_ne!(
        recorder.seen.lock().as_slice(),
        [std::thread::current().id()]
    );
    assert!(matches!(rendered, std::borrow::Cow::Owned(_)));
    let tools = rendered.tools.as_deref().unwrap_or_default();
    assert_eq!(function_names(tools).collect::<Vec<_>>(), ["get_time"]);
    assert_eq!(
        function_names(request.tools.as_deref().unwrap_or_default()).count(),
        2
    );
    let in_place = |request: &ChatCompletionRequest| {
        process_chat_messages_with_kept_calls(
            request,
            &*tokenizer,
            None,
            MediaPartOrder::MediaFirst,
            provider,
            &CallTurns::default,
            &|| false,
            &|| false,
        )
        .unwrap()
        .0
        .text
    };
    assert!(
        through.text == in_place(&rendered),
        "the pool renders the narrowed copy"
    );
    assert!(
        through.text != in_place(&request),
        "the prompt of the narrowed copy differs from the prompt of the request"
    );
}

/// A render in place that panics goes on unwinding in the task that asked
/// for it; one on the blocking pool, from [`RENDER_OFFLOAD_MIN_BYTES`] of
/// text on, fails with the one fixed text a pooled encode that panics fails
/// with, nothing of the panic's own.
#[test]
fn a_render_that_panics_unwinds_in_place_and_answers_an_error_on_the_pool() {
    let _alone = PERMIT_CASES.lock();
    let recorder = Arc::new(RecordsRenders::panicking());
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&recorder) as Arc<dyn Tokenizer>;
    let here = std::thread::current().id();
    let provider = ProviderProfile::for_model("m");
    for (bytes, pooled) in [
        (RENDER_OFFLOAD_MIN_BYTES - 1, false),
        (RENDER_OFFLOAD_MIN_BYTES, true),
    ] {
        let request = chat_of_text("a".repeat(bytes), None);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let answered = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut rendered = request_as_rendered(&request);
            runtime
                .block_on(render_chat_blocking(
                    &request,
                    &mut rendered,
                    &tokenizer,
                    None,
                    MediaPartOrder::MediaFirst,
                    provider,
                    None,
                    &CallTurns::default,
                    &|| false,
                    &|| false,
                    || (CallTurns::default, || false, || false),
                ))
                .err()
                .map(|error| (error.to_string(), error.answer().status()))
        }));
        if pooled {
            let error = answered
                .unwrap_or_else(|_| panic!("{bytes} bytes of text: the panic went on unwinding"));
            assert_eq!(
                error,
                Some((
                    "tokenizer task failed: the job panicked".to_string(),
                    http::StatusCode::INTERNAL_SERVER_ERROR
                )),
                "{bytes} bytes of text"
            );
        } else {
            assert_eq!(
                answered.unwrap_err().downcast_ref::<&str>().copied(),
                Some("the render panics"),
                "{bytes} bytes of text"
            );
        }
        let seen = std::mem::take(&mut *recorder.seen.lock());
        assert_eq!(seen.len(), 1, "{bytes} bytes of text");
        assert_eq!(seen[0] != here, pooled, "{bytes} bytes of text");
    }
}

/// A render whose job the blocking pool ends before it ran (a runtime that
/// shuts down) is narrowed again and rendered in place: the prompt and the
/// narrowed copy of a render in place.
#[test]
fn a_render_the_pool_never_ran_is_narrowed_again_and_rendered_in_place() {
    let _alone = PERMIT_CASES.lock();
    let recorder = Arc::new(RecordsRenders::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&recorder) as Arc<dyn Tokenizer>;
    let request = chat_of_text(
        "a".repeat(RENDER_OFFLOAD_MIN_BYTES),
        Some(json!({
            "type": "allowed_tools", "mode": "auto",
            "tools": [{"type": "function", "name": "get_time"}]
        })),
    );
    let mut rendered = request_as_rendered(&request);
    let provider = ProviderProfile::for_model("m");
    let runtime = || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    };
    let ended = runtime();
    let pool_of_the_ended = ended.handle().clone();
    drop(ended);
    let (through, _, _) = runtime()
        .block_on(async {
            let _entered = pool_of_the_ended.enter();
            render_chat_blocking(
                &request,
                &mut rendered,
                &tokenizer,
                None,
                MediaPartOrder::MediaFirst,
                provider,
                None,
                &CallTurns::default,
                &|| false,
                &|| false,
                || (CallTurns::default, || false, || false),
            )
            .await
        })
        .unwrap();
    assert_eq!(
        recorder.seen.lock().as_slice(),
        [std::thread::current().id()]
    );
    assert!(matches!(rendered, std::borrow::Cow::Owned(_)));
    let tools = rendered.tools.as_deref().unwrap_or_default();
    assert_eq!(function_names(tools).collect::<Vec<_>>(), ["get_time"]);
    assert_eq!(
        through.text.len(),
        RENDER_OFFLOAD_MIN_BYTES + "<user>".len()
    );
}

/// The text that sizes a render is every text of the messages a render
/// copies: a conversation whose bytes stand in the arguments of one tool call
/// is rendered on the blocking pool from [`RENDER_OFFLOAD_MIN_BYTES`] on, as
/// one whose bytes stand in a content.
#[test]
fn a_render_of_long_tool_call_arguments_takes_the_blocking_pool_from_the_bound_on() {
    let _alone = PERMIT_CASES.lock();
    let recorder = Arc::new(RecordsRenders::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&recorder) as Arc<dyn Tokenizer>;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let here = std::thread::current().id();
    let provider = ProviderProfile::for_model("m");
    // Every text of the three messages but the pad of the arguments: the id
    // of the call stands on the call and on the tool result that answers it.
    let rest = "hi".len()
        + "call_1".len()
        + "get_time".len()
        + r#"{"q":""}"#.len()
        + "call_1".len()
        + "ok".len();
    for (bytes, pooled) in [
        (RENDER_OFFLOAD_MIN_BYTES - 1, false),
        (RENDER_OFFLOAD_MIN_BYTES, true),
    ] {
        let arguments = format!(r#"{{"q":"{}"}}"#, "a".repeat(bytes - rest));
        let request: Arc<ChatCompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "get_time", "arguments": arguments}
                    }]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
                ]
            }))
            .unwrap(),
        );
        assert_eq!(message_text_bytes(&request.messages), bytes);
        let mut rendered = request_as_rendered(&request);
        let (through, _, _) = runtime
            .block_on(render_chat_blocking(
                &request,
                &mut rendered,
                &tokenizer,
                None,
                MediaPartOrder::MediaFirst,
                provider,
                None,
                &CallTurns::default,
                &|| false,
                &|| false,
                || (CallTurns::default, || false, || false),
            ))
            .unwrap();
        let (in_place, _, _) = process_chat_messages_with_kept_calls(
            &request,
            &*tokenizer,
            None,
            MediaPartOrder::MediaFirst,
            provider,
            &CallTurns::default,
            &|| false,
            &|| false,
        )
        .unwrap();
        assert!(
            through.text == in_place.text,
            "the prompt of {bytes} bytes of text differs from the render in place"
        );
        let seen = std::mem::take(&mut *recorder.seen.lock());
        assert_eq!(seen.len(), 2, "{bytes} bytes of text");
        assert_eq!(seen[0] != here, pooled, "{bytes} bytes of text");
        assert_eq!(seen[1], here);
    }
}

/// [`message_text_bytes`] reads, in every kind of message, each text it names:
/// the content as one text or as parts (a part that is no text adds nothing),
/// the name, the id a tool result answers, and of an assistant turn the
/// refusal, the reasoning, every tool call and the deprecated function call.
#[test]
fn the_text_of_a_conversation_is_summed_over_every_kind_of_message() {
    let cases = [
        (json!({"role": "system", "content": "12345"}), 5),
        (
            json!({"role": "system", "name": "nm", "content": "12345"}),
            7,
        ),
        (
            json!({"role": "developer", "name": "n", "content": "1234"}),
            5,
        ),
        (json!({"role": "root", "name": "nm", "content": "123"}), 5),
        (
            json!({"role": "user", "name": "n", "content": [
                {"type": "text", "text": "123"}, {"type": "text", "text": "45678"}
            ]}),
            9,
        ),
        (
            json!({"role": "user", "content": [
                {"type": "text", "text": "12"},
                {"type": "image_url", "image_url": {"url": "http://media.invalid/a.png"}}
            ]}),
            2,
        ),
        (
            json!({"role": "tool", "tool_call_id": "call_1", "content": "1234567"}),
            "call_1".len() + 7,
        ),
        (
            json!({"role": "function", "name": "f", "content": "123456"}),
            7,
        ),
        (
            json!({"role": "function", "name": "fn", "content": null}),
            2,
        ),
        (json!({"role": "assistant", "content": "12"}), 2),
        (
            json!({"role": "assistant", "content": [{"type": "text", "text": "123"}]}),
            3,
        ),
        (
            json!({"role": "assistant", "content": null, "reasoning_content": "1234"}),
            4,
        ),
        (
            json!({"role": "assistant", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "ab", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {
                    "name": "abc", "arguments": r#"{"q":1}"#
                }}
            ]}),
            "c1".len() + "ab".len() + "{}".len() + "c2".len() + "abc".len() + r#"{"q":1}"#.len(),
        ),
        (
            json!({"role": "assistant", "function_call": {"name": "abcd", "arguments": "{}"}}),
            "abcd".len() + "{}".len(),
        ),
        (
            json!({"role": "assistant", "name": "nm", "content": "1"}),
            3,
        ),
        (
            json!({"role": "assistant", "refusal": "no!", "content": "1"}),
            4,
        ),
    ];
    let mut conversation = Vec::new();
    let mut whole = 0;
    for (message, bytes) in cases {
        let one: ChatMessage = serde_json::from_value(message.clone()).unwrap();
        assert_eq!(
            message_text_bytes(std::slice::from_ref(&one)),
            bytes,
            "{message}"
        );
        conversation.push(one);
        whole += bytes;
    }
    assert_eq!(message_text_bytes(&conversation), whole);
}

/// A runtime of one thread whose blocking pool has `subscriber`, as the
/// thread of the case has it: a span of that subscriber entered on the pool
/// is the current span there.
fn runtime_with_subscriber(subscriber: &TestSubscriber) -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .on_thread_start(subscriber.on_thread_start())
        .build()
        .unwrap()
}

/// The blocking pool renders inside the span the request's task is in, as a
/// render in place does: a line the render logs names its request on both
/// sides of [`RENDER_OFFLOAD_MIN_BYTES`].
#[test]
fn a_render_on_the_blocking_pool_runs_inside_the_span_of_its_request() {
    let _alone = PERMIT_CASES.lock();
    let subscriber = TestSubscriber::install(tracing_subscriber::registry());
    let runtime = runtime_with_subscriber(&subscriber);
    let recorder = Arc::new(RecordsRenders::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&recorder) as Arc<dyn Tokenizer>;
    let here = std::thread::current().id();
    let provider = ProviderProfile::for_model("m");
    {
        let span = tracing::info_span!("long_request");
        let _entered = span.enter();
        for bytes in [RENDER_OFFLOAD_MIN_BYTES - 1, RENDER_OFFLOAD_MIN_BYTES] {
            let request = chat_of_text("a".repeat(bytes), None);
            let mut rendered = request_as_rendered(&request);
            runtime
                .block_on(render_chat_blocking(
                    &request,
                    &mut rendered,
                    &tokenizer,
                    None,
                    MediaPartOrder::MediaFirst,
                    provider,
                    None,
                    &CallTurns::default,
                    &|| false,
                    &|| false,
                    || (CallTurns::default, || false, || false),
                ))
                .unwrap();
        }
    }
    let seen = recorder.seen.lock();
    assert_eq!(
        (seen.len(), seen[0] == here, seen[1] == here),
        (2, true, false)
    );
    assert_eq!(
        recorder.spans.lock().as_slice(),
        [Some("long_request"), Some("long_request")]
    );
}

/// A body type that records the thread its normalize ran on and the span it
/// ran in.
#[derive(serde::Deserialize)]
struct NormalizedIn {
    #[serde(skip)]
    thread: Option<std::thread::ThreadId>,
    #[serde(skip)]
    span: Option<String>,
    pad: String,
}

impl validator::Validate for NormalizedIn {
    fn validate(&self) -> Result<(), validator::ValidationErrors> {
        Ok(())
    }
}

impl openai_protocol::validated::Normalizable for NormalizedIn {
    fn normalize(&mut self) {
        self.thread = Some(std::thread::current().id());
        self.span = tracing::Span::current()
            .metadata()
            .map(|metadata| metadata.name().to_owned());
    }
}

/// The extractor reads a long body on the blocking pool inside the span the
/// request's task is in, as it reads a short one in place: a line the
/// normalize logs names its request either way.
#[test]
fn a_body_read_on_the_blocking_pool_is_normalized_inside_the_span_of_its_request() {
    use axum::extract::FromRequest as _;
    use openai_protocol::validated::ValidatedJson;

    let subscriber = TestSubscriber::install(tracing_subscriber::registry());
    let runtime = runtime_with_subscriber(&subscriber);
    let here = std::thread::current().id();
    // The extractor reads a body on the pool from 8 MiB on.
    let (short, long) = (1024, 9 * 1024 * 1024);
    let read = {
        let span = tracing::info_span!("long_request");
        let _entered = span.enter();
        [short, long].map(|pad| {
            let mut request = http::Request::builder()
                .method("POST")
                .uri("/")
                .header("content-type", "application/json")
                .body(axum::body::Body::from(format!(
                    r#"{{"pad":"{}"}}"#,
                    "a".repeat(pad)
                )))
                .unwrap();
            axum::extract::DefaultBodyLimit::max(2 * long).apply(&mut request);
            let ValidatedJson(read) = runtime
                .block_on(ValidatedJson::<NormalizedIn>::from_request(request, &()))
                .unwrap();
            assert_eq!(read.pad.len(), pad);
            (read.thread.is_some_and(|thread| thread != here), read.span)
        })
    };
    assert_eq!(
        read,
        [
            (false, Some("long_request".to_owned())),
            (true, Some("long_request".to_owned()))
        ]
    );
}

/// Taken first by every case that renders at the bound or takes many of the
/// [`encode_permits`]: they are one fair semaphore for the whole process, so
/// two cases that take many at once can wait for each other with no end, and
/// a render of another case takes a permit the moment one comes back, which
/// hides a permit that came back too early from the case that counts them.
pub(crate) static PERMIT_CASES: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

/// A render on the blocking pool holds one of the [`encode_permits`] for as
/// long as it runs: with all but one of them taken, the render reads none
/// free from the pool.
#[test]
fn a_render_on_the_blocking_pool_holds_a_permit_while_it_runs() {
    let _alone = PERMIT_CASES.lock();
    let recorder = Arc::new(RecordsRenders::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&recorder) as Arc<dyn Tokenizer>;
    let request = chat_of_text("a".repeat(RENDER_OFFLOAD_MIN_BYTES), None);
    let mut rendered = request_as_rendered(&request);
    let provider = ProviderProfile::for_model("m");
    let all = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
    let here = std::thread::current().id();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let _others = encode_permits()
                .acquire_many(u32::try_from(all - 1).unwrap())
                .await
                .unwrap();
            render_chat_blocking(
                &request,
                &mut rendered,
                &tokenizer,
                None,
                MediaPartOrder::MediaFirst,
                provider,
                None,
                &CallTurns::default,
                &|| false,
                &|| false,
                || (CallTurns::default, || false, || false),
            )
            .await
            .unwrap();
        });
    assert_ne!(recorder.seen.lock().as_slice(), [here]);
    assert_eq!(recorder.free.lock().as_slice(), [0]);
}

/// A render at the bound waits for a permit: with every permit taken no job
/// renders it. The pool of the case has one thread, so its empty job ends
/// behind every job handed to the pool before it.
#[test]
fn a_render_at_the_bound_waits_while_every_permit_is_taken() {
    let _alone = PERMIT_CASES.lock();
    let recorder = Arc::new(RecordsRenders::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&recorder) as Arc<dyn Tokenizer>;
    let request = chat_of_text("a".repeat(RENDER_OFFLOAD_MIN_BYTES), None);
    let mut rendered = request_as_rendered(&request);
    let provider = ProviderProfile::for_model("m");
    let all = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
    tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .build()
        .unwrap()
        .block_on(async {
            let taken = encode_permits()
                .acquire_many(u32::try_from(all).unwrap())
                .await
                .unwrap();
            let mut render = std::pin::pin!(render_chat_blocking(
                &request,
                &mut rendered,
                &tokenizer,
                None,
                MediaPartOrder::MediaFirst,
                provider,
                None,
                &CallTurns::default,
                &|| false,
                &|| false,
                || (CallTurns::default, || false, || false),
            ));
            for _ in 0..2 {
                assert!(
                    futures::poll!(render.as_mut()).is_pending(),
                    "no job renders the prompt while every permit is taken"
                );
                tokio::task::spawn_blocking(|| ()).await.unwrap();
            }
            assert!(recorder.seen.lock().is_empty());
            drop(taken);
            render.await.unwrap();
        });
    assert_eq!(recorder.seen.lock().len(), 1);
}

/// The permit of a render rides in its job: a request dropped while the pool
/// renders its prompt counts that render against the bound until the render
/// ends. The bound is read behind the drop and judged once the render is let
/// go, so a regression fails the case and parks no thread.
#[test]
fn a_request_dropped_while_its_prompt_is_rendered_holds_its_permit_until_the_render_ends() {
    let _alone = PERMIT_CASES.lock();
    let (recorder, begins, go) = RecordsRenders::parking();
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(recorder);
    let request = chat_of_text("a".repeat(RENDER_OFFLOAD_MIN_BYTES), None);
    let mut rendered = request_as_rendered(&request);
    let provider = ProviderProfile::for_model("m");
    let all = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
    block_on(async {
        let _others = encode_permits()
            .acquire_many(u32::try_from(all - 1).unwrap())
            .await
            .unwrap();
        let began = {
            let mut render = std::pin::pin!(render_chat_blocking(
                &request,
                &mut rendered,
                &tokenizer,
                None,
                MediaPartOrder::MediaFirst,
                provider,
                None,
                &CallTurns::default,
                &|| false,
                &|| false,
                || (CallTurns::default, || false, || false),
            ));
            // The polls take the last permit and hand the render to the
            // blocking pool, where it parks.
            let mut began = false;
            for _ in 0..10_000 {
                assert!(
                    futures::poll!(render.as_mut()).is_pending(),
                    "the render waits for its parked job"
                );
                began = begins.try_recv().is_ok();
                if began {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            began
        };
        // The request is gone while its render still runs: read the bound,
        // then let the render end.
        let free_behind_the_drop = encode_permits().available_permits();
        go.send(()).ok();
        assert!(began, "the render began");
        assert_eq!(
            free_behind_the_drop, 0,
            "the permit came back before the render ended"
        );
    });
}

/// A request dropped while its render still waits for a thread of the
/// blocking pool takes the job off the pool: nothing is rendered for it, and
/// its permit comes back once the pool reaches the job.
#[test]
fn a_request_dropped_while_its_render_waits_for_a_pool_thread_renders_nothing() {
    let _alone = PERMIT_CASES.lock();
    let recorder = Arc::new(RecordsRenders::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::clone(&recorder) as Arc<dyn Tokenizer>;
    let request = chat_of_text("a".repeat(RENDER_OFFLOAD_MIN_BYTES), None);
    let mut rendered = request_as_rendered(&request);
    let provider = ProviderProfile::for_model("m");
    let all = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        let _others = encode_permits()
            .acquire_many(u32::try_from(all - 1).unwrap())
            .await
            .unwrap();
        // The one thread of the pool is held, so the render waits behind it.
        let (holds, held) = mpsc::channel();
        let (go, goes) = mpsc::channel::<()>();
        let holder = tokio::task::spawn_blocking(move || {
            holds.send(()).ok();
            goes.recv_timeout(Duration::from_secs(10)).ok();
        });
        let mut is_held = false;
        for _ in 0..10_000 {
            is_held = held.try_recv().is_ok();
            if is_held {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(is_held, "the thread of the pool is held");
        // A poll takes the last permit and hands the render to the pool,
        // where it waits for the held thread, and the request is dropped
        // there. The job holds the tokenizer, so a third holder says it was
        // handed over: a render of another case can hold the last permit for
        // a moment, and then the poll is made again.
        let mut queued = false;
        for _ in 0..10_000 {
            {
                let mut render = std::pin::pin!(render_chat_blocking(
                    &request,
                    &mut rendered,
                    &tokenizer,
                    None,
                    MediaPartOrder::MediaFirst,
                    provider,
                    None,
                    &CallTurns::default,
                    &|| false,
                    &|| false,
                    || (CallTurns::default, || false, || false),
                ));
                assert!(
                    futures::poll!(render.as_mut()).is_pending(),
                    "the render waits for its queued job"
                );
            }
            queued = Arc::strong_count(&recorder) > 2;
            if queued {
                break;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert!(queued, "the render was handed to the pool");
        // The request is gone. The pool runs its jobs in the order they came:
        // once a later job has ended, the pool has reached the render's.
        go.send(()).ok();
        holder.await.unwrap();
        tokio::task::spawn_blocking(|| ()).await.unwrap();
        let permit =
            tokio::time::timeout(Duration::from_secs(10), encode_permits().acquire()).await;
        assert!(
            permit.is_ok(),
            "the permit of the dropped render never came back"
        );
    });
    assert!(
        recorder.seen.lock().is_empty(),
        "a render ran for a request that had left"
    );
}

/// A template that tells both answers of the table: the thought of a turn
/// under the key `thinking`, and whether a declared tool holds a description.
const TELLS_BOTH_ANSWERS: &str = "{% for message in messages %}<{{ message.role }}>\
     {% if message.thinking is defined %}[thinking {{ message.thinking }}]{% endif %}{% endfor %}\
     {% for tool in tools %}[{{ tool.function.name }}\
     {% if tool.function.description is defined and tool.function.description is not none %} described\
     {% endif %}]{% endfor %}";

/// A chat of `bytes` of message text that declares one tool, with
/// `description` where it holds one; `thought_beside_call` adds a turn that
/// holds a thought beside a call and no content, followed by its result.
fn chat_with_a_tool(
    bytes: usize,
    thought_beside_call: bool,
    description: Option<&str>,
) -> Arc<ChatCompletionRequest> {
    let chat = |text: String| -> Arc<ChatCompletionRequest> {
        let mut messages = vec![json!({"role": "user", "content": text})];
        if thought_beside_call {
            messages.push(json!({
                "role": "assistant", "content": null, "reasoning_content": "Think.",
                "tool_calls": [{
                    "id": "a", "type": "function",
                    "function": {"name": "get_time", "arguments": "{}"}
                }]
            }));
            messages.push(json!({"role": "tool", "tool_call_id": "a", "content": "noon"}));
        }
        let mut function =
            json!({"name": "get_time", "parameters": {"type": "object", "properties": {}}});
        if let Some(description) = description {
            function["description"] = json!(description);
        }
        Arc::new(
            serde_json::from_value(json!({
                "model": "m",
                "messages": messages,
                "tools": [{"type": "function", "function": function}]
            }))
            .unwrap(),
        )
    };
    let fixed = message_text_bytes(&chat(String::new()).messages);
    let request = chat("a".repeat(bytes - fixed));
    assert_eq!(message_text_bytes(&request.messages), bytes);
    request
}

/// The prompt of `request` rendered in place with the two answers given.
fn rendered_in_place(
    request: &ChatCompletionRequest,
    tokenizer: &dyn Tokenizer,
    thought_key: Option<&'static str>,
    descriptions: bool,
) -> String {
    let (in_place, _, _) = process_chat_messages_with_kept_calls(
        request,
        tokenizer,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model("m"),
        &|| CallTurns {
            thought_key,
            ..CallTurns::default()
        },
        &|| descriptions,
        &|| false,
    )
    .unwrap();
    in_place.text
}

/// The prompt of `request` through [`render_chat_blocking`] with askers that
/// answer `thought_key` and `descriptions`, and every asking in its order:
/// which asker (one of the borrowed two, one of the two `owned_askers` made,
/// or the making itself) and whether it ran on the thread that drives the
/// render.
fn rendered_with_told_askers(
    request: &Arc<ChatCompletionRequest>,
    tokenizer: &Arc<dyn Tokenizer>,
    thought_key: Option<&'static str>,
    descriptions: bool,
) -> (String, Vec<(&'static str, bool)>) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let here = std::thread::current().id();
    let told: Arc<parking_lot::Mutex<Vec<(&'static str, bool)>>> = Arc::default();
    let tell = move |told: &parking_lot::Mutex<Vec<(&'static str, bool)>>, asker: &'static str| {
        told.lock()
            .push((asker, std::thread::current().id() == here));
    };
    let turns = move || CallTurns {
        thought_key,
        ..CallTurns::default()
    };
    let mut rendered = request_as_rendered(request);
    let (through, _, _) = runtime
        .block_on(render_chat_blocking(
            request,
            &mut rendered,
            tokenizer,
            None,
            MediaPartOrder::MediaFirst,
            ProviderProfile::for_model("m"),
            None,
            &|| {
                tell(&told, "borrowed call turns");
                turns()
            },
            &|| {
                tell(&told, "borrowed descriptions");
                descriptions
            },
            &|| false,
            || {
                tell(&told, "made");
                let (of_turns, of_descriptions) = (Arc::clone(&told), Arc::clone(&told));
                (
                    move || {
                        tell(&of_turns, "owned call turns");
                        turns()
                    },
                    move || {
                        tell(&of_descriptions, "owned descriptions");
                        descriptions
                    },
                    || false,
                )
            },
        ))
        .unwrap();
    let told = std::mem::take(&mut *told.lock());
    (through.text, told)
}

/// The prompt of a request whose history asks for the call turns of its
/// table, through [`render_chat_blocking`] at `bytes` of message text: the
/// prompt the render in place gives for the same answer, with the thought
/// under the key of the table, and `asked` as its askings. Its tool holds a
/// description, so nothing is asked about descriptions.
fn call_turns_reach_a_render_of(bytes: usize, asked: &[(&str, bool)]) {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(RecordsRenders::with_template(TELLS_BOTH_ANSWERS));
    let request = chat_with_a_tool(bytes, true, Some("The time of day."));
    let (through, told) = rendered_with_told_askers(&request, &tokenizer, Some("thinking"), false);
    assert!(
        through == rendered_in_place(&request, &*tokenizer, Some("thinking"), false),
        "the prompt differs from the render in place"
    );
    assert!(
        through != rendered_in_place(&request, &*tokenizer, None, false),
        "the prompt holds the thought under no key of the table"
    );
    assert_eq!(told, asked);
}

/// Under [`RENDER_OFFLOAD_MIN_BYTES`] the borrowed asker of the call turns is
/// asked once, in place, and no owned asker is made.
#[test]
fn the_call_turns_reach_a_render_in_place_by_the_borrowed_asker() {
    call_turns_reach_a_render_of(
        RENDER_OFFLOAD_MIN_BYTES - 1,
        &[("borrowed call turns", true)],
    );
}

/// From [`RENDER_OFFLOAD_MIN_BYTES`] on the owned asker of the call turns is
/// made on the thread of the request and asked once, on the pool; the
/// borrowed one is not asked.
#[test]
fn the_call_turns_reach_a_render_on_the_pool_by_the_owned_asker() {
    let _alone = PERMIT_CASES.lock();
    call_turns_reach_a_render_of(
        RENDER_OFFLOAD_MIN_BYTES,
        &[("made", true), ("owned call turns", false)],
    );
}

/// The prompt of a request that declares a tool with no description, through
/// [`render_chat_blocking`] at `bytes` of message text: the prompt the render
/// in place gives where the template needs every description, the tool handed
/// with the empty text, and `asked` as its askings. Its history holds no turn
/// of calls, so nothing is asked about such turns.
fn the_need_of_descriptions_reaches_a_render_of(bytes: usize, asked: &[(&str, bool)]) {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(RecordsRenders::with_template(TELLS_BOTH_ANSWERS));
    let request = chat_with_a_tool(bytes, false, None);
    let (through, told) = rendered_with_told_askers(&request, &tokenizer, None, true);
    assert!(
        through == rendered_in_place(&request, &*tokenizer, None, true),
        "the prompt differs from the render in place"
    );
    assert!(
        through != rendered_in_place(&request, &*tokenizer, None, false),
        "the prompt holds the tool as it was declared"
    );
    assert_eq!(told, asked);
}

/// Under [`RENDER_OFFLOAD_MIN_BYTES`] the borrowed asker of the tool
/// descriptions is asked once, in place, and no owned asker is made.
#[test]
fn the_need_of_tool_descriptions_reaches_a_render_in_place_by_the_borrowed_asker() {
    the_need_of_descriptions_reaches_a_render_of(
        RENDER_OFFLOAD_MIN_BYTES - 1,
        &[("borrowed descriptions", true)],
    );
}

/// From [`RENDER_OFFLOAD_MIN_BYTES`] on the owned asker of the tool
/// descriptions is made on the thread of the request and asked once, on the
/// pool; the borrowed one is not asked.
#[test]
fn the_need_of_tool_descriptions_reaches_a_render_on_the_pool_by_the_owned_asker() {
    let _alone = PERMIT_CASES.lock();
    the_need_of_descriptions_reaches_a_render_of(
        RENDER_OFFLOAD_MIN_BYTES,
        &[("made", true), ("owned descriptions", false)],
    );
}

/// A DeepSeek V4 checkpoint whose chat template walks a message's content
/// parts renders with the V4 encoder under `auto`, which reads one string
/// per message: a user message sent as text parts keeps its text in the
/// prompt.
#[test]
fn a_v4_checkpoint_with_a_parts_template_keeps_a_text_part_messages_text() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null, "decoder": null,
                "model": {"type": "BPE", "vocab": {"hello": 0}, "merges": []}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4"}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({"chat_template":
            "{%- for m in messages -%}{%- for p in m.content -%}{{ p.text }}{%- endfor -%}{%- endfor -%}"})
        .to_string(),
    )
    .unwrap();
    let tok = llm_tokenizer::create_tokenizer(dir.path().to_str().unwrap()).unwrap();
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": "there"}
        ]}]
    }))
    .unwrap();
    let text = process_chat_messages(&request, tok.as_ref(), None)
        .unwrap()
        .text;
    assert!(
        text.contains("<\u{FF5C}User\u{FF5C}>Hello\nthere<\u{FF5C}Assistant\u{FF5C}>"),
        "{text:?}"
    );
}

/// The chat template `HuggingFaceTB/nanowhale-100m-base` ships beside its
/// DeepSeek V4 architecture: DeepSeek-V3's turns.
const NANOWHALE_TEMPLATE: &str = r"{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='', is_first_sp=true) %}{%- for message in messages %}{%- if message['role'] == 'system' %}{%- if ns.is_first_sp %}{% set ns.system_prompt = ns.system_prompt + message['content'] %}{% set ns.is_first_sp = false %}{%- else %}{% set ns.system_prompt = ns.system_prompt + '

' + message['content'] %}{%- endif %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- set ns.is_tool = false -%}{%- else %}{{'<｜Assistant｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endif %}{%- endfor -%}{% if add_generation_prompt %}{{'<｜Assistant｜>'}}{% endif %}";

/// A DeepSeek V4-architecture checkpoint that ships DeepSeek-V3's turns as
/// its chat template (nanowhale-100m-base, the bellwether's one such
/// checkpoint): the V4 encoder renders the shapes of its render sets (a
/// system prompt, a multi-turn chat, a tool call and its result beside
/// declared tools) without error.
#[test]
fn a_v4_checkpoint_with_deepseek_v3s_template_renders_with_the_encoder() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null, "decoder": null,
                "model": {"type": "BPE", "vocab": {"hello": 0}, "merges": []}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4"}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({"bos_token": "<｜begin▁of▁sentence｜>", "eos_token": "<｜end▁of▁sentence｜>"})
            .to_string(),
    )
    .unwrap();
    std::fs::write(dir.path().join("chat_template.jinja"), NANOWHALE_TEMPLATE).unwrap();
    let encoder = llm_tokenizer::HuggingFaceTokenizer::from_file(
        dir.path().join("tokenizer.json").to_str().unwrap(),
    )
    .unwrap();
    let requests = [
        json!({"model": "m", "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"}
        ]}),
        json!({"model": "m", "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "Bye"}
        ]}),
        json!({"model": "m",
        "tools": [{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "18C"}
        ]}),
    ];
    let render = |tokenizer: &llm_tokenizer::HuggingFaceTokenizer, request: &Value| {
        let request: ChatCompletionRequest = serde_json::from_value(request.clone()).unwrap();
        process_chat_messages(&request, tokenizer, None)
            .unwrap_or_else(|e| panic!("{request:?}: {e}"))
            .text
    };

    for request in &requests {
        let text = render(&encoder, request);
        assert!(
            text.starts_with("<｜begin▁of▁sentence｜>") && text.ends_with("<｜Assistant｜><think>"),
            "{text:?}"
        );
    }
    let tool_turn = render(&encoder, &requests[2]);
    assert!(
        tool_turn.contains("<tool_result>18C</tool_result>"),
        "{tool_turn:?}"
    );
}

#[test]
fn a_prompt_error_is_logged_without_the_requests_text() {
    let logs = every_line();
    for error in [
        PromptError::Refused("bad role: my private prompt".into()),
        PromptError::Failed("bad value: my private prompt".into()),
    ] {
        error.log("test", "Failed to process");
    }
    assert!(logs.contain("Failed to process"));
    logs.assert_only_debug_quotes("my private prompt");
}
