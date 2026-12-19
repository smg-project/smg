use llm_multimodal::Modality;
use openai_protocol::common::{AudioUrl, ImageUrl, InputAudio, VideoUrl};

use super::*;
use crate::routers::grpc::utils::process_chat_messages;

#[test]
fn media_plan_detects_image() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "What is this?".to_string(),
                extra: Default::default(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "https://example.com/cat.jpg".to_string().into(),
                    detail: None,
                    max_long_side_pixel: None,
                    extra: Default::default(),
                },
                extra: Default::default(),
            },
        ]),
        name: None,
        extra: Default::default(),
    }];

    assert_eq!(
        media_plan_chat(&messages, &Map::new()).modalities(),
        &[Modality::Image]
    );
}

#[test]
fn media_plan_detects_video() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![ContentPart::VideoUrl {
            video_url: VideoUrl {
                url: "https://example.com/clip.mp4".to_string().into(),
                detail: None,
                fps: None,
                max_long_side_pixel: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        }]),
        name: None,
        extra: Default::default(),
    }];

    assert_eq!(
        media_plan_chat(&messages, &Map::new()).modalities(),
        &[Modality::Video]
    );
}

#[test]
fn media_plan_detects_audio() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![ContentPart::AudioUrl {
            audio_url: AudioUrl {
                url: "https://example.com/clip.wav".to_string().into(),
                extra: Default::default(),
            },
            extra: Default::default(),
        }]),
        name: None,
        extra: Default::default(),
    }];

    assert_eq!(
        media_plan_chat(&messages, &Map::new()).modalities(),
        &[Modality::Audio]
    );
}

#[test]
fn media_plan_is_empty_for_string_text() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Text("Hello".to_string()),
        name: None,
        extra: Default::default(),
    }];

    assert!(media_plan_chat(&messages, &Map::new()).is_empty());
}

#[test]
fn media_plan_is_empty_for_text_parts() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![ContentPart::Text {
            text: "Just text".to_string(),
            extra: Default::default(),
        }]),
        name: None,
        extra: Default::default(),
    }];

    assert!(media_plan_chat(&messages, &Map::new()).is_empty());
}

#[test]
fn extracts_image_media_part() {
    let messages = vec![
        ChatMessage::System {
            ext: Default::default(),
            content: MessageContent::Text("You are helpful".to_string()),
            name: None,
            extra: Default::default(),
        },
        ChatMessage::User {
            ext: Default::default(),
            content: MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "Describe this:".to_string(),
                    extra: Default::default(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "https://example.com/image.jpg".to_string().into(),
                        detail: Some("high".to_string()),
                        max_long_side_pixel: None,
                        extra: Default::default(),
                    },
                    extra: Default::default(),
                },
            ]),
            name: None,
            extra: Default::default(),
        },
    ];

    let parts = extract_media_parts(&messages);
    assert_eq!(parts.len(), 1);

    match &parts[0] {
        MediaContentPart::ImageUrl { url, detail, .. } => {
            assert_eq!(url.as_str(), "https://example.com/image.jpg");
            assert_eq!(*detail, Some(ImageDetail::High));
        }
        _ => panic!("Expected ImageUrl part"),
    }
}

/// Extracting a `video_url` content part preserves its URL and parsed `detail` tier.
#[test]
fn extracts_video_media_part() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![ContentPart::VideoUrl {
            video_url: VideoUrl {
                url: "https://example.com/video.mp4".to_string().into(),
                detail: Some("high".to_string()),
                fps: None,
                max_long_side_pixel: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        }]),
        name: None,
        extra: Default::default(),
    }];

    let parts = extract_media_parts(&messages);
    assert_eq!(parts.len(), 1);
    match &parts[0] {
        MediaContentPart::VideoUrl { url, detail, .. } => {
            assert_eq!(url.as_str(), "https://example.com/video.mp4");
            assert_eq!(*detail, Some(ImageDetail::High));
        }
        _ => panic!("Expected VideoUrl part"),
    }
}

#[test]
fn extracts_audio_url_media_part() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![ContentPart::AudioUrl {
            audio_url: AudioUrl {
                url: "https://example.com/audio.wav".to_string().into(),
                extra: Default::default(),
            },
            extra: Default::default(),
        }]),
        name: None,
        extra: Default::default(),
    }];

    let parts = extract_media_parts(&messages);
    assert_eq!(parts.len(), 1);
    match &parts[0] {
        MediaContentPart::AudioUrl { url, .. } => {
            assert_eq!(url.as_str(), "https://example.com/audio.wav");
        }
        _ => panic!("Expected AudioUrl part"),
    }
}

#[test]
fn extracts_inline_audio_as_a_shared_base64_source() {
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![ContentPart::InputAudio {
            input_audio: InputAudio {
                data: "UklGRg==".to_string().into(),
                format: "wav".to_string(),
                extra: Default::default(),
            },
            extra: Default::default(),
        }]),
        name: None,
        extra: Default::default(),
    }];
    let request_data = request_text(&messages);

    assert_eq!(
        media_plan_chat(&messages, &Map::new()).modalities(),
        &[Modality::Audio]
    );

    let parts = extract_media_parts(&messages);
    assert_eq!(parts.len(), 1);
    match &parts[0] {
        MediaContentPart::AudioBase64 {
            media_type, data, ..
        } => {
            assert_eq!(media_type, "audio/wav");
            assert_eq!(data.as_str(), "UklGRg==");
            assert!(
                std::ptr::eq(data.as_ptr(), request_data),
                "the plan copied the audio text"
            );
        }
        _ => panic!("Expected AudioBase64 part"),
    }
}

/// The start of the text the first part of the first message carries:
/// its url, or its base64 data.
fn request_text(messages: &[ChatMessage]) -> *const u8 {
    let ChatMessage::User {
        content: MessageContent::Parts(parts),
        ..
    } = &messages[0]
    else {
        panic!("a user message with parts")
    };
    match &parts[0] {
        ContentPart::ImageUrl { image_url, .. } => image_url.url.as_ptr(),
        ContentPart::InputAudio { input_audio, .. } => input_audio.data.as_ptr(),
        _ => panic!("an image or audio part"),
    }
}

#[test]
fn the_plan_shares_the_request_image_text() {
    let data_url = format!("data:image/png;base64,{}", "A".repeat(4096));
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![ContentPart::ImageUrl {
            image_url: ImageUrl {
                url: data_url.into(),
                detail: None,
                max_long_side_pixel: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        }]),
        name: None,
        extra: Default::default(),
    }];
    let request_url = request_text(&messages);

    let plan = media_plan_chat(&messages, &Map::new());
    match &plan.parts()[0] {
        MediaContentPart::ImageUrl { url, .. } => assert!(
            std::ptr::eq(url.as_ptr(), request_url),
            "the plan copied the payload"
        ),
        _ => panic!("Expected ImageUrl part"),
    }
}

#[test]
fn the_plan_shares_a_messages_base64_image_text() {
    let payload = "A".repeat(4096);
    let messages = vec![InputMessage {
        role: Role::User,
        content: InputContent::Blocks(vec![InputContentBlock::Image(ImageBlock {
            source: ImageSource::Base64 {
                media_type: "image/png".to_string(),
                data: payload.into(),
            },
            cache_control: None,
        })]),
    }];
    let InputContent::Blocks(blocks) = &messages[0].content else {
        panic!("blocks")
    };
    let InputContentBlock::Image(ImageBlock {
        source: ImageSource::Base64 { data, .. },
        ..
    }) = &blocks[0]
    else {
        panic!("a base64 image block")
    };
    let request_data = data.as_ptr();

    let plan = media_plan_messages(&messages);
    match &plan.parts()[0] {
        MediaContentPart::ImageBase64 {
            media_type, data, ..
        } => {
            assert_eq!(media_type, "image/png");
            assert!(
                std::ptr::eq(data.as_ptr(), request_data),
                "the plan re-encoded the payload"
            );
        }
        _ => panic!("Expected ImageBase64 part"),
    }
}

/// `parse_detail` accepts `auto`, `default`, `low`, and `high` case-insensitively.
#[test]
fn test_parse_detail() {
    assert_eq!(parse_detail("auto"), Some(ImageDetail::Auto));
    assert_eq!(parse_detail("Auto"), Some(ImageDetail::Auto));
    assert_eq!(parse_detail("default"), Some(ImageDetail::Auto));
    assert_eq!(parse_detail("DEFAULT"), Some(ImageDetail::Auto));
    assert_eq!(parse_detail("LOW"), Some(ImageDetail::Low));
    assert_eq!(parse_detail("high"), Some(ImageDetail::High));
    assert_eq!(parse_detail("unknown"), None);
}

/// A file image makes no media part, as this gateway cannot fetch the
/// file: the plan holds the other images only, and the message
/// conversion refuses the file image by name.
#[test]
fn media_plan_messages_leaves_a_file_image_out() {
    let messages = vec![InputMessage {
        role: Role::User,
        content: InputContent::Blocks(vec![
            InputContentBlock::Image(ImageBlock {
                source: ImageSource::File {
                    file_id: "file_1".to_string(),
                },
                cache_control: None,
            }),
            InputContentBlock::Image(ImageBlock {
                source: ImageSource::Url {
                    url: "https://example.com/chart.png".to_string().into(),
                },
                cache_control: None,
            }),
        ]),
    }];

    let plan = media_plan_messages(&messages);
    assert_eq!(plan.count(Modality::Image), 1);
}

#[test]
fn media_plan_messages_counts_images_inside_tool_results() {
    use openai_protocol::messages::{
        TextBlock, ToolResultBlock, ToolResultContent, ToolResultContentBlock,
    };

    let image = |data: &str| ImageBlock {
        source: ImageSource::Base64 {
            media_type: "image/png".to_string(),
            data: data.to_string().into(),
        },
        cache_control: None,
    };
    let messages = vec![InputMessage {
        role: Role::User,
        content: InputContent::Blocks(vec![
            InputContentBlock::ToolResult(ToolResultBlock {
                tool_use_id: "tu_1".to_string(),
                content: Some(ToolResultContent::Blocks(vec![
                    ToolResultContentBlock::Text(TextBlock {
                        text: "screenshot taken".to_string(),
                        cache_control: None,
                        citations: None,
                    }),
                    ToolResultContentBlock::Image(image("AAAA")),
                ])),
                is_error: None,
                cache_control: None,
            }),
            InputContentBlock::Image(image("BBBB")),
        ]),
    }];

    let plan = media_plan_messages(&messages);
    assert_eq!(plan.modalities(), &[Modality::Image]);
    assert_eq!(plan.count(Modality::Image), 2);
    // Block order: the tool result's image comes before the top-level one.
    let payloads: Vec<&str> = plan
        .parts()
        .iter()
        .map(|part| match part {
            MediaContentPart::ImageBase64 { data, .. } => data.as_str(),
            _ => panic!("tool result images are base64 image parts"),
        })
        .collect();
    assert_eq!(payloads, ["AAAA", "BBBB"]);
}

#[test]
fn media_plan_messages_ignores_text_only_tool_results() {
    use openai_protocol::messages::{ToolResultBlock, ToolResultContent};

    let messages = vec![InputMessage {
        role: Role::User,
        content: InputContent::Blocks(vec![InputContentBlock::ToolResult(ToolResultBlock {
            tool_use_id: "tu_1".to_string(),
            content: Some(ToolResultContent::String("4".to_string())),
            is_error: None,
            cache_control: None,
        })]),
    }];

    assert!(media_plan_messages(&messages).is_empty());
}

#[test]
fn a_media_type_with_a_comma_keeps_the_data_url_form() {
    let messages = vec![InputMessage {
        role: Role::User,
        content: InputContent::Blocks(vec![InputContentBlock::Image(ImageBlock {
            source: ImageSource::Base64 {
                media_type: "image/png,x".to_string(),
                data: "AAAA".to_string().into(),
            },
            cache_control: None,
        })]),
    }];
    match &media_plan_messages(&messages).parts()[0] {
        MediaContentPart::ImageUrl { url, .. } => {
            assert_eq!(url.as_str(), "data:image/png,x;base64,AAAA");
        }
        _ => panic!("expected the data URL form"),
    }
    let messages = vec![ChatMessage::User {
        ext: Default::default(),
        content: MessageContent::Parts(vec![ContentPart::InputAudio {
            input_audio: InputAudio {
                data: "UklGRg==".to_string().into(),
                format: "wav,x".to_string(),
                extra: Default::default(),
            },
            extra: Default::default(),
        }]),
        name: None,
        extra: Default::default(),
    }];
    match &extract_media_parts(&messages)[0] {
        MediaContentPart::AudioUrl { url, .. } => {
            assert_eq!(url.as_str(), "data:audio/wav,x;base64,UklGRg==");
        }
        _ => panic!("expected the data URL form"),
    }
}

/// A plan that holds a video part carries the rate the request states,
/// beside its parts and not in them: the parts stay as written, so the
/// request is routed as it is without the key. A value that is no finite
/// number above zero is no rate; one outside the range a part's own rate is
/// held to is the stated rate alone, which no clip carries as its own; and a
/// plan without a video part reads no key.
#[test]
fn a_requests_video_rate_is_carried_beside_the_parts() {
    let plan = |part: Value, media_io_kwargs: Value| {
        let request: openai_protocol::chat::ChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "checkpoint",
                "media_io_kwargs": media_io_kwargs,
                "messages": [{"role": "user", "content": [part]}]
            }))
            .unwrap();
        media_plan_chat(&request.messages, &request.other)
    };
    let video = || serde_json::json!({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}});
    let image =
        serde_json::json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}});

    let stated = plan(video(), serde_json::json!({"video": {"fps": 2}}));
    assert_eq!(stated.request_video_fps(), Some(2.0));
    assert!(stated.is_forwardable(), "the rate is no hint of a part");
    // Both ends of the range are the rate a clip can carry; a finite rate
    // above zero outside it is the stated rate and rides no clip.
    for (word, rate, in_range) in [
        (serde_json::json!(0.2), 0.2, true),
        (serde_json::json!(5), 5.0, true),
        (serde_json::json!(5.0), 5.0, true),
        (serde_json::json!(0.19), 0.19, false),
        (serde_json::json!(5.1), 5.1, false),
        (serde_json::json!(9), 9.0, false),
    ] {
        let read = plan(video(), serde_json::json!({"video": {"fps": word}}));
        assert_eq!(read.stated_video_fps(), Some(rate), "{rate}");
        assert_eq!(read.request_video_fps(), in_range.then_some(rate), "{rate}");
    }
    for no_rate in [
        serde_json::json!({"video": {"fps": 0}}),
        serde_json::json!({"video": {"fps": -1}}),
        serde_json::json!({"video": {"fps": "2"}}),
        serde_json::json!({"video": {"num_frames": 8}}),
        serde_json::json!({"image": {"fps": 2}}),
        serde_json::json!("fps"),
    ] {
        let read = plan(video(), no_rate.clone());
        assert_eq!(
            (read.stated_video_fps(), read.request_video_fps()),
            (None, None),
            "{no_rate}"
        );
    }
    let read = plan(image, serde_json::json!({"video": {"fps": 2}}));
    assert_eq!(
        (read.stated_video_fps(), read.request_video_fps()),
        (None, None)
    );
}

/// A plan that holds a video part carries the count of frames the request
/// states, beside its parts and not in them, with or without a rate. A value
/// that is no whole number from 1 to 65,535 is no count, and a plan without a
/// video part reads no key.
#[test]
fn a_requests_frame_count_is_carried_beside_the_parts() {
    let plan = |part: Value, media_io_kwargs: Value| {
        let request: openai_protocol::chat::ChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "checkpoint",
                "media_io_kwargs": media_io_kwargs,
                "messages": [{"role": "user", "content": [part]}]
            }))
            .unwrap();
        media_plan_chat(&request.messages, &request.other)
    };
    let video = || serde_json::json!({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}});
    let image =
        serde_json::json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}});

    let stated = plan(video(), serde_json::json!({"video": {"num_frames": 8}}));
    assert_eq!(stated.request_video_frames(), Some(8));
    assert_eq!(stated.request_video_fps(), None);
    assert!(stated.is_forwardable(), "the count is no hint of a part");
    let both = plan(
        video(),
        serde_json::json!({"video": {"fps": 2, "num_frames": 65535}}),
    );
    assert_eq!(
        (both.request_video_fps(), both.request_video_frames()),
        (Some(2.0), Some(65535))
    );
    for no_count in [
        serde_json::json!({"video": {"num_frames": 0}}),
        serde_json::json!({"video": {"num_frames": -1}}),
        serde_json::json!({"video": {"num_frames": 8.5}}),
        serde_json::json!({"video": {"num_frames": "8"}}),
        serde_json::json!({"video": {"num_frames": 65536}}),
        serde_json::json!({"image": {"num_frames": 8}}),
        serde_json::json!("num_frames"),
    ] {
        assert_eq!(
            plan(video(), no_count.clone()).request_video_frames(),
            None,
            "{no_count}"
        );
    }
    assert_eq!(
        plan(image, serde_json::json!({"video": {"num_frames": 8}})).request_video_frames(),
        None
    );
}

/// A plan that holds an image or a video part carries the long-side caps the
/// request states (`mm_processor_kwargs`), beside its parts and not in them:
/// the request is routed as it is without the key, and a part takes the cap
/// of its modality only for the gateway's own pipeline. A word of another
/// type, a word the processor refuses and a modality whose own scope is
/// stated give no cap, and a plan without an image or a video part reads no
/// key.
#[test]
fn a_requests_size_words_are_carried_beside_the_parts() {
    let plan = |part: Value, mm_processor_kwargs: Value| {
        let request: openai_protocol::chat::ChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "checkpoint",
                "mm_processor_kwargs": mm_processor_kwargs,
                "messages": [{"role": "user", "content": [part]}]
            }))
            .unwrap();
        media_plan_chat(&request.messages, &request.other)
    };
    // The cap the one part of a plan is sized under in the gateway's pipeline.
    let cap = |plan: MediaPlan| match plan.into_parts(true).pop() {
        Some(
            MediaContentPart::ImageUrl {
                max_long_side_pixel,
                ..
            }
            | MediaContentPart::VideoUrl {
                max_long_side_pixel,
                ..
            },
        ) => max_long_side_pixel,
        _ => None,
    };
    let image = || serde_json::json!({"type": "image_url", "image_url": {"url": "https://example.com/a.png"}});
    let video = || serde_json::json!({"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}});

    let stated = plan(video(), serde_json::json!({"detail": "low"}));
    assert!(stated.is_forwardable(), "the caps are no hint of a part");
    assert_eq!(cap(stated), Some(504));
    assert_eq!(
        cap(plan(image(), serde_json::json!({"detail": "low"}))),
        Some(672)
    );
    let both = || serde_json::json!({"max_long_side_pixel": 1008, "detail": null});
    assert_eq!(cap(plan(image(), both())), Some(1008));
    assert_eq!(cap(plan(video(), both())), Some(1008));
    let scoped = || serde_json::json!({"detail": "high", "videos_kwargs": {"detail": "low"}});
    assert_eq!(cap(plan(image(), scoped())), Some(3584));
    assert_eq!(cap(plan(video(), scoped())), None);
    for no_cap in [
        serde_json::json!({"detail": "LOW"}),
        serde_json::json!({"detail": 1}),
        serde_json::json!({"max_long_side_pixel": "672"}),
        serde_json::json!({"max_long_side_pixel": 672.5}),
        serde_json::json!({"max_long_side_pixel": -672}),
        serde_json::json!({"detail": "low", "max_long_side_pixel": true}),
        serde_json::json!({"num_frames": 8}),
        serde_json::json!("low"),
    ] {
        assert_eq!(cap(plan(image(), no_cap.clone())), None, "{no_cap}");
    }
    let text = serde_json::json!({"type": "text", "text": "words"});
    let _unread = plan(text, serde_json::json!({"detail": "low"})).with_request_words(
        || panic!("no video part reads the rate"),
        || panic!("no image or video part reads the key"),
    );
}

/// Where the family sizes a part by a long-side cap, an image or video part
/// that names neither `max_long_side_pixel` nor `detail` takes the cap the
/// request states for its modality; a part's own `max_long_side_pixel` or
/// `detail` wins over request-level `mm_processor_kwargs`, and under another
/// family the parts stay as written.
#[test]
fn a_part_without_a_cap_takes_the_requests() {
    let caps = |sized_by_cap: bool| {
        let request: openai_protocol::chat::ChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "checkpoint",
                "mm_processor_kwargs": {"detail": "low"},
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    {"type": "image_url", "image_url": {
                        "url": "https://example.com/a-auto.png", "detail": "auto"
                    }},
                    {"type": "image_url", "image_url": {
                        "url": "https://example.com/b.png", "max_long_side_pixel": 1008
                    }},
                    {"type": "image_url", "image_url": {
                        "url": "https://example.com/c.png", "detail": "high"
                    }},
                    {"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}},
                    {"type": "video_url", "video_url": {
                        "url": "https://example.com/a-default.mp4", "detail": "default"
                    }},
                    {"type": "video_url", "video_url": {
                        "url": "https://example.com/b.mp4", "detail": "high"
                    }}
                ]}]
            }))
            .unwrap();
        media_plan_chat(&request.messages, &request.other)
            .into_parts(sized_by_cap)
            .into_iter()
            .map(|part| match part {
                MediaContentPart::ImageUrl {
                    detail,
                    max_long_side_pixel,
                    ..
                }
                | MediaContentPart::VideoUrl {
                    detail,
                    max_long_side_pixel,
                    ..
                } => (detail, max_long_side_pixel),
                _ => (None, None),
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        caps(true),
        [
            (None, Some(672)),
            (Some(ImageDetail::Auto), Some(672)),
            (None, Some(1008)),
            (Some(ImageDetail::High), None),
            (None, Some(504)),
            (Some(ImageDetail::Auto), Some(504)),
            (Some(ImageDetail::High), None),
        ]
    );
    assert_eq!(
        caps(false),
        [
            (None, None),
            (Some(ImageDetail::Auto), None),
            (None, Some(1008)),
            (Some(ImageDetail::High), None),
            (None, None),
            (Some(ImageDetail::Auto), None),
            (Some(ImageDetail::High), None),
        ]
    );
}

/// A template that takes each message as one string and one that takes a
/// parts list. Neither has a branch for a developer message, so the renderer
/// hands such a message to them as a system message and merges the system
/// messages at the front. `<IMG>` is the image placeholder of both.
const STRING_TEMPLATE: &str = "{% for message in messages %}<|{{ message['role'] }}|>{{ message['content'] }}<|end|>{% endfor %}";
const PARTS_TEMPLATE: &str = "{% for message in messages %}<|{{ message['role'] }}|>{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for part in message['content'] %}{% if part['type'] == 'image' %}<IMG>{% elif part['type'] == 'text' %}{{ part['text'] }}{% endif %}{% endfor %}{% endif %}<|end|>{% endfor %}";

/// The content of a message with the image `name` and a text that names it.
fn image(name: &str) -> Value {
    serde_json::json!([
        {"type": "image_url", "image_url": {"url": format!("https://example.com/{name}.png")}},
        {"type": "text", "text": format!("about-{name}")}
    ])
}

/// The images of a chat request by name, as the prompt `template` renders
/// holds them (the text behind a placeholder names its image) and as the
/// plan of the request lists them, or the refusal that stands in its place.
fn images_in_prompt_and_plan(
    template: &str,
    messages: Value,
) -> (Vec<String>, Result<Vec<String>, String>) {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer.set_chat_template(template.to_string()).unwrap();
    images_of(&tokenizer, "m", "<IMG>", messages)
}

fn images_of(
    tokenizer: &dyn Tokenizer,
    model: &str,
    placeholder: &str,
    messages: Value,
) -> (Vec<String>, Result<Vec<String>, String>) {
    let request: openai_protocol::chat::ChatCompletionRequest =
        serde_json::from_value(serde_json::json!({"model": model, "messages": messages})).unwrap();
    let prompt = process_chat_messages(&request, tokenizer, Some(placeholder))
        .unwrap()
        .text;
    let in_prompt = prompt
        .split(placeholder)
        .skip(1)
        .map(|behind| {
            let name = behind.split("about-").nth(1).unwrap();
            name.split(['<', '\n']).next().unwrap().to_string()
        })
        .collect();
    let plan = media_plan_chat_as_rendered(&request.messages, &request.other, tokenizer, None);
    let in_plan = plan.map(|plan| {
        plan.parts()
            .iter()
            .map(|part| match part {
                MediaContentPart::ImageUrl { url, .. } => url
                    .trim_start_matches("https://example.com/")
                    .trim_end_matches(".png")
                    .to_string(),
                _ => panic!("an image part"),
            })
            .collect()
    });
    (in_prompt, in_plan)
}

/// A template handed one string a message, with no branch for a developer
/// message: the renderer merges the system messages at the front, their
/// media written in their texts, so the plan lists those media first. In
/// request order the first placeholder would take the image of the other.
#[test]
fn a_plan_follows_the_system_messages_a_string_template_merges() {
    let rows: [(Value, &[&str]); 2] = [
        (
            serde_json::json!([
                {"role": "developer", "content": "be brief"},
                {"role": "user", "content": image("A")},
                {"role": "system", "content": image("B")}
            ]),
            &["B", "A"],
        ),
        (
            serde_json::json!([
                {"role": "user", "content": image("A")},
                {"role": "developer", "content": image("B")}
            ]),
            &["B", "A"],
        ),
    ];
    for (messages, order) in rows {
        let (in_prompt, in_plan) = images_in_prompt_and_plan(STRING_TEMPLATE, messages);
        assert_eq!(in_prompt, order);
        assert_eq!(in_plan.unwrap(), order);
    }
}

/// An assistant message calling `ids`.
fn calls(ids: &[&str]) -> Value {
    let calls: Vec<Value> = ids
        .iter()
        .map(|id| serde_json::json!({"id": id, "type": "function", "function": {"name": "shot", "arguments": "{}"}}))
        .collect();
    serde_json::json!({"role": "assistant", "content": "", "tool_calls": calls})
}

/// A tool message answering the call `id`.
fn result(id: &str, content: Value) -> Value {
    serde_json::json!({"role": "tool", "tool_call_id": id, "content": content})
}

#[test]
fn a_plan_follows_the_tool_results_the_deepseek_v41_renderer_writes_in_call_order() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tokenizer.json");
    std::fs::write(
        &path,
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41"}"#,
    )
    .unwrap();
    let tokenizer = llm_tokenizer::HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap();
    let ask = serde_json::json!({"role": "user", "content": "take the screenshots"});
    let two_images = serde_json::json!([
        {"type": "image_url", "image_url": {"url": "https://example.com/B1.png"}},
        {"type": "text", "text": "about-B1"},
        {"type": "image_url", "image_url": {"url": "https://example.com/B2.png"}},
        {"type": "text", "text": "about-B2"}
    ]);
    let rows = [
        (
            "two results out of call order",
            vec![
                ask.clone(),
                calls(&["c1", "c2"]),
                result("c2", image("B")),
                result("c1", image("A")),
            ],
            vec!["A", "B"],
        ),
        (
            "a user message inside the run",
            vec![
                ask.clone(),
                calls(&["a", "b"]),
                result("b", image("B")),
                serde_json::json!({"role": "user", "content": image("C")}),
                result("a", image("A")),
            ],
            vec!["A", "C", "B"],
        ),
        (
            "three results in neither call order nor its reverse",
            vec![
                ask.clone(),
                calls(&["a", "b", "c"]),
                result("b", image("B")),
                result("c", image("C")),
                result("a", image("A")),
            ],
            vec!["A", "B", "C"],
        ),
        (
            "a result with two images",
            vec![
                ask.clone(),
                calls(&["a", "b"]),
                result("b", two_images),
                result("a", image("A")),
            ],
            vec!["A", "B1", "B2"],
        ),
        (
            "one tool result",
            vec![
                ask.clone(),
                calls(&["a", "b"]),
                result("b", image("B")),
                serde_json::json!({"role": "user", "content": image("C")}),
            ],
            vec!["B", "C"],
        ),
    ];
    for (row, messages, images) in rows {
        for model in ["deepseek-ai/DeepSeek-V4.1-Flash-1214", "agent-7"] {
            let (in_prompt, in_plan) = images_of(
                &tokenizer,
                model,
                "<｜deepseek_image｜>",
                Value::from(messages.clone()),
            );
            assert_eq!(in_prompt, images, "{row}, {model}");
            assert_eq!(in_plan.unwrap(), images, "{row}, {model}");
        }
    }
}

/// A renderer that writes tool results in request order: the plan keeps
/// that order.
#[test]
fn a_plan_keeps_the_request_order_of_tool_results_a_template_does_not_sort() {
    let messages = serde_json::json!([
        {"role": "user", "content": "take two screenshots"},
        calls(&["a", "b"]),
        result("b", image("B")),
        result("a", image("A"))
    ]);
    for template in [STRING_TEMPLATE, PARTS_TEMPLATE] {
        let (in_prompt, in_plan) = images_in_prompt_and_plan(template, messages.clone());
        assert_eq!(in_prompt, ["B", "A"]);
        assert_eq!(in_plan.unwrap(), in_prompt);
    }
}

/// A template that takes a parts list gets the texts of the merged system
/// messages alone: their media reach no prompt. No plan lists such media:
/// the request is answered with the refusal, which names the role of the
/// message, also where the image the prompt holds stands ahead of it.
#[test]
fn a_media_part_a_parts_template_merges_away_is_refused() {
    let rows: [(Value, &str); 3] = [
        (
            serde_json::json!([
                {"role": "developer", "content": "be brief"},
                {"role": "user", "content": image("A")},
                {"role": "system", "content": image("B")}
            ]),
            "in a system message",
        ),
        (
            serde_json::json!([
                {"role": "user", "content": image("A")},
                {"role": "developer", "content": image("B")}
            ]),
            "in a developer message",
        ),
        (
            serde_json::json!([
                {"role": "developer", "content": image("B")},
                {"role": "user", "content": image("A")},
                {"role": "system", "content": "be brief"}
            ]),
            "in a developer message",
        ),
    ];
    for (messages, named) in rows {
        let (in_prompt, in_plan) = images_in_prompt_and_plan(PARTS_TEMPLATE, messages);
        assert_eq!(in_prompt, ["A"]);
        let refusal = in_plan.unwrap_err();
        assert!(refusal.contains(named), "{refusal}");
        assert!(refusal.contains("carries none of its media"), "{refusal}");
    }
}

/// Where the renderer merges nothing the plan keeps the request order: no
/// developer message, a system message at the first place, a developer
/// message at the first place.
#[test]
fn a_plan_keeps_the_request_order_where_nothing_merges() {
    let user_then_system = || {
        serde_json::json!([
            {"role": "user", "content": image("A")},
            {"role": "system", "content": image("B")}
        ])
    };
    let system_then_user = || {
        serde_json::json!([
            {"role": "system", "content": image("B")},
            {"role": "user", "content": image("A")}
        ])
    };
    let developer_then_user = serde_json::json!([
        {"role": "developer", "content": image("B")},
        {"role": "user", "content": image("A")}
    ]);
    let rows: [(&str, Value, &[&str]); 5] = [
        (STRING_TEMPLATE, user_then_system(), &["A", "B"]),
        (STRING_TEMPLATE, system_then_user(), &["B", "A"]),
        (PARTS_TEMPLATE, user_then_system(), &["A", "B"]),
        (PARTS_TEMPLATE, system_then_user(), &["B", "A"]),
        (PARTS_TEMPLATE, developer_then_user, &["B", "A"]),
    ];
    for (template, messages, order) in rows {
        let (in_prompt, in_plan) = images_in_prompt_and_plan(template, messages);
        assert_eq!(in_prompt, order);
        assert_eq!(in_plan.unwrap(), order);
    }
}

/// The role asked of the tokenizer is the one the message serializes with,
/// which is the one the renderer reads.
#[test]
fn a_role_is_named_as_its_message_serializes() {
    let messages: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
        {"role": "tool", "content": "t", "tool_call_id": "call_1"},
        {"role": "function", "content": "f", "name": "lookup"},
        {"role": "developer", "content": "d"},
        {"role": "root", "content": "r"}
    ]))
    .unwrap();
    assert_eq!(messages.len(), 7);
    for message in &messages {
        assert_eq!(
            serde_json::to_value(message).unwrap()["role"],
            role(message)
        );
    }
}

/// The second door carries the words of a request as the first does: a plan
/// listed as the prompt holds its media sizes each image under the long-side
/// cap the request states for it.
#[test]
fn a_plan_listed_as_rendered_carries_the_requests_size_words() {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(STRING_TEMPLATE.to_string())
        .unwrap();
    let request: openai_protocol::chat::ChatCompletionRequest =
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "mm_processor_kwargs": {"detail": "low"},
            "messages": [
                {"role": "developer", "content": "be brief"},
                {"role": "user", "content": image("A")},
                {"role": "system", "content": image("B")}
            ]
        }))
        .unwrap();
    let sized: Vec<_> =
        media_plan_chat_as_rendered(&request.messages, &request.other, &tokenizer, None)
            .unwrap()
            .into_parts(true)
            .into_iter()
            .map(|part| match part {
                MediaContentPart::ImageUrl {
                    url,
                    max_long_side_pixel,
                    ..
                } => (url.to_string(), max_long_side_pixel),
                _ => panic!("an image part"),
            })
            .collect();
    assert_eq!(
        sized,
        [
            ("https://example.com/B.png".to_string(), Some(672)),
            ("https://example.com/A.png".to_string(), Some(672))
        ]
    );
}

/// A clip a system message holds is a video part of the plan like any other:
/// through both doors the plan carries the count of frames the request
/// states for its clips.
#[test]
fn a_clip_in_a_system_message_takes_the_requests_frame_count() {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase).unwrap();
    tokenizer
        .set_chat_template(STRING_TEMPLATE.to_string())
        .unwrap();
    let request: openai_protocol::chat::ChatCompletionRequest =
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "media_io_kwargs": {"video": {"num_frames": 8}},
            "messages": [
                {"role": "user", "content": "describe the clip"},
                {"role": "system", "content": [
                    {"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}}
                ]}
            ]
        }))
        .unwrap();
    let as_sent = media_plan_chat(&request.messages, &request.other);
    let as_rendered =
        media_plan_chat_as_rendered(&request.messages, &request.other, &tokenizer, None).unwrap();
    for plan in [as_sent, as_rendered] {
        assert_eq!(plan.request_video_frames(), Some(8));
        let clips: Vec<_> = plan
            .into_parts(true)
            .into_iter()
            .map(|part| match part {
                MediaContentPart::VideoUrl { url, .. } => url.to_string(),
                _ => panic!("a video part"),
            })
            .collect();
        assert_eq!(clips, ["https://example.com/a.mp4"]);
    }
}
