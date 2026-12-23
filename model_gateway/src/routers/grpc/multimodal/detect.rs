use std::{num::NonZeroU16, sync::Arc};

use llm_multimodal::{ImageDetail, MediaContentPart};
use llm_tokenizer::traits::{Tokenizer, ToolTurn};
use openai_protocol::{
    chat::{ChatMessage, MessageContent},
    common::ContentPart,
    messages::{ImageBlock, ImageSource, InputContent, InputContentBlock, InputMessage, Role},
};
use serde_json::{Map, Value};

use super::plan::MediaPlan;
use crate::routers::grpc::utils::message_utils::tool_result_image_blocks;

pub(crate) fn chat_has_media(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|msg| {
        let content = match msg {
            ChatMessage::User { content, .. }
            | ChatMessage::System { content, .. }
            | ChatMessage::Developer { content, .. }
            | ChatMessage::Tool { content, .. }
            | ChatMessage::Root { content, .. } => Some(content),
            ChatMessage::Assistant { .. } | ChatMessage::Function { .. } => None,
        };
        matches!(content, Some(MessageContent::Parts(parts)) if parts.iter().any(|part| match part {
            ContentPart::ImageUrl { .. }
            | ContentPart::AudioUrl { .. }
            | ContentPart::InputAudio { .. }
            | ContentPart::VideoUrl { .. } => true,
            ContentPart::Text { .. } | ContentPart::Refusal { .. } | ContentPart::Unknown(_) => {
                false
            }
        }))
    })
}

fn extract_media_parts<'a>(
    messages: impl IntoIterator<Item = &'a ChatMessage>,
) -> Vec<MediaContentPart> {
    let mut parts = Vec::new();

    for msg in messages {
        let content = match msg {
            ChatMessage::User { content, .. } => Some(content),
            ChatMessage::System { content, .. } => Some(content),
            ChatMessage::Developer { content, .. } => Some(content),
            ChatMessage::Tool { content, .. } => Some(content),
            ChatMessage::Root { content, .. } => Some(content),
            ChatMessage::Assistant { .. } | ChatMessage::Function { .. } => None,
        };

        if let Some(MessageContent::Parts(message_parts)) = content {
            for part in message_parts {
                match part {
                    ContentPart::ImageUrl { image_url } => {
                        let detail = image_url.detail.as_deref().and_then(parse_detail);
                        parts.push(MediaContentPart::ImageUrl {
                            url: Arc::clone(&image_url.url),
                            detail,
                            uuid: None,
                            max_long_side_pixel: image_url.max_long_side_pixel,
                        });
                    }
                    ContentPart::AudioUrl { audio_url } => {
                        parts.push(MediaContentPart::AudioUrl {
                            url: Arc::clone(&audio_url.url),
                            uuid: None,
                        });
                    }
                    ContentPart::InputAudio { input_audio }
                        if media_type_is_plain(&input_audio.format) =>
                    {
                        parts.push(MediaContentPart::AudioBase64 {
                            media_type: format!("audio/{}", input_audio.format),
                            data: Arc::clone(&input_audio.data),
                            uuid: None,
                        });
                    }
                    ContentPart::InputAudio { input_audio } => {
                        parts.push(MediaContentPart::AudioUrl {
                            url: Arc::new(format!(
                                "data:audio/{};base64,{}",
                                input_audio.format, input_audio.data
                            )),
                            uuid: None,
                        });
                    }
                    ContentPart::VideoUrl { video_url } => {
                        let detail = video_url.detail.as_deref().and_then(parse_detail);
                        parts.push(MediaContentPart::VideoUrl {
                            url: Arc::clone(&video_url.url),
                            detail,
                            uuid: None,
                            fps: video_url.fps,
                            max_long_side_pixel: video_url.max_long_side_pixel,
                        });
                    }
                    ContentPart::Text { .. } | ContentPart::Refusal { .. } => {}
                    // Chat preparation rejects unknown parts before building the media plan.
                    ContentPart::Unknown(_) => {}
                }
            }
        }
    }

    parts
}

/// A rate that is not a finite number above zero, or a count outside 1 to 65,535, is ignored
/// and the request is not refused for it.
fn request_video_words(other: &Map<String, Value>) -> (Option<f64>, Option<NonZeroU16>) {
    let Some(video) = other
        .get("media_io_kwargs")
        .and_then(|words| words.get("video"))
    else {
        return (None, None);
    };
    (
        video
            .get("fps")
            .and_then(Value::as_f64)
            .filter(|fps| fps.is_finite() && *fps > 0.0),
        video
            .get("num_frames")
            .and_then(Value::as_u64)
            .and_then(|count| NonZeroU16::new(u16::try_from(count).ok()?)),
    )
}

fn request_long_sides(other: &Map<String, Value>) -> (Option<u32>, Option<u32>) {
    let Some(words) = other.get("mm_processor_kwargs").and_then(Value::as_object) else {
        return (None, None);
    };
    let detail = match words.get("detail") {
        None | Some(Value::Null) => None,
        Some(Value::String(detail)) => Some(detail.as_str()),
        Some(_) => return (None, None),
    };
    let cap = match words.get("max_long_side_pixel") {
        None | Some(Value::Null) => None,
        Some(cap) => match cap.as_u64().and_then(|cap| u32::try_from(cap).ok()) {
            Some(cap) => Some(cap),
            None => return (None, None),
        },
    };
    let (image, video) = llm_multimodal::minimax_resize::request_long_sides(detail, cap);
    (
        image.filter(|_| !words.contains_key("images_kwargs")),
        video.filter(|_| !words.contains_key("videos_kwargs")),
    )
}

pub(crate) fn media_plan_chat(messages: &[ChatMessage], other: &Map<String, Value>) -> MediaPlan {
    plan_of_parts(extract_media_parts(messages), other)
}

fn plan_of_parts(parts: Vec<MediaContentPart>, other: &Map<String, Value>) -> MediaPlan {
    MediaPlan::new(parts)
        .with_request_words(|| request_video_words(other), || request_long_sides(other))
}

fn role(message: &ChatMessage) -> &'static str {
    match message {
        ChatMessage::System { .. } => "system",
        ChatMessage::User { .. } => "user",
        ChatMessage::Assistant { .. } => "assistant",
        ChatMessage::Tool { .. } => "tool",
        ChatMessage::Function { .. } => "function",
        ChatMessage::Developer { .. } => "developer",
        ChatMessage::Root { .. } => "root",
    }
}

/// The k-th placeholder of the prompt takes the k-th item of the plan; `Err` refuses a request with
/// a media part in a message the rendered prompt leaves out.
pub(crate) fn media_plan_chat_as_rendered(
    messages: &[ChatMessage],
    other: &Map<String, Value>,
    tokenizer: &dyn Tokenizer,
    tools: Option<usize>,
) -> Result<MediaPlan, String> {
    let parts = extract_media_parts(messages);
    let parts = if parts.is_empty() {
        parts
    } else {
        match media_parts_as_rendered(messages, tokenizer, tools) {
            Some(rendered) => rendered?,
            None => parts,
        }
    };
    Ok(plan_of_parts(parts, other))
}

fn media_parts_as_rendered(
    messages: &[ChatMessage],
    tokenizer: &dyn Tokenizer,
    tools: Option<usize>,
) -> Option<Result<Vec<MediaContentPart>, String>> {
    let roles: Vec<&str> = messages.iter().map(role).collect();
    let order = tokenizer
        .rendered_message_order(&roles, tools)
        .or_else(|| tool_result_order(messages, tokenizer))?;
    let mut rendered = vec![false; messages.len()];
    for &place in &order {
        if let Some(seen) = rendered.get_mut(place) {
            *seen = true;
        }
    }
    let left_out_with_media = messages
        .iter()
        .zip(&rendered)
        .find(|&(message, &seen)| !seen && !extract_media_parts([message]).is_empty());
    if let Some((message, _)) = left_out_with_media {
        return Some(Err(format!(
            "Unsupported media part in a {} message for gRPC backends: the model's chat \
             template renders that message as text alone and carries none of its media",
            role(message)
        )));
    }
    Some(Ok(extract_media_parts(
        order.iter().filter_map(|&place| messages.get(place)),
    )))
}

fn tool_result_order(messages: &[ChatMessage], tokenizer: &dyn Tokenizer) -> Option<Vec<usize>> {
    messages
        .iter()
        .filter(|message| matches!(message, ChatMessage::Tool { .. }))
        .nth(1)?;
    let turns: Vec<ToolTurn<'_>> = messages
        .iter()
        .map(|message| match message {
            ChatMessage::User { .. } => ToolTurn::User,
            ChatMessage::Tool { tool_call_id, .. } => ToolTurn::Result(tool_call_id),
            ChatMessage::Assistant {
                tool_calls: Some(calls),
                ..
            } => ToolTurn::Calls(calls.iter().map(|call| call.id.as_str()).collect()),
            _ => ToolTurn::Other,
        })
        .collect();
    tokenizer.rendered_tool_result_order(&turns)
}

fn parse_detail(detail: &str) -> Option<ImageDetail> {
    ImageDetail::parse(detail)
}

pub(crate) fn messages_has_media(messages: &[InputMessage]) -> bool {
    let supported = |image: &ImageBlock| match &image.source {
        ImageSource::Base64 { .. } | ImageSource::Url { .. } => true,
        ImageSource::File { .. } => false,
    };
    messages.iter().any(|msg| {
        msg.role == Role::User
            && matches!(&msg.content, InputContent::Blocks(blocks) if blocks.iter().any(|block| {
                match block {
                    InputContentBlock::Image(image) => supported(image),
                    InputContentBlock::ToolResult(tr) => tool_result_image_blocks(tr).any(supported),
                    _ => false,
                }
            }))
    })
}

fn extract_media_parts_messages(messages: &[InputMessage]) -> Vec<MediaContentPart> {
    let mut parts = Vec::new();

    for msg in messages {
        if msg.role != Role::User {
            continue;
        }
        let blocks = match &msg.content {
            InputContent::Blocks(blocks) => blocks,
            InputContent::String(_) => continue,
        };

        for block in blocks {
            match block {
                InputContentBlock::Image(image_block) => {
                    parts.extend(image_media_part(image_block));
                }
                // Images inside a tool result enter the plan where the tool result stands, in block
                // order, matching `convert_user_message`.
                InputContentBlock::ToolResult(tool_result) => {
                    parts
                        .extend(tool_result_image_blocks(tool_result).filter_map(image_media_part));
                }
                InputContentBlock::Text(_) => {}
                _ => {}
            }
        }
    }

    parts
}

/// A `,` in the media type would move the delimiter a data URL parser splits on, so such a type
/// keeps the data URL form.
fn media_type_is_plain(media_type: &str) -> bool {
    !media_type.contains(',')
}

fn image_media_part(image_block: &ImageBlock) -> Option<MediaContentPart> {
    Some(match &image_block.source {
        ImageSource::Base64 { media_type, data } if media_type_is_plain(media_type) => {
            MediaContentPart::ImageBase64 {
                media_type: media_type.clone(),
                data: Arc::clone(data),
                detail: None,
                uuid: None,
                max_long_side_pixel: None,
            }
        }
        ImageSource::Base64 { media_type, data } => MediaContentPart::ImageUrl {
            url: Arc::new(format!("data:{media_type};base64,{data}")),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        },
        ImageSource::Url { url } => MediaContentPart::ImageUrl {
            url: Arc::clone(url),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        },
        ImageSource::File { .. } => return None,
    })
}

pub(crate) fn media_plan_messages(messages: &[InputMessage]) -> MediaPlan {
    MediaPlan::new(extract_media_parts_messages(messages))
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/detect/tests.rs"]
mod tests;
