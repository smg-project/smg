//! Multimodal content detection and extraction.
//!
//! Both the chat completion pipeline (`ChatMessage`) and the Messages API
//! pipeline (`InputMessage`) funnel into the shared processing core; only the
//! detection and extraction differ, because the input message types differ.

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

/// Extract media parts from OpenAI chat messages, in the order `messages`
/// yields them, converting protocol `ContentPart` to multimodal crate
/// `MediaContentPart`; a part's text (a URL, a data URL, base64 audio) is
/// shared with the request, not copied.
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
                    ContentPart::ImageUrl { image_url, .. } => {
                        let detail = image_url.detail.as_deref().and_then(parse_detail);
                        parts.push(MediaContentPart::ImageUrl {
                            url: Arc::clone(&image_url.url),
                            detail,
                            uuid: None,
                            max_long_side_pixel: image_url.max_long_side_pixel,
                        });
                    }
                    ContentPart::AudioUrl { audio_url, .. } => {
                        parts.push(MediaContentPart::AudioUrl {
                            url: Arc::clone(&audio_url.url),
                            uuid: None,
                        });
                    }
                    ContentPart::InputAudio { input_audio, .. }
                        if media_type_is_plain(&input_audio.format) =>
                    {
                        parts.push(MediaContentPart::AudioBase64 {
                            media_type: format!("audio/{}", input_audio.format),
                            data: Arc::clone(&input_audio.data),
                            uuid: None,
                        });
                    }
                    ContentPart::InputAudio { input_audio, .. } => {
                        parts.push(MediaContentPart::AudioUrl {
                            url: Arc::new(format!(
                                "data:audio/{};base64,{}",
                                input_audio.format, input_audio.data
                            )),
                            uuid: None,
                        });
                    }
                    ContentPart::VideoUrl { video_url, .. } => {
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

/// What a chat request states for sampling its video clips, the rate and then
/// the count of frames: `fps` (frames per second) and `num_frames` of
/// `media_io_kwargs.video`, an engine extension carried in the request's
/// passthrough fields. A rate that is no finite number above zero is no rate
/// (the plan says which placement reads one outside the range a part's own
/// rate is held to), and a count that is no whole number from 1 to 65,535 is
/// no count: the clips are sampled as if that word were absent, and the
/// request is not refused for it.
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

/// The long-side caps a chat request states for its image and video parts
/// that name none (the image cap, then the clip cap): the `detail` and
/// `max_long_side_pixel` words of `mm_processor_kwargs`, an engine extension
/// carried in the request's passthrough fields, read by the rule of the
/// family those words belong to
/// ([`llm_multimodal::minimax_resize::request_long_sides`]). A word of
/// another type than the engine's processor takes is no cap for either
/// modality, and a modality whose own scope the request also states
/// (`images_kwargs`, `videos_kwargs`) keeps its sizes: the parts are sized as
/// if the key were absent, and the request is not refused for it.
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

/// Build the canonical ordered media plan for Chat Completions input, from
/// the request's messages and its passthrough fields: a plan that holds a
/// video part carries the rate and the count of frames the request states
/// for its clips ([`request_video_words`]), a plan that holds an image or a
/// video part the long-side caps it states for them
/// ([`request_long_sides`]), and no other plan reads either key. The media
/// stand in request order; [`media_plan_chat_as_rendered`] lists them as the
/// prompt holds them.
pub(crate) fn media_plan_chat(messages: &[ChatMessage], other: &Map<String, Value>) -> MediaPlan {
    plan_of_parts(extract_media_parts(messages), other)
}

/// The plan of a chat request over its media `parts`, as both doors build it:
/// each carries the rate, the count of frames and the long-side caps the
/// request states.
fn plan_of_parts(parts: Vec<MediaContentPart>, other: &Map<String, Value>) -> MediaPlan {
    MediaPlan::new(parts)
        .with_request_words(|| request_video_words(other), || request_long_sides(other))
}

/// A message's role as its JSON form names it, which is the name a chat
/// template's renderer reads.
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

/// [`media_plan_chat`] with the media in the order the prompt `tokenizer`
/// renders holds them, the order a plan must list them in: the k-th
/// placeholder of the prompt takes the k-th item of the plan. The order is
/// read from the role rewrites of the renderer and their merge, or from the
/// order of the calls a renderer writes tool results in
/// ([`media_parts_as_rendered`]), which are what is played: where they move
/// nothing, and under a renderer that moves messages another way (it is not
/// played), the media stand in request order. A request without media asks
/// nothing of the tokenizer, and the plan is built once, over the list that
/// stands.
///
/// `Err` is the refusal of a request with a media part in a message the
/// rendered prompt leaves out: no prompt holds those media, so no plan lists
/// them, and the stage answers the sentence before anything of the request
/// is counted, fetched or sent.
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

/// The media parts of `messages` in the order the prompt holds them, where
/// the role rewrites of the renderer and their merge move messages, or where
/// the renderer writes tool results in the order of their calls; `None`
/// where both leave the request order. The tokenizer says which messages'
/// media the prompt holds and in what order
/// ([`Tokenizer::rendered_message_order`], by `tools`, how many tools the
/// request declares), so no rule of a template is kept here; that answer
/// plays the rewrites and their merge alone, and where it is `None`,
/// [`Tokenizer::rendered_tool_result_order`] plays the order of the calls,
/// asked for a request with two tool messages or more (fewer hold nothing to
/// move). A renderer that moves messages another way is not played. A
/// message the answer leaves out reaches the prompt as text alone (the merge
/// under a parts-list template keeps the text parts of the messages it
/// merges), so a media part in one is answered as an `Err` with the sentence
/// of the refusal: no check behind this one sees it on every road (a road
/// whose workers process the media holds the prompt to no anchor count).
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

/// Parse an OpenAI or MiniMax detail string (`auto`, `default`, `low`, `high`)
/// to multimodal [`ImageDetail`], mapping `"default"` to [`ImageDetail::Auto`].
fn parse_detail(detail: &str) -> Option<ImageDetail> {
    ImageDetail::parse(detail)
}

// ---------------------------------------------------------------------------
// Messages API multimodal detection and extraction
// ---------------------------------------------------------------------------

/// Extract media parts from Messages API input messages,
/// converting `InputContentBlock::Image` to multimodal crate `MediaContentPart`.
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
                // Images inside a tool result enter the plan where the tool
                // result stands, in block order: `convert_user_message` renders
                // them into the user content at that same position.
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

/// Whether a base64 part may stand for the data URL `data:<media_type>;base64,<data>`:
/// a `,` in the media type would move the delimiter a data URL parser splits
/// on, so such a type keeps the data URL form and its parsing.
fn media_type_is_plain(media_type: &str) -> bool {
    !media_type.contains(',')
}

/// Convert a Messages API image block to a media part for the connector: a
/// base64 source travels as its media type and its text, shared with the
/// request; a URL is shared the same way. A file source names a file of the
/// public API's Files API, which this gateway cannot fetch, so it makes no
/// part: the message conversion refuses the block by name.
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

/// Build the canonical ordered media plan for Messages API input.
pub(crate) fn media_plan_messages(messages: &[InputMessage]) -> MediaPlan {
    MediaPlan::new(extract_media_parts_messages(messages))
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/detect/tests.rs"]
mod tests;
