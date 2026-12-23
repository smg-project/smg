use std::io;

use bytes::BytesMut;
use openai_protocol::{
    chat::{ChatMessageDelta, ChatMessageDeltaRef, ChatStreamChoice, ChatStreamChoiceRef},
    common::{ToolCallDelta, ToolChoice, Usage},
    completion::CompletionStreamChoice,
};
use serde::Serialize;
use serde_json::json;
use tracing::error;

use crate::routers::grpc::{proto_wrapper::ProtoOutputLogProbs, spec::ChatResponseSpec};

/// The frame buffer as serde's sink, one `extend_from_slice` per write: the `bytes` writer adapter
/// slices each write to the remaining room, costly on every JSON token.
pub(super) struct FrameSink<'a>(pub(super) &'a mut BytesMut);

impl io::Write for FrameSink<'_> {
    #[inline]
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        self.0.extend_from_slice(src);
        Ok(src.len())
    }

    #[inline]
    fn write_all(&mut self, src: &[u8]) -> io::Result<()> {
        self.0.extend_from_slice(src);
        Ok(())
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) const CHUNK_FLUSH_BYTES: usize = 16 * 1024;

/// Taken at the first write after a full frame left, not at the flush, so a paced engine's buffer
/// reclaims its allocation in place.
pub(super) const FRAME_ROOM: usize = 2 * CHUNK_FLUSH_BYTES;

pub(super) const CHAT_BURST_MARK: usize = CHUNK_FLUSH_BYTES / 8;

/// One frame's room, not `FRAME_ROOM`: the chat loop reserves at every frame's mark before it knows
/// the frame will fill, and a frame in flight pins its whole allocation.
pub(super) const CHAT_BURST_ROOM: usize = CHUNK_FLUSH_BYTES + 2 * CHAT_BURST_MARK;

/// The SSE frame of one chat stream's chunks; the head up to `"choices":[` is serialized once and
/// copied in front of each chunk.
pub(crate) struct ChatChunkFrame {
    head: Vec<u8>,
}

impl ChatChunkFrame {
    const CHOICES: &'static [u8] = b",\"choices\":[";

    pub(crate) fn new(
        request_id: &str,
        model: &str,
        created: u64,
        system_fingerprint: Option<&str>,
    ) -> Self {
        let mut head = Vec::with_capacity(192);
        head.extend_from_slice(b"data: {\"id\":");
        push_json(&mut head, request_id);
        head.extend_from_slice(b",\"object\":\"chat.completion.chunk\",\"created\":");
        push_json(&mut head, &created);
        head.extend_from_slice(b",\"model\":");
        push_json(&mut head, model);
        if let Some(system_fingerprint) = system_fingerprint {
            head.extend_from_slice(b",\"system_fingerprint\":");
            push_json(&mut head, system_fingerprint);
        }
        head.extend_from_slice(Self::CHOICES);
        Self { head }
    }

    pub(crate) fn write_chunk<C: Serialize>(
        &self,
        buffer: &mut BytesMut,
        choice: &C,
        usage: Option<&Usage>,
        emit_usage_null: bool,
    ) {
        let start = buffer.len();
        buffer.extend_from_slice(&self.head);
        let serialized = serde_json::to_writer(FrameSink(buffer), choice);
        Self::close_chunk(buffer, start, serialized, usage, emit_usage_null);
    }

    pub(super) fn write_chunk_with_prompt<C: Serialize>(
        &self,
        buffer: &mut BytesMut,
        prompt_text: &str,
        choice: &C,
        usage: Option<&Usage>,
        emit_usage_null: bool,
    ) {
        let start = buffer.len();
        buffer.extend_from_slice(&self.head[..self.head.len() - Self::CHOICES.len()]);
        buffer.extend_from_slice(b",\"prompt_text\":");
        push_json(FrameSink(buffer), prompt_text);
        buffer.extend_from_slice(Self::CHOICES);
        let serialized = serde_json::to_writer(FrameSink(buffer), choice);
        Self::close_chunk(buffer, start, serialized, usage, emit_usage_null);
    }

    /// Same bytes as [`Self::write_chunk`] (pinned by test).
    pub(super) fn write_text_delta(
        &self,
        buffer: &mut BytesMut,
        index: u32,
        field: TextDelta,
        text: &str,
        usage: Option<&Usage>,
        emit_usage_null: bool,
    ) {
        let start = buffer.len();
        buffer.extend_from_slice(&self.head);
        buffer.extend_from_slice(b"{\"index\":");
        push_json(FrameSink(buffer), &index);
        buffer.extend_from_slice(field.opener());
        push_json(FrameSink(buffer), text);
        buffer.extend_from_slice(b"},\"logprobs\":null,\"finish_reason\":null}");
        Self::close_chunk(buffer, start, Ok(()), usage, emit_usage_null);
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the delta writer's inputs plus the logprobs view, its cut and its decode, not state"
    )]
    pub(super) fn write_text_delta_logprobs_view(
        &self,
        buffer: &mut BytesMut,
        index: u32,
        field: TextDelta,
        text: &str,
        view: ProtoOutputLogProbs<'_>,
        requested: usize,
        decode: impl Fn(u32) -> String,
        usage: Option<&Usage>,
        emit_usage_null: bool,
    ) {
        let start = buffer.len();
        buffer.extend_from_slice(&self.head);
        buffer.extend_from_slice(b"{\"index\":");
        push_json(FrameSink(buffer), &index);
        buffer.extend_from_slice(field.opener());
        push_json(FrameSink(buffer), text);
        buffer.extend_from_slice(b"},\"logprobs\":");
        push_logprobs_view(buffer, view, requested, &decode);
        buffer.extend_from_slice(b",\"finish_reason\":null}");
        Self::close_chunk(buffer, start, Ok(()), usage, emit_usage_null);
    }

    pub(crate) fn write_usage_chunk(&self, buffer: &mut BytesMut, usage: &Usage) {
        let start = buffer.len();
        buffer.extend_from_slice(&self.head);
        Self::close_chunk(buffer, start, Ok(()), Some(usage), false);
    }

    fn close_chunk(
        buffer: &mut BytesMut,
        start: usize,
        mut serialized: serde_json::Result<()>,
        usage: Option<&Usage>,
        emit_usage_null: bool,
    ) {
        if serialized.is_ok() {
            buffer.extend_from_slice(b"]");
            if let Some(usage) = usage {
                buffer.extend_from_slice(b",\"usage\":");
                serialized = serde_json::to_writer(FrameSink(buffer), usage);
            } else if emit_usage_null {
                buffer.extend_from_slice(b",\"usage\":null");
            }
        }
        match serialized {
            Ok(()) => buffer.extend_from_slice(b"}"),
            Err(e) => {
                error!("Failed to serialize SSE chunk: {}", e);
                buffer.truncate(start);
                buffer.extend_from_slice(b"data: {\"error\":\"serialization_failed\"}");
            }
        }
        buffer.extend_from_slice(b"\n\n");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TextDelta {
    Content,
    Reasoning,
}

impl TextDelta {
    fn opener(self) -> &'static [u8] {
        match self {
            TextDelta::Content => b",\"delta\":{\"content\":",
            TextDelta::Reasoning => b",\"delta\":{\"reasoning_content\":",
        }
    }
}

/// Both structs are matched with no rest pattern, so a field added to either is a compile error
/// until this read covers it.
pub(super) fn text_delta<'a>(choice: &'a ChatStreamChoiceRef<'_>) -> Option<(TextDelta, &'a str)> {
    let ChatStreamChoiceRef {
        index: _,
        delta,
        logprobs: _,
        finish_reason: None,
        matched_stop: None,
    } = choice
    else {
        return None;
    };
    let (field, text) = match delta {
        ChatMessageDeltaRef {
            role: None,
            content: Some(text),
            tool_calls: None,
            reasoning_content: None,
        } => (TextDelta::Content, text.as_ref()),
        ChatMessageDeltaRef {
            role: None,
            content: None,
            tool_calls: None,
            reasoning_content: Some(text),
        } => (TextDelta::Reasoning, text.as_ref()),
        _ => return None,
    };
    Some((field, text))
}

/// Byte for byte as serde writes the converted ChatLogProbs; a view without a position is
/// `"content":null`, as the conversion leaves the list out.
fn push_logprobs_view(
    buffer: &mut BytesMut,
    view: ProtoOutputLogProbs<'_>,
    requested: usize,
    decode: &impl Fn(u32) -> String,
) {
    buffer.extend_from_slice(b"{\"content\":");
    if view.is_empty() {
        buffer.extend_from_slice(b"null");
    } else {
        buffer.extend_from_slice(b"[");
        for (at, position) in view.positions().enumerate() {
            if at > 0 {
                buffer.extend_from_slice(b",");
            }
            let token = decode(position.token_id);
            push_logprob_token(buffer, &token, position.logprob, Some(token.as_bytes()));
            buffer.extend_from_slice(b",\"top_logprobs\":[");
            let candidates = position.top_logprobs.iter().take(requested);
            for (at, (token_id, logprob)) in candidates.enumerate() {
                if at > 0 {
                    buffer.extend_from_slice(b",");
                }
                let text: &str = if token_id == position.token_id {
                    &token
                } else {
                    &decode(token_id)
                };
                push_logprob_token(buffer, text, logprob, Some(text.as_bytes()));
                buffer.extend_from_slice(b"}");
            }
            buffer.extend_from_slice(b"]}");
        }
        buffer.extend_from_slice(b"]");
    }
    buffer.extend_from_slice(b",\"refusal\":null}");
}

/// The caller closes the entry.
fn push_logprob_token(buffer: &mut BytesMut, token: &str, logprob: f32, bytes: Option<&[u8]>) {
    buffer.extend_from_slice(b"{\"token\":");
    push_json(FrameSink(buffer), token);
    buffer.extend_from_slice(b",\"logprob\":");
    push_json(FrameSink(buffer), &logprob);
    buffer.extend_from_slice(b",\"bytes\":");
    push_byte_list(buffer, bytes);
}

fn push_byte_list(buffer: &mut BytesMut, bytes: Option<&[u8]>) {
    let Some(bytes) = bytes else {
        buffer.extend_from_slice(b"null");
        return;
    };
    buffer.extend_from_slice(b"[");
    for (at, &byte) in bytes.iter().enumerate() {
        if at > 0 {
            buffer.extend_from_slice(b",");
        }
        let mut digits = [0u8; 3];
        let mut rest = byte;
        let mut from = digits.len();
        loop {
            from -= 1;
            digits[from] = b'0' + rest % 10;
            rest /= 10;
            if rest == 0 {
                break;
            }
        }
        buffer.extend_from_slice(&digits[from..]);
    }
    buffer.extend_from_slice(b"]");
}

/// Serializing a string, an integer, a float or a value made of them into memory cannot fail.
pub(super) fn push_json<W: io::Write, T: Serialize + ?Sized>(writer: W, value: &T) {
    let _ = serde_json::to_writer(writer, value);
}

/// The stream only appends to the choice's text, so the escaped form is extended in step instead of
/// re-escaping the whole text per event.
#[derive(Default)]
pub(super) struct EscapedText(Vec<u8>);

impl EscapedText {
    pub(super) fn push_str(&mut self, text: &str) {
        let start = self.0.len();
        push_json(&mut self.0, text);
        self.0.pop();
        self.0.remove(start);
    }

    pub(super) fn write_literal(&self, buffer: &mut BytesMut) {
        buffer.extend_from_slice(b"\"");
        buffer.extend_from_slice(&self.0);
        buffer.extend_from_slice(b"\"");
    }
}

/// A stream that asks for usage writes `"usage":null` last, where serde writes `usage`, as the
/// public API does on every chunk before the usage chunk.
pub(super) struct CompletionChunkFrame {
    head: Vec<u8>,
    tail: Vec<u8>,
}

impl CompletionChunkFrame {
    pub(super) fn new(
        request_id: &str,
        model: &str,
        created: u64,
        system_fingerprint: Option<&str>,
        usage_null_placeholder: bool,
    ) -> Self {
        let mut head = Vec::with_capacity(128);
        head.extend_from_slice(b"data: {\"id\":");
        push_json(&mut head, request_id);
        head.extend_from_slice(b",\"object\":\"text_completion\",\"created\":");
        push_json(&mut head, &created);
        head.extend_from_slice(b",\"choices\":[");
        let mut tail = Vec::with_capacity(96);
        tail.extend_from_slice(b"],\"model\":");
        push_json(&mut tail, model);
        if let Some(system_fingerprint) = system_fingerprint {
            tail.extend_from_slice(b",\"system_fingerprint\":");
            push_json(&mut tail, system_fingerprint);
        }
        if usage_null_placeholder {
            tail.extend_from_slice(b",\"usage\":null");
        }
        tail.extend_from_slice(b"}\n\n");
        Self { head, tail }
    }

    pub(super) fn write_chunk(&self, buffer: &mut BytesMut, choice: &CompletionStreamChoice) {
        let start = buffer.len();
        buffer.extend_from_slice(&self.head);
        match Self::write_choice(buffer, choice) {
            Ok(()) => buffer.extend_from_slice(&self.tail),
            Err(e) => {
                error!("Failed to serialize completion SSE chunk: {}", e);
                buffer.truncate(start);
                buffer.extend_from_slice(b"data: ");
                let error_msg = json!({
                    "error": {
                        "message": format!("Failed to serialize completion chunk: {e}"),
                        "type": "internal_error"
                    }
                })
                .to_string();
                buffer.extend_from_slice(error_msg.as_bytes());
                buffer.extend_from_slice(b"\n\n");
            }
        }
    }

    fn write_choice(
        buffer: &mut BytesMut,
        choice: &CompletionStreamChoice,
    ) -> serde_json::Result<()> {
        // No rest pattern: a field added to the choice is a compile error until it is written.
        let CompletionStreamChoice {
            text,
            index,
            logprobs,
            finish_reason,
        } = choice;
        buffer.extend_from_slice(b"{\"text\":");
        push_json(FrameSink(buffer), text);
        buffer.extend_from_slice(b",\"index\":");
        push_json(FrameSink(buffer), index);
        buffer.extend_from_slice(b",\"logprobs\":");
        match logprobs {
            // The logprobs' `Serialize` lives in another crate, so their write
            // keeps the fallible path rather than the infallible one.
            Some(logprobs) => serde_json::to_writer(FrameSink(buffer), logprobs)?,
            None => buffer.extend_from_slice(b"null"),
        }
        buffer.extend_from_slice(b",\"finish_reason\":");
        match finish_reason {
            Some(finish_reason) => push_json(FrameSink(buffer), finish_reason),
            None => buffer.extend_from_slice(b"null"),
        }
        buffer.extend_from_slice(b"}");
        Ok(())
    }
}

/// The OpenAI API opens a text stream with `{"role":"assistant","content":"","refusal":null}`, a
/// forced tool call with `{"role":"assistant","content":null}`.
#[derive(Serialize)]
pub(super) struct OpeningChoice {
    index: u32,
    delta: OpeningDelta,
    logprobs: (),
    finish_reason: (),
}

#[derive(Serialize)]
struct OpeningDelta {
    role: &'static str,
    content: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    refusal: Option<()>,
}

pub(super) fn opening_choice(index: u32, opens_tool_call: bool) -> OpeningChoice {
    OpeningChoice {
        index,
        delta: if opens_tool_call {
            OpeningDelta {
                role: "assistant",
                content: None,
                refusal: None,
            }
        } else {
            OpeningDelta {
                role: "assistant",
                content: Some(""),
                refusal: Some(()),
            }
        },
        logprobs: (),
        finish_reason: (),
    }
}

pub(super) fn forces_tool_call(spec: &ChatResponseSpec) -> bool {
    spec.tools.as_ref().is_some_and(|tools| !tools.is_empty())
        && spec
            .tool_choice
            .as_ref()
            .is_some_and(ToolChoice::forces_call)
}

pub(crate) fn assistant_choice(
    index: u32,
    content: Option<String>,
    reasoning_content: Option<String>,
    tool_calls: Option<Vec<ToolCallDelta>>,
) -> ChatStreamChoice {
    ChatStreamChoice {
        index,
        delta: ChatMessageDelta {
            role: None,
            content,
            tool_calls,
            reasoning_content,
        },
        logprobs: None,
        finish_reason: None,
        matched_stop: None,
    }
}
