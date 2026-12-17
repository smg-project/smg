// OpenAI Realtime API wire-format event types
// https://platform.openai.com/docs/api-reference/realtime
//
// Client-to-server and server-to-client events, sent over WebSocket, WebRTC or SIP.
//
// Session configuration types live in `realtime_session`, conversation items in
// `realtime_conversation`, responses and usage in `realtime_response`, and event type
// string constants in `event_types`.

use serde::{Deserialize, Serialize};

use crate::{
    event_types::{RealtimeClientEvent, RealtimeServerEvent},
    realtime_conversation::RealtimeConversationItem,
    realtime_response::{RealtimeResponse, RealtimeResponseCreateParams},
    realtime_session::{RealtimeSessionCreateRequest, RealtimeTranscriptionSessionCreateRequest},
};

/// A client-to-server event in the OpenAI Realtime API, tagged by `type`.
///
/// Large payloads (`SessionConfig` 624 B, `RealtimeResponseCreateParams` 384 B) are
/// `Box`-ed so the enum stays ≈224 bytes instead of ≈648.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ClientEvent {
    #[serde(rename = "session.update")]
    SessionUpdate {
        session: Box<SessionConfig>,
        event_id: Option<String>,
    },

    #[serde(rename = "conversation.item.create")]
    ConversationItemCreate {
        item: RealtimeConversationItem,
        event_id: Option<String>,
        previous_item_id: Option<String>,
    },

    #[serde(rename = "conversation.item.delete")]
    ConversationItemDelete {
        item_id: String,
        event_id: Option<String>,
    },

    #[serde(rename = "conversation.item.retrieve")]
    ConversationItemRetrieve {
        item_id: String,
        event_id: Option<String>,
    },

    /// Truncates a previous assistant message's audio.
    #[serde(rename = "conversation.item.truncate")]
    ConversationItemTruncate {
        audio_end_ms: u32,
        content_index: u32,
        item_id: String,
        event_id: Option<String>,
    },

    /// WARNING: `audio` is a base64 blob that can be very large. Avoid logging this variant
    /// with `Debug` in production; prefer `event_type()`.
    #[serde(rename = "input_audio_buffer.append")]
    InputAudioBufferAppend {
        audio: String,
        event_id: Option<String>,
    },

    #[serde(rename = "input_audio_buffer.clear")]
    InputAudioBufferClear { event_id: Option<String> },

    /// Commits the buffer as a user message.
    #[serde(rename = "input_audio_buffer.commit")]
    InputAudioBufferCommit { event_id: Option<String> },

    /// WebRTC/SIP only: cuts off the current audio response.
    #[serde(rename = "output_audio_buffer.clear")]
    OutputAudioBufferClear { event_id: Option<String> },

    #[serde(rename = "response.cancel")]
    ResponseCancel {
        event_id: Option<String>,
        response_id: Option<String>,
    },

    #[serde(rename = "response.create")]
    ResponseCreate {
        event_id: Option<String>,
        response: Option<Box<RealtimeResponseCreateParams>>,
    },

    /// Any unrecognized `type`; no data is kept. A proxy should forward the raw frame instead of
    /// re-serializing.
    #[serde(other)]
    Unknown,
}

impl ClientEvent {
    /// The event type string (e.g. `"session.update"`), or `"unknown"` for `Unknown`.
    pub fn event_type(&self) -> &str {
        self.to_event_type()
            .map(|e| e.as_str())
            .unwrap_or("unknown")
    }

    /// The matching `RealtimeClientEvent` constant, or `None` for `Unknown`.
    pub fn to_event_type(&self) -> Option<RealtimeClientEvent> {
        match self {
            ClientEvent::SessionUpdate { .. } => Some(RealtimeClientEvent::SessionUpdate),
            ClientEvent::ConversationItemCreate { .. } => {
                Some(RealtimeClientEvent::ConversationItemCreate)
            }
            ClientEvent::ConversationItemDelete { .. } => {
                Some(RealtimeClientEvent::ConversationItemDelete)
            }
            ClientEvent::ConversationItemRetrieve { .. } => {
                Some(RealtimeClientEvent::ConversationItemRetrieve)
            }
            ClientEvent::ConversationItemTruncate { .. } => {
                Some(RealtimeClientEvent::ConversationItemTruncate)
            }
            ClientEvent::InputAudioBufferAppend { .. } => {
                Some(RealtimeClientEvent::InputAudioBufferAppend)
            }
            ClientEvent::InputAudioBufferClear { .. } => {
                Some(RealtimeClientEvent::InputAudioBufferClear)
            }
            ClientEvent::InputAudioBufferCommit { .. } => {
                Some(RealtimeClientEvent::InputAudioBufferCommit)
            }
            ClientEvent::OutputAudioBufferClear { .. } => {
                Some(RealtimeClientEvent::OutputAudioBufferClear)
            }
            ClientEvent::ResponseCancel { .. } => Some(RealtimeClientEvent::ResponseCancel),
            ClientEvent::ResponseCreate { .. } => Some(RealtimeClientEvent::ResponseCreate),
            ClientEvent::Unknown => None,
        }
    }
}

/// A server-to-client event in the OpenAI Realtime API, tagged by `type`.
///
/// Large payloads (`SessionConfig` 624 B, `RealtimeResponse` 352 B) are
/// `Box`-ed so the enum stays ≈232 bytes instead of ≈656.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ServerEvent {
    /// Emitted when a connection is established, with the default session config.
    #[serde(rename = "session.created")]
    SessionCreated {
        event_id: String,
        session: Box<SessionConfig>,
    },

    /// Emitted after a successful `session.update`.
    #[serde(rename = "session.updated")]
    SessionUpdated {
        event_id: String,
        session: Box<SessionConfig>,
    },

    /// Emitted right after session creation, when the conversation is created.
    #[serde(rename = "conversation.created")]
    ConversationCreated {
        conversation: Conversation,
        event_id: String,
    },

    /// Legacy event: a conversation item was created.
    #[serde(rename = "conversation.item.created")]
    ConversationItemCreated {
        event_id: String,
        item: RealtimeConversationItem,
        previous_item_id: Option<String>,
    },

    /// Emitted when an item is added to the default conversation.
    #[serde(rename = "conversation.item.added")]
    ConversationItemAdded {
        event_id: String,
        item: RealtimeConversationItem,
        previous_item_id: Option<String>,
    },

    #[serde(rename = "conversation.item.done")]
    ConversationItemDone {
        event_id: String,
        item: RealtimeConversationItem,
        previous_item_id: Option<String>,
    },

    #[serde(rename = "conversation.item.deleted")]
    ConversationItemDeleted { event_id: String, item_id: String },

    /// Emitted in response to `conversation.item.retrieve`.
    #[serde(rename = "conversation.item.retrieved")]
    ConversationItemRetrieved {
        event_id: String,
        item: RealtimeConversationItem,
    },

    /// An assistant audio message item was truncated.
    #[serde(rename = "conversation.item.truncated")]
    ConversationItemTruncated {
        audio_end_ms: u32,
        content_index: u32,
        event_id: String,
        item_id: String,
    },

    #[serde(rename = "conversation.item.input_audio_transcription.completed")]
    InputAudioTranscriptionCompleted {
        content_index: u32,
        event_id: String,
        item_id: String,
        transcript: String,
        usage: TranscriptionUsage,
        logprobs: Option<Vec<LogProbProperties>>,
        /// The languages detected in the audio; an empty list means none
        /// could be detected reliably.
        languages: Option<Vec<TranscriptionLanguage>>,
    },

    #[serde(rename = "conversation.item.input_audio_transcription.delta")]
    InputAudioTranscriptionDelta {
        event_id: String,
        item_id: String,
        content_index: Option<u32>,
        delta: Option<String>,
        logprobs: Option<Vec<LogProbProperties>>,
    },

    #[serde(rename = "conversation.item.input_audio_transcription.failed")]
    InputAudioTranscriptionFailed {
        content_index: u32,
        error: TranscriptionError,
        event_id: String,
        item_id: String,
    },

    /// A transcription segment was identified; used with diarization models.
    #[serde(rename = "conversation.item.input_audio_transcription.segment")]
    InputAudioTranscriptionSegment {
        id: String,
        content_index: u32,
        /// The segment's end, in seconds, at the precision the upstream wrote it.
        end: f64,
        event_id: String,
        item_id: String,
        speaker: String,
        /// The segment's start, in seconds.
        start: f64,
        text: String,
    },

    #[serde(rename = "input_audio_buffer.cleared")]
    InputAudioBufferCleared { event_id: String },

    #[serde(rename = "input_audio_buffer.committed")]
    InputAudioBufferCommitted {
        event_id: String,
        item_id: String,
        previous_item_id: Option<String>,
    },

    /// Speech detected in the audio buffer (server VAD mode).
    #[serde(rename = "input_audio_buffer.speech_started")]
    InputAudioBufferSpeechStarted {
        audio_start_ms: u32,
        event_id: String,
        item_id: String,
    },

    /// End of speech detected (server VAD mode).
    #[serde(rename = "input_audio_buffer.speech_stopped")]
    InputAudioBufferSpeechStopped {
        audio_end_ms: u32,
        event_id: String,
        item_id: String,
    },

    /// The server VAD idle timeout (`idle_timeout_ms`) fired.
    #[serde(rename = "input_audio_buffer.timeout_triggered")]
    InputAudioBufferTimeoutTriggered {
        audio_end_ms: u32,
        audio_start_ms: u32,
        event_id: String,
        item_id: String,
    },

    /// SIP only. The one server event without an `event_id` (per the OpenAI spec): code that
    /// reads `event_id` from every server event must special-case it.
    #[serde(rename = "input_audio_buffer.dtmf_event_received")]
    InputAudioBufferDtmfEventReceived { event: String, received_at: i64 },

    /// WebRTC/SIP only: the server began streaming audio to the client.
    #[serde(rename = "output_audio_buffer.started")]
    OutputAudioBufferStarted {
        event_id: String,
        response_id: String,
    },

    /// WebRTC/SIP only: the output audio buffer was completely drained.
    #[serde(rename = "output_audio_buffer.stopped")]
    OutputAudioBufferStopped {
        event_id: String,
        response_id: String,
    },

    /// WebRTC/SIP only: the output audio buffer was cleared (user interrupt or explicit
    /// `output_audio_buffer.clear`).
    #[serde(rename = "output_audio_buffer.cleared")]
    OutputAudioBufferCleared {
        event_id: String,
        response_id: String,
    },

    /// A response was created, with status `in_progress`.
    #[serde(rename = "response.created")]
    ResponseCreated {
        event_id: String,
        response: Box<RealtimeResponse>,
    },

    #[serde(rename = "response.done")]
    ResponseDone {
        event_id: String,
        response: Box<RealtimeResponse>,
    },

    #[serde(rename = "response.output_item.added")]
    ResponseOutputItemAdded {
        event_id: String,
        item: RealtimeConversationItem,
        output_index: u32,
        response_id: String,
    },

    #[serde(rename = "response.output_item.done")]
    ResponseOutputItemDone {
        event_id: String,
        item: RealtimeConversationItem,
        output_index: u32,
        response_id: String,
    },

    #[serde(rename = "response.content_part.added")]
    ResponseContentPartAdded {
        content_index: u32,
        event_id: String,
        item_id: String,
        output_index: u32,
        part: ResponseContentPart,
        response_id: String,
    },

    #[serde(rename = "response.content_part.done")]
    ResponseContentPartDone {
        content_index: u32,
        event_id: String,
        item_id: String,
        output_index: u32,
        part: ResponseContentPart,
        response_id: String,
    },

    #[serde(rename = "response.output_text.delta")]
    ResponseOutputTextDelta {
        content_index: u32,
        delta: String,
        event_id: String,
        item_id: String,
        output_index: u32,
        response_id: String,
    },

    #[serde(rename = "response.output_text.done")]
    ResponseOutputTextDone {
        content_index: u32,
        event_id: String,
        item_id: String,
        output_index: u32,
        response_id: String,
        text: String,
    },

    /// WARNING: `delta` is a base64 audio chunk. Avoid logging this variant with `Debug` in
    /// production; prefer `event_type()`.
    #[serde(rename = "response.output_audio.delta")]
    ResponseOutputAudioDelta {
        content_index: u32,
        delta: String,
        event_id: String,
        item_id: String,
        output_index: u32,
        response_id: String,
    },

    #[serde(rename = "response.output_audio.done")]
    ResponseOutputAudioDone {
        content_index: u32,
        event_id: String,
        item_id: String,
        output_index: u32,
        response_id: String,
    },

    #[serde(rename = "response.output_audio_transcript.delta")]
    ResponseOutputAudioTranscriptDelta {
        content_index: u32,
        delta: String,
        event_id: String,
        item_id: String,
        output_index: u32,
        response_id: String,
    },

    #[serde(rename = "response.output_audio_transcript.done")]
    ResponseOutputAudioTranscriptDone {
        content_index: u32,
        event_id: String,
        item_id: String,
        output_index: u32,
        response_id: String,
        transcript: String,
    },

    #[serde(rename = "response.function_call_arguments.delta")]
    ResponseFunctionCallArgumentsDelta {
        call_id: String,
        delta: String,
        event_id: String,
        item_id: String,
        output_index: u32,
        response_id: String,
    },

    #[serde(rename = "response.function_call_arguments.done")]
    ResponseFunctionCallArgumentsDone {
        arguments: String,
        call_id: String,
        event_id: String,
        item_id: String,
        name: String,
        output_index: u32,
        response_id: String,
    },

    #[serde(rename = "response.mcp_call_arguments.delta")]
    ResponseMcpCallArgumentsDelta {
        delta: String,
        event_id: String,
        item_id: String,
        output_index: u32,
        response_id: String,
        obfuscation: Option<String>,
    },

    #[serde(rename = "response.mcp_call_arguments.done")]
    ResponseMcpCallArgumentsDone {
        arguments: String,
        event_id: String,
        item_id: String,
        output_index: u32,
        response_id: String,
    },

    #[serde(rename = "response.mcp_call.in_progress")]
    ResponseMcpCallInProgress {
        event_id: String,
        item_id: String,
        output_index: u32,
    },

    #[serde(rename = "response.mcp_call.completed")]
    ResponseMcpCallCompleted {
        event_id: String,
        item_id: String,
        output_index: u32,
    },

    #[serde(rename = "response.mcp_call.failed")]
    ResponseMcpCallFailed {
        event_id: String,
        item_id: String,
        output_index: u32,
    },

    #[serde(rename = "mcp_list_tools.in_progress")]
    McpListToolsInProgress { event_id: String, item_id: String },

    #[serde(rename = "mcp_list_tools.completed")]
    McpListToolsCompleted { event_id: String, item_id: String },

    #[serde(rename = "mcp_list_tools.failed")]
    McpListToolsFailed { event_id: String, item_id: String },

    /// Emitted at the beginning of a response with updated rate limit info.
    #[serde(rename = "rate_limits.updated")]
    RateLimitsUpdated {
        event_id: String,
        rate_limits: Vec<RealtimeRateLimit>,
    },

    /// Emitted when an error occurs. Most errors are recoverable.
    #[serde(rename = "error")]
    Error {
        error: RealtimeError,
        event_id: String,
    },

    /// Any unrecognized `type`; no data is kept (see [`ClientEvent::Unknown`]).
    #[serde(other)]
    Unknown,
}

impl ServerEvent {
    /// The event type string (e.g. `"session.created"`), or `"unknown"` for `Unknown`.
    pub fn event_type(&self) -> &str {
        self.to_event_type()
            .map(|e| e.as_str())
            .unwrap_or("unknown")
    }

    /// The matching `RealtimeServerEvent` constant, or `None` for `Unknown`.
    pub fn to_event_type(&self) -> Option<RealtimeServerEvent> {
        match self {
            ServerEvent::SessionCreated { .. } => Some(RealtimeServerEvent::SessionCreated),
            ServerEvent::SessionUpdated { .. } => Some(RealtimeServerEvent::SessionUpdated),
            ServerEvent::ConversationCreated { .. } => {
                Some(RealtimeServerEvent::ConversationCreated)
            }
            ServerEvent::ConversationItemCreated { .. } => {
                Some(RealtimeServerEvent::ConversationItemCreated)
            }
            ServerEvent::ConversationItemAdded { .. } => {
                Some(RealtimeServerEvent::ConversationItemAdded)
            }
            ServerEvent::ConversationItemDone { .. } => {
                Some(RealtimeServerEvent::ConversationItemDone)
            }
            ServerEvent::ConversationItemDeleted { .. } => {
                Some(RealtimeServerEvent::ConversationItemDeleted)
            }
            ServerEvent::ConversationItemRetrieved { .. } => {
                Some(RealtimeServerEvent::ConversationItemRetrieved)
            }
            ServerEvent::ConversationItemTruncated { .. } => {
                Some(RealtimeServerEvent::ConversationItemTruncated)
            }
            ServerEvent::InputAudioTranscriptionCompleted { .. } => {
                Some(RealtimeServerEvent::ConversationItemInputAudioTranscriptionCompleted)
            }
            ServerEvent::InputAudioTranscriptionDelta { .. } => {
                Some(RealtimeServerEvent::ConversationItemInputAudioTranscriptionDelta)
            }
            ServerEvent::InputAudioTranscriptionFailed { .. } => {
                Some(RealtimeServerEvent::ConversationItemInputAudioTranscriptionFailed)
            }
            ServerEvent::InputAudioTranscriptionSegment { .. } => {
                Some(RealtimeServerEvent::ConversationItemInputAudioTranscriptionSegment)
            }
            ServerEvent::InputAudioBufferCleared { .. } => {
                Some(RealtimeServerEvent::InputAudioBufferCleared)
            }
            ServerEvent::InputAudioBufferCommitted { .. } => {
                Some(RealtimeServerEvent::InputAudioBufferCommitted)
            }
            ServerEvent::InputAudioBufferSpeechStarted { .. } => {
                Some(RealtimeServerEvent::InputAudioBufferSpeechStarted)
            }
            ServerEvent::InputAudioBufferSpeechStopped { .. } => {
                Some(RealtimeServerEvent::InputAudioBufferSpeechStopped)
            }
            ServerEvent::InputAudioBufferTimeoutTriggered { .. } => {
                Some(RealtimeServerEvent::InputAudioBufferTimeoutTriggered)
            }
            ServerEvent::InputAudioBufferDtmfEventReceived { .. } => {
                Some(RealtimeServerEvent::InputAudioBufferDtmfEventReceived)
            }
            ServerEvent::OutputAudioBufferStarted { .. } => {
                Some(RealtimeServerEvent::OutputAudioBufferStarted)
            }
            ServerEvent::OutputAudioBufferStopped { .. } => {
                Some(RealtimeServerEvent::OutputAudioBufferStopped)
            }
            ServerEvent::OutputAudioBufferCleared { .. } => {
                Some(RealtimeServerEvent::OutputAudioBufferCleared)
            }
            ServerEvent::ResponseCreated { .. } => Some(RealtimeServerEvent::ResponseCreated),
            ServerEvent::ResponseDone { .. } => Some(RealtimeServerEvent::ResponseDone),
            ServerEvent::ResponseOutputItemAdded { .. } => {
                Some(RealtimeServerEvent::ResponseOutputItemAdded)
            }
            ServerEvent::ResponseOutputItemDone { .. } => {
                Some(RealtimeServerEvent::ResponseOutputItemDone)
            }
            ServerEvent::ResponseContentPartAdded { .. } => {
                Some(RealtimeServerEvent::ResponseContentPartAdded)
            }
            ServerEvent::ResponseContentPartDone { .. } => {
                Some(RealtimeServerEvent::ResponseContentPartDone)
            }
            ServerEvent::ResponseOutputTextDelta { .. } => {
                Some(RealtimeServerEvent::ResponseOutputTextDelta)
            }
            ServerEvent::ResponseOutputTextDone { .. } => {
                Some(RealtimeServerEvent::ResponseOutputTextDone)
            }
            ServerEvent::ResponseOutputAudioDelta { .. } => {
                Some(RealtimeServerEvent::ResponseOutputAudioDelta)
            }
            ServerEvent::ResponseOutputAudioDone { .. } => {
                Some(RealtimeServerEvent::ResponseOutputAudioDone)
            }
            ServerEvent::ResponseOutputAudioTranscriptDelta { .. } => {
                Some(RealtimeServerEvent::ResponseOutputAudioTranscriptDelta)
            }
            ServerEvent::ResponseOutputAudioTranscriptDone { .. } => {
                Some(RealtimeServerEvent::ResponseOutputAudioTranscriptDone)
            }
            ServerEvent::ResponseFunctionCallArgumentsDelta { .. } => {
                Some(RealtimeServerEvent::ResponseFunctionCallArgumentsDelta)
            }
            ServerEvent::ResponseFunctionCallArgumentsDone { .. } => {
                Some(RealtimeServerEvent::ResponseFunctionCallArgumentsDone)
            }
            ServerEvent::ResponseMcpCallArgumentsDelta { .. } => {
                Some(RealtimeServerEvent::ResponseMcpCallArgumentsDelta)
            }
            ServerEvent::ResponseMcpCallArgumentsDone { .. } => {
                Some(RealtimeServerEvent::ResponseMcpCallArgumentsDone)
            }
            ServerEvent::ResponseMcpCallInProgress { .. } => {
                Some(RealtimeServerEvent::ResponseMcpCallInProgress)
            }
            ServerEvent::ResponseMcpCallCompleted { .. } => {
                Some(RealtimeServerEvent::ResponseMcpCallCompleted)
            }
            ServerEvent::ResponseMcpCallFailed { .. } => {
                Some(RealtimeServerEvent::ResponseMcpCallFailed)
            }
            ServerEvent::McpListToolsInProgress { .. } => {
                Some(RealtimeServerEvent::McpListToolsInProgress)
            }
            ServerEvent::McpListToolsCompleted { .. } => {
                Some(RealtimeServerEvent::McpListToolsCompleted)
            }
            ServerEvent::McpListToolsFailed { .. } => Some(RealtimeServerEvent::McpListToolsFailed),
            ServerEvent::RateLimitsUpdated { .. } => Some(RealtimeServerEvent::RateLimitsUpdated),
            ServerEvent::Error { .. } => Some(RealtimeServerEvent::Error),
            ServerEvent::Unknown => None,
        }
    }

    /// Whether this is a `response.function_call_arguments.done` event.
    pub fn is_function_call_done(&self) -> bool {
        matches!(self, ServerEvent::ResponseFunctionCallArgumentsDone { .. })
    }

    /// For `response.function_call_arguments.done`, returns `(call_id, item_id, arguments)`.
    pub fn get_function_call(&self) -> Option<(&str, &str, &str)> {
        match self {
            ServerEvent::ResponseFunctionCallArgumentsDone {
                call_id,
                item_id,
                arguments,
                ..
            } => Some((call_id, item_id, arguments)),
            _ => None,
        }
    }
}

/// Union of realtime and transcription session configurations, as carried by the
/// `session.update`, `session.created` and `session.updated` events.
///
/// The session's `type` (`"realtime"` or `"transcription"`) picks the variant, which reads
/// the whole object, `type` included. It is written the same way, so `type` appears once.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum SessionConfig {
    Realtime(Box<RealtimeSessionCreateRequest>),
    Transcription(Box<RealtimeTranscriptionSessionCreateRequest>),
}

impl<'de> Deserialize<'de> for SessionConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error;

        let session = serde_json::Value::deserialize(deserializer)?;
        match session.get("type").and_then(serde_json::Value::as_str) {
            Some("realtime") => serde_json::from_value(session)
                .map(|config| Self::Realtime(Box::new(config)))
                .map_err(D::Error::custom),
            Some("transcription") => serde_json::from_value(session)
                .map(|config| Self::Transcription(Box::new(config)))
                .map_err(D::Error::custom),
            Some(other) => Err(D::Error::unknown_variant(
                other,
                &["realtime", "transcription"],
            )),
            // A `type` that is there but no string is the wrong type, not a
            // missing field.
            None if session.get("type").is_some() => Err(D::Error::invalid_type(
                serde::de::Unexpected::Other("a non-string `type`"),
                &"`realtime` or `transcription`",
            )),
            None => Err(D::Error::missing_field("type")),
        }
    }
}

/// A language detected in transcribed audio.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TranscriptionLanguage {
    pub code: String,
}

/// Conversation metadata returned in `conversation.created` events.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conversation {
    pub id: Option<String>,
    pub object: Option<String>,
}

/// A content part within a response (used in `response.content_part.*` events).
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseContentPart {
    pub audio: Option<String>,
    pub text: Option<String>,
    pub transcript: Option<String>,
    #[serde(rename = "type")]
    pub r#type: Option<String>,
}

/// Log probability entry for input audio transcription.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogProbProperties {
    pub token: String,
    /// UTF-8 byte values of the token. Serializes as a JSON array of integers
    /// (e.g. `[104, 101, 108, 108, 111]`), matching the OpenAI spec.
    pub bytes: Vec<u8>,
    pub logprob: f64,
}

#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionTokenInputDetails {
    pub audio_tokens: Option<u32>,
    pub text_tokens: Option<u32>,
}

/// Usage statistics for input audio transcription.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum TranscriptionUsage {
    /// Token-based usage (e.g. for `gpt-4o-transcribe`).
    #[serde(rename = "tokens")]
    Tokens {
        input_tokens: u32,
        output_tokens: u32,
        total_tokens: u32,
        input_token_details: Option<TranscriptionTokenInputDetails>,
    },
    /// Duration-based usage (e.g. for `whisper-1`).
    #[serde(rename = "duration")]
    Duration { seconds: f64 },
}

/// Error details for a failed input audio transcription.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptionError {
    pub code: Option<String>,
    pub message: Option<String>,
    pub param: Option<String>,
    #[serde(rename = "type")]
    pub r#type: Option<String>,
}

/// Rate limit information returned in `rate_limits.updated` events.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeRateLimit {
    pub limit: Option<u32>,
    pub name: Option<String>,
    pub remaining: Option<u32>,
    pub reset_seconds: Option<f64>,
}

/// Error details returned in the `error` server event.
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeError {
    pub message: String,
    #[serde(rename = "type")]
    pub r#type: String,
    pub code: Option<String>,
    pub event_id: Option<String>,
    pub param: Option<String>,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// A session event reads its session into the variant its `type` names and writes that
    /// `type` back once; a `type` no API names is refused, naming it.
    #[test]
    fn a_session_event_reads_its_session_and_writes_its_type_once() {
        let update = json!({
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": "You are a creative assistant that helps with design tasks.",
                "tool_choice": "auto"
            }
        });
        let event: ClientEvent = serde_json::from_value(update).unwrap();
        let ClientEvent::SessionUpdate { session, .. } = &event else {
            panic!("a session.update, got {event:?}");
        };
        assert!(matches!(session.as_ref(), SessionConfig::Realtime(_)));
        let written = serde_json::to_string(&event).unwrap();
        assert_eq!(
            written.matches(r#""type":"realtime""#).count(),
            1,
            "{written}"
        );

        let transcription = json!({
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {"input": {"transcription": {"model": "gpt-4o-transcribe"}}}
            }
        });
        let event: ClientEvent = serde_json::from_value(transcription).unwrap();
        let ClientEvent::SessionUpdate { session, .. } = &event else {
            panic!("a session.update, got {event:?}");
        };
        assert!(matches!(session.as_ref(), SessionConfig::Transcription(_)));

        let created = json!({
            "type": "session.created",
            "event_id": "event_C9G5RJeJ2gF77mV7f2B1j",
            "session": {"type": "realtime", "object": "realtime.session", "model": "gpt-realtime"}
        });
        let event: ServerEvent = serde_json::from_value(created).unwrap();
        assert_eq!(event.event_type(), "session.created");

        let bogus = serde_json::from_value::<ClientEvent>(json!({
            "type": "session.update",
            "session": {"type": "a_session_of_no_api"}
        }))
        .expect_err("a session type no API names")
        .to_string();
        assert!(bogus.contains("a_session_of_no_api"), "{bogus}");

        for (session, expected) in [
            (json!({"type": null}), "a non-string `type`"),
            (json!({"type": 5}), "a non-string `type`"),
            (json!({"model": "gpt-realtime"}), "missing field `type`"),
        ] {
            let refused = serde_json::from_value::<ClientEvent>(
                json!({"type": "session.update", "session": session}),
            )
            .expect_err("a session without a string type")
            .to_string();
            assert!(refused.contains(expected), "{refused}");
        }
    }

    /// A transcription event keeps its languages (an empty list too) and its segment times at
    /// full precision; a failed response keeps its error message. Each is written back as sent.
    #[test]
    fn server_events_keep_languages_segment_times_and_an_error_message() {
        let completed = json!({
            "type": "conversation.item.input_audio_transcription.completed",
            "event_id": "event_1",
            "item_id": "item_1",
            "content_index": 0,
            "transcript": "Bonjour",
            "usage": {"type": "duration", "seconds": 2},
            "languages": []
        });
        let event: ServerEvent = serde_json::from_value(completed.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(&event).unwrap()["languages"],
            json!([])
        );

        let segment = json!({
            "type": "conversation.item.input_audio_transcription.segment",
            "event_id": "event_2",
            "item_id": "item_1",
            "content_index": 0,
            "id": "seg_1",
            "speaker": "A",
            "text": "Hello",
            "start": 3600.123456,
            "end": 3601.654321
        });
        let event: ServerEvent = serde_json::from_value(segment.clone()).unwrap();
        let written = serde_json::to_value(&event).unwrap();
        assert_eq!(written["start"], json!(3600.123456));
        assert_eq!(written["end"], json!(3601.654321));

        let failed = json!({
            "type": "response.done",
            "event_id": "event_3",
            "response": {
                "object": "realtime.response",
                "id": "resp_1",
                "status": "failed",
                "status_details": {
                    "type": "failed",
                    "error": {"type": "server_error", "code": "internal", "message": "The server had an error."}
                }
            }
        });
        let event: ServerEvent = serde_json::from_value(failed).unwrap();
        let written = serde_json::to_value(&event).unwrap();
        assert_eq!(
            written["response"]["status_details"]["error"]["message"],
            "The server had an error."
        );
    }
}
