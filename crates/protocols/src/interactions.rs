// Gemini Interactions API types
// https://ai.google.dev/gemini-api/docs/interactions

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use serde_with::skip_serializing_none;
use validator::{Validate, ValidationError};

use super::{
    common::{
        default_true, deserialize_null_as_false, empty_tool_name, invalid,
        validate_stop_sequence_len, Function, GenerationRequest,
    },
    sampling_params::validate_top_p_value,
    validated::Normalizable,
};

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Validate)]
#[validate(schema(function = "validate_interactions_request"))]
pub struct InteractionsRequest {
    pub model: Option<String>,

    pub agent: Option<String>,

    #[validate(custom(function = "validate_input"))]
    pub input: InteractionsInput,

    #[serde(alias = "systemInstruction")]
    pub system_instruction: Option<String>,

    #[validate(custom(function = "validate_tools"))]
    pub tools: Option<Vec<InteractionsTool>>,

    #[serde(alias = "responseFormat")]
    pub response_format: Option<Value>,

    #[serde(alias = "responseMimeType")]
    pub response_mime_type: Option<String>,

    #[serde(default, deserialize_with = "deserialize_null_as_false")]
    pub stream: bool,

    #[serde(default = "default_true")]
    pub store: bool,

    #[serde(default)]
    pub background: bool,

    #[serde(alias = "generationConfig")]
    #[validate(nested)]
    pub generation_config: Option<GenerationConfig>,

    #[serde(alias = "agentConfig")]
    pub agent_config: Option<AgentConfig>,

    #[serde(alias = "responseModalities")]
    pub response_modalities: Option<Vec<ResponseModality>>,

    #[serde(alias = "previousInteractionId")]
    pub previous_interaction_id: Option<String>,

    /// Other request fields, forwarded upstream as written. A modeled field takes its camelCase
    /// spelling as an alias, so that spelling fills the typed field, where the gateway's checks
    /// read it.
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

impl Default for InteractionsRequest {
    fn default() -> Self {
        Self {
            model: None,
            agent: None,
            agent_config: None,
            input: InteractionsInput::Text(String::new()),
            system_instruction: None,
            previous_interaction_id: None,
            tools: None,
            generation_config: None,
            response_format: None,
            response_mime_type: None,
            response_modalities: None,
            stream: false,
            background: false,
            store: true,
            other: Map::new(),
        }
    }
}

impl Normalizable for InteractionsRequest {
    // Use default no-op implementation
}

impl GenerationRequest for InteractionsRequest {
    fn is_stream(&self) -> bool {
        self.stream
    }

    fn get_model(&self) -> Option<&str> {
        self.model.as_deref()
    }

    fn extract_text_for_routing(&self) -> String {
        fn text_of(content: &Content) -> Option<&str> {
            match content {
                Content::Text { text, .. } => text.as_deref(),
                _ => None,
            }
        }

        /// `texts` into `buffer`, a space between each: the shape `join(" ")`
        /// gives, empty pieces included.
        fn push_joined<'a>(buffer: &mut String, texts: impl Iterator<Item = &'a str>) {
            for (index, text) in texts.enumerate() {
                if index > 0 {
                    buffer.push(' ');
                }
                buffer.push_str(text);
            }
        }

        match &self.input {
            InteractionsInput::Text(text) => text.clone(),
            InteractionsInput::Content(content) => text_of(content).unwrap_or_default().to_owned(),
            InteractionsInput::Contents(contents) => {
                let mut buffer = String::new();
                push_joined(&mut buffer, contents.iter().filter_map(text_of));
                buffer
            }
            InteractionsInput::Turns(turns) => {
                let mut buffer = String::new();
                for (index, turn) in turns.iter().enumerate() {
                    if index > 0 {
                        buffer.push(' ');
                    }
                    match &turn.content {
                        Some(TurnContent::Text(text)) => buffer.push_str(text),
                        Some(TurnContent::Contents(contents)) => {
                            push_joined(&mut buffer, contents.iter().filter_map(text_of));
                        }
                        None => {}
                    }
                }
                buffer
            }
        }
    }
}

#[skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Interaction {
    pub object: Option<String>,

    pub model: Option<String>,

    pub agent: Option<String>,

    pub id: String,

    pub status: InteractionsStatus,

    /// Creation timestamp (ISO 8601)
    pub created: Option<String>,

    /// Last update timestamp (ISO 8601)
    pub updated: Option<String>,

    pub role: Option<String>,

    pub outputs: Option<Vec<Content>>,

    pub usage: Option<InteractionsUsage>,

    pub previous_interaction_id: Option<String>,
}

impl Interaction {
    pub fn is_complete(&self) -> bool {
        matches!(self.status, InteractionsStatus::Completed)
    }

    pub fn is_in_progress(&self) -> bool {
        matches!(self.status, InteractionsStatus::InProgress)
    }

    pub fn is_failed(&self) -> bool {
        matches!(self.status, InteractionsStatus::Failed)
    }

    pub fn requires_action(&self) -> bool {
        matches!(self.status, InteractionsStatus::RequiresAction)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "event_type")]
pub enum InteractionStreamEvent {
    #[serde(rename = "interaction.start")]
    InteractionStart {
        interaction: Option<Interaction>,
        event_id: Option<String>,
    },

    #[serde(rename = "interaction.complete")]
    InteractionComplete {
        interaction: Option<Interaction>,
        event_id: Option<String>,
    },

    #[serde(rename = "interaction.status_update")]
    InteractionStatusUpdate {
        interaction_id: Option<String>,
        status: Option<InteractionsStatus>,
        event_id: Option<String>,
    },

    #[serde(rename = "content.start")]
    ContentStart {
        index: Option<u32>,
        content: Option<Content>,
        event_id: Option<String>,
    },

    #[serde(rename = "content.delta")]
    ContentDelta {
        index: Option<u32>,
        event_id: Option<String>,
        delta: Option<Delta>,
    },

    #[serde(rename = "content.stop")]
    ContentStop {
        index: Option<u32>,
        event_id: Option<String>,
    },

    #[serde(rename = "error")]
    Error {
        error: Option<InteractionsError>,
        event_id: Option<String>,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Delta {
    Text {
        text: Option<String>,
        annotations: Option<Vec<Annotation>>,
    },
    Image {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<ImageMimeType>,
        resolution: Option<MediaResolution>,
    },
    Audio {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<AudioMimeType>,
        channels: Option<u32>,
        sample_rate: Option<u32>,
    },
    Document {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<DocumentMimeType>,
    },
    Video {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<VideoMimeType>,
        resolution: Option<MediaResolution>,
    },
    ThoughtSummary {
        content: Option<ThoughtSummaryContent>,
    },
    /// Thought signature delta
    ThoughtSignature { signature: Option<String> },
    FunctionCall {
        name: Option<String>,
        arguments: Option<String>,
        id: Option<String>,
    },
    FunctionResult {
        name: Option<String>,
        is_error: Option<bool>,
        result: Option<Value>,
        call_id: Option<String>,
    },
    CodeExecutionCall {
        arguments: Option<CodeExecutionArguments>,
        id: Option<String>,
    },
    CodeExecutionResult {
        result: Option<String>,
        is_error: Option<bool>,
        signature: Option<String>,
        call_id: Option<String>,
    },
    UrlContextCall {
        arguments: Option<UrlContextArguments>,
        id: Option<String>,
    },
    UrlContextResult {
        signature: Option<String>,
        result: Option<Vec<UrlContextResultData>>,
        is_error: Option<bool>,
        call_id: Option<String>,
    },
    GoogleSearchCall {
        arguments: Option<GoogleSearchArguments>,
        id: Option<String>,
    },
    GoogleSearchResult {
        signature: Option<String>,
        result: Option<Vec<GoogleSearchResultData>>,
        is_error: Option<bool>,
        call_id: Option<String>,
    },
    /// File search call delta
    FileSearchCall { id: Option<String> },
    FileSearchResult {
        result: Option<Vec<FileSearchResultData>>,
    },
    McpServerToolCall {
        name: Option<String>,
        server_name: Option<String>,
        arguments: Option<Value>,
        id: Option<String>,
    },
    McpServerToolResult {
        name: Option<String>,
        server_name: Option<String>,
        result: Option<Value>,
        call_id: Option<String>,
    },
}

#[derive(Debug, Clone, Deserialize)]
pub struct InteractionsError {
    pub code: Option<String>,
    pub message: Option<String>,
}

mod stream_ser {
    use serde::{ser::SerializeStruct, Serialize, Serializer};

    use super::{Delta, InteractionStreamEvent, InteractionsError};

    #[repr(transparent)]
    struct SerSlot<const SLOT: u8, T>(T);

    impl<const SLOT: u8, T: Serialize> Serialize for SerSlot<SLOT, T> {
        #[inline(always)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            self.0.serialize(serializer)
        }
    }

    #[repr(transparent)]
    struct OptSome<'a, const SLOT: u8, T: ?Sized>(&'a T);

    impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for OptSome<'_, SLOT, T> {
        #[inline(always)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_some(self.0)
        }
    }

    #[inline(never)]
    fn ser_some_oob<T: Serialize + ?Sized, S: Serializer>(
        value: &T,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_some(value)
    }

    #[repr(transparent)]
    struct OptSomeOob<'a, const SLOT: u8, T: ?Sized>(&'a T);

    impl<const SLOT: u8, T: Serialize + ?Sized> Serialize for OptSomeOob<'_, SLOT, T> {
        #[inline(always)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            ser_some_oob(self.0, serializer)
        }
    }

    macro_rules! ser_tagged_opts {
        ($ser:expr, $name:literal, $tag_key:literal => $tag_val:literal $(, $f:ident)* $(,)?) => {{
            let mut s = $ser.serialize_struct(
                $name,
                1usize $(+ usize::from($f.is_some()))*,
            )?;
            s.serialize_field($tag_key, $tag_val)?;
            $(
                if let Some(v) = $f {
                    s.serialize_field(stringify!($f), &OptSome::<0, _>(v))?;
                } else {
                    s.skip_field(stringify!($f))?;
                }
            )*
            s.end()
        }};
    }

    #[inline(never)]
    fn serialize_other_stream_event<S: Serializer>(
        event: &InteractionStreamEvent,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match event {
            InteractionStreamEvent::InteractionStart {
                interaction,
                event_id,
            } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "interaction.start",
                interaction,
                event_id
            ),
            InteractionStreamEvent::InteractionComplete {
                interaction,
                event_id,
            } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "interaction.complete",
                interaction,
                event_id
            ),
            InteractionStreamEvent::InteractionStatusUpdate {
                interaction_id,
                status,
                event_id,
            } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "interaction.status_update",
                interaction_id,
                status,
                event_id
            ),
            InteractionStreamEvent::ContentStart {
                index,
                content,
                event_id,
            } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "content.start",
                index,
                content,
                event_id
            ),
            InteractionStreamEvent::ContentStop { index, event_id } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "content.stop",
                index,
                event_id
            ),
            InteractionStreamEvent::Error { error, event_id } => ser_tagged_opts!(
                serializer,
                "InteractionStreamEvent",
                "event_type" => "error",
                error,
                event_id
            ),
            InteractionStreamEvent::ContentDelta { .. } => event.serialize(serializer),
        }
    }

    impl Serialize for InteractionStreamEvent {
        #[inline(never)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::ContentDelta {
                    index,
                    event_id,
                    delta,
                } => {
                    let mut s = serializer.serialize_struct(
                        "InteractionStreamEvent",
                        1 + usize::from(index.is_some())
                            + usize::from(event_id.is_some())
                            + usize::from(delta.is_some()),
                    )?;
                    s.serialize_field("event_type", &SerSlot::<0, _>("content.delta"))?;
                    if let Some(v) = index {
                        s.serialize_field("index", &OptSome::<1, _>(v))?;
                    } else {
                        s.skip_field("index")?;
                    }
                    if let Some(v) = event_id {
                        s.serialize_field("event_id", &OptSome::<2, _>(v.as_str()))?;
                    } else {
                        s.skip_field("event_id")?;
                    }
                    if let Some(v) = delta {
                        s.serialize_field("delta", &OptSome::<3, _>(v))?;
                    } else {
                        s.skip_field("delta")?;
                    }
                    s.end()
                }
                other @ (Self::InteractionStart { .. }
                | Self::InteractionComplete { .. }
                | Self::InteractionStatusUpdate { .. }
                | Self::ContentStart { .. }
                | Self::ContentStop { .. }
                | Self::Error { .. }) => serialize_other_stream_event(other, serializer),
            }
        }
    }

    #[inline(never)]
    fn serialize_other_delta<S: Serializer>(
        delta: &Delta,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match delta {
            Delta::Image {
                data,
                uri,
                mime_type,
                resolution,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "image", data, uri, mime_type, resolution)
            }
            Delta::Audio {
                data,
                uri,
                mime_type,
                channels,
                sample_rate,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "audio", data, uri, mime_type, channels, sample_rate)
            }
            Delta::Document {
                data,
                uri,
                mime_type,
            } => ser_tagged_opts!(serializer, "Delta", "type" => "document", data, uri, mime_type),
            Delta::Video {
                data,
                uri,
                mime_type,
                resolution,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "video", data, uri, mime_type, resolution)
            }
            Delta::ThoughtSummary { content } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "thought_summary", content)
            }
            Delta::ThoughtSignature { signature } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "thought_signature", signature)
            }
            Delta::FunctionCall {
                name,
                arguments,
                id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "function_call", name, arguments, id)
            }
            Delta::FunctionResult {
                name,
                is_error,
                result,
                call_id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "function_result", name, is_error, result, call_id)
            }
            Delta::CodeExecutionCall { arguments, id } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "code_execution_call", arguments, id)
            }
            Delta::CodeExecutionResult {
                result,
                is_error,
                signature,
                call_id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "code_execution_result", result, is_error, signature, call_id)
            }
            Delta::UrlContextCall { arguments, id } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "url_context_call", arguments, id)
            }
            Delta::UrlContextResult {
                signature,
                result,
                is_error,
                call_id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "url_context_result", signature, result, is_error, call_id)
            }
            Delta::GoogleSearchCall { arguments, id } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "google_search_call", arguments, id)
            }
            Delta::GoogleSearchResult {
                signature,
                result,
                is_error,
                call_id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "google_search_result", signature, result, is_error, call_id)
            }
            Delta::FileSearchCall { id } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "file_search_call", id)
            }
            Delta::FileSearchResult { result } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "file_search_result", result)
            }
            Delta::McpServerToolCall {
                name,
                server_name,
                arguments,
                id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "mcp_server_tool_call", name, server_name, arguments, id)
            }
            Delta::McpServerToolResult {
                name,
                server_name,
                result,
                call_id,
            } => {
                ser_tagged_opts!(serializer, "Delta", "type" => "mcp_server_tool_result", name, server_name, result, call_id)
            }
            Delta::Text { .. } => delta.serialize(serializer),
        }
    }

    impl Serialize for Delta {
        #[inline(always)]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            match self {
                Self::Text { text, annotations } => {
                    let mut s = serializer.serialize_struct(
                        "Delta",
                        1 + usize::from(text.is_some()) + usize::from(annotations.is_some()),
                    )?;
                    s.serialize_field("type", &SerSlot::<4, _>("text"))?;
                    if let Some(v) = text {
                        s.serialize_field("text", &OptSome::<5, _>(v.as_str()))?;
                    } else {
                        s.skip_field("text")?;
                    }
                    if let Some(v) = annotations {
                        s.serialize_field("annotations", &OptSomeOob::<6, _>(v))?;
                    } else {
                        s.skip_field("annotations")?;
                    }
                    s.end()
                }
                other @ (Self::Image { .. }
                | Self::Audio { .. }
                | Self::Document { .. }
                | Self::Video { .. }
                | Self::ThoughtSummary { .. }
                | Self::ThoughtSignature { .. }
                | Self::FunctionCall { .. }
                | Self::FunctionResult { .. }
                | Self::CodeExecutionCall { .. }
                | Self::CodeExecutionResult { .. }
                | Self::UrlContextCall { .. }
                | Self::UrlContextResult { .. }
                | Self::GoogleSearchCall { .. }
                | Self::GoogleSearchResult { .. }
                | Self::FileSearchCall { .. }
                | Self::FileSearchResult { .. }
                | Self::McpServerToolCall { .. }
                | Self::McpServerToolResult { .. }) => serialize_other_delta(other, serializer),
            }
        }
    }

    impl Serialize for InteractionsError {
        #[inline]
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let Self { code, message } = self;
            let mut s = serializer.serialize_struct(
                "InteractionsError",
                usize::from(code.is_some()) + usize::from(message.is_some()),
            )?;
            if let Some(v) = code {
                s.serialize_field("code", &OptSome::<7, _>(v.as_str()))?;
            } else {
                s.skip_field("code")?;
            }
            if let Some(v) = message {
                s.serialize_field("message", &OptSome::<8, _>(v.as_str()))?;
            } else {
                s.skip_field("message")?;
            }
            s.end()
        }
    }
}

#[skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct InteractionsGetParams {
    pub stream: Option<bool>,
    pub last_event_id: Option<String>,
    pub api_version: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct InteractionsDeleteParams {
    pub api_version: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct InteractionsCancelParams {
    pub api_version: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum InteractionsTool {
    Function(Function),
    GoogleSearch {
        search_types: Option<Vec<String>>,
    },
    CodeExecution {},
    UrlContext {},
    McpServer {
        name: Option<String>,
        url: Option<String>,
        headers: Option<HashMap<String, String>>,
        allowed_tools: Option<Vec<AllowedTools>>,
    },
    FileSearch {
        file_search_store_names: Option<Vec<String>>,
        top_k: Option<u32>,
        metadata_filter: Option<String>,
    },
    ComputerUse {
        environment: Option<String>,
        excluded_predefined_functions: Option<Vec<String>>,
        disabled_safety_policies: Option<Vec<String>>,
        enable_prompt_injection_detection: Option<bool>,
    },
    GoogleMaps {
        enable_widget: Option<bool>,
        latitude: Option<f64>,
        longitude: Option<f64>,
    },
    Retrieval {
        retrieval_types: Option<Vec<String>>,
        vertex_ai_search_config: Option<Value>,
        rag_store_config: Option<Value>,
        exa_ai_search_config: Option<Value>,
        parallel_ai_search_config: Option<Value>,
    },
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct AllowedTools {
    pub mode: Option<ToolChoiceType>,
    pub tools: Option<Vec<String>>,
}

/// A tool choice mode. The SDK keeps the set open, so a mode this build does
/// not name is kept as written (`Other`), as the tools' other open sets are.
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolChoiceType {
    Auto,
    Any,
    None,
    Validated,
    #[serde(untagged)]
    Other(String),
}

/// A field with an underscore also reads its camelCase spelling, which the public API accepts too,
/// so that key fills the typed field and goes upstream in snake_case.
#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, Validate)]
pub struct GenerationConfig {
    #[validate(range(min = 0.0, max = 2.0))]
    pub temperature: Option<f32>,

    #[serde(alias = "topP")]
    #[validate(custom(function = "validate_top_p_value"))]
    pub top_p: Option<f32>,

    pub seed: Option<i64>,

    #[serde(alias = "stopSequences")]
    #[validate(custom(function = "validate_stop_sequences"))]
    pub stop_sequences: Option<Vec<String>>,

    #[serde(alias = "toolChoice")]
    pub tool_choice: Option<ToolChoice>,

    #[serde(alias = "thinkingLevel")]
    pub thinking_level: Option<ThinkingLevel>,

    #[serde(alias = "thinkingSummaries")]
    pub thinking_summaries: Option<ThinkingSummaries>,

    #[serde(alias = "maxOutputTokens")]
    #[validate(range(min = 1))]
    pub max_output_tokens: Option<u32>,

    #[serde(alias = "speechConfig")]
    pub speech_config: Option<Vec<SpeechConfig>>,

    #[serde(alias = "imageConfig")]
    pub image_config: Option<ImageConfig>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingLevel {
    Minimal,
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingSummaries {
    Auto,
    None,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Type(ToolChoiceType),
    Config(ToolChoiceConfig),
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct ToolChoiceConfig {
    #[serde(alias = "allowedTools")]
    pub allowed_tools: Option<AllowedTools>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SpeechConfig {
    pub voice: Option<String>,
    pub language: Option<String>,
    pub speaker: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ImageConfig {
    #[serde(alias = "aspectRatio")]
    pub aspect_ratio: Option<AspectRatio>,
    #[serde(alias = "imageSize")]
    pub image_size: Option<ImageSize>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum AspectRatio {
    #[serde(rename = "1:1")]
    Square,
    #[serde(rename = "2:3")]
    Portrait2x3,
    #[serde(rename = "3:2")]
    Landscape3x2,
    #[serde(rename = "3:4")]
    Portrait3x4,
    #[serde(rename = "4:3")]
    Landscape4x3,
    #[serde(rename = "4:5")]
    Portrait4x5,
    #[serde(rename = "5:4")]
    Landscape5x4,
    #[serde(rename = "9:16")]
    Portrait9x16,
    #[serde(rename = "16:9")]
    Landscape16x9,
    #[serde(rename = "21:9")]
    UltraWide,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum ImageSize {
    #[serde(rename = "1K")]
    OneK,
    #[serde(rename = "2K")]
    TwoK,
    #[serde(rename = "4K")]
    FourK,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentConfig {
    Dynamic {},
    #[serde(rename = "deep-research")]
    DeepResearch {
        #[serde(alias = "thinkingSummaries", skip_serializing_if = "Option::is_none")]
        thinking_summaries: Option<ThinkingSummaries>,
    },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum InteractionsInput {
    Text(String),
    Content(Content),
    Contents(Vec<Content>),
    Turns(Vec<Turn>),
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Turn {
    /// Role: "user" or "model"
    pub role: Option<String>,
    pub content: Option<TurnContent>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum TurnContent {
    Contents(Vec<Content>),
    Text(String),
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Content {
    Text {
        text: Option<String>,
        annotations: Option<Vec<Annotation>>,
    },

    Image {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<ImageMimeType>,
        resolution: Option<MediaResolution>,
    },

    Audio {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<AudioMimeType>,
        channels: Option<u32>,
        sample_rate: Option<u32>,
    },

    Document {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<DocumentMimeType>,
    },

    Video {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<VideoMimeType>,
        resolution: Option<MediaResolution>,
        processing: Option<Value>,
        name: Option<String>,
    },

    Thought {
        signature: Option<String>,
        summary: Option<Vec<ThoughtSummaryContent>>,
    },

    FunctionCall {
        name: String,
        arguments: Value,
        id: String,
    },

    FunctionResult {
        name: Option<String>,
        is_error: Option<bool>,
        result: Value,
        call_id: String,
    },

    CodeExecutionCall {
        arguments: Option<CodeExecutionArguments>,
        id: Option<String>,
    },

    CodeExecutionResult {
        result: Option<String>,
        is_error: Option<bool>,
        signature: Option<String>,
        call_id: Option<String>,
    },

    UrlContextCall {
        arguments: Option<UrlContextArguments>,
        id: Option<String>,
    },

    UrlContextResult {
        signature: Option<String>,
        result: Option<Vec<UrlContextResultData>>,
        is_error: Option<bool>,
        call_id: Option<String>,
    },

    GoogleSearchCall {
        arguments: Option<GoogleSearchArguments>,
        id: Option<String>,
    },

    GoogleSearchResult {
        signature: Option<String>,
        result: Option<Vec<GoogleSearchResultData>>,
        is_error: Option<bool>,
        call_id: Option<String>,
    },

    /// File search call content
    FileSearchCall { id: Option<String> },

    FileSearchResult {
        result: Option<Vec<FileSearchResultData>>,
    },

    McpServerToolCall {
        name: String,
        server_name: String,
        arguments: Value,
        id: String,
    },

    McpServerToolResult {
        name: Option<String>,
        server_name: Option<String>,
        result: Value,
        call_id: String,
    },
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThoughtSummaryContent {
    Text {
        text: Option<String>,
        annotations: Option<Vec<Annotation>>,
    },
    Image {
        data: Option<String>,
        uri: Option<String>,
        mime_type: Option<ImageMimeType>,
        resolution: Option<MediaResolution>,
    },
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Annotation {
    /// Start of the attributed segment, measured in bytes
    pub start_index: Option<u32>,
    /// End of the attributed segment, exclusive
    pub end_index: Option<u32>,
    pub source: Option<String>,
    #[serde(flatten)]
    pub other: Map<String, Value>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UrlContextArguments {
    pub urls: Option<Vec<String>>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct UrlContextResultData {
    pub url: Option<String>,
    pub status: Option<UrlContextStatus>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum UrlContextStatus {
    Success,
    Error,
    Paywall,
    Unsafe,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GoogleSearchArguments {
    pub queries: Option<Vec<String>>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GoogleSearchResultData {
    pub url: Option<String>,
    pub title: Option<String>,
    pub rendered_content: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FileSearchResultData {
    pub title: Option<String>,
    pub text: Option<String>,
    pub file_search_store: Option<String>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CodeExecutionArguments {
    pub language: Option<CodeExecutionLanguage>,
    pub code: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum CodeExecutionLanguage {
    Python,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum MediaResolution {
    Low,
    Medium,
    High,
    UltraHigh,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum ImageMimeType {
    #[serde(rename = "image/png")]
    Png,
    #[serde(rename = "image/jpeg")]
    Jpeg,
    #[serde(rename = "image/webp")]
    Webp,
    #[serde(rename = "image/heic")]
    Heic,
    #[serde(rename = "image/heif")]
    Heif,
}

impl ImageMimeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            ImageMimeType::Png => "image/png",
            ImageMimeType::Jpeg => "image/jpeg",
            ImageMimeType::Webp => "image/webp",
            ImageMimeType::Heic => "image/heic",
            ImageMimeType::Heif => "image/heif",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum AudioMimeType {
    #[serde(rename = "audio/wav")]
    Wav,
    #[serde(rename = "audio/mp3")]
    Mp3,
    #[serde(rename = "audio/aiff")]
    Aiff,
    #[serde(rename = "audio/aac")]
    Aac,
    #[serde(rename = "audio/ogg")]
    Ogg,
    #[serde(rename = "audio/flac")]
    Flac,
}

impl AudioMimeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            AudioMimeType::Wav => "audio/wav",
            AudioMimeType::Mp3 => "audio/mp3",
            AudioMimeType::Aiff => "audio/aiff",
            AudioMimeType::Aac => "audio/aac",
            AudioMimeType::Ogg => "audio/ogg",
            AudioMimeType::Flac => "audio/flac",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum DocumentMimeType {
    #[serde(rename = "application/pdf")]
    Pdf,
}

impl DocumentMimeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            DocumentMimeType::Pdf => "application/pdf",
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub enum VideoMimeType {
    #[serde(rename = "video/mp4")]
    Mp4,
    #[serde(rename = "video/mpeg")]
    Mpeg,
    #[serde(rename = "video/mov")]
    Mov,
    #[serde(rename = "video/avi")]
    Avi,
    #[serde(rename = "video/x-flv")]
    Flv,
    #[serde(rename = "video/mpg")]
    Mpg,
    #[serde(rename = "video/webm")]
    Webm,
    #[serde(rename = "video/wmv")]
    Wmv,
    #[serde(rename = "video/3gpp")]
    ThreeGpp,
}

impl VideoMimeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            VideoMimeType::Mp4 => "video/mp4",
            VideoMimeType::Mpeg => "video/mpeg",
            VideoMimeType::Mov => "video/mov",
            VideoMimeType::Avi => "video/avi",
            VideoMimeType::Flv => "video/x-flv",
            VideoMimeType::Mpg => "video/mpg",
            VideoMimeType::Webm => "video/webm",
            VideoMimeType::Wmv => "video/wmv",
            VideoMimeType::ThreeGpp => "video/3gpp",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InteractionsStatus {
    #[default]
    InProgress,
    RequiresAction,
    Completed,
    Failed,
    Cancelled,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModalityTokens {
    pub modality: Option<ResponseModality>,
    pub tokens: Option<u32>,
}

#[skip_serializing_none]
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InteractionsUsage {
    pub total_input_tokens: Option<u32>,
    pub input_tokens_by_modality: Option<Vec<ModalityTokens>>,
    pub total_cached_tokens: Option<u32>,
    pub cached_tokens_by_modality: Option<Vec<ModalityTokens>>,
    pub total_output_tokens: Option<u32>,
    pub output_tokens_by_modality: Option<Vec<ModalityTokens>>,
    pub total_tool_use_tokens: Option<u32>,
    pub tool_use_tokens_by_modality: Option<Vec<ModalityTokens>>,
    pub total_thought_tokens: Option<u32>,
    pub total_tokens: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ResponseModality {
    Text,
    Image,
    Audio,
}

fn is_option_blank(v: Option<&String>) -> bool {
    v.map(|s| s.trim().is_empty()).unwrap_or(true)
}

fn validate_interactions_request(req: &InteractionsRequest) -> Result<(), ValidationError> {
    if is_option_blank(req.model.as_ref()) && is_option_blank(req.agent.as_ref()) {
        return Err(ValidationError::new("model_or_agent_required"));
    }
    if !is_option_blank(req.model.as_ref()) && !is_option_blank(req.agent.as_ref()) {
        return Err(invalid(
            "model_and_agent_mutually_exclusive",
            "Cannot set both model and agent. Provide exactly one.".to_string(),
        ));
    }

    if req.response_format.is_some() && is_option_blank(req.response_mime_type.as_ref()) {
        return Err(ValidationError::new("response_mime_type_required"));
    }

    if !is_option_blank(req.agent.as_ref()) && !req.background {
        return Err(invalid(
            "agent_requires_background",
            "Agent interactions require background mode to be enabled.".to_string(),
        ));
    }
    if !is_option_blank(req.model.as_ref()) && req.background {
        return Err(invalid(
            "background_requires_agent",
            "Background mode is only supported for agent interactions.".to_string(),
        ));
    }

    if req.background && req.stream {
        return Err(invalid(
            "background_conflicts_with_stream",
            "Cannot set both background and stream to true.".to_string(),
        ));
    }
    Ok(())
}

fn validate_tools(tools: &[InteractionsTool]) -> Result<(), ValidationError> {
    if tools
        .iter()
        .any(|t| matches!(t, InteractionsTool::FileSearch { .. }))
    {
        return Err(ValidationError::new("file_search_tool_not_supported"));
    }
    for (index, tool) in tools.iter().enumerate() {
        if matches!(tool, InteractionsTool::Function(function) if function.name.is_empty()) {
            return Err(empty_tool_name(&format!("tools[{index}].name")));
        }
    }
    Ok(())
}

fn validate_input(input: &InteractionsInput) -> Result<(), ValidationError> {
    let empty_msg = match input {
        InteractionsInput::Text(s) if s.trim().is_empty() => Some("Input text cannot be empty"),
        InteractionsInput::Content(content) if is_content_empty(content) => {
            Some("Input content cannot be empty")
        }
        InteractionsInput::Contents(contents) if contents.is_empty() => {
            Some("Input content array cannot be empty")
        }
        InteractionsInput::Contents(contents) if contents.iter().any(is_content_empty) => {
            Some("Input content array contains empty content items")
        }
        InteractionsInput::Turns(turns) if turns.is_empty() => {
            Some("Input turns array cannot be empty")
        }
        InteractionsInput::Turns(turns) if turns.iter().any(is_turn_empty) => {
            Some("Input turns array contains empty turn items")
        }
        _ => None,
    };
    if let Some(msg) = empty_msg {
        return Err(invalid("input_cannot_be_empty", msg.to_string()));
    }

    fn has_file_search_content(content: &Content) -> bool {
        matches!(
            content,
            Content::FileSearchCall { .. } | Content::FileSearchResult { .. }
        )
    }

    fn check_turn(turn: &Turn) -> bool {
        if let Some(content) = &turn.content {
            match content {
                TurnContent::Contents(contents) => contents.iter().any(has_file_search_content),
                TurnContent::Text(_) => false,
            }
        } else {
            false
        }
    }

    let has_file_search = match input {
        InteractionsInput::Text(_) => false,
        InteractionsInput::Content(content) => has_file_search_content(content),
        InteractionsInput::Contents(contents) => contents.iter().any(has_file_search_content),
        InteractionsInput::Turns(turns) => turns.iter().any(check_turn),
    };

    if has_file_search {
        return Err(ValidationError::new("file_search_content_not_supported"));
    }
    Ok(())
}

fn is_content_empty(content: &Content) -> bool {
    match content {
        Content::Text { text, .. } => is_option_blank(text.as_ref()),
        Content::Image { data, uri, .. }
        | Content::Audio { data, uri, .. }
        | Content::Document { data, uri, .. }
        | Content::Video { data, uri, .. } => {
            is_option_blank(data.as_ref()) && is_option_blank(uri.as_ref())
        }
        Content::CodeExecutionCall { id, .. }
        | Content::UrlContextCall { id, .. }
        | Content::GoogleSearchCall { id, .. } => is_option_blank(id.as_ref()),
        Content::CodeExecutionResult { call_id, .. }
        | Content::UrlContextResult { call_id, .. }
        | Content::GoogleSearchResult { call_id, .. } => is_option_blank(call_id.as_ref()),
        _ => false,
    }
}

fn is_turn_empty(turn: &Turn) -> bool {
    match &turn.content {
        None => true,
        Some(TurnContent::Text(s)) => s.trim().is_empty(),
        Some(TurnContent::Contents(contents)) => {
            contents.is_empty() || contents.iter().any(is_content_empty)
        }
    }
}

fn validate_stop_sequences(seqs: &[String]) -> Result<(), ValidationError> {
    if seqs.len() > 5 {
        return Err(invalid(
            "too_many_stop_sequences",
            "Maximum 5 stop sequences allowed".to_string(),
        ));
    }
    if seqs.iter().any(|s| s.trim().is_empty()) {
        return Err(invalid(
            "stop_sequences_cannot_be_empty",
            "Stop sequences cannot contain empty strings".to_string(),
        ));
    }
    seqs.iter()
        .try_for_each(|s| validate_stop_sequence_len("stop_sequences", s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_keeps_the_audio_video_and_annotation_fields_the_public_api_added() {
        let contents = serde_json::json!([
            {"type": "audio", "data": "AAAA", "mime_type": "audio/wav", "channels": 1, "sample_rate": 24000},
            {
                "type": "video",
                "uri": "https://example.com/clip.mp4",
                "mime_type": "video/mp4",
                "processing": {"type": "static", "fps": 2.0, "start_offset": "10s"},
                "name": "clip"
            },
            {"type": "text", "text": "Paris is the capital of France.", "annotations": [
                {
                    "type": "url_citation",
                    "start_index": 0,
                    "end_index": 31,
                    "url": "https://en.wikipedia.org/wiki/Paris",
                    "title": "Paris"
                },
                {
                    "type": "file_citation",
                    "start_index": 0,
                    "end_index": 5,
                    "file_name": "atlas.pdf",
                    "page_number": 12,
                    "source": "fileSearchStores/atlas/documents/d1"
                }
            ]}
        ]);
        let request: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": contents, "store": false
        }))
        .unwrap();
        let written = crate::common::to_value_exact(&request).unwrap();
        assert_eq!(written["input"], contents);

        let delta: Delta = serde_json::from_value(serde_json::json!({
            "type": "audio", "data": "AAAA", "mime_type": "audio/wav", "channels": 2, "sample_rate": 48000
        }))
        .unwrap();
        let written = serde_json::to_value(&delta).unwrap();
        assert_eq!(
            (written["channels"].clone(), written["sample_rate"].clone()),
            (serde_json::json!(2), serde_json::json!(48000))
        );
    }

    #[test]
    fn a_request_declaring_each_public_tool_writes_it_back_as_sent() {
        let tools = serde_json::json!([
            {
                "type": "computer_use",
                "environment": "browser",
                "excluded_predefined_functions": ["drag_and_drop"],
                "disabled_safety_policies": ["financial_transactions"],
                "enable_prompt_injection_detection": true
            },
            {"type": "google_maps", "enable_widget": true, "latitude": 37.7749, "longitude": -122.4194},
            {
                "type": "retrieval",
                "retrieval_types": ["vertex_ai_search"],
                "vertex_ai_search_config": {"datastores": ["projects/p/locations/global/dataStores/d"]}
            },
            {
                "type": "mcp_server",
                "name": "weather",
                "url": "https://mcp.example.com/mcp",
                "allowed_tools": [{"mode": "validated", "tools": ["get_forecast"]}]
            },
            {"type": "google_search", "search_types": ["web_search", "image_search"]}
        ]);
        let request: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": "Find a cafe near the office.", "store": false, "tools": tools
        }))
        .unwrap();
        assert!(request.validate().is_ok(), "{:?}", request.validate());
        let written = crate::common::to_value_exact(&request).unwrap();
        assert_eq!(written["tools"], tools);

        let open_mode: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "input": "Find a cafe near the office.",
            "store": false,
            "tools": [{
                "type": "mcp_server",
                "name": "maps",
                "allowed_tools": [{"mode": "a_mode_of_no_api", "tools": ["find_place"]}]
            }],
            "generation_config": {"tool_choice": "a_mode_of_no_api"}
        }))
        .unwrap();
        let written = crate::common::to_value_exact(&open_mode).unwrap();
        assert_eq!(
            written["tools"][0]["allowed_tools"][0]["mode"],
            "a_mode_of_no_api"
        );
        assert_eq!(
            written["generation_config"]["tool_choice"],
            "a_mode_of_no_api"
        );
    }

    #[test]
    fn a_modeled_fields_camel_case_spelling_fills_the_typed_field() {
        let request: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": "hi", "store": false,
            "systemInstruction": "be brief",
            "responseFormat": {"type": "object"},
            "responseMimeType": "application/json",
            "generationConfig": {"temperature": 0.5},
            "responseModalities": ["text"],
            "previousInteractionId": "int_1"
        }))
        .unwrap();
        assert!(request.other.is_empty(), "{:?}", request.other);
        assert_eq!(request.system_instruction.as_deref(), Some("be brief"));
        assert_eq!(
            request.response_mime_type.as_deref(),
            Some("application/json")
        );
        assert!(request.response_format.is_some());
        assert!(request.generation_config.is_some());
        assert!(request.response_modalities.is_some());
        assert_eq!(request.previous_interaction_id.as_deref(), Some("int_1"));
        let written = crate::common::to_value_exact(&request).unwrap();
        assert_eq!(written["previous_interaction_id"], "int_1");
        assert!(written.get("previousInteractionId").is_none(), "{written}");

        let agent: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "agent": "deep-research", "input": "hi",
            "agentConfig": {"type": "deep-research"}
        }))
        .unwrap();
        assert!(agent.agent_config.is_some() && agent.other.is_empty());

        let both = serde_json::from_value::<InteractionsRequest>(serde_json::json!({
            "model": "m", "input": "hi",
            "previous_interaction_id": "int_1", "previousInteractionId": "int_2"
        }));
        let error = both.expect_err("both spellings of one field").to_string();
        assert!(error.contains("duplicate field"), "{error}");
    }

    #[test]
    fn a_config_keys_camel_case_spelling_fills_the_typed_field() {
        let request: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": "hi",
            "generationConfig": {
                "topP": 0.5,
                "stopSequences": ["END"],
                "toolChoice": {"allowedTools": {"mode": "validated", "tools": ["f"]}},
                "thinkingLevel": "low",
                "thinkingSummaries": "auto",
                "maxOutputTokens": 1,
                "speechConfig": [{"voice": "Kore"}],
                "imageConfig": {"aspectRatio": "16:9", "imageSize": "2K"}
            }
        }))
        .unwrap();
        let written = crate::common::to_value_exact(&request).unwrap();
        assert_eq!(
            written["generation_config"],
            serde_json::json!({
                "top_p": 0.5,
                "stop_sequences": ["END"],
                "tool_choice": {"allowed_tools": {"mode": "validated", "tools": ["f"]}},
                "thinking_level": "low",
                "thinking_summaries": "auto",
                "max_output_tokens": 1,
                "speech_config": [{"voice": "Kore"}],
                "image_config": {"aspect_ratio": "16:9", "image_size": "2K"}
            })
        );

        let agent: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "agent": "deep-research", "input": "hi",
            "agentConfig": {"type": "deep-research", "thinkingSummaries": "auto"}
        }))
        .unwrap();
        let written = crate::common::to_value_exact(&agent).unwrap();
        assert_eq!(
            written["agent_config"],
            serde_json::json!({"type": "deep-research", "thinking_summaries": "auto"})
        );

        let zero: InteractionsRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "input": "hi",
            "generationConfig": {"maxOutputTokens": 0}
        }))
        .unwrap();
        let error = zero
            .validate()
            .expect_err("a zero token budget")
            .to_string();
        assert!(error.contains("max_output_tokens"), "{error}");
    }

    #[test]
    fn a_request_keeps_the_fields_the_gateway_does_not_model() {
        let fields = serde_json::json!({
            "continuation_token": "tok_1",
            "safety_settings": [{"type": "harassment", "threshold": "block_none"}],
            "service_tier": "flex",
            "webhook_config": {"uris": ["https://example.com/hook"]},
            "environment": "remote",
            "labels": {"team": "a"},
            "cached_content": "cachedContents/1"
        });
        let mut body = serde_json::json!({"model": "m", "input": "hi", "store": false});
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let request: InteractionsRequest = serde_json::from_value(body).unwrap();
        let written = crate::common::to_value_exact(&request).unwrap();
        for (key, value) in fields.as_object().unwrap() {
            assert_eq!(&written[key], value, "{key}");
        }
    }

    fn refusal(result: Result<(), ValidationError>) -> (String, String) {
        let err = result.expect_err("a refusal");
        (
            err.code.to_string(),
            err.message.as_deref().unwrap_or("").to_string(),
        )
    }

    #[test]
    fn a_function_tool_has_a_name() {
        let tools = |names: &[&str]| -> Vec<InteractionsTool> {
            let mut tools = vec![InteractionsTool::GoogleSearch { search_types: None }];
            tools.extend(names.iter().map(|name| {
                serde_json::from_value::<InteractionsTool>(
                    serde_json::json!({"type": "function", "name": name}),
                )
                .expect("a function tool")
            }));
            tools
        };
        assert_eq!(
            refusal(validate_tools(&tools(&["f", ""]))),
            (
                "empty_string".to_string(),
                "Invalid 'tools[2].name': empty string. Expected a string with minimum length 1, \
                 but got an empty string instead."
                    .to_string()
            )
        );
        assert!(validate_tools(&tools(&["f", "g"])).is_ok());
    }

    #[test]
    fn the_cross_field_refusals_keep_their_codes_and_messages() {
        let agent = || InteractionsRequest {
            agent: Some("deep-research".to_string()),
            ..Default::default()
        };
        let cases = [
            (
                InteractionsRequest {
                    model: Some("m".to_string()),
                    agent: Some("a".to_string()),
                    ..Default::default()
                },
                "model_and_agent_mutually_exclusive",
                "Cannot set both model and agent. Provide exactly one.",
            ),
            (
                InteractionsRequest {
                    background: false,
                    ..agent()
                },
                "agent_requires_background",
                "Agent interactions require background mode to be enabled.",
            ),
            (
                InteractionsRequest {
                    model: Some("m".to_string()),
                    background: true,
                    ..Default::default()
                },
                "background_requires_agent",
                "Background mode is only supported for agent interactions.",
            ),
            (
                InteractionsRequest {
                    background: true,
                    stream: true,
                    ..agent()
                },
                "background_conflicts_with_stream",
                "Cannot set both background and stream to true.",
            ),
        ];
        for (request, code, message) in cases {
            assert_eq!(
                refusal(validate_interactions_request(&request)),
                (code.to_string(), message.to_string())
            );
        }
    }

    #[test]
    fn an_empty_input_is_refused_with_its_message() {
        assert_eq!(
            refusal(validate_input(&InteractionsInput::Text("  ".to_string()))),
            (
                "input_cannot_be_empty".to_string(),
                "Input text cannot be empty".to_string()
            )
        );
    }

    #[test]
    fn stop_sequences_are_refused_when_too_many_or_blank() {
        let six: Vec<String> = (0..6).map(|i| format!("s{i}")).collect();
        assert_eq!(
            refusal(validate_stop_sequences(&six)),
            (
                "too_many_stop_sequences".to_string(),
                "Maximum 5 stop sequences allowed".to_string()
            )
        );
        assert_eq!(
            refusal(validate_stop_sequences(&[
                "ok".to_string(),
                " ".to_string()
            ])),
            (
                "stop_sequences_cannot_be_empty".to_string(),
                "Stop sequences cannot contain empty strings".to_string()
            )
        );
    }

    #[test]
    fn a_stop_sequence_longer_than_the_bound_is_refused() {
        assert!(validate_stop_sequences(&["s".repeat(1024)]).is_ok());
        let (code, message) = refusal(validate_stop_sequences(&["s".repeat(1025)]));
        assert_eq!(code, "stop_sequence_too_long");
        assert!(message.contains("at most 1024 bytes"), "{message}");
    }

    /// The routing text keeps empty pieces and their spaces, the shape `join(" ")` gave, which a
    /// request's prefix-cache hash depends on.
    #[test]
    fn the_routing_text_joins_each_text_with_one_space() {
        let cases = [
            (serde_json::json!("plain"), "plain"),
            (serde_json::json!({"type": "text", "text": "one"}), "one"),
            (serde_json::json!({"type": "image", "uri": "u"}), ""),
            (
                serde_json::json!([
                    {"type": "text", "text": "a"},
                    {"type": "image", "uri": "u"},
                    {"type": "text"},
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "b"}
                ]),
                "a  b",
            ),
            (
                serde_json::json!([
                    {"role": "user", "content": "first"},
                    {"role": "model"},
                    {"role": "user", "content": [{"type": "image", "uri": "u"}]},
                    {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]}
                ]),
                "first   x y",
            ),
        ];
        for (input, expected) in cases {
            let request = InteractionsRequest {
                input: serde_json::from_value(input.clone()).expect("an input"),
                ..Default::default()
            };
            assert_eq!(request.extract_text_for_routing(), expected, "{input}");
        }
    }
}
