use openai_protocol::event_types::{
    CodeInterpreterCallEvent, FileSearchCallEvent, ImageGenerationCallEvent, ItemType, McpEvent,
    WebSearchCallEvent,
};

use super::ResponseFormat;

#[derive(Debug, Clone, Copy)]
pub struct FormatDescriptor {
    pub type_str: &'static str,
    /// Item-id kind without trailing `_` (e.g. `"ws"`), joined as `format!("{kind}_{rest}")`.
    pub id_prefix: &'static str,
    pub in_progress_event: &'static str,
    pub searching_event: Option<&'static str>,
    pub completed_event: &'static str,
    pub streams_arguments: bool,
}

/// Returns `None` for non-format item types like `function_call` or `message`.
pub fn format_from_type_str(type_str: &str) -> Option<ResponseFormat> {
    match type_str {
        ItemType::MCP_CALL => Some(ResponseFormat::Passthrough),
        ItemType::WEB_SEARCH_CALL => Some(ResponseFormat::WebSearchCall),
        ItemType::CODE_INTERPRETER_CALL => Some(ResponseFormat::CodeInterpreterCall),
        ItemType::FILE_SEARCH_CALL => Some(ResponseFormat::FileSearchCall),
        ItemType::IMAGE_GENERATION_CALL => Some(ResponseFormat::ImageGenerationCall),
        _ => None,
    }
}

/// Whether `item_type` is the output item type of a hosted tool call (web search, code
/// interpreter, file search, image generation).
pub fn is_hosted_tool_call_item_type(item_type: &str) -> bool {
    format_from_type_str(item_type).is_some_and(|f| f.to_builtin_tool_type().is_some())
}

pub const fn descriptor(format: ResponseFormat) -> FormatDescriptor {
    match format {
        ResponseFormat::WebSearchCall => FormatDescriptor {
            type_str: ItemType::WEB_SEARCH_CALL,
            id_prefix: "ws",
            in_progress_event: WebSearchCallEvent::IN_PROGRESS,
            searching_event: Some(WebSearchCallEvent::SEARCHING),
            completed_event: WebSearchCallEvent::COMPLETED,
            streams_arguments: false,
        },
        ResponseFormat::CodeInterpreterCall => FormatDescriptor {
            type_str: ItemType::CODE_INTERPRETER_CALL,
            id_prefix: "ci",
            in_progress_event: CodeInterpreterCallEvent::IN_PROGRESS,
            searching_event: Some(CodeInterpreterCallEvent::INTERPRETING),
            completed_event: CodeInterpreterCallEvent::COMPLETED,
            streams_arguments: false,
        },
        ResponseFormat::FileSearchCall => FormatDescriptor {
            type_str: ItemType::FILE_SEARCH_CALL,
            id_prefix: "fs",
            in_progress_event: FileSearchCallEvent::IN_PROGRESS,
            searching_event: Some(FileSearchCallEvent::SEARCHING),
            completed_event: FileSearchCallEvent::COMPLETED,
            streams_arguments: false,
        },
        ResponseFormat::ImageGenerationCall => FormatDescriptor {
            type_str: ItemType::IMAGE_GENERATION_CALL,
            id_prefix: "ig",
            in_progress_event: ImageGenerationCallEvent::IN_PROGRESS,
            searching_event: Some(ImageGenerationCallEvent::GENERATING),
            completed_event: ImageGenerationCallEvent::COMPLETED,
            streams_arguments: false,
        },
        ResponseFormat::Passthrough => FormatDescriptor {
            type_str: ItemType::MCP_CALL,
            id_prefix: "mcp",
            in_progress_event: McpEvent::CALL_IN_PROGRESS,
            searching_event: None,
            completed_event: McpEvent::CALL_COMPLETED,
            streams_arguments: true,
        },
    }
}
