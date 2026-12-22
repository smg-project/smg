use serde::{Deserialize, Serialize};
use smg_mcp::{BuiltinToolType, ResponseFormatConfig};

/// Format for transforming MCP responses to OpenAI-shaped output items.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ResponseFormat {
    #[default]
    Passthrough,
    WebSearchCall,
    CodeInterpreterCall,
    FileSearchCall,
    ImageGenerationCall,
}

impl ResponseFormat {
    /// Inverse of [`smg_mcp::BuiltinToolType::response_format`]; `None` for `Passthrough`.
    pub const fn to_builtin_tool_type(self) -> Option<BuiltinToolType> {
        match self {
            ResponseFormat::Passthrough => None,
            ResponseFormat::WebSearchCall => Some(BuiltinToolType::WebSearchPreview),
            ResponseFormat::CodeInterpreterCall => Some(BuiltinToolType::CodeInterpreter),
            ResponseFormat::FileSearchCall => Some(BuiltinToolType::FileSearch),
            ResponseFormat::ImageGenerationCall => Some(BuiltinToolType::ImageGeneration),
        }
    }
}

impl From<ResponseFormatConfig> for ResponseFormat {
    fn from(config: ResponseFormatConfig) -> Self {
        match config {
            ResponseFormatConfig::Passthrough => ResponseFormat::Passthrough,
            ResponseFormatConfig::WebSearchCall => ResponseFormat::WebSearchCall,
            ResponseFormatConfig::CodeInterpreterCall => ResponseFormat::CodeInterpreterCall,
            ResponseFormatConfig::FileSearchCall => ResponseFormat::FileSearchCall,
            ResponseFormatConfig::ImageGenerationCall => ResponseFormat::ImageGenerationCall,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/openai_bridge/response_format/tests.rs"]
mod tests;
