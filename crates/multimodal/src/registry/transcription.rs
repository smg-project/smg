use super::{nemotron_transcribe, qwen3_asr};

pub trait TranscriptionFamily: Send + Sync {
    fn name(&self) -> &'static str;

    fn is_identifier(&self, value: &str) -> bool;

    fn sanitize_prompt(&self, text: String) -> Result<String, PromptTooLong>;

    /// `None` when no language was given; `Err` for an unsupported language.
    fn assistant_prefill(
        &self,
        language: Option<&str>,
    ) -> Result<Option<String>, UnsupportedLanguage>;

    fn parse_transcript(&self, raw: &str) -> String;

    /// The audio part goes first; the family's template places the text ahead of the audio anchor.
    fn instruction(&self) -> Option<&'static str> {
        None
    }

    fn template_flags(&self) -> &'static [(&'static str, bool)] {
        &[]
    }

    fn supports_streaming(&self) -> bool {
        false
    }

    fn supports_timestamps(&self) -> bool {
        false
    }
}

/// Every supported transcription family; first match wins.
pub static FAMILIES: &[&dyn TranscriptionFamily] = &[
    &qwen3_asr::transcription::Qwen3Asr,
    &nemotron_transcribe::transcription::NemotronTranscribe,
];

#[derive(Debug, PartialEq, Eq)]
pub struct PromptTooLong {
    pub max_bytes: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct UnsupportedLanguage(pub String);
