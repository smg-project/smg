use super::{nemotron_transcribe, qwen3_asr};

/// One transcription-capable model family, expressed protocol-free so the gateway's generic
/// pipeline stage consumes it without a per-model branch.
pub trait TranscriptionFamily: Send + Sync {
    /// Family name, as rendered in user-facing errors.
    fn name(&self) -> &'static str;

    /// Whether a model id, path, or worker-label value names this family.
    fn is_identifier(&self, value: &str) -> bool;

    /// Caps the size and strips control tokens; the gateway checks neither.
    fn sanitize_prompt(&self, text: String) -> Result<String, PromptTooLong>;

    /// `None` when no language was given; `Err` for an unsupported language.
    fn assistant_prefill(
        &self,
        language: Option<&str>,
    ) -> Result<Option<String>, UnsupportedLanguage>;

    /// Post-process raw model output into the transcript text.
    fn parse_transcript(&self, raw: &str) -> String;

    /// The audio part goes first; the family's template places the text ahead of the audio anchor.
    fn instruction(&self) -> Option<&'static str> {
        None
    }

    /// The boolean variables the family sets for its chat template.
    fn template_flags(&self) -> &'static [(&'static str, bool)] {
        &[]
    }

    /// Whether the family serves streaming transcription.
    fn supports_streaming(&self) -> bool {
        false
    }

    /// Whether the family produces word/segment timestamps.
    fn supports_timestamps(&self) -> bool {
        false
    }
}

/// Every supported transcription family; first match wins.
pub static FAMILIES: &[&dyn TranscriptionFamily] = &[
    &qwen3_asr::transcription::Qwen3Asr,
    &nemotron_transcribe::transcription::NemotronTranscribe,
];

pub(crate) fn has_ascii_ci(h: &str, n: &str) -> bool {
    let (hb, nb) = (h.as_bytes(), n.as_bytes());
    nb.is_empty() || hb.windows(nb.len()).any(|w| w.eq_ignore_ascii_case(nb))
}

/// A caller prompt exceeded the family's prompt byte cap.
#[derive(Debug, PartialEq, Eq)]
pub struct PromptTooLong {
    pub max_bytes: usize,
}

/// The requested language is not in the family's supported set.
#[derive(Debug, PartialEq, Eq)]
pub struct UnsupportedLanguage(pub String);
