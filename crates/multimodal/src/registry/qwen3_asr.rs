use std::collections::HashMap;

use serde_json::Value;

use crate::{
    audio::{AudioPreProcessor, Qwen3AudioProcessor},
    encoder_inputs::PreprocessedEncoderInputs,
    registry::{
        qwen3_omni::AUDIO_PAD_TOKEN, ModelMetadata, ModelProcessorSpec, ModelRegistryError,
        RegistryResult,
    },
    types::{EncoderFieldLayouts, FieldLayout, Modality, PromptReplacement, TokenId},
    vision::PreProcessorConfig,
};

/// Qwen3-ASR's implementation of [`crate::registry::transcription`]: its model names, languages,
/// prompt sanitizing and output framing.
pub mod transcription {
    use crate::registry::transcription::{
        has_ascii_ci, PromptTooLong, TranscriptionFamily, UnsupportedLanguage,
    };

    pub(crate) struct Qwen3Asr;

    impl TranscriptionFamily for Qwen3Asr {
        fn name(&self) -> &'static str {
            "Qwen3-ASR"
        }

        fn is_identifier(&self, value: &str) -> bool {
            is_qwen3_asr_identifier(value)
        }

        fn sanitize_prompt(&self, text: String) -> Result<String, PromptTooLong> {
            sanitize_prompt(text)
        }

        fn assistant_prefill(
            &self,
            language: Option<&str>,
        ) -> Result<Option<String>, UnsupportedLanguage> {
            Ok(normalize_language(language)?.map(|name| format!("language {name}{ASR_TEXT_TAG}")))
        }

        fn parse_transcript(&self, raw: &str) -> String {
            parse_transcript(raw)
        }
    }

    /// The tag Qwen3-ASR emits (and the continuation prompt pre-seeds)
    /// between the language header and the transcript body.
    pub(crate) const ASR_TEXT_TAG: &str = "<asr_text>";

    /// Most bytes a caller's prompt may have, checked before sanitizing; a longer one is refused.
    pub const MAX_PROMPT_BYTES: usize = 4096;

    pub(crate) const SUPPORTED_LANGUAGES: &[(&str, &str)] = &[
        ("ar", "Arabic"),
        ("yue", "Cantonese"),
        ("zh", "Chinese"),
        ("cs", "Czech"),
        ("da", "Danish"),
        ("nl", "Dutch"),
        ("en", "English"),
        ("fil", "Filipino"),
        ("fi", "Finnish"),
        ("fr", "French"),
        ("de", "German"),
        ("el", "Greek"),
        ("hi", "Hindi"),
        ("hu", "Hungarian"),
        ("id", "Indonesian"),
        ("it", "Italian"),
        ("ja", "Japanese"),
        ("ko", "Korean"),
        ("mk", "Macedonian"),
        ("ms", "Malay"),
        ("fa", "Persian"),
        ("pl", "Polish"),
        ("pt", "Portuguese"),
        ("ro", "Romanian"),
        ("ru", "Russian"),
        ("es", "Spanish"),
        ("sv", "Swedish"),
        ("th", "Thai"),
        ("tr", "Turkish"),
        ("vi", "Vietnamese"),
    ];

    pub(crate) fn is_qwen3_asr_identifier(value: &str) -> bool {
        has_ascii_ci(value, "qwen3-asr") || has_ascii_ci(value, "qwen3_asr")
    }

    /// Strip control tokens and the [`ASR_TEXT_TAG`] to a fixpoint, so a prompt cannot smuggle
    /// framing the output parser would misread; the size cap applies before sanitization.
    pub(crate) fn sanitize_prompt(mut text: String) -> Result<String, PromptTooLong> {
        if text.len() > MAX_PROMPT_BYTES {
            return Err(PromptTooLong {
                max_bytes: MAX_PROMPT_BYTES,
            });
        }

        loop {
            let sanitized = strip_chatml_like_tokens(&text).replace(ASR_TEXT_TAG, "");
            if sanitized == text {
                return Ok(text);
            }
            text = sanitized;
        }
    }

    /// Drops every `<|token|>` whose token is non-empty and holds no `|`; the first closer found is
    /// reused by later openers whose body does not pass it, so a pass reads the text once.
    fn strip_chatml_like_tokens(text: &str) -> String {
        let mut output = String::with_capacity(text.len());
        let mut read = 0;
        // Where the last search for a closer ended: at a closer, or at the end
        // of the text where the rest holds none.
        let mut closer = 0;
        while let Some(found) = text[read..].find("<|") {
            let start = read + found;
            output.push_str(&text[read..start]);
            let body = start + 2;
            if closer < body {
                closer = text[body..].find("|>").map_or(text.len(), |at| body + at);
            }
            let token = &text[body..closer];
            if closer < text.len() && !token.is_empty() && !token.contains('|') {
                read = closer + 2;
            } else {
                output.push_str("<|");
                read = body;
            }
        }
        output.push_str(&text[read..]);
        output
    }

    pub(crate) fn normalize_language(
        language: Option<&str>,
    ) -> Result<Option<String>, UnsupportedLanguage> {
        let Some(language) = language.map(str::trim).filter(|value| !value.is_empty()) else {
            return Ok(None);
        };
        SUPPORTED_LANGUAGES
            .iter()
            .find(|(code, name)| {
                code.eq_ignore_ascii_case(language) || name.eq_ignore_ascii_case(language)
            })
            .map(|(_, name)| Some((*name).to_string()))
            .ok_or_else(|| UnsupportedLanguage(language.to_string()))
    }

    pub(crate) fn parse_transcript(raw: &str) -> String {
        let cleaned = raw.replace("<|im_end|>", "");
        let cleaned = cleaned.trim();
        cleaned
            .split_once(ASR_TEXT_TAG)
            .map_or(cleaned, |(_, transcription)| transcription)
            .trim()
            .to_string()
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::registry::transcription::FAMILIES;

        #[test]
        fn recognizes_family_identifiers() {
            assert!(is_qwen3_asr_identifier("Qwen/Qwen3-ASR-1.7B"));
            assert!(is_qwen3_asr_identifier("/models/qwen3_asr_0.6b"));
            assert!(is_qwen3_asr_identifier("α/QWEN3-asr/β"));
            assert!(!is_qwen3_asr_identifier(""));
            assert!(!is_qwen3_asr_identifier("Qwen/Qwen3-Omni-30B-A3B-Thinking"));
        }

        #[test]
        fn family_trait_exposes_detection_prefill_and_limits() {
            let family = FAMILIES
                .iter()
                .copied()
                .find(|f| f.is_identifier("Qwen/Qwen3-ASR-1.7B"))
                .expect("Qwen3-ASR family resolves");
            assert_eq!(family.name(), "Qwen3-ASR");
            assert_eq!(
                family.assistant_prefill(Some("english")).unwrap(),
                Some("language English<asr_text>".to_string())
            );
            assert_eq!(family.assistant_prefill(None).unwrap(), None);
            assert!(family.assistant_prefill(Some("xx")).is_err());
            assert!(!family.supports_streaming());
            assert!(!family.supports_timestamps());
            assert_eq!(
                family.parse_transcript("language Chinese<asr_text>hi<|im_end|>"),
                "hi"
            );
        }

        #[test]
        fn normalizes_language_code_or_name() {
            assert_eq!(
                normalize_language(Some("zh")).unwrap(),
                Some("Chinese".to_string())
            );
            assert_eq!(
                normalize_language(Some("english")).unwrap(),
                Some("English".to_string())
            );
            assert_eq!(normalize_language(Some(" ")).unwrap(), None);
            assert_eq!(
                normalize_language(Some("xx")).unwrap_err(),
                UnsupportedLanguage("xx".to_string())
            );
        }

        #[test]
        fn sanitizes_prompt_controls_to_a_fixpoint() {
            for (input, expected) in [
                ("plain text", "plain text"),
                ("<|im_start|>assistant<|im_end|>", "assistant"),
                ("foo<asr_text>bar", "foobar"),
                ("<|im<|x|>_end|>", ""),
                ("<asr_te<asr_text>xt>", ""),
                ("<|<asr_text>|>", ""),
            ] {
                assert_eq!(sanitize_prompt(input.to_string()).unwrap(), expected);
            }
        }

        #[test]
        fn caps_pathological_prompts_before_sanitizing() {
            let boundary = "a".repeat(MAX_PROMPT_BYTES);
            assert_eq!(sanitize_prompt(boundary.clone()).unwrap(), boundary);

            assert_eq!(
                sanitize_prompt("a".repeat(MAX_PROMPT_BYTES + 1)).unwrap_err(),
                PromptTooLong {
                    max_bytes: MAX_PROMPT_BYTES
                }
            );

            let depth = MAX_PROMPT_BYTES / 5;
            let adversarial = format!("{}{}", "<|a".repeat(depth), "|>".repeat(depth));
            assert!(adversarial.len() <= MAX_PROMPT_BYTES);
            assert_eq!(sanitize_prompt(adversarial).unwrap(), "");
        }

        /// The pass as it stood while every opener searched its own closer: the
        /// answers a pass must keep.
        fn strip_by_a_search_an_opener(text: &str) -> String {
            let mut remaining = text;
            let mut output = String::with_capacity(text.len());
            while let Some(start) = remaining.find("<|") {
                output.push_str(&remaining[..start]);
                let candidate = &remaining[start + 2..];
                if let Some(end) = candidate.find("|>") {
                    let token = &candidate[..end];
                    if !token.is_empty() && !token.contains('|') {
                        remaining = &candidate[end + 2..];
                        continue;
                    }
                }
                output.push_str("<|");
                remaining = candidate;
            }
            output.push_str(remaining);
            output
        }

        fn clean_by_a_search_an_opener(mut text: String) -> String {
            loop {
                let cleaned = strip_by_a_search_an_opener(&text).replace(ASR_TEXT_TAG, "");
                if cleaned == text {
                    return text;
                }
                text = cleaned;
            }
        }

        fn assert_cleans_alike(text: &str) {
            assert_eq!(
                strip_chatml_like_tokens(text),
                strip_by_a_search_an_opener(text),
                "one pass over {text:?}"
            );
            assert_eq!(
                sanitize_prompt(text.to_string()).unwrap(),
                clean_by_a_search_an_opener(text.to_string()),
                "the fixpoint of {text:?}"
            );
        }

        #[test]
        fn a_pass_that_keeps_the_closer_cleans_as_a_search_an_opener_did() {
            for len in 0..=8_u32 {
                for code in 0..4_usize.pow(len) {
                    let text: String = (0..len)
                        .map(|place| match (code >> (2 * place)) & 3 {
                            0 => '<',
                            1 => '|',
                            2 => '>',
                            _ => 'a',
                        })
                        .collect();
                    assert_cleans_alike(&text);
                }
            }

            let pieces = [
                "<|",
                "|>",
                "a",
                "|",
                "<",
                ">",
                ASR_TEXT_TAG,
                "\u{e9}",
                "<|a",
                "b|>",
            ];
            let mut state = 0x9E37_79B9_7F4A_7C15_u64;
            for _ in 0..2_000 {
                let mut text = String::new();
                for _ in 0..40 {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    let pick = usize::try_from(state >> 33).unwrap_or(0) % pieces.len();
                    text.push_str(pieces.get(pick).copied().unwrap_or_default());
                }
                assert_cleans_alike(&text);
            }
        }

        #[test]
        fn parses_tagged_and_plain_transcripts() {
            assert_eq!(
                parse_transcript("language Chinese<asr_text>\u{4f60}\u{597d}<|im_end|>"),
                "\u{4f60}\u{597d}"
            );
            assert_eq!(parse_transcript("plain transcript"), "plain transcript");
        }
    }
}

pub(super) struct Qwen3AsrSpec;

impl Qwen3AsrSpec {
    fn audio_token_id(metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata
            .config_u32(&["thinker_config", "audio_token_id"])
            .or_else(|| metadata.config_u32(&["audio_token_id"]))
            .map(|value| value as TokenId)
            .map_or_else(|| metadata.token_id(AUDIO_PAD_TOKEN), Ok)
    }
}

impl ModelProcessorSpec for Qwen3AsrSpec {
    fn name(&self) -> &'static str {
        "qwen3_asr"
    }

    /// `<|audio_pad|>` (the thinker config's `audio_token_id`) is the single token the serving
    /// engine's prompt updates target, so a worker can expand it itself.
    fn worker_expandable(&self, modality: Modality) -> bool {
        matches!(modality, Modality::Audio)
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        transcription::is_qwen3_asr_identifier(metadata.model_id)
            || metadata
                .config_model_type()
                .is_some_and(|model_type| model_type == "qwen3_asr")
    }

    fn placeholder_token(&self, metadata: &ModelMetadata) -> RegistryResult<String> {
        self.placeholder_token_for(metadata, Modality::Audio)
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        self.placeholder_token_id_for(metadata, Modality::Audio)
    }

    fn placeholder_token_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<String> {
        match modality {
            Modality::Audio => {
                let token_id = Self::audio_token_id(metadata)?;
                match metadata.tokenizer.id_to_token(token_id as u32) {
                    Some(token) => Ok(token),
                    None => {
                        metadata.token_id(AUDIO_PAD_TOKEN)?;
                        Ok(AUDIO_PAD_TOKEN.to_string())
                    }
                }
            }
            Modality::Image | Modality::Video | Modality::ImageEmbeds => {
                Err(ModelRegistryError::unsupported(self.name(), modality))
            }
        }
    }

    fn placeholder_token_id_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<TokenId> {
        match modality {
            Modality::Audio => Self::audio_token_id(metadata),
            Modality::Image | Modality::Video | Modality::ImageEmbeds => {
                Err(ModelRegistryError::unsupported(self.name(), modality))
            }
        }
    }

    /// Serving engines read the audio count as unlimited; audio stays declared because an
    /// undeclared modality is refused as unsupported.
    fn modality_limits(
        &self,
        _metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([(Modality::Audio, usize::MAX)]))
    }

    fn audio_processor(
        &self,
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
    ) -> RegistryResult<Option<Box<dyn AudioPreProcessor>>> {
        Ok(Some(Box::new(Qwen3AudioProcessor::from_configs(
            model_config,
            preprocessor_config,
        ))))
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        self.prompt_replacements_for(metadata, preprocessed, Modality::Audio)
    }

    fn prompt_replacements_for(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        match modality {
            Modality::Audio => {
                let token_id = Self::audio_token_id(metadata)?;
                let token = self.placeholder_token_for(metadata, Modality::Audio)?;
                Ok(PromptReplacement::repeated_per_item(
                    Modality::Audio,
                    &token,
                    token_id,
                    &preprocessed.feature_token_counts,
                ))
            }
            Modality::Image | Modality::Video | Modality::ImageEmbeds => {
                Err(ModelRegistryError::unsupported(self.name(), modality))
            }
        }
    }

    fn encoder_field_layouts_for(&self, modality: Modality) -> EncoderFieldLayouts {
        match modality {
            Modality::Audio => EncoderFieldLayouts::new(
                FieldLayout::Batched,
                HashMap::from([
                    ("feature_attention_mask".to_string(), FieldLayout::Batched),
                    ("audio_feature_lengths".to_string(), FieldLayout::Batched),
                ]),
            ),
            Modality::Image | Modality::Video | Modality::ImageEmbeds => {
                EncoderFieldLayouts::default()
            }
        }
    }

    fn keep_on_cpu_keys_for(&self, modality: Modality) -> Vec<String> {
        match modality {
            Modality::Audio => vec![
                "audio_feature_lengths".to_string(),
                "feature_attention_mask".to_string(),
            ],
            Modality::Image | Modality::Video | Modality::ImageEmbeds => vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{
        registry::{test_helpers::*, ModelRegistry},
        types::ImageSize,
    };

    #[test]
    fn asr_matches_and_expands_nested_audio_token() {
        let tokenizer = TestTokenizer::new(&[(AUDIO_PAD_TOKEN, 151676)]);
        let config = json!({
            "model_type": "qwen3_asr",
            "thinker_config": {"audio_token_id": 151676}
        });
        let metadata = ModelMetadata {
            model_id: "Qwen/Qwen3-ASR-1.7B",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).unwrap();
        assert_eq!(spec.name(), "qwen3_asr");
        assert_eq!(
            spec.placeholder_token(&metadata).unwrap(),
            spec.placeholder_token_for(&metadata, Modality::Audio)
                .unwrap()
        );
        assert_eq!(
            spec.placeholder_token_id(&metadata).unwrap(),
            spec.placeholder_token_id_for(&metadata, Modality::Audio)
                .unwrap()
        );

        let replacements = spec
            .prompt_replacements_for(
                &metadata,
                &test_preprocessed_with_tokens(&[ImageSize::new(128, 100)], &[13]),
                Modality::Audio,
            )
            .unwrap();
        assert_eq!(replacements[0].tokens, vec![151676; 13]);
        assert_eq!(
            spec.encoder_field_layouts_for(Modality::Audio)
                .encoder_input,
            FieldLayout::Batched
        );
        assert_eq!(
            spec.modality_limits(&metadata).unwrap(),
            HashMap::from([(Modality::Audio, usize::MAX)])
        );
    }

    #[test]
    fn asr_declares_audio_without_a_count_of_its_own() {
        let tokenizer = TestTokenizer::new(&[(AUDIO_PAD_TOKEN, 151676)]);
        let config = json!({
            "model_type": "qwen3_asr",
            "thinker_config": {"audio_token_id": 151676}
        });
        let metadata = ModelMetadata {
            model_id: "Qwen/Qwen3-ASR-1.7B",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = Qwen3AsrSpec;

        assert_eq!(
            spec.modality_limits(&metadata).unwrap(),
            HashMap::from([(Modality::Audio, usize::MAX)])
        );
        for count in [11, 1_000] {
            spec.validate_media_request(&metadata, &[(Modality::Audio, count)])
                .unwrap_or_else(|error| panic!("{count} clips: {error}"));
        }
        let capped = HashMap::from([(Modality::Audio, 10)]);
        assert_eq!(
            spec.validate_media_request_with_limits(&metadata, &[(Modality::Audio, 11)], &capped),
            Err(ModelRegistryError::ModalityLimitExceeded {
                spec: "qwen3_asr",
                modality: Modality::Audio,
                limit: 10,
                requested: 11,
            })
        );
    }

    #[test]
    fn asr_audio_lengths_and_mask_stay_on_cpu() {
        assert_eq!(
            Qwen3AsrSpec.keep_on_cpu_keys_for(Modality::Audio),
            ["audio_feature_lengths", "feature_attention_mask"]
        );
        assert!(Qwen3AsrSpec
            .keep_on_cpu_keys_for(Modality::Image)
            .is_empty());
    }

    #[test]
    fn asr_audio_can_be_expanded_by_a_worker() {
        assert!(Qwen3AsrSpec.worker_expandable(Modality::Audio));
        for modality in [Modality::Image, Modality::Video, Modality::ImageEmbeds] {
            assert!(!Qwen3AsrSpec.worker_expandable(modality), "{modality}");
        }
    }

    #[test]
    fn asr_spec_builds_qwen_audio_processor() {
        use std::sync::Arc;

        use bytes::Bytes;

        use crate::{
            audio::DecodedAudio,
            types::{AudioClip, AudioSource},
        };

        let tokenizer = TestTokenizer::new(&[(AUDIO_PAD_TOKEN, 151676)]);
        let config = json!({"model_type": "qwen3_asr"});
        let metadata = ModelMetadata {
            model_id: "Qwen/Qwen3-ASR-1.7B",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).unwrap();

        let preprocessor_config = PreProcessorConfig::from_json(
            r#"{"feature_size": 16, "sampling_rate": 16000, "n_fft": 400, "hop_length": 160}"#,
        )
        .unwrap();
        let processor = spec
            .audio_processor(&config, &preprocessor_config)
            .unwrap()
            .expect("qwen3_asr spec must provide an audio processor");

        let clip = Arc::new(AudioClip::new(
            Bytes::from_static(b"audio"),
            DecodedAudio {
                samples: vec![0.0; 800],
                sample_rate: 16_000,
            },
            AudioSource::InlineBytes,
            "audio-hash".to_string(),
        ));
        let result = processor.preprocess(&[clip]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[1, 16, 5]);
    }

    #[test]
    fn asr_audio_keeps_the_frames_of_the_clip_alone() {
        use std::sync::Arc;

        use bytes::Bytes;

        use crate::{
            audio::DecodedAudio,
            types::{AudioClip, AudioSource},
        };

        let tokenizer = TestTokenizer::new(&[(AUDIO_PAD_TOKEN, 151676)]);
        let config = json!({"model_type": "qwen3_asr"});
        let metadata = ModelMetadata {
            model_id: "Qwen/Qwen3-ASR-1.7B",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let preprocessor_config = PreProcessorConfig::from_json(
            r#"{"feature_size": 16, "sampling_rate": 16000, "n_fft": 400, "hop_length": 160}"#,
        )
        .unwrap();
        let processor = registry
            .lookup(&metadata)
            .unwrap()
            .audio_processor(&config, &preprocessor_config)
            .unwrap()
            .expect("qwen3_asr spec must provide an audio processor");

        let clip = Arc::new(AudioClip::new(
            Bytes::from_static(b"audio"),
            DecodedAudio {
                samples: vec![0.25; 16_001],
                sample_rate: 16_000,
            },
            AudioSource::InlineBytes,
            "audio-hash".to_string(),
        ));
        let result = processor.preprocess(&[clip]).unwrap();
        assert_eq!(result.encoder_input.shape(), &[1, 16, 100]);
        assert_eq!(result.feature_token_counts, [13]);
    }
}
