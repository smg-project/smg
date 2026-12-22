use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    media::FrameSampling,
    registry::{
        layouts::grid_patch_layouts_for, ModelMetadata, ModelProcessorSpec, ModelRegistryError,
        RegistryResult,
    },
    types::{EncoderFieldLayouts, Modality, PromptReplacement, TokenId},
    vision::{PreProcessorConfig, Qwen2VLProcessor, VisionPreProcessor},
};

pub(super) const IMAGE_PAD_TOKEN: &str = "<|image_pad|>";

const VIDEO_PAD_TOKEN: &str = "<|video_pad|>";

/// The loader's default frames per temporal group, which the servicer refuses to override; the
/// loader never reads the processor config's `temporal_patch_size`.
const LOADER_TEMPORAL_PATCH_SIZE: usize = 2;

/// The most frames the family's own video loader hands its processor.
const LOADER_MAX_FRAMES: usize = 768;

pub(super) fn loader_frame_sampling() -> FrameSampling {
    FrameSampling::SteppedGroups {
        temporal_patch_size: LOADER_TEMPORAL_PATCH_SIZE,
        max_frames: LOADER_MAX_FRAMES,
    }
}

pub(super) struct QwenVLVisionSpec;

impl QwenVLVisionSpec {
    fn pad_token_id(metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.config_token_id("image_token_id")
    }

    /// A config that names no video token id keeps video unsupported on every surface.
    fn names_a_video_token(config: &Value) -> bool {
        config
            .get("video_token_id")
            .and_then(Value::as_u64)
            .is_some()
    }

    fn video_pad_token_id(metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.config_token_id("video_token_id")
    }
}

impl ModelProcessorSpec for QwenVLVisionSpec {
    fn name(&self) -> &'static str {
        "qwen_vl"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        // A local parent directory such as "vllm" does not identify a vision model.
        let id = metadata
            .model_id
            .trim_end_matches(['/', '\\'])
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        // An `exaone4_5` config names this family's image processor, its patch, merge and
        // pixel bounds, and its pad ids.
        id.contains("qwen") && id.contains("vl")
            || metadata
                .config_model_type()
                .is_some_and(|mt| mt == "qwen2_vl" || mt == "exaone4_5")
    }

    fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
        Ok(IMAGE_PAD_TOKEN.to_string())
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        // Must match image_token_id, the repeated token of the expanded sequence; vision_token_id
        // (<|vision_pad|>) is distinct and the chat template never emits it.
        Self::pad_token_id(metadata)
    }

    fn placeholder_token_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<String> {
        match modality {
            Modality::Image => self.placeholder_token(metadata),
            Modality::Video if Self::names_a_video_token(metadata.config) => {
                Ok(VIDEO_PAD_TOKEN.to_string())
            }
            _ => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }

    fn placeholder_token_id_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<TokenId> {
        match modality {
            Modality::Image => Self::pad_token_id(metadata),
            Modality::Video if Self::names_a_video_token(metadata.config) => {
                Self::video_pad_token_id(metadata)
            }
            _ => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }

    /// No per-request image count: the serving engines read it as unlimited (`image: None`); a
    /// number of the spec's own would be a declared default, not a bound.
    fn modality_limits(
        &self,
        metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        let mut limits = HashMap::from([(Modality::Image, usize::MAX)]);
        if Self::names_a_video_token(metadata.config) {
            limits.insert(Modality::Video, usize::MAX);
        }
        Ok(limits)
    }

    fn vision_processor(
        &self,
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        match modality {
            Modality::Image => {}
            Modality::Video if Self::names_a_video_token(model_config) => {}
            _ => return Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
        let processor = Qwen2VLProcessor::from_config_for(preprocessor_config, modality);
        processor
            .validate()
            .map_err(|error| ModelRegistryError::InvalidPreprocessorConfig {
                spec: self.name(),
                modality,
                reason: error.to_string(),
            })?;
        Ok(Box::new(processor))
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let pad_token_id = Self::pad_token_id(metadata)?;
        let placeholder_token = self.placeholder_token(metadata)?;
        // The chat template already wraps each image in <|vision_start|> ... <|vision_end|>, so
        // only the single <|image_pad|> expands, to N pad tokens.
        Ok(PromptReplacement::repeated_per_item(
            Modality::Image,
            &placeholder_token,
            pad_token_id,
            &preprocessed.feature_token_counts,
        ))
    }

    fn prompt_replacements_for(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        match modality {
            Modality::Image => self.prompt_replacements(metadata, preprocessed),
            Modality::Video if Self::names_a_video_token(metadata.config) => {
                Ok(PromptReplacement::repeated_per_item(
                    Modality::Video,
                    VIDEO_PAD_TOKEN,
                    Self::video_pad_token_id(metadata)?,
                    &preprocessed.feature_token_counts,
                ))
            }
            _ => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }

    fn video_frame_sampling(&self) -> FrameSampling {
        loader_frame_sampling()
    }

    /// No legacy field map is declared: the trait's default reads one, and this override replaces
    /// it.
    fn encoder_field_layouts_for(&self, modality: Modality) -> EncoderFieldLayouts {
        grid_patch_layouts_for(modality)
    }

    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec!["image_grid_thw".to_string(), "video_grid_thw".to_string()]
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::{
        registry::{test_helpers::*, ModelMetadata, ModelRegistry},
        types::ImageSize,
    };

    #[test]
    fn qwen_vision_uses_config_token_ids() {
        let tokenizer =
            TestTokenizer::new(&[("<|vision_pad|>", 151654), ("<|image_pad|>", 151655)]);
        let config = json!({
            "model_type": "qwen2_vl",
            "vision_start_token_id": 151652,
            "vision_token_id": 151654,
            "image_token_id": 151655,
            "vision_config": {"patch_size": 14}
        });
        let metadata = ModelMetadata {
            model_id: "Qwen2-VL-7B",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("qwen spec");
        let placeholder_token = spec.placeholder_token(&metadata).unwrap();
        assert_eq!(metadata.token_id(&placeholder_token).unwrap(), 151655);
        assert_eq!(spec.placeholder_token_id(&metadata).unwrap(), 151655);
        // 448/14 = 32 grid, merge_size=2 => (32*32)/4 = 256 tokens
        let replacements = spec
            .prompt_replacements(
                &metadata,
                &test_preprocessed_with_tokens(&[ImageSize::new(448, 448)], &[256]),
            )
            .unwrap();
        assert_eq!(replacements[0].tokens.len(), 256);
        assert_eq!(replacements[0].tokens[0], 151655); // pad (image_token_id)
        assert_eq!(*replacements[0].tokens.last().unwrap(), 151655);
    }

    #[test]
    fn qwen_vl_declares_images_without_a_count_of_its_own() {
        use std::collections::HashMap;

        use crate::{
            registry::{ModelProcessorSpec, ModelRegistryError},
            types::Modality,
        };

        let tokenizer = TestTokenizer::new(&[("<|image_pad|>", 151655)]);
        let config = json!({
            "model_type": "qwen2_vl",
            "vision_start_token_id": 151652,
            "vision_token_id": 151654,
            "image_token_id": 151655
        });
        let metadata = ModelMetadata {
            model_id: "Qwen2-VL-7B-Instruct",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = super::QwenVLVisionSpec;

        assert_eq!(
            spec.modality_limits(&metadata).unwrap(),
            HashMap::from([(Modality::Image, usize::MAX)])
        );
        for count in [11, 1_000] {
            spec.validate_media_request(&metadata, &[(Modality::Image, count)])
                .unwrap_or_else(|error| panic!("{count} images: {error}"));
        }
        let capped = HashMap::from([(Modality::Image, 10)]);
        assert_eq!(
            spec.validate_media_request_with_limits(&metadata, &[(Modality::Image, 11)], &capped),
            Err(ModelRegistryError::ModalityLimitExceeded {
                spec: "qwen_vl",
                modality: Modality::Image,
                limit: 10,
                requested: 11,
            })
        );
        assert!(matches!(
            spec.validate_media_request(&metadata, &[(Modality::Video, 1)]),
            Err(ModelRegistryError::UnsupportedModality {
                modality: Modality::Video,
                ..
            })
        ));
    }

    #[test]
    fn qwen_vl_serves_video_when_the_config_names_a_video_token() {
        use std::collections::HashMap;

        use crate::{
            media::FrameSampling,
            registry::{ModelProcessorSpec, ModelRegistryError},
            types::{FieldLayout, Modality},
            vision::PreProcessorConfig,
        };

        let tokenizer = TestTokenizer::new(&[("<|image_pad|>", 151655), ("<|video_pad|>", 151656)]);
        let config = json!({
            "model_type": "qwen2_5_vl",
            "vision_start_token_id": 151652,
            "vision_token_id": 151654,
            "image_token_id": 151655,
            "video_token_id": 151656
        });
        let metadata = ModelMetadata {
            model_id: "Qwen2.5-VL-7B-Instruct",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = super::QwenVLVisionSpec;

        assert_eq!(
            spec.modality_limits(&metadata).unwrap(),
            HashMap::from([(Modality::Image, usize::MAX), (Modality::Video, usize::MAX)])
        );
        for count in [1, 2, 100] {
            spec.validate_media_request(&metadata, &[(Modality::Video, count)])
                .unwrap_or_else(|error| panic!("{count} clips: {error}"));
        }
        let capped = HashMap::from([(Modality::Video, 1)]);
        assert_eq!(
            spec.validate_media_request_with_limits(&metadata, &[(Modality::Video, 2)], &capped),
            Err(ModelRegistryError::ModalityLimitExceeded {
                spec: "qwen_vl",
                modality: Modality::Video,
                limit: 1,
                requested: 2,
            })
        );
        assert_eq!(
            spec.placeholder_token_for(&metadata, Modality::Video)
                .unwrap(),
            "<|video_pad|>"
        );
        assert_eq!(
            spec.placeholder_token_id_for(&metadata, Modality::Video)
                .unwrap(),
            151656
        );
        // A clip whose grid is 2 x 4 x 4 at merge size 2 is 8 tokens.
        let replacements = spec
            .prompt_replacements_for(
                &metadata,
                &test_preprocessed_with_tokens(&[ImageSize::new(56, 56)], &[8]),
                Modality::Video,
            )
            .unwrap();
        assert_eq!(replacements.len(), 1);
        assert_eq!(replacements[0].tokens, vec![151656; 8]);
        assert_eq!(
            spec.video_frame_sampling(),
            FrameSampling::SteppedGroups {
                temporal_patch_size: 2,
                max_frames: 768,
            }
        );
        // The processor config's temporal group does not reach the loader's rule: the loader
        // groups by its own default and the processor pads its frames to the config's group.
        let config = PreProcessorConfig {
            temporal_patch_size: Some(4),
            ..PreProcessorConfig::default()
        };
        assert_eq!(
            spec.video_frame_sampling_with(&config),
            FrameSampling::SteppedGroups {
                temporal_patch_size: 2,
                max_frames: 768,
            }
        );
        spec.vision_processor(
            metadata.config,
            &PreProcessorConfig::default(),
            Modality::Video,
        )
        .expect("the family's processor serves a clip");
        assert_eq!(
            spec.encoder_field_layouts_for(Modality::Video)
                .encoder_input,
            FieldLayout::flat("patches_per_video")
        );
        assert_eq!(
            spec.encoder_field_layouts_for(Modality::Image)
                .encoder_input,
            FieldLayout::flat("patches_per_image")
        );
        let video_layouts = spec.encoder_field_layouts_for(Modality::Video);
        for key in [
            "video_grid_thw",
            "patches_per_video",
            "video_second_per_grid",
        ] {
            assert!(video_layouts.model_specific.contains_key(key), "{key}");
        }
        assert!(spec
            .keep_on_cpu_keys()
            .contains(&"video_grid_thw".to_string()));
        assert!(matches!(
            spec.placeholder_token_for(&metadata, Modality::Audio),
            Err(ModelRegistryError::UnsupportedModality {
                modality: Modality::Audio,
                ..
            })
        ));
    }

    #[test]
    fn text_qwen_does_not_match_vl_in_parent_directory() {
        let tokenizer = TestTokenizer::new(&[]);
        let registry = ModelRegistry::new();
        for config in [json!({}), json!({"model_type": "qwen3"})] {
            let metadata = ModelMetadata {
                model_id: "/data/vllm/Qwen3-8B",
                tokenizer: &tokenizer,
                config: &config,
            };
            assert!(registry.lookup(&metadata).is_none());
        }
    }

    #[test]
    fn qwen_vl_matches_alias_via_model_type() {
        let tokenizer = TestTokenizer::new(&[("<|image_pad|>", 151655)]);
        let config = json!({
            "model_type": "qwen2_vl",
            "vision_start_token_id": 151652,
            "vision_token_id": 151654,
            "image_token_id": 151655
        });
        let metadata = ModelMetadata {
            model_id: "custom-model",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("should match qwen alias");
        assert_eq!(spec.name(), "qwen_vl");
    }

    #[test]
    fn exaone4_5_matches_via_model_type() {
        let tokenizer = TestTokenizer::new(&[("<|image_pad|>", 67), ("<|video_pad|>", 68)]);
        let config = json!({
            "model_type": "exaone4_5",
            "image_token_id": 67,
            "video_token_id": 68,
        });
        let metadata = ModelMetadata {
            model_id: "custom-model",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry
            .lookup(&metadata)
            .expect("should match an exaone4_5 config");
        assert_eq!(spec.name(), "qwen_vl");
        let limits = spec.modality_limits(&metadata).unwrap();
        assert!(limits.contains_key(&crate::types::Modality::Video));
    }
}
