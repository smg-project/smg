use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    registry::{
        layouts::grid_thws_patch_fields, ModelMetadata, ModelProcessorSpec, ModelRegistryError,
        RegistryResult,
    },
    types::{FieldLayout, Modality, PromptReplacement, TokenId},
    vision::{processors::KimiK25Processor, PreProcessorConfig, VisionPreProcessor},
};

/// The pad token the expansion repeats once per image feature, which Kimi K3
/// (`super::kimi_k3`) shares; `media_placeholder_token_id` in the config names
/// its id.
pub(super) const MEDIA_PAD_TOKEN: &str = "<|media_pad|>";

pub(super) struct KimiK25VisionSpec;

impl KimiK25VisionSpec {
    /// The repeated pad token (`<|media_pad|>`) — `media_placeholder_token_id` in config.
    fn pad_token_id(metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.config_token_id("media_placeholder_token_id")
    }
}

impl ModelProcessorSpec for KimiK25VisionSpec {
    fn name(&self) -> &'static str {
        "kimi_k25"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        // K2.5 only — K3 shares the `<|media_pad|>` fill token and the
        // patchification layout, but neither the prompt shape nor the pixel
        // pipeline. See `registry::kimi_k3` and `vision::processors::kimi_k3`.
        let id = metadata.model_id.to_ascii_lowercase();
        id.contains("kimi") && id.contains("k2")
            || metadata
                .config_model_type()
                .is_some_and(|mt| mt == "kimi_k25")
    }

    fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
        Ok(MEDIA_PAD_TOKEN.to_string())
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        Self::pad_token_id(metadata)
    }

    /// The family has no per-request image count of its own, as Kimi K3
    /// (`super::kimi_k3`): its reference serving stack sets none, the context
    /// length bounds it. Images stay declared without a bound of the spec's,
    /// so a request is held to the deployment's limit where set
    /// (`--mm-per-request-image-limit` / `SMG_IMAGE_MAX_COUNT`), never above
    /// the limit the engine advertises, and to no count with neither.
    fn modality_limits(
        &self,
        _metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([(Modality::Image, usize::MAX)]))
    }

    fn vision_processor(
        &self,
        _model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        match modality {
            Modality::Image => Ok(Box::new(KimiK25Processor::from_preprocessor_config(
                preprocessor_config,
            ))),
            _ => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let pad_token_id = Self::pad_token_id(metadata)?;
        let placeholder_token = self.placeholder_token(metadata)?;
        Ok(PromptReplacement::repeated_per_item(
            Modality::Image,
            &placeholder_token,
            pad_token_id,
            &preprocessed.feature_token_counts,
        ))
    }

    fn field_layouts(&self) -> HashMap<String, FieldLayout> {
        // Kimi-K2.5 uses NaViT-style patchification:
        // encoder_input is [total_patches, patch_features], split by patches_per_image.
        // grid_thws is [num_images, 3] with (temporal, height, width) grid dimensions.
        grid_thws_patch_fields()
    }

    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec!["grid_thws".to_string()]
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
    fn kimi_k25_matches_model_id() {
        let tokenizer = TestTokenizer::new(&[("<|media_pad|>", 163605)]);
        let config = json!({
            "model_type": "kimi_k25",
            "media_placeholder_token_id": 163605
        });
        let metadata = ModelMetadata {
            model_id: "moonshotai/Kimi-K2.5",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("kimi_k25 spec");
        assert_eq!(spec.name(), "kimi_k25");
    }

    #[test]
    fn kimi_k3_does_not_use_the_k25_spec() {
        // K3's prompt carries per-image dimensions that this spec cannot emit,
        // so it must route to `kimi_k3` by model_id and by model_type alike.
        let tokenizer = TestTokenizer::new(&[("<|media_pad|>", 163605)]);
        let config = json!({
            "model_type": "kimi_k3",
            "media_placeholder_token_id": 163605
        });
        let registry = ModelRegistry::new();

        for model_id in ["moonshotai/Kimi-K3", "internal/checkpoint-final"] {
            let metadata = ModelMetadata {
                model_id,
                tokenizer: &tokenizer,
                config: &config,
            };
            let spec = registry.lookup(&metadata).expect("kimi_k3 spec");
            assert_eq!(spec.name(), "kimi_k3", "model_id {model_id}");
        }
    }

    #[test]
    fn kimi_k25_prompt_replacements() {
        let tokenizer = TestTokenizer::new(&[("<|media_pad|>", 163605)]);
        let config = json!({
            "model_type": "kimi_k25",
            "media_placeholder_token_id": 163605
        });
        let metadata = ModelMetadata {
            model_id: "moonshotai/Kimi-K2.5",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("kimi_k25 spec");

        let replacements = spec
            .prompt_replacements(
                &metadata,
                &test_preprocessed_with_tokens(&[ImageSize::new(448, 448)], &[256]),
            )
            .unwrap();

        // 256 pad tokens (no start/end wrapper — SGLang handles that in the chat template)
        assert_eq!(replacements[0].tokens.len(), 256);
        assert!(replacements[0].tokens.iter().all(|&t| t == 163605));
    }

    #[test]
    fn kimi_k25_prompt_replacements_multiple_images() {
        let tokenizer = TestTokenizer::new(&[("<|media_pad|>", 163605)]);
        let config = json!({
            "model_type": "kimi_k25",
            "media_placeholder_token_id": 163605
        });
        let metadata = ModelMetadata {
            model_id: "moonshotai/Kimi-K2.5",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("kimi_k25 spec");

        let replacements = spec
            .prompt_replacements(
                &metadata,
                &test_preprocessed_with_tokens(
                    &[ImageSize::new(448, 448), ImageSize::new(224, 224)],
                    &[256, 64],
                ),
            )
            .unwrap();

        assert_eq!(replacements.len(), 2);
        assert_eq!(replacements[0].tokens.len(), 256);
        assert_eq!(replacements[1].tokens.len(), 64);
        assert!(replacements[1].tokens.iter().all(|&t| t == 163605));
    }

    #[test]
    fn kimi_k25_matches_kimi_k2_variant() {
        let tokenizer = TestTokenizer::new(&[("<|media_pad|>", 163605)]);
        let config = json!({
            "model_type": "kimi_k25",
            "media_placeholder_token_id": 163605
        });
        let metadata = ModelMetadata {
            model_id: "moonshotai/Kimi-K2-VL",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata);
        assert!(spec.is_some(), "Should match Kimi-K2 variants");
    }

    #[test]
    fn kimi_k25_does_not_match_kimi_k1() {
        let tokenizer = TestTokenizer::new(&[("<|media_pad|>", 163605)]);
        let config = json!({
            "model_type": "kimi_k1",
            "media_placeholder_token_id": 163605
        });
        let metadata = ModelMetadata {
            model_id: "moonshotai/Kimi-K1-VL",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata);
        assert!(spec.is_none(), "Should not match Kimi-K1");
    }

    /// The family bounds its images by context, not by count: an eleventh
    /// image passes the media check of the spec (the ten it declared refused
    /// it as "the model spec"), while a deployment's own cap still binds.
    #[test]
    fn kimi_k25_declares_images_without_a_count_of_its_own() {
        use std::collections::HashMap;

        use crate::{
            registry::{ModelProcessorSpec, ModelRegistryError},
            types::Modality,
        };

        let tokenizer = TestTokenizer::new(&[("<|media_pad|>", 163605)]);
        let config = json!({
            "model_type": "kimi_k25",
            "media_placeholder_token_id": 163605
        });
        let metadata = ModelMetadata {
            model_id: "moonshotai/Kimi-K2.5",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = super::KimiK25VisionSpec;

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
                spec: "kimi_k25",
                modality: Modality::Image,
                limit: 10,
                requested: 11,
            })
        );
    }
}
