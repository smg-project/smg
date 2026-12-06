use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    registry::{ModelMetadata, ModelProcessorSpec, ModelRegistryError, RegistryResult},
    types::{EncoderFieldLayouts, FieldLayout, Modality, PromptReplacement, TokenId},
    vision::{
        processors::{
            deepseek_ocr::{IMAGES_CROP, IMAGES_SPATIAL_CROP, PATCHES_PER_IMAGE},
            DeepseekOcrProcessor,
        },
        PreProcessorConfig, VisionPreProcessor,
    },
};

/// The architecture the serving engine keys the family by: its config names
/// a `model_type` it shares with a family whose images are processed
/// another way.
const ARCHITECTURE: &str = "DeepseekOCRForCausalLM";
/// The image anchor: one added token, which the config does not name.
const IMAGE_TOKEN: &str = "<image>";

/// The `deepseek_ocr` family, images alone. A prompt holds the anchor once
/// per image and the anchor expands to copies of itself, one per token of
/// the image ([`DeepseekOcrProcessor`]): its global view and, for an image
/// with a side past the tile size, its tiles.
pub(super) struct DeepseekOcrSpec;

impl ModelProcessorSpec for DeepseekOcrSpec {
    fn name(&self) -> &'static str {
        "deepseek_ocr"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata
            .config
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|architectures| {
                architectures
                    .iter()
                    .any(|architecture| architecture.as_str() == Some(ARCHITECTURE))
            })
    }

    /// The anchor is the single token the serving engine's prompt update
    /// targets, so a worker can expand it itself.
    fn worker_expandable(&self, modality: Modality) -> bool {
        matches!(modality, Modality::Image)
    }

    fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
        Ok(IMAGE_TOKEN.to_string())
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.token_id(IMAGE_TOKEN)
    }

    /// Images without a count of the spec's own: the engine's advertised
    /// limit or the deployment's image count bounds a request.
    fn modality_limits(
        &self,
        _metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([(Modality::Image, usize::MAX)]))
    }

    fn vision_processor(
        &self,
        _model_config: &Value,
        _preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        if modality != Modality::Image {
            return Err(ModelRegistryError::unsupported(self.name(), modality));
        }
        Ok(Box::new(DeepseekOcrProcessor))
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        Ok(PromptReplacement::repeated_per_item(
            Modality::Image,
            IMAGE_TOKEN,
            self.placeholder_token_id(metadata)?,
            &preprocessed.feature_token_counts,
        ))
    }

    /// A view an image; the tiles of all images split by each image's tile
    /// count, none for an untiled image.
    fn encoder_field_layouts_for(&self, _modality: Modality) -> EncoderFieldLayouts {
        EncoderFieldLayouts::new(
            FieldLayout::Batched,
            HashMap::from([
                (
                    IMAGES_CROP.to_string(),
                    FieldLayout::flat(PATCHES_PER_IMAGE),
                ),
                (IMAGES_SPATIAL_CROP.to_string(), FieldLayout::Batched),
                (PATCHES_PER_IMAGE.to_string(), FieldLayout::Batched),
            ]),
        )
    }

    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec![IMAGES_SPATIAL_CROP.to_string()]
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

    const ANCHOR: u32 = 128815;

    fn config_of(architecture: &str) -> Value {
        json!({"model_type": "deepseek_vl_v2", "architectures": [architecture]})
    }

    /// The family resolves by its architecture alone; a config of the same
    /// `model_type` with another architecture resolves to no spec.
    #[test]
    fn the_registry_resolves_the_family_by_its_architecture() {
        let tokenizer = TestTokenizer::new(&[(IMAGE_TOKEN, ANCHOR)]);
        let registry = ModelRegistry::new();
        let config = config_of(ARCHITECTURE);
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = registry.lookup(&metadata).expect("the deepseek_ocr spec");
        assert_eq!(spec.name(), "deepseek_ocr");
        let other = config_of("DeepseekVLV2ForCausalLM");
        let metadata = ModelMetadata {
            config: &other,
            ..metadata
        };
        assert!(registry.lookup(&metadata).is_none());
    }

    /// The anchor's id is the tokenizer's, and an image's anchor expands to
    /// one copy a token of the image.
    #[test]
    fn an_image_expands_the_anchor_once_per_token() {
        let tokenizer = TestTokenizer::new(&[(IMAGE_TOKEN, ANCHOR)]);
        let config = config_of(ARCHITECTURE);
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = DeepseekOcrSpec;
        assert_eq!(spec.placeholder_token(&metadata).unwrap(), IMAGE_TOKEN);
        assert_eq!(
            spec.placeholder_token_id(&metadata).unwrap(),
            ANCHOR as TokenId
        );
        let sizes = [ImageSize::new(640, 480), ImageSize::new(1280, 640)];
        let preprocessed = test_preprocessed_with_tokens(&sizes, &[273, 483]);
        let replacements = spec.prompt_replacements(&metadata, &preprocessed).unwrap();
        assert_eq!(replacements[0].tokens, vec![ANCHOR as TokenId; 273]);
        assert_eq!(replacements[1].tokens, vec![ANCHOR as TokenId; 483]);
        assert!(spec.worker_expandable(Modality::Image));
        assert!(!spec.worker_expandable(Modality::Video));
    }

    /// Images alone, with the tiles split per image and the grid kept on
    /// the CPU.
    #[test]
    fn images_alone_with_the_tiles_split_per_image() {
        let config = config_of(ARCHITECTURE);
        let preprocessor_config = PreProcessorConfig::default();
        let spec = DeepseekOcrSpec;
        assert!(matches!(
            spec.vision_processor(&config, &preprocessor_config, Modality::Video),
            Err(ModelRegistryError::UnsupportedModality { .. })
        ));
        let processor = spec
            .vision_processor(&config, &preprocessor_config, Modality::Image)
            .unwrap();
        assert_eq!(processor.calculate_num_tokens(1280, 640).unwrap(), 483);
        let layouts = spec.encoder_field_layouts_for(Modality::Image);
        assert_eq!(layouts.encoder_input, FieldLayout::Batched);
        assert_eq!(
            layouts.model_specific.get(IMAGES_CROP),
            Some(&FieldLayout::flat(PATCHES_PER_IMAGE))
        );
        assert_eq!(spec.keep_on_cpu_keys(), [IMAGES_SPATIAL_CROP]);
    }
}
