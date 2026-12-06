use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    registry::{
        layouts::grid_patch_layouts_for, ModelMetadata, ModelProcessorSpec, ModelRegistryError,
        RegistryResult,
    },
    types::{EncoderFieldLayouts, Modality, PromptReplacement, TokenId},
    vision::{
        processors::paddleocr_vl::PaddleOcrVlProcessor, PreProcessorConfig, VisionPreProcessor,
    },
};

/// The `paddleocr_vl` family. Its chat template writes an image as its own
/// start and end markers around ONE image token, the token `image_token_id`
/// names, and that token expands to one token per merged patch of the grid
/// [`PaddleOcrVlProcessor`] gives the image. Images alone.
pub(super) struct PaddleOcrVlSpec;

impl PaddleOcrVlSpec {
    fn image_token_id(metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.config_token_id("image_token_id")
    }
}

impl ModelProcessorSpec for PaddleOcrVlSpec {
    fn name(&self) -> &'static str {
        "paddleocr_vl"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata
            .config_model_type()
            .is_some_and(|model_type| model_type == "paddleocr_vl")
    }

    /// The image token is the single token the reference expands, so a
    /// worker can expand it itself.
    fn worker_expandable(&self, modality: Modality) -> bool {
        matches!(modality, Modality::Image)
    }

    fn placeholder_token(&self, metadata: &ModelMetadata) -> RegistryResult<String> {
        let image_token_id = Self::image_token_id(metadata)?;
        metadata
            .tokenizer
            .id_to_token(image_token_id as u32)
            .ok_or_else(|| ModelRegistryError::TokenNotFound {
                token: format!("image_token_id:{image_token_id}"),
            })
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        Self::image_token_id(metadata)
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
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        if modality != Modality::Image {
            return Err(ModelRegistryError::unsupported(self.name(), modality));
        }
        let processor =
            PaddleOcrVlProcessor::from_config(preprocessor_config).map_err(|reason| {
                ModelRegistryError::InvalidPreprocessorConfig {
                    spec: self.name(),
                    modality,
                    reason,
                }
            })?;
        Ok(Box::new(processor))
    }

    /// The template writes the image markers itself, so only the image
    /// token expands, to the image's own count.
    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        Ok(PromptReplacement::repeated_per_item(
            Modality::Image,
            &self.placeholder_token(metadata)?,
            Self::image_token_id(metadata)?,
            &preprocessed.feature_token_counts,
        ))
    }

    /// The pixel rows lie flat over each image's patch count, the grid and
    /// that count one row per image.
    fn encoder_field_layouts_for(&self, modality: Modality) -> EncoderFieldLayouts {
        grid_patch_layouts_for(modality)
    }

    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec!["image_grid_thw".to_string()]
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{
        registry::{test_helpers::*, ModelRegistry},
        types::{FieldLayout, ImageSize},
    };

    const IMAGE_TOKEN: u32 = 100295;

    /// A config known by its `model_type` resolves to this spec, its image
    /// token expands to the count of merged patches of the image's grid, and
    /// the pixel rows go sliced by the patch count with the grid kept on the
    /// CPU.
    #[test]
    fn an_image_expands_its_token_to_one_token_a_merged_patch() {
        let tokenizer = TestTokenizer::new(&[("<|IMAGE_PLACEHOLDER|>", IMAGE_TOKEN)]);
        let config = json!({
            "model_type": "paddleocr_vl",
            "image_token_id": IMAGE_TOKEN
        });
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("the paddleocr_vl spec");
        assert_eq!(spec.name(), "paddleocr_vl");
        assert_eq!(
            spec.placeholder_token(&metadata).unwrap(),
            "<|IMAGE_PLACEHOLDER|>"
        );
        assert_eq!(
            spec.placeholder_token_id(&metadata).unwrap(),
            IMAGE_TOKEN as TokenId
        );
        assert!(spec.worker_expandable(Modality::Image));
        // 640 x 480 resizes to 644 x 476: 46 x 34 patches, merged 2 x 2.
        let processor = spec
            .vision_processor(&config, &PreProcessorConfig::default(), Modality::Image)
            .unwrap();
        assert_eq!(processor.calculate_num_tokens(640, 480).unwrap(), 391);
        assert!(spec
            .vision_processor(&config, &PreProcessorConfig::default(), Modality::Video)
            .is_err());
        let replacements = spec
            .prompt_replacements(
                &metadata,
                &test_preprocessed_with_tokens(&[ImageSize::new(640, 480)], &[391]),
            )
            .unwrap();
        assert_eq!(replacements[0].tokens, vec![IMAGE_TOKEN as TokenId; 391]);
        assert_eq!(
            spec.modality_limits(&metadata).unwrap(),
            HashMap::from([(Modality::Image, usize::MAX)])
        );
        // No image count of the spec's own; a deployment's limit holds.
        spec.validate_media_request(&metadata, &[(Modality::Image, 1_000)])
            .unwrap();
        let capped = HashMap::from([(Modality::Image, 2)]);
        assert_eq!(
            spec.validate_media_request_with_limits(&metadata, &[(Modality::Image, 3)], &capped),
            Err(ModelRegistryError::ModalityLimitExceeded {
                spec: "paddleocr_vl",
                modality: Modality::Image,
                limit: 2,
                requested: 3,
            })
        );
        assert_eq!(
            spec.encoder_field_layouts_for(Modality::Image),
            EncoderFieldLayouts::new(
                FieldLayout::flat("patches_per_image"),
                HashMap::from([
                    ("image_grid_thw".to_string(), FieldLayout::Batched),
                    ("patches_per_image".to_string(), FieldLayout::Batched),
                ]),
            )
        );
        assert_eq!(spec.keep_on_cpu_keys(), ["image_grid_thw"]);
        assert!(spec.language_model_reads_grids());
    }
}
