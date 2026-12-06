//! The `mistral3` family: the Pixtral tower behind a spatial merge. The
//! image is sized and counted by the merged patch (the tower's patch times
//! `spatial_merge_size`) and laid out in the Pixtral rows of the llava spec.

use std::collections::HashMap;

use serde_json::Value;

use super::llava::{pixtral_replacements, PIXTRAL_IMAGE_TOKEN, PIXTRAL_PATCH_SIZE};
use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    registry::{
        layouts::batched_with_image_sizes, ModelMetadata, ModelProcessorSpec, ModelRegistryError,
        RegistryResult,
    },
    types::{FieldLayout, Modality, PromptReplacement, TokenId},
    vision::{PixtralProcessor, PreProcessorConfig, VisionPreProcessor},
};

pub(super) struct Mistral3Spec;

/// Patches merged along each side into one token where `config.json` names
/// no `spatial_merge_size` (the family's default).
const DEFAULT_SPATIAL_MERGE: u32 = 2;

/// The `spatial_merge_size` of `config.json`.
fn spatial_merge(config: &Value) -> u32 {
    config
        .get("spatial_merge_size")
        .and_then(Value::as_u64)
        .and_then(|merge| u32::try_from(merge).ok())
        .unwrap_or(DEFAULT_SPATIAL_MERGE)
        .max(1)
}

impl ModelProcessorSpec for Mistral3Spec {
    fn name(&self) -> &'static str {
        "mistral3"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata
            .config_model_type()
            .is_some_and(|model_type| model_type == "mistral3")
    }

    /// `[IMG]` (the config's `image_token_index`) is the single token the
    /// serving engine's prompt update targets, so a worker can expand it.
    fn worker_expandable(&self, modality: Modality) -> bool {
        matches!(modality, Modality::Image)
    }

    fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
        Ok(PIXTRAL_IMAGE_TOKEN.to_string())
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        if let Some(value) = metadata.config_u32(&["image_token_index"]) {
            return Ok(value as TokenId);
        }
        metadata.token_id(PIXTRAL_IMAGE_TOKEN)
    }

    /// Images without a count of the spec's own: the engine states none, so
    /// the engine's advertised limit or the deployment's image count bounds
    /// a request.
    fn modality_limits(
        &self,
        _metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([(Modality::Image, usize::MAX)]))
    }

    /// The Pixtral processor (its `size` box and `patch_size` from the
    /// preprocessor config), sized and counted by the merged patch.
    fn vision_processor(
        &self,
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        match modality {
            Modality::Image => {
                let processor = PixtralProcessor::from_preprocessor_config(preprocessor_config)
                    .with_patch_merge(spatial_merge(model_config));
                processor.validate().map_err(|error| {
                    ModelRegistryError::InvalidPreprocessorConfig {
                        spec: self.name(),
                        modality,
                        reason: error.to_string(),
                    }
                })?;
                Ok(Box::new(processor))
            }
            _ => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let patch = metadata
            .config_u32(&["vision_config", "patch_size"])
            .unwrap_or(PIXTRAL_PATCH_SIZE);
        let merged = patch.saturating_mul(spatial_merge(metadata.config)) as usize;
        let token_id = self.placeholder_token_id(metadata)?;
        pixtral_replacements(
            metadata,
            preprocessed,
            merged,
            PIXTRAL_IMAGE_TOKEN,
            token_id,
        )
    }

    fn field_layouts(&self) -> HashMap<String, FieldLayout> {
        // pixel_values is [num_images, C, H, W] and image_sizes [num_images, 2],
        // as under the llava spec's Pixtral tower.
        batched_with_image_sizes()
    }
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, Rgb, RgbImage};
    use serde_json::json;

    use crate::{
        registry::{test_helpers::*, ModelMetadata, ModelRegistry},
        types::FieldLayout,
        vision::PreProcessorConfig,
        Modality,
    };

    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new(&[("[IMG]", 10), ("[IMG_BREAK]", 12), ("[IMG_END]", 13)])
    }

    /// A checkpoint of the family (`config.json`): 14-pixel patches merged
    /// two by two.
    fn config() -> serde_json::Value {
        json!({
            "model_type": "mistral3",
            "image_token_index": 10,
            "spatial_merge_size": 2,
            "vision_config": {"model_type": "pixtral", "patch_size": 14, "image_size": 1540}
        })
    }

    /// Its `preprocessor_config.json`.
    fn preprocessor_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(
            r#"{"image_processor_type":"PixtralImageProcessorFast","size":{"longest_edge":1540},
                "patch_size":{"height":14,"width":14},"resample":3,
                "image_mean":[0.48145466,0.4578275,0.40821073],
                "image_std":[0.26862954,0.26130258,0.27577711],
                "do_resize":true,"do_rescale":true,"rescale_factor":0.00392156862745098,
                "do_normalize":true,"do_convert_rgb":true}"#,
        )
        .unwrap()
    }

    #[test]
    fn the_registry_resolves_the_family_by_its_model_type() {
        let registry = ModelRegistry::new();
        let tokenizer = tokenizer();
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = registry.lookup(&metadata).expect("mistral3 spec");
        assert_eq!(spec.name(), "mistral3");
        let processor = spec
            .vision_processor(&config, &preprocessor_config(), Modality::Image)
            .unwrap();
        assert_eq!(processor.model_name(), "pixtral");
        assert_eq!(spec.placeholder_token(&metadata).unwrap(), "[IMG]");
        assert_eq!(spec.placeholder_token_id(&metadata).unwrap(), 10);
        assert!(spec.worker_expandable(Modality::Image));
        assert_eq!(
            spec.field_layouts().get("image_sizes"),
            Some(&FieldLayout::Batched)
        );
    }

    /// An image fits the longest edge, each side rounds up to whole 28-pixel
    /// merged patches, and the replacement is one `[IMG]` per merged patch,
    /// `[IMG_BREAK]` after every row and `[IMG_END]` after the last; a batch
    /// keeps each image's own grid.
    #[test]
    fn an_image_takes_the_grid_of_its_merged_patches() {
        let registry = ModelRegistry::new();
        let tokenizer = tokenizer();
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = registry.lookup(&metadata).expect("mistral3 spec");
        let processor = spec
            .vision_processor(&config, &preprocessor_config(), Modality::Image)
            .unwrap();
        let image = |width, height| {
            DynamicImage::ImageRgb8(RgbImage::from_pixel(width, height, Rgb([90, 120, 200])))
        };
        // (width, height) -> the resized (height, width), rows and columns.
        let cases = [
            (256, 256, (280, 280), 10, 10),
            (1024, 768, (784, 1036), 28, 37),
            (3080, 1540, (784, 1540), 28, 55),
        ];
        for (width, height, resized, rows, cols) in cases {
            let preprocessed = processor.preprocess(&[&image(width, height)]).unwrap();
            assert_eq!(
                preprocessed.encoder_input.shape(),
                &[1, 3, resized.0, resized.1],
                "{width}x{height}"
            );
            assert_eq!(preprocessed.feature_token_counts, vec![rows * cols]);
            let replacements = spec.prompt_replacements(&metadata, &preprocessed).unwrap();
            assert_eq!(replacements.len(), 1);
            let tokens = &replacements[0].tokens;
            assert_eq!(replacements[0].placeholder_token, "[IMG]");
            assert_eq!(tokens.len(), rows * (cols + 1), "{width}x{height}");
            assert!(tokens
                .chunks_exact(cols + 1)
                .enumerate()
                .all(|(row, chunk)| {
                    chunk[..cols].iter().all(|&t| t == 10)
                        && chunk[cols] == if row + 1 == rows { 13 } else { 12 }
                }));
        }

        let (small, wide) = (image(256, 256), image(1024, 768));
        let preprocessed = processor.preprocess(&[&small, &wide]).unwrap();
        assert_eq!(preprocessed.feature_token_counts, vec![100, 28 * 37]);
        let replacements = spec.prompt_replacements(&metadata, &preprocessed).unwrap();
        let lens: Vec<_> = replacements.iter().map(|r| r.tokens.len()).collect();
        assert_eq!(lens, vec![10 * 11, 28 * 38]);
    }
}
