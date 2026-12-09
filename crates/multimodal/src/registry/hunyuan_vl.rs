use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    registry::{ModelMetadata, ModelProcessorSpec, ModelRegistryError, RegistryResult},
    types::{EncoderFieldLayouts, FieldLayout, Modality, PromptReplacement, TokenId},
    vision::{
        processors::{
            hunyuan_vl::{IMAGE_GRID_THW, NUM_IMAGE_PATCHES},
            HunyuanVlProcessor,
        },
        PreProcessorConfig, VisionPreProcessor,
    },
};

/// The `hunyuan_vl` family. Its chat template writes an image as its start
/// and end markers around ONE image token, the token `image_token_id` names,
/// and that token expands to the count [`HunyuanVlProcessor`] gives the
/// image: a token for each merged patch, one more at the end of each merged
/// row, and two around them, all of them the image token. Images alone.
pub(super) struct HunyuanVlSpec;

impl HunyuanVlSpec {
    fn image_token_id(metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.config_token_id("image_token_id")
    }
}

impl ModelProcessorSpec for HunyuanVlSpec {
    fn name(&self) -> &'static str {
        "hunyuan_vl"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata
            .config_model_type()
            .is_some_and(|model_type| model_type == "hunyuan_vl")
    }

    /// The image token is the single token the reference processor expands,
    /// so a worker can expand it itself.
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
        let processor = HunyuanVlProcessor::from_config(preprocessor_config).map_err(|reason| {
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
    /// that count one row per image, under the keys the model reads: it
    /// slices the rows by `num_image_patches`, a name the shared grid table
    /// does not use.
    fn encoder_field_layouts_for(&self, _modality: Modality) -> EncoderFieldLayouts {
        EncoderFieldLayouts::new(
            FieldLayout::flat(NUM_IMAGE_PATCHES),
            HashMap::from([
                (IMAGE_GRID_THW.to_string(), FieldLayout::Batched),
                (NUM_IMAGE_PATCHES.to_string(), FieldLayout::Batched),
            ]),
        )
    }

    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec![IMAGE_GRID_THW.to_string(), NUM_IMAGE_PATCHES.to_string()]
    }
}

#[cfg(test)]
mod tests {
    use image::DynamicImage;
    use serde_json::json;

    use super::*;
    use crate::{
        encoder_inputs::ModelSpecificValue,
        registry::{test_helpers::*, ModelRegistry},
        types::ImageSize,
    };

    const IMAGE_TOKEN: u32 = 120120;

    fn config() -> Value {
        json!({
            "model_type": "hunyuan_vl",
            "image_token_id": IMAGE_TOKEN
        })
    }

    #[test]
    fn an_image_expands_its_token_to_the_count_of_its_merged_rows() {
        let tokenizer = TestTokenizer::new(&[("<image>", IMAGE_TOKEN)]);
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("the hunyuan_vl spec");
        assert_eq!(spec.name(), "hunyuan_vl");
        assert_eq!(spec.placeholder_token(&metadata).unwrap(), "<image>");
        // 512 / 16 = 32 patches a side, merged 2 x 2: 16 rows of 16 tokens
        // and one more each, and two around them.
        let processor = spec
            .vision_processor(&config, &PreProcessorConfig::default(), Modality::Image)
            .unwrap();
        assert_eq!(processor.calculate_num_tokens(512, 512).unwrap(), 274);
        let replacements = spec
            .prompt_replacements(
                &metadata,
                &test_preprocessed_with_tokens(&[ImageSize::new(512, 512)], &[274]),
            )
            .unwrap();
        assert_eq!(replacements[0].tokens, vec![IMAGE_TOKEN as TokenId; 274]);
    }

    #[test]
    fn the_pixel_rows_go_sliced_by_the_patch_count_the_model_reads() {
        assert_eq!(
            HunyuanVlSpec.encoder_field_layouts_for(Modality::Image),
            EncoderFieldLayouts::new(
                FieldLayout::flat("num_image_patches"),
                HashMap::from([
                    ("image_grid_thw".to_string(), FieldLayout::Batched),
                    ("num_image_patches".to_string(), FieldLayout::Batched),
                ]),
            )
        );
        let mut on_cpu = HunyuanVlSpec.keep_on_cpu_keys();
        on_cpu.sort();
        assert_eq!(on_cpu, ["image_grid_thw", "num_image_patches"]);
        // The processor sends those keys and no other, the count being each
        // image's grid product: 32 x 32 patches, then 38 x 62.
        let processor = HunyuanVlSpec
            .vision_processor(&config(), &PreProcessorConfig::default(), Modality::Image)
            .unwrap();
        let square = DynamicImage::new_rgb8(512, 512);
        let wide = DynamicImage::new_rgb8(1000, 600);
        let out = processor.preprocess(&[&square, &wide]).unwrap();
        let mut keys: Vec<&str> = out.model_specific.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, ["image_grid_thw", "num_image_patches"]);
        let Some(ModelSpecificValue::IntTensor { data, .. }) =
            out.model_specific.get("num_image_patches")
        else {
            panic!("the patch count is an integer tensor");
        };
        assert_eq!(*data, [32 * 32, 38 * 62]);
        assert_eq!(out.encoder_input.as_f32().shape()[0], 32 * 32 + 38 * 62);
    }

    #[test]
    fn video_and_audio_stay_unsupported() {
        let config = config();
        let preprocessor_config = PreProcessorConfig::default();
        for modality in [Modality::Video, Modality::Audio] {
            assert!(!HunyuanVlSpec.worker_expandable(modality));
            assert!(HunyuanVlSpec
                .vision_processor(&config, &preprocessor_config, modality)
                .is_err());
        }
    }

    #[test]
    fn the_image_count_is_unbounded() {
        let tokenizer = TestTokenizer::new(&[]);
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        assert_eq!(
            HunyuanVlSpec.modality_limits(&metadata).unwrap(),
            HashMap::from([(Modality::Image, usize::MAX)])
        );
    }
}
