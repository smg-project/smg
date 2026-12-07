use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    registry::{
        layouts::grid_patch_layouts_for, ModelMetadata, ModelProcessorSpec, ModelRegistryError,
        RegistryResult,
    },
    types::{EncoderFieldLayouts, Modality, PromptReplacement, TokenId},
    vision::{PreProcessorConfig, Qwen2VLProcessor, VisionPreProcessor},
};

/// The `dots_ocr` family. Its processor config names the Qwen2-VL image
/// processor with sizes of its own (a temporal patch of one, its own pixel
/// bounds), which [`Qwen2VLProcessor`] reads from that config. Its chat
/// template writes an image as its own start and end markers around ONE
/// pad, the token `image_token_id` names, and the pad expands to one token
/// per merged patch. Its processor config holds no video section, so the
/// family serves images alone, whatever video id its config names.
pub(super) struct DotsOcrSpec;

impl DotsOcrSpec {
    fn pad_token_id(metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.config_token_id("image_token_id")
    }
}

impl ModelProcessorSpec for DotsOcrSpec {
    fn name(&self) -> &'static str {
        "dots_ocr"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata
            .config_model_type()
            .is_some_and(|model_type| model_type == "dots_ocr")
    }

    /// The pad is the single token the serving engine's prompt updates
    /// target, so a worker can expand it itself.
    fn worker_expandable(&self, modality: Modality) -> bool {
        matches!(modality, Modality::Image)
    }

    /// The pad's text is the vocabulary's own for the configured id: the
    /// family's pad is not the `<|image_pad|>` of the Qwen-VL templates,
    /// which this vocabulary also holds under another id.
    fn placeholder_token(&self, metadata: &ModelMetadata) -> RegistryResult<String> {
        let pad_token_id = Self::pad_token_id(metadata)?;
        metadata
            .tokenizer
            .id_to_token(pad_token_id as u32)
            .ok_or_else(|| ModelRegistryError::TokenNotFound {
                token: format!("image_token_id:{pad_token_id}"),
            })
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        Self::pad_token_id(metadata)
    }

    /// Images without a count of the spec's own, as the Qwen-VL specs
    /// declare them: the engine's advertised limit or the deployment's
    /// image count bounds a request.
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

    /// The template writes the image markers itself, so only the pad
    /// expands: to one pad token per merged patch of the image's grid.
    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        Ok(PromptReplacement::repeated_per_item(
            Modality::Image,
            &self.placeholder_token(metadata)?,
            Self::pad_token_id(metadata)?,
            &preprocessed.feature_token_counts,
        ))
    }

    fn encoder_field_layouts_for(&self, modality: Modality) -> EncoderFieldLayouts {
        grid_patch_layouts_for(modality)
    }

    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec!["image_grid_thw".to_string()]
    }

    /// The family's language model runs plain RoPE over token positions (its
    /// config sets no rope scaling and no M-RoPE section): the grid tensors
    /// feed only the vision tower.
    fn language_model_reads_grids(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{
        encoder_inputs::ModelSpecificValue,
        registry::{test_helpers::*, ModelRegistry},
        types::ImageSize,
    };

    const IMAGE_PAD: u32 = 151655;
    const FAMILY_PAD: u32 = 151665;

    fn config() -> Value {
        json!({
            "model_type": "dots_ocr",
            "image_token_id": FAMILY_PAD,
            "video_token_id": 151656
        })
    }

    /// The processor config the family ships: the Qwen2-VL image processor
    /// with a temporal patch of one and its own pixel bounds.
    fn preprocessor_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(
            r#"{
                "image_processor_type": "Qwen2VLImageProcessor",
                "min_pixels": 3136,
                "max_pixels": 11289600,
                "patch_size": 14,
                "temporal_patch_size": 1,
                "merge_size": 2,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711]
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn an_image_expands_the_family_pad_once_per_merged_patch() {
        let tokenizer =
            TestTokenizer::new(&[("<|image_pad|>", IMAGE_PAD), ("<|imgpad|>", FAMILY_PAD)]);
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("the dots_ocr spec");
        assert_eq!(spec.name(), "dots_ocr");
        assert_eq!(spec.placeholder_token(&metadata).unwrap(), "<|imgpad|>");
        assert_eq!(
            spec.placeholder_token_id(&metadata).unwrap(),
            FAMILY_PAD as TokenId
        );
        // 448 / 14 = 32 patches a side, merged 2 x 2: 256 pads.
        let replacements = spec
            .prompt_replacements(
                &metadata,
                &test_preprocessed_with_tokens(&[ImageSize::new(448, 448)], &[256]),
            )
            .unwrap();
        assert_eq!(replacements[0].tokens, vec![FAMILY_PAD as TokenId; 256]);
    }

    /// Under worker-side processing the engine's processor expands the
    /// image pad itself; the family serves no video and no audio.
    #[test]
    fn a_worker_expands_the_family_pad_itself() {
        assert!(DotsOcrSpec.worker_expandable(Modality::Image));
        assert!(!DotsOcrSpec.worker_expandable(Modality::Video));
        assert!(!DotsOcrSpec.worker_expandable(Modality::Audio));
    }

    /// The grids feed the vision tower alone: the language model's
    /// positions do not read them.
    #[test]
    fn the_language_model_reads_no_grids() {
        assert!(!DotsOcrSpec.language_model_reads_grids());
    }

    /// One temporal patch: a 448 x 448 image is 32 x 32 patches of
    /// 3 x 1 x 14 x 14 values (twice that under the Qwen2-VL default of two).
    #[test]
    fn the_image_processor_reads_the_family_sizes() {
        let processor = DotsOcrSpec
            .vision_processor(&config(), &preprocessor_config(), Modality::Image)
            .unwrap();
        assert_eq!(processor.calculate_num_tokens(448, 448).unwrap(), 256);
        assert_eq!(
            processor.image_input_elements(448, 448),
            Some(32 * 32 * 3 * 14 * 14)
        );

        let image = image::DynamicImage::ImageRgb8(image::RgbImage::new(448, 448));
        let output = processor.preprocess(&[&image]).unwrap();
        assert_eq!(output.encoder_input.shape(), &[32 * 32, 3 * 14 * 14]);
        assert_eq!(output.feature_token_counts, vec![256]);
        assert!(matches!(
            output.model_specific.get("image_grid_thw"),
            Some(ModelSpecificValue::IntTensor { data, .. }) if data == &[1, 32, 32]
        ));
    }

    #[test]
    fn video_stays_unsupported_though_the_config_names_a_video_id() {
        let tokenizer = TestTokenizer::new(&[]);
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let limits = DotsOcrSpec.modality_limits(&metadata).unwrap();
        assert_eq!(limits.keys().collect::<Vec<_>>(), [&Modality::Image]);
        assert!(matches!(
            DotsOcrSpec.vision_processor(&config, &preprocessor_config(), Modality::Video),
            Err(ModelRegistryError::UnsupportedModality { .. })
        ));
    }

    #[test]
    fn the_image_count_is_unbounded_and_the_grids_stay_on_the_cpu() {
        let tokenizer = TestTokenizer::new(&[]);
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        assert_eq!(
            DotsOcrSpec.modality_limits(&metadata).unwrap(),
            HashMap::from([(Modality::Image, usize::MAX)])
        );
        assert_eq!(DotsOcrSpec.keep_on_cpu_keys(), ["image_grid_thw"]);
    }
}
