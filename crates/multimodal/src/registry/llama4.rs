use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs},
    registry::{ModelMetadata, ModelProcessorSpec, ModelRegistryError, RegistryResult},
    types::{FieldLayout, Modality, PromptReplacement, TokenId},
    vision::{Llama4VisionProcessor, PreProcessorConfig, VisionPreProcessor},
};

pub(super) struct Llama4Spec;

impl Llama4Spec {
    fn vision_u32(config: &Value, field: &str) -> Option<u32> {
        config
            .get("vision_config")
            .and_then(|vision| vision.get(field))
            .and_then(Value::as_u64)
            .map(|value| value as u32)
    }

    fn patch_size(config: &Value) -> u32 {
        Self::vision_u32(config, "patch_size").unwrap_or(14)
    }

    fn tile_size(config: &Value) -> u32 {
        Self::vision_u32(config, "image_size")
            .filter(|v| *v > 0)
            .unwrap_or(336)
    }

    fn pixel_shuffle_ratio(config: &Value) -> f64 {
        config
            .get("vision_config")
            .and_then(|v| v.get("pixel_shuffle_ratio"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.5)
    }

    /// The embedding positions one tile takes in the prompt: the one rule for
    /// the expansion and for the feature count the processor reports.
    fn tokens_per_tile(config: &Value) -> usize {
        let tile = Self::tile_size(config) as usize;
        let patch = Self::patch_size(config) as usize;
        if patch == 0 {
            return 0;
        }
        let patches = (tile / patch).pow(2);
        // Pixel shuffle reduces spatial dims by ratio, so token count by ratio^2
        let ratio = Self::pixel_shuffle_ratio(config);
        let downsample = (1.0 / (ratio * ratio)).round().max(1.0) as usize;
        patches / downsample
    }

    /// Extract per-image `(h_tiles, w_tiles)` from the preprocessor's
    /// `aspect_ratios` tensor.  Falls back to deriving tile counts from
    /// the original image sizes when aspect_ratios are unavailable.
    fn extract_aspect_ratios(
        preprocessed: &PreprocessedEncoderInputs,
        tile_size: usize,
    ) -> Vec<(usize, usize)> {
        if let Some(ModelSpecificValue::IntTensor { data, shape }) =
            preprocessed.model_specific.get("aspect_ratios")
        {
            if shape.len() == 2 && shape[1] == 2 && data.len() == shape[0] * 2 {
                return data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| (chunk[0] as usize, chunk[1] as usize))
                    .collect();
            }
        }
        // Fallback: derive from original image sizes (height, width).
        preprocessed
            .item_sizes
            .iter()
            .map(|&(h, w)| {
                let h_tiles = (h as usize).div_ceil(tile_size);
                let w_tiles = (w as usize).div_ceil(tile_size);
                (h_tiles, w_tiles)
            })
            .collect()
    }
}

impl ModelProcessorSpec for Llama4Spec {
    fn name(&self) -> &'static str {
        "llama4"
    }

    /// `<|image|>` is vLLM's single-token target for Llama 4.
    fn worker_expandable(&self, modality: Modality) -> bool {
        matches!(modality, Modality::Image)
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        let id = metadata.model_id.to_ascii_lowercase();
        id.contains("llama-4")
            || id.contains("llama4")
            || metadata
                .config_model_type()
                .is_some_and(|mt| mt == "llama4")
    }

    fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
        Ok("<|image|>".to_string())
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        if let Some(value) = metadata.config_u32(&["image_token_index"]) {
            return Ok(value as TokenId);
        }
        metadata.token_id("<|image|>")
    }

    fn modality_limits(
        &self,
        _metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([(Modality::Image, 8)]))
    }

    fn vision_processor(
        &self,
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        match modality {
            Modality::Image => {
                let processor =
                    Llama4VisionProcessor::from_preprocessor_config(preprocessor_config)
                        .with_tokens_per_tile(Self::tokens_per_tile(model_config));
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
        let patch_token_id = self.placeholder_token_id(metadata)?;
        let placeholder = self.placeholder_token(metadata)?;
        let tokens_per_tile = Self::tokens_per_tile(metadata.config);
        let tile_size = Self::tile_size(metadata.config) as usize;

        // Structural token IDs matching HF _prompt_split_image format.
        let image_start_id = metadata.token_id("<|image_start|>")?;
        let image_end_id = metadata.token_id("<|image_end|>")?;
        let image_id = metadata.token_id("<|image|>")?;
        let tile_x_sep_id = metadata.token_id("<|tile_x_separator|>")?;
        let tile_y_sep_id = metadata.token_id("<|tile_y_separator|>")?;

        // Extract aspect_ratios from preprocessor output (computed by
        // get_best_fit, respecting max_patches cap).  This is the Llama 4
        // analog of vLLM's out_mm_kwargs["image"][i]["aspect_ratios"].data.
        let aspect_ratios = Self::extract_aspect_ratios(preprocessed, tile_size);

        Ok(aspect_ratios
            .iter()
            .map(|&(h_tiles, w_tiles)| {
                let num_tiles = h_tiles * w_tiles;

                let mut tokens = Vec::new();

                // <|image_start|>
                tokens.push(image_start_id);

                // Grid tiles with separators (only for multi-tile images)
                if num_tiles > 1 {
                    for _row in 0..h_tiles {
                        for col in 0..w_tiles {
                            tokens.extend(std::iter::repeat_n(patch_token_id, tokens_per_tile));
                            if col < w_tiles - 1 {
                                tokens.push(tile_x_sep_id);
                            }
                        }
                        tokens.push(tile_y_sep_id);
                    }
                }

                // Global/cover tile: <|image|> + <|patch|> * tokens_per_tile
                tokens.push(image_id);
                tokens.extend(std::iter::repeat_n(patch_token_id, tokens_per_tile));

                // <|image_end|>
                tokens.push(image_end_id);

                PromptReplacement::sequence(Modality::Image, &placeholder, tokens)
            })
            .collect())
    }

    fn field_layouts(&self) -> HashMap<String, FieldLayout> {
        // encoder_input is [total_tiles, C, H, W] — variable tiles per image.
        // aspect_ratios and patches_per_image are [num_images, ...].
        HashMap::from([
            (
                "pixel_values".to_string(),
                FieldLayout::flat("patches_per_image"),
            ),
            ("aspect_ratios".to_string(), FieldLayout::Batched),
            ("patches_per_image".to_string(), FieldLayout::Batched),
        ])
    }

    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec!["aspect_ratios".to_string(), "patches_per_image".to_string()]
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::{
        registry::{test_helpers::*, ModelMetadata, ModelRegistry},
        types::{ImageSize, Modality},
    };

    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new(&[
            ("<|image|>", 200090),
            ("<|image_start|>", 200088),
            ("<|image_end|>", 200089),
            ("<|patch|>", 200092),
            ("<|tile_x_separator|>", 200093),
            ("<|tile_y_separator|>", 200094),
        ])
    }

    fn config() -> serde_json::Value {
        json!({
            "model_type": "llama4",
            "image_token_index": 200092,
            "vision_config": {"image_size": 336, "patch_size": 14}
        })
    }

    #[test]
    fn llama4_single_tile_token_count() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("llama4 spec");
        assert_eq!(spec.name(), "llama4");
        assert_eq!(
            spec.keep_on_cpu_keys_for(Modality::Image),
            ["aspect_ratios", "patches_per_image"]
        );

        // Single tile (336x336): <|image_start|> <|image|> <|patch|>*144 <|image_end|>
        // = 1 + 1 + 144 + 1 = 147 tokens
        let pp = test_preprocessed_with_aspects(&[ImageSize::new(336, 336)], &[(1, 1)]);
        let replacements = spec.prompt_replacements(&metadata, &pp).unwrap();
        assert_eq!(replacements[0].tokens.len(), 147);
        assert_eq!(replacements[0].tokens[0], 200088); // <|image_start|>
        assert_eq!(replacements[0].tokens[1], 200090); // <|image|>
        assert_eq!(replacements[0].tokens[2], 200092); // <|patch|> (first)
        assert_eq!(replacements[0].tokens[145], 200092); // <|patch|> (last)
        assert_eq!(replacements[0].tokens[146], 200089); // <|image_end|>
    }

    #[test]
    fn llama4_multi_tile_adds_global() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = ModelMetadata {
            model_id: "Llama-4-Scout-Vision",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("llama4 spec");

        // 672x672 = 2x2 tiles + 1 global:
        //   <|image_start|>                                  = 1
        //   row0: <|patch|>*144 <|tile_x_sep|> <|patch|>*144 <|tile_y_sep|>  = 290
        //   row1: <|patch|>*144 <|tile_x_sep|> <|patch|>*144 <|tile_y_sep|>  = 290
        //   <|image|> <|patch|>*144                          = 145
        //   <|image_end|>                                    = 1
        //   Total = 1 + 290 + 290 + 145 + 1 = 727
        let pp = test_preprocessed_with_aspects(&[ImageSize::new(672, 672)], &[(2, 2)]);
        let replacements = spec.prompt_replacements(&metadata, &pp).unwrap();
        assert_eq!(replacements[0].tokens.len(), 727);
        // Verify structure: starts with image_start, ends with image_end
        assert_eq!(replacements[0].tokens[0], 200088); // <|image_start|>
        assert_eq!(*replacements[0].tokens.last().unwrap(), 200089); // <|image_end|>
                                                                     // The token before the last patch block is <|image|> (global tile marker)
                                                                     // Position: 1 + 290 + 290 = 581
        assert_eq!(replacements[0].tokens[581], 200090); // <|image|>
    }

    #[test]
    fn llama4_matches_alias_via_model_type() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = ModelMetadata {
            model_id: "custom-model",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("llama4 alias");
        assert_eq!(spec.name(), "llama4");
    }

    /// The feature count the processor reports for an image is the count of
    /// embedding positions the expansion writes for it, at every pixel
    /// shuffle ratio a model config sets: the encoder budget is held on the
    /// first and the engine places the second.
    #[test]
    fn the_processors_feature_count_is_the_embedding_positions_of_the_expansion() {
        let tokenizer = tokenizer();
        for (ratio, per_tile) in [(None, 144), (Some(0.25), 36), (Some(1.0), 576)] {
            let mut config = config();
            if let Some(ratio) = ratio {
                config["vision_config"]["pixel_shuffle_ratio"] = json!(ratio);
            }
            let metadata = ModelMetadata {
                model_id: "custom-model",
                tokenizer: &tokenizer,
                config: &config,
            };
            let registry = ModelRegistry::new();
            let spec = registry.lookup(&metadata).expect("llama4 spec");
            let preprocessor_config =
                crate::vision::PreProcessorConfig::from_value(json!({})).expect("config");
            let processor = spec
                .vision_processor(&config, &preprocessor_config, Modality::Image)
                .expect("the image processor");
            // One tile; two by two tiles and the global one; one by three
            // tiles and the global one.
            for ((width, height), tiles) in [((300, 200), 1), ((672, 672), 5), ((1008, 336), 4)] {
                let image = image::DynamicImage::new_rgb8(width, height);
                let preprocessed = processor.preprocess(&[&image]).expect("preprocess");
                let replacements = spec.prompt_replacements(&metadata, &preprocessed).unwrap();
                let positions = replacements[0]
                    .tokens
                    .iter()
                    .filter(|&&token| token == 200092)
                    .count();
                assert_eq!(positions, tiles * per_tile, "{width}x{height} at {ratio:?}");
                assert_eq!(preprocessed.feature_token_counts, [positions]);
                assert_eq!(
                    processor.calculate_num_tokens(width, height).unwrap(),
                    positions
                );
            }
        }
    }
}
