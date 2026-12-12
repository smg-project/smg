use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    registry::{
        ModalityHooks, ModelMetadata, ModelProcessorSpec, ModelRegistryError, RegistryResult,
    },
    types::{EncoderFieldLayouts, FieldLayout, Modality, PromptReplacement, TokenId},
    vision::{
        processors::{
            lfm2_vl::{ImageLayout, Params, NUM_PATCHES, SPATIAL_SHAPES},
            Lfm2VlProcessor,
        },
        PreProcessorConfig, VisionPreProcessor,
    },
};

const IMAGE_START: &str = "<|image_start|>";
const IMAGE_END: &str = "<|image_end|>";
const THUMBNAIL: &str = "<|img_thumbnail|>";

/// The `lfm2_vl` family. Its chat template writes ONE image token, the one
/// `image_token_id` names, and the serving engine expands it in place: the
/// image's start marker, then for a split image each tile's row and column
/// marker and its tokens, row-major, and the thumbnail marker with the
/// thumbnail's tokens; an unsplit image's tokens alone; then the end marker.
/// The layout is the processor's own (its [`Params`]), read again from
/// the image's size as the engine does. Images alone.
pub(super) struct Lfm2VlSpec;

impl Lfm2VlSpec {
    fn pad_token_id(metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.config_token_id("image_token_id")
    }

    fn placeholder(metadata: &ModelMetadata) -> RegistryResult<String> {
        let pad_token_id = Self::pad_token_id(metadata)?;
        metadata
            .tokenizer
            .id_to_token(pad_token_id as u32)
            .ok_or_else(|| ModelRegistryError::TokenNotFound {
                token: format!("image_token_id:{pad_token_id}"),
            })
    }

    fn marker(metadata: &ModelMetadata, token: &str) -> RegistryResult<TokenId> {
        metadata
            .tokenizer
            .token_to_id(token)
            .and_then(|id| TokenId::try_from(id).ok())
            .ok_or_else(|| ModelRegistryError::TokenNotFound {
                token: token.to_string(),
            })
    }

    /// One image's expansion: its markers around its tokens.
    fn expansion(
        metadata: &ModelMetadata,
        params: &Params,
        layout: &ImageLayout,
        pad: TokenId,
    ) -> RegistryResult<Vec<TokenId>> {
        let mut tokens = vec![Self::marker(metadata, IMAGE_START)?];
        match layout.grid {
            Some((columns, rows)) if columns * rows > 1 => {
                for row in 1..=rows {
                    for column in 1..=columns {
                        let marker = format!("<|img_row_{row}_col_{column}|>");
                        tokens.push(Self::marker(metadata, &marker)?);
                        tokens.extend(std::iter::repeat_n(pad, params.tile_tokens()));
                    }
                }
                if layout.thumbnail {
                    tokens.push(Self::marker(metadata, THUMBNAIL)?);
                    tokens.extend(std::iter::repeat_n(pad, params.last_tile_tokens(layout)));
                }
            }
            _ => tokens.extend(std::iter::repeat_n(pad, params.last_tile_tokens(layout))),
        }
        tokens.push(Self::marker(metadata, IMAGE_END)?);
        Ok(tokens)
    }

    fn replacements(
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        config: &PreProcessorConfig,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        // The sizes alone: the normalization is the pixels' and was refused
        // or kept when the model loaded.
        let params = Params::from_config(config).map_err(|reason| {
            ModelRegistryError::InvalidPreprocessorConfig {
                spec: "lfm2_vl",
                modality: Modality::Image,
                reason,
            }
        })?;
        let placeholder = Self::placeholder(metadata)?;
        let pad = Self::pad_token_id(metadata)?;
        preprocessed
            .item_sizes
            .iter()
            .map(|&(width, height)| {
                let layout = params.layout(height as usize, width as usize);
                let tokens = Self::expansion(metadata, &params, &layout, pad)?;
                Ok(PromptReplacement::sequence(
                    Modality::Image,
                    &placeholder,
                    tokens,
                ))
            })
            .collect()
    }
}

impl ModelProcessorSpec for Lfm2VlSpec {
    fn name(&self) -> &'static str {
        "lfm2_vl"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata
            .config_model_type()
            .is_some_and(|model_type| model_type == "lfm2_vl")
    }

    fn hooks(&self, modality: Modality) -> Option<ModalityHooks> {
        (modality == Modality::Image).then_some(ModalityHooks {
            placeholder: Self::placeholder,
            placeholder_id: Self::pad_token_id,
            replacements: |metadata, preprocessed, _, config| {
                Self::replacements(metadata, preprocessed, config)
            },
            layouts: || {
                EncoderFieldLayouts::new(
                    FieldLayout::flat(NUM_PATCHES),
                    HashMap::from([
                        (SPATIAL_SHAPES.to_string(), FieldLayout::flat(NUM_PATCHES)),
                        (NUM_PATCHES.to_string(), FieldLayout::Batched),
                    ]),
                )
            },
            keep_on_cpu: &[SPATIAL_SHAPES, NUM_PATCHES],
            encoder_input_key: None,
            // The engine's prompt update targets the single image token the
            // template writes, so a worker expands it itself.
            worker_expandable: true,
        })
    }

    fn placeholder_token(&self, metadata: &ModelMetadata) -> RegistryResult<String> {
        Self::placeholder(metadata)
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        Self::pad_token_id(metadata)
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
        let processor = Lfm2VlProcessor::from_config(preprocessor_config).map_err(|reason| {
            ModelRegistryError::InvalidPreprocessorConfig {
                spec: self.name(),
                modality,
                reason,
            }
        })?;
        Ok(Box::new(processor))
    }

    /// The expansion under the family's default sizes; the media path reads
    /// the checkpoint's own through [`Self::hooks`].
    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        Self::replacements(metadata, preprocessed, &PreProcessorConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, RgbImage};
    use serde_json::json;

    use super::*;
    use crate::registry::{test_helpers::*, ModelRegistry};

    const IMAGE: u32 = 396;
    const START: u32 = 498;
    const END: u32 = 499;
    const THUMB: u32 = 497;

    fn config() -> Value {
        json!({ "model_type": "lfm2_vl", "image_token_id": IMAGE })
    }

    /// The id of the marker of the tile at `row` and `column`.
    fn tile(row: u32, column: u32) -> u32 {
        400 + 10 * row + column
    }

    /// The image token, the start, end and thumbnail markers, and the tile
    /// markers of a grid of up to 3 columns and 2 rows.
    fn tokenizer() -> TestTokenizer {
        let tiles: Vec<(String, u32)> = (1..=2)
            .flat_map(|row| {
                (1..=3).map(move |column| {
                    (format!("<|img_row_{row}_col_{column}|>"), tile(row, column))
                })
            })
            .collect();
        let mut pairs = vec![
            ("<image>", IMAGE),
            (IMAGE_START, START),
            (IMAGE_END, END),
            (THUMBNAIL, THUMB),
        ];
        pairs.extend(tiles.iter().map(|(token, id)| (token.as_str(), *id)));
        TestTokenizer::new(&pairs)
    }

    /// The expansion of one image of `width` by `height` pixels under the
    /// family's default sizes, and the pad count its processor reports.
    fn expand(width: u32, height: u32) -> (Vec<TokenId>, usize) {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let registry = ModelRegistry::new();
        let spec = registry.lookup(&metadata).expect("the lfm2_vl spec");
        assert_eq!(spec.name(), "lfm2_vl");
        assert_eq!(spec.placeholder_token(&metadata).unwrap(), "<image>");
        let processor = spec
            .vision_processor(&config, &PreProcessorConfig::default(), Modality::Image)
            .unwrap();
        let image = DynamicImage::ImageRgb8(RgbImage::new(width, height));
        let preprocessed = processor.preprocess(&[&image]).unwrap();
        let mut replacements = spec.prompt_replacements(&metadata, &preprocessed).unwrap();
        assert_eq!(replacements.len(), 1);
        (
            replacements.remove(0).tokens,
            preprocessed.feature_token_counts[0],
        )
    }

    /// A 1536 x 1024 image is too large for one tile: it takes the 3 x 2 grid
    /// of its aspect ratio, each tile's marker and 256 tokens row by row, then
    /// the thumbnail marker and the 13 x 19 tokens of its 416 x 608 thumbnail.
    #[test]
    fn a_split_image_expands_to_its_tiles_row_major_then_its_thumbnail() {
        let (tokens, pads) = expand(1536, 1024);
        let mut expected = vec![START as TokenId];
        for row in 1..=2 {
            for column in 1..=3 {
                expected.push(tile(row, column) as TokenId);
                expected.extend(std::iter::repeat_n(IMAGE as TokenId, 256));
            }
        }
        expected.push(THUMB as TokenId);
        expected.extend(std::iter::repeat_n(IMAGE as TokenId, 13 * 19));
        expected.push(END as TokenId);
        assert_eq!(tokens, expected);
        assert_eq!(pads, 6 * 256 + 13 * 19);
    }

    /// A 256 x 256 image fits unsplit: its 8 x 8 tokens between the start and
    /// end markers, with no tile or thumbnail marker.
    #[test]
    fn an_unsplit_image_expands_to_its_tokens_alone() {
        let (tokens, pads) = expand(256, 256);
        let mut expected = vec![START as TokenId];
        expected.extend(std::iter::repeat_n(IMAGE as TokenId, 64));
        expected.push(END as TokenId);
        assert_eq!(tokens, expected);
        assert_eq!(pads, 64);
    }

    /// The expansion of one image of `width` by `height` pixels under the
    /// sizes of `sizes`, as the media path reads a checkpoint's own.
    fn expand_under(sizes: Value, width: u32, height: u32) -> Vec<TokenId> {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let sizes: PreProcessorConfig = serde_json::from_value(sizes).unwrap();
        let processor = Lfm2VlProcessor::from_config(&sizes).unwrap();
        let image = DynamicImage::ImageRgb8(RgbImage::new(width, height));
        let preprocessed = processor.preprocess(&[&image]).unwrap();
        let mut replacements = Lfm2VlSpec
            .prompt_replacements_with_media(&metadata, &preprocessed, Modality::Image, &[], &sizes)
            .unwrap();
        assert_eq!(replacements.len(), 1);
        replacements.remove(0).tokens
    }

    /// Prompt expansion, which runs on every request, reads the config's
    /// sizes alone. Handed a config whose sizes are the defaults and whose
    /// std of zero the load refuses (a config no request meets), it expands
    /// to the tokens of the default config: it does not go through the
    /// processor's normalization checks. A config whose sizes are refused is
    /// still refused there. This catches expansion reaching the
    /// normalization's refusal, not every read of the table.
    #[test]
    fn prompt_expansion_reads_the_sizes_alone() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let image = DynamicImage::ImageRgb8(RgbImage::new(1536, 1024));
        let preprocessed = Lfm2VlProcessor::from_config(&PreProcessorConfig::default())
            .unwrap()
            .preprocess(&[&image])
            .unwrap();
        let expand = |sizes: Value| {
            let sizes: PreProcessorConfig = serde_json::from_value(sizes).unwrap();
            Lfm2VlSpec::replacements(&metadata, &preprocessed, &sizes)
        };
        let unusable_norm = json!({ "image_std": [0.5, 0.0, 0.5] });
        let read: PreProcessorConfig = serde_json::from_value(unusable_norm.clone()).unwrap();
        assert!(Lfm2VlProcessor::from_config(&read).is_err());
        let tokens = |replacements: Vec<PromptReplacement>| {
            replacements
                .into_iter()
                .map(|replacement| replacement.tokens)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            tokens(expand(unusable_norm).unwrap()),
            tokens(expand(json!({})).unwrap())
        );
        assert!(matches!(
            expand(json!({ "tile_size": 500 })),
            Err(ModelRegistryError::InvalidPreprocessorConfig { .. })
        ));
    }

    /// With the thumbnail turned off, a split image expands to its tiles alone.
    #[test]
    fn a_split_image_with_no_thumbnail_expands_to_its_tiles_alone() {
        let tokens = expand_under(json!({ "use_thumbnail": false }), 1536, 1024);
        let mut expected = vec![START as TokenId];
        for row in 1..=2 {
            for column in 1..=3 {
                expected.push(tile(row, column) as TokenId);
                expected.extend(std::iter::repeat_n(IMAGE as TokenId, 256));
            }
        }
        expected.push(END as TokenId);
        assert_eq!(tokens, expected);
    }

    /// An image whose closest grid is one tile is laid as that one tile: its
    /// 256 tokens between the start and end markers, with no tile marker.
    #[test]
    fn an_image_of_a_one_tile_grid_expands_to_its_tokens_alone() {
        let tokens = expand_under(json!({ "min_tiles": 1, "max_tiles": 2 }), 960, 800);
        let mut expected = vec![START as TokenId];
        expected.extend(std::iter::repeat_n(IMAGE as TokenId, 256));
        expected.push(END as TokenId);
        assert_eq!(tokens, expected);
    }

    /// A config that gives no usable normalization is refused when the model
    /// loads, as the registry's own error: a mean or std of other than three
    /// channels, and a mean and std whose table holds a value that is not
    /// finite (a std of zero, a std small enough that a value passes `f32`,
    /// a mean past `f32`).
    #[test]
    fn a_config_with_no_usable_normalization_is_refused_at_load() {
        let config = config();
        for (preprocessor, refusal) in [
            (
                json!({ "image_mean": [0.5, 0.5] }),
                "image_mean must give three",
            ),
            (json!({ "image_std": [0.5] }), "image_std must give three"),
            (
                json!({ "image_mean": [0.5, 0.5, 0.5, 0.5] }),
                "image_mean must give three",
            ),
            (json!({ "image_std": [0.5, 0.0, 0.5] }), "not finite"),
            (json!({ "image_std": [1e-40, 0.5, 0.5] }), "not finite"),
            (json!({ "image_mean": [0.5, 1e39, 0.5] }), "not finite"),
        ] {
            let read: PreProcessorConfig = serde_json::from_value(preprocessor.clone()).unwrap();
            assert!(
                matches!(
                    Lfm2VlSpec.vision_processor(&config, &read, Modality::Image),
                    Err(ModelRegistryError::InvalidPreprocessorConfig {
                        spec: "lfm2_vl",
                        modality: Modality::Image,
                        reason,
                    }) if reason.contains(refusal)
                ),
                "{preprocessor}"
            );
        }
        let usable = json!({ "image_mean": [0.25, 0.5, 0.75], "image_std": [0.1, 0.1, 0.1] });
        let usable: PreProcessorConfig = serde_json::from_value(usable).unwrap();
        assert!(Lfm2VlSpec
            .vision_processor(&config, &usable, Modality::Image)
            .is_ok());
    }

    /// The family serves images alone, and a worker expands the image token
    /// itself.
    #[test]
    fn video_stays_unsupported() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        let limits = Lfm2VlSpec.modality_limits(&metadata).unwrap();
        assert_eq!(limits, HashMap::from([(Modality::Image, usize::MAX)]));
        assert!(matches!(
            Lfm2VlSpec.vision_processor(&config, &PreProcessorConfig::default(), Modality::Video),
            Err(ModelRegistryError::UnsupportedModality { .. })
        ));
        assert!(Lfm2VlSpec.worker_expandable(Modality::Image));
        assert!(!Lfm2VlSpec.worker_expandable(Modality::Video));
    }
}
