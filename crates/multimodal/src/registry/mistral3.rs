//! The `mistral3` family: the Pixtral tower behind a spatial merge. The
//! image is sized and counted by the merged patch (the tower's patch times
//! `spatial_merge_size`) and laid out in the Pixtral rows of the llava spec.

use std::{collections::HashMap, path::Path};

use serde::Deserialize;
use serde_json::Value;

use super::llava::{pixtral_replacements, PIXTRAL_IMAGE_TOKEN, PIXTRAL_PATCH_SIZE};
use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    registry::{
        layouts::batched_with_image_sizes, ModelMetadata, ModelProcessorSpec, ModelRegistryError,
        RegistryResult,
    },
    types::{FieldLayout, Modality, PromptReplacement, TokenId},
    vision::{
        preprocessor_config::PatchSize,
        processors::pixtral::{
            DEFAULT_IMAGE_MEAN, DEFAULT_IMAGE_STD, MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE,
        },
        PixtralProcessor, PreProcessorConfig, TransformError, VisionPreProcessor,
    },
};

pub(super) struct Mistral3Spec;

/// Patches merged along each side into one token where `config.json` names
/// no `spatial_merge_size` (the family's default).
const DEFAULT_SPATIAL_MERGE: u32 = 2;

/// Patches merged along each side when `tekken.json`'s `image` block omits
/// `spatial_merge_size`, matching `mistral_common.tokens.tokenizers.image.ImageConfig`.
const DEFAULT_TEKKEN_SPATIAL_MERGE: u32 = 1;

fn default_tekken_spatial_merge() -> u32 {
    DEFAULT_TEKKEN_SPATIAL_MERGE
}

#[derive(Debug, Deserialize)]
struct TekkenImageConfig {
    image_patch_size: u32,
    max_image_size: u32,
    #[serde(default = "default_tekken_spatial_merge")]
    spatial_merge_size: u32,
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialToken {
    rank: u32,
    token_str: String,
}

#[derive(Debug, Deserialize, Default)]
struct TekkenConfigSection {
    #[serde(default)]
    version: Option<String>,
}

/// Narrow projection of `tekken.json`: serde skips the 260k-entry `vocab`
/// array without allocating a JSON DOM for it. Parses `image` and the legacy
/// `multimodal` block separately to match `mistral_common` 2.0.0rc1
/// (`Tekkenizer.from_file`) precedence for tokenizers up to v11.
#[derive(Debug, Deserialize)]
struct TekkenMediaFile {
    #[serde(default)]
    config: TekkenConfigSection,
    #[serde(default)]
    image: Option<TekkenImageConfig>,
    #[serde(default)]
    multimodal: Option<TekkenImageConfig>,
    #[serde(default)]
    special_tokens: Option<Vec<TekkenSpecialToken>>,
}

/// Parse the leading numeric version from a Tekken version tag (e.g. `"v7"`,
/// `"v7-tekken"`, `"v11"`, `"v15"`).
fn tekken_version_number(version: &str) -> Option<u32> {
    let rest = version.strip_prefix('v')?;
    let digits = rest.split(|ch: char| !ch.is_ascii_digit()).next()?;
    digits.parse().ok()
}

/// Whether `version` accepts the deprecated `multimodal` image block
/// (`mistral_common` 2.0.0rc1 accepts it for tokenizers up to v11; omitted
/// version stays permissive for minimal fragments).
fn allows_legacy_multimodal_key(version: Option<&str>) -> bool {
    match version {
        None => true,
        Some(version) => tekken_version_number(version).is_some_and(|number| number <= 11),
    }
}

/// Derive a Mistral3/Pixtral `(model_config, preprocessor_config)` pair from
/// the contents of a Mistral `tekken.json` file when `config.json` is absent.
///
/// Returns `Ok(None)` when `tekken.json` has no `image` (or legacy `multimodal`
/// for tokenizers up to v11) block (a text-only Tekken checkpoint). Returns an
/// error when the JSON is malformed, a v12+ file uses the deprecated
/// `multimodal` key, any field of the image block is zero, the merged patch
/// (`image_patch_size * spatial_merge_size`) overflows or exceeds
/// `max_image_size`, or the patch-rounded `max_image_size` overflows `u32`.
pub fn mistral3_config_from_tekken_json(
    json: &str,
) -> anyhow::Result<Option<(Value, PreProcessorConfig)>> {
    mistral3_config_from_tekken_bytes(json.as_bytes())
}

fn mistral3_config_from_tekken_bytes(
    bytes: &[u8],
) -> anyhow::Result<Option<(Value, PreProcessorConfig)>> {
    let parsed: TekkenMediaFile = serde_json::from_slice(bytes)?;
    let image = if allows_legacy_multimodal_key(parsed.config.version.as_deref()) {
        // `mistral_common` 2.0.0rc1 takes the legacy `multimodal` block for
        // versions <= v11 even when `image` is also present (e.g. `"image": null`).
        parsed.multimodal.or(parsed.image)
    } else {
        if parsed.multimodal.is_some() {
            anyhow::bail!(
                "tekken.json version {:?} does not accept deprecated 'multimodal' key; use 'image'",
                parsed.config.version
            );
        }
        parsed.image
    };
    let Some(image) = image else {
        return Ok(None);
    };
    if image.image_patch_size == 0 {
        anyhow::bail!("tekken.json image.image_patch_size must be positive");
    }
    if image.max_image_size == 0 {
        anyhow::bail!("tekken.json image.max_image_size must be positive");
    }
    if image.spatial_merge_size == 0 {
        anyhow::bail!("tekken.json image.spatial_merge_size must be positive");
    }
    let merged = match image.image_patch_size.checked_mul(image.spatial_merge_size) {
        Some(merged) if merged <= image.max_image_size => merged,
        _ => anyhow::bail!(
            "tekken.json image.image_patch_size ({}) * spatial_merge_size ({}) does not fit max_image_size ({})",
            image.image_patch_size,
            image.spatial_merge_size,
            image.max_image_size
        ),
    };
    let max_tokens = (image.max_image_size - 1) / merged + 1;
    if max_tokens.checked_mul(merged).is_none() {
        anyhow::bail!(
            "tekken.json rounded max_image_size ({}) for merged patch ({merged}) overflows u32",
            image.max_image_size
        );
    }

    let mut config = serde_json::json!({
        "model_type": "mistral3",
        "spatial_merge_size": image.spatial_merge_size,
        "vision_config": {
            "model_type": "pixtral",
            "patch_size": image.image_patch_size,
            "image_size": image.max_image_size,
        },
    });
    if let Some(image_token_id) = parsed.special_tokens.as_deref().and_then(|tokens| {
        tokens
            .iter()
            .find(|token| token.token_str == PIXTRAL_IMAGE_TOKEN)
            .map(|token| token.rank)
    }) {
        config["image_token_index"] = serde_json::json!(image_token_id);
    }

    let preprocessor_config = PreProcessorConfig {
        image_processor_type: Some(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE.to_string()),
        do_convert_rgb: Some(true),
        do_normalize: Some(true),
        do_rescale: Some(true),
        do_resize: Some(true),
        rescale_factor: Some(1.0 / 255.0),
        image_mean: Some(DEFAULT_IMAGE_MEAN.to_vec()),
        image_std: Some(DEFAULT_IMAGE_STD.to_vec()),
        size: Some(HashMap::from([(
            "longest_edge".to_string(),
            image.max_image_size,
        )])),
        patch_size: Some(PatchSize {
            height: Some(image.image_patch_size),
            width: Some(image.image_patch_size),
        }),
        ..Default::default()
    };

    Ok(Some((config, preprocessor_config)))
}

/// Read `tekken_path` and derive a Mistral3/Pixtral `(model_config,
/// preprocessor_config)` pair from its `image` block.
pub fn mistral3_config_from_tekken_file(
    tekken_path: &Path,
) -> anyhow::Result<Option<(Value, PreProcessorConfig)>> {
    let bytes = std::fs::read(tekken_path)?;
    mistral3_config_from_tekken_bytes(&bytes)
}

/// An architecture whose config also reads `mistral3` but which the serving
/// engine prepares by a flat form of its own: the image token alone for every
/// merged patch, no break or end token, the box from its vision config.
const FLAT_FORM_ARCHITECTURE: &str = "LightOnOCRForConditionalGeneration";

/// The `spatial_merge_size` of `config.json`. A value that is present but
/// is no positive `u32` is refused rather than replaced: a stand-in merge
/// would size and count every image by a grid the tower does not merge.
fn spatial_merge(config: &Value) -> RegistryResult<u32> {
    let Some(value) = config.get("spatial_merge_size") else {
        return Ok(DEFAULT_SPATIAL_MERGE);
    };
    value
        .as_u64()
        .and_then(|merge| u32::try_from(merge).ok())
        .filter(|&merge| merge > 0)
        .ok_or_else(|| ModelRegistryError::InvalidConfigField {
            field: "spatial_merge_size".to_string(),
            reason: format!(
                "expected a positive integer of at most {}, found {value}",
                u32::MAX
            ),
        })
}

impl ModelProcessorSpec for Mistral3Spec {
    fn name(&self) -> &'static str {
        "mistral3"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        let flat_form = metadata
            .config
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|items| {
                items
                    .iter()
                    .any(|item| item.as_str() == Some(FLAT_FORM_ARCHITECTURE))
            });
        !flat_form
            && metadata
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
                let invalid =
                    |error: TransformError| ModelRegistryError::InvalidPreprocessorConfig {
                        spec: self.name(),
                        modality,
                        reason: error.to_string(),
                    };
                let processor = PixtralProcessor::from_preprocessor_config(preprocessor_config)
                    .with_patch_merge(spatial_merge(model_config)?)
                    .map_err(invalid)?;
                processor.validate().map_err(invalid)?;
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
        let merge = spatial_merge(metadata.config)?;
        let overflow = || ModelRegistryError::InvalidConfigField {
            field: "spatial_merge_size".to_string(),
            reason: format!("{patch}-pixel patches merged {merge} to a side overflow u32"),
        };
        let merged = patch.checked_mul(merge).ok_or_else(overflow)? as usize;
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
    use image::{DynamicImage, Rgb, RgbImage, RgbaImage};
    use serde_json::json;
    use sha2::{Digest, Sha256};

    use super::{
        mistral3_config_from_tekken_json, Mistral3Spec, FLAT_FORM_ARCHITECTURE,
        MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE,
    };
    use crate::{
        encoder_inputs::{EncoderDtype, EncoderInput, ModelSpecificValue},
        registry::{
            test_helpers::*, ModelMetadata, ModelProcessorSpec, ModelRegistry, ModelRegistryError,
        },
        test_support::{hex, lcg_bytes, lcg_rgb_image},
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

    /// A config of the model type whose architecture is the flat form takes
    /// no spec of this family: its images keep the reading they get without
    /// one (prepared by the worker under `--mm-processing worker`).
    #[test]
    fn the_flat_form_architecture_takes_no_spec_of_the_family() {
        let registry = ModelRegistry::new();
        let tokenizer = TestTokenizer::new(&[("<|image_pad|>", 151_655)]);
        let config = json!({
            "architectures": [FLAT_FORM_ARCHITECTURE],
            "model_type": "mistral3",
            "image_token_id": 151_655,
            "spatial_merge_size": 2,
            "vision_config": {"model_type": "pixtral", "patch_size": 14, "image_size": 1540}
        });
        let metadata = ModelMetadata {
            model_id: "/models/checkpoint",
            tokenizer: &tokenizer,
            config: &config,
        };
        assert!(registry.lookup(&metadata).is_none());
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

    /// A `spatial_merge_size` that is present but no positive `u32` is
    /// refused, and so is one that merges the 14-pixel patch past a side of
    /// the 1540-pixel box, rather than a processor built with a stand-in
    /// merge or a merged patch no image fits.
    #[test]
    fn a_malformed_spatial_merge_size_is_refused() {
        for (merge, refused_by_the_processor) in [
            (json!(0), false),
            (json!(-2), false),
            (json!(2.5), false),
            (json!("2"), false),
            (json!(null), false),
            (json!(u64::from(u32::MAX) + 1), false),
            (json!(111), true),
            (json!(u32::MAX), true),
        ] {
            let mut config = config();
            config["spatial_merge_size"] = merge.clone();
            let result =
                Mistral3Spec.vision_processor(&config, &preprocessor_config(), Modality::Image);
            let refused = if refused_by_the_processor {
                matches!(
                    result,
                    Err(ModelRegistryError::InvalidPreprocessorConfig { .. })
                )
            } else {
                matches!(
                    result,
                    Err(ModelRegistryError::InvalidConfigField { ref field, .. })
                        if field == "spatial_merge_size"
                )
            };
            assert!(refused, "spatial_merge_size {merge} must be refused");
        }
    }

    fn nemochonk_tekken_json() -> &'static str {
        r#"{
            "config": {"version": "v15", "default_vocab_size": 262144, "default_num_special_tokens": 1000},
            "vocab": [],
            "special_tokens": [
                {"rank": 10, "token_str": "[IMG]", "is_control": true},
                {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true},
                {"rank": 13, "token_str": "[IMG_END]", "is_control": true}
            ],
            "image": {
                "image_patch_size": 14,
                "max_image_size": 1540,
                "spatial_merge_size": 2
            }
        }"#
    }

    /// Deriving a Mistral3/Pixtral media config from `tekken.json` reads the
    /// `image` block and `[IMG]` special token id, defaults `spatial_merge_size`
    /// to `1` when omitted (matching `mistral_common.ImageConfig`), returns
    /// `Ok(None)` for a text-only file, and rejects zero dimensions.
    #[test]
    fn tekken_json_derives_the_mistral3_media_config_and_rejects_zero_fields() {
        let (config, preprocessor) = mistral3_config_from_tekken_json(nemochonk_tekken_json())
            .expect("valid tekken.json")
            .expect("tekken.json with image block yields a config");
        assert_eq!(config["model_type"], "mistral3");
        assert_eq!(config["spatial_merge_size"], 2);
        assert_eq!(config["image_token_index"], 10);
        assert_eq!(config["vision_config"]["patch_size"], 14);
        assert_eq!(config["vision_config"]["image_size"], 1540);
        assert_eq!(
            preprocessor.image_processor_type.as_deref(),
            Some(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE)
        );
        assert_eq!(
            preprocessor
                .size
                .as_ref()
                .and_then(|s| s.get("longest_edge"))
                .copied(),
            Some(1540)
        );
        assert_eq!(preprocessor.get_patch_size(0), 14);

        // Omitting `spatial_merge_size` defaults to 1 (Pixtral 12B layout), not 2.
        let (no_merge_cfg, _) = mistral3_config_from_tekken_json(
            r#"{"image": {"image_patch_size": 16, "max_image_size": 1024}}"#,
        )
        .expect("valid tekken.json without spatial_merge_size")
        .expect("image block present");
        assert_eq!(no_merge_cfg["spatial_merge_size"], 1);
        assert!(no_merge_cfg.get("image_token_index").is_none());

        // Legacy v11 file with `"image": null` and a valid `"multimodal"` block
        // selects the legacy block (no duplicate-field error).
        let (legacy_cfg, legacy_pp) = mistral3_config_from_tekken_json(
            r#"{
                "config": {"version": "v11"},
                "special_tokens": [{"rank": 10, "token_str": "[IMG]", "is_control": true}],
                "image": null,
                "multimodal": {"image_patch_size": 16, "max_image_size": 1024}
            }"#,
        )
        .expect("valid v11 tekken.json with image: null and multimodal")
        .expect("legacy multimodal block yields a config");
        assert_eq!(legacy_cfg["model_type"], "mistral3");
        assert_eq!(legacy_cfg["spatial_merge_size"], 1);
        assert_eq!(legacy_cfg["image_token_index"], 10);
        assert_eq!(legacy_cfg["vision_config"]["patch_size"], 16);
        assert_eq!(legacy_cfg["vision_config"]["image_size"], 1024);
        assert_eq!(
            legacy_pp.image_processor_type.as_deref(),
            Some(MISTRAL_COMMON_IMAGE_PROCESSOR_TYPE)
        );
        assert_eq!(legacy_pp.get_patch_size(0), 16);

        // Legacy v11 file with both `multimodal` and `image` prefers `multimodal`
        // (matching `mistral_common` 2.0.0rc1); v11 with only `image` reads `image`.
        let (legacy_both_cfg, _) = mistral3_config_from_tekken_json(
            r#"{
                "config": {"version": "v11"},
                "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2},
                "multimodal": {"image_patch_size": 16, "max_image_size": 1024, "spatial_merge_size": 1}
            }"#,
        )
        .expect("v11 with both keys")
        .expect("legacy multimodal takes precedence");
        assert_eq!(legacy_both_cfg["vision_config"]["patch_size"], 16);
        assert_eq!(legacy_both_cfg["spatial_merge_size"], 1);

        let (legacy_image_only, _) = mistral3_config_from_tekken_json(
            r#"{
                "config": {"version": "v7-tekken"},
                "image": {"image_patch_size": 16, "max_image_size": 1024}
            }"#,
        )
        .expect("v7-tekken with image only")
        .expect("image block present");
        assert_eq!(legacy_image_only["vision_config"]["patch_size"], 16);

        // Text-only tekken.json has neither image nor multimodal block.
        for text_only in [
            r#"{"config": {"version": "v15"}, "vocab": []}"#,
            r#"{"config": {"version": "v11"}, "image": null, "multimodal": null, "vocab": []}"#,
        ] {
            assert!(
                mistral3_config_from_tekken_json(text_only)
                    .expect("text-only tekken.json")
                    .is_none(),
                "text-only tekken.json yields None: {text_only}"
            );
        }

        // Zero values, overflowing merged patches, merged patches exceeding
        // `max_image_size`, patch-rounded max_image_size overflowing u32, and
        // deprecated `multimodal` on v12+ files are refused explicitly.
        for bad in [
            r#"{"image": {"image_patch_size": 0, "max_image_size": 1540, "spatial_merge_size": 2}}"#,
            r#"{"image": {"image_patch_size": 14, "max_image_size": 0, "spatial_merge_size": 2}}"#,
            r#"{"image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 0}}"#,
            r#"{"image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 111}}"#,
            r#"{"image": {"image_patch_size": 4294967295, "max_image_size": 4294967295, "spatial_merge_size": 2}}"#,
            r#"{"image": {"image_patch_size": 14, "max_image_size": 4294967295, "spatial_merge_size": 2}}"#,
            r#"{"config": {"version": "v11"}, "multimodal": {"image_patch_size": 0, "max_image_size": 1024}}"#,
            r#"{"config": {"version": "v11"}, "multimodal": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 111}}"#,
            r#"{"config": {"version": "v15"}, "multimodal": {"image_patch_size": 16, "max_image_size": 1024}}"#,
            "{ not valid json",
        ] {
            assert!(
                mistral3_config_from_tekken_json(bad).is_err(),
                "malformed tekken.json must be refused: {bad}"
            );
        }
    }

    /// Bit-for-bit parity with `mistral_common.tokens.tokenizers.image.ImageEncoder`
    /// (`MistralTokenizer.from_file(tekken.json)` on NemoChonk's `tekken.json`):
    /// resized size, `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` token layout, and SHA-256
    /// of both the `float32` and `bfloat16` pixel tensors across exact multiples,
    /// upscales, large landscape/portrait downscales (> 1540), round-vs-floor
    /// mixed-axis cases (`1541x29`, `29x1541`), exact integer downscale (`4620x84`),
    /// extreme aspect ratios (`3000x1`), and RGBA transparency compositing over white.
    #[test]
    fn tekken_derived_mistral3_matches_mistral_common_image_encoder() {
        let (config, preprocessor_config) =
            mistral3_config_from_tekken_json(nemochonk_tekken_json())
                .expect("valid tekken.json")
                .expect("image block present");
        let registry = ModelRegistry::new();
        let tokenizer = tokenizer();
        let metadata = ModelMetadata {
            model_id: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = registry.lookup(&metadata).expect("mistral3 spec");
        assert_eq!(spec.name(), "mistral3");
        let processor = spec
            .vision_processor(&config, &preprocessor_config, Modality::Image)
            .expect("mistral_common pixtral processor");
        assert!(
            !processor.emits_pixel_bytes(),
            "mistral_common emits f32 INTER_AREA pixels, not raw u8 bytes"
        );

        let cases = [
            // (width, height, seed, (out_h, out_w), rows, cols, f32_sha256, bf16_sha256)
            (
                56,
                28,
                3,
                (28, 56),
                1,
                2,
                "9d1f91d1e316d7e3e3753f4cc430882fc0277605e5fcca7efb8a51c580a14f08",
                "8ae51b0e23d195a1ec271159b87058d2139c642f795f834b991cf2e06f676bc1",
            ),
            (
                28,
                28,
                5,
                (28, 28),
                1,
                1,
                "0195d8e867b7140b827ce6137aabc6c9e520f2904de9bc90213386995885c56c",
                "49434a672da40be7a14c2fbe34a1e21137394a6346ff403ca5dab96a0948a1a4",
            ),
            (
                100,
                100,
                7,
                (112, 112),
                4,
                4,
                "fc9cb61675135b2d14d1d88c651c4e663b0f4aad395f494ec28c8fa22b184e4c",
                "fc6f420f4987974a8ab2aac6553eb31c904faff3529d982fb6043114e3a69549",
            ),
            (
                256,
                256,
                11,
                (280, 280),
                10,
                10,
                "096f0d7d6a3b0fb8fb50a6628bd3815cc8231dfef745766f094833cc9679b6de",
                "1906091cf5386b3689941011eb8c4b4bb3eb2902c8b5471d11cc568c8d5d0651",
            ),
            (
                1024,
                768,
                13,
                (784, 1036),
                28,
                37,
                "bc561a576c3430945853b6745f6433cf7fd997f13e3c63f4955f1b4f2b84b397",
                "fa1de8532d29aa7c536e92f191ac969d447c2757aae24cae69c3fda1738c039d",
            ),
            (
                3080,
                1540,
                17,
                (784, 1540),
                28,
                55,
                "1fddaf77e0411b770ec4ff767e606bd88b4b153c6f8590dd0b98c469dc3664d9",
                "362d9a6044da70716175e3259a170e976deb75fea0424fe1b57dffd7887ca535",
            ),
            (
                1540,
                3080,
                19,
                (1540, 784),
                55,
                28,
                "e0553f876ad9e4faed9fd73284756c1595e7f8dc14df6df7bb5e06cf2fd998bb",
                "3be9f91572f8a3d35e754e9934a250f7190b4291365a93167b5d7317586ec365",
            ),
            (
                4000,
                3000,
                23,
                (1176, 1540),
                42,
                55,
                "5307fa377a1945704a94df2fe59f0539112d4b654a1bf1afb0ac99dc9c63c7d7",
                "37cfcce71c9efe53709466615393497bebd22deace31484bd2cc44d629382944",
            ),
            (
                1541,
                29,
                29,
                (56, 1540),
                2,
                55,
                "f93539aaca98a62e8602b8f617e55a2b53a80ab03a2c3eedd76eb82090036b73",
                "91177b60ee487e0a4b166ff76fcc41ca8ef1a010b745fd9206ce85b6249b1d7c",
            ),
            (
                29,
                1541,
                31,
                (1540, 56),
                55,
                2,
                "93acafc37da6d69e04a982de1632c1eed48ba6ad39c944ad14c80e3fcf737e1c",
                "bf8e94bc8a338eeea7f95f458911bf863e8e8182a527b718cfff00c497438adf",
            ),
            (
                4620,
                84,
                37,
                (28, 1540),
                1,
                55,
                "94f31d3033d10a1017035023dd7aa2b5febfac91864452841e2eff615006c4ef",
                "600a9adc9dac7c8ae50d49149d535ff3ed662a51071d45ac2d54b0cc248436ee",
            ),
            (
                3000,
                1,
                41,
                (28, 1540),
                1,
                55,
                "7bb549d3c5c914814d2436e1dc701af6fedf6a79995080d0c09d2f4314fde216",
                "be26d301607c8f90d631afc0bb7f93656daad625e1eb399ef9d4c9cd94bc013d",
            ),
        ];

        for (width, height, seed, (out_h, out_w), rows, cols, f32_sha, bf16_sha) in cases {
            let image = lcg_rgb_image(width, height, seed);
            assert!(
                processor
                    .preprocess_wire(&[&image], EncoderDtype::BFloat16)
                    .is_none(),
                "{width}x{height}: mistral_common declines raw-u8 wire path"
            );
            let preprocessed = processor
                .preprocess(&[&image])
                .expect("preprocess succeeds");
            assert_eq!(
                preprocessed.encoder_input.shape(),
                &[1, 3, out_h, out_w],
                "{width}x{height}: resized shape"
            );
            assert_eq!(
                preprocessed.feature_token_counts,
                vec![rows * cols],
                "{width}x{height}: feature token count"
            );
            assert_eq!(
                processor.calculate_num_tokens(width, height).unwrap(),
                rows * cols,
                "{width}x{height}: calculate_num_tokens"
            );
            let Some(ModelSpecificValue::IntTensor { data, shape }) =
                preprocessed.model_specific.get("image_sizes")
            else {
                panic!("{width}x{height}: image_sizes tensor expected");
            };
            assert_eq!(shape, &[1, 2], "{width}x{height}: image_sizes shape");
            assert_eq!(
                data,
                &[out_h as i64, out_w as i64],
                "{width}x{height}: image_sizes values"
            );
            assert_eq!(
                hex(&Sha256::digest(
                    preprocessed.encoder_input.write_as(EncoderDtype::Float32)
                )),
                f32_sha,
                "{width}x{height}: f32 pixel parity vs mistral_common"
            );
            assert_eq!(
                hex(&Sha256::digest(
                    preprocessed.encoder_input.write_as(EncoderDtype::BFloat16)
                )),
                bf16_sha,
                "{width}x{height}: bf16 pixel parity vs mistral_common"
            );

            let replacements = spec
                .prompt_replacements(&metadata, &preprocessed)
                .expect("prompt replacements");
            assert_eq!(replacements.len(), 1, "{width}x{height}: one replacement");
            let tokens = &replacements[0].tokens;
            assert_eq!(
                tokens.len(),
                rows * (cols + 1),
                "{width}x{height}: token length"
            );
            assert!(
                tokens
                    .chunks_exact(cols + 1)
                    .enumerate()
                    .all(|(row, chunk)| {
                        chunk[..cols].iter().all(|&t| t == 10)
                            && chunk[cols] == if row + 1 == rows { 13 } else { 12 }
                    }),
                "{width}x{height}: token layout [IMG]*cols + [IMG_BREAK]/[IMG_END]"
            );
        }

        // RGBA image with partial transparency composites over white like `_convert_to_rgb`.
        let rgba = DynamicImage::ImageRgba8(
            RgbaImage::from_raw(64, 48, lcg_bytes(64 * 48 * 4, 43)).expect("rgba size"),
        );
        let preprocessed = processor.preprocess(&[&rgba]).expect("rgba preprocess");
        assert_eq!(preprocessed.encoder_input.shape(), &[1, 3, 56, 84]);
        assert_eq!(
            hex(&Sha256::digest(
                preprocessed.encoder_input.write_as(EncoderDtype::Float32)
            )),
            "7d358e29a25c659a3284586d646903ac0be44e9d1989a7e80c6d951855f38f66",
            "64x48 RGBA f32 parity vs mistral_common"
        );
        assert_eq!(
            hex(&Sha256::digest(
                preprocessed.encoder_input.write_as(EncoderDtype::BFloat16)
            )),
            "8e2e1afd7c6fbc10f4a15b471288307505424d53a0f75afc4d5c44b53a572473",
            "64x48 RGBA bf16 parity vs mistral_common"
        );
        let replacements = spec.prompt_replacements(&metadata, &preprocessed).unwrap();
        assert_eq!(replacements[0].tokens, vec![10, 10, 10, 12, 10, 10, 10, 13]);

        // Mixed-size multi-image batch pads top-left with +0.0 and preserves each image's pixels and tokens.
        let small = lcg_rgb_image(56, 28, 3);
        let larger = lcg_rgb_image(100, 100, 7);
        let batch = processor
            .preprocess(&[&small, &larger])
            .expect("mixed batch preprocess");
        assert_eq!(batch.encoder_input.shape(), &[2, 3, 112, 112]);
        assert_eq!(batch.feature_token_counts, vec![2, 16]);
        let EncoderInput::F32(values) = &batch.encoder_input else {
            panic!("mistral_common batch must be F32");
        };
        assert!(
            values
                .slice(ndarray::s![0, .., 28.., ..])
                .iter()
                .all(|v| v.to_bits() == 0)
                && values
                    .slice(ndarray::s![0, .., ..28, 56..])
                    .iter()
                    .all(|v| v.to_bits() == 0),
            "mixed batch pads beyond the smaller image with +0.0"
        );
        let single_small = processor.preprocess(&[&small]).unwrap();
        assert_eq!(
            values.slice(ndarray::s![0, .., ..28, ..56]),
            single_small
                .encoder_input
                .as_f32()
                .slice(ndarray::s![0, .., .., ..]),
            "smaller image inside mixed batch matches single-image output bit-for-bit"
        );
        let single_larger = processor.preprocess(&[&larger]).unwrap();
        assert_eq!(
            values.slice(ndarray::s![1, .., .., ..]),
            single_larger
                .encoder_input
                .as_f32()
                .slice(ndarray::s![0, .., .., ..]),
            "larger image inside mixed batch matches single-image output bit-for-bit"
        );
        let batch_replacements = spec.prompt_replacements(&metadata, &batch).unwrap();
        assert_eq!(batch_replacements[0].tokens, vec![10, 10, 13]);
        assert_eq!(batch_replacements[1].tokens.len(), 20);
    }
}
