//! DeepSeek-V4.1 vision model contract.
//!
//! Mirrors the checkpoint's `inference/image_processor.py` and vLLM's
//! `models/deepseek_v4_1/common/mm_preprocess.py`: each `<｜deepseek_image｜>`
//! placeholder expands to a span where every position carries
//! `image_token_id` (the roles ride in the per-image `types` tensor). The
//! span is spliced verbatim — vLLM dropped its compressor-alignment pad
//! (vllm-project/vllm#56554), so no pad token is prepended.

use std::collections::HashMap;

use serde_json::Value;

use crate::{
    encoder_inputs::PreprocessedEncoderInputs,
    registry::{
        MediaPartOrder, ModelMetadata, ModelProcessorSpec, ModelRegistryError, RegistryResult,
    },
    types::{FieldLayout, Modality, PromptReplacement, TokenId},
    vision::{
        preprocessor_config::PatchSize, DeepseekV41Processor, PreProcessorConfig,
        VisionPreProcessor,
    },
};

/// The placeholder text inlined at each image's position; the multimodal
/// pipeline later expands it into the image span. Public so the renderer can
/// emit it without re-resolving the spec (mirrors the reference encoding's
/// hard-coded `IMAGE_PLACEHOLDER`).
pub const DEEPSEEK_V41_IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

pub(super) struct DeepseekV41VisionSpec;

impl DeepseekV41VisionSpec {
    fn image_token_id(metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        metadata.config_token_id("image_token_id")
    }

    /// Look up a non-null vision geometry field matching SGLang's `DeepseekV41Config`
    /// precedence: explicit top-level `vision_*` fields win over nested `vision_config`.
    fn vision_field<'a>(
        model_config: &'a Value,
        nested_key: &str,
        flat_key: &str,
    ) -> Option<&'a Value> {
        model_config
            .get(flat_key)
            .filter(|value| !value.is_null())
            .or_else(|| {
                model_config
                    .get("vision_config")
                    .and_then(|vision| vision.get(nested_key))
                    .filter(|value| !value.is_null())
            })
    }

    /// Apply checkpoint `vision_config` defaults beneath explicit preprocessor overrides
    /// and refuse invalid non-null geometry fields.
    fn merge_vision_config(
        &self,
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
    ) -> RegistryResult<PreProcessorConfig> {
        let invalid = |reason: &str| ModelRegistryError::InvalidPreprocessorConfig {
            spec: self.name(),
            modality: Modality::Image,
            reason: reason.to_string(),
        };
        let parse_usize_min = |value: &Value, min: usize, reason: &str| {
            value
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v >= min)
                .ok_or_else(|| invalid(reason))
        };
        let mut merged = preprocessor_config.clone();
        if let Some(patch_size) = merged.patch_size.as_ref() {
            let valid_square = patch_size
                .height
                .filter(|&h| h >= 1)
                .is_some_and(|h| patch_size.width.is_none_or(|w| w == h));
            if !valid_square {
                return Err(invalid("patch_size must be a positive square integer"));
            }
        } else if let Some(value) =
            Self::vision_field(model_config, "patch_size", "vision_patch_size")
        {
            let patch_size = value
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v >= 1)
                .ok_or_else(|| invalid("vision_config.patch_size must be a positive integer"))?;
            merged.patch_size = Some(PatchSize {
                height: Some(patch_size),
                width: Some(patch_size),
            });
        }
        if merged.min_pixels.is_none() {
            if let Some(value) = Self::vision_field(model_config, "min_pixels", "vision_min_pixels")
            {
                let min_pixels = parse_usize_min(
                    value,
                    0,
                    "vision_config.min_pixels must be a non-negative integer",
                )?;
                merged.min_pixels = Some(min_pixels);
            }
        }
        match merged.extra.get("downsample_ratio") {
            Some(value) if !value.is_null() => {
                parse_usize_min(value, 1, "downsample_ratio must be a positive integer")?;
            }
            _ => {
                merged.extra.remove("downsample_ratio");
                if let Some(value) =
                    Self::vision_field(model_config, "downsample_ratio", "vision_downsample_ratio")
                {
                    let ratio = parse_usize_min(
                        value,
                        1,
                        "vision_config.downsample_ratio must be a positive integer",
                    )?;
                    merged
                        .extra
                        .insert("downsample_ratio".to_string(), Value::from(ratio));
                }
            }
        }
        match merged.extra.get("max_image_tokens") {
            Some(value) if !value.is_null() => {
                parse_usize_min(value, 4, "max_image_tokens must be an integer >= 4")?;
            }
            _ => {
                merged.extra.remove("max_image_tokens");
                if let Some(value) =
                    Self::vision_field(model_config, "max_image_tokens", "vision_max_n_token")
                {
                    let max_tokens = parse_usize_min(
                        value,
                        4,
                        "vision_config.max_image_tokens must be an integer >= 4",
                    )?;
                    merged
                        .extra
                        .insert("max_image_tokens".to_string(), Value::from(max_tokens));
                }
            }
        }
        match merged.extra.get("max_wh_ratio") {
            Some(value) if !value.is_null() => {
                if !value
                    .as_f64()
                    .is_some_and(|ratio| ratio.is_finite() && ratio > 0.0)
                {
                    return Err(invalid("max_wh_ratio must be a finite positive number"));
                }
            }
            _ => {
                merged.extra.remove("max_wh_ratio");
                if let Some(value) =
                    Self::vision_field(model_config, "max_wh_ratio", "vision_max_wh_ratio")
                {
                    if !value
                        .as_f64()
                        .is_some_and(|ratio| ratio.is_finite() && ratio > 0.0)
                    {
                        return Err(invalid("max_wh_ratio must be a finite positive number"));
                    }
                    merged
                        .extra
                        .insert("max_wh_ratio".to_string(), value.clone());
                }
            }
        }
        Ok(merged)
    }
}

impl ModelProcessorSpec for DeepseekV41VisionSpec {
    fn name(&self) -> &'static str {
        "deepseek_v41"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        metadata
            .config_model_type()
            .is_some_and(|model_type| model_type == "deepseek_v41")
            || metadata
                .model_id
                .to_ascii_lowercase()
                .contains("deepseek-v4.1")
            || metadata
                .model_id
                .to_ascii_lowercase()
                .contains("deepseek_v41")
    }

    /// The V4.1 renderer inlines the placeholder at each image part's
    /// position, so part order is protocol-visible: a string template of the
    /// family gets the media parts where the request put them. The family's
    /// own renderer takes the parts and places them itself, whatever this
    /// says, and its profile wins over any template, so this is read only
    /// for a model of the family served without it.
    fn media_part_order(&self) -> MediaPartOrder {
        MediaPartOrder::Authored
    }

    /// `<｜deepseek_image｜>` (the config's `image_token_id`) is the single
    /// token the serving engine's prompt updates target, so a worker can
    /// expand it itself.
    fn worker_expandable(&self, modality: Modality) -> bool {
        matches!(modality, Modality::Image)
    }

    fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
        Ok(DEEPSEEK_V41_IMAGE_PLACEHOLDER.to_string())
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        Self::image_token_id(metadata)
    }

    /// The family sets no per-request image count of its own: its serving
    /// engines read the count as unlimited (the family's processing info
    /// declares `image: None`), the checkpoint's config bounds an image's
    /// tokens and pixels, not the number of images, and the context length
    /// is the practical bound. Images stay declared (an undeclared modality
    /// is refused as unsupported) without a bound of the spec's, so the
    /// effective limit is the engine's advertised one, else the deployment's
    /// `--mm-per-request-image-limit` / `SMG_IMAGE_MAX_COUNT`.
    ///
    /// What still bounds such a request, and where it lives. Before any
    /// fetch: the per-request limit the model's workers advertise for their
    /// engine, which caps the router's own limit in the gateway's limit
    /// resolution, and the deployment's `SMG_IMAGE_MAX_COUNT` /
    /// `SMG_VIDEO_MAX_COUNT` / `SMG_AUDIO_MAX_COUNT` (and
    /// `--mm-per-request-image-limit` for images), read in the same
    /// resolution. At or after the fetch: the gateway's cap on media bytes
    /// in flight (`multimodal_max_inflight_bytes`), the engine's advertised
    /// encoder budget and the context length. A number of the spec's own
    /// would be a declared default again, not a bound of the family's.
    fn modality_limits(
        &self,
        _metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        Ok(HashMap::from([(Modality::Image, usize::MAX)]))
    }

    fn vision_processor(
        &self,
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        match modality {
            Modality::Image => {
                let merged = self.merge_vision_config(model_config, preprocessor_config)?;
                Ok(Box::new(DeepseekV41Processor::from_preprocessor_config(
                    &merged,
                )))
            }
            _ => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let image_token_id = Self::image_token_id(metadata)?;
        let placeholder = self.placeholder_token(metadata)?;
        // Every span position carries image_token_id; the roles live in
        // `types`. All of them are embed positions (delimiters get the
        // learned vectors from embed_multimodal, not the embed table).
        Ok(PromptReplacement::repeated_per_item(
            Modality::Image,
            &placeholder,
            image_token_id,
            &preprocessed.feature_token_counts,
        ))
    }

    fn field_layouts(&self) -> HashMap<String, FieldLayout> {
        HashMap::from([
            (
                "pixel_values".to_string(),
                FieldLayout::flat("patches_per_image"),
            ),
            ("vit_grid".to_string(), FieldLayout::Batched),
            ("llm_grid".to_string(), FieldLayout::Batched),
            ("types".to_string(), FieldLayout::flat("types_per_image")),
            ("patches_per_image".to_string(), FieldLayout::Batched),
            ("types_per_image".to_string(), FieldLayout::Batched),
        ])
    }

    /// The model's forward pops `patches` (not the HF-conventional
    /// `pixel_values`); see vLLM's `DeepseekV4VLImagePixelInputs`.
    fn encoder_input_key_for(&self, modality: Modality) -> Option<String> {
        match modality {
            Modality::Image => Some("patches".to_string()),
            _ => None,
        }
    }

    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec![
            "vit_grid".to_string(),
            "llm_grid".to_string(),
            "types".to_string(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use ndarray::Array2;
    use serde_json::{json, Value};

    use super::*;
    use crate::registry::test_helpers::TestTokenizer;

    const IMAGE_TOKEN_ID: u32 = 129264;

    fn metadata<'a>(tokenizer: &'a TestTokenizer, config: &'a Value) -> ModelMetadata<'a> {
        ModelMetadata {
            model_id: "/models/local-checkpoint",
            tokenizer,
            config,
        }
    }

    fn spec_inputs(span_lens: &[usize]) -> PreprocessedEncoderInputs {
        PreprocessedEncoderInputs::new(
            Array2::<f32>::zeros((4, 588)),
            span_lens.to_vec(),
            vec![(100, 100); span_lens.len()],
        )
    }

    /// The image anchor is the one token the serving engine expands, so
    /// images may be forwarded to a worker that processes media itself.
    #[test]
    fn deepseek_v41_images_can_be_expanded_by_a_worker() {
        assert!(DeepseekV41VisionSpec.worker_expandable(Modality::Image));
        for modality in [Modality::Video, Modality::Audio, Modality::ImageEmbeds] {
            assert!(
                !DeepseekV41VisionSpec.worker_expandable(modality),
                "{modality}"
            );
        }
    }

    #[test]
    fn matches_deepseek_v41_model_type_and_ids() {
        let tokenizer = TestTokenizer::new(&[]);
        let config = json!({"model_type": "deepseek_v41", "image_token_id": IMAGE_TOKEN_ID});
        assert!(DeepseekV41VisionSpec.matches(&metadata(&tokenizer, &config)));
        assert_eq!(
            DeepseekV41VisionSpec
                .vision_processor(&config, &PreProcessorConfig::default(), Modality::Image)
                .map(|processor| processor.model_name()),
            Ok("deepseek_v41")
        );
        for model_id in ["deepseek-ai/DeepSeek-V4.1-Flash", "DEEPSEEK_V41-local"] {
            let neutral = json!({});
            let by_id = ModelMetadata {
                model_id,
                tokenizer: &tokenizer,
                config: &neutral,
            };
            assert!(DeepseekV41VisionSpec.matches(&by_id), "{model_id}");
        }

        // A text-only DeepSeek model with a neutral model id must not match.
        let other = json!({"model_type": "deepseek_v3"});
        let other_metadata = ModelMetadata {
            model_id: "deepseek-ai/DeepSeek-V3",
            tokenizer: &tokenizer,
            config: &other,
        };
        assert!(!DeepseekV41VisionSpec.matches(&other_metadata));
        let v4 = json!({"model_type": "deepseek_v4"});
        let v4_metadata = ModelMetadata {
            model_id: "deepseek-ai/DeepSeek-V4-Flash",
            tokenizer: &tokenizer,
            config: &v4,
        };
        assert!(!DeepseekV41VisionSpec.matches(&v4_metadata));
    }

    /// The registry's first match: the 1214 id names the family, and a served
    /// name no list holds is picked by the checkpoint's `model_type`.
    #[test]
    fn the_registry_picks_deepseek_v41_for_1214_and_for_any_served_name_of_its_checkpoint() {
        let tokenizer = TestTokenizer::new(&[]);
        let checkpoint = json!({"model_type": "deepseek_v41", "image_token_id": IMAGE_TOKEN_ID});
        let neutral = json!({});
        let registry = crate::registry::ModelRegistry::new();
        for (model_id, config) in [
            ("deepseek-ai/DeepSeek-V4.1-Flash-1214", &neutral),
            ("deepseek-ai/DeepSeek-V4.1-Flash-1214", &checkpoint),
            ("served-vision-model", &checkpoint),
        ] {
            let metadata = ModelMetadata {
                model_id,
                tokenizer: &tokenizer,
                config,
            };
            assert_eq!(
                registry.lookup(&metadata).map(|spec| spec.name()),
                Some("deepseek_v41"),
                "{model_id} {config}"
            );
        }
    }

    #[test]
    fn prompt_replacements_expand_spans_without_a_pad() {
        let tokenizer = TestTokenizer::new(&[]);
        let config = json!({"model_type": "deepseek_v41", "image_token_id": IMAGE_TOKEN_ID});
        let metadata = metadata(&tokenizer, &config);

        let replacements = DeepseekV41VisionSpec
            .prompt_replacements(&metadata, &spec_inputs(&[5, 8]))
            .unwrap();

        assert_eq!(replacements.len(), 2);
        for (replacement, &count) in replacements.iter().zip([5usize, 8].iter()) {
            assert_eq!(replacement.modality, Modality::Image);
            assert_eq!(replacement.tokens, vec![IMAGE_TOKEN_ID as TokenId; count]);
        }
    }

    /// The family bounds its images by context, not by count: the spec
    /// declares the modality without a limit of its own (the 128 it carried
    /// was a declared default, never a count of the family's), so a
    /// deployment knob or the engine's advertised limit is the only
    /// router-side bound.
    #[test]
    fn deepseek_v41_declares_images_without_a_count_of_its_own() {
        let tokenizer = TestTokenizer::new(&[]);
        let config = json!({"model_type": "deepseek_v41", "image_token_id": IMAGE_TOKEN_ID});
        let metadata = metadata(&tokenizer, &config);
        let spec = DeepseekV41VisionSpec;

        assert_eq!(
            spec.modality_limits(&metadata).unwrap(),
            HashMap::from([(Modality::Image, usize::MAX)])
        );
        for count in [129, 1_000] {
            spec.validate_media_request(&metadata, &[(Modality::Image, count)])
                .unwrap_or_else(|error| panic!("{count} images: {error}"));
        }
        // A deployment's own cap (the flag or the environment override, or
        // the engine's advertised limit the gateway passes in) still binds.
        let capped = HashMap::from([(Modality::Image, 128)]);
        assert_eq!(
            spec.validate_media_request_with_limits(&metadata, &[(Modality::Image, 129)], &capped),
            Err(ModelRegistryError::ModalityLimitExceeded {
                spec: "deepseek_v41",
                modality: Modality::Image,
                limit: 128,
                requested: 129,
            })
        );
    }

    #[test]
    fn placeholder_and_contract_hooks() {
        let tokenizer = TestTokenizer::new(&[]);
        let config = json!({"model_type": "deepseek_v41", "image_token_id": IMAGE_TOKEN_ID});
        let metadata = metadata(&tokenizer, &config);
        let spec = DeepseekV41VisionSpec;
        assert_eq!(
            spec.placeholder_token(&metadata).unwrap(),
            "<｜deepseek_image｜>"
        );
        assert_eq!(
            spec.placeholder_token_id(&metadata).unwrap(),
            IMAGE_TOKEN_ID as TokenId
        );
        assert_eq!(spec.media_part_order(), MediaPartOrder::Authored);
        assert_eq!(
            spec.encoder_input_key_for(Modality::Image).as_deref(),
            Some("patches")
        );
        assert_eq!(spec.encoder_input_key_for(Modality::Audio), None);
        assert_eq!(
            spec.keep_on_cpu_keys(),
            vec!["vit_grid", "llm_grid", "types"]
        );
        assert_eq!(
            spec.modality_limits(&metadata).unwrap(),
            HashMap::from([(Modality::Image, usize::MAX)])
        );
        let layouts = spec.field_layouts();
        assert_eq!(
            layouts["pixel_values"],
            FieldLayout::flat("patches_per_image")
        );
        assert_eq!(layouts["types"], FieldLayout::flat("types_per_image"));
        assert_eq!(layouts["vit_grid"], FieldLayout::Batched);

        let missing = json!({"model_type": "deepseek_v41"});
        let missing_metadata = ModelMetadata {
            model_id: "/models/local-checkpoint",
            tokenizer: &tokenizer,
            config: &missing,
        };
        assert!(matches!(
            spec.placeholder_token_id(&missing_metadata),
            Err(ModelRegistryError::MissingConfigField { .. })
        ));
    }

    #[test]
    fn vision_processor_reads_model_vision_config_and_flattened_defaults() {
        let spec = DeepseekV41VisionSpec;

        // Real checkpoint schema with nested vision_config and null max_wh_ratio.
        let checkpoint_cfg = json!({
            "model_type": "deepseek_v41",
            "image_token_id": IMAGE_TOKEN_ID,
            "vision_config": {
                "patch_size": 16,
                "downsample_ratio": 2,
                "max_image_tokens": 320,
                "min_pixels": 1024,
                "max_wh_ratio": null
            }
        });
        let proc_from_nested = spec
            .vision_processor(
                &checkpoint_cfg,
                &PreProcessorConfig::default(),
                Modality::Image,
            )
            .unwrap();
        assert!(proc_from_nested.calculate_num_tokens(4000, 4000).unwrap() <= 320);

        // SGLang flattened top-level vision_* fallback matches nested vision_config.
        let flattened_cfg = json!({
            "model_type": "deepseek_v41",
            "image_token_id": IMAGE_TOKEN_ID,
            "vision_patch_size": 16,
            "vision_downsample_ratio": 2,
            "vision_max_n_token": 320,
            "vision_min_pixels": 1024,
            "vision_max_wh_ratio": null
        });
        let proc_from_flat = spec
            .vision_processor(
                &flattened_cfg,
                &PreProcessorConfig::default(),
                Modality::Image,
            )
            .unwrap();
        assert_eq!(
            proc_from_nested.calculate_num_tokens(640, 480).unwrap(),
            proc_from_flat.calculate_num_tokens(640, 480).unwrap()
        );
        assert_eq!(
            proc_from_nested.image_input_elements(640, 480),
            proc_from_flat.image_input_elements(640, 480)
        );

        // Explicit PreProcessorConfig overrides model_config.vision_config.
        let override_pre =
            PreProcessorConfig::from_json(r#"{"patch_size": 14, "downsample_ratio": 3}"#).unwrap();
        let proc_override = spec
            .vision_processor(&checkpoint_cfg, &override_pre, Modality::Image)
            .unwrap();
        assert_eq!(
            proc_override.calculate_num_tokens(640, 480).unwrap(),
            DeepseekV41Processor::new()
                .calculate_num_tokens(640, 480)
                .unwrap()
        );

        // Explicit top-level flattened vision_* takes precedence over nested vision_config
        // (matching SGLang's DeepseekV41Config normalization), while null falls through.
        let both_nested_and_flat = json!({
            "model_type": "deepseek_v41",
            "vision_config": {"patch_size": 14, "downsample_ratio": 3},
            "vision_patch_size": 16,
            "vision_downsample_ratio": null
        });
        let proc_both = spec
            .vision_processor(
                &both_nested_and_flat,
                &PreProcessorConfig::default(),
                Modality::Image,
            )
            .unwrap();
        assert_eq!(proc_both.patch_downsample_geometry(), Some((16, 3)));

        // Null nested key falls through to flattened top-level vision_* fallback.
        let null_nested_with_flat = json!({
            "model_type": "deepseek_v41",
            "vision_config": {"patch_size": null},
            "vision_patch_size": 16
        });
        let proc_null_nested = spec
            .vision_processor(
                &null_nested_with_flat,
                &PreProcessorConfig::default(),
                Modality::Image,
            )
            .unwrap();
        assert_ne!(
            proc_null_nested.calculate_num_tokens(640, 480).unwrap(),
            DeepseekV41Processor::new()
                .calculate_num_tokens(640, 480)
                .unwrap()
        );

        // Null preprocessor overrides fall through to checkpoint vision_config limits.
        let capped_cfg = json!({
            "model_type": "deepseek_v41",
            "image_token_id": IMAGE_TOKEN_ID,
            "vision_config": {
                "patch_size": 14,
                "downsample_ratio": 2,
                "max_image_tokens": 120,
                "min_pixels": 1024,
                "max_wh_ratio": 2.0
            }
        });
        let null_overrides = PreProcessorConfig::from_json(
            r#"{"patch_size": null, "downsample_ratio": null, "max_image_tokens": null, "max_wh_ratio": null}"#,
        )
        .unwrap();
        let proc_null_overrides = spec
            .vision_processor(&capped_cfg, &null_overrides, Modality::Image)
            .unwrap();
        let proc_capped_default = spec
            .vision_processor(&capped_cfg, &PreProcessorConfig::default(), Modality::Image)
            .unwrap();
        assert!(
            proc_null_overrides
                .calculate_num_tokens(1024, 1024)
                .unwrap()
                <= 120
        );
        assert_eq!(
            proc_null_overrides
                .calculate_num_tokens(1024, 1024)
                .unwrap(),
            proc_capped_default
                .calculate_num_tokens(1024, 1024)
                .unwrap()
        );
        assert_eq!(
            proc_null_overrides.calculate_num_tokens(1000, 100).unwrap(),
            proc_capped_default.calculate_num_tokens(1000, 100).unwrap()
        );
        assert_eq!(
            proc_null_overrides.patch_downsample_geometry(),
            Some((14, 2))
        );

        // Out-of-range scalar patch_size overrides are rejected at parse time rather than wrapping.
        for bad_scalar_patch in [r#"{"patch_size": -1}"#, r#"{"patch_size": 4294967297}"#] {
            assert!(
                PreProcessorConfig::from_json(bad_scalar_patch).is_err(),
                "expected PreProcessorConfig::from_json error for {bad_scalar_patch}"
            );
        }

        // Malformed or out-of-range preprocessor overrides fail loudly instead of bypassing caps.
        for bad_pre in [
            r#"{"patch_size": 0}"#,
            r#"{"patch_size": {}}"#,
            r#"{"patch_size": {"height": 14, "width": 16}}"#,
            r#"{"downsample_ratio": 0}"#,
            r#"{"downsample_ratio": -1}"#,
            r#"{"downsample_ratio": "2"}"#,
            r#"{"downsample_ratio": 2.0}"#,
            r#"{"downsample_ratio": true}"#,
            r#"{"max_image_tokens": 3}"#,
            r#"{"max_image_tokens": -5}"#,
            r#"{"max_image_tokens": "120"}"#,
            r#"{"max_image_tokens": 120.0}"#,
            r#"{"max_image_tokens": true}"#,
            r#"{"max_wh_ratio": 0.0}"#,
            r#"{"max_wh_ratio": -2.0}"#,
            r#"{"max_wh_ratio": "wide"}"#,
        ] {
            let pre = PreProcessorConfig::from_json(bad_pre).unwrap();
            assert!(
                matches!(
                    spec.vision_processor(&capped_cfg, &pre, Modality::Image),
                    Err(ModelRegistryError::InvalidPreprocessorConfig {
                        spec: "deepseek_v41",
                        modality: Modality::Image,
                        ..
                    })
                ),
                "expected InvalidPreprocessorConfig for override {bad_pre}"
            );
        }

        // Invalid non-null geometry fields fail loudly rather than clamping or falling back.
        for bad_vision in [
            json!({"patch_size": 0}),
            json!({"patch_size": "14"}),
            json!({"patch_size": -1}),
            json!({"min_pixels": -1}),
            json!({"min_pixels": "295936"}),
            json!({"downsample_ratio": 0}),
            json!({"downsample_ratio": "3"}),
            json!({"max_image_tokens": 2}),
            json!({"max_image_tokens": "1024"}),
            json!({"max_wh_ratio": 0.0}),
            json!({"max_wh_ratio": -2.0}),
            json!({"max_wh_ratio": "wide"}),
        ] {
            let bad_model = json!({
                "model_type": "deepseek_v41",
                "vision_config": bad_vision
            });
            assert!(
                matches!(
                    spec.vision_processor(
                        &bad_model,
                        &PreProcessorConfig::default(),
                        Modality::Image
                    ),
                    Err(ModelRegistryError::InvalidPreprocessorConfig {
                        spec: "deepseek_v41",
                        modality: Modality::Image,
                        ..
                    })
                ),
                "expected InvalidPreprocessorConfig for {bad_vision}"
            );
        }
    }
}
