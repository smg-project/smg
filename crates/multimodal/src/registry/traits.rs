use std::{collections::HashMap, num::NonZeroU32, sync::OnceLock};

use serde_json::Value;
use thiserror::Error;

use crate::{
    audio::AudioPreProcessor,
    encoder_inputs::PreprocessedEncoderInputs,
    media::FrameSampling,
    types::{
        EncoderFieldLayouts, FieldLayout, Modality, PromptReplacement, TokenId, VideoSamplingInfo,
    },
    vision::{PreProcessorConfig, VisionPreProcessor},
};

/// The format of the encoder inputs a spec's processors emit, which decides the engines whose
/// models can read them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderInputFormat {
    Reference,
    /// Packed, not the reference tensors: patch rows with per-item grids (images, video frames)
    /// and mel frames with per-clip lengths (audio).
    Packed,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ModelRegistryError {
    #[error("unsupported model: {0}")]
    UnsupportedModel(String),
    #[error("token '{token}' not found in tokenizer vocabulary")]
    TokenNotFound { token: String },
    #[error("missing config field '{field}'")]
    MissingConfigField { field: String },
    #[error("invalid or missing preprocessed field '{field}'")]
    InvalidPreprocessedField { field: String },
    #[error("config field '{field}' is present but unusable: {reason}")]
    InvalidConfigField { field: String, reason: String },
    #[error("model spec {spec} could not encode '{text}' with the model tokenizer")]
    TextEncodingFailed { spec: &'static str, text: String },
    #[error("modality {modality} is not supported by model spec {spec}")]
    UnsupportedModality {
        spec: &'static str,
        modality: Modality,
    },
    #[error("the {modality} processor of model spec {spec} cannot serve its preprocessor config: {reason}")]
    InvalidPreprocessorConfig {
        spec: &'static str,
        modality: Modality,
        reason: String,
    },
    #[error("model spec {spec} supports at most {limit} {modality} inputs; got {requested}")]
    ModalityLimitExceeded {
        spec: &'static str,
        modality: Modality,
        limit: usize,
        requested: usize,
    },
    #[error("modality {modality} appears more than once in the request for model spec {spec}")]
    DuplicateModality {
        spec: &'static str,
        modality: Modality,
    },
}

impl ModelRegistryError {
    pub(crate) fn unsupported(spec: &'static str, modality: Modality) -> Self {
        Self::UnsupportedModality { spec, modality }
    }
}

pub type RegistryResult<T> = Result<T, ModelRegistryError>;

static IMAGE_MAX_COUNT_OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
static VIDEO_MAX_COUNT_OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
static AUDIO_MAX_COUNT_OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();

fn env_count_override(cache: &'static OnceLock<Option<usize>>, env_var: &str) -> Option<usize> {
    *cache.get_or_init(|| {
        std::env::var(env_var)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|count| *count > 0)
    })
}

/// Replaces the spec's declared limit (raise or lower) but never enables an undeclared modality;
/// unset, non-numeric, or zero values are ignored.
pub fn modality_limit_override(modality: Modality) -> Option<usize> {
    match modality {
        Modality::Image => env_count_override(&IMAGE_MAX_COUNT_OVERRIDE, "SMG_IMAGE_MAX_COUNT"),
        Modality::Video => env_count_override(&VIDEO_MAX_COUNT_OVERRIDE, "SMG_VIDEO_MAX_COUNT"),
        Modality::Audio => env_count_override(&AUDIO_MAX_COUNT_OVERRIDE, "SMG_AUDIO_MAX_COUNT"),
        Modality::ImageEmbeds => None,
    }
}

fn check_media_counts(
    spec: &'static str,
    limits: &HashMap<Modality, usize>,
    requested: &[(Modality, usize)],
    limit_override: impl Fn(Modality) -> Option<usize>,
) -> RegistryResult<()> {
    let mut active = Vec::with_capacity(requested.len());

    for &(modality, count) in requested {
        if count == 0 {
            continue;
        }
        if active.contains(&modality) {
            return Err(ModelRegistryError::DuplicateModality { spec, modality });
        }
        active.push(modality);

        let Some(&limit) = limits.get(&modality) else {
            return Err(ModelRegistryError::UnsupportedModality { spec, modality });
        };
        let limit = limit_override(modality).unwrap_or(limit);
        if count > limit {
            return Err(ModelRegistryError::ModalityLimitExceeded {
                spec,
                modality,
                limit,
                requested: count,
            });
        }
    }

    Ok(())
}

/// Media placement for a template that takes one string per message; a template that takes content
/// parts always gets them in request order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaPartOrder {
    MediaFirst,
    Authored,
}

/// The tokenizer calls the registry needs: token ids by name and back, and the encoding of short
/// text fragments some families splice around their media.
pub trait Tokenizer: Send + Sync {
    fn token_to_id(&self, token: &str) -> Option<u32>;

    fn id_to_token(&self, id: u32) -> Option<String>;

    /// Adds no special tokens (no BOS); `None` when the text cannot be encoded.
    fn encode_text(&self, text: &str) -> Option<Vec<u32>>;
}

/// The model a request is for, as the registry reads it: its id, tokenizer and config.
pub struct ModelMetadata<'a> {
    pub model_id: &'a str,
    pub tokenizer: &'a dyn Tokenizer,
    pub config: &'a Value,
}

impl<'a> ModelMetadata<'a> {
    pub(crate) fn token_id(&self, token: &str) -> RegistryResult<TokenId> {
        self.tokenizer
            .token_to_id(token)
            .map(|id| id as TokenId)
            .ok_or_else(|| ModelRegistryError::TokenNotFound {
                token: token.to_string(),
            })
    }

    /// A tokenizer that cannot encode `text` is the request's error, never an empty splice: a
    /// replacement missing a stamp would reach the engine with a layout its reference processor
    /// does not write.
    pub(crate) fn encode_plain(
        &self,
        spec: &'static str,
        text: &str,
    ) -> RegistryResult<Vec<TokenId>> {
        let ids = self.tokenizer.encode_text(text).ok_or_else(|| {
            ModelRegistryError::TextEncodingFailed {
                spec,
                text: text.to_string(),
            }
        })?;
        Ok(ids.into_iter().map(|id| id as TokenId).collect())
    }

    pub(crate) fn config_u32(&self, path: &[&str]) -> Option<u32> {
        Self::find_value(self.config, path).and_then(|value| value.as_u64().map(|v| v as u32))
    }

    /// Absent or `null` (a hub config's unset attribute) is `MissingConfigField`; a present value
    /// that is not a token id is `InvalidConfigField`.
    pub(crate) fn config_token_id(&self, field: &str) -> RegistryResult<TokenId> {
        let value = Self::find_value(self.config, &[field])
            .filter(|value| !value.is_null())
            .ok_or_else(|| ModelRegistryError::MissingConfigField {
                field: field.to_string(),
            })?;
        let invalid = |reason: String| ModelRegistryError::InvalidConfigField {
            field: field.to_string(),
            reason,
        };
        let id = value.as_u64().ok_or_else(|| {
            invalid(format!(
                "expected a non-negative integer token id, found {value}"
            ))
        })?;
        TokenId::try_from(id).map_err(|_| {
            invalid(format!(
                "token id {id} is above the id range (at most {})",
                TokenId::MAX
            ))
        })
    }

    pub(crate) fn config_model_type(&self) -> Option<&str> {
        Self::find_value(self.config, &["model_type"]).and_then(Value::as_str)
    }

    fn find_value<'v>(value: &'v Value, path: &[&str]) -> Option<&'v Value> {
        let mut current = value;
        for key in path {
            current = current.get(*key)?;
        }
        Some(current)
    }
}

/// Decoder-side facts about one media item that prompt replacements and video timestamps read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MediaItemInfo {
    pub video_sampling: Option<VideoSamplingInfo>,
    /// Effective sampling rate (fps) recorded by the video decoder, used when `video_sampling` is
    /// absent (such as FFmpeg rate-resampling fallback).
    pub video_sample_fps: Option<f64>,
    /// Unpadded decoded frame count before temporal-patch padding, used to clamp the final group
    /// when `video_sampling` is absent.
    pub video_frame_count: Option<usize>,
}

/// Builds the prompt replacements of a preprocessed batch of one modality from its items' facts
/// and the config the batch was preprocessed with.
pub type ReplacementsHook = fn(
    &ModelMetadata,
    &PreprocessedEncoderInputs,
    &[MediaItemInfo],
    &PreProcessorConfig,
) -> RegistryResult<Vec<PromptReplacement>>;

/// What one spec knows about one modality: the anchor its template writes and the id behind it, how
/// its replacements are built, and how its tensors are laid out.
pub struct ModalityHooks {
    pub placeholder: fn(&ModelMetadata) -> RegistryResult<String>,
    pub placeholder_id: fn(&ModelMetadata) -> RegistryResult<TokenId>,
    pub replacements: ReplacementsHook,
    pub layouts: fn() -> EncoderFieldLayouts,
    pub keep_on_cpu: &'static [&'static str],
    pub encoder_input_key: Option<&'static str>,
    /// True only when the rendered anchor is the single token the engine's prompt update targets.
    pub worker_expandable: bool,
}

pub trait ModelProcessorSpec: Send + Sync {
    fn name(&self) -> &'static str;
    fn matches(&self, metadata: &ModelMetadata) -> bool;

    /// `None` for a modality the spec does not serve, and for a spec that keeps the per-method
    /// defaults; the `*_for` methods fall back to those defaults.
    fn hooks(&self, _modality: Modality) -> Option<ModalityHooks> {
        None
    }

    /// Where this model's media parts go relative to its text when its template takes one string
    /// per message: media first unless the spec overrides it.
    fn media_part_order(&self) -> MediaPartOrder {
        MediaPartOrder::MediaFirst
    }

    /// Whether the anchor rendered for `modality` is exactly the single token the serving engine's
    /// prompt updates target, so a worker can expand it itself.
    fn worker_expandable(&self, modality: Modality) -> bool {
        self.hooks(modality)
            .is_some_and(|hooks| hooks.worker_expandable)
    }

    /// The gateway applies the spec only while every engine serving the model reads this format;
    /// otherwise the model is handled as having no spec and workers process media themselves.
    fn encoder_input_format(&self) -> EncoderInputFormat {
        EncoderInputFormat::Reference
    }

    /// `true` opts into the MiniMax rule of `crate::minimax_resize`: the gateway plans geometry at
    /// fetch and marks the frame as sized for the processor.
    fn resizes_source_images(&self) -> bool {
        false
    }

    /// Long-side pixel cap applied to `detail="low"` images before preprocessing, alongside any
    /// client `max_long_side_pixel` (the smaller wins); `None` adds no cap. Ignored when
    /// [`Self::resizes_source_images`] is true, whose tiers size `low` instead.
    fn low_detail_image_long_side(&self) -> Option<NonZeroU32> {
        None
    }

    /// `false` when the processor reads no such selector or the engine's boundary rule is unknown:
    /// the gateway then builds no configs of its own for any engine.
    fn reads_inclusive_window_selector(&self, _model_config: &Value) -> bool {
        false
    }

    /// Default `true`: grids are taken to set the rotary positions (M-RoPE) unless the family says
    /// otherwise; `false` for plain RoPE over token positions.
    fn language_model_reads_grids(&self) -> bool {
        true
    }

    fn placeholder_token(&self, metadata: &ModelMetadata) -> RegistryResult<String>;
    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId>;
    fn placeholder_token_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<String> {
        match (self.hooks(modality), modality) {
            (Some(hooks), _) => (hooks.placeholder)(metadata),
            (None, Modality::Image) => self.placeholder_token(metadata),
            (None, _) => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }
    fn placeholder_token_id_for(
        &self,
        metadata: &ModelMetadata,
        modality: Modality,
    ) -> RegistryResult<TokenId> {
        match (self.hooks(modality), modality) {
            (Some(hooks), _) => (hooks.placeholder_id)(metadata),
            (None, Modality::Image) => self.placeholder_token_id(metadata),
            (None, _) => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }
    /// `None` when the template writes the anchor; otherwise the gateway rewrites each occurrence
    /// in the rendered prompt to the anchor before tokenizing.
    fn rendered_marker_for(&self, _modality: Modality) -> Option<&'static str> {
        None
    }

    fn modality_limits(&self, metadata: &ModelMetadata)
        -> RegistryResult<HashMap<Modality, usize>>;

    /// Checks each requested modality and its item count against what the spec serves; an error
    /// when one is refused.
    fn validate_media_request(
        &self,
        metadata: &ModelMetadata,
        requested: &[(Modality, usize)],
    ) -> RegistryResult<()> {
        self.validate_media_request_with_limits(metadata, requested, &HashMap::new())
    }

    /// Each caller-supplied override replaces the spec limit and beats the env override.
    fn validate_media_request_with_limits(
        &self,
        metadata: &ModelMetadata,
        requested: &[(Modality, usize)],
        limit_overrides: &HashMap<Modality, usize>,
    ) -> RegistryResult<()> {
        let limits = self.modality_limits(metadata)?;
        check_media_counts(self.name(), &limits, requested, |modality| {
            limit_overrides
                .get(&modality)
                .copied()
                .or_else(|| modality_limit_override(modality))
        })
    }

    /// A caller builds each processor once per loaded model and reuses it across requests; a config
    /// the processor cannot serve is an error here rather than on a request.
    fn vision_processor(
        &self,
        _model_config: &Value,
        _preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        Err(ModelRegistryError::unsupported(self.name(), modality))
    }

    /// Audio-less specs return `Ok(None)`; an audio config the spec cannot serve is an error naming
    /// the field, never `None`.
    fn audio_processor(
        &self,
        _model_config: &Value,
        _preprocessor_config: &PreProcessorConfig,
    ) -> RegistryResult<Option<Box<dyn AudioPreProcessor>>> {
        Ok(None)
    }

    /// The prompt replacement tokens of each image, computed from the whole preprocessed output.
    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>>;
    /// The replacements for one modality without the items' facts: a hooked modality gets no items
    /// and the default config; without hooks only images are served.
    fn prompt_replacements_for(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        match (self.hooks(modality), modality) {
            (Some(hooks), _) => {
                (hooks.replacements)(metadata, preprocessed, &[], &PreProcessorConfig::default())
            }
            (None, Modality::Image) => self.prompt_replacements(metadata, preprocessed),
            (None, _) => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }

    /// The replacements for one modality given one [`MediaItemInfo`] per item in batch order and
    /// the preprocessing config; only a hooked modality reads them.
    fn prompt_replacements_with_media(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
        media: &[MediaItemInfo],
        preprocessor_config: &PreProcessorConfig,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        match self.hooks(modality) {
            Some(hooks) => (hooks.replacements)(metadata, preprocessed, media, preprocessor_config),
            None => self.prompt_replacements_for(metadata, preprocessed, modality),
        }
    }

    /// Per-video frame times in seconds for families whose prefill reads them: one entry per
    /// video in `preprocessed`, each `Some(ts)` with `grid_t` finite seconds, or `None` for a
    /// clip only where the family's prefill lays that clip out without stamps. Returns `Ok(None)`
    /// for families without per-frame video timestamps.
    fn video_timestamps(
        &self,
        _metadata: &ModelMetadata,
        _preprocessed: &PreprocessedEncoderInputs,
        _media: &[MediaItemInfo],
        _preprocessor_config: &PreProcessorConfig,
    ) -> RegistryResult<Option<Vec<Option<Vec<f64>>>>> {
        Ok(None)
    }

    /// Legacy map read only by the default of [`Self::encoder_field_layouts_for`]; a caller asks
    /// that method, not this one.
    fn field_layouts(&self) -> HashMap<String, FieldLayout> {
        HashMap::from([("pixel_values".to_string(), FieldLayout::Batched)])
    }

    /// How the encoder tensors of one modality are laid out: from its hooks, else from
    /// [`Self::field_layouts`].
    fn encoder_field_layouts_for(&self, modality: Modality) -> EncoderFieldLayouts {
        match self.hooks(modality) {
            Some(hooks) => (hooks.layouts)(),
            None => EncoderFieldLayouts::from_legacy_fields(self.field_layouts()),
        }
    }

    /// Mirrors the serving engine's per-model `keep_on_cpu=True` marks in `MultiModalFieldConfig`.
    fn keep_on_cpu_keys(&self) -> Vec<String> {
        vec![]
    }

    /// Tensor keys that stay on the CPU for one modality: from [`ModelProcessorSpec::hooks`] for a
    /// hooked modality, else [`Self::keep_on_cpu_keys`].
    fn keep_on_cpu_keys_for(&self, modality: Modality) -> Vec<String> {
        match self.hooks(modality) {
            Some(hooks) => hooks
                .keep_on_cpu
                .iter()
                .map(|key| (*key).to_string())
                .collect(),
            None => self.keep_on_cpu_keys(),
        }
    }

    /// The engine's name for the primary encoder input of one modality; `None` for the usual
    /// `pixel_values` / `audio_features`.
    fn encoder_input_key_for(&self, modality: Modality) -> Option<String> {
        self.hooks(modality)
            .and_then(|hooks| hooks.encoder_input_key.map(str::to_string))
    }

    /// Frame rate to sample a video at when the request names no `fps`: the model's reference
    /// processor default, so token counts match it. `None` keeps the media connector's default.
    fn default_video_sample_fps(&self) -> Option<f64> {
        None
    }

    /// [`Self::default_video_sample_fps`] for a family that reads the rate from the video
    /// processor's config; the default ignores the config.
    fn default_video_sample_fps_with(&self, _config: &PreProcessorConfig) -> Option<f64> {
        self.default_video_sample_fps()
    }

    /// Where a video's sampled frames sit: evenly spread, or one per interval from the start with
    /// the last frame kept, as the model's reference does.
    fn video_frame_sampling(&self) -> FrameSampling {
        FrameSampling::Even
    }

    /// A family sampled by its engine's own video loader keeps that loader's constants here: the
    /// loader reads no processor config.
    fn video_frame_sampling_with(&self, _config: &PreProcessorConfig) -> FrameSampling {
        self.video_frame_sampling()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{
        registry::test_helpers::{test_preprocessed_with_tokens, TestTokenizer},
        types::ImageSize,
    };

    #[test]
    fn encode_plain_maps_the_ids_or_names_the_spec_and_the_text() {
        let config = json!({});
        let encoding = TestTokenizer::new(&[]).with_byte_encoder(1000);
        let metadata = ModelMetadata {
            model_id: "m",
            tokenizer: &encoding,
            config: &config,
        };
        assert_eq!(
            metadata.encode_plain("test", "ab").unwrap(),
            vec![1097 as TokenId, 1098]
        );

        struct NoText;
        impl Tokenizer for NoText {
            fn token_to_id(&self, _: &str) -> Option<u32> {
                None
            }
            fn id_to_token(&self, _: u32) -> Option<String> {
                None
            }
            fn encode_text(&self, _: &str) -> Option<Vec<u32>> {
                None
            }
        }
        let metadata = ModelMetadata {
            model_id: "m",
            tokenizer: &NoText,
            config: &config,
        };
        assert_eq!(
            metadata.encode_plain("test", "<0.2 seconds>").unwrap_err(),
            ModelRegistryError::TextEncodingFailed {
                spec: "test",
                text: "<0.2 seconds>".to_string(),
            }
        );
    }

    struct TestSpec;

    impl ModelProcessorSpec for TestSpec {
        fn name(&self) -> &'static str {
            "test"
        }

        fn matches(&self, _metadata: &ModelMetadata) -> bool {
            true
        }

        fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
            Ok("<image>".to_string())
        }

        fn placeholder_token_id(&self, _metadata: &ModelMetadata) -> RegistryResult<TokenId> {
            Ok(1)
        }

        fn modality_limits(
            &self,
            _metadata: &ModelMetadata,
        ) -> RegistryResult<HashMap<Modality, usize>> {
            Ok(HashMap::from([(Modality::Image, 2), (Modality::Audio, 1)]))
        }

        fn prompt_replacements(
            &self,
            _metadata: &ModelMetadata,
            preprocessed: &PreprocessedEncoderInputs,
        ) -> RegistryResult<Vec<PromptReplacement>> {
            Ok(preprocessed
                .feature_token_counts
                .iter()
                .map(|&count| {
                    PromptReplacement::sequence(Modality::Image, "<image>", vec![1; count])
                })
                .collect())
        }
    }

    fn validate(
        spec: &dyn ModelProcessorSpec,
        requested: &[(Modality, usize)],
    ) -> RegistryResult<()> {
        let tokenizer = TestTokenizer::new(&[]);
        let config = json!({});
        let metadata = ModelMetadata {
            model_id: "test-model",
            tokenizer: &tokenizer,
            config: &config,
        };
        spec.validate_media_request(&metadata, requested)
    }

    #[test]
    fn media_aware_replacements_default_to_the_modality_hook() {
        let tokenizer = TestTokenizer::new(&[]);
        let config = json!({});
        let metadata = ModelMetadata {
            model_id: "test-model",
            tokenizer: &tokenizer,
            config: &config,
        };
        let preprocessed =
            test_preprocessed_with_tokens(&[ImageSize::new(4, 4), ImageSize::new(4, 4)], &[3, 5]);
        let media = vec![
            MediaItemInfo::default(),
            MediaItemInfo {
                video_sampling: Some(VideoSamplingInfo {
                    source_fps: 30.0,
                    frame_indices: vec![0, 15],
                }),
                ..MediaItemInfo::default()
            },
        ];

        let preprocessor_config = PreProcessorConfig::default();
        let with_media = TestSpec
            .prompt_replacements_with_media(
                &metadata,
                &preprocessed,
                Modality::Image,
                &media,
                &preprocessor_config,
            )
            .unwrap();
        let without_media = TestSpec
            .prompt_replacements_for(&metadata, &preprocessed, Modality::Image)
            .unwrap();

        let tokens = |replacements: &[PromptReplacement]| {
            replacements
                .iter()
                .map(|replacement| replacement.tokens.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(tokens(&with_media), vec![vec![1; 3], vec![1; 5]]);
        assert_eq!(tokens(&with_media), tokens(&without_media));
        let unsupported = TestSpec
            .prompt_replacements_with_media(
                &metadata,
                &preprocessed,
                Modality::Video,
                &media,
                &preprocessor_config,
            )
            .unwrap_err();
        assert_eq!(
            unsupported,
            ModelRegistryError::UnsupportedModality {
                spec: "test",
                modality: Modality::Video,
            }
        );
    }

    #[test]
    fn worker_expandable_defaults_to_false() {
        assert!(!TestSpec.worker_expandable(Modality::Image));
        assert!(!TestSpec.worker_expandable(Modality::Video));
    }

    #[test]
    fn language_model_reads_grids_defaults_to_true() {
        assert!(TestSpec.language_model_reads_grids());
    }

    #[test]
    fn validation_accepts_any_declared_modality_subset() {
        assert_eq!(validate(&TestSpec, &[(Modality::Image, 2)]), Ok(()));
        assert_eq!(
            validate(&TestSpec, &[(Modality::Image, 1), (Modality::Audio, 1)]),
            Ok(())
        );
    }

    #[test]
    fn validation_rejects_undeclared_modality() {
        assert_eq!(
            validate(&TestSpec, &[(Modality::Video, 1)]),
            Err(ModelRegistryError::UnsupportedModality {
                spec: "test",
                modality: Modality::Video,
            })
        );
    }

    #[test]
    fn validation_rejects_count_above_limit() {
        assert_eq!(
            validate(&TestSpec, &[(Modality::Image, 3)]),
            Err(ModelRegistryError::ModalityLimitExceeded {
                spec: "test",
                modality: Modality::Image,
                limit: 2,
                requested: 3,
            })
        );
    }

    #[test]
    fn validation_rejects_duplicate_modality_counts() {
        assert_eq!(
            validate(&TestSpec, &[(Modality::Image, 1), (Modality::Image, 1)]),
            Err(ModelRegistryError::DuplicateModality {
                spec: "test",
                modality: Modality::Image,
            })
        );
    }

    #[test]
    fn caller_limit_override_replaces_spec_limit() {
        let tokenizer = TestTokenizer::new(&[]);
        let config = json!({});
        let metadata = ModelMetadata {
            model_id: "test-model",
            tokenizer: &tokenizer,
            config: &config,
        };
        let overrides = HashMap::from([(Modality::Image, 5)]);

        // TestSpec declares Image=2; the caller override wins in both directions.
        assert_eq!(
            TestSpec.validate_media_request_with_limits(
                &metadata,
                &[(Modality::Image, 5)],
                &overrides
            ),
            Ok(())
        );
        assert_eq!(
            TestSpec.validate_media_request_with_limits(
                &metadata,
                &[(Modality::Image, 6)],
                &overrides
            ),
            Err(ModelRegistryError::ModalityLimitExceeded {
                spec: "test",
                modality: Modality::Image,
                limit: 5,
                requested: 6,
            })
        );
        assert_eq!(
            TestSpec.validate_media_request_with_limits(
                &metadata,
                &[(Modality::Audio, 2)],
                &overrides
            ),
            Err(ModelRegistryError::ModalityLimitExceeded {
                spec: "test",
                modality: Modality::Audio,
                limit: 1,
                requested: 2,
            })
        );
    }

    #[test]
    fn limit_override_raises_declared_limit() {
        let limits = HashMap::from([(Modality::Image, 2)]);
        let raise = |modality| (modality == Modality::Image).then_some(5);
        assert_eq!(
            check_media_counts("test", &limits, &[(Modality::Image, 5)], raise),
            Ok(())
        );
        assert_eq!(
            check_media_counts("test", &limits, &[(Modality::Image, 6)], raise),
            Err(ModelRegistryError::ModalityLimitExceeded {
                spec: "test",
                modality: Modality::Image,
                limit: 5,
                requested: 6,
            })
        );
    }

    #[test]
    fn limit_override_does_not_enable_undeclared_modality() {
        let limits = HashMap::from([(Modality::Image, 2)]);
        assert_eq!(
            check_media_counts("test", &limits, &[(Modality::Video, 1)], |_| Some(5)),
            Err(ModelRegistryError::UnsupportedModality {
                spec: "test",
                modality: Modality::Video,
            })
        );
    }

    #[test]
    fn env_count_override_ignores_invalid_and_zero_values() {
        static ZERO: OnceLock<Option<usize>> = OnceLock::new();
        static INVALID: OnceLock<Option<usize>> = OnceLock::new();
        static UNSET: OnceLock<Option<usize>> = OnceLock::new();
        static VALID: OnceLock<Option<usize>> = OnceLock::new();

        std::env::set_var("SMG_TEST_MAX_COUNT_ZERO", "0");
        std::env::set_var("SMG_TEST_MAX_COUNT_INVALID", "ten");
        std::env::set_var("SMG_TEST_MAX_COUNT_VALID", "20");

        assert_eq!(env_count_override(&ZERO, "SMG_TEST_MAX_COUNT_ZERO"), None);
        assert_eq!(
            env_count_override(&INVALID, "SMG_TEST_MAX_COUNT_INVALID"),
            None
        );
        assert_eq!(env_count_override(&UNSET, "SMG_TEST_MAX_COUNT_UNSET"), None);
        assert_eq!(
            env_count_override(&VALID, "SMG_TEST_MAX_COUNT_VALID"),
            Some(20)
        );
    }

    struct HookedSpec;

    impl ModelProcessorSpec for HookedSpec {
        fn name(&self) -> &'static str {
            "hooked"
        }

        fn matches(&self, _metadata: &ModelMetadata) -> bool {
            true
        }

        fn hooks(&self, modality: Modality) -> Option<ModalityHooks> {
            match modality {
                Modality::Video => Some(ModalityHooks {
                    placeholder: |_| Ok("<video>".to_string()),
                    placeholder_id: |_| Ok(7),
                    replacements: |_, preprocessed, media, config| {
                        Ok(vec![PromptReplacement::sequence(
                            Modality::Video,
                            "<video>",
                            vec![
                                preprocessed.feature_token_counts.len() as TokenId,
                                media.len() as TokenId,
                                config.temporal_patch_size.unwrap_or(0) as TokenId,
                            ],
                        )])
                    },
                    layouts: || {
                        EncoderFieldLayouts::new(FieldLayout::flat("frames"), HashMap::new())
                    },
                    keep_on_cpu: &["frames"],
                    encoder_input_key: Some("pixel_values_videos"),
                    worker_expandable: true,
                }),
                _ => None,
            }
        }

        fn placeholder_token(&self, _metadata: &ModelMetadata) -> RegistryResult<String> {
            Ok("<image>".to_string())
        }

        fn placeholder_token_id(&self, _metadata: &ModelMetadata) -> RegistryResult<TokenId> {
            Ok(1)
        }

        fn modality_limits(
            &self,
            _metadata: &ModelMetadata,
        ) -> RegistryResult<HashMap<Modality, usize>> {
            Ok(HashMap::from([(Modality::Image, 1), (Modality::Video, 1)]))
        }

        fn prompt_replacements(
            &self,
            _metadata: &ModelMetadata,
            preprocessed: &PreprocessedEncoderInputs,
        ) -> RegistryResult<Vec<PromptReplacement>> {
            Ok(vec![PromptReplacement::sequence(
                Modality::Image,
                "<image>",
                vec![1; preprocessed.feature_token_counts.len()],
            )])
        }
    }

    #[test]
    fn hooks_drive_the_per_modality_methods_and_the_defaults_stand_without_them() {
        let tokenizer = TestTokenizer::new(&[]);
        let config = json!({});
        let metadata = ModelMetadata {
            model_id: "hooked",
            tokenizer: &tokenizer,
            config: &config,
        };
        let spec = HookedSpec;
        let preprocessed = test_preprocessed_with_tokens(&[ImageSize::new(8, 8); 2], &[4, 4]);

        assert_eq!(
            spec.placeholder_token_for(&metadata, Modality::Video)
                .unwrap(),
            "<video>"
        );
        assert_eq!(
            spec.placeholder_token_id_for(&metadata, Modality::Video)
                .unwrap(),
            7
        );
        assert!(spec.worker_expandable(Modality::Video));
        assert_eq!(
            spec.encoder_field_layouts_for(Modality::Video)
                .encoder_input,
            FieldLayout::flat("frames")
        );
        assert_eq!(spec.keep_on_cpu_keys_for(Modality::Video), ["frames"]);
        assert_eq!(
            spec.encoder_input_key_for(Modality::Video).as_deref(),
            Some("pixel_values_videos")
        );
        let plain = spec
            .prompt_replacements_for(&metadata, &preprocessed, Modality::Video)
            .unwrap();
        assert_eq!(plain[0].tokens, [2, 0, 0]);
        let with_media = spec
            .prompt_replacements_with_media(
                &metadata,
                &preprocessed,
                Modality::Video,
                &[MediaItemInfo::default(), MediaItemInfo::default()],
                &PreProcessorConfig {
                    temporal_patch_size: Some(4),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(with_media[0].tokens, [2, 2, 4]);

        assert_eq!(
            spec.placeholder_token_for(&metadata, Modality::Image)
                .unwrap(),
            "<image>"
        );
        assert_eq!(
            spec.placeholder_token_id_for(&metadata, Modality::Image)
                .unwrap(),
            1
        );
        assert!(!spec.worker_expandable(Modality::Image));
        assert_eq!(
            spec.encoder_field_layouts_for(Modality::Image),
            EncoderFieldLayouts::from_legacy_fields(spec.field_layouts())
        );
        assert!(spec.keep_on_cpu_keys_for(Modality::Image).is_empty());
        assert_eq!(spec.encoder_input_key_for(Modality::Image), None);
        assert_eq!(
            spec.prompt_replacements_with_media(
                &metadata,
                &preprocessed,
                Modality::Image,
                &[],
                &PreProcessorConfig::default(),
            )
            .unwrap()[0]
                .tokens,
            [1, 1]
        );
        for modality in [Modality::Audio, Modality::ImageEmbeds] {
            assert!(matches!(
                spec.placeholder_token_for(&metadata, modality),
                Err(ModelRegistryError::UnsupportedModality { spec: "hooked", .. })
            ));
            assert!(matches!(
                spec.prompt_replacements_for(&metadata, &preprocessed, modality),
                Err(ModelRegistryError::UnsupportedModality { spec: "hooked", .. })
            ));
        }
    }

    #[test]
    fn config_token_id_reads_the_field_or_names_it_in_the_error() {
        let config = json!({ "image_token_id": 151655 });
        let encoding = TestTokenizer::new(&[]);
        let metadata = ModelMetadata {
            model_id: "m",
            tokenizer: &encoding,
            config: &config,
        };
        assert_eq!(metadata.config_token_id("image_token_id").unwrap(), 151655);
        assert_eq!(
            metadata.config_token_id("video_token_id").unwrap_err(),
            ModelRegistryError::MissingConfigField {
                field: "video_token_id".to_string(),
            }
        );
    }

    fn image_token_id_of(config: &Value) -> RegistryResult<TokenId> {
        let encoding = TestTokenizer::new(&[]);
        ModelMetadata {
            model_id: "m",
            tokenizer: &encoding,
            config,
        }
        .config_token_id("image_token_id")
    }

    fn invalid_image_token_id_reason(config: &Value) -> String {
        match image_token_id_of(config).unwrap_err() {
            ModelRegistryError::InvalidConfigField { field, reason } => {
                assert_eq!(field, "image_token_id");
                reason
            }
            other => panic!("expected InvalidConfigField, got {other:?}"),
        }
    }

    #[test]
    fn a_null_token_id_is_missing_not_invalid() {
        assert_eq!(
            image_token_id_of(&json!({ "image_token_id": null })).unwrap_err(),
            image_token_id_of(&json!({})).unwrap_err()
        );
    }

    #[test]
    fn a_negative_token_id_is_invalid_not_missing() {
        let reason = invalid_image_token_id_reason(&json!({ "image_token_id": -1 }));
        assert!(reason.contains("found -1"), "{reason}");
    }

    #[test]
    fn a_fractional_token_id_is_invalid_not_missing() {
        let reason = invalid_image_token_id_reason(&json!({ "image_token_id": 151655.0 }));
        assert!(reason.contains("found 151655.0"), "{reason}");
    }

    #[test]
    fn a_quoted_token_id_is_invalid_not_missing() {
        let reason = invalid_image_token_id_reason(&json!({ "image_token_id": "151655" }));
        assert!(reason.contains("found \"151655\""), "{reason}");
    }

    #[test]
    fn a_token_id_above_the_id_range_is_invalid() {
        let above = i64::from(TokenId::MAX) + 1;
        let reason = invalid_image_token_id_reason(&json!({ "image_token_id": above }));
        assert!(reason.contains("2147483648"), "{reason}");
        assert!(reason.contains("(at most 2147483647)"), "{reason}");
        let reason =
            invalid_image_token_id_reason(&json!({ "image_token_id": u64::from(u32::MAX) + 1 }));
        assert!(reason.contains("4294967296"), "{reason}");
        assert_eq!(
            image_token_id_of(&json!({ "image_token_id": TokenId::MAX })).unwrap(),
            TokenId::MAX
        );
    }
}
