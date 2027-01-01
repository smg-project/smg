//! Muse Spark and Muse Glimmer: the reference processors rewrite each `<|patch|>`, `<|video|>` and
//! `<|audio|>` anchor in place, and the anchor is also the fill token, so every replacement
//! declares its feature ranges.

use std::collections::HashMap;

use serde_json::Value;

use crate::{
    audio::{
        AudioPreProcessor, MuseSparkAudioConfigError, MuseSparkAudioProcessor,
        MUSE_SPARK_SAMPLES_PER_AUDIO_KEY,
    },
    encoder_inputs::{ModelSpecificValue, PreprocessedEncoderInputs},
    media::FrameSampling,
    registry::{
        EncoderInputFormat, MediaItemInfo, MediaPartOrder, ModalityHooks, ModelMetadata,
        ModelProcessorSpec, ModelRegistryError, RegistryResult,
    },
    types::{
        EncoderFieldLayouts, FieldLayout, Modality, PlaceholderRange, PromptReplacement, TokenId,
        VideoSamplingInfo,
    },
    vision::{
        processors::{
            muse_spark::{MuseSparkVisionSettings, DEFAULT_TEMPORAL_PATCH_SIZE},
            MuseSparkVisionProcessor,
        },
        PreProcessorConfig, VisionPreProcessor,
    },
};

const MODEL_TYPES: [&str; 2] = ["muse_spark", "muse_glimmer"];
const ARCHITECTURES: [&str; 2] = [
    "MuseSparkForConditionalGeneration",
    "MuseGlimmerForConditionalGeneration",
];
const IMAGE_START: &str = "<|image_start|>";
const IMAGE_END: &str = "<|image_end|>";
const VIDEO_START: &str = "<|vid_start|>";
const VIDEO_END: &str = "<|vid_end|>";
const VIDEO_SEPARATOR: &str = "<|vid_frame_separator|>";
const AUDIO_START: &str = "<|soft_audio_start|>";
const AUDIO_END: &str = "<|soft_audio_end|>";
/// The reference video processor class's frame budget (`num_frames`); the
/// released checkpoints raise it in their processor config.
const DEFAULT_VIDEO_FRAMES: usize = 96;
const DEFAULT_VIDEO_FPS: f64 = 2.0;
/// The reference video processor class's stamp (`frame_timestamp_format`);
/// the released checkpoints write two decimals.
const DEFAULT_FRAME_TIMESTAMP_FORMAT: &str = "Time: {timestamp:.1f}s";

pub(super) struct MuseSparkSpec;

impl MuseSparkSpec {
    fn token_for(metadata: &ModelMetadata, field: &str) -> RegistryResult<String> {
        let id = metadata.config_token_id(field)?;
        metadata
            .tokenizer
            .id_to_token(id as u32)
            .ok_or_else(|| ModelRegistryError::TokenNotFound {
                token: format!("{field}:{id}"),
            })
    }

    fn unsupported(modality: Modality) -> ModelRegistryError {
        ModelRegistryError::unsupported("muse_spark", modality)
    }

    fn token_counts(preprocessed: &PreprocessedEncoderInputs) -> RegistryResult<&[usize]> {
        if preprocessed.feature_token_counts.is_empty() {
            return Err(ModelRegistryError::InvalidPreprocessedField {
                field: "feature_token_counts".to_string(),
            });
        }
        Ok(&preprocessed.feature_token_counts)
    }

    fn has_audio_tower(config: &Value) -> bool {
        config.get("audio_config").is_some_and(|c| !c.is_null())
            && config.get("audio_token_id").is_some_and(|c| !c.is_null())
    }

    fn audio_config_error(error: MuseSparkAudioConfigError) -> ModelRegistryError {
        match error {
            MuseSparkAudioConfigError::Invalid { field, reason } => {
                ModelRegistryError::InvalidConfigField { field, reason }
            }
        }
    }

    fn audio_replacements(
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let placeholder = Self::token_for(metadata, "audio_token_id")?;
        let audio = metadata.config_token_id("audio_token_id")?;
        let start = metadata.token_id(AUDIO_START)?;
        let end = metadata.token_id(AUDIO_END)?;
        Self::token_counts(preprocessed)?
            .iter()
            .map(|&count| {
                if count == 0 {
                    return Err(ModelRegistryError::InvalidPreprocessedField {
                        field: "feature_token_counts".to_string(),
                    });
                }
                let mut tokens = Vec::with_capacity(count + 2);
                tokens.push(start);
                tokens.extend(std::iter::repeat_n(audio, count));
                tokens.push(end);
                Ok(
                    PromptReplacement::sequence(Modality::Audio, &placeholder, tokens)
                        .with_feature_span(1, count),
                )
            })
            .collect()
    }

    fn image_replacements(
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let placeholder = Self::token_for(metadata, "image_token_id")?;
        let patch = metadata.config_token_id("image_token_id")?;
        let start = metadata.token_id(IMAGE_START)?;
        let end = metadata.token_id(IMAGE_END)?;
        Self::token_counts(preprocessed)?
            .iter()
            .map(|&count| {
                if count == 0 {
                    return Err(ModelRegistryError::InvalidPreprocessedField {
                        field: "feature_token_counts".to_string(),
                    });
                }
                let mut tokens = Vec::with_capacity(count + 2);
                tokens.push(start);
                tokens.extend(std::iter::repeat_n(patch, count));
                tokens.push(end);
                Ok(
                    PromptReplacement::sequence(Modality::Image, &placeholder, tokens)
                        .with_feature_span(1, count),
                )
            })
            .collect()
    }

    fn video_grid(
        preprocessed: &PreprocessedEncoderInputs,
        item: usize,
    ) -> RegistryResult<[usize; 3]> {
        let invalid = || ModelRegistryError::InvalidPreprocessedField {
            field: "video_grid_thw".to_string(),
        };
        match preprocessed.model_specific.get("video_grid_thw") {
            Some(ModelSpecificValue::IntTensor { data, shape })
                if shape.len() == 2 && shape[1] == 3 && data.len() == shape[0] * 3 =>
            {
                let row = data.get(item * 3..item * 3 + 3).ok_or_else(invalid)?;
                let dim = |value: i64| usize::try_from(value).map_err(|_| invalid());
                Ok([dim(row[0])?, dim(row[1])?, dim(row[2])?])
            }
            _ => Err(invalid()),
        }
    }

    /// Each group is stamped with its first frame's time (`source index / source fps`), the last
    /// stamp repeated for unfilled groups; without the decoder's record frames are taken as evenly
    /// spaced at `sample_fps`.
    fn group_timestamps(
        sampling: Option<&VideoSamplingInfo>,
        groups: usize,
        temporal_patch_size: usize,
        sample_fps: f64,
        frame_count: Option<usize>,
    ) -> Vec<f64> {
        let step = temporal_patch_size.max(1);
        let mut stamps: Vec<f64> = match sampling.filter(|sampling| {
            sampling.source_fps.is_finite()
                && sampling.source_fps > 0.0
                && !sampling.frame_indices.is_empty()
        }) {
            Some(sampling) => sampling
                .frame_indices
                .iter()
                .step_by(step)
                .take(groups)
                .map(|&index| index as f64 / sampling.source_fps)
                .collect(),
            None => {
                let last = frame_count.and_then(|count| count.checked_sub(1));
                (0..groups)
                    .map(|group| {
                        let frame = group * step;
                        let frame = last.map_or(frame, |last| frame.min(last));
                        frame as f64 / sample_fps
                    })
                    .collect()
            }
        };
        while stamps.len() < groups {
            stamps.push(stamps.last().copied().unwrap_or(0.0));
        }
        stamps
    }

    /// `{timestamp:.Nf}` rounds half to even on the exact binary value, as Python does; a bare
    /// `{timestamp}` writes the float's shortest repr.
    fn format_timestamp(format: &str, seconds: f64) -> RegistryResult<String> {
        let invalid = |reason: &str| ModelRegistryError::InvalidConfigField {
            field: "frame_timestamp_format".to_string(),
            reason: reason.to_string(),
        };
        let (prefix, rest) = format
            .split_once("{timestamp")
            .ok_or_else(|| invalid("no {timestamp} field"))?;
        let (spec, suffix) = rest
            .split_once('}')
            .ok_or_else(|| invalid("unterminated {timestamp} field"))?;
        if prefix.contains('{') || suffix.contains('{') {
            return Err(invalid("only one {timestamp} field is supported"));
        }
        let rendered = if spec.is_empty() {
            format!("{seconds:?}")
        } else {
            let decimals = spec
                .strip_prefix(":.")
                .and_then(|spec| spec.strip_suffix('f'))
                .and_then(|digits| digits.parse::<usize>().ok())
                .ok_or_else(|| invalid("only {timestamp:.Nf} and {timestamp} are supported"))?;
            format!("{seconds:.decimals$}")
        };
        Ok(format!("{prefix}{rendered}{suffix}"))
    }

    fn video_replacements(
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        media: &[MediaItemInfo],
        config: &PreProcessorConfig,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        let placeholder = Self::token_for(metadata, "video_token_id")?;
        let video = metadata.config_token_id("video_token_id")?;
        let start = metadata.token_id(VIDEO_START)?;
        let end = metadata.token_id(VIDEO_END)?;
        let separator = metadata.token_id(VIDEO_SEPARATOR)?;
        let settings = MuseSparkVisionSettings::for_video(config);
        let temporal = settings.temporal_patch_size;
        let sample_fps = config
            .get_extra::<f64>("fps")
            .filter(|fps| fps.is_finite() && *fps > 0.0)
            .unwrap_or(DEFAULT_VIDEO_FPS);
        let format = config
            .get_extra::<String>("frame_timestamp_format")
            .unwrap_or_else(|| DEFAULT_FRAME_TIMESTAMP_FORMAT.to_string());
        Self::token_counts(preprocessed)?
            .iter()
            .enumerate()
            .map(|(item, &total)| {
                let [groups, grid_h, grid_w] = Self::video_grid(preprocessed, item)?;
                let per_group = grid_h * grid_w / settings.patches_per_token();
                if groups == 0 || per_group == 0 || total != groups * per_group {
                    return Err(ModelRegistryError::InvalidPreprocessedField {
                        field: "video_grid_thw".to_string(),
                    });
                }
                let item_fps = media
                    .get(item)
                    .and_then(|info| info.video_sample_fps)
                    .filter(|fps| fps.is_finite() && *fps > 0.0)
                    .unwrap_or(sample_fps);
                let stamps = Self::group_timestamps(
                    media
                        .get(item)
                        .and_then(|info| info.video_sampling.as_ref()),
                    groups,
                    temporal,
                    item_fps,
                    media.get(item).and_then(|info| info.video_frame_count),
                );
                let mut tokens = vec![start];
                let mut ranges = Vec::with_capacity(groups);
                for (group, &seconds) in stamps.iter().enumerate() {
                    let stamp = Self::format_timestamp(&format, seconds)?;
                    tokens.extend(metadata.encode_plain("muse_spark", &stamp)?);
                    ranges.push(PlaceholderRange {
                        offset: tokens.len(),
                        length: per_group,
                    });
                    tokens.extend(std::iter::repeat_n(video, per_group));
                    tokens.push(if group + 1 < groups { separator } else { end });
                }
                Ok(
                    PromptReplacement::sequence(Modality::Video, &placeholder, tokens)
                        .with_feature_ranges(ranges),
                )
            })
            .collect()
    }
}

impl ModelProcessorSpec for MuseSparkSpec {
    fn name(&self) -> &'static str {
        "muse_spark"
    }

    fn matches(&self, metadata: &ModelMetadata) -> bool {
        if metadata
            .config_model_type()
            .is_some_and(|model_type| MODEL_TYPES.contains(&model_type))
        {
            return true;
        }
        if metadata
            .config
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|architectures| {
                architectures
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|arch| ARCHITECTURES.contains(&arch))
            })
        {
            return true;
        }
        let id = metadata.model_id.to_ascii_lowercase().replace('_', "-");
        id.contains("muse-spark") || id.contains("muse-glimmer")
    }

    /// The family's renderer is positional: a string template gets the media parts where the
    /// request put them.
    fn media_part_order(&self) -> MediaPartOrder {
        MediaPartOrder::Authored
    }

    fn encoder_input_format(&self) -> EncoderInputFormat {
        EncoderInputFormat::Packed
    }

    /// Audio travels as the clip's padded samples, `[samples, 1]` rows flat over the batch and
    /// sliced per clip by `samples_per_audio`.
    fn hooks(&self, modality: Modality) -> Option<ModalityHooks> {
        match modality {
            Modality::Image => Some(ModalityHooks {
                placeholder: |metadata| Self::token_for(metadata, "image_token_id"),
                placeholder_id: |metadata| metadata.config_token_id("image_token_id"),
                replacements: |metadata, preprocessed, _, _| {
                    Self::image_replacements(metadata, preprocessed)
                },
                layouts: || {
                    EncoderFieldLayouts::new(
                        FieldLayout::flat("patches_per_image"),
                        HashMap::from([
                            ("image_grid_thw".to_string(), FieldLayout::Batched),
                            ("patches_per_image".to_string(), FieldLayout::Batched),
                        ]),
                    )
                },
                keep_on_cpu: &["image_grid_thw"],
                encoder_input_key: None,
                worker_expandable: false,
            }),
            Modality::Video => Some(ModalityHooks {
                placeholder: |metadata| Self::token_for(metadata, "video_token_id"),
                placeholder_id: |metadata| metadata.config_token_id("video_token_id"),
                replacements: Self::video_replacements,
                layouts: || {
                    EncoderFieldLayouts::new(
                        FieldLayout::flat("patches_per_video"),
                        HashMap::from([
                            ("video_grid_thw".to_string(), FieldLayout::Batched),
                            ("patches_per_video".to_string(), FieldLayout::Batched),
                        ]),
                    )
                },
                keep_on_cpu: &["video_grid_thw"],
                encoder_input_key: None,
                worker_expandable: false,
            }),
            Modality::Audio => Some(ModalityHooks {
                placeholder: |metadata| Self::token_for(metadata, "audio_token_id"),
                placeholder_id: |metadata| metadata.config_token_id("audio_token_id"),
                replacements: |metadata, preprocessed, _, _| {
                    Self::audio_replacements(metadata, preprocessed)
                },
                layouts: || {
                    EncoderFieldLayouts::new(
                        FieldLayout::flat(MUSE_SPARK_SAMPLES_PER_AUDIO_KEY),
                        HashMap::from([(
                            MUSE_SPARK_SAMPLES_PER_AUDIO_KEY.to_string(),
                            FieldLayout::Batched,
                        )]),
                    )
                },
                keep_on_cpu: &[],
                encoder_input_key: None,
                worker_expandable: false,
            }),
            Modality::ImageEmbeds => None,
        }
    }

    fn placeholder_token(&self, metadata: &ModelMetadata) -> RegistryResult<String> {
        self.placeholder_token_for(metadata, Modality::Image)
    }

    fn placeholder_token_id(&self, metadata: &ModelMetadata) -> RegistryResult<TokenId> {
        self.placeholder_token_id_for(metadata, Modality::Image)
    }

    /// `usize::MAX` declares the modality without a bound of the spec's, so the effective limit is
    /// the engine's advertised one, else the deployment's.
    fn modality_limits(
        &self,
        metadata: &ModelMetadata,
    ) -> RegistryResult<HashMap<Modality, usize>> {
        let mut limits = HashMap::new();
        if metadata.config_u32(&["image_token_id"]).is_some() {
            limits.insert(Modality::Image, usize::MAX);
        }
        if metadata.config_u32(&["video_token_id"]).is_some() {
            limits.insert(Modality::Video, usize::MAX);
        }
        if Self::has_audio_tower(metadata.config) {
            limits.insert(Modality::Audio, usize::MAX);
        }
        Ok(limits)
    }

    fn vision_processor(
        &self,
        _model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
        modality: Modality,
    ) -> RegistryResult<Box<dyn VisionPreProcessor>> {
        match modality {
            Modality::Image | Modality::Video => {
                if modality == Modality::Video {
                    MuseSparkVisionSettings::video_pool_factor(preprocessor_config).map_err(
                        |reason| ModelRegistryError::InvalidPreprocessorConfig {
                            spec: self.name(),
                            modality,
                            reason,
                        },
                    )?;
                }
                Ok(Box::new(
                    MuseSparkVisionProcessor::from_preprocessor_config(preprocessor_config),
                ))
            }
            _ => Err(ModelRegistryError::unsupported(self.name(), modality)),
        }
    }

    fn audio_processor(
        &self,
        model_config: &Value,
        preprocessor_config: &PreProcessorConfig,
    ) -> RegistryResult<Option<Box<dyn AudioPreProcessor>>> {
        if !Self::has_audio_tower(model_config) {
            return Ok(None);
        }
        let processor = MuseSparkAudioProcessor::from_configs(model_config, preprocessor_config)
            .map_err(Self::audio_config_error)?;
        Ok(Some(Box::new(processor)))
    }

    fn prompt_replacements(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        self.prompt_replacements_for(metadata, preprocessed, Modality::Image)
    }

    fn prompt_replacements_for(
        &self,
        metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        modality: Modality,
    ) -> RegistryResult<Vec<PromptReplacement>> {
        match self.hooks(modality) {
            Some(hooks) => {
                (hooks.replacements)(metadata, preprocessed, &[], &PreProcessorConfig::default())
            }
            None => Err(Self::unsupported(modality)),
        }
    }

    fn video_timestamps(
        &self,
        _metadata: &ModelMetadata,
        preprocessed: &PreprocessedEncoderInputs,
        media: &[MediaItemInfo],
        preprocessor_config: &PreProcessorConfig,
    ) -> RegistryResult<Option<Vec<Option<Vec<f64>>>>> {
        let counts = Self::token_counts(preprocessed)?;
        let temporal = preprocessor_config
            .temporal_patch_size
            .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE)
            .max(1);
        let default_fps = preprocessor_config
            .get_extra::<f64>("fps")
            .filter(|fps| fps.is_finite() && *fps > 0.0)
            .unwrap_or(DEFAULT_VIDEO_FPS);
        let mut timestamps = Vec::with_capacity(counts.len());
        for item in 0..counts.len() {
            let [groups, _, _] = Self::video_grid(preprocessed, item)?;
            if groups == 0 {
                return Err(ModelRegistryError::InvalidPreprocessedField {
                    field: "video_grid_thw".to_string(),
                });
            }
            let info = media.get(item);
            let sample_fps = info
                .and_then(|info| info.video_sample_fps)
                .filter(|fps| fps.is_finite() && *fps > 0.0)
                .unwrap_or(default_fps);
            timestamps.push(Some(Self::group_timestamps(
                info.and_then(|info| info.video_sampling.as_ref()),
                groups,
                temporal,
                sample_fps,
                info.and_then(|info| info.video_frame_count),
            )));
        }
        Ok(Some(timestamps))
    }

    fn default_video_sample_fps(&self) -> Option<f64> {
        Some(DEFAULT_VIDEO_FPS)
    }

    fn default_video_sample_fps_with(&self, config: &PreProcessorConfig) -> Option<f64> {
        Some(
            config
                .get_extra::<f64>("fps")
                .filter(|fps| fps.is_finite() && *fps > 0.0)
                .unwrap_or(DEFAULT_VIDEO_FPS),
        )
    }

    /// The reference video processor's `sample_frames`: `trunc(duration x fps)` frames, at most
    /// `num_frames`, in temporal groups, at torch's linspace positions.
    fn video_frame_sampling(&self) -> FrameSampling {
        FrameSampling::TemporalGroups {
            frame_factor: DEFAULT_TEMPORAL_PATCH_SIZE,
            max_frames: DEFAULT_VIDEO_FRAMES,
        }
    }

    fn video_frame_sampling_with(&self, config: &PreProcessorConfig) -> FrameSampling {
        FrameSampling::TemporalGroups {
            frame_factor: config
                .temporal_patch_size
                .unwrap_or(DEFAULT_TEMPORAL_PATCH_SIZE)
                .max(1),
            max_frames: config
                .get_extra::<usize>("num_frames")
                .filter(|frames| *frames > 0)
                .unwrap_or(DEFAULT_VIDEO_FRAMES),
        }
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

    const PATCH_ID: u32 = 200_092;
    const VIDEO_ID: u32 = 200_091;
    const IMAGE_START_ID: u32 = 200_080;
    const IMAGE_END_ID: u32 = 200_081;
    const VIDEO_START_ID: u32 = 200_082;
    const VIDEO_END_ID: u32 = 200_083;
    const VIDEO_SEPARATOR_ID: u32 = 200_087;
    const AUDIO_ID: u32 = 200_038;
    const AUDIO_START_ID: u32 = 201_463;
    const AUDIO_END_ID: u32 = 201_464;
    const TEXT_BASE: u32 = 1000;

    fn tokenizer() -> TestTokenizer {
        TestTokenizer::new(&[
            ("<|patch|>", PATCH_ID),
            ("<|video|>", VIDEO_ID),
            ("<|audio|>", AUDIO_ID),
            (IMAGE_START, IMAGE_START_ID),
            (IMAGE_END, IMAGE_END_ID),
            (VIDEO_START, VIDEO_START_ID),
            (VIDEO_END, VIDEO_END_ID),
            (VIDEO_SEPARATOR, VIDEO_SEPARATOR_ID),
            (AUDIO_START, AUDIO_START_ID),
            (AUDIO_END, AUDIO_END_ID),
        ])
        .with_byte_encoder(TEXT_BASE)
    }

    fn config() -> Value {
        json!({
            "model_type": "muse_spark",
            "architectures": ["MuseSparkForConditionalGeneration"],
            "image_token_id": PATCH_ID,
            "video_token_id": VIDEO_ID,
            "audio_token_id": AUDIO_ID,
            "audio_config": {"model_type": "muse_spark_audio", "patch_sizes": [16, 6, 5, 4]},
        })
    }

    fn metadata<'a>(tokenizer: &'a TestTokenizer, config: &'a Value) -> ModelMetadata<'a> {
        ModelMetadata {
            model_id: "/models/local-checkpoint",
            tokenizer,
            config,
        }
    }

    fn stamp(text: &str) -> Vec<TokenId> {
        text.bytes()
            .map(|byte| (TEXT_BASE + u32::from(byte)) as TokenId)
            .collect()
    }

    fn stamps(replacement: &PromptReplacement) -> String {
        let text: Vec<u8> = replacement
            .tokens
            .iter()
            .filter_map(|&token| u8::try_from(token - TEXT_BASE as TokenId).ok())
            .collect();
        String::from_utf8(text).unwrap()
    }

    fn video_config() -> PreProcessorConfig {
        PreProcessorConfig::from_json(
            r#"{"patch_size": 14, "merge_size": 2, "temporal_patch_size": 2, "fps": 2.0,
                "num_frames": 600, "max_video_frame_tokens": 256,
                "frame_timestamp_format": "Time: {timestamp:.2f}s"}"#,
        )
        .unwrap()
    }

    fn video(groups: usize, tokens: usize) -> PreprocessedEncoderInputs {
        test_preprocessed_with_tokens(&[ImageSize::new(56, 56)], &[tokens]).with_extra(
            "video_grid_thw",
            ModelSpecificValue::int_2d(vec![groups as i64, 4, 4], 1, 3),
        )
    }

    fn sampled(source_fps: f64, frame_indices: Vec<usize>) -> [MediaItemInfo; 1] {
        [MediaItemInfo {
            video_sampling: Some(VideoSamplingInfo {
                source_fps,
                frame_indices,
            }),
            ..MediaItemInfo::default()
        }]
    }

    #[test]
    fn the_registry_resolves_the_family_by_model_type_architecture_or_id() {
        let tokenizer = tokenizer();
        let registry = ModelRegistry::new();
        let by_type = config();
        assert_eq!(
            registry
                .lookup(&metadata(&tokenizer, &by_type))
                .unwrap()
                .name(),
            "muse_spark"
        );
        let by_architecture = json!({"architectures": ["MuseSparkForConditionalGeneration"]});
        assert_eq!(
            registry
                .lookup(&metadata(&tokenizer, &by_architecture))
                .unwrap()
                .name(),
            "muse_spark"
        );
        let by_id = ModelMetadata {
            model_id: "meta-models/Muse-Spark-open-816B-A42B-NVFP4",
            tokenizer: &tokenizer,
            config: &json!({}),
        };
        assert_eq!(registry.lookup(&by_id).unwrap().name(), "muse_spark");
        let other = ModelMetadata {
            model_id: "some/other-model",
            tokenizer: &tokenizer,
            config: &json!({"model_type": "llama"}),
        };
        assert!(!MuseSparkSpec.matches(&other));
    }

    #[test]
    fn muse_glimmer_takes_its_images_and_videos_through_the_family() {
        let tokenizer = tokenizer();
        let config = json!({
            "model_type": "muse_glimmer",
            "image_token_id": PATCH_ID,
            "video_token_id": VIDEO_ID,
        });
        let by_type = metadata(&tokenizer, &config);
        let registry = ModelRegistry::new();
        assert_eq!(registry.lookup(&by_type).unwrap().name(), "muse_spark");
        assert_eq!(
            MuseSparkSpec.modality_limits(&by_type).unwrap(),
            HashMap::from([(Modality::Image, usize::MAX), (Modality::Video, usize::MAX),])
        );
        let by_architecture = json!({"architectures": ["MuseGlimmerForConditionalGeneration"]});
        assert!(MuseSparkSpec.matches(&metadata(&tokenizer, &by_architecture)));
        let by_id = ModelMetadata {
            model_id: "meta-models/Muse-Glimmer-1.5-30B",
            tokenizer: &tokenizer,
            config: &json!({}),
        };
        assert!(MuseSparkSpec.matches(&by_id));

        // 1.5 averages 2 x 2 merged tokens of a video into one.
        let compressed =
            PreProcessorConfig::from_json(r#"{"video_compression_ratio": 4}"#).unwrap();
        let replacements = MuseSparkSpec
            .prompt_replacements_with_media(
                &by_type,
                &video(2, 2),
                Modality::Video,
                &sampled(30.0, vec![0, 15, 30, 45]),
                &compressed,
            )
            .unwrap();
        let ranges = replacements[0].feature_ranges.as_ref().unwrap();
        assert!(ranges.len() == 2 && ranges.iter().all(|range| range.length == 1));
    }

    #[test]
    fn a_video_compression_ratio_must_be_a_positive_perfect_square() {
        let build = |ratio: &Value, modality| {
            let config =
                PreProcessorConfig::from_value(json!({"video_compression_ratio": ratio})).unwrap();
            MuseSparkSpec.vision_processor(&json!({}), &config, modality)
        };
        for ratio in [json!(1), json!(4), json!(4.0), json!(16)] {
            assert!(build(&ratio, Modality::Video).is_ok(), "{ratio}");
        }
        for ratio in [
            json!(0),
            json!(2),
            json!(8),
            json!(-4),
            json!(2.5),
            json!("4"),
        ] {
            assert!(
                matches!(
                    build(&ratio, Modality::Video),
                    Err(ModelRegistryError::InvalidPreprocessorConfig { reason, .. })
                        if reason.contains("positive perfect square")
                ),
                "{ratio}"
            );
            assert!(build(&ratio, Modality::Image).is_ok(), "{ratio}: unused");
        }
    }

    #[test]
    fn spec_facts() {
        let spec = MuseSparkSpec;
        assert_eq!(spec.media_part_order(), MediaPartOrder::Authored);
        assert_eq!(spec.encoder_input_format(), EncoderInputFormat::Packed);
        for modality in [Modality::Image, Modality::Video] {
            assert!(!spec.worker_expandable(modality));
            assert_eq!(spec.rendered_marker_for(modality), None);
        }
        assert_eq!(spec.default_video_sample_fps(), Some(2.0));
        assert_eq!(
            spec.video_frame_sampling(),
            FrameSampling::TemporalGroups {
                frame_factor: 2,
                max_frames: 96
            }
        );
        let config = video_config();
        assert_eq!(
            spec.video_frame_sampling_with(&config),
            FrameSampling::TemporalGroups {
                frame_factor: 2,
                max_frames: 600
            }
        );
        assert_eq!(spec.default_video_sample_fps_with(&config), Some(2.0));
        assert_eq!(
            spec.default_video_sample_fps_with(&PreProcessorConfig::default()),
            Some(2.0)
        );
        // A config rate reaches the sampler as the double the reference reads,
        // never narrowed to binary32 on the way.
        let non_dyadic = PreProcessorConfig::from_json(r#"{"fps":0.3}"#).unwrap();
        assert_eq!(spec.default_video_sample_fps_with(&non_dyadic), Some(0.3));
        let image = spec.encoder_field_layouts_for(Modality::Image);
        assert_eq!(image.encoder_input, FieldLayout::flat("patches_per_image"));
        assert_eq!(
            image.model_specific.get("image_grid_thw"),
            Some(&FieldLayout::Batched)
        );
        let video = spec.encoder_field_layouts_for(Modality::Video);
        assert_eq!(video.encoder_input, FieldLayout::flat("patches_per_video"));
        assert_eq!(
            video.model_specific.get("video_grid_thw"),
            Some(&FieldLayout::Batched)
        );
        assert!(!video.model_specific.contains_key("patches_per_image"));
        assert_eq!(
            spec.keep_on_cpu_keys_for(Modality::Image),
            ["image_grid_thw"]
        );
        assert_eq!(
            spec.keep_on_cpu_keys_for(Modality::Video),
            ["video_grid_thw"]
        );
        assert_eq!(spec.encoder_input_key_for(Modality::Image), None);
    }

    #[test]
    fn muse_spark_declares_images_without_a_count_of_its_own() {
        let tokenizer = tokenizer();
        let text_and_image = json!({"model_type": "muse_spark", "image_token_id": PATCH_ID});
        let metadata = metadata(&tokenizer, &text_and_image);
        let spec = MuseSparkSpec;

        assert_eq!(
            spec.modality_limits(&metadata).unwrap(),
            HashMap::from([(Modality::Image, usize::MAX)])
        );
        for count in [11, 1_000] {
            spec.validate_media_request(&metadata, &[(Modality::Image, count)])
                .unwrap_or_else(|error| panic!("{count} images: {error}"));
        }
        let capped = HashMap::from([(Modality::Image, 10)]);
        assert_eq!(
            spec.validate_media_request_with_limits(&metadata, &[(Modality::Image, 11)], &capped),
            Err(ModelRegistryError::ModalityLimitExceeded {
                spec: "muse_spark",
                modality: Modality::Image,
                limit: 10,
                requested: 11,
            })
        );
        assert!(matches!(
            spec.validate_media_request(&metadata, &[(Modality::Video, 1)]),
            Err(ModelRegistryError::UnsupportedModality {
                modality: Modality::Video,
                ..
            })
        ));
    }

    #[test]
    fn muse_spark_declares_video_and_audio_without_a_count_of_its_own() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = metadata(&tokenizer, &config);
        let spec = MuseSparkSpec;

        assert_eq!(
            spec.modality_limits(&metadata).unwrap(),
            HashMap::from([
                (Modality::Image, usize::MAX),
                (Modality::Video, usize::MAX),
                (Modality::Audio, usize::MAX),
            ])
        );
        for (modality, cap) in [(Modality::Video, 1), (Modality::Audio, 10)] {
            for count in [cap + 1, 1_000] {
                spec.validate_media_request(&metadata, &[(modality, count)])
                    .unwrap_or_else(|error| panic!("{count} {modality} items: {error}"));
            }
            let capped = HashMap::from([(modality, cap)]);
            assert_eq!(
                spec.validate_media_request_with_limits(&metadata, &[(modality, cap + 1)], &capped),
                Err(ModelRegistryError::ModalityLimitExceeded {
                    spec: "muse_spark",
                    modality,
                    limit: cap,
                    requested: cap + 1,
                })
            );
        }
    }

    #[test]
    fn limits_follow_the_config_tokens() {
        let tokenizer = tokenizer();
        let config = config();
        let limits = MuseSparkSpec
            .modality_limits(&metadata(&tokenizer, &config))
            .unwrap();
        assert_eq!(limits.get(&Modality::Image), Some(&usize::MAX));
        assert_eq!(limits.get(&Modality::Video), Some(&usize::MAX));
        let text_and_image = json!({"model_type": "muse_spark", "image_token_id": PATCH_ID});
        let limits = MuseSparkSpec
            .modality_limits(&metadata(&tokenizer, &text_and_image))
            .unwrap();
        assert!(!limits.contains_key(&Modality::Video));
    }

    #[test]
    fn placeholders_are_the_anchor_tokens_the_template_writes() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = metadata(&tokenizer, &config);
        let spec = MuseSparkSpec;
        assert_eq!(
            spec.placeholder_token_for(&metadata, Modality::Image)
                .unwrap(),
            "<|patch|>"
        );
        assert_eq!(
            spec.placeholder_token_id_for(&metadata, Modality::Image)
                .unwrap(),
            PATCH_ID as TokenId
        );
        assert_eq!(spec.placeholder_token(&metadata).unwrap(), "<|patch|>");
        assert_eq!(
            spec.placeholder_token_for(&metadata, Modality::Video)
                .unwrap(),
            "<|video|>"
        );
        assert_eq!(
            spec.placeholder_token_id_for(&metadata, Modality::Video)
                .unwrap(),
            VIDEO_ID as TokenId
        );
        assert!(matches!(
            spec.placeholder_token_for(&metadata, Modality::ImageEmbeds),
            Err(ModelRegistryError::UnsupportedModality { .. })
        ));
    }

    #[test]
    fn image_replacement_wraps_the_patches_with_an_explicit_feature_span() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = metadata(&tokenizer, &config);
        let replacements = MuseSparkSpec
            .prompt_replacements_for(
                &metadata,
                &test_preprocessed_with_tokens(&[ImageSize::new(28, 28); 2], &[3, 1]),
                Modality::Image,
            )
            .unwrap();
        assert_eq!(replacements.len(), 2);
        let patch = PATCH_ID as TokenId;
        assert_eq!(
            replacements[0].tokens,
            vec![
                IMAGE_START_ID as TokenId,
                patch,
                patch,
                patch,
                IMAGE_END_ID as TokenId
            ]
        );
        assert_eq!(
            replacements[0].feature_ranges,
            Some(vec![PlaceholderRange {
                offset: 1,
                length: 3
            }])
        );
        assert_eq!(replacements[0].placeholder_token, "<|patch|>");
        assert_eq!(replacements[0].structural_prefix, 0);
        assert_eq!(replacements[1].tokens.len(), 3);
        assert!(matches!(
            MuseSparkSpec.prompt_replacements(
                &metadata,
                &test_preprocessed_with_tokens(&[ImageSize::new(28, 28)], &[0]),
            ),
            Err(ModelRegistryError::InvalidPreprocessedField { .. })
        ));
    }

    #[test]
    fn video_replacement_stamps_each_group_from_the_sampled_frames() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = metadata(&tokenizer, &config);
        let replacements = MuseSparkSpec
            .prompt_replacements_with_media(
                &metadata,
                &video(2, 8),
                Modality::Video,
                &sampled(30.0, vec![0, 15, 30, 45]),
                &video_config(),
            )
            .unwrap();
        let fill = VIDEO_ID as TokenId;
        let mut expected = vec![VIDEO_START_ID as TokenId];
        expected.extend(stamp("Time: 0.00s"));
        let first_offset = expected.len();
        expected.extend(std::iter::repeat_n(fill, 4));
        expected.push(VIDEO_SEPARATOR_ID as TokenId);
        expected.extend(stamp("Time: 1.00s"));
        let second_offset = expected.len();
        expected.extend(std::iter::repeat_n(fill, 4));
        expected.push(VIDEO_END_ID as TokenId);
        assert_eq!(replacements[0].tokens, expected);
        assert_eq!(
            replacements[0].feature_ranges,
            Some(vec![
                PlaceholderRange {
                    offset: first_offset,
                    length: 4
                },
                PlaceholderRange {
                    offset: second_offset,
                    length: 4
                },
            ])
        );
        assert_eq!(replacements[0].placeholder_token, "<|video|>");
    }

    #[test]
    fn video_stamps_pad_like_the_reference() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = metadata(&tokenizer, &config);
        let two_groups = MuseSparkSpec
            .prompt_replacements_with_media(
                &metadata,
                &video(2, 8),
                Modality::Video,
                &sampled(24.0, vec![0, 12, 23]),
                &video_config(),
            )
            .unwrap();
        assert_eq!(stamps(&two_groups[0]), "Time: 0.00sTime: 0.96s");

        let one_group = MuseSparkSpec
            .prompt_replacements_with_media(
                &metadata,
                &video(1, 4),
                Modality::Video,
                &sampled(24.0, vec![0]),
                &video_config(),
            )
            .unwrap();
        let mut expected = vec![VIDEO_START_ID as TokenId];
        expected.extend(stamp("Time: 0.00s"));
        expected.extend(std::iter::repeat_n(VIDEO_ID as TokenId, 4));
        expected.push(VIDEO_END_ID as TokenId);
        assert_eq!(one_group[0].tokens, expected);

        let padded = MuseSparkSpec
            .prompt_replacements_with_media(
                &metadata,
                &video(2, 8),
                Modality::Video,
                &sampled(24.0, vec![6]),
                &video_config(),
            )
            .unwrap();
        assert_eq!(stamps(&padded[0]), "Time: 0.25sTime: 0.25s");

        let assumed = MuseSparkSpec
            .prompt_replacements_with_media(
                &metadata,
                &video(2, 8),
                Modality::Video,
                &[MediaItemInfo::default()],
                &video_config(),
            )
            .unwrap();
        assert_eq!(stamps(&assumed[0]), "Time: 0.00sTime: 1.00s");

        let class_default = MuseSparkSpec
            .prompt_replacements_for(&metadata, &video(2, 8), Modality::Video)
            .unwrap();
        assert_eq!(stamps(&class_default[0]), "Time: 0.0sTime: 1.0s");
    }

    #[test]
    fn timestamps_render_like_python_format() {
        let fmt =
            |format: &str, seconds: f64| MuseSparkSpec::format_timestamp(format, seconds).unwrap();
        assert_eq!(fmt("Time: {timestamp:.2f}s", 0.0), "Time: 0.00s");
        assert_eq!(fmt("Time: {timestamp:.2f}s", 9.0 / 20.0), "Time: 0.45s");
        assert_eq!(fmt("Time: {timestamp:.1f}s", 9.0 / 20.0), "Time: 0.5s");
        assert_eq!(fmt("Time: {timestamp:.2f}s", 1234.5678), "Time: 1234.57s");
        // Exact binary ties round half to even, as Python's format does;
        // 2.675 sits below its midpoint in binary and rounds down.
        assert_eq!(fmt("{timestamp:.2f}", 0.125), "0.12");
        assert_eq!(fmt("{timestamp:.2f}", 0.375), "0.38");
        assert_eq!(fmt("{timestamp:.0f}", 2.5), "2");
        assert_eq!(fmt("{timestamp:.2f}", 2.675), "2.67");
        assert_eq!(fmt("<{timestamp}>", 2.5), "<2.5>");
        assert_eq!(fmt("<{timestamp}>", 1.0), "<1.0>");
        assert!(matches!(
            MuseSparkSpec::format_timestamp("Time: {ts}", 1.0),
            Err(ModelRegistryError::InvalidConfigField { .. })
        ));
        assert!(matches!(
            MuseSparkSpec::format_timestamp("{timestamp:>8}", 1.0),
            Err(ModelRegistryError::InvalidConfigField { .. })
        ));
        assert!(matches!(
            MuseSparkSpec::format_timestamp("{timestamp:.2f} {timestamp}", 1.0),
            Err(ModelRegistryError::InvalidConfigField { .. })
        ));
    }

    #[test]
    fn video_replacement_rejects_a_grid_that_does_not_match_the_token_count() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = metadata(&tokenizer, &config);
        assert!(matches!(
            MuseSparkSpec.prompt_replacements_for(&metadata, &video(2, 7), Modality::Video),
            Err(ModelRegistryError::InvalidPreprocessedField { .. })
        ));
        let no_grid = test_preprocessed_with_tokens(&[ImageSize::new(56, 56)], &[8]);
        assert!(matches!(
            MuseSparkSpec.prompt_replacements_for(&metadata, &no_grid, Modality::Video),
            Err(ModelRegistryError::InvalidPreprocessedField { .. })
        ));
        assert!(matches!(
            MuseSparkSpec.prompt_replacements_for(&metadata, &no_grid, Modality::ImageEmbeds),
            Err(ModelRegistryError::UnsupportedModality { .. })
        ));
    }

    #[test]
    fn audio_replacements_wrap_the_token_run_in_the_soft_delimiters() {
        let tokenizer = tokenizer();
        let config = config();
        let metadata = metadata(&tokenizer, &config);
        let spec = MuseSparkSpec;
        assert_eq!(
            spec.placeholder_token_for(&metadata, Modality::Audio)
                .unwrap(),
            "<|audio|>"
        );
        assert_eq!(
            spec.placeholder_token_id_for(&metadata, Modality::Audio)
                .unwrap(),
            AUDIO_ID as TokenId
        );
        assert!(!spec.worker_expandable(Modality::Audio));
        let replacements = spec
            .prompt_replacements_for(
                &metadata,
                &test_preprocessed_with_tokens(
                    &[ImageSize::new(1, 1), ImageSize::new(1, 1)],
                    &[3, 1],
                ),
                Modality::Audio,
            )
            .unwrap();
        assert_eq!(replacements.len(), 2);
        assert_eq!(replacements[0].placeholder_token, "<|audio|>");
        assert_eq!(
            replacements[0].tokens,
            vec![
                AUDIO_START_ID as TokenId,
                AUDIO_ID as TokenId,
                AUDIO_ID as TokenId,
                AUDIO_ID as TokenId,
                AUDIO_END_ID as TokenId
            ]
        );
        assert_eq!(
            replacements[0].feature_ranges,
            Some(vec![PlaceholderRange {
                offset: 1,
                length: 3
            }])
        );
        assert_eq!(
            replacements[1].tokens,
            vec![
                AUDIO_START_ID as TokenId,
                AUDIO_ID as TokenId,
                AUDIO_END_ID as TokenId
            ]
        );
        let layouts = spec.encoder_field_layouts_for(Modality::Audio);
        assert_eq!(
            layouts.encoder_input,
            FieldLayout::flat(MUSE_SPARK_SAMPLES_PER_AUDIO_KEY)
        );
        assert_eq!(
            layouts.model_specific,
            HashMap::from([(
                MUSE_SPARK_SAMPLES_PER_AUDIO_KEY.to_string(),
                FieldLayout::Batched
            )])
        );
        assert!(spec.keep_on_cpu_keys_for(Modality::Audio).is_empty());
        let bare = TestTokenizer::new(&[("<|audio|>", AUDIO_ID)]);
        let metadata = self::metadata(&bare, &config);
        assert_eq!(
            spec.prompt_replacements_for(
                &metadata,
                &test_preprocessed_with_tokens(&[ImageSize::new(1, 1)], &[1]),
                Modality::Audio
            )
            .unwrap_err(),
            ModelRegistryError::TokenNotFound {
                token: AUDIO_START.to_string()
            }
        );
    }

    #[test]
    fn audio_is_served_only_with_the_tower_and_its_processor_follows_the_configs() {
        use std::sync::Arc;

        use bytes::Bytes;

        use crate::{
            audio::DecodedAudio,
            types::{AudioClip, AudioSource},
        };

        let tokenizer = tokenizer();
        let config = config();
        let spec = MuseSparkSpec;
        let limits = spec
            .modality_limits(&metadata(&tokenizer, &config))
            .unwrap();
        assert_eq!(limits.get(&Modality::Audio), Some(&usize::MAX));
        let without_tower = json!({
            "model_type": "muse_spark",
            "image_token_id": PATCH_ID,
            "audio_token_id": AUDIO_ID,
        });
        assert!(!spec
            .modality_limits(&metadata(&tokenizer, &without_tower))
            .unwrap()
            .contains_key(&Modality::Audio));

        let default = PreProcessorConfig::default();
        let processor = spec
            .audio_processor(&config, &default)
            .unwrap()
            .expect("a checkpoint with an audio tower has an audio processor");
        let clip = Arc::new(AudioClip::new(
            Bytes::from_static(b"audio"),
            DecodedAudio {
                samples: vec![0.5; 1_921],
                sample_rate: 24_000,
            },
            AudioSource::InlineBytes,
            "audio-hash".to_string(),
        ));
        let output = processor.preprocess(&[clip]).unwrap();
        assert_eq!(output.feature_token_counts, vec![2]);
        assert_eq!(output.encoder_input.shape(), &[2 * 1_920, 1]);
        assert!(spec
            .audio_processor(&without_tower, &default)
            .unwrap()
            .is_none());

        let extractor =
            PreProcessorConfig::from_json(r#"{"samples_per_token": 1600, "sampling_rate": 24000}"#)
                .unwrap();
        match spec.audio_processor(&config, &extractor) {
            Err(ModelRegistryError::InvalidConfigField { field, .. }) => {
                assert_eq!(field, "samples_per_token");
            }
            Err(other) => panic!("unexpected error: {other}"),
            Ok(_) => panic!("a disagreeing samples_per_token must be refused"),
        }
    }

    #[test]
    fn muse_spark_video_timestamps_follow_sampled_groups() {
        let tokenizer = tokenizer();
        let config = config();
        let spec = MuseSparkSpec;
        let pre = PreProcessorConfig::default();
        let batch = test_preprocessed_with_tokens(&[ImageSize::new(32, 32)], &[8]).with_extra(
            "video_grid_thw",
            ModelSpecificValue::int_2d(vec![2, 4, 4], 1, 3),
        );
        let media = [MediaItemInfo {
            video_sampling: Some(VideoSamplingInfo {
                source_fps: 20.0,
                frame_indices: vec![0, 10, 20, 30],
            }),
            ..MediaItemInfo::default()
        }];

        let timestamps = spec
            .video_timestamps(&metadata(&tokenizer, &config), &batch, &media, &pre)
            .unwrap()
            .expect("Muse Spark emits per-group video timestamps");
        assert_eq!(timestamps, vec![Some(vec![0.0, 1.0])]);

        // Rate-resampled fallback clip uses clip's effective video_sample_fps.
        let resampled = [MediaItemInfo {
            video_sampling: None,
            video_sample_fps: Some(4.0),
            video_frame_count: Some(4),
        }];
        assert_eq!(
            spec.video_timestamps(&metadata(&tokenizer, &config), &batch, &resampled, &pre)
                .unwrap(),
            Some(vec![Some(vec![0.0, 0.5])])
        );
    }
}
